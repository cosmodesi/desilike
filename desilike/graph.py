"""Turn a tree of calculators into a compiled graph, a pure function of the parameters, run that graph, and tell what a build decided
(:func:`explain`)."""

import contextlib
import difflib
import functools
import reprlib
import textwrap
import threading
import weakref
from collections.abc import Callable
from collections import defaultdict

import numpy as np
import jax
import jax.numpy as jnp
from jax.custom_derivatives import SymbolicZero
from cosmoprimo.emulators.tools.utils import fd_stencil as _fd_stencil

from .parameter import Node, Variable, Parameter, Constraint, VariableCollection, _compile_context, _CompileContext, _iter_node
from .context import active_settings, current_snap, use_settings, version as _settings_version
from .context import advance
from .calculator import _dependencies, Calculator, ComputedParameters, _Expression, _DerivedValue, _invalidate_owners, replace, walk


def _trace_graph(root: Calculator) -> _CompileContext:
    """Trace *root* (a Calculator, or a list of them) and every calculator it reaches; return the compilation context.

    The trace reads the dependencies the nodes were given at their construction, without running any ``__post_init__`` or ``__call__``.
    Same-named :class:`Variable` objects that are distinct instances on different nodes are unified (the first seen is kept) when they
    agree, as :func:`share_params` would.
    """
    outer_ctx = getattr(_compile_context, 'ctx', None)

    def trace_node(node: Calculator, ctx: _CompileContext, through_variable=False) -> None:
        """Add *node*, and the nodes it reaches, to the trace *ctx*, each after its dependencies.

        A node is in the graph if the root reaches it through dependencies. A calculator's dependencies are its
        :meth:`~Calculator._dependencies`, all created at its construction. A Variable's dependency is the calculator computing it, which is
        the one writing it (``derived=calculator``) or the node evaluating its expression (:class:`_Expression`, made here, one per graph),
        whose dependencies are the expression's. That calculator is a dependency of every calculator holding the Variable, which runs after
        it. A calculator does not depend on the Variables it writes itself, nor on the calculators computing the parameters it computes
        through graphs of its own (`Posterior`, ``_computes_its_parameters``).
        """
        ctx.traced.add(id(node))
        ctx.path.append((node, through_variable))
        deps = ctx.node_deps.setdefault(id(node), [])
        dep_ids = {id(dep) for dep in deps}

        def add(dep, through_variable=False):
            if id(dep) not in dep_ids:
                dep_ids.add(id(dep))
                deps.append(dep)
            if not isinstance(dep, Calculator):
                return
            if id(dep) not in ctx.traced:
                trace_node(dep, ctx, through_variable=through_variable)
            elif id(dep) not in ctx.ordered:
                # The dependency is on the path being traced, so it closes a cycle, which is an error when it goes through a computed
                # parameter (a link through a Variable).
                start = next(path_idx for path_idx, (path_node, _) in enumerate(ctx.path) if path_node is dep)
                if through_variable or any(path_through for _, path_through in ctx.path[start + 1:]):
                    names = ' -> '.join(type(path_node).__name__ for path_node, _ in ctx.path[start:])
                    raise ValueError(f'a cycle through a computed parameter: {names} -> {type(dep).__name__}')

        # _iter_node walks nested standard containers (list, tuple, set, dict) and stops at each Node, so that the dependencies held in a
        # dict or a tuple of tuples are all found.
        for value in _dependencies(node):
            for dep in _iter_node(value):
                add(dep)
                computed = isinstance(dep, Variable) and (dep._writer is not None or getattr(dep, '_call_fn', None) is not None)
                if computed and not node._computes_its_parameters:
                    # It is computed by its writer, or by the node evaluating its expression in this graph, whose dependencies are the
                    # expression's.
                    computing = dep._writer
                    if computing is None:
                        computing = ctx.expressions.get(id(dep))
                        if computing is None:
                            computing = ctx.expressions[id(dep)] = _Expression(dep)
                    if computing is not node:
                        add(computing, through_variable=True)
        ctx.path.pop()
        ctx.node_order.append(node)
        ctx.ordered.add(id(node))

    def trace(root):
        context = _CompileContext()
        _compile_context.ctx = context
        try:
            # several roots go into one context: a node they share (a cosmology) is traced once, so it is one node of the graph
            for node in (list(root) if isinstance(root, (list, tuple)) else [root]):
                if id(node) not in context.traced:
                    trace_node(node, context)
            # Who writes each derived parameter is decided over the whole build, so that every view over it (a group of a solve) agrees.
            # A parameter computed by a calculator (``derived=calculator``) is written by it, and one with an expression by the node
            # evaluating it (:class:`_Expression`). An output (``derived=True``, as sigma8) is written by the one calculator holding it, or,
            # when the build has none, by the first deployed emulator carrying it for a calculator it depends on (``emulator_upstream_derived``,
            # the cosmology under an emulated pt, see `CalculatorEmulator.to_calculator`). A constraint is written by each calculator holding
            # it, and the last one's value stays. `_run_graph` undoes what a calculator sets on a Variable another one writes (a carrier where
            # the owner is in the build). The outputs that several calculators compute are collected in *duplicates*, which the graph refuses.
            writers, owners, carriers, duplicates = {}, {}, {}, {}
            for node in context.node_order:
                if isinstance(node, _Expression):
                    writers[node._param.name] = node
                    continue
                upstream = getattr(node, 'emulator_upstream_derived', {})
                for param in context.node_deps.get(id(node), []):
                    if not isinstance(param, Variable):
                        continue
                    if param._writer is not None:
                        writers[param.name] = param._writer
                    elif isinstance(param, Constraint):
                        writers[param.name] = node
                    elif param.derived is True and param.name in upstream:
                        carriers.setdefault(param.name, node)
                    elif param.derived is True:
                        if param.name in owners and owners[param.name] is not node:
                            duplicates.setdefault(param.name, [type(owners[param.name]).__name__]).append(type(node).__name__)
                        owners.setdefault(param.name, node)
            context.writers, context.duplicate_writers = {**carriers, **owners, **writers}, duplicates
            # An expression reading a calculator's output (a Variable the calculator holds and sets, ``derived=True``, as sigma8) does not
            # name that calculator: now that every node is traced, it is linked to the one writing the output, and evaluated after it.
            linked = False
            for node in context.node_order:
                if isinstance(node, _Expression):
                    deps = context.node_deps[id(node)]
                    for dep in [dep for dep in deps if isinstance(dep, Variable) and dep.derived is True and dep._writer is None]:
                        computing = context.writers.get(dep.name, None)
                        if computing is not None and all(other is not computing for other in deps):
                            deps.append(computing)
                            linked = True
            if linked:
                # The nodes are ordered again, each calculator after those it depends on, these links included.
                order, done = [], set()

                def visit(node, path):
                    if id(node) in done:
                        return
                    if any(other is node for other in path):
                        start = next(path_idx for path_idx, other in enumerate(path) if other is node)
                        names = ' -> '.join(type(other).__name__ for other in path[start:] + [node])
                        raise ValueError(f'a cycle through a computed parameter: {names}')
                    for dep in context.node_deps[id(node)]:
                        if isinstance(dep, Calculator):
                            visit(dep, path + [node])
                    done.add(id(node))
                    order.append(node)

                for node in context.node_order:
                    visit(node, [])
                context.node_order = order
        finally:
            _compile_context.ctx = outer_ctx
        return context

    ctx = trace(root)

    # Same-named Variables appearing as distinct objects are unified -- but only when they
    # agree.  Two calculators built independently and then combined routinely declare the same
    # parameter (two cosmologies in one likelihood, each with its own `h`), and unifying those is
    # the convenience that makes one sampled `h` feed both.
    #
    # When they disagree, merging would silently discard one of two answers (whichever the
    # traversal met second, e.g. a prior narrowed on an emulator's `h`).  So that case raises
    # and says what differs, and `share_params` is there to make the choice explicit.
    # Two Variables agree when they are of one class and carry the same metadata, compared through ``__getstate__`` so that a subclass's
    # own fields (a Parameter's prior, ref and fd) are included. The value is left out: it is what a sample sets, not what the Variable
    # declares, and two trees that met at different points still declare the same parameter.
    def equal(left, right):
        if isinstance(left, dict) and isinstance(right, dict):
            return left.keys() == right.keys() and all(equal(left[key], right[key]) for key in left)
        if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
            return len(left) == len(right) and all(equal(*pair) for pair in zip(left, right))
        if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
            return np.array_equal(left, right)
        return left == right

    canonical = {}
    needs_sharing = False
    disagreeing = {}
    for node in ctx.node_order:
        for dep in ctx.node_deps.get(id(node), []):
            if not isinstance(dep, Variable):
                continue
            if dep.name not in canonical:
                canonical[dep.name] = dep
            elif dep is not canonical[dep.name]:
                agree = type(dep) is type(canonical[dep.name])
                if agree:
                    states = [dict(variable.__getstate__()) for variable in (dep, canonical[dep.name])]
                    for state in states:
                        state.pop('value')
                    agree = equal(*states)
                if agree:
                    needs_sharing = True
                else:
                    disagreeing.setdefault(dep.name, []).append(type(node).__name__)
    if disagreeing:
        detail = '; '.join(f'{name!r} (differing copies, one of them owned by {sorted(set(owners))})'
                           for name, owners in sorted(disagreeing.items()))
        raise ValueError(
            f'{" + ".join(type(node).__name__ for node in (root if isinstance(root, (list, tuple)) else [root]))} graph has same-named Variables that are distinct objects and '
            f'do not agree: {detail}. Merging them would silently drop one prior, value or '
            f'`fixed` flag in favour of the other. Pass the same instance to both, make them '
            f'agree, or call `share_params` to choose explicitly.')

    if needs_sharing:
        by_name = {variable.name: variable for variable in canonical.values()}
        for node in (list(root) if isinstance(root, (list, tuple)) else [root]):
            # Every Variable of the tree is rewired to the same-named canonical one, the framework's own rebinding, which invalidates no graph.
            replace(node, lambda other: isinstance(other, Variable) and by_name.get(other.name, other) is not other, lambda other: by_name[other.name],
                    _through_variables=True, _reason=None)
        ctx = trace(root)

    return ctx


#: The errors of code that needs the values of its inputs, run on abstract values.
_TRACER_ERRORS = (jax.errors.ConcretizationTypeError, jax.errors.NonConcreteBooleanIndexError, jax.errors.TracerArrayConversionError,
                  jax.errors.TracerIntegerConversionError, jax.errors.UnexpectedTracerError)


#: What an error of a calculator that cannot run on abstract values advises.
_EXTERNAL_ADVICE = ('a calculator that needs concrete values (numpy on its inputs, float(), writing into an array) declares '
                    '`_is_external = True`: it is then evaluated outside JAX, its derivatives by finite differences')


def _snap_difference(left, right):
    """Return where two aux data (of ``tree_flatten``, of ``snap_flatten``) first differ, or ``None`` when they are equal.

    They are equal as JAX finds the aux data of two tree structures equal, the same object or ``==``, except for arrays, whose ``==`` has
    no truth value: two arrays are equal when they have the same shape and values. Functions and objects defining no ``==`` are thus equal
    only to themselves, and nothing is compared of them. Two containers that are not equal are searched for the first item that is not, to
    say where: ``"['z']: 0.5 != 1.1"``, ``"['k']: arrays of shape (8,) with different values"``.
    """
    if left is right:
        return None
    arrays = (np.ndarray, jax.Array)
    if isinstance(left, arrays) and isinstance(right, arrays):
        if isinstance(left, jax.core.Tracer) or isinstance(right, jax.core.Tracer):
            return ': traced values'
        if np.shape(left) != np.shape(right):
            return f': shapes {np.shape(left)} != {np.shape(right)}'
        if np.array_equal(left, right, equal_nan=np.asarray(left).dtype.kind in 'fc'):
            return None
        return f': {np.asarray(left).item()!r} != {np.asarray(right).item()!r}' if np.ndim(left) == 0 else f': arrays of shape {np.shape(left)} with different values'
    try:
        if left == right:
            return None
        cannot_compare = None
    except (ValueError, TypeError, jax.errors.ConcretizationTypeError) as exc:  # arrays, traced values
        cannot_compare = exc
    # A list, tuple or dict is equal when its items are, as for `==`, which raises on the arrays it holds.
    if type(left) is type(right) and isinstance(left, (list, tuple)):
        if len(left) != len(right):
            return f': lengths {len(left)} != {len(right)}'
        for item_idx, (one, other) in enumerate(zip(left, right)):
            difference = _snap_difference(one, other)
            if difference is not None:
                return f'[{item_idx}]{difference}'
        return None
    if type(left) is type(right) and isinstance(left, dict):
        if left.keys() != right.keys():
            return f': keys {list(left)} != {list(right)}'
        for name in left:
            difference = _snap_difference(left[name], right[name])
            if difference is not None:
                return f'[{name!r}]{difference}'
        return None
    if cannot_compare is not None:
        return f': two {type(left).__name__} objects, which == cannot compare ({str(cannot_compare).splitlines()[0]})'
    if type(left) is not type(right):
        return f': {type(left).__name__} != {type(right).__name__}'
    return f': {reprlib.repr(left)} != {reprlib.repr(right)}'


#: The class a calculator wears while a build watches it (`watched_class` in `_build_graph`), one per class, and what is watched on each
#: calculator, by ``id``. While an external node runs, the reads of the outputs of the others (`recording_reads`): (names of its outputs,
#: class name of the external node running, the reads to record or None to refuse). While its own ``__call__`` runs, the names it assigns
#: (`call_keeping_outputs`).
_watched_classes = {}
_watched_reads = {}
_watched_assignments = {}
#: The names the ``__call__`` of each class sets beyond its setup and its outputs, as seen in the builds so far (`call_keeping_outputs`).
_call_scratch = {}


class CompiledGraph:
    """
    Static computation graph compiled from a root calculator, made by :func:`build`.

    ``__call__(params)`` is a pure function, compatible with :func:`jax.jit`, :func:`jax.vmap` and :func:`jax.grad`.

    Parameters
    ----------
    root : Calculator or list of Calculator
        The calculator the graph is rooted at, or several, whose return values the graph returns as a tuple.
    ctx : _CompileContext
        The build the graph is a view over (:func:`_build_graph`).
    output : Callable, optional
        Called after the root has run, to give the graph's return value.
    input : Callable, optional
        Called with the first positional argument of ``__call__``, for its side effects, before the graph runs.
    """

    def __init__(self, root: Calculator, ctx: _CompileContext, output=None, input=None):
        self.root = root
        self.output = output
        self.input = input
        # a graph over several roots (`build` with a list) returns the tuple of their return values, unless it has an output function
        self._root_ids = frozenset(id(node) for node in root) if isinstance(root, (list, tuple)) else frozenset()
        # The nodes this view runs, in the build's order. A view rooted at a node of the context (a component of a likelihood: Posterior's
        # components without solved parameters, its non-Gaussian arms) runs that node and what it depends on, not the whole context: it
        # re-traced every other component's theory (measured, each of the 28 emulators of a C_ell x CMB-lensing posterior traced once more
        # for its BBN component). The context's own root (the last node, the order being post-order) keeps them all, in the same order.
        # Several roots (the Gaussian components of one marginalisation group) run what any of them depends on.
        nodes = ctx.node_order
        # the values given to the build (`derived=`) run with the graph over its root
        view_roots = (list(self.root) if isinstance(self.root, (list, tuple)) else [self.root]) + (ctx.derived_values if self.root is ctx.root else [])
        node_ids = {id(node) for node in nodes}
        if nodes and view_roots != [nodes[-1]] and all(id(view_root) in node_ids for view_root in view_roots):
            reachable, stack = {id(view_root) for view_root in view_roots}, list(view_roots)
            while stack:
                for dep in ctx.node_deps.get(id(stack.pop()), []):
                    if isinstance(dep, Calculator) and id(dep) not in reachable:
                        reachable.add(id(dep))
                        stack.append(dep)
            nodes = [node for node in nodes if id(node) in reachable]
        self.nodes = nodes
        # One concept for "is this graph still the current one for its nodes": it owns them until
        # something else claims them or they are reconfigured, and then carries the reason.
        self._context_id = id(ctx)
        self._invalid = None

        def take_ownership(graph, nodes, context_id):
            """Give *graph* ownership of *nodes*, invalidating whoever held them for another build.

            Views over one context own their nodes together: `Posterior` builds several `CompiledGraph`
            over one `_CompileContext`, and one must not invalidate the next.  A Variable is read by the graphs of several builds: their
            owning it together makes an update of it invalidate them all, none superseding the others.
            """
            superseded = False
            for node in nodes:
                owners = node._owners
                if owners is None:
                    owners = node._owners = weakref.WeakSet()
                for other in list(owners):
                    if other._context_id != context_id and not isinstance(node, Variable):
                        if other._invalid is None:
                            other._invalid = f'superseded by a later build over {type(node).__name__}'
                        owners.discard(other)
                        superseded = True
                owners.add(graph)
            if superseded:
                advance()

        take_ownership(self, self.nodes, self._context_id)
        # The graphs its calculators run (a Posterior's, over its likelihood and its prior): one of them invalid, this one is too, and
        # says so under its own name (an update of a calculator under the likelihood invalidates the likelihood's graph, which owns it).
        self._inner_graphs = [value for node in self.nodes for value in getattr(node, '__dict__', {}).values() if isinstance(value, CompiledGraph)]
        # The dependencies of each node, split by type.
        self._node_var_deps = {id(node): [dep for dep in ctx.node_deps.get(id(node), []) if isinstance(dep, Variable)] for node in self.nodes}
        self._node_calc_deps = {id(node): [dep for dep in ctx.node_deps.get(id(node), []) if isinstance(dep, Calculator)] for node in self.nodes}

        # The snap groups of the build are decided once, for every view over it, then the plans of this view's, and its nodes are ordered
        # so that the members of each group are contiguous. The calculators whose `snap_flatten()` gives what may differ and what must be the
        # same (see `Calculator.snap_flatten`) run in groups, one `jax.vmap` of a single `__call__` per group in traced graphs (eager calls,
        # and `override(snap=False)`, run them one by one). A traced graph then holds the members' `__call__` once instead of once per
        # member, which is what its trace, lowering and XLA compile times scale with. Each calculator joins the first group of its kind it
        # can run with: the same snap aux, children of the same structure and shapes, outputs of the same shapes, and dependencies either
        # shared or of one kind with outputs of the same shapes and the same tree_flatten aux (`snap_plan`), none depending on another
        # (`snap_order`). Calculators deployed from emulators snap through their emulator's `snap_flatten()`, the trained arrays of its
        # engines (`CalculatorEmulator.snap_flatten`). Members fixing different parameters (`override(fixed=...)`) run apart, decided at
        # each trace. A calculator that could join no group of its kind starts one, and the reason it could not join the first is kept for
        # `explain`.

        def node_outputs(node, records=None, concrete=False):
            """Return *node*'s ``tree_flatten()``. It comes from the build's abstract pass when that recorded it, with :class:`jax.ShapeDtypeStruct`
            leaves (zeros of their shapes and dtypes with *concrete*), else from the node itself."""
            record = records.get(id(node)) if records else None
            if record is None:
                return node.tree_flatten()
            aux, treedef, structs = record
            leaves = [np.zeros(struct.shape, struct.dtype) for struct in structs] if concrete else list(structs)
            return jax.tree_util.tree_unflatten(treedef, leaves), aux

        def snap_plan(members, node_var_deps, node_calc_deps, records=None):
            """Check that *members* (in graph order) can run as one vmapped call; return what their execution needs. *records* holds the structure
            of their outputs and of their dependencies' outputs, from the build's abstract pass (`node_outputs`).

            Raises ``ValueError`` naming what differs.
            """
            name = type(members[0]).__name__
            if members[0]._is_external:
                raise ValueError(f'snap: {name} is evaluated outside JAX, it cannot be vmapped')
            member_outputs = [node_outputs(member, records) for member in members]
            treedefs = [jax.tree_util.tree_structure(children) for children, _ in member_outputs]
            if any(treedef != treedefs[0] for treedef in treedefs[1:]):
                raise ValueError(f'snap: {name} members have outputs of different structures')
            shapes = [[np.shape(leaf) for leaf in jax.tree_util.tree_leaves(children)] for children, _ in member_outputs]
            if any(shape != shapes[0] for shape in shapes[1:]):
                raise ValueError(f'snap: {name} members have outputs of different shapes: {shapes[0]} != {next(shape for shape in shapes if shape != shapes[0])}')
            for _, aux in member_outputs[1:]:
                difference = _snap_difference(member_outputs[0][1], aux)
                if difference is not None:
                    raise ValueError(f'snap: {name} members have different tree_flatten aux data (output grids, options), at aux{difference}')
            # What the members' `__call__` reads that must be the same is their snap aux. Their children may differ, numbers or arrays of the same
            # shapes, of which those that differ are stacked and batched with the parameters (`Calculator.snap_flatten`).
            member_snaps = [member.snap_flatten() for member in members]
            if any(member_snap is None for member_snap in member_snaps):
                raise ValueError(f'snap: {name} members do not all give snap_flatten')
            for _, aux in member_snaps[1:]:
                difference = _snap_difference(member_snaps[0][1], aux)
                if difference is not None:
                    raise ValueError(f'snap: {name} members have different snap_flatten aux data, at aux{difference}')
            member_children = [jax.tree_util.tree_flatten(children) for children, _ in member_snaps]
            children_treedef = member_children[0][1]
            if any(treedef != children_treedef for _, treedef in member_children[1:]):
                raise ValueError(f'snap: {name} members have snap_flatten children of different structures')
            numbers = (int, float, np.ndarray, np.generic, jax.Array)
            children_stacked = []
            for leaf_idx, column in enumerate(zip(*[leaves for leaves, _ in member_children])):
                if any(not isinstance(leaf, numbers) or isinstance(leaf, bool) for leaf in column):
                    raise ValueError(f'snap: {name} snap_flatten children hold {type(column[0]).__name__} at leaf {leaf_idx}, not a number or an array')
                if len({np.shape(leaf) for leaf in column}) > 1:
                    raise ValueError(f'snap: {name} members have snap_flatten children of different shapes at leaf {leaf_idx}: {[np.shape(leaf) for leaf in column]}')
                # A child of the same value on every member is read as it is, not stacked.
                same = all(leaf is column[0] or (not isinstance(leaf, jax.core.Tracer) and not isinstance(column[0], jax.core.Tracer)
                           and np.array_equal(leaf, column[0], equal_nan=np.asarray(column[0]).dtype.kind in 'fc')) for leaf in column[1:])
                children_stacked.append(None if same else np.stack(column))
            member_params = [node_var_deps[id(member)] for member in members]
            for params in member_params:
                if len(params) != len(member_params[0]) or any(np.shape(param.value) != np.shape(first.value) for param, first in zip(params, member_params[0])):
                    raise ValueError(f'snap: {name} members have parameters of different numbers or shapes')
            # Each member reads Variables (its inputs, solved parameters 'marg' or 'best' included) and writes others (its outputs, `derived=True`,
            # as an emulator's constraints and derived parameters), at the same places on every member. A Variable computed by another calculator
            # is read as is, so it must be the same on every member. A Variable computed from others in the graph is not batched.
            inputs, outputs = [], []
            for param_idx, column in enumerate(zip(*member_params)):
                if any((isinstance(param.derived, str) and param.derived not in ('marg', 'best')) or getattr(param, '_call_fn', None) is not None for param in column):
                    raise ValueError(f'snap: {name} owns parameter {column[0].name!r}, computed from others, which snap does not batch')
                written = [param.derived is True and param._writer is None for param in column]
                if any(written) and not all(written):
                    raise ValueError(f'snap: {name} members write parameter {column[0].name!r} on some members only')
                if all(written):
                    outputs.append(param_idx)
                elif all(param.derived is True for param in column):
                    if any(param is not column[0] for param in column[1:]):
                        raise ValueError(f'snap: {name} members read different parameters {sorted({param.name for param in column})} computed by other calculators')
                elif any(param.derived is True for param in column):
                    raise ValueError(f'snap: {name} members read parameter {column[0].name!r} as an input on some members only')
                else:
                    inputs.append(param_idx)
            member_deps = [node_calc_deps[id(member)] for member in members]
            dep_plans = []
            for position, dep in enumerate(member_deps[0]):
                deps = [calc_deps[position] if position < len(calc_deps) else None for calc_deps in member_deps]
                if any(len(calc_deps) != len(member_deps[0]) for calc_deps in member_deps):
                    raise ValueError(f'snap: {name} members have different numbers of dependencies')
                if all(other is dep for other in deps):
                    dep_plans.append(None)  # a shared dependency is read as is, unbatched
                    continue
                # A calculator deployed from an emulator is of a class of its own. As a dependency, read through its pytree and its methods, it is
                # the same as any other of its kind (`_snap_kind`, compared as aux data, see `CalculatorEmulator.to_calculator`).
                kinds = [getattr(other, '_snap_kind', type(other)) for other in deps]
                if any(_snap_difference(kind, kinds[0]) is not None for kind in kinds[1:]):
                    raise ValueError(f'snap: {name} members depend on calculators of different kinds at the same place (classes, or for calculators deployed '
                                     f'from emulators the methods their emulators add): {[type(other).__name__ for other in deps]}')
                dep_outputs = [node_outputs(other, records) for other in deps]
                dep_treedef = jax.tree_util.tree_structure(dep_outputs[0][0])
                dep_shapes = [np.shape(leaf) for leaf in jax.tree_util.tree_leaves(dep_outputs[0][0])]
                for children, aux in dep_outputs[1:]:
                    if jax.tree_util.tree_structure(children) != dep_treedef or [np.shape(leaf) for leaf in jax.tree_util.tree_leaves(children)] != dep_shapes:
                        raise ValueError(f'snap: {name} members depend on {type(dep).__name__} calculators with outputs of different structures or shapes')
                    difference = _snap_difference(dep_outputs[0][1], aux)
                    if difference is not None:
                        raise ValueError(f'snap: {name} members depend on {type(dep).__name__} calculators with different tree_flatten aux data, at aux{difference}')
                # The batched call reads the first member's dependency with the outputs of each in turn. What the members read of a dependency is
                # its pytree (`tree_flatten`), compared above. Its snap children and aux are about its own `__call__`, which runs apart, and may differ.
                dep_plans.append((deps, dep_treedef, dep_outputs[0][1]))
            return {'members': list(members), 'params': member_params, 'inputs': inputs, 'outputs': outputs, 'deps': dep_plans, 'treedef': treedefs[0],
                    'aux': member_outputs[0][1], 'children_treedef': children_treedef, 'children_stacked': children_stacked}

        def snap_order(nodes, node_calc_deps, groups):
            """Return *nodes* reordered so that the members of each group are contiguous, still in dependency order.

            Raises ``ValueError`` when a member depends on another, directly or through other calculators: they cannot run together.
            """
            unit_of = {}
            for group_idx, members in enumerate(groups):
                for member in members:
                    unit_of[id(member)] = ('group', group_idx)
            in_graph = {id(node) for node in nodes}
            state, order = {}, []

            def unit_members(unit, node):
                return groups[unit[1]] if unit[0] == 'group' else [node]

            def visit(node):
                unit = unit_of.get(id(node), ('node', id(node)))
                if state.get(unit) == 'done':
                    return
                if state.get(unit) == 'visiting':
                    members = groups[unit[1]] if unit[0] == 'group' else None
                    culprit = f'{type(members[0]).__name__} members' if members else f'{type(node).__name__} and snapped members'
                    raise ValueError(f'snap: {culprit} depend on one another, they cannot be evaluated together')
                state[unit] = 'visiting'
                for member in unit_members(unit, node):
                    for dep in node_calc_deps[id(member)]:
                        if id(dep) in in_graph:
                            visit(dep)
                state[unit] = 'done'
                order.extend(unit_members(unit, node))

            for node in nodes:
                visit(node)
            return order

        if ctx.snap_groups is None:
            var_deps = {id(node): [dep for dep in ctx.node_deps.get(id(node), []) if isinstance(dep, Variable)] for node in ctx.node_order}
            calc_deps = {id(node): [dep for dep in ctx.node_deps.get(id(node), []) if isinstance(dep, Calculator)] for node in ctx.node_order}
            snap_groups = []
            for node in ctx.node_order:
                if node.snap_flatten() is None or node._is_external:
                    continue
                reason = None
                for members in snap_groups:
                    if _snap_difference(getattr(members[0], '_snap_kind', type(members[0])), getattr(node, '_snap_kind', type(node))) is not None:
                        continue
                    try:
                        snap_plan(members + [node], var_deps, calc_deps, records=ctx.records)
                        snap_order(ctx.node_order, calc_deps, [group + [node] if group is members else group for group in snap_groups])
                    except ValueError as exc:
                        if reason is None:
                            reason = str(exc).removeprefix('snap: ')
                        continue
                    members.append(node)
                    break
                else:
                    snap_groups.append([node])
                    if reason is not None:
                        ctx.snap_apart[id(node)] = reason
            ctx.snap_groups = [members for members in snap_groups if len(members) > 1]
        # The groups keep their members in this view, but its roots, whose return values are the view's.
        roots = {id(node) for node in (list(self.root) if isinstance(self.root, (list, tuple)) else [self.root])}
        view_ids = {id(node) for node in self.nodes}
        snap_groups = [[member for member in members if id(member) in view_ids and id(member) not in roots] for members in ctx.snap_groups]
        snap_groups = [members for members in snap_groups if len(members) > 1]
        self._snap_plans = [snap_plan(members, self._node_var_deps, self._node_calc_deps, records=ctx.records) for members in snap_groups]
        self._snap_plan_of = {id(member): plan for plan in self._snap_plans for member in plan['members']}
        self._snap_apart = ctx.snap_apart
        if snap_groups:
            self.nodes = snap_order(self.nodes, self._node_calc_deps, snap_groups)
        self._root_in_nodes = any(node is root for node in self.nodes)

        # The Variables of the view are collected, which it owns, and who writes each derived one is recorded. Two Variables of one name,
        # two calculators computing one output, a parameter computed outside JAX, and an expression reading an output nothing computes raise.
        # The Variables are collected in graph order, deduplicated by identity. Two distinct Variables with the same name are an error,
        # which sharing the instance fixes.
        params, seen_ids, seen_names = [], set(), set()
        for node in self.nodes:
            for param in self._node_var_deps[id(node)]:
                if id(param) not in seen_ids:
                    if param.name in seen_names:
                        raise ValueError(f'Variable {param.name!r} is owned by multiple nodes as distinct objects; pass the same Variable instance to both')
                    seen_ids.add(id(param))
                    seen_names.add(param.name)
                    params.append(param)
        self.params = VariableCollection(params)
        # The graph owns the Variables it reads, whose update (`param.update(...)`) invalidates it, as a calculator's does.
        take_ownership(self, self.params, self._context_id)

        self._derived_params = [param for param in self.params if param.derived]  # derived is True, 'marg' or 'best'

        # Who writes each derived parameter was decided over the whole build when it was traced (`_trace_graph`), so every view over it
        # agrees. Two calculators computing one output are an error, as the stored value would be that of whichever ran last.
        if ctx.duplicate_writers:
            raise ValueError(f'derived parameters computed by several calculators, whose stored value would be that of the last one '
                             f'evaluated: {ctx.duplicate_writers}')
        self._writers = ctx.writers
        # A calculator may set outputs it holds that the build gives another calculator to write (a carrier where the owner is in the
        # build). These writes are undone.
        self._foreign_outputs = {}
        for node in self.nodes:
            foreign = [param for param in self._node_var_deps[id(node)] if param.derived is True and param._writer is None
                       and self._writers.get(param.name, node) is not node]
            if foreign:
                self._foreign_outputs[id(node)] = foreign
        # The calculators that compute parameters (`derived=calculator`, the expressions' `_Expression`) run whenever their outputs are
        # injected rather than computed (the stage-i nodes of a solve), as an injection does not restore the parameters they write.
        self._writer_ids = {id(param._writer) for param in self.params if param._writer is not None}
        self._writer_ids |= {id(node) for node in self.nodes if isinstance(node, _Expression)}
        external_writers = sorted({type(node).__name__ for node in self.nodes if id(node) in self._writer_ids and node._is_external})
        if external_writers:
            raise ValueError(f'{external_writers} compute parameters (derived=calculator) but are evaluated outside JAX, which cannot write '
                             f'them back; compute them in a JAX calculator')
        # An expression reading an output that no calculator of the graph computes would read a value that never moves, which raises.
        unread = [f"{node._param.name}'s expression reads {param.name}" for node in self.nodes if isinstance(node, _Expression)
                  for param in self._node_var_deps[id(node)] if param.derived is True and param._writer is None
                  and not any(held is param for dep in self._node_calc_deps[id(node)] for held in self._node_var_deps[id(dep)])]
        if unread:
            raise ValueError(f'{"; ".join(unread)}, which no calculator of the graph computes: hold the calculator computing it in the graph, '
                             f'or read the output through it (depends={{"calculator": calculator}}, "calculator.<output>")')
        # Each node has a cache state, keyed by its id.
        self._node_states = {id(node): {'last_params': None, 'was_called': False, 'last_result': None,
                                        'dep_result': None, 'call_result': None, 'last_dep_args': None}
                             for node in self.nodes}

        # The structure of every node's outputs is recorded, and each external node (``_is_external = True``) is given the functions running
        # it through :func:`jax.pure_callback` (`external_functions`).

        def external_functions(node: Calculator, params_list: list, calc_deps: list, call_return, cache: dict, node_state: dict):
            """Return ``(fn_dep, fn_call, call_kind)``, the functions running the external *node* through :func:`jax.pure_callback`.

            *fn_dep* returns its ``tree_flatten`` children, which the nodes downstream read. *fn_call* returns its ``__call__`` return
            value, read when it is the root, and is ``None`` unless *call_kind* is ``'value'``: *call_kind* is ``'none'`` or ``'self'``
            when ``__call__`` returns ``None`` or the node itself. Their derivatives are those of the graph's function. *calc_deps* are
            the calculators whose outputs the node is handed: its dependencies and those it reads through them.

            The node runs again only when its parameters or the outputs it is handed differ from those of its previous run, in this
            graph or in another view over the same build: *cache* is the build's (``_CompileContext.external_caches``), so CAMB runs once
            per point however many views read it. The values are compared at each execution of the compiled program, which always calls
            the callback, as a flag set while tracing would be stale at every later execution. *node_state* is this view's, and tells the
            nodes downstream in it (eager mode) whether the outputs changed since this view last read them.
            """
            dep_schema = []
            for dep in calc_deps:
                dep_children_raw, dep_aux = dep.tree_flatten()
                dep_children_flat, dep_treedef = jax.tree_util.tree_flatten(dep_children_raw)
                dep_schema.append((dep, len(dep_children_flat), dep_treedef, dep_aux))

            own_children_raw, _ = node.tree_flatten()
            own_children, _ = jax.tree_util.tree_flatten(own_children_raw)
            dep_structs = tuple(jax.ShapeDtypeStruct(np.asarray(child).shape, np.asarray(child).dtype) for child in own_children)

            # __call__ may return None (outputs live in attributes) or self (the populated
            # node); neither carries a separate array output to marshal through pure_callback,
            # so no call-result callback is built and the pipeline handles them directly.
            if call_return is None:
                call_kind = 'none'
            elif call_return is node:
                call_kind = 'self'
            else:
                call_kind = 'value'

            def run_or_cache(own_params_tuple, dep_args):
                # The callbacks of one compiled program may run concurrently, and node() mutates the node the views share, hence the lock.
                with cache['lock']:
                    last_params = cache['last_params']
                    params_changed = last_params is None or any(not np.array_equal(value, last) for value, last in zip(own_params_tuple, last_params))
                    last_dep_args = cache['last_dep_args']
                    dep_args_changed = (last_dep_args is None or len(dep_args) != len(last_dep_args)
                                        or any(not np.array_equal(value, last) for value, last in zip(dep_args, last_dep_args)))
                    if params_changed or dep_args_changed:
                        cache['last_params'] = tuple(np.asarray(value) for value in own_params_tuple)
                        cache['last_dep_args'] = tuple(np.asarray(value) for value in dep_args)
                        for param, value in zip(params_list, own_params_tuple):
                            if getattr(param, '_call_fn', None) is None:
                                param.value = np.asarray(value)
                            else:
                                param._value = np.asarray(value)   # a parameter computed by its expression's node takes the value it is handed
                        offset = 0
                        for dep, nchildren, dep_treedef, dep_aux in dep_schema:
                            dep.__dict__.update(dep.__class__.tree_unflatten(dep_aux, jax.tree_util.tree_unflatten(dep_treedef, list(dep_args[offset:offset + nchildren]))).__dict__)
                            offset += nchildren
                        # See the external nodes in `_run_graph`. node_state['is_tracing'] (not a plain node attribute) is what survives from trace
                        # time to this actual (deferred) callback invocation; it is exposed as a node attribute now, right before node() runs, so
                        # that __call__ can read self._is_tracing.
                        node._is_tracing = node_state.get('is_tracing', False)
                        call_result = node()
                        cache['dep_result'] = tuple(np.asarray(leaf) for leaf in jax.tree_util.tree_leaves(node.tree_flatten()[0]))
                        cache['call_result'] = call_result
                        cache['generation'] += 1
                    # the nodes downstream in this view run again when the outputs changed since it last read them, here or in another view
                    node_state['was_called'] = node_state.get('generation') != cache['generation']
                    node_state['generation'] = cache['generation']
                    return cache['dep_result'], cache['call_result']

            def dep_callback(own_params_tuple, *dep_args):
                return run_or_cache(own_params_tuple, dep_args)[0]

            def call_callback(own_params_tuple, *dep_args):
                call_result = run_or_cache(own_params_tuple, dep_args)[1]
                if isinstance(call_result, tuple):
                    return tuple(np.asarray(result) for result in call_result)
                return np.asarray(call_result)

            def pure_callback_function(callback, result_struct):
                def fn(own_params_tuple, dep_attr_flat):
                    return jax.pure_callback(callback, result_struct, own_params_tuple, *dep_attr_flat, vmap_method='sequential')
                return fn

            fn_dep = pure_callback_function(dep_callback, dep_structs)
            if call_kind != 'value':
                return fn_dep, None, call_kind
            if isinstance(call_return, tuple):
                call_structs = tuple(jax.ShapeDtypeStruct(np.asarray(result).shape, np.asarray(result).dtype) for result in call_return)
            else:
                call_structs = (jax.ShapeDtypeStruct(np.asarray(call_return).shape, np.asarray(call_return).dtype),)
            call_result_struct = call_structs[0] if len(call_structs) == 1 else call_structs
            return fn_dep, pure_callback_function(call_callback, call_result_struct), call_kind

        self._tree_own_aux = []
        self._tree_own_treedef = []
        self._fn_dep = []
        self._fn_call = []
        self._ext_n_children = {}
        self._ext_call_kind = {}  # maps id(node) to 'value', 'none' or 'self', for the external roots
        # The calculators whose outputs an external node is handed: its dependencies, and those it reads through them (`recording_reads` in `_build_graph`).
        self._ext_reads = {}
        self._records = ctx.records
        for node in self.nodes:
            # The structure of its outputs is the one the build's abstract pass recorded (the calculators hold no outputs after it), else
            # the one the node holds, as an external node's, and every node's in an eager build.
            children_raw, aux = node_outputs(node, ctx.records)
            children_flat, treedef = jax.tree_util.tree_flatten(children_raw)
            self._tree_own_aux.append(aux)
            self._tree_own_treedef.append(treedef)
            if node._is_external:
                self._ext_n_children[id(node)] = len(children_flat)
                calc_deps = self._ext_reads[id(node)] = self._node_calc_deps[id(node)] + ctx.external_reads.get(id(node), [])
                call_return = ctx.call_returns[id(node)]
                # The cache holds the outputs at the inputs it last ran at, and is shared by every view over the build, so a hit in one is a
                # hit in the others.
                cache = ctx.external_caches.setdefault(id(node), dict(lock=threading.Lock(), generation=0, last_params=None, last_dep_args=None,
                                                                      dep_result=None, call_result=None))
                dep_function, call_function, call_kind = external_functions(node, self._node_var_deps[id(node)], calc_deps, call_return, cache,
                                                                            self._node_states[id(node)])
                self._fn_dep.append(dep_function)
                self._fn_call.append(call_function)
                self._ext_call_kind[id(node)] = call_kind
            else:
                self._fn_dep.append(None)
                self._fn_call.append(None)

        # The parameters feeding an external node, directly, through other calculators, or through the graphs a calculator runs (a
        # Posterior's), are differentiated by finite differences (``_fd_params``), and the others by JAX's automatic differentiation
        # (``_jax_params``).
        downstream_of = defaultdict(list)
        for node in self.nodes:
            for dep in self._node_calc_deps[id(node)]:
                downstream_of[id(dep)].append(node)

        def names_feeding(selected):
            """Return the names of the parameters feeding, directly or through other calculators, a node for which *selected* is true."""
            reach = set()
            for node in reversed(self.nodes):
                if selected(node) or any(id(downstream) in reach for downstream in downstream_of[id(node)]):
                    reach.add(id(node))
            return {param.name for node in self.nodes if id(node) in reach for param in self._node_var_deps[id(node)]}

        fd_param_names = names_feeding(lambda node: node._is_external)
        # A calculator running graphs of its own (a Posterior, over its likelihood) may run their nodes outside the custom JVP of those
        # graphs (the stage-i pre-pass of a solve): the parameters they differentiate by finite differences are this graph's too.
        fd_param_names |= {name for graph in self._inner_graphs for name in graph._fd_names}
        self._fd_params = [param for param in self.params if param.name in fd_param_names]
        self._jax_params = [param for param in self.params if param.name not in fd_param_names]
        self._fd_names = [param.name for param in self._fd_params]
        self._jax_names = [param.name for param in self._jax_params]
        # The parameters feeding a calculator without forward-mode derivatives, for `differentiate`.
        self._reverse_names = names_feeding(lambda node: not node._has_forward_mode) | {name for graph in self._inner_graphs for name in graph._reverse_names}

        # The graph's function of the parameters, ``(fd_params_tuple, jax_params_tuple) -> (return_val, derived_dict, ext_outputs_flat)``,
        # with a custom JVP. The parameters feeding an external node (``_fd_params``) are differentiated by finite differences over the
        # full graph, which costs as many evaluations of the graph as the stencils of all of them have points. The other parameters
        # (``_jax_params``) are differentiated by forward-mode automatic differentiation through the JAX calculators, with the outputs of
        # the external nodes frozen at their primal values.
        from .differentiation import _fd_direct_wrap
        # The function holds the graph weakly: a graph nobody refers to is collected at once, and so leaves the sets owning its nodes
        # (`take_ownership` above), where the next build over them would supersede it and advance the settings version for nothing.
        run_graph = weakref.WeakMethod(self._run_graph)
        fd_params, fd_names, jax_names = self._fd_params, self._fd_names, self._jax_names

        # The settings (desilike.context) are read when the graph is traced, from a stack a kernel's objective pushes around its call. The
        # JVP rule is not always traced within that call. Differentiating a jit of the objective (jax.grad(jax.jit(f))) runs it once the
        # jit's trace has returned and the stack is popped, and the rule then built the posterior with the default (hard) constraints,
        # whose penalty has no derivative (the gradient of the soft emulator-box penalty was measured to be lost). The settings active at
        # the call are therefore passed along as a non-differentiable argument and made active again in the rule.
        @functools.partial(jax.custom_jvp, nondiff_argnums=(0,))
        def call_fn_in_context(active_settings, fd_params_tuple, jax_params_tuple):
            params = {**dict(zip(fd_names, fd_params_tuple)), **dict(zip(jax_names, jax_params_tuple))}
            with use_settings(*active_settings):
                return run_graph()(params)

        def call_fn(fd_params_tuple, jax_params_tuple):
            return call_fn_in_context(active_settings(), fd_params_tuple, jax_params_tuple)

        def call_fn_jvp(settings, primals, tangents):
            with use_settings(*settings):
                fd_primals, jax_primals = primals
                fd_tangents, jax_tangents = tangents

                # The value comes first, with the tangent of jax_params from forward-mode AD through the JAX calculators. With no fd_param
                # (no external node reads a parameter, even through another calculator), one trace gives the value and the tangent, where
                # a separate call for the value would trace every JAX calculator twice per gradient. Otherwise the value comes from the
                # graph's own function, whose rule differentiates the external nodes by finite differences, as a derivative of this rule
                # (a Hessian) requires: in one trace with the tangent, its tangent would reach their pure_callback. The tangent then comes
                # from the JAX calculators alone, with the external outputs frozen.
                differentiated = jax_names and any(not isinstance(tangent, SymbolicZero) for tangent in jax_tangents)
                jax_tangents_concrete = tuple(jnp.zeros_like(value) if isinstance(tangent, SymbolicZero) else tangent
                                              for value, tangent in zip(jax_primals, jax_tangents))
                if differentiated and not fd_names:
                    run = lambda jax_values: run_graph()(dict(zip(jax_names, jax_values)))
                    (primal_val, primal_derived, primal_ext), (tangent_val, tangent_derived, _) = jax.jvp(run, (jax_primals,), (jax_tangents_concrete,))
                else:
                    primal_val, primal_derived, primal_ext = call_fn_in_context(settings, fd_primals, jax_primals)
                    tangent_val = jax.tree_util.tree_map(jnp.zeros_like, primal_val)
                    tangent_derived = jax.tree_util.tree_map(jnp.zeros_like, primal_derived)
                    if differentiated:
                        run = lambda jax_values: run_graph()({**dict(zip(fd_names, fd_primals)), **dict(zip(jax_names, jax_values))}, ext_flat=primal_ext)
                        _, (tangent_val, tangent_derived, _) = jax.jvp(run, (jax_primals,), (jax_tangents_concrete,))

                # The finite-difference tangent of fd_params is added next. The stencil of :func:`_fd_direct_wrap` makes a call of the full
                # graph per node per scalar element of each fd_param, and within a step of a hard prior limit its nodes are moved inside
                # it, with the weights of the derivative at the point. return_val may be any pytree (an array, None for a root run for its
                # side effects, or the node itself), so all arithmetic goes through tree_map. With ``symbolic_zeros=True``, the parameters
                # not differentiated are skipped, which avoids needless evaluations of the graph and never moves a fixed parameter out of
                # its valid domain (a negative neutrino mass).
                for param_idx, param in enumerate(fd_params):
                    if isinstance(fd_tangents[param_idx], SymbolicZero):
                        continue
                    fd_eps = param.fd.eps
                    if fd_eps is None and getattr(param, 'ref', None) is not None:
                        fd_eps = param.ref.std()
                    offsets, coeffs = _fd_stencil(1, param.fd.acc)

                    def evaluate(values, index=param_idx):
                        shifted = list(fd_primals)
                        shifted[index] = values[fd_names[index]]
                        value, derived, _ = call_fn_in_context(settings, tuple(shifted), jax_primals)
                        return value, derived

                    derivative = _fd_direct_wrap(evaluate, fd_names[param_idx], offsets, coeffs, fd_eps, 1,
                                                 prior_limits=param.prior.limits if param.prior is not None else None)({fd_names[param_idx]: fd_primals[param_idx]})
                    # The derivative carries the parameter's axes last (an array parameter), and they are contracted with its tangent.
                    tangent = jnp.asarray(fd_tangents[param_idx])
                    tangent_val, tangent_derived = jax.tree_util.tree_map(lambda total, value: total + jnp.tensordot(value, tangent, axes=tangent.ndim),
                                                                          (tangent_val, tangent_derived), derivative)

                tangent_out = (tangent_val, tangent_derived, tuple(jnp.zeros_like(ext_output) for ext_output in primal_ext))
                return (primal_val, primal_derived, primal_ext), tangent_out

        call_fn_in_context.defjvp(call_fn_jvp, symbolic_zeros=True)
        self._call_fn = call_fn

    # Running the graph: `_run_graph` walks the nodes, and runs each as a member of a snap group, an injected stage-i node, an external node,
    # or a JAX calculator, traced or eager.

    def _run_graph(self, params, ext_flat=None, stage_i_ids=frozenset(), stage_i_flat=None, skip_ids=frozenset(), output_override=None):
        """Run the graph and return its value, its derived parameters and the outputs of its external nodes.

        A caller (:meth:`Posterior.__call__`) may call it directly, bypassing the custom JVP of the graph's function, so that JAX traces
        through the stage-ii sub-graph natively.

        Parameters
        ----------
        params : dict
            The value of every parameter of the graph.
        ext_flat : tuple, optional
            The outputs of the external nodes, which are then not called, as in the run of the JAX sub-graph that differentiates the
            parameters feeding JAX calculators only. By default, the external nodes run through :func:`jax.pure_callback`.
        stage_i_ids : frozenset, optional
            The ids of the nodes whose outputs *stage_i_flat* gives (analytic marginalisation). These nodes are not called and their
            outputs are injected, but their parameters are still set, so that the nodes downstream read them through ``.value``.
        stage_i_flat : tuple, optional
            The precomputed leaves of the nodes of *stage_i_ids*, one block per node (its ``tree_flatten`` leaves, then the values of the
            outputs it sets on the Variables it holds), in graph order.
        skip_ids : frozenset, optional
            The ids of the nodes that are neither called nor injected, as in the stage-i pre-pass, which runs only the stage-i nodes of
            the likelihood's graph.
        output_override : Callable, optional
            The function called instead of the graph's output function to give the return value, as in the stage-i pre-pass, which
            returns the stage-i leaves.

        Returns
        -------
        return_val : object
            The graph's return value.
        derived_dict : dict
            The value of each derived parameter, solved ones included.
        ext_outputs_flat : tuple
            The flattened outputs of the external nodes.
        """
        def call_restoring_foreign(node):
            # The node is called, and the outputs it sets that the build gives another calculator to write are restored.
            foreign = [(param, param._value) for param in self._foreign_outputs.get(id(node), ())]
            result = node()
            for param, value in foreign:
                param._value = value
            return result

        is_tracing = any(isinstance(params[param.name], jax.core.Tracer) for param in self.params)
        if is_tracing:
            saved_param_values = {param.name: param._value for param in self.params}
            saved_node_dicts = {id(node): dict(node.__dict__) for node in self.nodes}
        injected = stage_i_ids if stage_i_flat is not None else frozenset()
        ext_collected = []
        result = root_result = None
        root_results = {}
        ext_flat_offset = 0
        stage_i_offset = 0
        snapped = set()
        snapping = is_tracing and current_snap()

        for node_idx, node in enumerate(self.nodes):
            if id(node) in skip_ids or id(node) in snapped:
                continue
            plan = self._snap_plan_of.get(id(node), None) if snapping else None
            if plan is not None and id(node) not in injected:
                # Members are contiguous (`snap_order` in `__init__`), and this is the first of them not run yet. The members of its snap
                # group that this call neither skips nor injects and that have not run yet run as one ``jax.vmap`` call per set of members
                # fixing the same parameters (``fixed`` may select another code path). A member alone in its set is left to run on its own.
                parts = {}
                for member_idx, member in enumerate(plan['members']):
                    if id(member) in skip_ids or id(member) in snapped or id(member) in injected:
                        continue
                    fixed = tuple(bool(getattr(plan['params'][member_idx][param_idx], 'fixed', False)) for param_idx in plan['inputs'])
                    parts.setdefault(fixed, []).append(member)
                for members in parts.values():
                    if len(members) < 2:
                        continue
                    for member in members:
                        member._is_tracing = is_tracing
                    # The members run as one vmapped call of the first one, the template, and each member's outputs are written onto it.
                    template = members[0]
                    index = [next(member_idx for member_idx, other in enumerate(plan['members']) if other is member) for member in members]
                    template_params = plan['params'][index[0]]
                    stacked_params = tuple(jnp.stack([jnp.asarray(params[plan['params'][member_idx][param_idx].name]) for member_idx in index])
                                           for param_idx in plan['inputs'])
                    batched_deps = []
                    for dep_plan in plan['deps']:
                        if dep_plan is None:
                            continue
                        deps, dep_treedef, dep_aux = dep_plan
                        leaves = [jax.tree_util.tree_leaves(deps[member_idx].tree_flatten()[0]) for member_idx in index]
                        batched_deps.append((deps[index[0]], dep_treedef, dep_aux,
                                             tuple(jnp.stack([jnp.asarray(leaf) for leaf in column]) for column in zip(*leaves))))
                    # The snap children that differ across the members are batched, the others are the template's own, which it gets back
                    # afterwards.
                    own_children = template.snap_flatten()[0]
                    own_leaves = jax.tree_util.tree_leaves(own_children)
                    batched_children = tuple(jnp.asarray(stacked[np.asarray(index)]) for stacked in plan['children_stacked'] if stacked is not None)
                    output_params = [template_params[param_idx] for param_idx in plan['outputs']]
                    saved_outputs = [(param, param._value) for param in output_params]
                    saved_dicts = [(saved_node, dict(saved_node.__dict__)) for saved_node in [template] + [dep for dep, *_ in batched_deps]]

                    def member_call(param_values, dep_leaves, children_values):
                        children_values = iter(children_values)
                        member_leaves = [own_leaf if stacked is None else next(children_values) for own_leaf, stacked in zip(own_leaves, plan['children_stacked'])]
                        template.snap_unflatten(jax.tree_util.tree_unflatten(plan['children_treedef'], member_leaves))
                        for param_idx, value in zip(plan['inputs'], param_values):
                            template_params[param_idx].value = value
                        for (dep, dep_treedef, dep_aux, _), leaves in zip(batched_deps, dep_leaves):
                            proxy = dep.__class__.tree_unflatten(dep_aux, jax.tree_util.tree_unflatten(dep_treedef, list(leaves)))
                            dep.__dict__.update(proxy.__dict__)
                        template()
                        return tuple(jax.tree_util.tree_leaves(template.tree_flatten()[0])), tuple(jnp.asarray(param._value) for param in output_params)

                    try:
                        # With `_checkpoint`, the batched call's intermediates are recomputed in the backward pass rather than stored.
                        call = jax.checkpoint(member_call) if getattr(template, '_checkpoint', False) else member_call
                        leaves, written = jax.vmap(call, axis_size=len(members))(stacked_params, tuple(leaves for *_, leaves in batched_deps),
                                                                                 batched_children)
                    finally:
                        template.snap_unflatten(own_children)
                        for saved_node, saved in saved_dicts:
                            saved_node.__dict__.clear()
                            saved_node.__dict__.update(saved)
                        for param_idx in plan['inputs']:
                            template_params[param_idx].value = params[template_params[param_idx].name]
                        for param, value in saved_outputs:
                            param._value = value
                    for batch_idx, member in enumerate(members):
                        children = jax.tree_util.tree_unflatten(plan['treedef'], [leaf[batch_idx] for leaf in leaves])
                        proxy = member.__class__.tree_unflatten(plan['aux'], children)
                        member.__dict__.update(proxy.__dict__)
                        member_params = plan['params'][index[batch_idx]]
                        for param_idx in plan['inputs']:
                            member_params[param_idx].value = params[member_params[param_idx].name]
                        # Only the outputs this member writes are set, not those the build gives another calculator.
                        member_written = {id(param) for param in member_params
                                          if param.derived is True and param._writer is None and self._writers.get(param.name) is member}
                        for param_idx, value in zip(plan['outputs'], written):
                            if id(member_params[param_idx]) in member_written:
                                member_params[param_idx]._value = value[batch_idx]
                    for member in members:
                        self._node_states[id(member)]['was_called'] = True
                    snapped.update(id(member) for member in members)
                if id(node) in snapped:
                    continue
            # Every node is told whether the graph is traced, not only the external ones. A node calling a library outside JAX
            # directly, rather than through a pure_callback of its own, follows the same contract as an external node (raise when
            # evaluated eagerly, NaN when traced), and only this loop sees whether the graph is traced. External nodes also keep the
            # flag in their `node_state`, because their callback runs after this loop has finished.
            node._is_tracing = is_tracing
            var_deps = self._node_var_deps[id(node)]
            # The outputs the node sets on the Variables it holds, those ``derived=True`` (as sigma8) that the build gives it to write.
            written_outputs = [param for param in var_deps if param.derived is True and param._writer is None and self._writers.get(param.name) is node]
            is_root = node is self.root or id(node) in self._root_ids
            inject = id(node) in injected
            if inject and id(node) in self._writer_ids:
                # a calculator that computes parameters runs again, and its block of stage_i_flat is passed over
                stage_i_offset += self._tree_own_treedef[node_idx].num_leaves + len(written_outputs)
                inject = False
            if inject:
                # Its precomputed outputs, its block of *stage_i_flat*, are written onto it instead of calling it. Its parameters are set, so
                # that the nodes downstream read them through ``.value``.
                for param in var_deps:
                    if getattr(param, '_call_fn', None) is None and param._writer is None:
                        param.value = params[param.name]
                nchildren = self._tree_own_treedef[node_idx].num_leaves
                children = jax.tree_util.tree_unflatten(self._tree_own_treedef[node_idx], list(stage_i_flat[stage_i_offset:stage_i_offset + nchildren]))
                node.__dict__.update(node.__class__.tree_unflatten(self._tree_own_aux[node_idx], children).__dict__)
                stage_i_offset += nchildren
                # The outputs it sets on the Variables it holds, which a calculator downstream may read (an expression of sigma8), are restored too.
                for param, value in zip(written_outputs, stage_i_flat[stage_i_offset:stage_i_offset + len(written_outputs)]):
                    param._value = value
                stage_i_offset += len(written_outputs)
                self._node_states[id(node)]['was_called'] = True
            elif node._is_external:
                # Its outputs are written onto it and collected in *ext_collected*: those given to the run of the JAX sub-graph (frozen), or
                # else those its jax.pure_callback returns. Its __call__ runs inside pure_callback, where values are always concrete, and
                # cannot see whether the graph running it is traced. The flag is therefore written into the node's persistent node_state,
                # which the callback reads right before calling the node, and not onto the node: jax.pure_callback calls the node when the
                # program executes, after this run and its restore, which would have erased a `node._is_tracing` set here.
                nchildren = self._ext_n_children[id(node)]
                self._node_states[id(node)]['is_tracing'] = is_tracing
                treedef, aux = self._tree_own_treedef[node_idx], self._tree_own_aux[node_idx]
                if ext_flat is not None:
                    # in the run of the JAX sub-graph, the external node's outputs are frozen
                    frozen = list(ext_flat[ext_flat_offset:ext_flat_offset + nchildren])
                    node.__dict__.update(node.__class__.tree_unflatten(aux, jax.tree_util.tree_unflatten(treedef, list(frozen))).__dict__)
                    ext_collected.extend(frozen)
                else:
                    own_params_tuple = tuple(jnp.asarray(param._value if param._writer is not None or getattr(param, '_call_fn', None) is not None
                                                         else params[param.name]) for param in var_deps)
                    dep_attr_flat = tuple(leaf for dep in self._ext_reads[id(node)] for leaf in jax.tree_util.tree_leaves(dep.tree_flatten()[0]))
                    # fn_dep is always called, to collect the tree_flatten children into ext_collected.
                    raw_dep = self._fn_dep[node_idx](own_params_tuple, dep_attr_flat)
                    node.__dict__.update(node.__class__.tree_unflatten(aux, jax.tree_util.tree_unflatten(treedef, list(raw_dep))).__dict__)
                    ext_collected.extend(raw_dep)
                    if is_root and self.output is None:
                        kind = self._ext_call_kind[id(node)]
                        if kind == 'none':
                            result = None
                        elif kind == 'self':
                            result = node  # the node was populated by tree_unflatten
                        else:
                            result = self._fn_call[node_idx](own_params_tuple, dep_attr_flat)  # reuses the cached computation of fn_dep
                ext_flat_offset += nchildren
            elif is_tracing:
                for param in var_deps:
                    if getattr(param, '_call_fn', None) is None and getattr(param, 'derived', None) is not True:
                        param.value = params[param.name]
                # A node with `_checkpoint` (class or instance) is rematerialised in the backward pass, unless it is the root, whose return
                # value is the graph's, or a node computing derived parameters, which are read off its attributes.
                if getattr(node, '_checkpoint', False) and not is_root and not any(getattr(param, 'derived', None) is True for param in var_deps):
                    # The node runs under jax.checkpoint, as a pure function of its parameter values and its dependencies' outputs, and its
                    # outputs are written onto it as an injected stage-i node's are (``tree_unflatten``). Its intermediates are recomputed in
                    # the backward pass rather than stored, which costs about one more forward evaluation of the node and saves the memory of
                    # all but its outputs.
                    calc_deps = self._node_calc_deps[id(node)]
                    own_params = [param for param in self._node_var_deps[id(node)] if getattr(param, '_call_fn', None) is None
                                  and getattr(param, 'derived', None) is not True]
                    dep_outputs = [dep.tree_flatten() for dep in calc_deps]
                    dep_treedefs = [jax.tree_util.tree_structure(children) for children, _ in dep_outputs]
                    dep_leaves = tuple(tuple(jax.tree_util.tree_leaves(children)) for children, _ in dep_outputs)
                    saved_dicts = [(saved_node, dict(saved_node.__dict__)) for saved_node in [node] + list(calc_deps)]
                    saved_values = [(param, param.value) for param in own_params]

                    def node_call(param_values, leaves_per_dep):
                        for param, value in zip(own_params, param_values):
                            param.value = value
                        for dep, treedef, (_, aux), leaves in zip(calc_deps, dep_treedefs, dep_outputs, leaves_per_dep):
                            proxy = dep.__class__.tree_unflatten(aux, jax.tree_util.tree_unflatten(treedef, list(leaves)))
                            dep.__dict__.update(proxy.__dict__)
                        node()
                        return tuple(jax.tree_util.tree_leaves(node.tree_flatten()[0]))

                    try:
                        leaves = jax.checkpoint(node_call)(tuple(value for _, value in saved_values), dep_leaves)
                    finally:
                        for saved_node, saved in saved_dicts:
                            saved_node.__dict__.clear()
                            saved_node.__dict__.update(saved)
                        for param, value in saved_values:
                            param.value = value
                    children = jax.tree_util.tree_unflatten(self._tree_own_treedef[node_idx], list(leaves))
                    node.__dict__.update(node.__class__.tree_unflatten(self._tree_own_aux[node_idx], children).__dict__)
                else:
                    result = call_restoring_foreign(node)
                self._node_states[id(node)]['was_called'] = True
            else:
                # The node is called if its parameters, the settings, or the outputs of one of its dependencies changed since its last call;
                # else what its last call returned is returned.
                node_state = self._node_states[id(node)]
                # Derived parameters are outputs that node() computes. Seeding them from the input dict would overwrite the value the node
                # has just produced, and leave the stale input value standing on a second run.
                free_params = [param for param in var_deps if getattr(param, '_call_fn', None) is None and getattr(param, 'derived', None) is not True]
                own_params_np = np.concatenate([np.ravel(params[param.name]) for param in free_params]) if free_params else np.array([])
                dep_was_called = any(self._node_states[id(dep)]['was_called'] for dep in self._node_calc_deps[id(node)])
                params_changed = node_state['last_params'] is None or not np.array_equal(own_params_np, node_state['last_params'])
                # A node also reads priors and constraint settings, which override() changes without changing any parameter value.
                settings_changed = node_state.get('last_settings_version', None) != _settings_version()
                if not (dep_was_called or params_changed or settings_changed):
                    node_state['was_called'] = False
                    result = node_state['last_result']
                else:
                    for param in free_params:
                        param.value = params[param.name]
                    result = call_restoring_foreign(node)
                    # The node's __call__ may have set self.<name> to the computed value, replacing the Parameter, and that value is written
                    # back into param._value so that callers can read it.
                    for param in written_outputs:
                        output_value = node.__dict__.get(param.name)
                        if output_value is not None and not isinstance(output_value, Variable):
                            param._value = np.asarray(output_value)
                    node_state['last_params'] = own_params_np
                    node_state['last_settings_version'] = _settings_version()
                    node_state['last_result'] = result
                    # The output-function result of the root node is cached, so that several CompiledGraph instances sharing the node do not
                    # return stale live attributes.
                    if node is self.root and self.output is not None:
                        node_state['last_output'] = self.output()
                    node_state['was_called'] = True
            if id(node) in self._root_ids:
                root_results[id(node)] = result
            if node is self.root:
                root_result = result

        # The cached output value is used when available, so that live attributes updated by another CompiledGraph sharing the node
        # are not returned.
        root_state = self._node_states.get(id(self.root))
        if (output_override is None and self.output is not None and root_state is not None
                and 'last_output' in root_state and not root_state.get('was_called', True)):
            return_val = root_state['last_output']
        else:
            effective_output = output_override if output_override is not None else self.output
            if effective_output is not None:
                return_val = effective_output()
            elif self._root_ids:
                return_val = tuple(root_results.get(id(node)) for node in self.root)
            else:
                # the nodes evaluating the values given to the build (`derived=`) run after the root
                return_val = root_result if self._root_in_nodes else result
        # The derived (and solved) values are read before the restore below sets _value back to its value before the call.
        derived_dict = {param.name: param._value for param in self._derived_params}
        ext_flat_out = tuple(ext_collected)

        if is_tracing:
            for node in self.nodes:
                node.__dict__.clear()
                node.__dict__.update(saved_node_dicts[id(node)])
            for param in self.params:
                param._value = saved_param_values[param.name]
            # The shallow restore of the dicts above cannot undo in-place changes of nested mutable objects (a cosmoprimo _results
            # dict written during __call__ with traced inputs). last_params is therefore reset for every node but the external ones,
            # so that the next eager call runs them again and overwrites any state escaped from the trace (tracers trapped in nested
            # attributes included). External nodes keep their cache, because their attributes are always set from the concrete
            # outputs of pure_callback, never from traced values. Their cache thus stays valid after the trace of stage ii, and the
            # graphs sharing a node (a CosmoprimoCosmology shared across groups) find it.
            for node in self.nodes:
                if not node._is_external:
                    self._node_states[id(node)]['last_params'] = None

        return return_val, derived_dict, ext_flat_out

    # Ownership, validity, and the call.

    def release(self):
        """Give up ownership of this graph's nodes, without invalidating this graph.

        It is rarely needed, because reconfiguring a node invalidates its owners by itself, and a graph nobody refers to is collected.
        It frees the nodes of a graph that something still holds (a notebook's ``Out[7]``, a profiler).
        """
        for node in self.nodes + list(self.params):
            if node._owners is not None:
                node._owners.discard(self)

    def _check_names(self, names):
        """Raise on any parameter name this graph does not have.

        A name that is not a parameter of the graph would otherwise be dropped in silence, with the parameter left at its default, and
        the pipeline would still run and return a plausible number, for another function than the caller asked for. Derived and solved
        names are accepted, because they are Variables of the graph, and the marginalisation writes solved values back into the dict it
        passes on.

        Callers holding a superset of the graph's parameters (the prior sub-graph, a marginalisation group, a component of a sum) must
        filter them before calling, and not rely on the graph to drop the extras.
        """
        unknown = [name for name in names if name not in self.params]
        if not unknown:
            return
        available = self.params.names()
        detail = []
        for name in unknown:
            close = difflib.get_close_matches(name, available, n=3, cutoff=0.5)
            detail.append(repr(name) + (f' (did you mean {close}?)' if close else ''))
        listed = '; '.join(detail)
        roots_name = ' + '.join(type(node).__name__ for node in (self.root if isinstance(self.root, (list, tuple)) else [self.root]))
        raise ValueError(f'{roots_name} pipeline has no parameter {listed}. It would otherwise be silently '
                         f'ignored and the parameter left at its default. Available: {sorted(available)}')

    def __call__(self, *args, return_derived=False, **kwargs):
        """Evaluate the graph at the given parameters.

        The call is a pure function of the parameters, compatible with :func:`jax.jit`, :func:`jax.vmap` and :func:`jax.grad` in the
        dict form only (fix *return_derived* with a lambda or :func:`functools.partial` before passing the graph to jit or vmap).

        Parameters
        ----------
        *args : tuple
            Without an *input* callable given to :func:`build`, the parameter dict ``{name: value}``, if any. With one, the pytree
            passed to *input*, then the parameter dict, if any.
        return_derived : bool, default=False
            Whether to return the derived parameters too (keyword-only).
        **kwargs : dict
            The values of some parameters, which take precedence over the parameter dict. The parameters given neither way take their
            current values.

        Returns
        -------
        return_val : object
            The graph's return value.
        derived_dict : dict
            The value of each derived parameter, returned with ``return_derived=True`` only.

        Notes
        -----
        The calling conventions are the following, without an *input* callable::

            graph(params_dict)          # an explicit {name: value} dict
            graph(**overrides)          # some parameters given, the others at their current values
            graph()                     # every parameter at its current value

        and with an *input* callable, which is called for its side effects only (its return value is ignored)::

            graph(pytree)               # input(pytree), then the parameters at their current values (or given as keywords)
            graph(pytree, params_dict)  # input(pytree), then an explicit dict
            graph(pytree, **overrides)  # input(pytree), then some parameters given

        The keyword form is a convenience for eager calls. A name the graph does not have raises :exc:`ValueError` in either form, rather
        than being dropped with the parameter left at its default. Callers that hold a superset of the parameters (the prior sub-graph,
        a marginalisation group, one component of a sum) filter them first, as :meth:`Posterior.__call__` does.

        A traced call restores the parameters' ``.value`` attributes, and the calculators' attributes, to what they were on entry, so
        that no tracer outlives its trace. An eager call restores nothing, and the tree reflects the evaluation that has just run (the
        parameters at the values passed, the computed outputs readable on the nodes).
        """
        # A graph superseded by another build over its nodes, or one of whose nodes was reconfigured, refuses to run. The nodes are shared
        # and a build writes their setup (`__post_init__`) onto them in place, so such a graph would otherwise compute, in silence, on
        # someone else's configuration.
        invalid = next((graph._invalid for graph in [self, *self._inner_graphs] if graph._invalid is not None), None)
        if invalid is not None:
            raise RuntimeError(
                f'{" + ".join(type(node).__name__ for node in (self.root if isinstance(self.root, (list, tuple)) else [self.root]))} graph is no longer valid: {invalid}. '
                f'Build it again, or build the other one on `copy(...)` of the tree to keep both.')
        if self.input is not None:
            self.input(args[0] if args else None)
            params = args[1] if len(args) > 1 else None
        else:
            params = args[0] if args else None
        # The current values are kept, as the defaults and for the restore after the call. Whether the call is traced decides the
        # restore, not whether a parameter is derived. A traced value must not outlive its trace, whatever it is attached to, and an eager
        # one is the result the caller has just asked for, whatever it is attached to (see the `finally` below).
        all_saved = {param.name: param._value for param in self.params}
        # Unknown names are rejected before the merge, in both calling conventions, because after it an unknown name cannot be told from
        # a legitimate one.
        if params is not None:
            self._check_names(params)
        if kwargs:
            self._check_names(kwargs)
        if params is None:
            params = dict(all_saved)
            params.update(kwargs)
        else:
            missing = {name: value for name, value in all_saved.items() if name not in params}
            params = {**params, **missing}
            if kwargs:
                params.update(kwargs)
        fd_params_tuple = tuple(jnp.asarray(params[name]) for name in self._fd_names)
        jax_params_tuple = tuple(jnp.asarray(params[name]) for name in self._jax_names)
        # A tracer among the inputs means every value this call writes onto a node is a tracer.
        is_tracing = any(isinstance(value, jax.core.Tracer) for value in params.values())
        # A traced call writes its outputs, and any cache a `__call__` fills, onto every calculator reachable from the roots, those a node
        # runs privately included (a Posterior's likelihood, reached through its constructor arguments).
        saved_states = [(node, dict(node.__dict__)) for node in walk(self.root)] if is_tracing else []
        try:
            return_val, derived_dict, _ = self._call_fn(fd_params_tuple, jax_params_tuple)
        finally:
            if is_tracing:
                # Nothing survives a trace. A tracer left on a node escapes into the next eager call, where using it raises
                # `UnexpectedTracerError` far from here (as measured across the profiler suite, from a derived Parameter a traced call
                # had written), and an eager call that finds its inputs unchanged reads the outputs the last call left. The values
                # themselves are not lost, as they are in `derived_dict`.
                for param in self.params:
                    param._value = all_saved[param.name]
                for node, state in saved_states:
                    node.__dict__.clear()
                    node.__dict__.update(state)
            # An eager call restores nothing. The tree reflects the evaluation that has just run, so that
            # `get_params(graph)['b1'].value` is what was passed, and a node's computed outputs (a derived Parameter, a `flattheory`
            # Variable) can be read. An operation that perturbs a parameter internally puts it back itself (see `differentiate`).
        if return_derived:
            return return_val, derived_dict
        return return_val


def get_params(node_or_graph, level=None, filter=None) -> VariableCollection:
    """Return the Variables of a calculator or of a compiled graph.

    For a :class:`CompiledGraph`, the parameters its build collected are returned (*level* is ignored). For a :class:`Calculator`,
    the tree as constructed is walked (no ``__call__``), and the Variables up to depth *level* are collected, with, transitively, those
    their derived expressions depend on, which are inputs of the graph as well, whose priors a :class:`Posterior` must include.

    Parameters
    ----------
    node_or_graph : Calculator, CompiledGraph
        The calculator, or the compiled graph, whose Variables are returned.
    level : int, default=None
        The maximum depth of calculator dependencies to walk, as the *level* argument of :func:`copy` and :func:`replace`. ``None``
        walks the full tree, and ``1`` the root and its direct dependencies only.
    filter : str, type, or callable, default=None
        The selection of the Variables to keep, one of the following.

        - A kind, ``'constraint'``, ``'parameter'`` or ``'variable'`` (all of them). For instance, ``filter='constraint'`` keeps the
          graph's :class:`~desilike.parameter.Constraint` nodes, whose ``value`` is the violation at the last eager call
          (``graph(params, return_derived=True)`` returns them per call).
        - A class, or a tuple of classes, which keeps the Variables that are instances of it.
        - A callable ``filter(variable) -> bool``.

    Returns
    -------
    VariableCollection
        The selected Variables.
    """
    if filter is not None:
        if isinstance(filter, str):
            kinds = {'constraint': Constraint, 'parameter': Parameter, 'variable': Variable}
            if filter not in kinds:
                raise ValueError(f'unknown kind {filter!r}; choose from {list(kinds)}, or pass a class or a callable')
            filter = kinds[filter]
        if isinstance(filter, type) or (isinstance(filter, tuple) and all(isinstance(item, type) for item in filter)):
            classes = filter
            keep = lambda variable: isinstance(variable, classes)
        elif callable(filter):
            keep = filter
        else:
            raise TypeError(f'filter must be a kind string, a class or a callable, not {type(filter).__name__}')
        return VariableCollection([param for param in get_params(node_or_graph, level=level) if keep(param)])
    if isinstance(node_or_graph, CompiledGraph):
        return node_or_graph.params

    def with_depends(params):
        """Return *params* with, transitively, the parameters their derived expressions depend on, each after its depends.

        The dependencies of a calculator holding an expression are parameters of the graph, inputs of the node evaluating the expression
        (:class:`_Expression`). If A has ``derived='B * 2'``, B comes before A, as in a built graph. A cycle in the depends raises.
        """
        ordered, visiting, visited = [], set(), set()

        def add(param):
            if id(param) in visited:
                return
            if id(param) in visiting:
                raise ValueError(f"Cycle detected in derived-parameter depends involving '{param.name}'")
            visiting.add(id(param))
            for dep in param._dependencies():
                if isinstance(dep, Variable):
                    add(dep)
            visiting.discard(id(param))
            visited.add(id(param))
            ordered.append(param)

        for param in params:
            add(param)
        return ordered

    ctx = _trace_graph(node_or_graph)
    nodes_in_scope = {id(node) for node in walk(node_or_graph, level=level)}
    result, seen_ids, seen_names = [], set(), set()
    for node in ctx.node_order:
        if id(node) not in nodes_in_scope:
            continue
        for dep in with_depends([dep for dep in ctx.node_deps.get(id(node), []) if isinstance(dep, Variable)]):
            if id(dep) not in seen_ids:
                if dep.name in seen_names:
                    raise ValueError(f'Variable {dep.name!r} appears as distinct objects in multiple nodes; pass the same instance')
                seen_ids.add(id(dep))
                seen_names.add(dep.name)
                result.append(dep)
    return VariableCollection(result)


def build(root: Calculator, output: Callable | None=None, input: Callable | None=None, derived: dict | None=None) -> CompiledGraph:
    """Build the graph of *root* and return it as a function of the parameters.

    The build finds the dependencies of every node in the tree as constructed (their public attributes), sets the nodes up
    (``__post_init__``) in dependency order, and runs the graph to record the structure of every calculator's outputs. It raises if
    ``__post_init__`` or ``__call__`` links a node to a calculator not declared at construction.

    Parameters
    ----------
    root : Calculator or list of Calculator
        The calculator whose graph is built. A list builds one graph over all of them, in which a node they share (a cosmology) is one
        node, run once per call. The graph then returns the tuple of their return values, unless *output* is given.
    output : Callable, optional
        The function called after the root (all of them, for a list) that gives the graph's return value.
    input : Callable, optional
        The function called with the first positional argument of the compiled graph's ``__call__`` before the graph runs, for its side
        effects only (to inject precomputed arrays into a shared calculator, for instance), whose return value is ignored. The parameter
        dict is then the *second* positional argument (or the current values and the keyword arguments, when it is omitted). With
        ``None`` (the default), the first positional argument is the parameter dict.
    derived : dict, optional
        The values chosen at fit time that the graph computes, as ``{name: function}``. Each *function*, called with no argument, reads
        the calculators it closes over (``lambda: cosmo.get('background.efunc', z=0.5)``) after *root* has run, at the point evaluated (in
        a Posterior's likelihood's graph, for a Posterior). Its value is the derived parameter *name* of the graph, which is returned with
        ``return_derived=True``, saved in the chains of a sampler, listed by ``get_params(graph)``, and given a prior by
        ``override(graph, prior=...)``. It runs in the build's trace too, so that what it asks a provider for is registered as a
        calculator's reads are. Values that belong to the model go in the model instead (``reparameterize``, ``Parameter(derived=...)``).

    Returns
    -------
    CompiledGraph
        The graph, a function of the parameters (see :meth:`CompiledGraph.__call__`).

    Notes
    -----
    The derived parameters of a call are returned with ``return_derived=True``, as in
    ``value, derived = graph(params, return_derived=True)``.

    Examples
    --------
    >>> graph = build(posterior, derived={'DM_over_rd': lambda: cosmo.get('background.comoving_transverse_distance', z=0.51)
    ...                                                         / cosmo.get('thermodynamics.rs_drag')})
    >>> logpdf, derived = graph(params, return_derived=True)   # derived['DM_over_rd']
    """
    derived_values = []
    if derived:
        roots = (list(root) if isinstance(root, (list, tuple)) else [root])
        computing = [node for node in roots if node._computes_its_parameters]
        if computing and len(roots) > 1:
            raise ValueError(f'derived= over {type(computing[0]).__name__}, which computes its parameters through a graph of its own, '
                             f'builds over it alone')
        taken = sorted(set(derived) & {param.name for param in get_params(root)})
        if taken:
            raise ValueError(f'{taken} name parameters of the tree already: give the values of derived= other names')
        after = computing[0].likelihood if computing else root
        derived_values = [_DerivedValue(after, name, function) for name, function in derived.items()]
    ctx = _build_graph(root, derived=derived_values)
    return CompiledGraph(root, ctx, output=output, input=input)


def _build_graph(root: Calculator, derived=()) -> '_CompileContext':
    """Trace the graph of *root*, set its nodes up (``__post_init__``) and run it, and return the context it fills.

    *derived* are the nodes evaluating the values given to the build (`_DerivedValue`). They are traced with *root* and run after it,
    or, for a root computing its parameters through a graph of its own (a Posterior), handed to that root (``_compile_context.derived_values``) for
    that graph.

    It is apart from :func:`build` so that :class:`Posterior` can build the context once and create several :class:`CompiledGraph`
    views over it, which share one build and one claim.

    A build runs no constructor. It takes the tree as it stands, sets it up (``__post_init__``) and traces it.
    """
    def check_links(nodes=None):
        """Raise if a node (of *nodes*, by default every node of the graph) is linked to a calculator the trace did not find. A node's
        links to other calculators are fixed at construction: one that `__post_init__` or `__call__` added or swapped in would run outside
        the graph, which neither orders it nor recomputes it."""
        for node in ctx.node_order if nodes is None else nodes:
            for value in _dependencies(node):
                for dep in _iter_node(value):
                    if isinstance(dep, Calculator) and id(dep) not in ctx.traced:
                        raise RuntimeError(f'{type(node).__name__} is linked to the Calculator {type(dep).__name__!r} after its construction; '
                                           'declare every Calculator dependency in __init__')

    def watched_class(cls):
        """Return the subclass of the calculator class *cls* that a calculator wears while a build watches the reads of its outputs and the
        names it assigns (``_watched_reads``, ``_watched_assignments``)."""
        if cls not in _watched_classes:

            def __getattribute__(self, name, _cls=cls):
                watch = _watched_reads.get(id(self))
                if watch is not None and name in watch[0]:
                    _, reader, recorded = watch
                    if recorded is None:
                        raise ValueError(f'{reader}.__call__ read {name!r} of {_cls.__name__}, which is not upstream of {reader}: evaluated outside '
                                         f'JAX, {reader} is handed the outputs of its dependencies and of the calculators it reads through them, '
                                         f'and the {_cls.__name__} may run after it. Hold the {_cls.__name__} as a public attribute of {reader} '
                                         'in its __init__.')
                    recorded.add(id(self))
                return _cls.__getattribute__(self, name)

            def __setattr__(self, name, value, _cls=cls):
                assigned = _watched_assignments.get(id(self))
                if assigned is not None:
                    assigned.add(name)
                _cls.__setattr__(self, name, value)

            def __delattr__(self, name, _cls=cls):
                assigned = _watched_assignments.get(id(self))
                if assigned is not None:
                    assigned.add(name)
                _cls.__delattr__(self, name)

            _watched_classes[cls] = type(cls.__name__, (cls,), {'__getattribute__': __getattribute__, '__setattr__': __setattr__, '__delattr__': __delattr__,
                                                                '__module__': cls.__module__, '__qualname__': cls.__qualname__})
        return _watched_classes[cls]

    @contextlib.contextmanager
    def recording_reads(node, outputs, reads):
        """While the external *node* runs in a build, record in *reads* the calculators upstream of it, but its dependencies, whose outputs
        it reads, and make reading the outputs of any other calculator of the graph raise.

        Evaluated outside JAX, *node* is handed the outputs of its dependencies and of the calculators it reads through them (*reads*, by
        ``id``, `CompiledGraph`). A calculator not upstream of it may run after it, so that it would read values left from another
        evaluation. The outputs of a calculator are the attributes its ``tree_unflatten`` sets from its ``tree_flatten`` children, not from
        its aux; *outputs* caches their names by ``id(calculator)``. A calculator that has not run yet has none to read.
        """
        direct = {id(node)} | {id(dep) for dep in ctx.node_deps.get(id(node), [])}
        upstream, stack = set(), list(ctx.node_deps.get(id(node), []))
        while stack:
            dep = stack.pop()
            if id(dep) not in upstream:
                upstream.add(id(dep))
                stack.extend(ctx.node_deps.get(id(dep), []))
        watched = []
        try:
            for calculator in ctx.node_order:
                if id(calculator) in direct:
                    continue
                if id(calculator) not in outputs:
                    try:
                        children, aux = calculator.tree_flatten()
                        unflattened = calculator.__class__.tree_unflatten(aux, children)
                    except Exception:  # it has run in no evaluation yet
                        continue
                    static, stack = set(), [aux]
                    while stack:
                        value = stack.pop()
                        if id(value) not in static:
                            static.add(id(value))
                            stack.extend(value.values() if isinstance(value, dict) else value if isinstance(value, (list, tuple)) else ())
                    outputs[id(calculator)] = frozenset(name for name, value in vars(unflattened).items() if id(value) not in static)
                cls = type(calculator)
                calculator.__class__ = watched_class(cls)
                _watched_reads[id(calculator)] = (outputs[id(calculator)], type(node).__name__, reads if id(calculator) in upstream else None)
                watched.append((calculator, cls))
            yield
        finally:
            for calculator, cls in watched:
                calculator.__class__ = cls
                _watched_reads.pop(id(calculator), None)

    def call_keeping_outputs(node):
        """Run *node*'s ``__call__`` in a build's pass, and leave on it the attributes it had before (its setup) and its outputs only: those
        ``tree_unflatten`` sets from its ``tree_flatten``. Return the value ``__call__`` returned.

        This is how the calculators reading *node* find it when the graph runs outside JAX or in a snap group, where its outputs are written
        onto it from its ``tree_flatten`` children (``tree_unflatten``). An attribute ``__call__`` set that its outputs do not carry is
        dropped, so that a calculator reading it fails at build, with a note naming it, rather than reading a stale value then. ``__call__``
        assigning (or deleting) an attribute set before it that its outputs do not carry raises: the readers would find the one from before.
        What ``__call__`` changes in place (an item of a dict, an attribute of an object it holds) is not seen. A ``tree_flatten`` child that
        is not a number or an array raises (see `Calculator.tree_flatten`).

        An evaluation outside a build (an external node's callback) leaves on the calculator what ``__call__`` sets beyond its outputs. Such a
        name, set beyond the outputs in the builds so far (``_call_scratch``), is not taken for setup when ``__call__`` assigns it again, and is
        dropped too.
        """
        cls = type(node)
        scratch = _call_scratch.get(cls, frozenset())
        setup = dict(node.__dict__)
        assigned = _watched_assignments[id(node)] = set()
        node.__class__ = watched_class(cls)
        try:
            result = node.__call__()
        except AttributeError as exc:
            owner = getattr(exc, 'obj', None)
            if isinstance(owner, Calculator) and getattr(exc, 'name', None) in ctx.dropped.get(id(owner), ()):
                exc.add_note(f'{exc.name!r} was set by {type(owner).__name__}.__call__ but is not among its outputs (tree_flatten / tree_unflatten), '
                             f'so that it is not handed to the calculators reading it outside JAX or in a snap group: export it, or set it in '
                             f'__post_init__ if it does not depend on the parameters.')
            raise
        finally:
            node.__class__ = cls
            _watched_assignments.pop(id(node), None)
        # The links `__call__` made are checked before the attributes it set are dropped.
        check_links([node])
        children, aux = node.tree_flatten()
        numbers = (int, float, complex, np.ndarray, np.generic, jax.Array)
        other = next(((leaf_idx, leaf) for leaf_idx, leaf in enumerate(jax.tree_util.tree_leaves(children)) if not isinstance(leaf, numbers)), None)
        if other is not None:
            node.__dict__.clear()
            node.__dict__.update(setup)
            raise TypeError(f'{cls.__name__}.tree_flatten children hold a {type(other[1]).__name__} (leaf {other[0]:d}), not a number or an array: '
                            'the children are the outputs, which JAX traces, and which are handed to the calculators reading them outside JAX, '
                            'snapped and emulated. Static data goes in the aux (see Calculator.tree_flatten).')
        outputs = vars(cls.tree_unflatten(aux, children))
        rebound = sorted(name for name in assigned if name in setup and name not in outputs and name not in scratch)
        if rebound:
            node.__dict__.clear()
            node.__dict__.update(setup)
            raise ValueError(f'{cls.__name__}.__call__ assigns {", ".join(map(repr, rebound))}, set before it (in __init__ or __post_init__), and its '
                             f'outputs (tree_flatten / tree_unflatten) do not carry {"it" if len(rebound) == 1 else "them"}: the calculators reading '
                             f'{cls.__name__} outside JAX or in a snap group would find the value from before the call. Export what __call__ '
                             'computes, under a name of its own if the setup value is needed too.')
        dropped = ctx.dropped[id(node)] = {name for name in set(node.__dict__) | assigned if name not in outputs and (name not in setup or name in assigned)}
        _call_scratch[cls] = scratch | dropped
        node.__dict__.clear()
        node.__dict__.update({name: value for name, value in setup.items() if name not in dropped})
        node.__dict__.update(outputs)
        return result

    def leaf_struct(node, leaf):
        """Return the shape and dtype of an output leaf of *node*. A leaf that is no number or array cannot be traced, which raises."""
        if hasattr(leaf, 'shape') and hasattr(leaf, 'dtype'):
            return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype)
        try:
            return jax.ShapeDtypeStruct(np.shape(leaf), jnp.result_type(leaf))
        except TypeError as exc:
            raise TypeError(f'{type(node).__name__} has an output leaf of type {type(leaf).__name__}, which JAX cannot trace; {_EXTERNAL_ADVICE}') from exc

    outer_ctx = getattr(_compile_context, 'ctx', None)
    # The build token marks the outermost build for its whole call. A `__post_init__` may build a graph of its own over these nodes,
    # and that nested build must not do again what is done once per build (a provider starting its requirements afresh), as it would
    # clear the requirements the outer calculators have just registered (which was measured to raise `KeyError: ('params.A_s', ())`
    # from every COMET theory).
    outer_build = _compile_context.build
    outer_derived_values = getattr(_compile_context, 'derived_values', None)
    derived = list(derived)
    roots = list(root) if isinstance(root, (list, tuple)) else [root]
    handed = bool(derived) and roots[0]._computes_its_parameters
    traced = roots + ([] if handed else derived)
    try:
        if outer_build is None:
            _compile_context.build = object()
        if handed:
            _compile_context.derived_values = (roots[0], derived)
        ctx = _trace_graph(traced)
        ctx.root, ctx.derived_values = root, ([] if handed else derived)
        _compile_context.ctx = ctx
        # This build claims every node it is about to configure. `__post_init__` writes setup onto the node objects, and those objects
        # are shared with any graph built over them before, so a second build over the same nodes reconfigures them under the first
        # graph's feet. Deploying an emulator beside the theory it came from was measured to leave the theory's own graph answering every
        # cosmological parameter with a zero response, in silence. Claiming makes the older graph refuse to run instead (see
        # `CompiledGraph.__call__`), and `copy()` is how to keep two. The claim comes before the loop, because a `__post_init__` that
        # raises part-way has still reconfigured the nodes before it, and the graphs built over them are already wrong. Ownership itself
        # is taken when the CompiledGraph is created, after this returns.
        for node in ctx.node_order:
            _invalidate_owners(node, 'superseded by a later build')
        # __post_init__ (the setup of everything but nodes) runs in dependency order. node_order is a post-order DFS, so a node's
        # dependencies run before it (a template's __post_init__ sets template.k before a theory's __post_init__ reads it). It creates
        # no node.
        for node in ctx.node_order:
            args, kwargs = node._init
            node.__post_init__(*args, **kwargs)
        # Solved parameters (derived='best' or 'marg') are seeded with a zero placeholder, so that __call__ can be traced without an
        # error on a None value. These parameters have no prior and no explicit value, so their _value is None at this point.
        seen_param_ids = set()
        for node in ctx.node_order:
            for dep in ctx.node_deps.get(id(node), []):
                if isinstance(dep, Variable) and id(dep) not in seen_param_ids:
                    seen_param_ids.add(id(dep))
                    if getattr(dep, 'solved', False) and dep._value is None:
                        dep._value = np.zeros(dep.shape) if dep.shape else 0.
        # The links `__post_init__` made are checked before any `__call__`. Those `__call__` makes are checked inside the abstract trace,
        # which restores the nodes after it, or after the eager pass.
        check_links()
        # The `__call__` pass records the structure of every calculator's outputs (its ``tree_flatten`` aux, the treedef of its children
        # and their shapes and dtypes, ``ctx.records[id(node)]``), which is what a build needs, not their values. One abstract trace
        # (:func:`jax.eval_shape`) gives it, without the XLA compile of every operation that running the graph eagerly costs. The external
        # nodes (evaluated outside JAX, e.g. CAMB) run for real first, their inputs being parameters or the outputs of other external nodes,
        # and enter the trace as they are (``ctx.call_returns``). Nothing survives the trace: the calculators' attributes and the Variables'
        # values are restored, so that after a build the calculators hold no outputs until the graph is called. A `__call__` that needs the
        # values of its inputs (a concretization error, numpy writing into a traced array) raises with a note that such a calculator declares
        # ``_is_external = True``, as do an aux holding traced values and an output leaf that is no array. A graph in which an external node
        # reads a JAX one runs eagerly instead, as that external node cannot run before the trace.
        abstract = not any(node._is_external and any(isinstance(dep, Calculator) and not dep._is_external for dep in ctx.node_deps.get(id(node), []))
                           for node in ctx.node_order)
        # What the providers are asked for and nothing registered is collected over a whole pass, in ``_compile_context.discovered``, one
        # (key, provider, requirements, description) per request, *key* naming it (see `PrimordialCosmology.get`). A provider answers such a
        # request with a placeholder of the shape of the answer, for the pass to go on. The requests are then registered with the providers
        # (``add_requirements``), and the pass runs again, the external nodes included, so a consumer declares nothing it reads. A build thus
        # runs two passes, however many quantities are read, and one when every read is registered. An error in a pass that collected
        # requests is put down to their placeholders, and the pass runs again too. A request that registering does not provide (a deployed
        # emulator serves only what it was trained on) is an error.
        # Each calculator keeps, after its `__call__` in the pass, its setup and its outputs only, as the calculators reading it outside JAX
        # or in a snap group find it when the graph runs, and may assign no attribute of its setup but an output (`call_keeping_outputs`).
        # An external node records the calculators it reads through its dependencies, whose outputs it is handed too when the graph runs,
        # and may read no other (`recording_reads`).
        registered = set()
        while True:
            previous = getattr(_compile_context, 'discovered', None)
            discovered = _compile_context.discovered = []
            outputs = {}
            try:
                recorded = False
                if abstract:
                    for node in ctx.node_order:
                        if node._is_external:
                            reads = set()
                            with recording_reads(node, outputs, reads):
                                ctx.call_returns[id(node)] = call_keeping_outputs(node)
                            ctx.external_reads[id(node)] = [calculator for calculator in ctx.node_order if id(calculator) in reads]
                            # A traced call hands the calculators reading an external node its outputs as JAX arrays (from
                            # `jax.pure_callback`), so they enter the trace as such, not as the numpy arrays its `__call__` set: a JAX
                            # calculator may index them with a traced value (`power[jnp.argmax(power)]`).
                            children, aux = node.tree_flatten()
                            leaves, treedef = jax.tree_util.tree_flatten(children)
                            node.__dict__.update(node.__class__.tree_unflatten(aux, jax.tree_util.tree_unflatten(treedef, [jnp.asarray(leaf) for leaf in leaves])).__dict__)
                    variables = list({id(dep): dep for node in ctx.node_order for dep in ctx.node_deps.get(id(node), [])
                                      if isinstance(dep, Variable)}.values())
                    inputs = {}
                    for variable_idx, variable in enumerate(variables):
                        try:
                            inputs[variable_idx] = jnp.asarray(variable._value)
                        except (TypeError, ValueError):
                            continue   # a value that is no array (None, an object) is read as it is
                    saved_values = [(variable, variable._value) for variable in variables]
                    # The trace writes outputs, and any cache a `__call__` fills, onto every calculator reachable from the roots, those a
                    # node runs privately included (a Posterior's likelihood).
                    saved_states = [(node, dict(node.__dict__)) for node in walk(traced)]
                    # A `__call__` may also fill the dicts and lists they hold in place (a provider's results). Left traced, these would be
                    # read by the eager pass instead of computed again, so their contents are saved too.
                    saved_contents = list({id(value): (value, type(value)(value)) for _, state in saved_states for value in state.values()
                                           if type(value) in (dict, list)}.values())
                    records, unset = {}, {}

                    def trace(values):
                        for variable_idx, value in values.items():
                            variables[variable_idx]._value = value
                        for node in ctx.node_order:
                            if node._is_external:
                                continue
                            try:
                                call_keeping_outputs(node)
                                children, aux = node.tree_flatten()
                            except Exception as exc:
                                # Writing into a traced array raises a TypeError saying that JAX arrays are immutable.
                                if isinstance(exc, _TRACER_ERRORS) or (isinstance(exc, TypeError) and 'immutable' in str(exc)):
                                    exc.add_note(f'{type(node).__name__} cannot run on abstract values: {_EXTERNAL_ADVICE}.')
                                raise
                            leaves, treedef = jax.tree_util.tree_flatten(children)
                            # The nodes an aux refers to (a provider's parameters) are references, whose values are restored after the trace.
                            aux_leaves = jax.tree_util.tree_leaves(aux, is_leaf=lambda value: isinstance(value, (Node, VariableCollection)))
                            if any(isinstance(leaf, jax.core.Tracer) for leaf in aux_leaves):
                                raise TypeError(f'{type(node).__name__}.tree_flatten aux holds traced values: outputs go in the children; '
                                                f'{_EXTERNAL_ADVICE}')
                            records[id(node)] = (aux, treedef, tuple(leaf_struct(node, leaf) for leaf in leaves))
                        # The links are checked here, while the nodes are as every `__call__` left them, before the restore undoes it.
                        check_links()
                        for variable_idx, (variable, value) in enumerate(saved_values):
                            if value is None and variable.derived and variable._value is not None:
                                unset[variable_idx] = leaf_struct(variable, variable._value)

                    try:
                        jax.eval_shape(trace, inputs)
                    finally:
                        for variable, value in saved_values:
                            variable._value = value
                        for node, state in saved_states:
                            node.__dict__.clear()
                            node.__dict__.update(state)
                        for container, contents in saved_contents:
                            container.clear()
                            if type(container) is dict:
                                container.update(contents)
                            else:
                                container.extend(contents)
                    # A pass that collected requests computed outputs from placeholders: nothing is recorded, and the pass runs again.
                    if not discovered:
                        # The derived Variables no run has given a value yet (a calculator's output, as sigma8) are seeded with zeros of
                        # the shape the trace gave them. A graph takes every parameter's value as an input, and overwrites theirs when
                        # computing them.
                        for variable_idx, struct in unset.items():
                            variables[variable_idx]._value = np.zeros(struct.shape, struct.dtype)
                        ctx.records = records
                        recorded = True
                if not recorded and not discovered:
                    # Every node runs eagerly, except the external nodes the abstract pass has already run.
                    for node in ctx.node_order:
                        if not node._is_external:
                            ctx.call_returns[id(node)] = call_keeping_outputs(node)
                        elif id(node) not in ctx.call_returns:
                            reads = set()
                            with recording_reads(node, outputs, reads):
                                ctx.call_returns[id(node)] = call_keeping_outputs(node)
                            ctx.external_reads[id(node)] = [calculator for calculator in ctx.node_order if id(calculator) in reads]
                    check_links()
            except Exception:
                if not discovered:
                    raise
            finally:
                _compile_context.discovered = previous
            if not discovered:
                break
            new = {key: (provider, requirements) for key, provider, requirements, _ in discovered if key not in registered}
            if not new:
                _, provider, _, description = discovered[0]
                raise KeyError(f'{description}; registering it with {type(provider).__name__}.add_requirements did not provide it')
            for provider, requirements in new.values():
                provider.add_requirements(requirements)
            registered.update(new)
            ctx.call_returns.clear()
    finally:
        _compile_context.ctx = outer_ctx
        _compile_context.build = outer_build
        _compile_context.derived_values = outer_derived_values
    return ctx


def explain(graph):
    """Return what the build of *graph* decided, as text to print.

    The text lists the following.

    - The parameters, which are sampled, fixed (at their values), solved analytically (``'marg'`` or ``'best'``, in the groups a
      :class:`~desilike.base.Posterior` solves apart) or computed (by a calculator, an expression or :func:`~desilike.base.reparameterize`,
      with the prior evaluated at the computed value, if any), and the constraints and log-density terms of the calculators.
    - The calculators, in the order they run, with those run as one vmapped call (snap), those evaluated outside JAX, and the parameters
      differentiated by finite differences through them.
    - The calculators of one kind that snap but run in several calls, with why each call could not join the first: where their aux data
      first differ (``aux['z']: 0.5 != 1.1``), or what else kept them apart (outputs of different shapes, one depending on another).

    It reads the graph and its parameters as they stand, so that inside :func:`~desilike.override` it shows the overridden values, fixed
    and solved parameters, and snap setting. It builds and runs nothing.

    Parameters
    ----------
    graph : CompiledGraph
        A built graph (:func:`~desilike.base.build`).

    Returns
    -------
    str
        The description of the graph, one item per line.
    """
    from .posterior import Posterior
    if not isinstance(graph, CompiledGraph):
        raise TypeError(f'explain reads a built graph, not a {type(graph).__name__}: pass build(...) of it')
    posterior = graph.root if isinstance(graph.root, Posterior) else None
    # The calculators run in a posterior's likelihood's graph, which holds its solved parameters too, and otherwise in the graph itself.
    running = posterior._likelihood if posterior is not None else graph

    def names(params, width=120):
        return textwrap.fill(', '.join(params), width=width, initial_indent='    ', subsequent_indent='    ')

    def prior(param):
        distribution = getattr(param, 'prior', None)
        if distribution is None or (distribution.dist == 'uniform' and not distribution.is_limited()):
            return None
        if distribution.dist == 'uniform':
            return f'uniform{list(distribution.limits)}'
        attrs = ', '.join(f'{key}={value:.4g}' if np.ndim(value) == 0 else f'{key}={value}' for key, value in distribution.attrs.items())
        return f'{distribution.dist}({attrs})'

    def writer_name(node):
        if isinstance(node, ComputedParameters):
            return 'reparameterize'
        return type(node).__name__

    params, seen = [], set()
    for param in [*running.params, *graph.params]:
        if param.name not in seen:
            seen.add(param.name)
            params.append(param)
    constraints = [param for param in params if isinstance(param, Constraint)]
    others = [param for param in params if not isinstance(param, Constraint)]
    solved = [param for param in others if getattr(param, 'solved', False)]
    computed = [param for param in others if param not in solved and (param.derived is True or param._dependencies())]
    fixed = [param for param in others if param not in solved and param not in computed and getattr(param, 'fixed', False)]
    sampled = [param for param in others if param not in solved and param not in computed and param not in fixed]

    lines = []
    name = type(graph.root).__name__ if not isinstance(graph.root, (list, tuple)) else 'view'
    if posterior is not None:
        name += f' over {type(posterior.likelihood).__name__}'
    lines.append(f'{name}: {len(running.nodes)} calculators, snap {"on" if current_snap() else "off"}')
    invalid = next((view._invalid for view in [graph, *graph._inner_graphs] if view._invalid is not None), None)
    if invalid is not None:
        lines.append(f'  stale, refuses to run: {invalid}; build it again')

    lines.append(f'sampled ({len(sampled)}):')
    if sampled:
        lines.append(names(param.name for param in sampled))
    if fixed:
        values = [param.name + (f' = {float(param.value):.6g}' if np.ndim(param.value) == 0 else f' (shape {np.shape(param.value)})')
                  for param in fixed]
        lines.append(f'fixed ({len(fixed)}):')
        lines.append(names(values))
    if solved:
        groups = getattr(posterior, '_groups', None) if posterior is not None else None
        modes = {param.name: param.derived for param in solved}

        def labelled(group_names):
            return [f'{name} ({modes[name]})' if name in modes else name for name in group_names]

        if groups and len(groups) > 1:
            lines.append(f'solved ({len(solved)}), in {len(groups)} groups solved apart:')
            lines.extend(names(labelled(group.alpha_names)) for group in groups)
        elif posterior is not None:
            lines.append(f'solved ({len(solved)}):')
            lines.append(names(labelled([param.name for param in solved])))
        else:
            lines.append(f'solved ({len(solved)}), read as inputs here (a Posterior solves them):')
            lines.append(names(labelled([param.name for param in solved])))
    if computed:
        lines.append(f'computed ({len(computed)}):')
        writers = running._writers
        for param in computed:
            if param._writer is not None:
                how = f'by {writer_name(param._writer)}'
            elif isinstance(param.derived, str):
                how = f'expression {param.derived!r}'
            elif param.name in writers:
                writer = writers[param.name]
                how = f'output of {writer_name(writer)}'
                if param.name in getattr(writer, 'emulator_upstream_derived', {}):
                    how += ' (an emulator carrying it for the calculator it replaces)'
            elif posterior is not None and param in graph.params:
                how = 'output of Posterior'
            else:
                how = 'output'
            lines.append(f'    {param.name}: {how}' + (f'; prior {prior(param)}' if prior(param) is not None else ''))
    if constraints:
        lines.append(f'constraints ({len(constraints)}):')
        lines.append(names(f'{param.name} ({writer_name(running._writers[param.name])})' if param.name in running._writers else param.name
                           for param in constraints))

    lines.append('calculators, in the order they run:')
    plan_of = {id(member): plan_idx for plan_idx, plan in enumerate(running._snap_plans) for member in plan['members']}
    runs = []  # each run is [description, count, snap plan index or None]
    for node in running.nodes:
        if isinstance(node, _Expression):
            description = f'expression of {node._param.name}'
        elif isinstance(node, ComputedParameters):
            description = 'reparameterize: ' + ', '.join(param.name for param in node.params)
        else:
            description = type(node).__name__ + (', outside JAX' if node._is_external else '')
        plan_idx = plan_of.get(id(node))
        if runs and runs[-1][0] == description and runs[-1][2] == plan_idx:
            runs[-1][1] += 1
        else:
            runs.append([description, 1, plan_idx])
    for description, count, plan_idx in runs:
        if count == 1:
            lines.append(f'    {description}')
        elif plan_idx is not None and current_snap():
            lines.append(f'    {count} x {description}, as one vmapped call (snap)')
        else:
            lines.append(f'    {count} x {description}')
    if current_snap():
        # The calculators that snap, by kind: a kind run in several calls says why each call after the first could not join it.
        roots = {id(node) for node in (list(running.root) if isinstance(running.root, (list, tuple)) else [running.root])}
        kinds = []  # each kind is [snap kind, class name, {call: number of calculators}, reasons]
        for node in running.nodes:
            if node._is_external or node.snap_flatten() is None:
                continue
            snap_kind = getattr(node, '_snap_kind', type(node))
            kind = next((kind for kind in kinds if _snap_difference(kind[0], snap_kind) is None), None)
            if kind is None:
                kind = [snap_kind, type(node).__name__, {}, []]
                kinds.append(kind)
            call = plan_of.get(id(node), ('alone', id(node)))
            kind[2][call] = kind[2].get(call, 0) + 1
            reason = 'a root of the graph, whose return value is the graph\'s' if id(node) in roots else running._snap_apart.get(id(node))
            if reason is not None and reason not in kind[3]:
                kind[3].append(reason)
        split = [kind for kind in kinds if len(kind[2]) > 1]
        if split:
            lines.append('snap apart, calculators of one kind run in several calls (why a call could not join the first):')
            for _, class_name, calls, reasons in split:
                lines.append(f'    {class_name}: {sum(calls.values())} in {len(calls)} calls ({" + ".join(str(count) for count in calls.values())})')
                lines.extend(f'        {reason}' for reason in reasons)
    if running._fd_names:
        lines.append('derivatives by finite differences (the parameters reach a calculator outside JAX):')
        lines.append(names(running._fd_names))
    return '\n'.join(lines)
