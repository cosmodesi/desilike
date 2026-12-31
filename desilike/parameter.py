"""Parameter classes for desilike."""

import re
import json
import threading
import weakref
from types import MappingProxyType

import numpy as np
import jax
import jax.numpy as jnp
from scipy import stats as sp
from .utils import NumpyEncoder, register_type, write as _utils_write, read as _utils_read


class _CompileState(threading.local):
    """The builds and constructors running in a thread."""

    def __init__(self):
        #: The token of the outermost build running (None outside a build). A node whose `__post_init__` builds a graph of its own nests
        #: a build in it, and what is done once per build (restarting the tree, starting a provider's requirements afresh) is done once.
        self.build = None
        #: The calculators whose constructors are running, innermost last (see `Variable.update`).
        self.constructors = []


_compile_context = _CompileState()

#: The fields fixed by a Variable's declaration, never recorded as the user's. An expression's depends are recorded, as they go with the
#: expression, and so is a namespace (the basename, and with it the name, cannot be updated).
_STRUCTURAL_FIELDS = frozenset(['shape'])
#: The arguments that name a Variable: a clone given one of them is a new parameter, not a copy of the declared one.
_NAME_FIELDS = frozenset(['name', 'namespace', 'basename'])


def _restore_variable(cls, state):
    """Rebuild a pickled Variable (:meth:`Variable.__reduce_ex__`)."""
    variable = cls.__new__(cls)
    variable.__setstate__(state)
    return variable


def _set_declarer(variable):
    """Record, once, the calculator whose constructor creates *variable* (none outside a constructor), as a weak reference."""
    if '_declarer' not in variable.__dict__:
        constructors = _compile_context.constructors
        variable._declarer = weakref.ref(constructors[-1]) if constructors else None


class _CompileContext:
    """What one trace of a tree records: the nodes, their dependencies and order, and what a build's ``__call__`` pass returned.

    Its ``id`` keys ownership: the :class:`~desilike.base.CompiledGraph` views over one context own their nodes together.
    """

    def __init__(self):
        self.traced = set()           # id(node) seen during dependency discovery
        self.node_deps = {}           # id(node) -> list[Node], in access order, deduplicated
        self.node_order = []          # topological order: leaves first, root last
        self.ordered = set()          # id(node) of node_order: a node traced but not ordered yet is on the path being traced
        self.path = []                # (node, reached through a Variable), from the root to the node being traced
        self.expressions = {}         # id(parameter) -> the node evaluating its expression in this graph
        self.writers = {}             # derived parameter name -> the node writing it, decided once for every view (graph._trace_graph)
        self.root = None              # what the build is over (a Calculator, or a list of them)
        self.derived_values = []      # the nodes evaluating the values given to the build (`derived=`), run after the root
        self.duplicate_writers = {}   # name of an output several calculators compute -> their class names (an error at build)
        self.call_returns = {}        # id(node) -> return value of node.__call__(), for every node in an eager build, else for the external ones
        self.records = {}             # id(node) -> (tree_flatten aux, children treedef, leaf ShapeDtypeStructs), from the abstract pass
        self.external_caches = {}     # id(node) -> an external node's outputs at the inputs it last ran at, shared by the views
        self.snap_groups = None       # the calculators run as one vmapped call in traced graphs, grouped at the first view (CompiledGraph)
        self.snap_apart = {}          # id(node) -> why it could not join the first snap group of its kind (it starts one), for explain
        self.dropped = {}             # id(node) -> the attributes its `__call__` set that its outputs do not carry, dropped in the build's pass
        self.external_reads = {}      # id(external node) -> the calculators it reads through its dependencies, whose outputs its callback is handed

jax.config.update('jax_enable_x64', True)

NAMESPACE_SEP = '.'


# ── Name-matching helpers ──────────────────────────────────────────────────────

def decode_name(name, default_start=0, default_stop=None, default_step=1):
    """Split *name* into literal string segments and allowed integer index ranges.

    Bracket expressions ``[start:stop:step]`` are decoded into :class:`range`
    objects; ``*`` outside brackets is left as-is and handled by
    :func:`find_names`.

    Examples
    --------
    >>> decode_name('a_[-4:5:2]_b_[0:2]')
    (['a_', '_b_', ''], [range(-4, 5, 2), range(0, 2)])
    """
    name = str(name)
    replaces = re.finditer(r'\[([-+]?\d*):([-+]?\d*):*([-+]?\d*)\]', name)
    strings, ranges = [], []
    string_start = 0
    for replace in replaces:
        start, stop, step = replace.groups()
        start = default_start if not start else int(start)
        stop = default_stop if not stop else int(stop)
        step = default_step if not step else int(step)
        if start is None:
            raise ValueError('Lower limit required for parameter index range')
        if stop is None:
            raise ValueError('Upper limit required for parameter index range')
        strings.append(name[string_start:replace.start()])
        string_start = replace.end()
        ranges.append(range(start, stop, step))
    strings.append(name[string_start:])
    return strings, ranges


def find_names(allnames, name, quiet=True):
    """Return the subset of *allnames* matching *name*.

    *name* may be a single string or a list of strings.  Each pattern supports:

    * ``*`` – wildcard matching any substring (converted to non-greedy ``.*?``).
    * ``[start:stop]`` / ``[start:stop:step]`` – integer index ranges.
    * An already-compiled :class:`re.Pattern` (skips bracket parsing).

    Parameters
    ----------
    allnames : list[str]
        Candidate names to search.
    name : str, list[str], re.Pattern
        Pattern(s) to match against *allnames*.
    quiet : bool, default=True
        If ``False``, raise :class:`ValueError` when no match is found.

    Returns
    -------
    list[str]
        Matching names from *allnames*, in their original order.

    Examples
    --------
    >>> find_names(['a_1', 'a_2', 'b_1'], 'a_*')
    ['a_1', 'a_2']
    >>> find_names(['a_1', 'a_2', 'b_1'], ['a_[:]', 'b_[:]'])
    ['a_1', 'a_2', 'b_1']
    """
    if not allnames:
        return []
    if isinstance(name, (list, tuple)):
        matches = []
        for each_name in name:
            matches += find_names(allnames, each_name, quiet=quiet)
        return matches
    if isinstance(name, re.Pattern):
        pattern, ranges = name, []
    else:
        regex = name.replace('*', '.*?') + '$'
        strings, ranges = decode_name(regex)
        pattern = re.compile(r'([-+]?\d*)'.join(strings))
    matches = []
    for candidate in allnames:
        match = re.match(pattern, candidate)
        if match:
            add = True
            for number, allowed in zip(match.groups(), ranges):
                if int(number) not in allowed:
                    add = False
                    break
            if add:
                matches.append(candidate)
    if not matches and not quiet:
        raise ValueError(f'No match found for {name}')
    return matches


# ── Parameter-specific JSON encoder / decoder ─────────────────────────────────

class ParameterEncoder(NumpyEncoder):
    """JSON encoder that additionally serialises :class:`ParameterPrior` objects.

    ±inf limit values are converted to ``null`` (JSON / Python ``None``).
    :class:`ParameterPrior.__init__` already maps ``None`` limits back to ±inf
    on reconstruction, so the round-trip is lossless.
    """

    def default(self, obj):
        if isinstance(obj, ParameterFiniteDifference):
            return {'__class__': 'ParameterFiniteDifference', **obj.__getstate__()}
        if isinstance(obj, ParameterPrior):
            low, high = obj.limits
            fields = {'__class__': 'ParameterPrior',
                      'dist': obj.dist,
                      'limits': [None if not np.isfinite(low) else float(low),
                                 None if not np.isfinite(high) else float(high)]}
            if obj.shape is not None:
                fields['shape'] = list(obj.shape)
            fields.update(obj.attrs)
            return fields
        return super().default(obj)


def _iter_node(value, _seen=None):
    """Yield every :class:`Node` reachable from *value* through standard containers.

    Descends into ``list``/``tuple``/``set``/``frozenset``/``dict`` (both keys and
    values) and :class:`VariableCollection`, but stops at any :class:`Node` (yielding
    it without descending into its own attributes) and at non-container leaves (arrays,
    scalars, strings, arbitrary objects).  Cycle-safe via an id-based visited set.
    """
    if _seen is None:
        _seen = set()
    if id(value) in _seen:
        return
    _seen.add(id(value))
    if isinstance(value, Node):
        yield value            # a Node is a leaf dependency; do not descend into it
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _iter_node(key, _seen)
            yield from _iter_node(item, _seen)
    elif isinstance(value, (list, tuple, set, frozenset, VariableCollection)):
        for item in value:
            yield from _iter_node(item, _seen)
    # else: array / scalar / str / arbitrary object → not a dependency container


class Node:
    """Common base for mutable objects traced in the pipeline."""

    #: The compiled graphs currently built over this node, as a WeakSet. A build takes ownership
    #: and invalidates whoever held it before; reconfiguring the node invalidates its owners too,
    #: each with the reason.
    #: `Posterior` builds several views over one context and they own it together, none
    #: invalidating the others (a graph keys its ownership on the context, `CompiledGraph.__init__`).
    _owners = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        jax.tree_util.register_pytree_node(
            cls,
            lambda node: node.tree_flatten(),
            cls.tree_unflatten,
        )


class Variable(Node):
    """Named mutable value container, traced in the pipeline.

    Minimal building block: a name, a current value, and a derived flag.
    Parameter is a subclass adding prior/ref/sampling metadata.
    """

    #: The fields set with :meth:`update` outside the constructor of the calculator that declares this Variable: the user's
    #: settings, kept when that calculator is updated.
    _user_fields = frozenset()
    #: The calculator whose constructor created this Variable, as a weak reference (``None`` if created outside any).
    _declarer = None
    #: The name this Variable was declared with, once a namespace set outside its declaring constructor has changed it (``None``
    #: until then). A calculator's ``update()`` and ``copy()`` recognise the Variables its constructor declares again by that name.
    _declared_name = None
    #: The calculator that computes this Variable (``derived=calculator``): it sets the value when it runs, before any calculator
    #: reading the Variable does.
    _writer = None

    def __init__(self, name=None, value=None, derived=False, latex=None, namespace=None, basename=None, shape=None):
        _set_declarer(self)
        # Name may embed a namespace via NAMESPACE_SEP ('.'); ``basename`` overrides the
        # parsed basename and ``namespace`` is prepended to any embedded namespace.
        parts = str(name).split(NAMESPACE_SEP) if name is not None else ['']
        basename = str(basename) if basename is not None else parts[-1]
        embedded_namespace = NAMESPACE_SEP.join(parts[:-1])
        full_namespace = NAMESPACE_SEP.join(filter(None, [namespace, embedded_namespace])) if namespace else embedded_namespace
        self._name = NAMESPACE_SEP.join([full_namespace, basename]) if full_namespace else basename
        self._latex = latex
        self._writer = derived if isinstance(derived, Node) and not isinstance(derived, Variable) else None
        self._derived = bool(derived)
        if value is not None:
            array = np.asarray(value)
            self.shape = tuple(shape) if shape is not None else array.shape
            self.value = float(array) if array.shape == () else array
        else:
            self.shape = tuple(shape) if shape is not None else ()
            self._value = None

    @property
    def name(self):
        return self._name

    @property
    def basename(self):
        return self._name.split(NAMESPACE_SEP)[-1]

    @property
    def namespace(self):
        parts = self._name.split(NAMESPACE_SEP)
        return NAMESPACE_SEP.join(parts[:-1]) if len(parts) > 1 else ''

    @property
    def derived(self):
        return self._derived

    @property
    def writer(self):
        """The calculator that computes this Variable (``derived=calculator``), or ``None``."""
        return self._writer

    def _dependencies(self):
        """The nodes this Variable is computed from: the calculator writing it (``derived=calculator``), or those its expression reads
        (:class:`Parameter`). It is empty for a Variable sampled, fixed, or set by the calculator holding it.

        A build follows them from a Variable to the calculators computing it, and so do :func:`~desilike.base.copy`,
        :func:`~desilike.base.replace` and :func:`~desilike.base.share_params`."""
        return [self._writer] if self._writer is not None else []

    def latex(self, namespace=None, inline=False):
        """
        Return latex string for parameter if :attr:`latex` is specified (i.e. not ``None``), else :attr:`name`.

        Parameters
        ----------
        namespace : bool, str, default=None
            If ``False``, no namespace is added to the latex string.
            If ``True``, :attr:`namespace` is turned into a latex string, and added as a subscript.
            If string, add this subscript to the latex string.
            If ``None``, and none of :attr:`namespace` "words" (defined as group of characters separated by ',', ' ', '_', '-')
            are in the current latex string, then same as ``True``; else, same as ``False``.
        inline : bool, default=False
            If ``True``, add '$' around the latex string.
        Returns
        -------
        latex : str
            Latex string.
        """
        auto_namespace = namespace is None
        force_namespace = namespace is True
        provided_namespace = False
        if force_namespace or auto_namespace:
            namespace = str(self.namespace)
        elif namespace is not False:
            namespace = str(namespace)
            provided_namespace = force_namespace = True

        if self._latex is not None:

            def add_namespace(group):
                words = re.split(', |_|-', namespace)  # parse namespace
                for word in words:
                    if word in self._latex and word not in self.basename:
                        return False
                return True

            latex = self._latex
            if namespace and (force_namespace or auto_namespace):
                match1 = re.match('(.*)_(.)$', self._latex)
                match2 = re.match('(.*)_{(.*)}$', self._latex)
                escaped_namespace = namespace.replace(r'\_', '_').replace('_', r'\_')
                latex_namespace = namespace if provided_namespace else rf'\mathrm{{{escaped_namespace}}}'
                for match in [match1, match2, None]:
                    if match is not None:
                        if force_namespace or (auto_namespace and add_namespace(match.group(2))):  # check namespace is not in latex str already
                            latex = rf'{match.group(1)}_{{{match.group(2)}, {latex_namespace}}}'
                        break
                    elif force_namespace or (auto_namespace and add_namespace(namespace)):
                        # The namespace could not be merged into a trailing subscript. If the latex
                        # already carries one elsewhere (e.g. r'v_\mathrm{smear}', r'\Omega_\mathrm{m}'),
                        # appending a second one gives 'a_b_{ns}', which mathtext rejects as a double
                        # subscript; brace the base so the appended subscript applies to the whole.
                        base = rf'{{{self._latex}}}' if '_' in self._latex else self._latex
                        latex = rf'{base}_{{{latex_namespace}}}'
            if inline:
                latex = f'${latex}$'
            return latex
        return str(self.name)

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, value):
        if self.shape:
            value_shape = getattr(value, 'shape', None)
            if value_shape is None:
                value_shape = np.shape(value)
            if value_shape[-len(self.shape):] != self.shape:
                raise ValueError(f"'{self._name}': value shape {value_shape} incompatible with parameter shape {self.shape}")
        self._value = value

    def __call__(self):
        return self._value

    def update(self, **kwargs):
        """Set the fields given in *kwargs* in place, keeping the others.

        A ``namespace`` given replaces the current one (``''`` removes it). The basename is fixed by the declaration: ``name`` and
        ``basename`` are refused, and :meth:`clone` makes a parameter of another name.

        Parameters
        ----------
        **kwargs : dict
            The constructor arguments to change.

        Returns
        -------
        self : Variable
        """
        refused = sorted(_NAME_FIELDS.intersection(kwargs) - {'namespace'})
        if refused:
            raise ValueError(f"'{self._name}': update() cannot change {' or '.join(refused)}, fixed by the declaration of the parameter. "
                             f"Give namespace= to change its namespace, or make a new parameter with clone(name=...)")
        # An update made while the constructor of the calculator that created this Variable runs (also from a calculator it constructs)
        # is that calculator's declaration. Any other is the user's setting, which an ``update()`` of the calculator keeps
        # (`Calculator.update`), as one made outside any constructor, or in another calculator's constructor, as by a calculator that
        # computes this Variable (``variable.update(derived=self)``).
        declarer = self._declarer() if self._declarer is not None else None
        in_declaration = declarer is not None and any(constructor is declarer for constructor in _compile_context.constructors)
        if in_declaration:
            user_fields = self._user_fields
        else:
            user_fields = self._user_fields | (frozenset(kwargs) - _STRUCTURAL_FIELDS)
        before = self.__getstate__()
        arguments = {**before, **kwargs}
        if 'namespace' in kwargs:
            # The namespace given replaces the current one. The user's first one leaves the declared name on record, by which the
            # calculator's update() and copy() recognise this Variable.
            arguments['name'] = self.basename
            if not in_declaration and self._declared_name is None:
                self._declared_name = self._name
        self.__init__(**arguments)
        self._user_fields = user_fields
        after = self.__getstate__()

        def same(key):
            try:
                return np.array_equal(before[key], after[key]) if key == 'value' else bool(before[key] == after[key])
            except (TypeError, ValueError):   # not comparable, e.g. a prior with array attributes: taken as changed
                return False

        # The graphs built over this Variable read its fields when they were traced: a change makes them refuse to run from now on
        # (build again, or change the fit-time settings of a built graph with `override`). A constructor run again by a calculator's
        # update() repeats its own updates, which change nothing.
        if before.keys() != after.keys() or not all(same(key) for key in before):
            from .calculator import _invalidate_owners
            _invalidate_owners(self, f'{self.name} was updated')
        return self

    def __getstate__(self, to_file=False):
        if to_file:
            # Include 'shape' so that Chain can distinguish intrinsic Variable.shape
            # from the leading sample dimensions stored in _value (backward-compat: old
            # files without 'shape' fall back to inferring shape from value on load).
            meta = {'__class__': 'Variable', 'name': self._name, 'derived': self._derived,
                    'latex': self._latex, 'shape': list(self.shape)}
            state = {'attrs': {'meta': json.dumps(meta)}}
            if self._value is not None:
                state['value'] = np.asarray(self._value)
            return state
        return {'name': self._name, 'value': self._value, 'derived': self._writer if self._writer is not None else self._derived,
                'latex': self._latex, 'shape': self.shape}

    def __setstate__(self, state):
        if 'attrs' in state:
            # file format: metadata in JSON, value as numpy dataset
            raw = state['attrs'].get('meta', '{}')
            if isinstance(raw, bytes):
                raw = raw.decode()
            meta = json.loads(raw)
            self.__init__(name=meta['name'], value=state.get('value'), derived=meta.get('derived', False),
                          latex=meta.get('latex'))
            # Restore intrinsic shape when explicitly stored (used by Chain to keep
            # Variable.shape = per-sample shape, separate from the leading sample dims).
            if 'shape' in meta:
                self.shape = tuple(meta['shape'])
        else:
            # in-memory format
            self.__init__(name=state['name'], value=state.get('value'), derived=state.get('derived', False),
                          latex=state.get('latex'))
            if 'shape' in state:
                self.shape = tuple(state['shape'])

    # Minimal FD defaults so external (_is_external=True) calculators work when Variable is a dep.
    @property
    def fd(self):
        return ParameterFiniteDifference()

    @property
    def dtype(self):
        # Delegate to the stored value's .dtype when available (works for both
        # numpy arrays and JAX-traced values without concretizing the trace).
        if hasattr(self._value, 'dtype'):
            return self._value.dtype
        return np.asarray(self._value).dtype

    @property
    def size(self):
        """Number of scalar entries, i.e. this variable's width in a flat parameter vector.

        Follows :attr:`shape`, not the stored value, and is 1 for a scalar variable.
        Distinct from :attr:`ndim`, which is the value's number of axes.
        """
        return int(np.prod(self.shape)) if self.shape else 1

    @property
    def ndim(self):
        if hasattr(self._value, 'ndim'):
            return self._value.ndim
        return np.ndim(self._value)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        # When numpy meets a variable in an operation (``k ** tilt`` with k a numpy array, ``np.exp(chain['logA'])``), the operation runs
        # on its value. It runs with jax.numpy where a value is a jax array (traced, under jit), which numpy cannot convert, else with numpy.
        values = [operand._value if isinstance(operand, Variable) else operand for operand in inputs]
        if method == '__call__' and any(isinstance(value, jax.Array) for value in values):
            function = getattr(jnp, ufunc.__name__, None)
            return NotImplemented if function is None else function(*values, **kwargs)
        return getattr(ufunc, method)(*values, **kwargs)

    def __jax_array__(self):
        return jnp.asarray(self._value)

    def __array__(self, dtype=None):
        return np.asarray(self._value, dtype=dtype)

    def __float__(self):   return float(self._value)
    def __int__(self):     return int(self._value)

    def __add__(self, other):         return self._value + other
    def __radd__(self, other):        return other + self._value
    def __sub__(self, other):         return self._value - other
    def __rsub__(self, other):        return other - self._value
    def __mul__(self, other):         return self._value * other
    def __rmul__(self, other):        return other * self._value
    def __truediv__(self, other):     return self._value / other
    def __rtruediv__(self, other):    return other / self._value
    def __pow__(self, other):         return self._value ** other
    def __rpow__(self, other):        return other ** self._value
    def __neg__(self):                return -self._value
    def __pos__(self):                return +self._value
    def __abs__(self):                return abs(self._value)

    def __eq__(self, other):
        return type(other) is type(self) and self._name == other._name

    def __hash__(self):
        return hash(self._name)

    def clone(self, **kwargs):
        """Return a copy with selected attributes overridden."""
        state = self.__getstate__()
        state.update(kwargs)
        clone = Variable(**state)
        clone._user_fields = self._user_fields
        if _NAME_FIELDS.isdisjoint(kwargs):
            clone._declared_name = self._declared_name
        return clone

    def _record_state(self):
        """The in-memory state of a record of this Variable (pickled, deep-copied, in samples and profiles), without the calculators
        it names (the one computing it, those its expression reads). These are links of a graph, which would bring all of it along. A
        Variable computed by them is recorded as a derived output."""
        state = self.__getstate__()
        depends = state.get('depends', None) or {}
        if any(isinstance(value, Node) and not isinstance(value, Variable) for value in [state['derived'], *depends.values()]):
            state['derived'] = True
            if 'depends' in state:
                state['depends'] = {}
        return state

    def __reduce_ex__(self, protocol):
        return (_restore_variable, (type(self), self._record_state()))

    def tree_flatten(self):
        return [self._value], (self._name, self._derived, self._latex, self.shape)

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj._name, obj._derived, obj._latex, obj.shape = aux
        obj._value = children[0]
        return obj

    def __repr__(self):
        return f'Variable({self._name!r})'

    def __str__(self):
        return self._name


class Constraint(Variable):
    """Violation of a calculator's valid region, traced in the graph like any derived output.

    A calculator declares it in ``__init__`` (``self.training_range = Constraint('training_range')``)
    and sets its value in ``__call__``: ``0`` inside the region where the calculator is valid,
    a positive distance outside (in the calculator's own units, e.g. distance outside an emulator's
    training box in units of the box width).  The calculator itself stays finite outside; the
    :class:`~desilike.base.Posterior` turns the violation into a hard wall (``-inf``) or a soft
    penalty ``-1/2 (value / scale)^2``, according to the active
    :func:`~desilike.context.override` settings.  ``get_params(graph, filter='constraint')`` lists the constraints of a graph.

    Parameters
    ----------
    name : str
        Name, with an optional namespace (``'LRG1.training_range'``).
    scale : float
        Width of the soft penalty, in the units of the value.
    description : str, optional
        What the constraint is, for listings.
    """

    def __init__(self, name=None, scale=1., description=None, value=0., latex=None, namespace=None, basename=None, shape=None, derived=True):
        # always derived: a constraint is an output of the calculator, never an input
        super().__init__(name=name, value=value, derived=True, latex=latex, namespace=namespace, basename=basename, shape=shape)
        self._scale = float(scale)
        self._description = description

    @property
    def scale(self):
        return self._scale

    @property
    def description(self):
        return self._description

    def __getstate__(self, to_file=False):
        state = super().__getstate__(to_file=to_file)
        if not to_file:
            state.update(scale=self._scale, description=self._description)
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        if 'attrs' not in state:
            self._scale = float(state.get('scale', 1.))
            self._description = state.get('description', None)

    def clone(self, **kwargs):
        """Return a copy with selected attributes overridden."""
        state = self.__getstate__()
        state.update(kwargs)
        clone = Constraint(**state)
        clone._user_fields = self._user_fields
        if _NAME_FIELDS.isdisjoint(kwargs):
            clone._declared_name = self._declared_name
        return clone

    def tree_flatten(self):
        return [self._value], (self._name, self._derived, self._latex, self.shape, self._scale, self._description)

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj._name, obj._derived, obj._latex, obj.shape, obj._scale, obj._description = aux
        obj._value = children[0]
        return obj

    def __repr__(self):
        return f'Constraint({self._name!r}, scale={self._scale!r})'


def training_range_constraints(emulator, names, namespace=None, scale=0.01):
    """One :class:`Constraint` per parameter of *names*, ``{name: Constraint('<emulator>_range_<name>')}``: the distance of that
    parameter outside an emulator's training range, in units of the range width (see :func:`range_distance`).

    Keyed by parameter, so the posterior can treat each one apart, e.g. a soft wall on one and none on the others, through the
    ``scale`` of the constraint settings (:func:`~desilike.context.override`, wildcard keys allowed). A parameter of the cosmology
    is best declared without *namespace*: every calculator of the emulator then declares the same constraint, which the graph
    unifies into one, applied once."""
    return {name: Constraint(f'{emulator}_range_{name}', namespace=namespace, scale=scale,
                             description=f'distance of {name} outside the {emulator} training range, in units of the range width')
            for name in names}


def range_distance(value, limits, xp=jnp):
    """Distance of *value* outside *limits* ``(low, high)``, in units of the range width (0 inside): the value of a
    :func:`training_range_constraints` constraint."""
    low, high = limits
    return xp.abs(value - xp.clip(value, low, high)) / (high - low)


class ParameterPrior:
    """1D prior distribution.

    logpdf() is JAX-differentiable (jit/grad/vmap compatible).
    sample() uses the JAX PRNG convention: sample(key, shape=()).
    An improper (flat) prior is dist='uniform' with at least one infinite limit.
    """

    def __init__(self, dist='uniform', limits=None, shape=None, **attrs):
        """
        Parameters
        ----------
        dist : str or ParameterPrior
            Distribution name (jax.scipy.stats), or a ParameterPrior to copy.
        limits : tuple, optional
            (low, high) bounds; None/±inf entries become ±inf.
        shape : tuple, optional
            Array shape of the parameter this prior belongs to. None means unset.
        **attrs
            Distribution parameters (e.g. loc=0.3, scale=0.01 for 'norm').
        """
        if isinstance(dist, ParameterPrior):
            for key, value in dist.__dict__.items():
                if key != '_frozen':
                    object.__setattr__(self, key, value)
            object.__setattr__(self, 'attrs', dict(dist.attrs))
            object.__setattr__(self, '_frozen', True)
            return
        if isinstance(dist, dict):
            fields = {**dist, **attrs}
            dist = fields.pop('dist', 'uniform')
            limits = fields.pop('limits', limits)
            shape = fields.pop('shape', shape)
            attrs = fields
        self.dist = str(dist).lower()
        if limits is None:
            limits = (-np.inf, np.inf)
        low, high = limits
        if low is None: low = -np.inf
        if high is None: high = np.inf
        low, high = float(low), float(high)
        if high <= low:
            raise ValueError(f'Prior limits ({low}, {high}): lower >= upper')
        self.limits = (low, high)
        self.shape = tuple(shape) if shape is not None else None
        # Read-only: `__setattr__` already refuses to rebind attributes, and this closes
        # the remaining hole -- a mutable dict reachable through a frozen object. With it
        # the instance is immutable in full, which is what lets `copy` return self.
        self.attrs = MappingProxyType(dict(attrs))
        # The JAX logpdf, sample and ppf closures and the moments (through scipy), built once here; low and high are self.limits.
        dist, attrs = self.dist, self.attrs

        # ── uniform ──────────────────────────────────────────────────────────
        if dist == 'uniform':
            self._is_proper = np.isfinite(low) and np.isfinite(high)
            if not self._is_proper:
                def logpdf(x):
                    x = jnp.asarray(x, dtype=float)
                    return jnp.where((low < x) & (x < high), 0., -jnp.inf)
                self._logpdf_fn = logpdf
                self._sample_fn = None
                self._ppf_fn = None
                finite = [limit for limit in (low, high) if np.isfinite(limit)]
                self._center = float(np.mean(finite)) if finite else 0.
                self._std = np.inf
            else:
                def logpdf(x):
                    return jax.scipy.stats.uniform.logpdf(jnp.asarray(x), loc=low, scale=high - low)
                def sample(key, shape):
                    return jax.random.uniform(key, shape=shape, minval=low, maxval=high, dtype=jnp.float64)
                def ppf(u, low=low, high=high):
                    return low + jnp.asarray(u, dtype=float) * (high - low)
                self._logpdf_fn = logpdf
                self._sample_fn = sample
                self._ppf_fn = ppf
                self._center = (low + high) / 2.
                self._std = (high - low) / float(np.sqrt(12.))

        # ── norm (with optional truncation via truncnorm) ─────────────────────
        elif dist == 'norm':
            self._is_proper = True
            loc = float(attrs.get('loc', 0.))
            scale = float(attrs.get('scale', 1.))
            if np.isinf(low) and np.isinf(high):
                def logpdf(x):
                    return jax.scipy.stats.norm.logpdf(jnp.asarray(x), loc=loc, scale=scale)
                def sample(key, shape):
                    return jax.random.normal(key, shape=shape, dtype=jnp.float64) * scale + loc
                def ppf(u, scale=scale, loc=loc):
                    return jax.scipy.special.ndtri(jnp.asarray(u, dtype=float)) * scale + loc
                self._center, self._std = loc, scale
            else:
                standard_low = float((low - loc) / scale) if np.isfinite(low) else -np.inf
                standard_high = float((high - loc) / scale) if np.isfinite(high) else np.inf
                def logpdf(x):
                    return jax.scipy.stats.truncnorm.logpdf(jnp.asarray(x), standard_low, standard_high, loc=loc, scale=scale)
                # inverse-CDF sampling: uniform → ndtri (inverse normal CDF)
                cdf_low = float(sp.norm.cdf(standard_low))
                cdf_high = float(sp.norm.cdf(standard_high))
                def sample(key, shape, cdf_low=cdf_low, cdf_high=cdf_high, scale=scale, loc=loc):
                    u = jax.random.uniform(key, shape=shape, minval=cdf_low, maxval=cdf_high, dtype=jnp.float64)
                    return jax.scipy.special.ndtri(u) * scale + loc
                truncated_distribution = sp.truncnorm(standard_low, standard_high, loc=loc, scale=scale)
                # The inverse truncated-normal CDF maps u in [0, 1] into the truncated quantile range [cdf_low, cdf_high],
                # then applies the (JAX) inverse normal CDF.
                def ppf(u, cdf_low=cdf_low, cdf_high=cdf_high, scale=scale, loc=loc):
                    return jax.scipy.special.ndtri(cdf_low + jnp.asarray(u, dtype=float) * (cdf_high - cdf_low)) * scale + loc
                self._center, self._std = float(truncated_distribution.mean()), float(truncated_distribution.std())
            self._logpdf_fn = logpdf
            self._sample_fn = sample
            self._ppf_fn = ppf

        # ── other dists via jax.scipy.stats ──────────────────────────────────
        else:
            jax_distribution = getattr(jax.scipy.stats, dist, None)
            if jax_distribution is None or not hasattr(jax_distribution, 'logpdf'):
                raise ValueError(f'Distribution {dist!r} not supported; not found in jax.scipy.stats')
            self._is_proper = True

            if np.isinf(low) and np.isinf(high):
                def logpdf(x):
                    return jax_distribution.logpdf(jnp.asarray(x), **attrs)
            else:
                scipy_distribution = getattr(sp, dist)(**attrs)
                log_norm = float(np.log(max(float(scipy_distribution.cdf(high)) - float(scipy_distribution.cdf(low)), 1e-300)))
                def logpdf(x, log_norm=log_norm, low=low, high=high):
                    x = jnp.asarray(x)
                    return jnp.where((low < x) & (x < high), jax_distribution.logpdf(x, **attrs) - log_norm, -jnp.inf)
            self._logpdf_fn = logpdf

            # sampling and ppf via inverse CDF (scipy, result converted to JAX)
            scipy_distribution = getattr(sp, dist)(**attrs)
            cdf_low = float(scipy_distribution.cdf(low) if np.isfinite(low) else 0.)
            cdf_high = float(scipy_distribution.cdf(high) if np.isfinite(high) else 1.)
            def sample(key, shape, scipy_distribution=scipy_distribution, cdf_low=cdf_low, cdf_high=cdf_high):
                u = jax.random.uniform(key, shape=shape, minval=cdf_low, maxval=cdf_high, dtype=jnp.float64)
                return jnp.asarray(scipy_distribution.ppf(np.asarray(u)), dtype=jnp.float64)
            # jax.scipy.stats has no generic ppf; keep scipy's inverse CDF but expose it
            # through jax.pure_callback so it stays traceable under jit/vmap (same pattern
            # as _is_external=True calculators in graph.py).
            def ppf(u, scipy_distribution=scipy_distribution, cdf_low=cdf_low, cdf_high=cdf_high):
                u = jnp.asarray(u, dtype=jnp.float64)
                def scipy_ppf(quantiles):
                    return np.asarray(scipy_distribution.ppf(cdf_low + np.asarray(quantiles) * (cdf_high - cdf_low)), dtype='f8')
                return jax.pure_callback(
                    scipy_ppf, jax.ShapeDtypeStruct(jnp.shape(u), jnp.float64), u,
                    vmap_method='broadcast_all')
            self._sample_fn = sample
            self._ppf_fn = ppf

            # moments via scipy
            try:
                trunc_name = f'trunc{dist}'
                if not (np.isinf(low) and np.isinf(high)) and hasattr(sp, trunc_name):
                    loc = float(attrs.get('loc', 0.))
                    scale = float(attrs.get('scale', 1.))
                    standard_low = float((low - loc) / scale) if np.isfinite(low) else -np.inf
                    standard_high = float((high - loc) / scale) if np.isfinite(high) else np.inf
                    moments_distribution = getattr(sp, trunc_name)(standard_low, standard_high, **attrs)
                else:
                    moments_distribution = scipy_distribution
                mean, std = float(moments_distribution.mean()), float(moments_distribution.std())
                self._center = mean if np.isfinite(mean) else 0.
                self._std = std
            except Exception:
                self._center, self._std = 0., None
        # The offset that makes logpdf(center) = 0 is part of the prior's definition, so it is
        # computed here, once. It was lazy while `Parameter.clone` rebuilt the prior on every
        # parameter copy -- 37 constructions per emcee step, 83% of the step; parameters are
        # immutable now (`Parameter.copy` returns self) and a run rebuilds ~0.2 priors per step.
        # `ensure_compile_time_eval` so a prior built inside a jit trace still evaluates the
        # constant eagerly instead of staging it out, where `float()` would raise.
        with jax.ensure_compile_time_eval():
            self._logpdf_center = float(self._logpdf_fn(jnp.asarray(self._center)))
        object.__setattr__(self, '_frozen', True)

    def __setattr__(self, name, value):
        if getattr(self, '_frozen', False):
            raise AttributeError(f'{self.__class__.__name__} is immutable; use clone() to get a modified copy')
        object.__setattr__(self, name, value)

    def logpdf(self, x):
        """Return log PDF relative to center: logpdf(x) - logpdf(center) ≤ 0.

        Removing the constant logpdf at the center (= maximum for unimodal
        priors) means the prior contribution is always ≤ 0 and equals 0 at the
        peak, so the posterior equals the likelihood at the best-fit point.
        This matches the behaviour of the backup desilike ``remove_zerolag=True``
        convention.
        """
        return self._logpdf_fn(jnp.asarray(x)) - self._logpdf_center

    def sample(self, key=None, shape=None):
        """Draw samples using JAX PRNG key; raises if prior is improper.

        shape defaults to self.shape (set by Parameter) when None; falls back to ().
        """
        if self._sample_fn is None:
            raise ValueError('Cannot sample from improper prior')
        if key is None:
            key = jax.random.PRNGKey(int(np.random.default_rng().integers(2**32)))
        shape = tuple(np.atleast_1d(shape)) + (self.shape or ()) if shape is not None else self.shape
        return self._sample_fn(key, shape)

    def ppf(self, u):
        """Percent-point function (inverse CDF) at quantile *u* ∈ [0, 1].

        Maps a uniformly distributed value *u* to parameter space using the
        prior's inverse CDF.  This is the prior transform required by nested
        samplers such as ``dynesty`` and ``nautilus``.

        JAX-traceable (``jit``/``vmap``-able): *u* may be a scalar or an array,
        and the return value is a JAX array of the same shape.

        Parameters
        ----------
        u : float or array_like
            Quantile(s) in [0, 1].

        Returns
        -------
        jax.Array
            Parameter value(s) at quantile *u*.

        Raises
        ------
        ValueError
            If the prior is improper (no finite integral).
        """
        if self._ppf_fn is None:
            raise ValueError('Cannot evaluate ppf of improper prior')
        return self._ppf_fn(u)

    def center(self):
        """Return distribution center as a Python float."""
        return self._center

    def std(self):
        """Return distribution std as a Python float, or None if unavailable."""
        return self._std

    def isin(self, x):
        """Return boolean JAX array: True where x is strictly inside limits."""
        x = jnp.asarray(x)
        return (self.limits[0] < x) & (x < self.limits[1])

    def is_proper(self):
        """True if the distribution has a finite integral."""
        return self._is_proper

    def is_limited(self):
        """True if at least one limit is finite."""
        return np.isfinite(self.limits[0]) or np.isfinite(self.limits[1])

    def affine_transform(self, loc=0., scale=1.):
        """Return new ParameterPrior for the transformed variable y = scale * x + loc."""
        state = self.__getstate__()
        low, high = self.limits
        state['limits'] = (low * scale + loc if np.isfinite(low) else low, high * scale + loc if np.isfinite(high) else high)
        if 'loc' in state:
            state['loc'] = state['loc'] * scale + loc
        if 'scale' in state:
            state['scale'] = state['scale'] * abs(scale)
        return ParameterPrior(**state)

    def __getstate__(self):
        state = {'dist': self.dist, 'limits': self.limits}
        if self.shape is not None:
            state['shape'] = self.shape
        state.update(self.attrs)
        return state

    def __setstate__(self, state):
        self.__init__(**state)

    def __eq__(self, other):
        return (type(other) is type(self) and self.dist == other.dist and self.limits == other.limits
                and self.attrs == other.attrs and self.shape == other.shape)

    def __repr__(self):
        parts = [repr(self.dist)]
        if self.is_limited():
            parts.append(f'limits={self.limits}')
        parts += [f'{key}={value}' for key, value in self.attrs.items()]
        if self.shape is not None:
            parts.append(f'shape={self.shape}')
        return f'ParameterPrior({", ".join(parts)})'

    def clone(self, **kwargs):
        """Return a new ParameterPrior with selected attributes overridden."""
        state = self.__getstate__()
        state.update(kwargs)
        return ParameterPrior(**state)

    def copy(self):
        # Immutable in full (frozen attributes, read-only `attrs`), so a copy needs no state
        # of its own: a distinct object sharing this one's instance dict. The closures and the
        # centering constant -- the whole cost of a construction -- are shared rather than
        # recomputed. Samplers copy parameters freely.
        new = object.__new__(self.__class__)
        object.__setattr__(new, '__dict__', self.__dict__)
        return new


class ParameterFiniteDifference:
    """Finite-difference specification for a parameter (``param.fd``).

    Parameters
    ----------
    eps : float or (float, float), optional
        Step size; a pair means asymmetric (below, above) steps.  ``None`` falls back to
        ``param.ref.std()`` at the consumer.
    acc : int, default=2
        Derivative accuracy (number of extra stencil points).
    transform : str, optional
        Named expansion-variable transform (see ``differentiation._FD_TRANSFORMS``, e.g. ``'sqrt'``);
        with a transform, ``eps`` and ``center`` are in transformed units and
        transform-aware consumers (``differentiate(fd_transform=True)``)
        take derivatives w.r.t. the transformed variable.
    center : float, optional
        Preferred expansion anchor (transformed units when ``transform`` is set); used by
        the default fit center (desilike_bak's ``param.delta`` semantics).
    limits : (float, float), optional
        Range, in parameter units (mapped through ``transform``
        internally): the order-n stencil then uses n + 1 Chebyshev-Lobatto nodes spanning
        this range, with every derivative taken from the full node set -- the resulting
        order-n Taylor is identically the degree-n Chebyshev interpolant over the range
        (near-minimax over the range instead of anchor-local).  Mutually exclusive with
        ``eps``; ``acc`` is ignored in this mode.  ``center`` (or the range midpoint)
        still sets the default expansion anchor.
    """

    def __init__(self, eps=None, acc=2, transform=None, center=None, limits=None):
        if eps is not None and limits is not None:
            raise ValueError('eps and limits are mutually exclusive: eps sets a step-based '
                             '(Taylor) stencil, limits a Chebyshev collocation range')
        if eps is not None:
            if hasattr(eps, '__len__'):
                eps_below, eps_above = (float(value) for value in eps)
                eps = eps_below if eps_below == eps_above else (eps_below, eps_above)
            else:
                eps = float(eps)
        self.eps = eps
        self.acc = int(acc)
        self.transform = str(transform) if transform is not None else None
        self.center = float(center) if center is not None else None
        self.limits = tuple(float(value) for value in limits) if limits is not None else None
        object.__setattr__(self, '_frozen', True)

    def __setattr__(self, name, value):
        if getattr(self, '_frozen', False):
            raise AttributeError(f'{self.__class__.__name__} is immutable; use clone() to get a modified copy')
        object.__setattr__(self, name, value)

    def __getstate__(self):
        return {'eps': list(self.eps) if isinstance(self.eps, tuple) else self.eps,
                'acc': self.acc, 'transform': self.transform, 'center': self.center,
                'limits': list(self.limits) if self.limits is not None else None}

    def __setstate__(self, state):
        self.__init__(**state)

    def __eq__(self, other):
        return (type(other) is type(self) and self.eps == other.eps and self.acc == other.acc
                and self.transform == other.transform and self.center == other.center
                and self.limits == other.limits)

    def __repr__(self):
        parts = [f'{name}={getattr(self, name)!r}' for name in ('eps', 'acc', 'transform', 'center', 'limits')
                 if getattr(self, name) is not None and not (name == 'acc' and self.acc == 2)]
        return f'ParameterFiniteDifference({", ".join(parts)})'

    def clone(self, **kwargs):
        """Return a new ParameterFiniteDifference with selected attributes overridden."""
        state = self.__getstate__()
        state.update(kwargs)
        return ParameterFiniteDifference(**state)

    def copy(self):
        # Immutable, like ParameterPrior: a distinct object over the same instance dict.
        new = object.__new__(self.__class__)
        object.__setattr__(new, '__dict__', self.__dict__)
        return new


class Parameter(Variable):
    """A single named parameter with prior, value, and metadata.

    Names may embed a namespace using NAMESPACE_SEP ('.'): e.g. 'galaxy.b1'.
    An optional ``namespace`` keyword prepends to whatever is parsed from ``name``.
    """

    _solved_values = frozenset(['best', 'marg'])

    def __init__(self, name, value=None, prior=None, ref=None, latex=None, fixed=None,
                 derived=False, shape=None, fd=None,
                 namespace=None, depends=None):
        """
        Parameters
        ----------
        name : str or Parameter
            Parameter name, optionally namespace-prefixed (e.g. 'galaxy.b1').
            If a Parameter, copy-construct from it (all other args ignored).
        value : float, optional
            Default value. Inferred from prior center when omitted and prior is proper.
        prior : ParameterPrior, dict, or None
            Prior distribution. Defaults to improper flat.
        ref : ParameterPrior, dict, or None
            Reference distribution (expected posterior). Defaults to copy of prior.
        latex : str, optional
            LaTeX string (without surrounding $).
        fixed : bool, optional
            Whether the parameter is fixed. Defaults to True when no prior/ref given.
        derived : bool, str or Calculator
            False (default), True (an output, computed by the calculator holding it), 'best' or 'marg' (solved), an expression
            of the names in *depends* (e.g. ``'b1p / template.sigma8'``), or the calculator that computes this parameter: it sets
            ``.value`` when it runs, before any calculator reading the parameter does (``param.update(derived=self)`` in its
            constructor).  :meth:`update` with a computed ``derived`` (True, an expression, a calculator) drops the prior (flat,
            adding nothing), unless *prior* is given with it.
        shape : tuple or None
            Array shape; () for scalars. None (default) infers shape from value when provided,
            falling back to () when value is absent.
        fd : ParameterFiniteDifference, dict or None
            Finite-difference specification (step ``eps``, accuracy ``acc``, expansion-variable
            ``transform``, anchor ``center``); a dict of those fields also works.
            None means defaults (``eps`` falls back to ``ref.std()`` at the consumer).
        namespace : str, optional
            Namespace prefix prepended to the parsed name.
        depends : dict or list, optional
            Dependencies for the derived expression: either a dict mapping placeholder
            names to Parameter/Variable objects or calculators (whose attributes the expression reads, e.g. ``template.sigma8``),
            or a list of Parameter/Variable objects whose ``.name`` attribute is used as the placeholder name.  A calculator
            given here is a dependency of the graph, as if the calculators reading this parameter held it.
        """
        def build_call_fn():
            # The derived expression is compiled once into a callable of no argument, which reads the values of its depends.
            depends = dict(self.depends)

            # Parameter names may contain dots (e.g. "LRG_ell0.b1"), which are not valid
            # Python identifiers. Substitute dots before compiling; restore mapping in locals.
            safe_keys = {key: key.replace('.', '__dot__') for key in depends}
            expression = self._derived
            for key in sorted(safe_keys, key=len, reverse=True):
                if '.' in key:
                    expression = expression.replace(key, safe_keys[key])

            code = compile(expression, '<derived>', 'eval')   # the Python builtin, not desilike's build
            namespace = {'__builtins__': {}, 'np': np, 'jnp': jnp}

            def call_fn(overrides=None):
                # a Variable is read by value, a calculator as itself (its attributes are its outputs); *overrides* replace values by key
                values = {key: dep.value if isinstance(dep, Variable) else dep for key, dep in depends.items()}
                values.update(overrides or {})
                return eval(code, namespace, {safe_keys[key]: value for key, value in values.items()})  # noqa: S307

            try:
                call_fn()
            except NameError as exc:
                raise NameError(f"derived expression {self._derived!r} references unknown name: {exc}") from exc
            except Exception:
                pass

            return call_fn

        if isinstance(name, Parameter):
            self.__dict__.update(name.__dict__)
            self.depends = dict(name.depends)
            if isinstance(self._derived, str) and self._derived not in self._solved_values:
                self._call_fn = build_call_fn()
            else:
                self._call_fn = None
            return

        _set_declarer(self)
        # Parse full name: namespace kwarg (if any) prefixes the embedded namespace in name
        parts = str(name).split(NAMESPACE_SEP)
        basename = parts[-1]
        embedded_namespace = NAMESPACE_SEP.join(parts[:-1])
        if namespace:
            full_namespace = NAMESPACE_SEP.join(filter(None, [namespace, embedded_namespace]))
        else:
            full_namespace = embedded_namespace
        self._name = NAMESPACE_SEP.join([full_namespace, basename]) if full_namespace else basename
        self._latex = latex
        self._call_fn = None  # set early so value setter guard works during __init__

        # Prior
        if prior is None:
            self.prior = ParameterPrior()
        elif isinstance(prior, ParameterPrior):
            self.prior = prior.copy()
        else:
            self.prior = ParameterPrior(**prior)

        # Value and shape: set shape first when explicit, then assign value.
        # When shape=None, infer from value; fall back to () when value is absent.
        if value is not None:
            array = np.asarray(value)
            self.shape = array.shape if shape is None else (tuple(shape) if shape else ())
            self.value = float(array) if array.shape == () else array
        else:
            self.shape = () if shape is None else (tuple(shape) if shape else ())
            if self.prior.is_proper():
                self._value = self.prior.center()
            else:
                self._value = None

        # Ref: defaults to copy of prior
        if ref is None:
            self.ref = self.prior.copy()
        elif isinstance(ref, ParameterPrior):
            self.ref = ref.copy()
        else:
            self.ref = ParameterPrior(**ref)

        # fixed: True when no prior/ref explicitly provided, except for a solved parameter (derived='best' / 'marg'),
        # which needs no prior. A fixed derived='best' / 'marg' parameter is not solved (see `solved`): it stays at its value.
        if fixed is None:
            fixed = prior is None and ref is None and derived not in self._solved_values
        self.fixed = bool(fixed)

        # derived expression and depends mapping
        if not depends:
            self.depends = {}
        elif isinstance(depends, dict):
            self.depends = dict(depends)
        else:
            self.depends = {dep.name: dep for dep in depends}
        self._writer = derived if isinstance(derived, Node) and not isinstance(derived, Variable) else None
        if isinstance(derived, str):
            self._derived = derived
            self._call_fn = build_call_fn() if derived not in self._solved_values else None
        else:
            self._derived = bool(derived)
            self._call_fn = None
        for attr in ('prior', 'ref'):
            distribution = getattr(self, attr)
            if distribution.shape is None:
                setattr(self, attr, distribution.clone(shape=self.shape))
            elif distribution.shape != self.shape:
                raise ValueError(f'{attr} shape {distribution.shape} inconsistent with parameter shape {self.shape}')
        # Finite-difference spec: None (defaults), a dict of ParameterFiniteDifference
        # fields, or a ParameterFiniteDifference instance.
        if fd is None:
            fd = ParameterFiniteDifference()
        elif isinstance(fd, dict):
            fd = ParameterFiniteDifference(**fd)
        elif isinstance(fd, ParameterFiniteDifference):
            fd = fd.copy()
        else:
            raise TypeError(f'fd must be None, a dict or a ParameterFiniteDifference; got {type(fd)}')
        self._fd = fd

    # ── derived property (overrides Variable.derived; read-only after init) ──────

    @property
    def derived(self):
        return self._derived

    # ── value setter override: block direct assignment on derived-expression params ──

    @Variable.value.setter
    def value(self, value):
        if self._call_fn is not None:
            raise AttributeError(f"'{self._name}': cannot set value on a parameter with a derived expression; use update(value=...)")
        Variable.value.fset(self, value)

    def _dependencies(self):
        # an expression depends on the Variables it reads and on the calculators it reads as themselves (``template.sigma8``)
        return list(self.depends.values()) if self._call_fn is not None else super()._dependencies()

    def __call__(self):
        """Evaluate derived expression (if any), set and return self.value."""
        if self._call_fn is not None:
            self._value = self._call_fn()
        return self._value

    # ── read-only properties ──────────────────────────────────────────────────
    # basename / namespace / latex() are inherited from Variable.

    @property
    def fd(self):
        """Finite-difference specification (:class:`ParameterFiniteDifference`)."""
        return self._fd

    def sample(self, key, shape=None):
        """Draw a sample from the prior; shape defaults to self.shape via prior.shape."""
        return self.prior.sample(key, shape=shape)

    @property
    def varied(self):
        return not self.fixed

    @property
    def solved(self):
        """Whether the parameter is solved for (derived='best' / 'marg'); a fixed one stays at its value."""
        return self._derived in self._solved_values and not self.fixed

    @property
    def input(self):
        """Whether parameter should be fed as input to calculator."""
        return ((self._derived is False) or isinstance(self._derived, str)) and not self.depends

    # latex() is inherited from Variable.

    # ── cloning / serialisation ───────────────────────────────────────────────

    def update(self, **kwargs):
        """Re-initialize in-place with overridden attributes; value= bypasses the derived-expression guard.

        Outside the constructor of the calculator that declares this parameter, the fields given are the user's settings, a namespace
        included: an ``update()`` of that calculator keeps them, while its other fields follow the new declaration. A ``namespace`` given
        replaces the current one; ``name`` and ``basename`` are fixed by the declaration and refused.

        A computed ``derived`` (True, an expression, a calculator) makes the parameter no longer sampled: its prior is the one given
        with it, none by default.  The prior it was declared with would otherwise apply to its computed value, on top of the priors
        of what it is computed from.
        """
        derived = kwargs.get('derived', False)
        if derived is True or (isinstance(derived, Node) and not isinstance(derived, Variable)) or (isinstance(derived, str) and derived not in self._solved_values):
            kwargs.setdefault('prior', None)   # the prior becomes flat, adding nothing; `fixed` is left alone, as a calculator may branch on it
        return super().update(**kwargs)

    def clone(self, **kwargs):
        """Return a copy with selected attributes overridden.

        Passing ``namespace`` replaces the current namespace (rather than prepending).
        """
        state = self.__getstate__()
        if 'namespace' in kwargs:
            namespace = kwargs.pop('namespace')
            state['name'] = self.basename  # strip current namespace
            kwargs['namespace'] = namespace
        state.update(kwargs)
        clone = Parameter(**state)
        clone._user_fields = self._user_fields
        if _NAME_FIELDS.isdisjoint(kwargs):
            clone._declared_name = self._declared_name
        return clone

    def __copy__(self):
        new = object.__new__(self.__class__)
        new.__dict__.update(self.__dict__)
        new.depends = dict(self.depends)
        # `prior`, `ref` and `_fd` are immutable, so the references `__dict__.update` already
        # installed ARE the copies: re-assigning `x.copy()` over them was a no-op with a cost.
        return new

    def __getstate__(self, to_file=False):
        state = {
            'name': self._name,
            'prior': self.prior if to_file else self.prior.__getstate__(),
            'ref': self.ref if to_file else self.ref.__getstate__(),
            'latex': self._latex,
            'fixed': self.fixed,
            'derived': self._writer if self._writer is not None and not to_file else self._derived,
            'shape': list(self.shape) if to_file else self.shape,
            'fd': self._fd if to_file else self._fd.__getstate__(),
            # a calculator is not written to file (an expression reading one is left as stored when read back)
            'depends': {key: dep.name if isinstance(dep, Variable) else None for key, dep in self.depends.items()} if to_file else dict(self.depends),
        }
        if to_file:
            file_state = {'attrs': {'meta': json.dumps({'__class__': 'Parameter', **state}, cls=ParameterEncoder)}}
            if self._value is not None:
                file_state['value'] = np.asarray(self._value)
            return file_state
        state['value'] = self._value
        return state

    def __setstate__(self, state):
        if 'attrs' in state:
            # file format: metadata in JSON, value as numpy dataset
            raw = state['attrs'].get('meta', '{}')
            if isinstance(raw, bytes):
                raw = raw.decode()
            def object_hook(fields):
                # ParameterPrior and ParameterFiniteDifference are rebuilt from their JSON fields.
                if fields.get('__class__') == 'ParameterFiniteDifference':
                    fields = dict(fields)
                    fields.pop('__class__')
                    return ParameterFiniteDifference(**fields)
                if fields.get('__class__') == 'ParameterPrior':
                    fields = dict(fields)
                    fields.pop('__class__')
                    if fields.get('limits') is not None:
                        fields['limits'] = tuple(fields['limits'])   # __init__ maps None to +-inf
                    if fields.get('shape') is not None:
                        fields['shape'] = tuple(fields['shape'])
                    return ParameterPrior(**fields)
                return fields

            meta = json.loads(raw, object_hook=object_hook)
            fd = meta.get('fd')
            if fd is None:
                # legacy file keys; a 3-tuple fd_eps is (center, eps_below, eps_above)
                eps, center = meta.get('fd_eps'), None
                if eps is not None and hasattr(eps, '__len__'):
                    center, eps_below, eps_above = eps
                    eps = (eps_below, eps_above)
                fd = ParameterFiniteDifference(eps=eps, acc=meta.get('fd_acc', 2),
                                               transform=meta.get('fd_transform'), center=center)
            derived = meta.get('derived', False)
            # an expression with dependencies is compiled only once they are resolved (VariableCollection.__setstate__, second pass,
            # update(depends=...)): compiling it here, before, fails on the dependencies' names
            deferred = isinstance(derived, str) and bool(meta.get('depends', {}))
            self.__init__(
                name=meta['name'], value=state.get('value'),
                prior=meta.get('prior'), ref=meta.get('ref'),
                latex=meta.get('latex'), fixed=meta.get('fixed', True),
                derived=False if deferred else derived,
                shape=tuple(meta.get('shape', [])),
                fd=fd, depends={})
            if deferred:
                self._derived = derived  # left uncompiled (value as stored) if its dependencies are not in the collection
            # depends resolved later by VariableCollection.__setstate__
        else:
            # in-memory format: feed directly to __init__
            self.__init__(**state)

    def tree_flatten(self):
        # aux = self (minus _value); hash/eq based on name so same-named params share a trace.
        return [self._value], self

    @classmethod
    def tree_unflatten(cls, param, children):
        obj = cls.__new__(cls)
        obj.__dict__.update(param.__dict__)
        obj._value = children[0]
        return obj

    def __repr__(self):
        return f'Parameter({self._name!r}, {"fixed" if self.fixed else "varied"})'


def _flat_to_dict(sample, varied_params):
    """Convert a flat ``(ndim,)`` array to a ``{name: shaped_array}`` dict.

    Parameters
    ----------
    sample : numpy.ndarray, shape (ndim,)
    varied_params : VariableCollection

    Returns
    -------
    dict
        Maps each parameter name to an array of shape ``param.shape``, or a
        scalar when ``param.shape`` is empty.  The values keep the dtype of
        *sample* (so this stays JAX-traceable when *sample* is a tracer).
    """
    cumsize = np.cumsum([0] + [param.size for param in varied_params])
    result = {}
    for param_idx, param in enumerate(varied_params):
        chunk = sample[cumsize[param_idx]:cumsize[param_idx + 1]]
        result[param.name] = chunk.reshape(param.shape) if param.shape else chunk[0]
    return result


@register_type
class VariableCollection:
    """Ordered collection of Variable (or Parameter) instances.

    Accepts at construction:
    - dict-of-dicts: {'omega_m': {'value': 0.3, 'prior': {...}}, ...}
    - dict-of-scalars: {'omega_m': 0.3, ...}  (backward compat)
    - list of Variable/Parameter or dicts
    - another VariableCollection (shallow copy)
    """

    _name = 'VariableCollection'

    def __init__(self, data=None):
        self._data = []
        if data is None:
            return
        if isinstance(data, VariableCollection):
            self._data = list(data._data)
            return
        variables = []
        if isinstance(data, list):
            for item in data:
                if isinstance(item, Variable):
                    variables.append(item)
                elif isinstance(item, dict):
                    variables.append(Parameter(**item))
                else:
                    raise ValueError(f'Cannot interpret {item!r} as Variable')
        elif isinstance(data, dict):
            for name, config in data.items():
                if isinstance(config, Variable):
                    variables.append(config)
                elif isinstance(config, dict):
                    variables.append(Parameter(name=name, **config))
                else:
                    # scalar or array value: backward-compatible {'omega_m': 0.3}
                    variables.append(Parameter(name=name, value=config))
        else:
            raise ValueError(f'Cannot construct VariableCollection from {type(data).__name__}')
        # This does what `set` does for each in turn (a same-named variable replaces the earlier one, in its position) without the linear
        # scan of `set`, so building a collection is linear in its size.
        positions = {}
        for variable in variables:
            if variable.name in positions:
                self._data[positions[variable.name]] = variable
            else:
                positions[variable.name] = len(self._data)
                self._data.append(variable)

    def set(self, param):
        """Insert or replace a variable by name."""
        if not isinstance(param, Variable):
            raise ValueError(f'{param!r} is not a Variable')
        for param_idx, existing in enumerate(self._data):
            if existing.name == param.name:
                self._data[param_idx] = param
                return
        self._data.append(param)

    def __getitem__(self, key):
        if isinstance(key, int):
            return self._data[key]
        for param in self._data:
            if param.name == key:
                return param
        raise KeyError(f'Variable {key!r} not found')

    def get(self, key, default=None):
        """Return the variable named *key*, or *default* if not found (dict-like; no int/wildcard support)."""
        for param in self._data:
            if param.name == key:
                return param
        return default

    def __contains__(self, item):
        name = item.name if isinstance(item, Variable) else str(item)
        return any(param.name == name for param in self._data)

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def names(self, **kwargs):
        """Return list of variable names, optionally after select(**kwargs)."""
        if kwargs:
            return [param.name for param in self.select(**kwargs)]
        return [param.name for param in self._data]

    def select(self, **kwargs):
        """Return new collection containing variables whose attributes match all kwargs.

        String-valued attributes ``name``, ``basename``, and ``namespace``
        support ``*`` wildcards and ``[start:stop:step]`` index range patterns
        (see :func:`find_names`).  All other attributes are matched with
        equality; if the supplied value is a sequence each element is tried.

        Examples
        --------
        >>> col.select(name='omega_*')           # wildcard
        >>> col.select(name='a_[0:3]')           # index range 0,1,2
        >>> col.select(derived=False)            # exact match
        """
        _name_attrs = {'name', 'basename', 'namespace'}
        result = type(self)()
        result._data = []
        allnames_cache = {}  # cached per string attribute key
        for param in self._data:
            match = True
            for key, value in kwargs.items():
                param_value = getattr(param, key, None)
                if key in _name_attrs:
                    # Build the per-key candidate list once
                    if key not in allnames_cache:
                        allnames_cache[key] = [getattr(other, key, None) for other in self._data]
                    candidates = allnames_cache[key]
                    matched_names = find_names(candidates, value)
                    key_match = param_value in matched_names
                else:
                    key_match = (value == param_value)
                    if not key_match:
                        try:
                            key_match = any(option == param_value for option in value)
                        except TypeError:
                            pass
                if not key_match:
                    match = False
                    break
            if match:
                result._data.append(param)
        return result

    def __add__(self, other):
        """Merge two collections; variables in other override those with the same name."""
        result = VariableCollection(self)
        for param in VariableCollection(other):
            result.set(param)
        return result

    def __sub__(self, other):
        """Return collection with variables from other removed."""
        other = VariableCollection(other)
        result = VariableCollection()
        for param in self._data:
            if param not in other:
                result._data.append(param)
        return result

    def __repr__(self):
        return f'VariableCollection({self.names()})'

    # ── serialisation ─────────────────────────────────────────────────────────

    def __getstate__(self, to_file=False):
        """Return a state dict for this collection.

        Parameters
        ----------
        to_file : bool
            When ``False`` (default) each entry is a plain Python dict suitable
            for in-memory copy/pickle.  When ``True`` each entry uses the
            file-ready format produced by :meth:`Variable.__getstate__` /
            :meth:`Parameter.__getstate__` (numpy value as a native dataset,
            all other metadata as a JSON string); a ``'__names__'`` array
            preserves insertion order and a root ``'attrs'`` carries the class
            tag used by :func:`~desilike.utils.read` for dispatch.
        """
        state = {}
        if to_file:
            state['attrs'] = {'__class__': self._name}
            state['__names__'] = np.array([variable.name for variable in self._data])
        for variable in self._data:
            state[variable.name] = variable.__getstate__(to_file=True) if to_file else variable._record_state()
        return state

    def __setstate__(self, state):
        """Populate from a state dict produced by :meth:`__getstate__`."""
        self._data = []
        is_file = 'attrs' in state and '__class__' in state.get('attrs', {})

        # Determine ordered names
        if is_file:
            names = [str(name) for name in state.get('__names__', [])]
        else:
            names = [key for key in state if key not in ('__names__', 'attrs')]

        # Helper: determine Variable vs Parameter from a sub-state
        def is_parameter(param_state):
            if 'attrs' in param_state:
                raw = param_state['attrs'].get('meta', '{}')
                if isinstance(raw, bytes):
                    raw = raw.decode()
                return json.loads(raw).get('__class__') == 'Parameter'
            return 'prior' in param_state

        # First pass: build objects (depends left empty for file format)
        params_by_name = {}
        for name in names:
            param_state = state[name]
            cls = Parameter if is_parameter(param_state) else Variable
            param = cls.__new__(cls)
            param.__setstate__(param_state)
            params_by_name[param.name] = param

        # Second pass: resolve depends (file format stores them as name-strings)
        if is_file:
            for name in names:
                param_state = state[name]
                if not is_parameter(param_state):
                    continue
                raw = param_state['attrs'].get('meta', '{}')
                if isinstance(raw, bytes):
                    raw = raw.decode()
                dep_names = json.loads(raw).get('depends', {})
                if dep_names:
                    resolved = {key: params_by_name[dep_name] for key, dep_name in dep_names.items() if dep_name in params_by_name}
                    if len(resolved) == len(dep_names):  # otherwise the expression stays uncompiled, at the value stored (e.g. one reading a calculator)
                        params_by_name[name].update(depends=resolved)

        self._data = [params_by_name[name] for name in names if name in params_by_name]

    def tree_flatten(self):
        return [param._value for param in self._data], tuple(self._data)

    @classmethod
    def tree_unflatten(cls, params, children):
        obj = cls.__new__(cls)
        obj._data = []
        for param, value in zip(params, children):
            new_param = param.__class__.__new__(param.__class__)
            new_param.__dict__.update(param.__dict__)
            new_param._value = value
            obj._data.append(new_param)
        return obj

    def write(self, filename):
        """Write to an HDF5 or text file.

        The format is determined by the file extension:

        - ``.h5`` / ``.hdf5`` — HDF5 via h5py; each parameter's value is stored
          as a native dataset and all other metadata as a JSON string attribute.
        - ``.txt`` — directory of ``.txt`` / ``.json`` files (useful for
          human-readable inspection).

        Parameters
        ----------
        filename : str
        """
        _utils_write(filename, self)

    @classmethod
    def read(cls, filename):
        """Read from an HDF5 or text file written by :meth:`write`.

        Parameters
        ----------
        filename : str

        Returns
        -------
        VariableCollection
        """
        return _utils_read(filename)


# VariableCollection is not a Node, so it does not auto-register via Node.__init_subclass__.
jax.tree_util.register_pytree_node(VariableCollection, lambda collection: collection.tree_flatten(), VariableCollection.tree_unflatten)



def expand_dict(mapping, names):
    """Expand a (possibly wildcard) dict to cover all *names*.

    Parameters
    ----------
    mapping : dict, sequence, or scalar
        Input mapping.  A bare scalar is treated as ``{'*': mapping}`` (applied to
        all names).  A sequence is zipped with *names*.  Wildcard ``*`` in
        keys matches any suffix.
    names : list of str
        Target parameter names.

    Returns
    -------
    dict
        A dict with exactly the keys in *names*.

    Examples
    --------
    >>> expand_dict({'*': 2}, ['a', 'b'])
    {'a': 2, 'b': 2}
    >>> expand_dict({'a*': 2, 'b': 1}, ['a1', 'a2', 'b'])
    {'a1': 2, 'a2': 2, 'b': 1}
    """
    expanded = dict.fromkeys(names)
    if isinstance(mapping, (list, tuple)):
        mapping = dict(zip(names, mapping))
    if not hasattr(mapping, 'items'):
        mapping = {'*': mapping}
    for template, value in mapping.items():
        for matched_name in find_names(names, template):
            expanded[matched_name] = value
    return expanded


def truncate_priors(params, ranges):
    """Intersect each parameter's prior limits in *params* with *ranges*.

    Shared backend of the emulator-backed calculators' ``truncate_priors`` classmethods
    (:meth:`~desilike.theories.primordial_cosmology.ACECosmology.truncate_priors`, the comet and
    jaxeffort theories): outside their training ranges those calculators violate their training-range
    :class:`Constraint` (``-inf`` in the :class:`~desilike.base.Posterior` for samplers) — an effective prior truncation
    regardless; this makes it explicit, so prior draws (e.g. the initial particles of
    nested / SMC samplers) always land at a finite log-likelihood.

    Parameters
    ----------
    params : VariableCollection
        Parameters whose priors to truncate; the matching non-derived Parameters are updated
        in place.  Names in *ranges* without a matching Parameter (or whose Parameter has no
        prior) are ignored, as are priors already narrower than their range.
    ranges : dict
        ``{parameter name: (low, high)}`` training ranges.

    Returns
    -------
    VariableCollection
        *params*, with each matching prior's limits intersected with its range.
    """
    for name, (low, high) in ranges.items():
        if name not in params:
            continue
        param = params[name]
        prior = param.prior
        if getattr(param, 'derived', False) or prior is None:
            continue
        limits = (max(low, prior.limits[0]), min(high, prior.limits[1]))
        if limits != prior.limits:
            param.update(prior=dict(dist=prior.dist, limits=limits, shape=prior.shape, **prior.attrs))
    return params
