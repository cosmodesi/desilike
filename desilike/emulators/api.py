"""``emulate`` for desilike calculators -- the same call as in cosmoprimo, no adapter to type.

    from desilike.emulators import emulate

    emu = Emulator(theory)                                  # Space from the parameters' own ref
    emu = Emulator(theory, Space(samples=chain), budget=4)  # or say where accuracy is required
    emu.train()

    emulated = emulate(theory, budget=4).to_calculator()    # or both in one call

Like cosmoprimo's, this is a :class:`~cosmoprimo.emulators.tools.Emulator` subclass -- what a
desilike calculator knows about itself (its compiled graph, its pytree state) lives in
:class:`CalculatorEmulator`, not in anything the user has to construct.
"""

import importlib
import pickle

import numpy as np

from cosmoprimo.emulators.tools import Emulator as _Emulator, Space as BaseSpace

from desilike.base import copy, get_params
from desilike.calculator import replace
from desilike.emulators.engines import as_desilike_engine
from desilike.parameter import Constraint, Variable, VariableCollection


class Space(BaseSpace):
    """:class:`~cosmoprimo.emulators.tools.Space`, with a desilike calculator as a default.

        Space(theory)                       # extents from each Parameter's `ref`
        Space(theory, params=['h', 'n_s'])  # a subset
        Space(bounds={'h': (0.6, 0.8)})     # or the base class's own forms

    ``ref`` is used rather than ``prior`` because the region an emulator must cover is where the
    chain lives, not where the prior allows. Over-covering is the most expensive mistake
    available: shrinking a prior-width box to a posterior-sized one was worth 23x at fixed node
    count. A chain or a covariance beats both -- ``Space(samples=chain)``.
    """
    def __init__(self, calculator=None, params=None, nsigma=3., clip=None, bounds=None, **kwargs):
        """The box comes from the parameters themselves, never from ``prior`` alone.

        A prior says what is allowed, not where the chain lives, and desilike's defaults are
        deliberately generous -- h in [0.1, 10], m_ncdm up to 5 eV.  Emulating over that box does
        not merely waste nodes: it asks the Boltzmann code for cosmologies it refuses, and the
        training dies at a node rather than at the call that set it up.

        The range must be **declared**, never synthesised: ``fd.limits`` when set -- a collocation
        range declared for exactly this purpose -- else finite ``ref`` limits.  It is then
        intersected with finite ``prior`` limits, so the emulator is never asked for a point the
        prior forbids.

        A step size is not a range: a box synthesised from ``fd.eps`` where neither was declared
        was measured 2-5x wider than the posterior it had to cover.  A parameter with nothing declared raises
        here, naming itself, rather than being given a box nobody chose.

        Parameters
        ----------
        clip : dict, default=None
            ``{name: (low, high)}`` valid ranges of whatever computes downstream -- an emulated
            cosmology violates its constraints outside its training ranges, such a node is refused as
            non-finite, and one non-finite node poisons every
            Chebyshev coefficient.  The box is inset from these by 1e-3 of their width rather than
            merely clipped to them: nodes include the endpoints, and a node landing a ULP outside
            (a box clipped exactly to omega_b >= 0.02 produced 0.019999999999999997) is refused.
            Matched by name, then by basename.
        bounds : dict, default=None
            ``{name: (low, high)}`` overriding the derived box for those parameters.  Needed
            wherever the physical region is not a box in these coordinates: a w0waCDM grid is a
            rectangle in (w0, wa), so it pokes into w0 + wa >= 0, where the prior is -inf and CLASS
            returns non-finite values.
        """
        if calculator is None:
            super().__init__(params=params, nsigma=nsigma, bounds=bounds, **kwargs)
            return
        from desilike.base import get_params

        # `get_params`, not `build`: it builds the dependency graph and stops, where `build` would
        # also run every node's __post_init__ and __call__ -- a whole pipeline evaluation just to
        # read parameter metadata.
        #
        # VARIED only: a fixed parameter has a `ref` like any other, and emulating one is a silent
        # error -- the grid spends nodes on an axis the calculator never moves along, and can ask
        # for values it rejects (a fixed m_ncdm once produced a node at -8e-08).  `select` also
        # drops bare `Variable`s, which carry no `varied` attribute, so everything surviving it is
        # a `Parameter`: `ref` is always set (it falls back to a copy of the prior) and
        # `ParameterPrior.limits` is always a pair.
        selected = get_params(calculator).select(varied=True, derived=False)
        if params is not None:
            selected = [param for param in selected if param.name in params]
        bounds, clip = dict(bounds or {}), dict(clip or {})
        limits, missing = {}, []
        for param in selected:
            if param.name in bounds:
                low, high = (float(value) for value in bounds[param.name])
            else:
                # A declared range, never a synthesised one: `fd.limits` first (a collocation
                # range declared for exactly this purpose), else `ref` limits.
                declared = param.fd.limits if param.fd.limits is not None else param.ref.limits
                low, high = (float(limit) for limit in declared)
                if not np.isfinite([low, high]).all():
                    missing.append(param.name)
                    continue
                # Never ask for a point the prior forbids.
                prior_low, prior_high = (float(limit) for limit in param.prior.limits)
                if np.isfinite(prior_low):
                    low = max(low, prior_low)
                if np.isfinite(prior_high):
                    high = min(high, prior_high)
                valid = clip.get(param.name, clip.get(param.basename))
                if valid is not None:
                    # Inset, not merely clipped: see the `clip` docstring.
                    valid_low, valid_high = (float(limit) for limit in valid)
                    inset = 1e-3 * (valid_high - valid_low)
                    low, high = max(low, valid_low + inset), min(high, valid_high - inset)
            if not high > low:
                raise ValueError(f'empty emulation range for {param.name!r}: [{low}, {high}]')
            limits[param.name] = (low, high)
        if missing:
            raise ValueError(
                f'{type(calculator).__name__} parameter(s) {missing} have no finite range to '
                f'emulate over. Declare one -- `Parameter(..., fd={{"limits": [low, high]}})` or '
                f'finite `ref` limits -- or pass explicit `bounds`, a covariance or samples, or '
                f'fix the parameters you do not want emulated.')
        if not limits:
            raise ValueError(f'no varied parameter of {type(calculator).__name__} declares a '
                             f'range; nothing to emulate')
        super().__init__(bounds=limits, nsigma=nsigma, **kwargs)


#: Prefix marking an emulated DERIVED parameter, as opposed to a pytree child. Subclasses that
#: override ``transform`` must carry these through untouched -- they are not part of the state.
DERIVED = 'derived.'


def _vmap_nodes(function):
    """*function* of the parameters of a training node, also taking those of a batch of nodes: arrays, see ``batch_size`` in ``train``."""
    def run(params):
        import jax

        return (jax.vmap(function) if any(np.ndim(value) for value in params.values()) else function)(params)

    return run


def _map_nodes(function, outputs, derived, params):
    """The values ``function(outputs, derived, params)`` of a training node, or, stacked along a first axis, those of the nodes of a batch."""
    size = max((np.size(value) for value in params.values() if np.ndim(value)), default=None)
    if size is None:
        return function(outputs, derived, params)
    import jax

    batch = jax.device_get((outputs, derived, params))
    nodes = [function(*jax.tree_util.tree_map(lambda value, index=index: value[index], batch)) for index in range(size)]
    return {name: np.stack([values[name] for values in nodes]) for name in nodes[0]}


class CalculatorEmulator(_Emulator):
    """Emulate a desilike calculator's pytree state, and get a calculator back.

    The state, not the return value: a calculator used as a dependency is read through its
    attributes -- a theory reads ``pt.pktable``, not whatever ``pt()`` returns -- so only the
    flattened state can stand in for it. That is what makes the result a drop-in for
    ``replace(likelihood, pt, emulated_pt)``.
    """
    #: Whether the training graph (:meth:`training_graph`) is jitted, in :meth:`compute` and in a joint training.
    _jit_training_graph = True

    def __init__(self, calculator, space, **options):
        from desilike.base import build

        # A copy of the calculator, not the calculator itself. Tracing it below is a build, and
        # a build configures every node it traverses in place -- so building the user's own tree
        # would supersede any graph they had already built on it, which then refuses to run as
        # stale. Measured: `graph = build(theory); Emulator(theory)` left `graph` stale before a
        # single node had been trained. The copy shares the Parameters passed in and unifies the
        # rest by name at build, so what is emulated is the same function over the same names.
        # The calculator given is kept too (never built here), for a joint training: copied together with the others', the
        # calculators they share (their cosmology) stay one node of the joint graph (see `_joint_target`).
        self._source = calculator
        calculator = copy(calculator)
        if hasattr(calculator, 'get_requirements'):
            # A cosmology computes what its calculators read, which a build registers from their reads: the copy, built here on its
            # own, has no calculator reading it, so it is asked for what the last build of the one it was copied from registered.
            calculator.add_requirements(self._source.get_requirements())
        self.calculator = calculator
        # built on first use in `compute`, and kept: tracing a FOLPS-sized graph is not free
        self._graph_jitted = None
        # The class outlives the instance: a Calculator is not state, but `to_calculator` only
        # ever needed the class, and that is a name a file can carry.
        self._calculator_cls = type(calculator)
        import jax

        # the calculator's own graph, returning its flattened state: CalculatorEmulator's training graph, whatever a subclass
        # evaluates at its training nodes
        root, output = CalculatorEmulator.training_graph(self, calculator)
        self.graph = build(root, output=output)
        # A build traces the graph abstractly and leaves the calculators without outputs, so one eager call gives the calculator
        # real state right here.  Everything reconstruction needs is therefore known at construction -- the structure of its
        # outputs, the names of their leaves (`set_children_leafnames`, which reads them off it) -- with no "has it run yet" flag, and no
        # recovery pass for a training restored entirely from a checkpoint, which never calls `compute` at all.
        self.graph()
        children, self.aux = calculator.tree_flatten()
        self.children_treedef = jax.tree_util.tree_structure(children)
        # A name for each leaf: a routing subclass keys its scalings off these, and an index
        # would silently point at a different quantity the moment a requirement is added.
        self.set_children_leafnames()
        leaves = jax.tree_util.tree_flatten(children)[0]
        if len(self.children_leafnames) != len(leaves):
            raise ValueError(
                f'{type(self).__name__}.set_children_leafnames gives '
                f'{len(self.children_leafnames)} '
                f'names for the {len(leaves)} flattened children of '
                f'{type(calculator).__name__}')
        # The derived names likewise: the graph returns `{p.name: p._value for p in params if
        # p.derived}` (graph.py), so they are a property of the graph, not of having run it.
        # Constraints are derived Variables too, but not outputs to emulate: they are kinked
        # (zero inside, a distance outside), they gate the training nodes instead (see `compute`),
        # and a deployed emulator reports constraints of its own (its trained box). Nor are the parameters an expression computes
        # (``derived='qiso * qap**(2. / 3.)'``): the expression computes them where the emulator is deployed, from the parameters it
        # reads, which the emulator holds; only the expression may set them. A string ``derived`` is that, or a solved parameter.
        self.derived_names = [param.name for param in self.graph.params
                              if param.derived and not isinstance(param.derived, str) and not isinstance(param, Constraint)]
        # Those the emulated calculator computes itself (an emulated cosmology's sigma8_m), as opposed to those of a calculator it
        # depends on (the cosmology under an emulated pt): the deployed object writes the former always, the latter only when their
        # owner is not evaluated in the pipeline (see `CompiledGraph`).
        self.own_derived_names = [param.name for param in get_params(calculator, level=0)
                                  if param.derived and not isinstance(param, Constraint) and param.name in self.derived_names]
        super().__init__(self.compute, space, **options)
        # Every Parameter the pipeline exposes, kept once.  The emulated calculator has to HOLD
        # the ones it is emulated over, so that `_trace_graph` rediscovers them after the template
        # that declared them is pruned out of the emulated pipeline -- and a Parameter is state,
        # unlike the calculator that declared it, so these survive a write.
        self.graph_params = VariableCollection(self.graph.params)
        missing = [name for name in self.space.params if name not in self.graph_params]
        if missing:
            raise ValueError(f'parameters {missing} are not in the calculator graph')

    def set_children_leafnames(self):
        """Build ``self.children_leafnames``: a name for each flattened child, in order.

        The pytree path by default -- ``'harmonic.lensed_cl/tt'`` for a calculator that flattens
        to a dict, but a bare index for one that flattens to a sequence, which says nothing.  A
        routing subclass that knows its calculator's layout names them properly: the names are
        how the EMULATOR keys its state, so they are its business and not the calculator's.
        The cosmology emulators name each leaf by the requirement that produced it
        (``'fourier.pk|of=delta_cb,delta_cb'``), which is what lets two of them trained on two
        calculators be merged by name.
        """
        import jax

        # A leaf is named by its pytree path, its keys joined by '.', e.g. ``'1.tt'``: a dict step carries ``key``, a sequence step ``idx``.
        # '.' rather than '/', because these names are the keys of the values dict, written to HDF5, where '/' separates groups. Nothing
        # parses them back apart (the pytree structure travels as a pickled ``PyTreeDef``), so a dict key holding a '.' costs nothing.
        children = self.calculator.tree_flatten()[0]
        self.children_leafnames = []
        for path, _ in jax.tree_util.tree_flatten_with_path(children)[0]:
            keys = [getattr(entry, 'key', None) for entry in path]
            self.children_leafnames.append('.'.join(str(key if key is not None else getattr(entry, 'idx', entry)) for key, entry in zip(keys, path)))

    def constraint_specs(self):
        """``[(name, scale)]`` of :meth:`constraints` (cosmoprimo's: the trained box, the node cloud
        and any declarative ones), named as :meth:`predict_in_box` keys their distances."""
        if not hasattr(_Emulator, 'constraints'):
            # a cosmoprimo older than its emulator constraints: no Constraint is declared, and
            # `predict`'s own guard (raise eager, NaN traced) is all there is
            return []
        return [(constraint.name, constraint.scale) for constraint in self.constraints()]

    def range_limits(self):
        """``{parameter: [low, high]}`` of the trained box (expansion variable), for naming its constraint."""
        return {name: [float(value) for value in self.training.limits[name]] for name in self.params}

    def training_graph(self, calculator):
        """``(root, output)``: what is evaluated at a training node, on *calculator* -- a copy of the emulated calculator (alone, or in
        a joint training with the others', see :meth:`_joint_target`) -- built as ``build(root, output=output)``.
        The calculator's flattened state by default."""
        import jax
        import jax.numpy as jnp

        # Flatten the children through the pytree, not one level: a calculator may return a
        # dict child -- CosmoprimoCosmology's first child is its parameter dict -- and
        # `jnp.asarray` on that is `dtype object is not a valid JAX array type`.
        def output(calculator=calculator):
            leaves = jax.tree_util.tree_leaves(calculator.tree_flatten()[0])
            return tuple(jnp.asarray(leaf) for leaf in leaves)

        return calculator, output

    def training_values(self, outputs, derived, params):
        """The values to fit at a training node, from the training graph's *outputs* and *derived* parameters there (see
        :meth:`training_graph`) and the node's *params*: by default each leaf of the calculator's state under its name, and the
        derived parameters."""
        # keyed by the leaf's own PATH ('1.tt'), not by position: an index silently points at a
        # different quantity the moment a requirement is added, and a dump of the file is then
        # unreadable besides
        values = {name: np.asarray(child)
                  for name, child in zip(self.children_leafnames, outputs)}
        values.update({f'{DERIVED}{name}': np.asarray(derived[name])
                       for name in self.derived_names})
        # A node where one of the calculator's constraints is violated (outside an emulated
        # dependency's training box, say) is computed at clipped inputs and comes back finite
        # but meaningless. Train on it and the fit silently learns the clipped values: return it
        # non-finite instead, so the training refuses it (NodeEvaluationError) or drops it,
        # as it did when the dependencies masked to NaN themselves.
        constraint_names = set(get_params(self.graph, filter='constraint').names())
        if any(np.any(np.asarray(derived[name]) > 0.) for name in derived if name in constraint_names):
            values = {name: np.full_like(np.asarray(value, dtype='f8'), np.nan) for name, value in values.items()}
        return values

    @property
    def center(self):
        """The parameters of the calculator at the center of the space, which is in the variables of its transforms."""
        return dict(self.space.inverse(self.space.center))

    def compute(self, params):
        # The graph itself rejects a name the calculator does not expose (a typo would otherwise
        # train a perfectly good emulator of the wrong function).
        params = dict(params)
        # `return_derived` as well: a derived parameter is an output of the pipeline (sigma8 from
        # a cosmology, say), and anything downstream that reads one off an emulated calculator
        # would otherwise get its construction-time default for ever.
        # jitted, always: a FOLPS-sized graph is thousands of small kernels and the eager
        # per-node dispatch is a large share of the node cost (same reason _compile_scalars jits).
        # Nothing but the graph's own outputs is read here, which is what makes that safe -- the
        # graph evaluates a COPY of the calculator, so anything a subclass reads back off the
        # original afterwards is the previous node's value. A quantity the routing needs and the
        # pytree does not already carry therefore has to become a child of it, as
        # `FOLPSPTSpectrum2Poles._anchors` does, and not an attribute read after this call.
        if self._graph_jitted is None:
            import jax

            self._graph_jitted = jax.jit(_vmap_nodes(lambda param_values: self.graph(param_values, return_derived=True)))
        children, derived = self._graph_jitted(params)
        return _map_nodes(self.training_values, children, derived, params)

    @classmethod
    def _joint_target(cls, emulators):
        """The target of a joint training (:meth:`~cosmoprimo.emulators.tools.Emulator.train` on a list): one graph over the emulators'
        training graphs (:meth:`training_graph`), on a joint copy of the calculators they were built from, so that a calculator those
        share (their cosmology, its Boltzmann call) is one node, run once per training node. Each emulator's values come from its
        :meth:`training_values`, named ``'{index}:{name}'``."""
        from desilike.base import build

        calculators = copy([emulator._source for emulator in emulators])
        graphs = [emulator.training_graph(calculator) for emulator, calculator in zip(emulators, calculators)]
        graph = build([root for root, _ in graphs], output=lambda: tuple(output() for _, output in graphs))
        # the graph's own inputs only: a parameter an emulator consumes in `training_values` and its graph never sees (the RSD
        # table's f) is left out, as that emulator's `compute` leaves it out of its own graph
        graph_names = set(graph.params.names())
        run = _vmap_nodes(lambda params: graph(params, return_derived=True))
        if cls._jit_training_graph:
            import jax

            run = jax.jit(run)

        def target(params):
            # the calculator's parameters, from the node's training ones: one set for all, which the emulators must agree on
            user_params = [dict(emulator.from_training(params)) for emulator in emulators]
            for index, other in enumerate(user_params[1:], start=1):
                if other.keys() != user_params[0].keys() or any(not np.array_equal(other[name], user_params[0][name]) for name in other):
                    raise ValueError(f'jointly trained emulators map the training node {dict(params)} to different parameters: #0 to '
                                     f'{user_params[0]}, #{index} to {other}')
            outputs, derived = run({name: value for name, value in user_params[0].items() if name in graph_names})
            return {f'{index}:{name}': value for index, (emulator, emulator_outputs) in enumerate(zip(emulators, outputs))
                    for name, value in _map_nodes(emulator.training_values, emulator_outputs, derived, user_params[0]).items()}

        return target

    def __getstate__(self):
        state = super().__getstate__()
        state['derived_names'] = list(self.derived_names)
        state['own_derived_names'] = list(self.own_derived_names)
        # the pytree aux: `to_calculator` rebuilds the state from it, and a routed subclass reads
        # its table layout out of it at every prediction -- so it has to survive the round trip
        state['aux'] = self.aux
        # ... and "survive" means EXACTLY. An aux can hold live objects with no HDF5 form:
        # CosmoprimoCosmology's carries its derived `Parameter`s and its requirement specs, and
        # those came back from a plain HDF5 round trip as bare floats, so `tree_unflatten` then
        # ran `param._value = val` on a numpy.float64 and a cached CMB emulator could not be
        # deployed at all. Pickle it, exactly as `children_treedef` above is pickled and for the
        # same reason; `state['aux']` stays for readability and for older files.
        state['aux_pickle'] = np.frombuffer(pickle.dumps(self.aux), dtype='u1')
        # The leaf structure, pickled into bytes.  A PyTreeDef is a live JAX object with no HDF5
        # form, but it pickles in a couple of hundred bytes and is the only thing that restores a
        # pytree EXACTLY -- container types included, which reassembling from the leaf paths
        # cannot do (a tuple child would come back as a dict).  The cost is a `pickle.loads` when
        # reading a file, so read emulators you trust.
        state['children_treedef'] = (np.frombuffer(pickle.dumps(self.children_treedef), dtype='u1')
                            if self.children_treedef is not None else np.zeros(0, dtype='u1'))
        state['children_leafnames'] = list(self.children_leafnames)
        # What `to_calculator` needs and cannot get from a Calculator, which is not itself state:
        # the class the emulated one subclasses, and the parameter nodes it holds so that
        # `_trace_graph` rediscovers them.  What the calculator was CONSTRUCTED with is not here --
        # a template, a k grid, are the caller's, and `to_calculator` takes them as arguments.
        state['calculator_cls'] = (f'{self._calculator_cls.__module__}.'
                                   f'{self._calculator_cls.__name__}')
        state['graph_params'] = self.graph_params.__getstate__()
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        self.derived_names = list(state['derived_names'])
        # Prefer the pickled aux (exact); fall back to the plain one for files written before
        # it existed, which is also what a subclass overriding `aux` on write ends up with.
        aux_blob = np.asarray(state.get('aux_pickle', np.zeros(0, dtype='u1')))
        self.aux = pickle.loads(aux_blob.tobytes()) if aux_blob.size else state['aux']
        blob = np.asarray(state.get('children_treedef', np.zeros(0, dtype='u1')))
        self.children_treedef = pickle.loads(blob.tobytes()) if blob.size else None
        self.children_leafnames = list(state.get('children_leafnames', []))
        # the calculator class, saved as 'module.Name'
        module_name, class_name = state['calculator_cls'].rsplit('.', 1)
        self._calculator_cls = getattr(importlib.import_module(module_name), class_name)
        if 'own_derived_names' in state:
            self.own_derived_names = list(state['own_derived_names'])
        else:
            # Files written before ownership was recorded: a cosmology owns its derived parameters, any other calculator owns none.
            from desilike.theories.primordial_cosmology import PrimordialCosmology
            self.own_derived_names = list(self.derived_names) if issubclass(self._calculator_cls, PrimordialCosmology) else []
        self.graph_params = VariableCollection.__new__(VariableCollection)
        self.graph_params.__setstate__(state['graph_params'])
        # no Calculator in a saved emulator, and none is needed: `to_calculator` works from the
        # class above and the arguments its caller passes
        self.calculator, self.graph, self._graph_jitted = None, None, None

    def emulator_namespace(self):
        """Extra methods and attributes for the emulated calculator's class.

        Empty by default. A subclass whose routing reaches beyond the pytree state -- one that
        rescales run-time nuisance parameters, say -- puts the overrides here rather than needing
        its own ``to_calculator``. Deployments holding the same methods run as one snap group (see
        :meth:`snap_flatten`), a function being equal to itself only, as JAX compares aux data. So a method
        closes over the values it reads, not over the emulator, whose trained arrays differ, and is made once
        per set of values, by a function cached on them (``functools.cache``), as
        ``FOLPSDEmulator.emulator_namespace`` does.
        """
        return {}

    def _engine(self, **kwargs):
        # cosmoprimo's engine, of the desilike class of its name, which adds the snap (`desilike.emulators.engines`)
        return as_desilike_engine(super()._engine(**kwargs))

    def snap_flatten(self):
        """Return what may differ between emulators whose deployed calculators run as one snap group and what must be the same, as
        :meth:`desilike.base.Calculator.snap_flatten` does for a calculator.

        The children are the trained arrays of each engine. The aux is the rest of what prediction reads: :meth:`__getstate__`, each
        engine's state replaced by its snap aux (:mod:`desilike.emulators.engines`), without what prediction does not read (the
        parameters of the graph trained, the samples and covariance the space was measured from, the training options, the versions).

        Returns
        -------
        snap : tuple or None
            ``(children, aux)``: *children* ``{output name: engine children}``, *aux* a dict compared by value. ``None`` if an engine has
            no snap (one of a class desilike does not know) or the state does not pickle: the deployed calculators then run one by one.

        Examples
        --------
        A subclass reading at prediction a quantity of its own that may differ, in its :meth:`__getstate__`, makes it a child::

            def snap_flatten(self):
                snap = super().snap_flatten()
                if snap is None:
                    return None
                children, aux = snap
                aux.pop('amplitude')
                return (children, self._amplitude), aux

            def snap_unflatten(self, children):
                children, self._amplitude = children
                super().snap_unflatten(children)
        """
        engines = {name: engine for name, (engine, _, _) in self._engines.items()}
        if not all(hasattr(engine, 'snap_flatten') for engine in engines.values()):
            return None
        try:
            pickle.dumps(self.aux)
        except (pickle.PicklingError, TypeError, AttributeError):
            # An aux that does not pickle (one holding a closure) is the one part of the state that may legitimately fail: such an
            # emulator cannot be written either, and runs one by one. Any other error of `__getstate__` below is raised.
            return None
        state = self.__getstate__()
        # `aux_pickle` is `aux` pickled
        for name in ['version', 'cosmoprimo_version', 'options', 'graph_params', 'aux_pickle']:
            state.pop(name, None)
        for name in ['space', 'training']:
            state[name] = {key: value for key, value in state[name].items() if key not in ('mean', 'covariance', 'samples', 'weights')}
        children = {}
        for name, (_, shape, fit_params) in state['engines'].items():
            children[name], engine_aux = engines[name].snap_flatten()
            state['engines'][name] = (engine_aux, shape, fit_params)
        return children, state

    def snap_unflatten(self, children):
        """Set the children of one member of a snap group (see :meth:`snap_flatten`) on this emulator, in place, inside the batched prediction.

        Parameters
        ----------
        children : dict
            The children :meth:`snap_flatten` returns, those of one member.
        """
        for name, engine_children in children.items():
            self._engines[name][0].snap_unflatten(engine_children)

    def deployment_dependencies(self, calculator=None):
        """Calculators the deployed object depends on, as ``{attribute name: calculator}``; none by default.

        They are attributes of the deployed object, so the pipeline evaluates them before it, and at each call the deployed object hands
        them to this emulator as ``self._dependencies`` for the duration of the prediction (``None`` otherwise, e.g. at a training node).
        A routed emulator reads its run-time scalars there, off a calculator of the pipeline's own cosmology. *calculator* is the one
        deployed from (see :meth:`to_calculator`), ``None`` if there is none.
        """
        return {}

    def supplied_derived_names(self):
        """The derived parameters whose prediction is valid, all of them by default.

        A routed emulator takes parameters off its grid, so a derived output it interpolates is frozen along them: it supplies only
        those its run-time provider computes over the full space.
        """
        return list(self.derived_names)

    def to_calculator(self, calculator=None, center=True):
        """An instance of the original calculator's class, whose state is predicted, not computed.

        The root's ``__init__`` never runs, and neither does its ``__post_init__``: they would
        construct the dependencies this object exists to replace -- a template, and under it a
        cosmology and a Boltzmann call -- and from a saved emulator they would construct the
        default ones, a different model from the emulated one.  The object's state comes from the
        aux and one prediction instead, and its parameters from the emulator.

        ``update()`` likewise does nothing.  Parents reconfigure their children freely (an
        observable does ``theory.update(k=..., ells=...)`` in its own ``__init__``), and an
        emulated child, whose grid was fixed at training time, has nothing to reconfigure.

        An emulator whose deployed object does need machinery of its own overrides this method
        and builds it there; ``emulator_namespace`` adds the methods to go with it.

        Parameters
        ----------
        calculator : Calculator, default=None
            The calculator to deploy from, which an emulator read back from a file does not have.
            It supplies the constructor arguments, and it is kept, because prediction can need the
            calculator itself and not only its class: ``HarmonicEmulator`` reads ``m_ncdm``, ``N_ur``
            and ``T_cmb`` off it whenever they are not varied. Pass the one wired into the
            pipeline; that is the right one by construction. A live emulator already holds its
            own, and this replaces it.

            One argument rather than assigning ``emulator.calculator`` and then repeating
            ``*calculator._init`` at the call: one place, and no way for the two to disagree.
        center : bool or dict, default=True
            Deploy at the centre of the trained region, rather than wherever the parameters
            happen to point. They rarely point anywhere usable: training leaves the last node's
            values behind, and a box measured from someone else's posterior need not contain the
            constructor's defaults at all -- measured once at 4 sigma below a box's lower edge,
            which killed every rank. Outside the region the emulator refuses, and it is asked as
            soon as the pipeline compiles, so the default is to move rather than to fail.

            ``True`` uses :attr:`Space.center`; a mapping deploys at those values instead;
            ``False`` leaves every parameter as it is.
        """
        from cosmoprimo.emulators.tools import NotTrained

        if not self.trained:
            raise NotTrained('call train() first')
        import jax

        emulator = self
        root_cls, aux, predict = self._calculator_cls, self.aux, self.predict
        children_leafnames = list(self.children_leafnames)
        children_treedef = self.children_treedef
        nodes = {name: self.graph_params[name] for name in self.space.params}
        supplied = self.supplied_derived_names()
        derived_nodes = {name: self.graph_params[name] for name in self.own_derived_names
                         if name in supplied and name in self.graph_params}
        upstream_derived_nodes = {name: self.graph_params[name] for name in supplied
                                  if name not in self.own_derived_names and name in self.graph_params}
        # The emulator's constraints (cosmoprimo's `constraints()`: the trained box, the node cloud,
        # any declarative ones), one Constraint node each, in a namespace named after the class and
        # the box -- so two emulators of the same calculator over the same box, which report the
        # same distances, share them.
        import hashlib
        import json
        box = json.dumps({'class': root_cls.__name__, 'limits': self.range_limits()}, sort_keys=True)
        constraint_namespace = f'emulator_{root_cls.__name__}_{hashlib.md5(box.encode()).hexdigest()[:8]}'
        constraint_specs = self.constraint_specs()
        dependencies = self.deployment_dependencies(calculator if calculator is not None else getattr(self, 'calculator', None))

        def make_init():

            def __init__(self):
                # The root's `__init__` never runs. It would construct this class's dependencies
                # -- a template, and under it a cosmology and a Boltzmann call -- which are exactly
                # what this object replaces; and from a saved emulator it would construct the
                # default ones, a different model from the emulated one (measured: a ShapeFit
                # emulator came back carrying a `DirectSpectrum2Template`, whose five cosmological
                # parameters joined the likelihood's varied set, changed no prediction, and let the
                # chain wander until CLASS refused). What the object needs instead is its state,
                # which `tree_unflatten` rebuilds from the aux and one prediction, and its
                # parameters, which the emulator holds.
                self.emulator_derived = dict(derived_nodes)
                # These are the derived parameters of the calculators this one depends on (the cosmology under a pt). It writes them when
                # the build gives them to it (as `graph._trace_graph` does when their owner is absent, to the first emulator carrying
                # them); its writes are undone otherwise.
                self.emulator_upstream_derived = dict(upstream_derived_nodes)
                # Hold the parameter nodes as an attribute of this object. `_trace_graph`
                # discovers Nodes nested in dicts, so the compiled graph threads values into
                # whatever copy of the calculator it evaluates -- and it is that copy's nodes
                # that carry the current values. Reading a dict captured at fit time reads
                # nodes belonging to a different copy, whose `.value` never moves off its
                # construction default: measured, an emulated pt then returned the fiducial
                # spectrum for every parameter it was asked about.
                self.emulator_params = dict(nodes)
                # the calculators the prediction reads (see `deployment_dependencies`), evaluated by the pipeline before this one
                self.emulator_dependencies = dict(dependencies)
                # distances outside the emulator's constraints, read by the Posterior (hard or soft walls)
                self.emulator_constraints = {name: Constraint(name, namespace=constraint_namespace, scale=scale,
                                                              description=f'{root_cls.__name__} emulator: {name}')
                                             for name, scale in constraint_specs}
                # And they must be the only copy: `tree_unflatten` below restores whatever the
                # aux carried, which can include same-named Parameter objects. Two objects per
                # emulated name start out equal, and `_trace_graph` merges same-named Variables
                # that agree -- but a prior set on one of them afterwards makes them disagree, and
                # the build then refuses the tree rather than silently dropping one.
                by_name = {variable.name: variable for variable in nodes.values()}
                replace(self, lambda other: isinstance(other, Variable) and by_name.get(other.name, other) is not other, lambda other: by_name[other.name], _through_variables=True, _reason=None)
                # Back-reference to the emulator, shared by every instance this method
                # returns: a downstream consumer that needs the object the predictions come
                # from reaches it here. `predict` above is a bound method of the same object.
                self._emulator = emulator

            return __init__

        def make_call():

            def __call__(self):
                # NOTE: returns `self`, not whatever the root's __call__ returned. The emulated
                # object is meant to be a dependency -- a parent reads its attributes and ignores
                # the return value -- and the root's return value is not recoverable from the
                # emulated state. As a pipeline root it therefore behaves differently.
                # The emulator does the predicting, so it needs to know whether the enclosing
                # graph is traced -- an emulator whose transform calls a non-jax library (the
                # scalars provider's analytic core calls cosmoprimo) must raise eagerly and
                # return NaN when traced, exactly as `CosmoprimoCosmology` does.
                emulator._is_tracing = getattr(self, '_is_tracing', False)
                # Read the parameter nodes, not `getattr(self, name)`: on a real theory the
                # cosmological parameters live on a sub-calculator (the template), not as
                # attributes of the theory, so an attribute lookup finds nothing.
                values = {name: node.value for name, node in self.emulator_params.items()}
                # this copy's dependencies, as for the parameters: those of the compiled graph, which carry the current values
                emulator._dependencies = self.emulator_dependencies
                try:
                    if constraint_specs:
                        predicted, violations = emulator.predict_in_box(**values)
                        for name, value in violations.items():
                            self.emulator_constraints[name].value = value
                    else:
                        predicted = predict(**values)
                finally:
                    emulator._dependencies = None
                # count the children rather than subtracting the derived: the two need not be
                # in step if a derived name is not a graph parameter
                leaves = [predicted[name] for name in children_leafnames]
                children = jax.tree_util.tree_unflatten(children_treedef, leaves)
                rebuilt = root_cls.tree_unflatten(aux, children)
                for key, value in rebuilt.__dict__.items():
                    setattr(self, key, value)
                # in place, so the pipeline's existing reference to the node stays valid
                for name, node in self.emulator_derived.items():
                    node.value = predicted[f'{DERIVED}{name}']
                for name, node in self.emulator_upstream_derived.items():
                    node.value = predicted[f'{DERIVED}{name}']
                return self

            return __call__

        # built with `type` rather than a class statement so a subclass can add methods: the h
        # routing, for instance, has to override `combine_bias_terms_spectrum2_poles` as well
        def make_post_init():

            def __post_init__(self):
                # The root's is not called either: it derives from what `__init__` set
                # (`self._nbar = float(nbar)`), and an object that predicts has no setup of its own.
                # An emulated calculator is pure JAX
                self._is_external = False

            return __post_init__

        def make_update():

            def update(self, *args, **kwargs):
                # A no-op, and deliberately so.  `update()` re-runs `__init__`, which for this
                # class means constructing the dependencies the emulator exists to replace -- and
                # from a saved emulator, the DEFAULT ones.  Nothing asks for that: the callers are
                # parents aligning their child to their own configuration (an observable does
                # `theory.update(k=..., ells=...)` in its `__init__`, always), and the emulated
                # object's grid is fixed at training time, so there is nothing to align.  Measured
                # before this existed: a ShapeFit emulator swapped into a `Spectrum2PolesObservable`
                # came back carrying a default `DirectSpectrum2Template`, whose five cosmological
                # parameters then joined the likelihood's varied set.  They changed no prediction
                # -- the log-posterior was bit-identical across them -- so the chain sampled five
                # dead dimensions until it wandered somewhere CLASS refused to compute.
                #
                # An emulator that does have something to reconfigure overrides `to_calculator`
                # and puts its own `update` in `emulator_namespace`.
                pass

            return update

        def make_snap():
            # See `Calculator.snap_flatten`. A deployed calculator forms a snap group with others of its kind (`_snap_kind`) whose emulators
            # give the same snap aux (`CalculatorEmulator.snap_flatten`): the members then run as one, each member's emulator read through
            # the first's, with its children set to the member's. As a dependency of a snap group, read through its pytree and its methods, it
            # is interchangeable with any other of its kind. The kind is the root class, the emulator class and the methods the emulator adds
            # (`emulator_namespace`), a function being equal to itself only (`graph._snap_difference`): methods made once per set of the values
            # they read are shared by the deployments reading the same values. The root class's snap does not apply, as it is about
            # computing, not predicting.

            def snap_flatten(self):
                return self._emulator.snap_flatten()

            def snap_unflatten(self, children):
                self._emulator.snap_unflatten(children)

            return {'snap_flatten': snap_flatten, 'snap_unflatten': snap_unflatten, '_snap_kind': (root_cls, type(emulator), emulator_methods)}

        namespace = {'__init__': make_init(), '__call__': make_call(),
                     '__post_init__': make_post_init(), 'update': make_update()}
        emulator_methods = self.emulator_namespace()
        namespace.update(emulator_methods)
        namespace.update(make_snap())
        EmulatedCalculator = type(f'Emulated{root_cls.__name__}', (root_cls,), namespace)
        EmulatedCalculator.__qualname__ = EmulatedCalculator.__name__
        if calculator is not None:
            # kept, not just read for its `_init`: `predict` above is a bound method of this
            # emulator, so whatever it looks up on `self.calculator` at evaluation time has to
            # find the pipeline's own calculator here.
            self.calculator = calculator
        deployed = EmulatedCalculator()
        # No constructor ran, so give the object its state now rather than at the first call:
        # `plot()`, `tree_flatten` and any consumer reading `theory.k` do so before then. The aux
        # carries the configuration and one prediction at the deployment point carries the rest --
        # the same two ingredients `__call__` uses, so the object starts out exactly as a called
        # one looks.
        centre = self.center
        predicted = self.predict(**centre)
        leaves = [predicted[name] for name in self.children_leafnames]
        children = jax.tree_util.tree_unflatten(self.children_treedef, leaves)
        rebuilt = self._calculator_cls.tree_unflatten(self.aux, children)
        for key, value in rebuilt.__dict__.items():
            setattr(deployed, key, value)
        # Bind the deployed calculator to the emulator's own parameter objects.
        # `tree_unflatten` above restores whatever the aux carried, which can include same-named
        # Parameter objects alongside the ones this emulator holds.  `_trace_graph` would then
        # unify the duplicates first-seen-wins. The constraints of the dependencies are kept: an emulator read from a file
        # holds those of its training graph as plain Variables, which are not enforced.
        by_name = {variable.name: variable for variable in self.graph_params}
        replace(deployed, lambda other: isinstance(other, Variable) and not isinstance(other, Constraint) and by_name.get(other.name, other) is not other, lambda other: by_name[other.name], _through_variables=True, _reason=None)
        if center is not None and center is not False:
            # On the deployed object, not on the emulator's own nodes: `build` resolves a
            # parameter from the calculator it evaluates, so moving anything else is a no-op that
            # looks like it worked.
            values = centre if center is True else dict(center)
            params = get_params(deployed)
            for name, value in values.items():
                if name in params:
                    params[name].update(value=value)
        return deployed


#: Keywords :func:`emulate` forwards to `train` rather than to the emulator it builds.
_TRAIN_OPTIONS = ('budget', 'checkpoint', 'chunk', 'batch_size', 'mpicomm')


def Emulator(calculator, space=None, params=None, cls=None, **options):
    """Build an emulator of a desilike calculator. It is not trained.

        pt  = FOLPSPTSpectrum2Poles(template=template)
        emu = Emulator(pt, Space(pt), budget=3)
        emu.nodes(budget=3)                          # size the run before paying for it
        emu.train(checkpoint='pt.npz', chunk='30min')

        theory = FOLPSTracerSpectrum2Poles(pt=emu.to_calculator(), template=template)
        replace(likelihood, pt, emu.to_calculator()); build(likelihood)   # or swap it in

    Parameters
    ----------
    calculator : Calculator
        Emulated directly -- no wrapper to construct.
    space : Space, default=None
        Where accuracy is required. Derived from the calculator's own parameter ``ref`` limits
        when omitted -- a convenience, not a recommendation: a chain or a covariance is worth
        orders of magnitude more (whitening beat plain ranges 350x in the median at equal node
        count).
    params : list, default=None
        Restrict to these parameters; the rest keep their current values.
    cls : type, default=None
        The :class:`~cosmoprimo.emulators.tools.Emulator` subclass to build. By default the
        calculator is asked -- ``calculator.get_emulator_cls()`` --
        so a theory that knows something exact about itself is emulated correctly without the
        caller having to know which subclass to import; :class:`CalculatorEmulator` when it
        declares nothing. Pass it explicitly to override, including to force the generic one.

    Other keyword arguments (``engine``, ``budget``, ``coverage``, ...) go to it.

    Returns
    -------
    emulator : CalculatorEmulator
        UNtrained. Call :meth:`~cosmoprimo.emulators.tools.Emulator.train`, then
        :meth:`~CalculatorEmulator.to_calculator`.
    """
    if isinstance(calculator, (list, tuple)):
        # Packing several calculators into one graph was removed (2026-09-01): the pack forced
        # the generic expansion on every part, throwing away each calculator's own routed
        # emulator class -- 561 nodes over 7 parameters against 121 over 4 for w0waCDM. A pack
        # that defers to `get_emulator_cls` per part would be worth having; this one was not.
        raise TypeError('emulate one calculator at a time: packing was removed, and one '
                        'emulator per calculator keeps each one its routed class')
    if space is None:
        space = Space(calculator, params=params)
    elif params is not None:
        space = space.marginal(params)
    if cls is None:
        # The calculator is asked which subclass it wants: a theory that knows something exact
        # about itself declares it once in `get_emulator_cls` and every caller gets it, rather
        # than each having to know which subclass to import.  Asked on the INSTANCE, not the
        # class, so a pt whose answer depends on how it was configured can dispatch on that.
        cls = calculator.get_emulator_cls() or CalculatorEmulator
    return cls(calculator, space, **options)



#: Read a trained emulator back, of whatever subclass wrote it (`from_state` rebuilds
#: the class named in the file).  Hung off the factory because that is the entry point
#: users already have: `Emulator` is a function, so `Emulator.read` would not otherwise
#: exist.
Emulator.read = CalculatorEmulator.read


def emulate(calculator, space=None, params=None, cls=None, **options):
    """Build and train, in one call.

        emulated_pt = emulate(pt, Space(pt), budget=3).to_calculator()

    The same as :func:`Emulator` followed by ``train``, for when the run is small enough that you
    do not need to size it first. For anything expensive prefer the two steps, and pass
    ``checkpoint`` and ``chunk``: a kill then costs one node rather than the training.

    Returns
    -------
    emulator : CalculatorEmulator
        trained. Call :meth:`~CalculatorEmulator.to_calculator` for a drop-in calculator.
    """
    training = {name: options.pop(name) for name in _TRAIN_OPTIONS if name in options}
    if 'engine' in options:
        training['engine'] = options['engine']
    return Emulator(calculator, space=space, params=params, cls=cls, **options).train(**training)
