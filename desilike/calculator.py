"""The tree of calculators a pipeline is written as: the calculator base class, the likelihoods and the prior built on it, the parameters
computed from others, and walking and editing a tree (:func:`replace`, :func:`copy`, :func:`share_params`)."""

import functools
import inspect
import logging
import os
import traceback

import numpy as np
import jax
import jax.numpy as jnp

from .parameter import Node, Variable, Parameter, VariableCollection, _compile_context, _iter_node
from .context import advance


class Calculator(Node):
    """Base class of the calculators a pipeline is made of.

    A subclass defines the following methods.

    - ``__init__(*args, **kwargs)`` creates every node the calculator reads, each Parameter, Variable and Calculator dependency, as a
      public attribute (``self.b1 = Parameter(...)``, ``self.pt = pt``), and calls the ``update(...)`` of its dependencies. A build finds
      the dependencies among these attributes, the nodes nested in lists, tuples and dictionaries included.
    - ``__post_init__(*args, **kwargs)`` does the setup that creates no node (numpy arrays, scalars, helper objects). It receives the
      constructor's arguments and runs at each build, in dependency order. As it may run several times, a quantity derived from a raw
      input is derived again from the raw value each time: store the raw value under a private name in ``__init__``
      (``self._precision``) and never modify it.
    - ``__call__(self)`` reads the values of its parameters (``self.b1.value``) and the outputs of its dependencies
      (``self.pt.table``), sets its own outputs as attributes and returns its output value (an array, a tuple, ``None`` or ``self``).
      Evaluated outside JAX (``_is_external = True``), it reads those of its dependencies and of the calculators upstream it reaches
      through them, which a build records. What it sets beyond its outputs is dropped after it in a build, where a reader of it fails;
      it assigns no attribute set before it (in ``__init__`` or ``__post_init__``) but an output (a build raises), and changes none in place.
    - ``tree_flatten(self)`` returns ``(children, aux)``: the outputs, numbers and arrays of a structure the parameters' values do not
      change, and the static data ``tree_unflatten`` needs, which compares with ``==`` and pickles. Every attribute ``__call__`` sets
      that another calculator reads is carried by one or the other.
    - ``tree_unflatten(cls, aux, children)`` returns an instance carrying the outputs only, by assigning them: it computes nothing from
      *children*, which may be placeholders.

    The developer documentation (``docs/dev/calculator.rst``) describes this lifecycle in full.
    """

    #: How deep the running ``__init__`` calls are nested (see ``__init_subclass__``); it is 0 outside one.
    _init_depth = 0
    # A calculator evaluated outside JAX (numpy, arbitrary Python) sets this to True, and its derivatives are then taken by finite
    # differences. The build reads it off the instance, so an instance may set it (a cosmology wrapper traceable with some engines only).
    _is_external = False
    # A calculator evaluated in JAX that forward mode cannot differentiate, or not twice (solvers called with their own first derivatives), sets
    # this to False: `differentiate`, `jacfwd` and `hessian` then take the derivatives with respect to the parameters it depends on by finite differences.
    _has_forward_mode = True
    # A calculator computing the parameters it holds through graphs of its own (`Posterior`) sets this to True. The calculators computing
    # them (a writer, those an expression reads) then belong to those graphs, not to its dependencies.
    _computes_its_parameters = False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)  # Node.__init_subclass__ registers the pytree
        cls.logger = logging.getLogger(cls.__name__)
        # `__init__` and `__post_init__` are handed the same arguments, those this object was constructed with. A class whose
        # `__post_init__` (its own, or the one it inherits) cannot accept its `__init__`'s arguments would fail deep inside a build, on
        # whichever pipeline happens to use it. It is checked here instead, when the class is defined, with an import-time error naming
        # both methods.
        if '__init__' in cls.__dict__:
            owner = next((klass for klass in cls.__mro__ if '__post_init__' in klass.__dict__), None)
            if owner is not None:
                post = inspect.signature(owner.__dict__['__post_init__']).parameters
                init = inspect.signature(cls.__dict__['__init__']).parameters
                if not any(param.kind is param.VAR_KEYWORD for param in post.values()):
                    missing = [name for name in init if name not in post]
                    if missing:
                        raise TypeError(
                            f'{cls.__name__}.__init__ takes {missing}, which the __post_init__ it '
                            f'{"defines" if owner is cls else f"inherits from {owner.__name__}"} does not '
                            f'accept -- and the two are handed the same arguments. Give it a matching '
                            f'signature, or `*args, **kwargs` when it reads none of them.')
                required = [name for name, param in list(post.items())[1:]
                            if param.default is param.empty
                            and param.kind not in (param.VAR_POSITIONAL, param.VAR_KEYWORD)
                            and name not in init]
                if required:
                    raise TypeError(
                        f'the __post_init__ {cls.__name__} inherits from {owner.__name__} requires '
                        f'{required}, which {cls.__name__}.__init__ does not take. Define a '
                        f'__post_init__ matching this class\'s own signature.')
        if '__init__' in cls.__dict__:
            original_init = cls.__dict__['__init__']
            @functools.wraps(original_init)
            def wrapped_init(self, *args, _original_init=original_init, **kwargs):
                # Only the outermost call records the arguments. Re-running the constructor (`copy`, `update`) and `__post_init__` need
                # those this object was built with; those a subclass passed to `super().__init__(...)` would raise `unexpected keyword
                # argument` on the subclass's own signature.
                depth = self._init_depth
                self._init_depth = depth + 1
                if depth == 0:
                    self._init = (args, kwargs)
                # While its constructor runs, an update() of a Variable this calculator created is its declaration, not a setting of the
                # user's (see `Variable.update`).
                constructors = _compile_context.constructors
                constructors.append(self)
                try:
                    _original_init(self, *args, **kwargs)
                finally:
                    self._init_depth = depth
                    constructors.pop()
            cls.__init__ = wrapped_init

    def __init__(self, *args, **kwargs):
        # A calculator without its own __init__ wires nothing at construction; its __post_init__ runs at build().
        self._init = (args, kwargs)

    def update(self, *args, **kwargs):
        """Construct this calculator again in place, with *args* (if given) and *kwargs* overriding the arguments it was constructed with.

        It is meant for construction, for a parent configuring the child it is handed (``theory.update(k=...)`` from an observable's
        ``__init__``). The graphs built over this calculator refuse to run from then on, since they would keep evaluating its old
        dependencies: build the new root, or reconfigure a :func:`copy` of the tree to keep both.

        Parameters keep their identity by name. Every Variable the constructor declares again under the name it declared it with is the
        same object afterwards, so a ``share_params`` tie or a reference you hold stays valid. Its fields follow the new declaration, except
        those you set with ``param.update(...)`` outside a constructor, which are kept, a namespace included. A name the constructor no
        longer declares is gone, and a new one starts from its declaration.

        Parameters
        ----------
        *args : tuple
            Positional arguments replacing the stored ones, if any is given.
        **kwargs : dict
            Keyword arguments overriding the stored ones.
        """
        # Reconfiguring is allowed (a theory sizes its template this way, and swapping an emulator in is `update()` too), but the graphs
        # built over this node would keep the dependencies replaced: they are invalidated here, and say so (with this call site) when next used.
        _invalidate_owners(self, f'{type(self).__name__} was reconfigured')
        # The Variables the constructor declared are kept, one per declared name; a name declared by distinct objects is left out (the
        # trace decides between them).
        kept = {name: variables[0] for name, variables in _declared_variables(self).items() if len(variables) == 1}
        old_args, old_kwargs = self._init
        merged_args = args or old_args
        merged_kwargs = {**old_kwargs, **kwargs}
        self.__init__(*merged_args, **merged_kwargs)
        # Each Variable the constructor declared anew under a kept name hands its declaration to the kept object, which then takes its place
        # in the tree. The kept object takes the fields of the declaration, except the user's, so that what holds it (a ``share_params``
        # tie, a reference kept by the caller) stays valid while its declaration follows the new arguments. Its ``depends`` are mapped onto
        # the objects kept, by declared name. A value the user set is kept only if its shape still fits.
        substitutes = {}
        for name, declarations in _declared_variables(self).items():
            kept_variable = kept.get(name)
            if kept_variable is None:
                continue
            declarations = [variable for variable in declarations if variable is not kept_variable and type(variable) is type(kept_variable)]
            if declarations:
                state, own = declarations[0].__getstate__(), kept_variable.__getstate__()
                for field in kept_variable._user_fields:
                    if field == 'value' and np.shape(own['value']) != np.shape(state['value']):
                        continue
                    if field == 'namespace':
                        # The basename is the declared one, so the name is the user's namespace on it.
                        state['name'] = own['name']
                    elif field in own:
                        state[field] = own[field]
                if state.get('depends'):
                    state['depends'] = {key: kept.get(dep.name, dep) if isinstance(dep, Variable) else dep for key, dep in state['depends'].items()}
                user_fields = kept_variable._user_fields
                kept_variable.__setstate__(state)
                kept_variable._user_fields = user_fields
                substitutes.update({id(variable): kept_variable for variable in declarations})
        if substitutes:
            replace(self, lambda node: id(node) in substitutes, lambda node: substitutes[id(node)], _reason=None)

    def clone(self, **kwargs):
        """Return a new instance of the same type, constructed with the stored arguments and *kwargs* overriding them.

        The existing constructor arguments are reused as they are. Pass freshly constructed nodes in *kwargs* when independent objects
        are required.

        Parameters
        ----------
        **kwargs : dict
            Constructor keyword arguments replacing the stored ones.

        Returns
        -------
        Calculator
            A new instance of ``type(self)``.

        Examples
        --------
        Override a single argument while keeping the rest::

            new_spectrum = spectrum.clone(arg=...)
        """
        old_args, old_kwargs = self._init
        return type(self)(*old_args, **{**old_kwargs, **kwargs})

    def __post_init__(self, *args, **kwargs):
        pass

    def snap_flatten(self):
        """Return ``(children, aux)`` for the calculators of this class to run together, or ``None`` (the default) to run them one by one.

        In a traced graph, calculators of one class whose *aux* are equal run as one ``jax.vmap`` of a single ``__call__`` (a snap group).
        Aux data compare as JAX compares them, ``==``, but arrays, which compare by their shapes and values: a helper object is equal
        to another only if its class defines ``==``, a function to itself only.
        Their *children* are stacked, and :meth:`snap_unflatten` sets each one's on the calculator that runs for all. As with
        :meth:`tree_flatten`, the class is responsible for what it returns: instance data ``__call__`` reads that is in neither is taken
        from the first calculator of the group. ``override(graph, snap=False)`` runs them one by one.

        Returns
        -------
        snap : tuple or None
            *children* is a pytree of the numbers and arrays that may differ between the calculators of a group, and *aux* what
            ``__call__`` reads that must be the same.

        Examples
        --------
        Tracers that differ only in their number density run as one call, if they have the same finger-of-God model::

            class Tracer(Calculator):

                def __init__(self, template, nbar=1e-4, fog='lorentzian', namespace=None):
                    self.template = template
                    self.b1 = Parameter('b1', value=2., namespace=namespace)

                def __post_init__(self, template, nbar=1e-4, fog='lorentzian', namespace=None):
                    self._nbar, self._fog = nbar, fog

                def snap_flatten(self):
                    return (self._nbar,), (self._fog,)

                def snap_unflatten(self, children):
                    self._nbar, = children
        """
        return

    def snap_unflatten(self, children):
        """Set the children of one member of a snap group (see :meth:`snap_flatten`) on this calculator, in place, inside the batched call.

        Parameters
        ----------
        children : pytree
            The children :meth:`snap_flatten` returns, those of one member.
        """
        if jax.tree_util.tree_leaves(children):
            raise NotImplementedError(f'{type(self).__name__}.snap_flatten returns children, which snap_unflatten must set')

    @classmethod
    def get_emulator_cls(cls):
        """Return the emulator class to emulate this calculator with, or ``None`` for the generic one.

        :func:`desilike.emulators.Emulator` asks the instance, so a calculator whose answer depends on how it was configured may override
        this classmethod as a plain method (the FOLPS pts dispatch on ``output``). A calculator that knows something exact about itself
        (FOLPSD's background-scalar routing) declares it here once, and every caller gets it without having to know which subclass to
        import. See ``FOLPSPTSpectrum2Poles.get_emulator_cls`` for the motivating case.

        Returns
        -------
        type or None
            A :class:`~desilike.emulators.CalculatorEmulator` subclass, which :func:`desilike.emulators.Emulator` constructs as
            ``cls(calculator, space, **options)`` (one that routes some parameters exactly at run time instead of expanding them, say),
            or ``None`` (the default) for the generic :class:`~desilike.emulators.CalculatorEmulator`, which expands every varied
            parameter.
        """
        return

    def __call__(self):
        raise NotImplementedError

    def tree_flatten(self):
        """Return the outputs of ``__call__`` as pytree children, with the static data :meth:`tree_unflatten` needs.

        This pair is the calculator as a JAX pytree (every subclass is registered as one): its outputs. The calculators reading it outside
        JAX or in a snap group find them through it, and so do a checkpointed calculator's backward pass and the calculator deployed from an
        emulator of it, whose predictions are its children. As in JAX:

        - *children* are numbers and arrays, in lists, tuples or dicts, of a structure, shapes and dtypes that the parameters' values do
          not change. A build raises on any other leaf.
        - *aux* is static: the parameters' values do not change it, and it compares with ``==``, arrays by their shapes and values (see
          :meth:`snap_flatten`). It pickles, so that an emulator of the calculator can be written. The nodes it holds (the Parameters a
          calculator writes) are references.

        The attributes :meth:`tree_unflatten` sets are written onto the calculator, and every attribute ``__call__`` sets that another
        calculator reads is one of them: a build drops the others. Unlike in JAX, the round trip keeps the outputs only, with no
        dependency, parameter or setup. The calculators reading it in a graph also find its setup (what ``__init__`` and ``__post_init__``
        set); a calculator deployed from an emulator has none, and finds in *aux* what its readers need (an output grid).

        Returns
        -------
        children : pytree
            The outputs.
        aux : object
            The static data.

        Examples
        --------
        A spectrum, with the grid its readers need::

            def tree_flatten(self):
                return [self.power], {'k': self.k}

            @classmethod
            def tree_unflatten(cls, aux, children):
                obj = object.__new__(cls)
                obj.power, = children
                obj.k = aux['k']
                return obj
        """
        raise NotImplementedError

    @classmethod
    def tree_unflatten(cls, aux, children):
        """Return an instance carrying the outputs *children*, without dependencies, parameters or setup (see :meth:`tree_flatten`).

        It assigns the outputs, and computes nothing from *children*, which may be placeholders: shapes and dtypes in a build, traced
        values, an emulator's predictions.

        Parameters
        ----------
        aux : object
            The static data :meth:`tree_flatten` returned.
        children : list
            The output arrays :meth:`tree_flatten` returned.

        Returns
        -------
        Calculator
        """
        raise NotImplementedError


class Likelihood(Calculator):
    """Base class of the likelihoods.

    A subclass implements ``__post_init__`` and ``__call__``, which sets ``self.logpdf``. This class provides ``tree_flatten`` and
    ``tree_unflatten``, so a subclass need not repeat them.
    """
    @property
    def ndata(self):
        """The number of data points, ``None`` when unknown."""
        return None

    #: A likelihood may expose ``flattheory``, its model vector at the current parameters, as an
    #: attribute or a property.  A Gaussian one sets it in ``__call__`` anyway; one that hands its
    #: parameters to an external code can compute it on access.  Whatever needs the model rather
    #: than the likelihood -- generating synthetic data, above all -- reads it, and an arm that is
    #: not Gaussian in any data vector simply does not have it.

    def tree_flatten(self):
        """Return the output ``[logpdf]`` as pytree children, with no static data.

        Returns
        -------
        children : list
        aux : None
        """
        return [self.logpdf], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        """Return an instance carrying the output ``logpdf``.

        Parameters
        ----------
        aux : None
        children : list

        Returns
        -------
        Likelihood
        """
        obj = object.__new__(cls)
        obj.logpdf = children[0]
        return obj


class GaussianLikelihood(Likelihood):
    """Base class of the Gaussian likelihoods, ``logpdf = -1/2 (flatdata - flattheory)^T precision (flatdata - flattheory)``.

    A subclass's ``__init__`` sets ``self.flatdata`` (the observations) and ``self.precision`` (the inverse covariance, a 2D array),
    with its Calculator dependencies and parameters. The observations are best a ``Variable``
    (``self.flatdata = Variable(f'{type(self).__name__}.flatdata', value=jnp.asarray(data))``): the graph then fills them, and they can
    be overridden by name (an Asimov vector, a mock realisation) instead of by assigning an attribute a traced graph would ignore. They
    must not be a ``Parameter``, since a plain ``Variable`` is never varied nor written to a chain. A plain array works too. Its
    ``__call__`` sets ``self.flattheory`` (a 1D array), then calls ``super().__call__()``, which computes ``self.logpdf``.

    Its outputs ``logpdf``, ``flattheory`` and ``precision`` are available to the calculators depending on it.
    """

    @property
    def ndata(self):
        """The number of data points."""
        return self.flatdata.size

    def __call__(self):
        residual = self.flatdata - self.flattheory
        self.logpdf = -0.5 * residual @ self.precision @ residual
        return self.logpdf

    def tree_flatten(self):
        """Return the outputs ``[logpdf, flattheory, precision]`` as pytree children, with no static data.

        Returns
        -------
        children : list
        aux : None
        """
        return [self.logpdf, self.flattheory, self.precision], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        """Return an instance carrying the outputs ``logpdf``, ``flattheory`` and ``precision``.

        Parameters
        ----------
        aux : None
        children : list

        Returns
        -------
        GaussianLikelihood
        """
        obj = object.__new__(cls)
        obj.logpdf, obj.flattheory, obj.precision = children
        return obj


class SumLikelihood(Likelihood):
    """Sums the log-likelihoods of several likelihoods.

    Parameters
    ----------
    *likelihoods : Likelihood
        The likelihoods summed, or a single list or tuple of them.
    """

    def __init__(self, *likelihoods):
        # A single list or tuple is accepted too: SumLikelihood([first, second]) is SumLikelihood(first, second).
        if len(likelihoods) == 1 and isinstance(likelihoods[0], (list, tuple)):
            likelihoods = likelihoods[0]
        self.likelihoods = list(likelihoods)

    @property
    def ndata(self):
        """The total number of data points, ``None`` when that of a likelihood is unknown."""
        ndata = [getattr(likelihood, 'ndata', None) for likelihood in self.likelihoods]
        if all(size is not None for size in ndata):
            return sum(ndata)
        return None

    def __call__(self):
        self.logpdf = sum(likelihood.logpdf for likelihood in self.likelihoods)
        return self.logpdf


class Prior(Calculator):
    """Sums the log-priors of the parameters it is given that are neither fixed nor solved.

    Its ``__call__`` returns the scalar log-prior, ``-inf`` when a parameter is outside the support of its prior. A Prior enters a
    pipeline as a dependency of its root (directly or transitively), see :class:`Posterior`.

    Parameters
    ----------
    *args : Parameter or VariableCollection
        The parameters, or collections of them. The Variables that are not Parameters are left out.
    **kwargs : Parameter
        More parameters, by keyword.
    """

    def __init__(self, *args, **kwargs):
        params = []
        for arg in args:
            if isinstance(arg, VariableCollection):
                params.extend(arg)
            else:
                params.append(arg)
        params.extend(kwargs.values())
        # Only Parameters are kept. `Prior(get_params(likelihood))` hands over every Variable the graph has, the likelihoods' data
        # vectors included, which have neither a prior nor a `fixed` flag; a plain Variable contributes zero to the log-prior.
        self.params = VariableCollection([param for param in params if isinstance(param, Parameter)])

    def __call__(self):
        logprior = jnp.zeros(())
        for param in self.params:
            if (not param.fixed) and (not param.solved):
                # The prior of a vector parameter is summed over its elements, independent of each other.
                logprior = logprior + jnp.sum(param.prior.logpdf(param))
        self.logpdf = logprior
        return self.logpdf

    def tree_flatten(self):
        """Return the output ``[logpdf]`` as pytree children, with no static data.

        Returns
        -------
        children : list
        aux : None
        """
        return [self.logpdf], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        """Return an instance carrying the output ``logpdf``.

        Parameters
        ----------
        aux : None
        children : list

        Returns
        -------
        Prior
        """
        obj = object.__new__(cls)
        obj.logpdf = children[0]
        return obj


def _dependencies(node):
    """Return what *node* reads when it runs, as values to scan for nodes.

    A build discovers the graph through this. A Variable's are the nodes it is computed from (:meth:`~desilike.parameter.Variable._dependencies`).
    A calculator's are its public attributes, unless its class says what they are with a ``_dependencies`` method (:class:`~desilike.posterior.Posterior`
    reads its likelihood's parameters live).

    Parameters
    ----------
    node : Node
        The calculator or Variable.

    Returns
    -------
    list
    """
    method = getattr(node, '_dependencies', None)
    if method is not None:
        return method()
    return [value for name, value in node.__dict__.items() if not name.startswith('_')]


def walk(root, level=None, exclude=None, filter=None, through_variables=True):
    """Yield the calculators reachable from *root* (or, with *filter*, the nodes of another kind), depth-first, each node once.

    The dependencies are found (by :func:`_iter_node`) in both the constructor arguments (``_init``) and the public attributes, and
    behind the Variables found there, in the nodes they are computed from (:meth:`~desilike.parameter.Variable._dependencies`, as a
    build follows them). Each calculator is yielded before its dependencies are scanned, so a consumer that changes a calculator
    (:func:`replace`) changes what is descended into next.

    Parameters
    ----------
    root : Calculator or list of Calculator
        The calculators the walk starts from.
    level : int or None
        Maximal depth of the walk (``None`` for unlimited, ``0`` for *root* only, ``1`` for *root* and its direct Calculator
        dependencies, ...). A Variable adds none, so the calculator computing a Variable that *root* holds is a direct dependency.
    exclude : set of int or None
        Ids of the objects never yielded nor descended into.
    filter : type, callable or None
        Selects the nodes yielded. ``None`` (the default) yields the Calculators, which is the walk almost every caller wants. A type
        or a predicate yields the nodes matching it instead, so ``filter=Variable`` gives every Variable reachable from *root*, at any
        depth, which is what :func:`share_params` needs. The walk descends through Calculators either way.
    through_variables : bool, default=True
        Whether to descend into the nodes the Variables found are computed from. :func:`copy` does not while it rebinds the copied tree,
        whose clones still name the original's calculators until it relinks them.

    Yields
    ------
    Node

    Examples
    --------
    Find the templates of a likelihood, and every parameter it reaches::

        from desilike.base import walk
        from desilike.parameter import Variable

        templates = [calculator for calculator in walk(likelihood) if isinstance(calculator, Spectrum2Template)]
        variables = list(walk(likelihood, filter=Variable))
    """
    seen = set(exclude or ())
    if filter is None:
        def match(node): return isinstance(node, Calculator)
    elif isinstance(filter, type):
        def match(node, _type=filter): return isinstance(node, _type)
    else:
        match = filter

    def descend(current, depth):
        if id(current) in seen:
            return
        seen.add(id(current))
        if match(current):
            yield current
        if isinstance(current, Variable):
            sources = current._dependencies() if through_variables else []
        elif level is not None and depth >= level:
            return
        else:
            # A calculator holds its nodes in its constructor arguments and in its public attributes; both are scanned, so a dependency
            # reachable by either path is found.
            args, kwargs = current._init
            sources = list(args) + list(kwargs.values())
            sources += [value for key, value in current.__dict__.items() if not key.startswith('_')]
        for source in sources:
            for dep in _iter_node(source):
                yield from descend(dep, depth + isinstance(dep, Calculator))

    for start in (list(root) if isinstance(root, (list, tuple)) else [root]):
        yield from descend(start, 0)


def replace(node, old, new, level: int | None=None, _through_variables=True, _reason='replace'):
    """Replace, in *node* and its transitive Calculator dependencies, every Node matched by *old* with *new*.

    It rewrites both the stored constructor arguments (``_init``) and the public attributes (``__dict__``), rebuilding nested
    containers. A replaced Calculator survives a constructor run again (``update()``, :func:`copy`): it is recorded in its parent's
    constructor arguments, and in those of every ancestor that created the branch holding it, where that constructor takes the branch
    as a keyword of the attribute's name. It is meant for construction time, before :func:`build`, e.g. to share a parameter across
    calculators::

        replace(bispectrum, bispectrum.b1, power_spectrum.b1)
        replace(bispectrum, lambda node: node.name == 'b1', power_spectrum.b1)

    A graph built before over a calculator this changes refuses to run from then on, as after its ``update()``, so build it again.

    Parameters
    ----------
    node : Calculator
        Root calculator to rewrite in place.
    old : Node or callable
        Either a :class:`~desilike.parameter.Node` (matched by identity) or a predicate
        ``callable(Node) -> bool`` returning ``True`` for nodes that should be replaced.
    new : Node or callable
        Replacement node, or a callable ``callable(Node) -> Node`` giving the replacement of each matched node.
    level : int or None
        Maximal dependency depth to descend into (see :func:`walk`);
        ``None`` (default) is unlimited.

    Returns
    -------
    Calculator
        *node*, for chaining.
    """
    def replace_node(value, match, new):
        """Return *value* with every Node satisfying ``match(node)`` replaced by *new* (a Node, or a callable giving the replacement of the
        matched node).

        Mutating, path-aware sibling of `_iter_node`: rebuilds standard containers
        (``list``/``tuple``/``set``/``frozenset``/``dict``, keys and values) and
        :class:`VariableCollection` so a node held in e.g. a tuple-of-tuples or a collection
        is replaced.  Does not descend into Nodes (a Node is replaced as a whole when it matches).
        """
        if isinstance(value, Node):
            if not match(value):
                return value
            return new if isinstance(new, Node) else new(value)
        if isinstance(value, dict):
            return {replace_node(key, match, new): replace_node(item, match, new) for key, item in value.items()}
        if isinstance(value, list):
            return [replace_node(item, match, new) for item in value]
        if isinstance(value, tuple):
            return tuple(replace_node(item, match, new) for item in value)
        if isinstance(value, set):
            return {replace_node(item, match, new) for item in value}
        if isinstance(value, frozenset):
            return frozenset(replace_node(item, match, new) for item in value)
        if isinstance(value, VariableCollection):
            substituted = VariableCollection()
            for item in value:
                substituted.set(replace_node(item, match, new))
            return substituted
        return value

    # Normalize *old* to a predicate.  A Node is itself callable, so test
    # ``isinstance(old, Node)`` before treating *old* as a predicate.
    if isinstance(old, Node):
        match = lambda candidate: candidate is old
    else:
        match = old
    # Never descend into (or substitute inside) the freshly-inserted replacement.
    exclude = {id(new)} if isinstance(new, Node) else None
    # holders collects the ids of the calculators a Calculator was replaced in, directly or below a dependency
    visited, holders = [], set()
    for calculator in walk(node, level=level, exclude=exclude, through_variables=_through_variables):
        visited.append(calculator)
        # The constructor arguments are rewritten, so that a later __post_init__ reading _init stays consistent.
        args, kwargs = calculator._init
        new_args = tuple(replace_node(arg, match, new) for arg in args)
        new_kwargs = {key: replace_node(value, match, new) for key, value in kwargs.items()}
        # Containers are rebuilt whether or not they held a match: the calculator changed if the nodes it holds did.
        changed = sorted(map(id, _iter_node((args, kwargs)))) != sorted(map(id, _iter_node((new_args, new_kwargs))))
        # The public attributes are rewritten next.
        extra_init_kwargs = {}
        for key, value in list(calculator.__dict__.items()):
            if key.startswith('_'):
                continue
            new_value = replace_node(value, match, new)
            if new_value is not value:
                changed = changed or sorted(map(id, _iter_node(value))) != sorted(map(id, _iter_node(new_value)))
                setattr(calculator, key, new_value)
                # A direct Calculator-valued attribute is synced into _init, so that a later update() reuses the replacement rather
                # than create the old node again. Variables keep their identity in _init (it is replaced there directly above), and
                # containers are left out because replace_node already updated their counterparts in new_args / new_kwargs (adding a
                # container key here would duplicate positional arguments already stored in _init).
                if isinstance(value, Calculator) and (key not in new_kwargs or new_kwargs[key] is not new_value):
                    extra_init_kwargs[key] = new_value
                if isinstance(value, Calculator):
                    holders.add(id(calculator))
        calculator._init = (new_args, {**new_kwargs, **extra_init_kwargs})
        if changed and _reason is not None:
            _invalidate_owners(calculator, f'{type(calculator).__name__} was edited by {_reason}')
    # A calculator a constructor creates itself (an attribute, absent from its arguments) is created anew when the constructor runs
    # again (`update`, `copy`), and everything below it with it: a Calculator replaced in there would be lost, and the original silently
    # restored. So each ancestor that created a holder of the replacement records that holder in its arguments, under the attribute's
    # name, where its constructor takes it (e.g. a theory's ``basis=``); the constructor then gets the holder rather than create a fresh
    # one. A constructor without such a keyword is left as it is. This runs up to the root, as a fixed point, since a calculator holding a
    # holder, by argument or attribute, is one.
    grown = True
    while grown:
        grown = False
        for calculator in visited:
            held = {key: value for key, value in calculator.__dict__.items()
                    if not key.startswith('_') and isinstance(value, Calculator) and id(value) in holders}
            if not held:
                continue
            if id(calculator) not in holders:
                holders.add(id(calculator))
                grown = True
            args, kwargs = calculator._init
            given = {id(dep) for value in list(args) + list(kwargs.values()) for dep in _iter_node(value)}
            accepted = inspect.signature(type(calculator).__init__).parameters
            pins = {key: value for key, value in held.items() if id(value) not in given and key in accepted}
            if pins:
                calculator._init = (args, {**kwargs, **pins})
    return node


def copy(node, level=None):
    """Return an independent copy of *node* and its Calculator dependencies.

    Every Calculator in the tree (down to depth *level*, all of it by default) is constructed again with a shallow copy of its stored
    ``_init`` arguments, so no Calculator is shared. That makes the copy the way to build a second graph over one tree, since a build
    configures Calculators in place and two graphs must not share any.

    Variables are copied, not shared. The ones the copy's constructors create are bound back, by the name they were declared with, to
    clones of the original's, so every prior, ``derived``, ``fixed``, ``ref`` or namespace set on the original after construction carries
    over (re-running ``__init__`` alone
    would reset them to the class defaults), while ``get_params(copy)['b1'] is not get_params(original)['b1']``. Updating one afterwards
    leaves the other alone, so the solved parameters of a profiler's copy set to ``derived='best'`` leave a sampler's copy of the same
    likelihood marginalising them. A derived parameter's ``depends`` are rewired to the clones too. To have two calculators read one
    Parameter object, use :func:`share_params`.

    The default copies the whole tree, which is what every caller means by ``copy``; pass *level* for a deliberately shallow copy.
    *level* follows :func:`walk` and :func:`replace`: ``level=0`` copies only *node* itself, ``level=1`` copies *node* and its
    direct Calculator dependencies, and ``None`` (default) copies the entire tree.

    Parameters
    ----------
    node : Calculator or list of Calculator
        Root calculator to copy; a list is copied together, a calculator they share staying one (the copies share its copy).
    level : int or None, default=None
        Maximum dependency depth to copy (``None`` = unlimited).

    Returns
    -------
    Calculator or list of Calculator
        The newly-created root instance (instances, for a list).
    """
    from .graph import get_params

    def set_depends(variable, depends):
        # This points the expression of *variable* at *depends*, the copies of what it read, which is not a setting of the user's.
        user_fields = variable._user_fields
        variable.update(depends=depends)
        variable._user_fields = user_fields

    # The Variables are cloned, each clone's `depends` pointing at the other clones; the calculators there are rewired below.
    clones = {variable.name: variable.clone() for variable in get_params(node)}
    for clone in clones.values():
        depends = getattr(clone, 'depends', None)
        if depends:
            set_depends(clone, {key: clones.get(dep.name, dep) if isinstance(dep, Variable) else dep for key, dep in depends.items()})
    bind = VariableCollection(list(clones.values()))

    # Every Calculator is constructed again from its stored arguments, on new objects. A calculator's arguments go first: a constructor
    # is free to reconfigure the calculators it is handed (``self.template.update(k=...)`` is how every theory sizes its template), so
    # they must be the reconstructed ones by then. Recursing through ``_init`` visits every argument once, however many paths lead to it
    # (a template reached through the theory's own arguments and through ``pt`` is the reconstructed one on both), and the calculators a
    # constructor creates itself are created by it.
    to_visit = {id(calculator) for calculator in walk(node, level=level)}
    done = {}

    def remap(value):
        if isinstance(value, Calculator):
            if id(value) not in to_visit:
                return value
            if id(value) not in done:
                args, kwargs = value._init
                args = [remap(arg) for arg in args]
                kwargs = {key: remap(item) for key, item in kwargs.items()}
                new = done[id(value)] = type(value)(*args, **kwargs)
                # The new calculator is rebound here, not once after the whole traversal. A constructor is free to read its children's
                # parameters with `get_params`, and one that does has to see settled objects: `__init__` makes fresh Parameters every
                # time it runs, so between a child's reconstruction and a single bind at the end the tree would hold two objects per
                # name.
                #
                # The Variables its constructor declared are rebound to the copies of those the original's declared, by the name each was
                # declared with, so a namespace set since on the original's is the copy's too. The rest of the subtree is then rebound by
                # name, so that a constructor which reconfigured what it was handed (`self.template.update(k=...)`) is repaired by its own
                # parent's turn.
                #
                # Rebinding by name leaves `update()` free to change the parameter set (counterterms and band powers come and go with `k`
                # and `ells`). Names that disappeared stay gone, names that appeared are left alone, and only the survivors are rewired
                # to the object the tree already had.
                #
                # A Variable that a calculator created by these constructors computes (`variable.update(derived=self)` there) is
                # computed by that new calculator in the copy.
                originals = {name: variables[0] for name, variables in _declared_variables(value, through_variables=False).items() if len(variables) == 1}
                substitutes = {}
                for name, declarations in _declared_variables(new, through_variables=False).items():
                    original = originals.get(name)
                    if original is None or original.name not in bind:
                        continue
                    clone = bind[original.name]
                    for variable in declarations:
                        if variable is not clone:
                            if variable._writer is not None:
                                clone._writer = variable._writer
                            substitutes[id(variable)] = clone
                if substitutes:
                    replace(new, lambda node: id(node) in substitutes, lambda node: substitutes[id(node)], _through_variables=False, _reason=None)
                for variable in walk(new, filter=Variable, through_variables=False):
                    if variable._writer is not None and variable.name in bind and bind[variable.name] is not variable:
                        bind[variable.name]._writer = variable._writer
                # The copy's Variables are rewired to the same-named ones of *bind*, the framework's own rebinding, which invalidates no graph.
                by_name = {variable.name: variable for variable in bind}
                replace(new, lambda other: isinstance(other, Variable) and by_name.get(other.name, other) is not other, lambda other: by_name[other.name], _through_variables=False, _reason=None)
            return done[id(value)]
        if isinstance(value, Variable):
            # The copy's Variable is handed over before the constructor runs: one that updates what it is handed (a calculator that
            # computes it, `variable.update(derived=self)`) must not change the original's.
            return bind.get(value.name, value)
        if isinstance(value, VariableCollection):
            return VariableCollection([remap(item) for item in value])
        if isinstance(value, (list, tuple)):
            return type(value)([remap(item) for item in value])
        if isinstance(value, dict):
            return {key: remap(item) for key, item in value.items()}
        return value

    new_root = remap(node)
    # The calculators reached through a Variable only (the one that computes it, those its expression reads) are copied too. A
    # calculator whose constructor links the Variable to itself (`variable.update(derived=self)`) has linked the copy by now; a link
    # made outside a constructor is moved onto the copy here.
    for variable in bind:
        writer = variable._writer
        if writer is not None and id(writer) in to_visit:
            new_writer = remap(writer)
            if variable._writer is writer:
                variable._writer = new_writer
        depends = getattr(variable, 'depends', None) or {}
        if any(isinstance(dep, Calculator) and id(dep) in to_visit for dep in depends.values()):
            set_depends(variable, {key: remap(dep) if isinstance(dep, Calculator) else dep for key, dep in depends.items()})
    return new_root


def share_params(calculators, names=None, level: int | None=None):
    """Share Parameter objects across *calculators* so that same-named parameters
    become a single object — one prior and one value when they are compiled together.

    Parameters
    ----------
    calculators : sequence of Calculator
        Instances whose parameters should be unified.  For each shared name the
        **first** calculator (in list order) that defines it provides the canonical
        Parameter object; every other occurrence is rewired to it (via :func:`replace`).
    names : str, sequence of str, or None
        Parameter name(s) to share.  ``None`` (default) shares **every** name that
        appears, i.e. all same-named parameters across *calculators* are unified.
    level : int or None
        Maximal dependency depth to search/rewrite (see :func:`walk`);
        ``None`` (default) is unlimited.

    Returns
    -------
    list of Calculator
        The same instances, modified in place.  A graph built before over a calculator this changes refuses to run from then on: build
        again.

    Examples
    --------
    >>> share_params([power_spectrum, bispectrum], names='b1')
    >>> share_params([power_spectrum, bispectrum])   # unify all same-named parameters
    """
    calculators = list(calculators)
    if isinstance(names, str):
        names = [names]
    names = None if names is None else set(names)
    # The canonical Parameter of each name is its first occurrence, in calculator order.
    canonical = {}
    for calculator in calculators:
        for variable in walk(calculator, level=level, filter=Variable):
            if names is not None and variable.name not in names:
                continue
            canonical.setdefault(variable.name, variable)
    # Every matching parameter in every calculator is rewired to its canonical object.
    for name, shared in canonical.items():
        for calculator in calculators:
            replace(calculator, lambda node, _name=name: isinstance(node, Variable) and node.name == _name, shared, level=level, _reason='share_params')
    return calculators


def _declared_variables(calculator, through_variables=True):
    """Return the Variables of *calculator*'s tree that its constructor declared, as lists by the name each was declared with.

    A Variable reachable from the constructor's arguments belongs to whoever passed it, and is left out: a theory handed to an observable
    keeps its parameters through its own ``update()``, and the parameters handed to a :class:`Prior` are the caller's. A Variable renamed
    since its declaration (``param.update(namespace=...)``) is listed under the name declared.
    """
    args, kwargs = calculator._init
    passed = [node for value in (*args, *kwargs.values()) for node in _iter_node(value)]
    excluded = {id(node) for node in passed if isinstance(node, Variable)}
    passed_calculators = [node for node in passed if isinstance(node, Calculator)]
    excluded |= {id(variable) for variable in walk(passed_calculators, filter=Variable, through_variables=through_variables)}
    declared = {}
    for variable in walk(calculator, filter=Variable, through_variables=through_variables):
        if id(variable) not in excluded:
            declared.setdefault(variable._declared_name or variable.name, []).append(variable)
    return declared


def _invalidate_owners(node, reason):
    """Mark every graph built over *node* (a calculator, or a Variable it reads) invalid, with *reason* and the caller's line.

    The graphs are not at fault, so they are not touched further: each simply refuses the next
    time it is called, and says what invalidated it (the first reason, if several).  Reporting there rather than raising here is
    deliberate -- almost every reconfiguration is legitimate (a constructor sizing the child it
    was handed, an emulator being swapped in), and forbidding those to catch the rare accident
    costs more than it saves.  The settings version advances, so that a ``jax.jit`` of a graph traced before is traced again, and refuses.
    """
    owners = node._owners
    if not owners:
        return
    # The caller's line is that of the first frame outside the modules of this package (a test, a theory, a script).
    frames = [frame for frame in traceback.extract_stack()[:-2] if os.path.dirname(frame.filename) != os.path.dirname(__file__)]
    where = f' at {os.path.basename(frames[-1].filename)}:{frames[-1].lineno}' if frames else ''
    for graph in list(owners):
        if graph._invalid is None:
            graph._invalid = f'{reason}{where}'
    owners.clear()
    advance()


class _Expression(Calculator):
    """Evaluates a parameter's expression (``derived='b1p / template.sigma8'``): the calculator computing it in a graph, made by the
    build (one per graph), on which the calculators holding the parameter depend."""

    def __init__(self, param):
        self._param = param

    def _dependencies(self):
        # The expression's dependencies come first, as `get_params` lists them.
        return [self._param._dependencies(), self._param]

    def __call__(self):
        self._param()

    def tree_flatten(self):
        """Return no pytree children and no static data: its output is the parameter it writes.

        Returns
        -------
        children : list
        aux : None
        """
        return [], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        """Return an instance without outputs.

        Parameters
        ----------
        aux : None
        children : list

        Returns
        -------
        _Expression
        """
        return object.__new__(cls)


class _DerivedValue(Calculator):
    """Evaluates a value given to a build (``build(root, derived={name: function})``), the derived parameter *name* of its graph: made by
    the build, it depends on *after* (the root, or the likelihood of a Posterior), so it runs after it in the same run of the graph, and
    *function* reads the outputs of the calculators it closes over at the point evaluated."""

    def __init__(self, after, name, function):
        self.after = after
        self._function = function
        self.param = Parameter(name, derived=self)

    def __call__(self):
        self.param.value = self._function()

    def tree_flatten(self):
        """Return no pytree children and no static data: its output is the parameter it writes.

        Returns
        -------
        children : list
        aux : None
        """
        return [], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        """Return an instance without outputs.

        Parameters
        ----------
        aux : None
        children : list

        Returns
        -------
        _DerivedValue
        """
        return object.__new__(cls)


class ComputedParameters(Calculator):
    """Computes parameters from others with a function: what :func:`reparameterize` makes.

    Parameters
    ----------
    params : list of Parameter
        The parameters it computes, which are no longer sampled and lose their prior (``param.update(derived=self)``).
    new : list of Parameter
        The parameters they are computed from, sampled in their place, with their own priors.
    transform : callable
        ``transform(*new_values, **depends) -> values`` returns one value per parameter of *params* (a single value for one), and is
        JAX-traceable.
    depends : dict, optional
        Other nodes *transform* reads, by keyword: calculators (passed as themselves, e.g. ``template`` to read ``template.sigma8``)
        or Variables (passed by value).
    """

    def __init__(self, params, new, transform, depends=None):
        self.new = list(new)
        self.depends = dict(depends or {})
        self._transform = transform
        self.params = [param.update(derived=self) for param in params]

    def __call__(self):
        depends = {key: dep.value if isinstance(dep, Variable) else dep for key, dep in self.depends.items()}
        values = self._transform(*[param.value for param in self.new], **depends)
        values = tuple(values) if isinstance(values, (tuple, list)) else (values,)
        if len(values) != len(self.params):
            raise ValueError(f'reparameterize: the transform returned {len(values)} values for {len(self.params)} parameters '
                             f'{[param.name for param in self.params]}')
        for param, value in zip(self.params, values):
            param.value = value

    def tree_flatten(self):
        """Return no pytree children and no static data: its outputs are the parameters it writes.

        Returns
        -------
        children : list
        aux : None
        """
        return [], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        """Return an instance without outputs.

        Parameters
        ----------
        aux : None
        children : list

        Returns
        -------
        ComputedParameters
        """
        return object.__new__(cls)


def reparameterize(params, new, transform, depends=None):
    """Compute *params* from the parameters *new* with *transform*, which are sampled in their place.

    *params* are no longer sampled and their priors are dropped: the prior is on *new*.  This changes the model's prior basis (e.g. a
    prior on ``b1 * sigma8`` rather than on ``b1``), with no Jacobian.  To change only the coordinates a sampler moves in, keeping the
    posterior, use a conditioner instead (:class:`~desilike.conditioning.AffineConditioner`, :ref:`user-reparameterising`).  No build
    or graph argument is needed: the calculators holding *params* now depend on the one computing them, which reads *new* and *depends*.

    Parameters
    ----------
    params : Parameter or list of Parameter
        The parameters to compute, as the tree holds them (``get_params(theory)['LRG1.b1']``).
    new : Parameter or list of Parameter
        The parameters to sample instead, created by the caller with their priors.
    transform : callable
        ``transform(*new_values, **depends) -> values`` returns one value per parameter of *params*, and is JAX-traceable.
    depends : dict, optional
        Other nodes *transform* reads, by keyword: calculators (passed as themselves) or Variables (passed by value).

    Returns
    -------
    ComputedParameters
        The calculator that computes *params*.

    Examples
    --------
    >>> params = get_params(theory)
    >>> b1p = Parameter('LRG1.b1p', prior=dict(dist='norm', loc=1.2, scale=1.))
    >>> b2p = Parameter('LRG1.b2p', prior=dict(dist='norm', loc=0., scale=5.))
    >>> reparameterize([params['LRG1.b1'], params['LRG1.b2']], [b1p, b2p],
    ...                lambda b1p, b2p, template: (b1p / template.sigma8, b2p / template.sigma8**2), depends={'template': template})
    >>> posterior = build(Posterior(likelihood))   # samples LRG1.b1p, LRG1.b2p; LRG1.b1, LRG1.b2 computed, stored as derived
    """
    params = [params] if isinstance(params, Variable) else list(params)
    new = [new] if isinstance(new, Variable) else list(new)
    return ComputedParameters(params, new, transform, depends=depends)
