.. _developer-calculator:

####################
Writing a calculator
####################

This page is for developers writing their own calculators: a theory model, a variant of a desilike template, a likelihood. It describes
what a calculator is made of, what a build checks and what it cannot see, and gives an example of each pattern. The examples run as they
are, from top to bottom in one session. All but the last section need numpy and jax only, and the last one uses desilike's
galaxy-clustering templates, with cosmoprimo.

.. contents:: On this page
   :local:
   :depth: 1


Overview
========

Every step of a desilike pipeline is a *calculator*, a subclass of :class:`~desilike.base.Calculator`. A calculator does the following.

* Its ``__init__`` declares the parameters and the calculators it reads.
* Its ``__post_init__`` sets it up.
* Its ``__call__`` computes.
* Its ``tree_flatten`` and ``tree_unflatten`` say what its outputs are.

Calculators are linked by handing them to each other's constructors, so a pipeline is a tree, whose root is usually a likelihood.
:func:`~desilike.base.build` turns the tree into a function of the parameters, a :class:`~desilike.base.CompiledGraph`, which JAX can
transform (``jax.jit``, ``jax.grad``, ``jax.vmap``).

Our first example has three calculators: a power-law template, a tracer biasing it, and a Gaussian likelihood of the tracer's power. Later
sections reuse them.

.. code-block:: python

    import numpy as np
    import jax
    import jax.numpy as jnp

    from desilike import Parameter, build, explain, override
    from desilike.base import Calculator, GaussianLikelihood, SumLikelihood


    class Template(Calculator):
        """Linear power spectrum, amplitude * (k / pivot)**tilt."""

        def __init__(self, k=None, pivot=0.1):
            # The nodes: every parameter and every calculator this one reads, as public attributes.
            self.amplitude = Parameter('amplitude', value=1., prior=dict(limits=[0.5, 2.]), latex='A')
            self.tilt = Parameter('tilt', value=-1., prior=dict(limits=[-3., 1.]), latex='n')

        def __post_init__(self, k=None, pivot=0.1):
            # The setup that creates no node, run at the build.
            self.k = np.geomspace(1e-3, 1., 200) if k is None else np.asarray(k, dtype='f8')
            self._pivot = float(pivot)

        def __call__(self):
            # The computation. A parameter acts as a number in JAX expressions.
            self.power = self.amplitude * (self.k / self._pivot) ** self.tilt
            return self.power

        def tree_flatten(self):
            # The outputs (children) and the static data (aux).
            return [self.power], {'k': self.k}

        @classmethod
        def tree_unflatten(cls, aux, children):
            template = object.__new__(cls)
            template.power, = children
            template.k = aux['k']
            return template


    class Tracer(Calculator):
        """Biased tracer of a template, b1**2 * power + shot."""

        def __init__(self, k=None, template=None, namespace=None):
            self.b1 = Parameter('b1', value=2., prior=dict(limits=[0.5, 4.]), latex='b_1', namespace=namespace)
            self.shot = Parameter('shot', value=0., prior=dict(dist='norm', loc=0., scale=1.), namespace=namespace)
            if template is None:
                template = Template()  # a default dependency, created here
            self.template = template
            if k is not None:
                self.template.update(k=k)  # the template is evaluated on the tracer's k

        def __post_init__(self, k=None, template=None, namespace=None):
            # A dependency is set up first, so its setup can be read here.
            self.k = self.template.k

        def __call__(self):
            self.power = self.b1 ** 2 * self.template.power + self.shot
            return self.power

        def tree_flatten(self):
            return [self.power], {'k': self.k}

        @classmethod
        def tree_unflatten(cls, aux, children):
            tracer = object.__new__(cls)
            tracer.power, = children
            tracer.k = aux['k']
            return tracer


    class Observable(GaussianLikelihood):
        """Gaussian likelihood of a tracer's power, with independent errors."""

        def __init__(self, theory, data, error, k):
            self.theory = theory
            self.theory.update(k=k)  # the theory is evaluated on the k of the data
            self.flatdata = jnp.asarray(data)
            self.precision = jnp.diag(1. / jnp.asarray(error) ** 2)

        def __call__(self):
            self.flattheory = self.theory.power
            return super().__call__()  # sets self.logpdf and returns it


    k = np.linspace(0.02, 0.2, 10)
    error = 0.2 * (k / 0.1) ** -1.
    data = 4. * (k / 0.1) ** -1. + 0.3 + np.random.default_rng(42).normal(0., error)

    template = Template()
    tracer = Tracer(template=template, namespace='LRG')
    likelihood = Observable(tracer, data, error, k=k)

    graph = build(likelihood)
    print(graph())                                # at the parameters' current values
    print(graph({'LRG.b1': 2.1, 'tilt': -1.}))    # the other parameters at their current values
    print(jax.grad(graph)({'LRG.b1': 2.1, 'tilt': -1.}))
    print(tracer.power)                           # after an eager call, the outputs are on the calculators

.. code-block:: text

    -14.71541370056366
    -8.782125522884044
    {'LRG.b1': Array(-154.46997477, dtype=float64, weak_type=True), 'tilt': Array(110.7711002, dtype=float64, weak_type=True)}
    [22.05    11.025    7.35     5.5125   4.41     3.675    3.15     2.75625
      2.45     2.205  ]

The build runs no constructor. It finds the nodes of the tree, sets them up (``__post_init__``, in dependency order), and runs each
``__call__`` once on abstract values, to record the shapes of the outputs. It does not evaluate the graph, so a calculator holds no
outputs until the graph is called. :func:`~desilike.graph.explain` says what the build decided:

.. code-block:: python

    print(explain(graph))

.. code-block:: text

    Observable: 3 calculators, snap on
    sampled (4):
        amplitude, tilt, LRG.b1, LRG.shot
    calculators, in the order they run:
        Template
        Tracer
        Observable

The rest of this page describes each method in turn (:ref:`developer-calculator-lifecycle`, :ref:`developer-calculator-outputs`),
then how to subclass a calculator, how to declare parameters, the calculators evaluated outside JAX, the calculators run together (snap)
and emulated calculators. It ends with a galaxy-clustering example and a checklist.


.. _developer-calculator-lifecycle:

The lifecycle
=============

``__init__``: the nodes
-----------------------

``__init__`` runs at construction, and again at ``update()`` and :func:`~desilike.base.copy`. It creates every node the calculator
reads.

* It creates every :class:`~desilike.parameter.Parameter` (or :class:`~desilike.parameter.Variable`), and holds every calculator it
  reads, as a **public** attribute (``self.b1 = Parameter(...)``, ``self.template = template``). The build finds the dependencies among
  the public attributes, also inside lists, tuples and dicts. A calculator held under a private name (``self._template``) is not a
  dependency.
* It creates the default dependencies (``Template()`` when no template is given).
* It configures its dependencies with their ``update(...)``. A parent aligns its child to its own configuration, as the observable sets
  the tracer's ``k``, and the tracer its template's.
* It stays cheap, since it runs again at each ``update()``. Heavy setup goes in ``__post_init__``.

``update(**kwargs)`` runs ``__init__`` again with the keyword arguments merged into those of the construction. A parameter declared again
under the same name is the same object afterwards, so a reference to it stays valid, and the settings made on it outside a constructor
(``param.update(prior=...)``) are kept. The graphs built over the calculator refuse to run until they are built again. As ``update``
merges keyword arguments, give the constructor's arguments by keyword: ``Template(k=k)``, not ``Template(k)``.

``__post_init__``: the setup
----------------------------

``__post_init__`` runs at each build, before the trace, in dependency order: the ``__post_init__`` of a dependency runs before that of
the calculators reading it, which may then read its setup (``self.template.k`` in ``Tracer``).

* It receives the arguments of the construction, as ``__init__`` does. Its signature must accept them, which is checked when the class is
  defined (see the example below).
* It does the setup that creates no node: numpy arrays, scalars, helper objects (a multipole projector, an FFTLog plan), fiducial
  quantities computed with cosmoprimo.
* It creates no Parameter and no calculator, and calls no ``update()`` of a node of the graph. A build raises if a calculator is linked to
  another after its construction.
* It may run several times, at each build. A quantity derived from a raw input is derived again from the raw value: store the raw value
  under a private name in ``__init__``, and never modify it.

For example, a likelihood with a covariance estimated from mocks, whose precision matrix carries the Hartlap factor:

.. code-block:: python

    class MockCovarianceObservable(Observable):
        """Gaussian likelihood with a covariance estimated from nmocks mocks."""

        def __init__(self, theory, data, covariance, k, nmocks=1000):
            self.theory = theory
            self.theory.update(k=k)
            self.flatdata = jnp.asarray(data)
            self._covariance = np.asarray(covariance)  # the raw input, never modified

        def __post_init__(self, theory, data, covariance, k, nmocks=1000):
            # Derived from the raw covariance at each build.
            hartlap = (nmocks - self.flatdata.size - 2.) / (nmocks - 1.)
            self.precision = jnp.asarray(hartlap * np.linalg.inv(self._covariance))


    mock_likelihood = MockCovarianceObservable(Tracer(namespace='LRG'), data, np.diag(error ** 2), k=k, nmocks=500)
    print(build(mock_likelihood)())

.. code-block:: text

    -14.391025823396925

A subclass adding constructor arguments defines a ``__post_init__`` accepting them too, which calls its parent's with the parent's
arguments. Without one, the class definition raises:

.. code-block:: python

    try:
        class GrowthTracer(Tracer):

            def __init__(self, growth, k=None, template=None, namespace=None):
                super().__init__(k=k, template=template, namespace=namespace)
                self.growth = growth

    except TypeError as exc:
        print(exc)

.. code-block:: text

    GrowthTracer.__init__ takes ['growth'], which the __post_init__ it inherits from Tracer does not accept -- and the two are handed the same arguments. Give it a matching signature, or `*args, **kwargs` when it reads none of them.

``__call__``: the computation
-----------------------------

``__call__`` computes the outputs from the parameters' values, the dependencies' outputs and the setup.

* A parameter acts as a number or an array in JAX expressions (``self.b1 ** 2``), and its value is also ``self.b1.value``.
* It reads the outputs of its dependencies as attributes (``self.template.power``).
* It sets its outputs as attributes, and returns its output value: an array, a tuple of arrays, ``None`` (the outputs are the attributes)
  or ``self``. The graph of a calculator returns that value.
* It runs in JAX: ``jax.numpy``, no ``float()`` or numpy on parameters or outputs, no writing into an array
  (``array.at[index].set(value)`` instead). A calculator that cannot (it calls a Boltzmann code, say) is evaluated outside JAX, see
  :ref:`developer-calculator-external`.
* It creates no node, and holds no calculator it did not hold after ``__init__``.

What the calculators reading a calculator find of it is its setup (what ``__init__`` and ``__post_init__`` set) and its outputs (what
``tree_unflatten`` sets from ``tree_flatten``, see :ref:`developer-calculator-outputs`). The build makes sure of it, and three rules
follow.

1. **What is not an output is dropped.** An attribute ``__call__`` sets beyond its outputs is dropped after it in a build. A temporary
   result is fine, but a calculator reading it fails, with a note naming it. Export it, or set it in ``__post_init__`` if it does not
   depend on the parameters.
2. **The setup is assigned only as an output.** ``__call__`` assigns an attribute set before it (in ``__init__`` or ``__post_init__``)
   only if it is an output: otherwise the readers would find the value from before the call, and a build raises. Export what
   ``__call__`` computes, under a name of its own if the setup value is needed too. The build watches the assignments, and compares no
   values.
3. **Nothing is changed in place.** ``__call__`` changes nothing of the setup in place: an item of a dict, an element of an array, an
   attribute of an object held. The build does not see it, and the readers would find values from another evaluation (or traced values).

Here is the first rule at work: a template computing its logarithm, read by a tracer, but not exported.

.. code-block:: python

    class LogTemplate(Template):

        def __call__(self):
            super().__call__()
            self.log_power = jnp.log(self.power)  # not an output
            return self.power


    class LogTracer(Tracer):

        def __call__(self):
            self.power = self.b1 ** 2 * jnp.exp(self.template.log_power) + self.shot
            return self.power


    try:
        build(LogTracer(template=LogTemplate()))
    except AttributeError as exc:
        print(exc)
        print(exc.__notes__[0])  # the note of the build

.. code-block:: text

    'LogTemplate' object has no attribute 'log_power'
    'log_power' was set by LogTemplate.__call__ but is not among its outputs (tree_flatten / tree_unflatten), so that it is not handed to the calculators reading it outside JAX or in a snap group: export it, or set it in __post_init__ if it does not depend on the parameters.

The second rule: a calculator updating a factor of its setup.

.. code-block:: python

    class Rescaled(Calculator):
        """The template's power times a scale set at the build, itself times the amplitude."""

        def __init__(self, template, scale=2.):
            self.template = template

        def __post_init__(self, template, scale=2.):
            self.scale = float(scale)

        def __call__(self):
            self.scale = self.scale * self.template.amplitude  # rebinds the setup
            self.power = self.scale * self.template.power
            return self.power

        def tree_flatten(self):
            return [self.power], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            rescaled = object.__new__(cls)
            rescaled.power, = children
            return rescaled


    try:
        build(Rescaled(Template(k=k)))
    except ValueError as exc:
        print(exc)

.. code-block:: text

    Rescaled.__call__ assigns 'scale', set before it (in __init__ or __post_init__), and its outputs (tree_flatten / tree_unflatten) do not carry it: the calculators reading Rescaled outside JAX or in a snap group would find the value from before the call. Export what __call__ computes, under a name of its own if the setup value is needed too.

The fix computes under a name of its own, here a local variable (an output ``self.effective_scale`` would do too):

.. code-block:: python

    class LocallyRescaled(Rescaled):

        def __call__(self):
            effective_scale = self.scale * self.template.amplitude
            self.power = effective_scale * self.template.power
            return self.power


    print(build(LocallyRescaled(Template(k=k)))())


.. code-block:: text

    [10.          5.          3.33333333  2.5         2.          1.66666667
      1.42857143  1.25        1.11111111  1.        ]

.. _developer-calculator-outputs:

The outputs: ``tree_flatten`` and ``tree_unflatten``
====================================================

Every calculator class is a JAX pytree, through ``tree_flatten`` and ``tree_unflatten``: the pair is the calculator's outputs. The
calculators reading it outside JAX or in a snap group are handed them, a checkpointed calculator's backward pass recomputes from them, and
an emulator of the calculator learns them (its predictions are the children). The contract is that of JAX.

* ``tree_flatten(self)`` returns ``(children, aux)``.
* The **children** are the outputs, numbers and arrays in lists, tuples or dicts, of a structure, shapes and dtypes that the
  parameters' values do not change. A build raises on any other leaf (a string, a calculator).
* The **aux** is static data: the parameters' values do not change it. It compares with ``==``, arrays by their shapes and values, and it
  pickles, so that an emulator of the calculator can be written. The nodes it holds (the Parameters a calculator writes) are references.
* ``tree_unflatten(cls, aux, children)`` returns an instance carrying the outputs, made with ``object.__new__(cls)``, with no constructor
  run. It assigns, and computes nothing from *children*, which may be placeholders (shapes and dtypes in a build, traced values, an
  emulator's predictions).
* ``tree_flatten`` reads only the attributes ``tree_unflatten`` sets: as in JAX, the instance ``tree_unflatten`` returns flattens again.
* Every attribute ``__call__`` sets that another calculator reads is set by ``tree_unflatten``, from the children or the aux.

Unlike in JAX, the round trip keeps the outputs only, with no dependency, parameter or setup. In a graph, the calculators reading the
instance also find its setup. A calculator deployed from an emulator has none, so the aux carries what its readers need of the setup, such
as the grid of the outputs: ``Template`` puts its ``k`` in the aux, which ``Tracer.__post_init__`` reads, from a template or from its
emulator (see :ref:`developer-calculator-emulators`).

The children can be a dict:

.. code-block:: python

    class TemplateTable(Calculator):
        """The power of a template and its logarithmic slope, as a dict of outputs."""

        def __init__(self, template):
            self.template = template

        def __post_init__(self, template):
            self.k = self.template.k

        def __call__(self):
            power = self.template.power
            self.table = {'power': power, 'slope': jnp.gradient(jnp.log(power), jnp.log(self.k))}

        def tree_flatten(self):
            return self.table, {'k': self.k}

        @classmethod
        def tree_unflatten(cls, aux, children):
            table = object.__new__(cls)
            table.table = dict(children)
            table.k = aux['k']
            return table


    table = TemplateTable(Template(k=k))
    build(table)()
    print(table.table['slope'])

.. code-block:: text

    [-1. -1. -1. -1. -1. -1. -1. -1. -1. -1.]

A string among the children raises at build (the static data goes in the aux):

.. code-block:: python

    class LabelledTemplate(Template):

        def tree_flatten(self):
            return [self.power, 'linear'], {'k': self.k}

        @classmethod
        def tree_unflatten(cls, aux, children):
            template = object.__new__(cls)
            template.power, template.label = children
            template.k = aux['k']
            return template


    try:
        build(LabelledTemplate())
    except TypeError as exc:
        print(exc)

.. code-block:: text

    LabelledTemplate.tree_flatten children hold a str (leaf 1), not a number or an array: the children are the outputs, which JAX traces, and which are handed to the calculators reading them outside JAX, snapped and emulated. Static data goes in the aux (see Calculator.tree_flatten).

A calculator with no output (one writing parameters, see :ref:`developer-calculator-parameters`) returns ``[], None``, and a subclass
adding outputs extends its parent's pytree (see :ref:`developer-calculator-subclassing`).


.. _developer-calculator-subclassing:

Subclassing a calculator
========================

A variant of a calculator (a template with a free modulation, a theory with an extra output) is best written as a subclass, which keeps
its parent's code, snap and emulators. It follows these patterns, which the calculators of desi-clustering use
(``full_shape/extra_calc.py``).

* ``__init__`` calls ``super().__init__(...)`` with its parent's arguments, then creates its own parameters, or changes those of its
  parent (``self.sigmabao.update(fixed=False)``). The galaxy-clustering templates and theories declare theirs in a classmethod
  ``propose_params``, which a subclass extends (see :ref:`developer-calculator-galaxy-clustering`).
* ``__post_init__`` takes the subclass's arguments, and calls ``super().__post_init__(...)`` with its parent's.
* ``__call__`` calls ``super().__call__()``, then changes its parent's outputs (``self.power = ...``): they are outputs, so they may be
  assigned. It computes new outputs too.
* New outputs extend the parent's pytree.
* A variant that an emulator of its parent would get wrong says so in ``get_emulator_cls`` (see :ref:`developer-calculator-emulators`).

For example, a template with a running of the tilt, which also exports its local slope:

.. code-block:: python

    class RunningTemplate(Template):
        """Template amplitude * (k / pivot)**(tilt + running / 2 ln(k / pivot)), with its slope d ln P / d ln k."""

        def __init__(self, k=None, pivot=0.1, free_running=True):
            super().__init__(k=k, pivot=pivot)
            self.running = Parameter('running', value=0., prior=dict(limits=[-0.5, 0.5]), latex=r'\alpha')
            if not free_running:
                self.running.update(fixed=True)

        def __post_init__(self, k=None, pivot=0.1, free_running=True):
            super().__post_init__(k=k, pivot=pivot)
            self._logk = np.log(self.k / self._pivot)

        def __call__(self):
            super().__call__()  # sets self.power
            self.power = self.power * jnp.exp(self.running / 2. * self._logk ** 2)  # an output of the parent
            self.slope = self.tilt + self.running * self._logk                       # a new output
            return self.power

        def tree_flatten(self):
            children, aux = super().tree_flatten()
            return children + [self.slope], aux

        @classmethod
        def tree_unflatten(cls, aux, children):
            template = super().tree_unflatten(aux, children[:-1])
            template.slope = children[-1]
            return template


    running_likelihood = Observable(Tracer(template=RunningTemplate(), namespace='LRG'), data, error, k=k)
    running_graph = build(running_likelihood)
    print(running_graph({'running': 0.1}))
    print(running_likelihood.theory.template.slope)


.. code-block:: text

    -14.60668423397435
    [-1.16094379 -1.09162907 -1.05108256 -1.02231436 -1.         -0.98176784
     -0.96635278 -0.95299964 -0.94122133 -0.93068528]

.. _developer-calculator-parameters:

Parameters
==========

:class:`~desilike.parameter.Parameter` is the named leaf of every pipeline, with a prior. Its arguments:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Argument
     - Meaning
   * - ``name``
     - The name, possibly with a namespace (``'LRG.b1'``).
   * - ``value``
     - The default value, the center of the prior if not given (and the prior is proper).
   * - ``prior``
     - The prior: ``dict(dist='norm', loc=0., scale=1.)``, ``dict(limits=[0., 4.])`` (uniform). Flat and improper if not given.
   * - ``ref``
     - The reference distribution, where samplers and profilers start; the prior if not given.
   * - ``latex``
     - The LaTeX label, without ``$``.
   * - ``fixed``
     - Whether the parameter is fixed; ``True`` by default when neither prior nor ref is given.
   * - ``derived``
     - ``False`` (the default: an input), ``True`` (an output, written by the calculator holding it), ``'marg'`` / ``'best'``
       (solved analytically, marginalised or profiled; the model must be linear in it), an expression of the names in ``depends``
       (``'b1A / amplitude**0.5'``), or the calculator computing it (``derived=self`` in that calculator's constructor).
   * - ``depends``
     - The nodes an expression reads: ``{'b1A': b1A, 'template': template}`` (an expression may read a calculator's outputs,
       ``'template.sigma8'``).
   * - ``namespace``
     - The namespace, prepended to the name (``Parameter('b1', namespace='LRG')`` is ``'LRG.b1'``).
   * - ``shape``
     - The shape of an array-valued parameter, ``()`` for a number.
   * - ``fd``
     - The finite differences through calculators evaluated outside JAX: ``dict(eps=1e-3, acc=4)``, the step and the accuracy order.
       The step is the standard deviation of ``ref`` if not given.

A computed parameter is written by a calculator, which sets its value in ``__call__`` (``param.value = ...``). Its value is returned
with ``return_derived=True``, and saved in the chains. A calculator exports a quantity it computes (a normalisation, sigma8) with a
parameter ``derived=True``:

.. code-block:: python

    class NormalizedTemplate(Template):
        """Template with its rms power over k, an output parameter."""

        def __init__(self, k=None, pivot=0.1):
            super().__init__(k=k, pivot=pivot)
            self.rms = Parameter('rms', value=0., derived=True, latex=r'P_\mathrm{rms}')

        def __call__(self):
            super().__call__()
            self.rms.value = jnp.sqrt(jnp.mean(self.power ** 2))
            return self.power


    normalized_graph = build(Observable(Tracer(template=NormalizedTemplate(), namespace='LRG'), data, error, k=k))
    logpdf, derived = normalized_graph(return_derived=True)
    print(derived['rms'])

.. code-block:: text

    1.9683544721203932

A calculator computes a parameter of another calculator, to sample a combination instead (reparameterising), by declaring itself its
writer (``derived=self``) in its constructor. It has no output:

.. code-block:: python

    class PhysicalBias(Calculator):
        """Computes a tracer's b1 from b1A = b1 * amplitude**0.5, which is sampled instead."""

        def __init__(self, template, b1, namespace=None):
            self.template = template
            self.b1A = Parameter('b1A', value=2., prior=dict(limits=[0.5, 6.]), latex=r'b_1 A^{1/2}', namespace=namespace)
            self.b1 = b1.update(derived=self)  # this calculator computes b1

        def __call__(self):
            self.b1.value = self.b1A / jnp.sqrt(self.template.amplitude)

        def tree_flatten(self):
            return [], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            return object.__new__(cls)


    physical_template = Template()
    physical_tracer = Tracer(template=physical_template, namespace='ELG')
    physical_likelihood = Observable(physical_tracer, data, error, k=k)
    PhysicalBias(physical_template, physical_tracer.b1, namespace='ELG')
    physical_graph = build(physical_likelihood)
    print(explain(physical_graph))

.. code-block:: text

    Observable: 4 calculators, snap on
    sampled (4):
        amplitude, tilt, ELG.b1A, ELG.shot
    computed (1):
        ELG.b1: by PhysicalBias
    calculators, in the order they run:
        Template
        PhysicalBias
        Tracer
        Observable

The calculator writing ``b1`` is a dependency of ``b1``, and thereby of the tracer holding it, which runs after it. The same is written
without a calculator, as an expression (``physical_tracer.b1.update(derived='b1A / amplitude**0.5', depends=...)``), or with
:func:`~desilike.base.reparameterize`: see :ref:`user-reparameterising`. Values chosen at fit time, which the model does not declare, are
given to the build instead (``build(root, derived={name: function})``, see :ref:`user-getting-started`).


.. _developer-calculator-external:

Calculators evaluated outside JAX
=================================

A calculator whose ``__call__`` JAX cannot trace (it calls CAMB or CLASS, uses numpy on its parameters, ``float()``, writes into arrays)
sets the class attribute ``_is_external = True``. It is then evaluated outside JAX.

* Its ``__call__`` runs on concrete values, with any code.
* In a traced graph (``jax.jit``, ``jax.grad``, ``jax.vmap``), it runs through ``jax.pure_callback``, once per point of a ``vmap``, and
  its derivatives are taken by finite differences, with the step and accuracy order of each parameter (``Parameter(fd=dict(eps=...,
  acc=...))``). Give a step: the default, the standard deviation of ``ref``, is often too large for precise derivatives.
* It is handed the values of its parameters, and the outputs of its dependencies and of the calculators it reads through them
  (``self.tracer.template.power``), which the build records when it runs the calculator. Reading the outputs of a calculator that is not
  upstream of it (one held under a private name, say) raises at build, as that calculator may run after it.
* Its outputs follow the same contract as any other's: numbers and arrays (numpy arrays included).

A JAX calculator may read an external one, and an external calculator a JAX one. Here, a growth rate computed with numpy, read by a
Kaiser tracer:

.. code-block:: python

    class Growth(Calculator):
        """Growth rate f = Omega_m**0.55, computed with numpy."""
        _is_external = True

        def __init__(self):
            self.omega_m = Parameter('omega_m', value=0.3, prior=dict(limits=[0.1, 0.5]), fd=dict(eps=1e-3, acc=4), latex=r'\Omega_m')

        def __call__(self):
            # Concrete values: numpy, float(), any library.
            self.f = np.float64(float(self.omega_m.value) ** 0.55)

        def tree_flatten(self):
            return [self.f], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            growth = object.__new__(cls)
            growth.f, = children
            return growth


    class KaiserTracer(Tracer):
        """Monopole of the Kaiser model, (b1**2 + 2 / 3 b1 f + f**2 / 5) power + shot."""

        def __init__(self, growth, k=None, template=None, namespace=None):
            super().__init__(k=k, template=template, namespace=namespace)
            self.growth = growth

        def __post_init__(self, growth, k=None, template=None, namespace=None):
            super().__post_init__(k=k, template=template, namespace=namespace)

        def __call__(self):
            f = self.growth.f
            self.power = (self.b1 ** 2 + 2. / 3. * self.b1 * f + f ** 2 / 5.) * self.template.power + self.shot
            return self.power


    kaiser_likelihood = Observable(KaiserTracer(growth=Growth(), namespace='LRG'), data, error, k=k)
    kaiser_graph = build(kaiser_likelihood)
    print(jax.jit(kaiser_graph)({'omega_m': 0.31}))
    print(jax.grad(kaiser_graph)({'omega_m': 0.31, 'LRG.b1': 2.}))  # omega_m by finite differences, b1 exactly
    print(explain(kaiser_graph))

.. code-block:: text

    -36.38481967045669
    {'LRG.b1': Array(-535.50095923, dtype=float64, weak_type=True), 'omega_m': Array(-177.00504479, dtype=float64)}
    Observable: 4 calculators, snap on
    sampled (5):
        amplitude, tilt, omega_m, LRG.b1, LRG.shot
    calculators, in the order they run:
        Template
        Growth, outside JAX
        KaiserTracer
        Observable
    derivatives by finite differences (the parameters reach a calculator outside JAX):
        omega_m

An external calculator reading a JAX calculator through its dependency, the template through the tracer:

.. code-block:: python

    class EffectiveBias(Calculator):
        """The tracer's effective bias, sqrt(power / template power), computed with numpy."""
        _is_external = True

        def __init__(self, tracer):
            self.tracer = tracer

        def __call__(self):
            ratio = np.asarray(self.tracer.power) / np.asarray(self.tracer.template.power)
            self.bias = np.sqrt(np.mean(ratio))
            return self.bias

        def tree_flatten(self):
            return [self.bias], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            effective = object.__new__(cls)
            effective.bias, = children
            return effective


    effective_graph = build(EffectiveBias(Tracer(k=k, namespace='LRG')))
    print(effective_graph({'LRG.b1': 1.5}), jax.jit(effective_graph)({'LRG.b1': 1.5}))


.. code-block:: text

    1.5 1.5

.. _developer-calculator-snap:

Running calculators together: snap
==================================

A pipeline of several tracers has several calculators of one class, which do the same computation on different numbers. In traced graphs,
they can run as one ``jax.vmap`` of a single ``__call__`` (a snap group), which cuts the trace and compile times of the pipeline. A
class opts in with two methods modelled on the pytree protocol.

* ``snap_flatten(self)`` returns ``(children, aux)``. The **children** are the numbers and arrays ``__call__`` reads that may differ
  between the members of a group: they are stacked, and batched with the parameters. The **aux** is what ``__call__`` reads that must be
  the same.
* ``snap_unflatten(self, children)`` sets one member's children on the instance.
* ``snap_flatten`` returns ``None`` by default, and the calculators then run one by one.

Returning a pair states that ``__call__`` reads only the calculator's parameters, its dependencies' outputs and its instance data. As with
``tree_flatten``, the class is responsible for what it returns: instance data in neither is taken from the first member of the group.

The aux of two calculators compare as JAX compares the aux of two pytrees, the same object or ``==``, except for arrays, which compare by
their shapes and values. So a helper object in the aux is equal to another only if its class defines ``==`` (and a hash) on what defines
it, and a function is equal to itself only.

The members of a group also have outputs and parameters of the same shapes, and their dependencies are either shared or of one class,
with outputs of the same shapes and the same ``tree_flatten`` aux (what a member reads of a dependency is its pytree). Members fixing
different parameters run apart, as ``fixed`` may select another code path.

Here, tracers with a damping of the power, a helper object which defines ``==``, and a number density, which may differ between them:

.. code-block:: python

    class Damping:
        """A damping kernel of (k sigma)**2, Lorentzian or Gaussian, equal to any other of the same form."""

        def __init__(self, form):
            self.form = form

        def __call__(self, x2):
            return 1. / (1. + x2) if self.form == 'lorentzian' else jnp.exp(-x2)

        def __eq__(self, other):
            return type(other) is type(self) and other.form == self.form

        def __hash__(self):
            return hash((type(self), self.form))

        def __repr__(self):
            return f'Damping({self.form!r})'


    class DampedTracer(Tracer):
        """Damped tracer, b1**2 power D(k sigma) + shot / (1e4 nbar)."""

        def __init__(self, k=None, template=None, nbar=1e-4, damping='lorentzian', namespace=None):
            super().__init__(k=k, template=template, namespace=namespace)
            self.sigma = Parameter('sigma', value=2., prior=dict(limits=[0., 10.]), namespace=namespace)

        def __post_init__(self, k=None, template=None, nbar=1e-4, damping='lorentzian', namespace=None):
            super().__post_init__(k=k, template=template, namespace=namespace)
            self._nbar = float(nbar)
            self._damping = Damping(damping)

        def __call__(self):
            damping = self._damping((self.k * self.sigma) ** 2)
            self.power = self.b1 ** 2 * self.template.power * damping + self.shot / (1e4 * self._nbar)
            return self.power

        def snap_flatten(self):
            return (self._nbar,), (self._damping,)

        def snap_unflatten(self, children):
            self._nbar, = children


    snap_template = Template()
    samples = [('LRG', 5e-4, 'lorentzian'), ('ELG', 1e-3, 'lorentzian'), ('QSO', 2e-5, 'lorentzian'), ('BGS', 5e-3, 'gaussian')]
    snap_likelihood = SumLikelihood([Observable(DampedTracer(template=snap_template, nbar=nbar, damping=damping, namespace=name), data, error, k=k)
                                     for name, nbar, damping in samples])
    snap_graph = build(snap_likelihood)
    print(explain(snap_graph))

.. code-block:: text

    SumLikelihood: 10 calculators, snap on
    sampled (14):
        amplitude, tilt, LRG.b1, LRG.shot, LRG.sigma, ELG.b1, ELG.shot, ELG.sigma, QSO.b1, QSO.shot, QSO.sigma, BGS.b1,
        BGS.shot, BGS.sigma
    calculators, in the order they run:
        Template
        3 x DampedTracer, as one vmapped call (snap)
        3 x Observable
        DampedTracer
        Observable
        SumLikelihood
    snap apart, calculators of one kind run in several calls (why a call could not join the first):
        DampedTracer: 4 in 2 calls (3 + 1)
            DampedTracer members have different snap_flatten aux data, at aux[0]: Damping('lorentzian') != Damping('gaussian')

The LRG, ELG and QSO tracers run as one call, and ``explain`` says why the BGS tracer does not join them. Without ``Damping.__eq__``, the
dampings of two tracers, two distinct objects, would differ, and every tracer would run on its own. The snapped graph gives the same
values as the graph run one by one (``override(graph, snap=False)``), with fewer operations to trace and compile:

.. code-block:: python

    snap_params = {'LRG.b1': 2.1, 'ELG.b1': 2., 'QSO.b1': 1.9, 'BGS.b1': 2.}
    print(jax.jit(snap_graph)(snap_params))
    with override(snap_graph, snap=False):
        print(jax.jit(snap_graph)(snap_params))

.. code-block:: text

    -219.38530260740066
    -219.38530260740063

A function in the aux is equal to itself only. Give the members the same function object, or make it once per set of the values it closes
over, with ``functools.cache``:

.. code-block:: python

    import functools


    @functools.cache
    def get_damping_function(form):
        """Return the damping kernel of *form*, the same function for the same form."""
        if form == 'lorentzian':
            return lambda x2: 1. / (1. + x2)
        return lambda x2: jnp.exp(-x2)


    assert get_damping_function('gaussian') is get_damping_function('gaussian')

Calculators deployed from emulators snap through their emulator (see the next section).


.. _developer-calculator-emulators:

Emulated calculators
====================

:func:`desilike.emulators.Emulator` trains an emulator of a calculator over a box of its parameters, and its ``to_calculator()`` is a
calculator to put in the tree in place of the original. The emulator rests on the pytree.

* It learns the children of ``tree_flatten``, the numbers and arrays of the outputs.
* It stores the aux, pickled, in the emulator's file.
* The deployed calculator is ``tree_unflatten`` of the aux and the predicted children, with no setup. So the aux carries what the
  calculators reading it need of the setup (the grid of the outputs).

.. code-block:: python

    from desilike.base import replace
    from desilike.emulators import Emulator, Space

    emulated_template = Template()
    emulated_likelihood = Observable(Tracer(template=emulated_template, namespace='LRG'), data, error, k=k)
    emulator = Emulator(emulated_template, Space(bounds={'amplitude': (0.5, 2.), 'tilt': (-2., 0.)}), engine='chebyshev', budget=5).train()
    replace(emulated_likelihood, emulated_template, emulator.to_calculator())
    emulated_graph = build(emulated_likelihood)
    point = {'amplitude': 1., 'tilt': -1.1, 'LRG.b1': 2.1, 'LRG.shot': 0.}
    print(emulated_graph(point), graph(point))

.. code-block:: text

    -33.10087854021926 -33.7008303495271

The tracer reads its ``k`` from the deployed template, which has it from the aux. The parameters of a deployed calculator start at the
center of the box it was trained over (here ``amplitude = 1.25``), so the point is given in full. A calculator chooses the emulator class it is emulated
with in its ``get_emulator_cls``. An emulator class may add methods to the deployed calculator (``emulator_namespace``), which are made
once per set of the values they read, with ``functools.cache``, so that the deployments reading the same values snap together. The
deployed calculators of one class trained over one box run as one snap group: the trained arrays are the children of their snap.


.. _developer-calculator-galaxy-clustering:

A galaxy-clustering example
===========================

The following puts the patterns above together on desilike's
:class:`~desilike.theories.galaxy_clustering.ShapeFitSpectrum2Template`, after the calculators of desi-clustering
(``full_shape/extra_calc.py``). It needs cosmoprimo, for the fiducial cosmology of the template.

* ``WiggleTemplate`` adds a parameter by extending ``propose_params``, and changes an output of its parent.
* ``KaiserPoles`` is a simplified :class:`~desilike.theories.galaxy_clustering.KaiserTracerSpectrum2Poles`. It sizes its template from
  ``__init__``, holds a helper object (a multipole projector) in its snap aux, and puts its grid and multipoles in its ``tree_flatten`` aux.
* ``TemplateBAO`` exports quantities computed from its template's outputs, the BAO dilations.

.. code-block:: python

    from desilike.parameter import VariableCollection
    from desilike.theories.galaxy_clustering import ShapeFitSpectrum2Template
    from desilike.theories.galaxy_clustering.bao import ProjectToPoles


    class WiggleTemplate(ShapeFitSpectrum2Template):
        """ShapeFit template with the amplitude dw of the BAO wiggles free, P_nw + dw (P - P_nw)."""

        @classmethod
        def propose_params(cls, apmode='qparqper'):
            dw = Parameter('dw', value=1., prior=dict(limits=[0., 3.]), ref=dict(dist='norm', loc=1., scale=0.1), fd=dict(eps=0.05),
                           latex=r'\delta_\mathrm{w}')
            return super().propose_params(apmode=apmode) + VariableCollection([dw])

        def __call__(self):
            super().__call__()
            self.pk_dd = self.pknow_dd + self.dw * (self.pk_dd - self.pknow_dd)  # an output of the parent
            return self.pk_dd


    class KaiserPoles(Calculator):
        """Kaiser power spectrum multipoles, (b1 + f mu**2)**2 P(k), with the template's AP distortion, plus sn0 / nbar in the monopole."""

        def __init__(self, k=None, ells=(0, 2, 4), template=None, nbar=1e-4, namespace=None):
            self.b1 = Parameter('b1', value=1.5, prior=dict(limits=[0., 4.]), ref=dict(limits=[1., 2.]), latex='b_1', namespace=namespace)
            self.sn0 = Parameter('sn0', value=0., prior=dict(dist='norm', loc=0., scale=1.), latex='s_{n,0}', namespace=namespace)
            if template is None:
                template = ShapeFitSpectrum2Template(z=0.8)
            self.template = template
            self.template.update(k=np.geomspace(1e-3, 1., 300))  # the grid the template is evaluated on

        def __post_init__(self, k=None, ells=(0, 2, 4), template=None, nbar=1e-4, namespace=None):
            self.k = np.linspace(0.01, 0.2, 39) if k is None else np.asarray(k, dtype='f8')
            self.ells = tuple(ells)
            self._to_poles = ProjectToPoles(mu=8, ells=self.ells)  # equal to any other with as many mu onto the same ells
            self._nbar = float(nbar)

        def __call__(self):
            jac, kap, muap = self.template.ap_k_mu(self.k[:, None], self._to_poles.mu)
            pk = jac * jnp.exp(jnp.interp(jnp.log(kap), jnp.log(self.template.k), jnp.log(self.template.pk_dd)))
            monopole = jnp.array([ell == 0 for ell in self.ells], dtype='f8')[:, None]
            self.poles = self._to_poles((self.b1 + self.template.f * muap ** 2) ** 2 * pk) + monopole * self.sn0 / self._nbar
            return self.poles

        def snap_flatten(self):
            return (self._nbar,), (self.k, self._to_poles)

        def snap_unflatten(self, children):
            self._nbar, = children

        def tree_flatten(self):
            return [self.poles], {'k': self.k, 'ells': self.ells}

        @classmethod
        def tree_unflatten(cls, aux, children):
            theory = object.__new__(cls)
            theory.poles, = children
            theory.k, theory.ells = aux['k'], aux['ells']
            return theory


    class TemplateBAO(Calculator):
        """The BAO dilations of a template, qiso = qpar**(1/3) qper**(2/3) and qap = qpar / qper."""

        def __init__(self, template):
            self.template = template

        def __call__(self):
            qpar, qper = self.template.qpar, self.template.qper
            self.qiso = qpar ** (1. / 3.) * qper ** (2. / 3.)
            self.qap = qpar / qper
            return jnp.stack([self.qiso, self.qap])

        def tree_flatten(self):
            return [self.qiso, self.qap], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            bao = object.__new__(cls)
            bao.qiso, bao.qap = children
            return bao


    class PolesObservable(GaussianLikelihood):
        """Gaussian likelihood of power spectrum multipoles, with 5% errors."""

        def __init__(self, theory, data):
            self.theory = theory
            self.flatdata = jnp.ravel(jnp.asarray(data))
            self.precision = jnp.diag(1. / (0.05 * jnp.abs(self.flatdata) + 1.) ** 2)

        def __call__(self):
            self.flattheory = jnp.ravel(self.theory.poles)
            return super().__call__()


    class BAOObservable(GaussianLikelihood):
        """Gaussian likelihood of the BAO dilations."""

        def __init__(self, theory, data, error):
            self.theory = theory
            self.flatdata = jnp.asarray(data)
            self.precision = jnp.diag(1. / jnp.asarray(error) ** 2)

        def __call__(self):
            self.flattheory = jnp.stack([self.theory.qiso, self.theory.qap])
            return super().__call__()


    wiggle_template = WiggleTemplate(z=0.8)
    poles_likelihoods = []
    for name, nbar in [('LRG', 5e-4), ('ELG', 1e-3)]:
        theory = KaiserPoles(template=wiggle_template, nbar=nbar, namespace=name)
        poles = build(theory)({f'{name}.b1': 2.})  # synthetic data, at b1 = 2
        poles_likelihoods.append(PolesObservable(theory, poles))
    bao_likelihood = BAOObservable(TemplateBAO(wiggle_template), data=[1.01, 0.99], error=[0.01, 0.02])
    clustering_graph = build(SumLikelihood(poles_likelihoods + [bao_likelihood]))
    print(explain(clustering_graph))
    clustering_params = {'LRG.b1': 2.05, 'ELG.b1': 1.95, 'dw': 1.05, 'qpar': 1.002}
    print(jax.jit(clustering_graph)(clustering_params))
    print(jax.grad(clustering_graph)(clustering_params))

.. code-block:: text

    SumLikelihood: 8 calculators, snap on
    sampled (9):
        df, dm, dw, qpar, qper, LRG.b1, LRG.sn0, ELG.b1, ELG.sn0
    fixed (2):
        dn = 0, dA = 1
    calculators, in the order they run:
        WiggleTemplate
        2 x KaiserPoles, as one vmapped call (snap)
        2 x PolesObservable
        TemplateBAO
        BAOObservable
        SumLikelihood
    -54.506245608663775
    {'ELG.b1': Array(704.63499485, dtype=float64, weak_type=True), 'LRG.b1': Array(-741.06751211, dtype=float64, weak_type=True), 'dw': Array(-3.46392599, dtype=float64, weak_type=True), 'qpar': Array(-17647.45777821, dtype=float64)}

The two tracers share the template and run as one snap group; the template, the BAO theory and the likelihoods run on their own.


Checklist
=========

When writing a calculator, check the following.

* Every :class:`~desilike.parameter.Parameter` and every calculator read is a **public attribute** set in ``__init__``, which also calls
  the ``update(...)`` of the dependencies it configures.
* ``__post_init__`` accepts the constructor's arguments, creates no node, calls no ``update()``, and derives from the raw inputs again at
  each run.
* ``__call__`` runs in JAX, or the class sets ``_is_external = True`` (and its parameters a finite-difference step, ``fd=dict(eps=...)``).
* ``__call__`` assigns no attribute set before it but an output, and changes nothing of the setup in place.
* ``tree_flatten`` returns every output another calculator reads, as numbers and arrays in the children, and the static data in the aux
  (the grid of the outputs, for an emulator), which compares with ``==`` and pickles. It reads only the attributes ``tree_unflatten``
  sets.
* ``tree_unflatten`` makes the instance with ``object.__new__(cls)``, runs no constructor, and assigns the outputs without computing from
  them.
* A subclass calls its parent's ``__init__``, ``__post_init__`` and ``__call__``, and extends its parent's pytree with its new outputs.
* A class whose calculators may run together returns ``snap_flatten``, with the numbers that may differ in the children, and helper
  objects in the aux that define ``==`` and a hash.
* ``explain(build(root))`` says what the build made of it, and a test runs the calculator in a graph, under ``jax.jit`` and
  ``jax.grad``.
