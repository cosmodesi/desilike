.. _user-changing:

Changing a pipeline
===================

A pipeline is a tree of calculators and the parameters they declare. :func:`~desilike.graph.build` turns it into a graph, a function of
the varied parameters that JAX can ``jit``, differentiate and ``vmap``. There are four ways to change a pipeline, which differ in what they
change and for how long:

.. list-table::
  :header-rows: 1
  :widths: 30 30 40

  * - To change
    - Use
    - The graph built before
  * - values, priors, references, which parameters are fixed, how the solved ones are solved, constraints, snap: for one fit
    - ``with override(graph, ...):``
    - follows it inside the ``with`` block, and is back as it was after; no new build
  * - a parameter's declaration, for good
    - ``param.update(...)``
    - refuses to run: build again
  * - a calculator's configuration (its constructor arguments)
    - ``calculator.update(...)``
    - refuses to run: build again
  * - the tree: one calculator for another, one parameter for several, a second tree
    - :func:`~desilike.calculator.replace`, :func:`~desilike.calculator.share_params`, :func:`~desilike.calculator.copy`
    - refuses to run (``replace``, ``share_params``), or is left alone (``copy``): build again

:func:`~desilike.graph.explain` says what a build decided: which parameters are sampled, fixed, solved or computed, who computes each,
and how the calculators run.

The model of the examples
-------------------------

A power-law template, a biased tracer of it with a shot noise solved analytically, and a Gaussian likelihood:

.. code-block:: python

  import numpy as np
  import jax
  import jax.numpy as jnp

  from desilike import Parameter, Posterior, build, get_params, override, explain
  from desilike.base import Calculator, GaussianLikelihood, SumLikelihood, replace, share_params, copy


  class Template(Calculator):
      """Linear power spectrum: amplitude * (k / pivot)**tilt."""

      def __init__(self, k, pivot=0.1):
          # every parameter and calculator the template depends on is created here
          self.amplitude = Parameter('amplitude', value=1.)  # no prior: fixed
          self.tilt = Parameter('tilt', value=-1., prior=dict(limits=[-3., 1.]))

      def __post_init__(self, k, pivot=0.1):
          # the rest of the setup, at the build
          self.k = np.asarray(k)
          self._pivot = pivot

      def __call__(self):
          self.power = self.amplitude * (self.k / self._pivot) ** self.tilt

      def tree_flatten(self):
          return [self.power], None

      @classmethod
      def tree_unflatten(cls, aux, children):
          template = object.__new__(cls)
          template.power = children[0]
          return template


  class Tracer(Calculator):
      """Biased tracer of a template: b1**2 * template.power + shot, shot solved analytically."""

      def __init__(self, template, namespace=None):
          self.template = template
          self.b1 = Parameter('b1', value=2., prior=dict(limits=[0.5, 4.]), namespace=namespace)
          self.shot = Parameter('shot', value=0., derived='marg', prior=dict(dist='norm', loc=0., scale=1.), namespace=namespace)

      def __call__(self):
          self.power = self.b1 ** 2 * self.template.power + self.shot

      def tree_flatten(self):
          return [self.power], None

      @classmethod
      def tree_unflatten(cls, aux, children):
          tracer = object.__new__(cls)
          tracer.power = children[0]
          return tracer


  class Observable(GaussianLikelihood):
      """Gaussian likelihood of a tracer's power, with independent errors."""

      def __init__(self, theory, data, error):
          self.theory = theory
          self.flatdata = jnp.asarray(data)
          self.precision = jnp.diag(1. / jnp.asarray(error) ** 2)

      def __call__(self):
          self.flattheory = self.theory.power
          return super().__call__()


  k = np.linspace(0.02, 0.2, 10)
  error = 0.2 * (k / 0.1) ** -1.
  data = 4. * (k / 0.1) ** -1. + 0.3 + np.random.default_rng(42).normal(0., error)

  likelihood = Observable(Tracer(Template(k), namespace='LRG'), data, error)
  posterior = Posterior(likelihood)
  graph = build(posterior)
  print(graph({'LRG.b1': 2., 'tilt': -1.}))  # the log-posterior
  print(explain(graph))

.. code-block:: text

  -6.764514736430483
  Posterior over Observable: 3 calculators, snap on
  sampled (2):
      tilt, LRG.b1
  fixed (1):
      amplitude = 1
  solved (1):
      LRG.shot (marg)
  computed (3):
      logposterior: output of Posterior
      logprior: output of Posterior
      loglikelihood: output of Posterior
  calculators, in the order they run:
      Template
      Tracer
      Observable

For one fit: ``override``
-------------------------

:func:`~desilike.context.override` changes, inside a ``with`` block, the values, priors, references, which parameters are fixed, whether
the solved ones are marginalised (``'marg'``) or profiled (``'best'``), how constraints enter the posterior, and whether calculators run
snapped. The graph follows without a new build, and everything is restored on exit. A profiler or sampler constructed inside keeps these
settings when it runs afterwards:

.. code-block:: python

  from desilike.profilers import Profiler, Minuit

  with override(graph, value={'tilt': -1.}, fixed={'tilt': True}, prior={'LRG.b1': {'limits': [1., 3.]}}, solved={'LRG.shot': 'best'}):
      print(explain(graph))
      profiler = Profiler(graph, kernel=Minuit(), rng=42)
  best = profiler.maximize(niterations=2).choice(index='argmax', squeeze=True).best  # tilt fixed at -1, LRG.b1 in [1, 3], LRG.shot profiled
  print(best['LRG.b1'], best['LRG.shot'])

.. code-block:: text

  Posterior over Observable: 3 calculators, snap on
  sampled (1):
      LRG.b1
  fixed (2):
      amplitude = 1, tilt = -1
  solved (1):
      LRG.shot (best)
  computed (3):
      logposterior: output of Posterior
      logprior: output of Posterior
      loglikelihood: output of Posterior
  calculators, in the order they run:
      Template
      Tracer
      Observable
  2.0013034568310615 0.23424645333387145

A ``jax.jit(graph)`` traced outside is traced again inside: the active settings are part of its cache key.

``override`` cannot change the graph itself. Making a parameter solved or no longer solved, giving it an expression, or adding or removing
parameters needs a new build: see below.

A parameter, for good: ``param.update``
---------------------------------------

``param.update(...)`` changes the parameter's declaration: its prior, its reference distribution, whether it is fixed, and also
what ``override`` cannot change, such as sampling a parameter that was solved (``derived=False``), solving one (``derived='marg'``), or
computing it from others (``derived='...'``, with ``depends``). The graphs built over the parameter refuse to run from then on, rather
than answer from a tree that has changed underneath them:

.. code-block:: python

  params = get_params(graph)
  params['LRG.shot'].update(derived=False)  # sample the shot noise
  params['tilt'].update(prior=dict(dist='norm', loc=-1., scale=0.5))
  try:
      graph({'LRG.b1': 2., 'tilt': -1.})
  except RuntimeError as exc:
      print(exc)
  graph = build(posterior)
  print(graph({'LRG.b1': 2., 'tilt': -1., 'LRG.shot': 0.3}))

.. code-block:: text

  Posterior graph is no longer valid: LRG.shot was updated at example.py:2. Build it again, or build the other one on `copy(...)` of the tree to keep both.
  -4.529393482774926

The settings given by ``update`` belong to the parameter: they stay through a calculator's ``update``, and are carried over by
:func:`~desilike.calculator.copy`.

A calculator's configuration: ``calculator.update``
---------------------------------------------------

``calculator.update(...)`` runs its constructor again, with the arguments given merged into those it was constructed with. The
parameters it declares again keep their identity, and the settings given to them by ``param.update`` (here, the prior of tilt); the
others follow the new declaration. As with a parameter, the graphs built over the calculator refuse to run:

.. code-block:: python

  template = likelihood.theory.template
  template.update(pivot=0.05)
  try:
      graph({'LRG.b1': 2., 'tilt': -1., 'LRG.shot': 0.3})
  except RuntimeError as exc:
      print(exc)
  graph = build(posterior)
  print(template.tilt is params['tilt'], template.tilt.prior)
  print(graph({'LRG.b1': 2., 'tilt': -1., 'LRG.shot': 0.3}))  # a different model: the amplitude, fixed, is now at k = 0.05

.. code-block:: text

  Posterior graph is no longer valid: Template was reconfigured at example.py:2. Build it again, or build the other one on `copy(...)` of the tree to keep both.
  True ParameterPrior('norm', loc=-1.0, scale=0.5, shape=())
  -470.97226264218773

The tree: ``replace``, ``share_params``, ``copy``
-------------------------------------------------

These edit the tree itself, before a build:

- :func:`~desilike.calculator.replace` swaps a node (a calculator or a parameter) for another, wherever it appears in the tree: here, the
  second tracer reads the template of the first;
- :func:`~desilike.calculator.share_params` makes same-named parameters of different calculators one object, with one prior and one value:
  here, two templates built apart share their tilt;
- :func:`~desilike.calculator.copy` makes an independent copy of a tree, calculators and parameters, with the settings given to them.

.. code-block:: python

  data_elg = 1.5 * data
  elg = Observable(Tracer(Template(k), namespace='ELG'), data_elg, error)
  replace(elg, elg.theory.template, likelihood.theory.template)  # one template for both tracers
  graph = build(Posterior(SumLikelihood([likelihood, elg])))
  print(graph.params.names())

  lrg = Observable(Tracer(Template(k), namespace='LRG'), data, error)
  elg = Observable(Tracer(Template(k, pivot=0.2), namespace='ELG'), data_elg, error)
  share_params([lrg, elg], names=['tilt'])  # two templates, one tilt
  assert lrg.theory.template.tilt is elg.theory.template.tilt

A build sets up the calculators of the tree in place, so two graphs cannot share calculators: a second build over the same calculators
supersedes the first, which then refuses to run. To keep two graphs of one model, for instance one solving the shot noise and one sampling
it, build the second on a copy:

.. code-block:: python

  solving = Posterior(Observable(Tracer(Template(k), namespace='LRG'), data, error))
  sampling = copy(solving)
  get_params(sampling)['LRG.shot'].update(derived=False)
  graph_solving, graph_sampling = build(solving), build(sampling)
  print(graph_solving({'LRG.b1': 2., 'tilt': -1.}), graph_sampling({'LRG.b1': 2., 'tilt': -1., 'LRG.shot': 0.3}))

A graph built before over a calculator that ``replace`` or ``share_params`` changes refuses to run from then on, as after an
``update``, and says which calculator was edited, by what and where: build again after editing the tree. An edit that changes nothing,
and a ``copy``, leave it running.

What a build decided: ``explain``
---------------------------------

:func:`~desilike.graph.explain` reads a built graph and returns, as text, its parameters by kind (sampled, fixed with their values, solved with
their mode and in the groups solved apart, computed with what computes each and the prior evaluated at the computed value, constraints and
log-density terms), and its calculators in the order they run: those run together as one vmapped call (snap), and those evaluated outside
JAX, with the parameters then differentiated by finite differences. Calculators of one kind that snap but run in several calls are listed
with why each call could not join the first, typically where their aux data first differ (``aux['z']: 0.5 != 1.1``). Inside ``override`` it shows the overridden state, and it says when
the graph has been invalidated since its build. It builds and runs nothing.
