.. _user-getting-started:


Getting started
===============

In this page we describe **desilike**'s basics with a practical example.
Further examples can be found in the provided `notebooks <https://github.com/cosmodesi/desilike/blob/main/nb>`_.

**desilike** provides a framework to specify DESI likelihoods and connect them to
profilers, samplers, and external codes.

Pipeline basics
---------------

**desilike** builds pipelines of *calculators*: Python objects whose ``__init__`` declares their parameters and the calculators
they depend on, and whose ``__call__`` runs the computation. :func:`~desilike.graph.build` traces the tree of calculators from its
root, sets each one up in dependency order, and returns a :class:`~desilike.graph.CompiledGraph`, a function of the parameters:

.. code-block:: python

  from desilike import build

  graph = build(likelihood)        # trace and set up the tree of calculators
  graph()                          # evaluate at the parameters' current values
  graph(b1=1.5)                    # ... with b1 = 1.5, the others at their values
  graph({'b1': 1.5, 'sn0': 0.})    # ... or with a dict, the form JAX transforms take

The build does not evaluate the graph. It runs every ``__call__`` once on abstract values (:func:`jax.eval_shape`) to learn the shapes
of the outputs, so a calculator holds no outputs until the graph is called. Running it also tells a cosmology calculator what its consumers
read: ``cosmo.get('background.comoving_transverse_distance', z=0.51)`` in a ``__call__`` needs no prior registration. The build collects
every read of what was not asked yet, registers it and runs the pass again, so a calculator declares nothing; this holds for the redshifts
snap batches too, since the pass runs each calculator on its own. Outside a graph, a read of a cosmology built on its own
(``build(cosmo)(); cosmo.get(...)``) is computed on demand, at the parameters of the last call. Only a cosmology no calculator reads (one
emulated, or evaluated on its own) is asked beforehand, with ``cosmo.add_requirements``.

``graph.params`` (a :class:`~desilike.parameter.VariableCollection`) holds the parameters of the graph. To see what the build
decided (which parameters are sampled, fixed, solved or computed, and how the calculators run), print ``explain(graph)``
(:func:`~desilike.graph.explain`). :ref:`user-changing` describes how to change a pipeline once built, and
:ref:`developer-calculator` how to write a calculator of your own.


JAX transforms and derived parameters
-------------------------------------

The graph is a plain callable compatible with all JAX transforms.

**JIT compilation**:

.. code-block:: python

  import jax
  import jax.numpy as jnp

  params = {param.name: param.value for param in graph.params.select(input=True)}
  logL = jax.jit(graph)(params)

The first call traces and compiles the graph; subsequent calls with the same
parameter shapes hit the compiled kernel directly.

**Gradient**:

.. code-block:: python

  grad = jax.grad(graph)(params)   # dict of partial derivatives

For parameters that feed only JAX calculators the gradient is exact (automatic differentiation).
For parameters that feed a calculator evaluated outside JAX (``_is_external = True``, e.g. CAMB), the gradient
uses finite differences; their step size and accuracy order are set per parameter with ``Parameter(fd=dict(eps=..., acc=...))``.

**Vectorised map (vmap)**:

.. code-block:: python

  size = 200
  batch = {name: jnp.full(size, value) for name, value in params.items()}
  batch['b1'] = jnp.linspace(1., 3., size)
  logL_batch = jax.vmap(graph)(batch)   # shape (size,)

Every parameter in the batch dict must have a leading axis of the same size;
scalar parameters must be broadcast to ``jnp.full(size, value)`` first.

**Derived parameters**:

Some parameters are declared as derived (``derived=True``) and written by
``__call__`` rather than read as inputs (e.g. :math:`\sigma_8` computed by a cosmology calculator).
To retrieve their values alongside the return value, pass ``return_derived=True``:

.. code-block:: python

  logL, derived = graph(params, return_derived=True)
  # derived: dict mapping derived parameter name → value

Under ``jax.jit`` or ``jax.vmap``, pass ``return_derived`` as a closed-over
constant (not a traced kwarg):

.. code-block:: python

  logL, derived = jax.jit(lambda params: graph(params, return_derived=True))(params)

Values chosen at fit time, which the model does not declare, are given to the build: ``derived={name: function}``.
Each function, called with no argument, reads the calculators it closes over after the root has run, at the point
evaluated, and its value is the derived parameter ``name`` of the graph (in ``derived`` above, in a sampler's chains):

.. code-block:: python

  graph = build(posterior, derived={'DM_over_rd': lambda: cosmo.get('background.comoving_transverse_distance', z=0.51)
                                                           / cosmo.get('thermodynamics.rs_drag')})

What a function asks a provider for (``cosmo.get``) is registered by the build, as a calculator's reads are. Over a
:class:`~desilike.posterior.Posterior` the functions run in its likelihood's graph, at the solved values of the
parameters it solves analytically.


Clustering likelihood
---------------------

We now build a complete galaxy-clustering likelihood step by step.

Template
~~~~~~~~

First choose a power-spectrum template, i.e. how the linear matter power
spectrum is parameterized.  Several options are available:

- :class:`~desilike.theories.galaxy_clustering.ShapeFitSpectrum2Template`:
  ShapeFit parameterization (:math:`q_\parallel`, :math:`q_\perp`, :math:`df`, :math:`dm`).
- :class:`~desilike.theories.galaxy_clustering.BAOSpectrum2Template`:
  BAO-specific parameterization with a fiducial cosmology.
- :class:`~desilike.theories.galaxy_clustering.DirectSpectrum2Template`:
  Direct base cosmological parameters.

.. code-block:: python

  from desilike.theories.galaxy_clustering import ShapeFitSpectrum2Template

  template = ShapeFitSpectrum2Template(z=0.8)  # effective redshift

.. note::

  ``help(calculator)`` for any calculator provides useful information,
  in particular the constructor arguments.

  Any calculator, profiler, sampler, etc. can be installed with :class:`~desilike.install.Installer`.

Theory
~~~~~~

Next, specify the theory model.  The most notable options are:

- Kaiser model: :class:`~desilike.theories.galaxy_clustering.KaiserTracerSpectrum2Poles`
  or :class:`~desilike.theories.galaxy_clustering.KaiserTracerCorrelation2Poles`
- `velocileptors <https://github.com/sfschen/velocileptors>`_ (LPT_RSD):
  :class:`~desilike.theories.galaxy_clustering.LPTVelocileptorsTracerSpectrum2Poles`
  or :class:`~desilike.theories.galaxy_clustering.LPTVelocileptorsTracerCorrelation2Poles`
- `pybird <https://github.com/pierrexyz/pybird>`_:
  :class:`~desilike.theories.galaxy_clustering.PyBirdTracerSpectrum2Poles`
  or :class:`~desilike.theories.galaxy_clustering.PyBirdTracerCorrelation2Poles`
- `FOLPS-D <https://github.com/cosmodesi/FolpsD>`_:
  :class:`~desilike.theories.galaxy_clustering.FOLPSTracerSpectrum2Poles`
  or :class:`~desilike.theories.galaxy_clustering.FOLPSTracerCorrelation2Poles`
- Empirical BAO model:
  :class:`~desilike.theories.galaxy_clustering.DampedBAOWigglesTracerSpectrum2Poles`
  or :class:`~desilike.theories.galaxy_clustering.ResummedBAOWigglesTracerSpectrum2Poles`
- Primordial non-Gaussianity:
  :class:`~desilike.theories.galaxy_clustering.PNGTracerSpectrum2Poles`

See :mod:`~desilike.theories.galaxy_clustering.full_shape` for all full-shape
models and :mod:`~desilike.theories.galaxy_clustering.bao` for all BAO models.

.. code-block:: python

  import numpy as np
  from desilike.theories.galaxy_clustering import KaiserTracerSpectrum2Poles

  k = np.linspace(0.01, 0.2, 39)
  ells = (0, 2)
  # Or LPTVelocileptorsTracerSpectrum2Poles, PyBirdTracerSpectrum2Poles, etc.
  theory = KaiserTracerSpectrum2Poles(k=k, ells=ells, template=template)

Any constructor argument can be changed later with ``theory.update(...)``, which runs the constructor again: see :ref:`user-changing`.

Observable
~~~~~~~~~~

Wrap the theory in an observable that compares it to data:

- Power spectrum multipoles: :class:`~desilike.observables.galaxy_clustering.Spectrum2PolesObservable`
- Correlation function multipoles: :class:`~desilike.observables.galaxy_clustering.Correlation2PolesObservable`

The data, window and covariance are typically ``lsstypes`` objects read from disk, from which the wavenumbers and multipoles are
taken. Here, mock data from the theory itself, and a diagonal covariance:

.. code-block:: python

  from desilike.observables.galaxy_clustering import Spectrum2PolesObservable

  mock = build(theory)(b1=1.2)                # the theory at b1 = 1.2, shape (len(ells), len(k))
  error = 0.02 * np.abs(mock).ravel() + 10.
  observable = Spectrum2PolesObservable(data=np.ravel(mock), covariance=np.diag(error**2), theory=theory, k=k, ells=ells)

An eager call (outside ``jax.jit``) leaves the tree at the point it evaluated: the parameters at the values passed (here
``b1 = 1.2``, which is now its value), and the outputs on the calculators (``theory.poles``).

Likelihood
~~~~~~~~~~

Now define the likelihood.  The covariance can be provided to the observable (as above),
or to the likelihood:

.. code-block:: python

  from desilike.likelihoods import ObservablesGaussianLikelihood

  likelihood = ObservablesGaussianLikelihood(observables=[observable])

To sum independent likelihoods, e.g. those of two redshift bins:

.. code-block:: python

  from desilike import SumLikelihood

  def make_likelihood(z):
      theory = KaiserTracerSpectrum2Poles(k=k, ells=ells, template=ShapeFitSpectrum2Template(z=z))
      observable = Spectrum2PolesObservable(data=np.ravel(mock), covariance=np.diag(error**2), theory=theory, k=k, ells=ells)
      return ObservablesGaussianLikelihood(observables=[observable])

  combined = SumLikelihood([make_likelihood(0.5), make_likelihood(0.8)])

Two such likelihoods each declare their own ``b1``, ``qpar``, ...: give the parameters of each bin their own names (e.g. with the
``namespace`` of a :class:`~desilike.parameter.Parameter`), or make same-named parameters one with
:func:`~desilike.calculator.share_params`.


Build and evaluate
~~~~~~~~~~~~~~~~~~

Build the graph and call it:

.. code-block:: python

  graph = build(likelihood)
  graph(b1=1.2)                   # the log-likelihood
  theory.poles                    # after an eager call, the outputs are on the calculators


Parameters
----------

All parameters in the pipeline are accessible through ``graph.params``, or with :func:`~desilike.graph.get_params`:

.. code-block:: python

  from desilike import get_params

  graph.params                           # all parameters
  graph.params.select(varied=True)       # only varied parameters
  graph.params.select(basename='q*')     # glob-filter on basename
  params = get_params(likelihood)        # the same, before building

Parameters are :class:`~desilike.parameter.Parameter` objects; their main attributes are:

- ``basename``, ``name``: short and fully-qualified name
- ``value``: default value
- ``prior``: prior distribution
- ``ref``: reference distribution (used for initial samples)
- ``fd``: finite-difference step and accuracy, where finite differences are needed
- ``fixed``: whether the parameter is fixed
- ``latex``: LaTeX string

They can be updated as:

.. code-block:: python

  # Tighten the prior on df
  params['df'].update(prior={'dist': 'norm', 'loc': 1., 'scale': 2.})
  # Fix dm = 0
  params['dm'].update(value=0., fixed=True)

Parameters entering the theory linearly can be solved analytically (useful for linear nuisance parameters):

.. code-block:: python

  # 'marg': Gaussian marginalization; 'best': set at best-fit (= Jeffreys prior)
  params['sn0'].update(derived='marg')

Or computed from others, with an expression reading the parameters given in ``depends``:

.. code-block:: python

  from desilike import Parameter

  qiso = Parameter('qiso', value=1., prior={'limits': [0.9, 1.1]}, latex=r'q_\mathrm{iso}')
  qap = Parameter('qap', value=1., prior={'limits': [0.9, 1.1]}, latex=r'q_\mathrm{ap}')
  params['qpar'].update(derived='qiso * qap**(2. / 3.)', depends={'qiso': qiso, 'qap': qap})
  params['qper'].update(derived='qiso * qap**(-1. / 3.)', depends={'qiso': qiso, 'qap': qap})

To set several parameters at once from several others with a function, see :func:`~desilike.calculator.reparameterize`; to change
only the coordinates a sampler moves in (scales, edges of flat priors), not the model, see :ref:`user-reparameterising`.
These changes are lasting: a graph built before refuses to run, and is built again. For changes during one fit only
(values, priors, which parameters are fixed), see :func:`~desilike.context.override` in :ref:`user-changing`.


Posterior
~~~~~~~~~

To run a Bayesian analysis, combine the likelihood with the priors of its parameters
in a :class:`~desilike.posterior.Posterior`:

.. code-block:: python

  from desilike import Posterior

  posterior = build(Posterior(likelihood))
  posterior()   # log-posterior = log-likelihood + log-prior, the solved parameters (sn0) marginalized

The prior is evaluated first; if the log-prior is :math:`-\infty` (any
parameter outside its support), the likelihood is skipped.  The scalar
log-posterior is the return value; ``loglikelihood``, ``logprior``, and
``logposterior`` are also available as derived parameters, with the values of the solved parameters:

.. code-block:: python

  logP, derived = posterior(return_derived=True)
  print(derived['loglikelihood'], derived['logprior'], derived['sn0'])

**Custom prior with extra conditions**

Subclass :class:`~desilike.calculator.Prior` to add conditions beyond the per-parameter distributions. Declare each condition as
a :class:`~desilike.parameter.Constraint` and set its value in ``__call__``: 0 where the condition holds, positive by how much it is
violated. How a violation enters the posterior (``-inf``, or a soft penalty for profilers) is a setting of the fit, not of the prior
(``override(graph, constraints='soft')``):

.. code-block:: python

  import jax.numpy as jnp
  from desilike import Prior, Constraint

  class QisoPrior(Prior):
      """qiso < 1.05, on top of the individual parameter priors."""

      def __init__(self, *args, **kwargs):
          super().__init__(*args, **kwargs)
          self.qiso_below = Constraint('qiso_below', scale=0.01)

      def __call__(self):
          self.logpdf = super().__call__()
          self.qiso_below.value = jnp.maximum(self.params['qiso'].value - 1.05, 0.)
          return self.logpdf

  posterior = build(Posterior(likelihood, prior=QisoPrior(get_params(likelihood))))


Emulators
---------

For slower theory models, such as :class:`~desilike.theories.galaxy_clustering.LPTVelocileptorsTracerSpectrum2Poles`,
the perturbation-theory (PT) calculator can be emulated, over a box of its parameters, with
:func:`~desilike.emulators.Emulator`, and the trained emulator dropped into the tree in its place:

.. code-block:: python

  from desilike.emulators import Emulator, Space
  from desilike.base import replace

  pt = likelihood.observables[0].theory.pt
  emulator = Emulator(pt, Space(bounds={'qiso': (0.9, 1.1), 'qap': (0.9, 1.1), 'df': (0.8, 1.2)}), budget=3)
  emulator.train()
  replace(likelihood, pt, emulator.to_calculator())
  graph = build(likelihood)   # now runs much faster!

  # Emulator can be saved and deployed from the file
  from cosmoprimo.emulators.tools import Emulator as BaseEmulator
  emulator.write('emulator.h5')
  emulated_pt = BaseEmulator.read('emulator.h5').to_calculator(calculator=pt)


Derivatives
-----------

:func:`~desilike.differentiation.differentiate` builds an arbitrary-order partial derivative
of a graph, mixing exact JAX forward-mode AD (for JAX-native nodes) with
direct finite-difference stencils (for non-JAX nodes) at linear cost in the
derivative order:

.. code-block:: python

  from desilike import differentiate

  # First derivative w.r.t. b1
  grad_fn = differentiate(graph, {'b1': 1})
  derivative = grad_fn()                 # evaluate at default param values
  derivative = grad_fn({'b1': 1.5})      # evaluate at a specific point

  # Second derivative w.r.t. qiso
  d2_fn = differentiate(graph, {'qiso': 2})

  # Mixed partial ∂²/(∂b1 ∂qap)
  cross_fn = differentiate(graph, {'b1': 1, 'qap': 1})

  # Retrieve derived parameters simultaneously
  derivative, derived = differentiate(graph, {'b1': 1})(return_derived=True)

The returned callable accepts the same ``params`` dict and ``**kwargs`` as
``graph``, and is compatible with ``jax.jit``. For parameters evaluated by finite differences, ``fd=dict(eps=..., acc=...)`` overrides
the step and accuracy order of the parameters' own ``fd``. :func:`~desilike.differentiation.jacfwd` and :func:`~desilike.differentiation.hessian` give all first
and second derivatives at once.


Parallel map
------------

:func:`~desilike.distributed.pmap` is a distributed ``vmap``: it maps a function over
the leading batch axis of its inputs, distributing the work across MPI ranks and/or
local JAX devices.

.. code-block:: python

  from desilike import pmap

  size = 1000
  batch = {param.name: jnp.full(size, param.value) for param in graph.params.select(input=True)}
  batch['b1'] = jnp.linspace(0.5, 3., size)

  logL_batch = pmap(graph)(batch)          # shape (size,), distributed across ranks/devices

Three backends are available via the ``backend`` keyword:

- ``'jax'``: shard across local JAX devices only.
- ``'mpi'``: split across MPI ranks; each rank uses a single device.
- ``'mpi_and_jax'`` *(default)*: MPI outer split + JAX inner sharding.

On a single-device, single-rank machine all three reduce to ``jax.vmap``.

``pmap`` wraps any callable, not just graphs:

.. code-block:: python

  grad_batch = pmap(jax.grad(graph))(batch)   # batch of gradients


Profilers
---------

In-place profiling without an external code.  Available kernels:

- `iminuit <https://github.com/scikit-hep/iminuit>`_: :class:`~desilike.profilers.Minuit`
- `pybobyqa <https://github.com/numericalalgorithmsgroup/pybobyqa>`_: :class:`~desilike.profilers.BOBYQA`
- `scipy.optimize.minimize <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html>`_: :class:`~desilike.profilers.Scipy`
- `optax <https://github.com/google-deepmind/optax>`_ (JAX gradient-based): :class:`~desilike.profilers.Optax`

.. code-block:: python

  from desilike import override
  from desilike.profilers import Profiler, Minuit

  posterior = build(Posterior(likelihood))
  # sn0 profiled: the best fit, rather than the maximum of the posterior with sn0 marginalized
  with override(posterior, solved={'sn0': 'best'}):
      profiler = Profiler(posterior, kernel=Minuit(), output_fn='profiles.h5')

  profiler.maximize(niterations=5)
  profiler.interval(params=['b1'])

  if profiler.mpicomm.rank == 0:
      print(profiler.profiles.to_stats(tablefmt='pretty'))
      # profiles saved in output_fn; reload with:
      # from desilike.samples import Profiles
      # profiles = Profiles.read('profiles.h5')

See :class:`~desilike.samples.profiles.Profiles` for this data class.
A profiler constructed inside :func:`~desilike.context.override` keeps its settings (here, sn0 profiled); the same goes for other
fit settings (some parameters fixed, other priors): see :ref:`user-changing`.


Samplers
--------

In-place sampling.  Pass a kernel to :func:`~desilike.samplers.Sampler`; see :ref:`user-samplers` for the list.

.. code-block:: python

  from desilike.samplers import Sampler, Emcee

  sampler = Sampler(posterior, kernel=Emcee(nwalkers=32), output_dir='chains/')

  chain = sampler.run(gelman_rubin=1.05, max_steps=10000)  # until Gelman-Rubin < 1.05, burn-in removed

  if sampler.mpicomm.rank == 0:  # samples only available on rank 0
      print(chain.to_stats(tablefmt='pretty'))
      # chains saved in output_dir can be reloaded; see MCSamples.read()

See :class:`~desilike.samples.chain.MCSamples` for this data class.


MPI
---
Just add the top of your script:

.. code-block:: python

  import desilike
  desilike.distributed.initialize()

All costly operations (profiling, sampling) are MPI-parallelized.
To run across multiple processes:

.. code-block:: bash

  mpiexec -np 8 yourscript.py

On Slurm clusters, use ``srun -n`` instead of ``mpiexec -np``.
