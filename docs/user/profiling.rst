.. _user-profiling:

Profiling
=========

In addition to Bayesian :ref:`sampling algorithms <user-sampling>`, ``desilike`` supports profiling the likelihood and/or posterior. Profiling means fixing some parameters while optimizing all the others to maximize the likelihood or posterior. Specifically, let's say we fix a parameter (or set of parameters) :math:`\theta_0` and optimize over all remaining parameters :math:`\{\theta_1, \dots, \theta_n\}`. We define the profile likelihood :math:`\mathcal{L}_\mathrm{p}` of the full likelihood :math:`\mathcal{L}` as:

.. math::

  \mathcal{L}_\mathrm{p} (\theta_0) = \sup_{\theta_1, \dots, \theta_n} \mathcal{L} (\theta_0, \dots, \theta_n)

The profile posterior :math:`\mathcal{P}_\mathrm{p}` is defined analogously. Although profiling is most closely associated with Frequentist statistics, it has several practical applications:

- If no parameters are fixed, profiling yields the maximum likelihood or maximum a posteriori (MAP) estimate.
- Profile likelihoods are the basis of Frequentist confidence intervals. The confidence interval for a parameter :math:`\theta_i` is the range where :math:`\log \mathcal{L}_\mathrm{p} (\theta_i) > \log \mathcal{L}_\mathrm{max} - \delta`, where :math:`\mathcal{L}_\mathrm{max}` is the maximum of the likelihood and :math:`\delta > 0` is a threshold on the drop from the maximum. The same construction applies to the profile posterior, with :math:`\mathcal{P}` in place of :math:`\mathcal{L}`.
- Profiling the posterior can be used to characterize prior volume effects. If strong prior volume effects are present, the profile posterior will differ markedly from the marginal posterior.

Quickstart
----------

In this example, we profile a simple two-dimensional Gaussian likelihood with mean :math:`(a, b) = (0.4, 0.6)` and standard deviation 0.1 in each parameter. We first specify the fixed parameter combinations at which we want to optimize. Here, we find the maximum a posteriori (MAP) point, then add one-dimensional grids in :math:`a` and :math:`b`, and finally a two-dimensional grid in both. :meth:`~desilike.profiling.Profiler.run` does the main computation, optimizing all fixed points in parallel where possible. It returns a :class:`~desilike.statistics.samples.Samples` object, from which we can extract intervals and the best-fit point. Since we create the profiler with ``posterior=True``, it optimizes the posterior, so these are the profile posterior intervals and the MAP estimate. With ``posterior=False``, we would instead obtain the profile likelihood intervals and the maximum likelihood estimate. We use ``delta=0.5``, i.e., :math:`\delta = 0.5`: the interval contains all values whose profile log posterior (log likelihood, if ``posterior=False``) lies within 0.5 of its maximum. This corresponds to the :math:`1 \sigma` interval for a one-dimensional Gaussian. Finally, we create a triangle plot of the profile posterior.

.. code-block:: python

  import numpy as np

  from desilike import profiling
  from desilike.likelihoods import BaseGaussianLikelihood
  from desilike.statistics.plotting import triangle_profile

  class Likelihood(BaseGaussianLikelihood):

      def calculate(self, **kwargs):
          self.flattheory = np.array(
              [kwargs[name] for name in self.varied_params.names()])
          super().calculate()

  likelihood = Likelihood(np.array([0.4, 0.6]), covariance=np.eye(2) * 0.01)
  likelihood.init.params = dict(
      a=dict(prior=dict(dist='uniform', limits=[0, 1])),
      b=dict(prior=dict(dist='uniform', limits=[0, 1])))

  profiler = profiling.Profiler(likelihood, posterior=True)
  profiler.add_optimize_all()
  profiler.add_manual_grid(dict(a=np.linspace(0, 1, 5)))
  profiler.add_manual_grid(dict(b=np.linspace(0, 1, 5)))
  profiler.add_manual_grid(dict(a=np.linspace(0, 1, 5), b=np.linspace(0, 1, 4)))
  samples = profiler.run()

  print("Confidence Intervals")
  for param in likelihood.varied_params.names():
      bounds = samples.interval(param, delta=0.5)
      for x_min, x_max in bounds:
          print(f"{param}: [{x_min:.3f}, {x_max:.3f}]")

  triangle_profile(samples, filepath='triangle.png')

This prints the :math:`1 \sigma` intervals, which match the analytic result (the MAP estimate :math:`\pm 0.1`), and produces the expected profile posterior plot. The dots in the plot are the computed points and the solid lines are their cubic-spline interpolation.

.. code-block:: text

  Confidence Intervals
  a: [0.300, 0.500]
  b: [0.500, 0.700]

.. image:: triangle_profile.png
  :width: 70 %
  :align: center

Initialization
--------------

Optimizing the likelihood or posterior can be computationally expensive. Therefore, ``desilike`` only optimizes at a limited set of fixed parameter combinations and then interpolates between them using cubic splines. We must first specify those combinations, i.e., the values of :math:`\theta_0` at which we want to optimize. We typically use the following two methods:

- :meth:`~desilike.profiling.Profiler.add_optimize_all`: No parameter is fixed, i.e., we find the global optimum of the likelihood/posterior. This adds a single optimization.
- :meth:`~desilike.profiling.Profiler.add_manual_grid`: Fix parameter combinations, i.e., specify the values of :math:`\theta_0` at which we want to find :math:`\mathcal{L}_\mathrm{p} (\theta_0)`. For example, to find :math:`\mathcal{L}_\mathrm{p} (a)` for :math:`a = 1, 2, 3, 4`, we can use ``add_manual_grid(dict(a=[1, 2, 3, 4]))``. If multiple parameters are specified, :meth:`~desilike.profiling.Profiler.add_manual_grid` expands them into a grid, i.e., ``add_manual_grid(dict(a=[1, 2, 3, 4], b=[0, 1]))`` gives 8 combinations of :math:`a` and :math:`b` to optimize at.

Optimization
------------

Once we have specified the parameter combinations at which to optimize, we can run the main optimization routine, :meth:`~desilike.profiling.Profiler.run`. The profiler runs for up to ``max_iter`` iterations. Each iteration consists of ``n_per_iter`` independent optimizations at the fixed parameter combinations, carried out in parallel. The optimization stops early if no likelihood/posterior value improves by more than ``tol`` between iterations.

The optimization can use a variety of commonly used algorithms, whose interfaces are provided in :mod:`~desilike.profiling.optimize`. These include Dual Annealing, BOBYQA, MINUIT2, and optimizers from the ``scipy`` and ``optax`` libraries. Each call to :meth:`~desilike.profiling.Profiler.run` uses a single optimization algorithm, but we can call it several times with different algorithms on the same problem. In the following, we first run dual annealing to find the approximate locations of the global optima, and then refine them with a local optimization.

.. code-block:: python

  from desilike.profiling.optimize import dual_annealing, scipy_minimize

  profiler.run(optimize=dual_annealing,
      optimize_kwargs=dict(no_local_search=True))
  profiler.run(optimize=scipy_minimize, warm_start=True)

With ``warm_start=True``, the starting points of the non-fixed parameters are not drawn at random from the entire parameter space, but only from within the bounding box of the global optima found so far.

Results accumulate over calls to :meth:`~desilike.profiling.Profiler.run`: for each fixed parameter combination, the profiler keeps the best likelihood/posterior value found so far. Repeated calls can therefore only improve the results, and ``warm_start=True`` uses the optima accumulated from all previous calls.

Analysis
--------

The main output of :meth:`~desilike.profiling.Profiler.run` is a set of samples, one for each parameter combination at which an optimization was performed. These are also stored in ``profiler.samples``, which holds the accumulated results of all calls to ``run()`` so far.

.. code-block:: python

  profiler.run()
  print(profiler.samples.tabulate())

.. code-block:: text

  ┌──────┬──────────┬────────────────┬─────────────────┐
  │    a │        b │ optimized      │   log_posterior │
  ├──────┼──────────┼────────────────┼─────────────────┤
  │ 0    │ 0        │ (False, False) │   -26           │
  ├──────┼──────────┼────────────────┼─────────────────┤
  │ 0    │ 0.6      │ (False, True)  │    -8           │
  ├──────┼──────────┼────────────────┼─────────────────┤
  │ 0    │ 0.333333 │ (False, False) │   -11.5556      │
  ├──────┼──────────┼────────────────┼─────────────────┤
  │ 0    │ 0.666667 │ (False, False) │    -8.22222     │
  ├──────┼──────────┼────────────────┼─────────────────┤
  (Rest of the table omitted for brevity.)

Whether the posterior or the likelihood was optimized is set once, with ``posterior=True`` or ``posterior=False`` when creating the :class:`~desilike.profiling.Profiler`, and recorded in ``samples.meta['objective']``. Methods such as :meth:`~desilike.statistics.samples.Samples.interval` and :meth:`~desilike.statistics.samples.Samples.profile_interpolator` read it from there, so it does not need to be passed again. Note that the profile posterior and the profile likelihood require separate runs. For a non-trivial prior, the optimal parameter combinations differ, so one cannot be obtained from the other.

The ``optimized`` column indicates, for each sample, which parameters were optimized (``True``) rather than fixed (``False``), in the same order as the parameter columns. In the second row above, for example, :math:`a` is fixed at 0 while :math:`b` was optimized, giving :math:`b = 0.6`. The values for a single parameter can be accessed as follows.

.. code-block:: python

  print(profiler.samples['optimized']['a'])  # True where 'a' was optimized.

The raw results can be extended to arbitrary parameter values using cubic interpolation. For example, we can obtain an interpolator of the profile posterior over :math:`a` as follows. We compare it to the true profile, which we can compute here by evaluating the likelihood on a slice at the optimal :math:`b`. (This works because :math:`a` and :math:`b` are uncorrelated in this example. In general, the profile is not simply a slice through the optimum.)

.. code-block:: python

  import matplotlib.pyplot as plt

  log_p = profiler.samples.profile_interpolator('a')
  a = np.linspace(0, 1, 1000)
  plt.plot(a, np.exp(log_p(a)), label='Interpolation')
  b = 0.6  # optimal b
  plt.plot(a, [np.exp(likelihood(a=a_i, b=b)) for a_i in a], label='Truth',
           ls='--')
  plt.xlabel(r"$a$")
  plt.ylabel(r"Profile Posterior $\mathcal{P}$")
  plt.legend(loc='best')

.. image:: profile.png
  :width: 70 %
  :align: center

Similarly, :meth:`~desilike.statistics.samples.Samples.interval` returns the intervals where :math:`\log \mathcal{L}_\mathrm{p} > \log \mathcal{L}_\mathrm{max} - \delta` for a profile likelihood, or :math:`\log \mathcal{P}_\mathrm{p} > \log \mathcal{P}_\mathrm{max} - \delta` for a profile posterior, depending on which was optimized. Here, ``delta`` is a positive number, the drop from the maximum (e.g., 0.5 for a :math:`1 \sigma` interval of a one-dimensional Gaussian, as in the quickstart). A list of intervals is returned, since the region above the threshold need not be connected.
