.. _user-reparameterising:

Reparameterising
================

There are two reasons to sample other parameters than those a pipeline declares, and one mechanism for each: change the model, or change
the coordinates the sampler moves in.

.. list-table::
  :header-rows: 1
  :widths: 24 38 38

  * -
    - The model: derived parameters
    - The sampler's coordinates: a conditioner
  * - What it changes
    - which parameters are sampled, and carry the prior
    - only the coordinates the kernel of a sampler or profiler moves in
  * - The posterior
    - a new one: the prior is on the new parameters
    - the same
  * - A profiler's best fit
    - that of the new posterior
    - the same
  * - Chains and profiles hold
    - the new parameters, sampled, and the old ones, derived
    - the parameters of the posterior
  * - It may read a calculator (``template.sigma8``)
    - yes
    - no: an invertible function of the sampled parameters only
  * - It is set
    - before the build (``param.update``, :func:`~desilike.calculator.reparameterize`)
    - for one sampler or profiler (``conditioner=``), on a posterior already built

If you would put a prior on the new parameter, or report it, change the model. If it only helps the kernel (parameters of very different
scales, correlations, edges of flat priors), use a conditioner.


Changing the model: derived parameters
--------------------------------------

A parameter computed from others is no longer sampled: its prior is dropped, and the prior is on the parameters it is computed from. For
one parameter, an expression reads the nodes given in ``depends``, parameters by value and calculators as themselves:

.. code-block:: python

  from desilike import Parameter, get_params

  params = get_params(theory)
  # a prior on b1 sigma8 rather than on b1
  b1s8 = Parameter('LRG1.b1s8', prior={'dist': 'norm', 'loc': 0.8, 'scale': 0.5}, latex=r'b_1 \sigma_8')
  params['LRG1.b1'].update(derived='b1s8 / template.sigma8', depends={'b1s8': b1s8, 'template': template})

For several parameters at once, computed from several others by one function, use :func:`~desilike.calculator.reparameterize`:

.. code-block:: python

  from desilike import reparameterize

  b1p = Parameter('LRG1.b1p', prior={'dist': 'norm', 'loc': 1.2, 'scale': 1.})
  b2p = Parameter('LRG1.b2p', prior={'dist': 'norm', 'loc': 0., 'scale': 5.})
  reparameterize([params['LRG1.b1'], params['LRG1.b2']], [b1p, b2p],
                 lambda b1p, b2p, template: (b1p / template.sigma8, b2p / template.sigma8**2), depends={'template': template})

A calculator may also compute parameters itself: it marks them with ``param.update(derived=self)`` in its constructor and sets their
values in ``__call__``. A prior given together with ``derived=`` (``update(derived=..., prior=...)``) is kept: the posterior evaluates it at the
computed value, on top of the priors of the sampled parameters.

These changes last: a graph built before refuses to run, so build it again (see :ref:`user-changing`).


Changing the sampler's coordinates: a conditioner
-------------------------------------------------

Every sampler and profiler takes a :class:`~desilike.conditioning.AffineConditioner`. Its kernel moves in coordinates :math:`z`, which an
affine map takes to :math:`y`, and bijections (the transforms) take to the parameters :math:`x` of the posterior:

.. code-block:: python

  from desilike.conditioning import AffineConditioner, Logit, Log, Reparameterization
  from desilike.samplers import Sampler, BlackjaxChEES
  from desilike.profilers import Profiler, Minuit

  # each parameter scaled by its reference's standard deviation; a logit for every parameter whose prior has two finite limits, a log
  # for those with one
  conditioner = AffineConditioner(rescale='diag', bounded='logit')
  sampler = Sampler(posterior, kernel=BlackjaxChEES(nwalkers=64), conditioner=conditioner)
  profiler = Profiler(posterior, kernel=Minuit(), conditioner=conditioner)

Without ``conditioner=``, the kernel moves in the parameters themselves (``AffineConditioner()``). The options are:

- ``rescale``: ``'diag'`` (or ``True``) scales each parameter by the diagonal of ``covariance``, or by its reference's standard deviation
  if no covariance is given. ``'full'`` whitens with the Cholesky factor of ``covariance``, for example a profile's or a chain's.
  With transforms, the scales are carried to :math:`y` through their Jacobian at the centre (each parameter's value).
- ``bounded='logit'``: adds a :class:`~desilike.conditioning.Logit` for every parameter whose prior has two finite limits, and a
  :class:`~desilike.conditioning.Log` for those with one, except the parameters already in ``transforms``.
- ``transforms``: the bijections, a parameter in one of them at most.

.. code-block:: python

  # some parameters only, or other limits than the prior's
  AffineConditioner(rescale='diag', transforms=[Logit('QSO1.vsmear'), Logit('n_s', limits=(0.8, 1.2))])
  # a prior with a low limit only: x = low + exp(y), the low limit being the prior's
  AffineConditioner(transforms=[Log('sigma_v', side='low')])

  # a joint bijection: (w0, wa) -> (w0, log(-w0 - wa)) takes the condition w0 + wa < 0 out of the kernel's way
  import jax.numpy as jnp

  def forward(y):   # unconstrained -> (w0, wa); arrays of shape (..., 2)
      return jnp.stack([y[..., 0], -y[..., 0] - jnp.exp(y[..., 1])], axis=-1)

  def inverse(x):   # (w0, wa) -> unconstrained
      return jnp.stack([x[..., 0], jnp.log(-x[..., 0] - x[..., 1])], axis=-1)

  # log|det dx / dy| = y[..., 1]; if not given, it is computed with jax.jacfwd
  AffineConditioner(transforms=[Reparameterization(['w0_fld', 'wa_fld'], forward=forward, inverse=inverse,
                                                   log_abs_det_jacobian=lambda y: y[..., 1])])

The posterior does not change, however the kernel moves:

- a sampler adds :math:`\log|\det \partial x / \partial z|` to the log-posterior, so its chains sample the same posterior, and are saved in
  the parameters :math:`x`;
- a profiler maximises the posterior in :math:`x` (no Jacobian), so the best fit is the same; its errors and covariance are mapped back
  to :math:`x` through the Jacobian at the best fit;
- the references and starting points are mapped to :math:`z` with the inverse, so the centre (each parameter's value) must be inside the
  limits of the transforms.

The conditioner acts on the parameters the posterior samples, that is after any change of the model: on ``LRG1.b1s8`` above, not on
``LRG1.b1``.

Gradient-based kernels (HMC, NUTS, ChEES, MCLMC, LAPS) are where the conditioner matters most. A flat prior is a wall for them: the
log-posterior falls to :math:`-\infty` at its edge, and a trajectory crossing it is a divergent transition, rejected. When the posterior
presses on an edge, many are, and the chain mixes slowly (it is not biased). ``bounded='logit'`` removes the wall: the edge is at infinity
in :math:`z`.
