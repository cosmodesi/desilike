"""BlackJAX HMC, NUTS, MCLMC, LAPS and ChEES-HMC kernels, and nested slice sampling."""

import logging
import os
import pickle
import time

import numpy as np
import jax
from jax import numpy as jnp

try:
    import blackjax
    BLACKJAX_INSTALLED = True
except ModuleNotFoundError:
    BLACKJAX_INSTALLED = False

from .base import Kernel, PopulationKernel


def make_steps_factory(step):
    """Return a JIT-compiled function that advances a BlackJAX state by N steps, at kernel parameters given as arguments.

    Parameters
    ----------
    step : callable
        The kernel step ``(rng_key, state, kernel_args) -> (state, info)``, with ``kernel_args`` a dictionary of arrays.

    Returns
    -------
    callable
        ``(state, rng_keys, kernel_args) -> (final_state, (all_states, last_info))``
    """

    # The kernel parameters (step size, inverse mass matrix, trajectory length) are arguments of the compiled program, not constants
    # of it. The program is then the same before and after adaptation and from one run to the next, so it is compiled once and found
    # again in JAX's persistent compilation cache.
    def make_steps(args):
        state, rng_keys, kernel_args = args

        def make_one_step(state, rng_key):
            state, info = step(rng_key, state, kernel_args)
            return state, (state, info)

        return jax.lax.scan(make_one_step, state, rng_keys)

    return jax.jit(make_steps)


def make_steps_vmap_factory(step):
    """Return a JIT-compiled function that advances a batch of BlackJAX states by N steps via vmap, all chains at the same kernel
    parameters, which are arguments of the compiled program (see :func:`make_steps_factory`).

    Parameters
    ----------
    step : callable
        The kernel step ``(rng_key, state, kernel_args) -> (state, info)``, with ``kernel_args`` a dictionary of arrays.

    Returns
    -------
    callable
        ``(batched_state, rng_keys, kernel_args) -> (final_states, (all_states, last_info))``
        where batched_state has a leading chain dimension and rng_keys has shape
        ``(nchains, n_steps, 2)``.
    """

    def scan_one_chain(state, rng_keys, kernel_args):

        def make_one_step(state, rng_key):
            state, info = step(rng_key, state, kernel_args)
            return state, (state, info)

        return jax.lax.scan(make_one_step, state, rng_keys)

    batched = jax.vmap(scan_one_chain, in_axes=(0, 0, None))

    @jax.jit
    def make_steps(args):
        states, rng_keys, kernel_args = args
        return batched(states, rng_keys, kernel_args)

    return make_steps


def _log_adaptation(logger, kernel_args):
    if 'step_size' in kernel_args:
        logger.info(f"step_size: {float(kernel_args['step_size']):.3g}")
    if 'inverse_mass_matrix' in kernel_args:
        inverse_mass_matrix = np.asarray(kernel_args['inverse_mass_matrix'])
        if inverse_mass_matrix.ndim == 2:
            eigenvalues = np.linalg.eigvalsh(inverse_mass_matrix)
            logger.info(f'inverse_mass_matrix eigenvalues: min {eigenvalues.min():.3g}, max {eigenvalues.max():.3g}, '
                        f'cond {eigenvalues.max() / eigenvalues.min():.3g}, det^{{1/n}} {eigenvalues.prod() ** (1. / len(eigenvalues)):.3g}')
        else:
            inverse_mass_matrix = inverse_mass_matrix.ravel()
            logger.info(f'inverse_mass_matrix: min {inverse_mass_matrix.min():.3g}, max {inverse_mass_matrix.max():.3g}, '
                        f'det^{{1/n}} {inverse_mass_matrix.prod() ** (1. / len(inverse_mass_matrix)):.3g}')


def _fused_logdensity(logdensity):
    """Return *logdensity* (a flat position to a scalar) with its gradient computed by one compiled ``jax.value_and_grad``, inside a
    compiled step as outside one. Only reverse mode is defined, which is all the BlackJAX kernels here differentiate the density with.

    Parameters
    ----------
    logdensity : callable
        The log-density of a flat position.

    Returns
    -------
    fused_logdensity : callable
        The same log-density, whose gradient comes with its value.
    """
    # BlackJAX takes the gradient of the density outside jax.jit in places (the chains' initial states, and ChEES's warmup, which
    # BlackjaxChEES.adapt runs eagerly). There JAX runs the forward and backward passes as two programs, and the forward pass's
    # intermediates of every chain stay on the device in between: 64 walkers of the DR2 P + B posterior run out of memory on an 80 GB
    # A100, where the compiled gradient of the same batch takes 20 GB. The custom_vjp below computes the value and the gradient in
    # the forward pass, and its backward pass scales the gradient that returned.
    value = jax.jit(logdensity)
    value_and_grad = jax.jit(jax.value_and_grad(logdensity))

    @jax.custom_vjp
    def fused_logdensity(position):
        return value(position)

    def forward(position):
        return value_and_grad(position)

    def backward(gradient, cotangent):
        return (cotangent * gradient,)

    fused_logdensity.defvjp(forward, backward)
    return fused_logdensity


class _BlackJAXKernel(Kernel):
    """Common base for BlackJAX gradient-based kernels."""

    logger = logging.getLogger('BlackJAXKernel')
    _kernel_type_name = None    # 'hmc', 'nuts', or 'mclmc'
    _adaptation_fn_name = None  # 'window_adaptation', 'mclmc_find_L_and_step_size'
    max_nparallel = None  # blackjax handles any number of chains via jax.vmap

    @classmethod
    def install(cls, installer):
        installer.pip('blackjax')

    def init(self, posterior, rng, **context):
        if not BLACKJAX_INSTALLED:
            raise ImportError("The 'blackjax' package is required but not installed.")
        self._rng = rng
        self._nsamples_parallel = context.get('nsamples_parallel', 1)

        posterior_logpdf, _ = posterior
        self._logposterior = _fused_logdensity(lambda flat: posterior_logpdf(flat[None])[0])

        kernel_type = getattr(blackjax, self._kernel_type_name)
        adaptation_fn = getattr(blackjax, self._adaptation_fn_name)

        self._kernel_cls = kernel_type
        self._adaptation_fn = adaptation_fn

        # This kernel, at the current parameters, serves its init. The steps take the parameters as arguments, so they are built once.
        self._kernel = kernel_type(self._logposterior, **self._step_args(), **self.fixed_kernel_args)

        def step(rng_key, state, kernel_args):
            # one step of the kernel at *kernel_args*, traced
            return self._kernel_cls(self._logposterior, **kernel_args, **self.fixed_kernel_args).step(rng_key, state)

        self._make_steps = make_steps_vmap_factory(step) if self._nsamples_parallel > 1 else make_steps_factory(step)
        self._state = None   # initialised lazily on first run / after adapt
        self._total_likelihood_evaluations = 0

    def _step_args(self):
        """The kernel parameters, as arrays of fixed dtype. They are arguments of the compiled steps, which their values do not retrace."""
        return {name: jnp.asarray(value, dtype=jnp.result_type(float)) for name, value in self.kernel_args.items()}

    def get_state(self):
        """Adapted metric, step size and chain state, for reuse by a resumed run.

        BlackJAX carries less hidden state than NumPyro: momentum is resampled every step and the
        RNG is passed per call, so the chain state is just ``(position, logdensity,
        logdensity_grad)``.  Persisting it alongside ``kernel_args`` is therefore complete --
        unlike the metric-only case, which leaves the sampler to restart cold and puts a
        discontinuity at the join.
        """
        if self._state is None:
            return None
        state = {key: np.asarray(value) for key, value in self.kernel_args.items()}
        # BlackJAX kernels do not keep `_ndim`; take it from the restored chain state instead.
        state['ndim'] = np.asarray(np.shape(np.asarray(self._state.position))[-1])
        state['nchains'] = np.asarray(self._nsamples_parallel)
        state['chain_state'] = jax.device_get(self._state)
        return state

    def set_state(self, state):
        """Restore a saved metric and chain state; returns True so warmup is skipped."""
        if 'chain_state' not in state or 'inverse_mass_matrix' not in state:
            return False
        ndim = int(np.shape(np.asarray(state['chain_state'].position))[-1])
        if 'ndim' in state and int(state['ndim']) != ndim:
            self.logger.warning(f"Saved kernel state is inconsistent ({int(state['ndim'])} vs {ndim} parameters); re-adapting.")
            return False
        if int(state.get('nchains', self._nsamples_parallel)) != self._nsamples_parallel:
            self.logger.warning(f"Saved kernel state is for {int(state['nchains'])} chains, this run has {self._nsamples_parallel}; re-adapting.")
            return False
        for key in list(self.kernel_args):
            if key in state:
                value = state[key]
                self.kernel_args[key] = float(value) if value.ndim == 0 else np.asarray(value)
        self._kernel = self._kernel_cls(self._logposterior, **self._step_args(), **self.fixed_kernel_args)
        self._state = jax.tree_util.tree_map(jnp.asarray, state['chain_state'])
        _log_adaptation(self.logger, self.kernel_args)
        return True

    def _init_state_single(self, initial_position):
        try:
            return self._kernel.init(initial_position)
        except TypeError:
            rng_key = jax.random.PRNGKey(int(self._rng.integers(2**32)))
            return self._kernel.init(initial_position, rng_key)

    def run(self, n_steps, state):
        position, _, _ = state
        rng_key = jax.random.PRNGKey(int(self._rng.integers(2**32)))
        # The chain state is initialised at the first run (or after adapt, which leaves it None) from the position handed in.
        if self._state is None:
            # With parallel chains, position is (nchains, ndim).
            self._state = jax.vmap(self._init_state_single)(position) if self._nsamples_parallel > 1 else self._init_state_single(position)
        current_state = self._state

        if self._nsamples_parallel > 1:
            # rng_keys: (nchains, n_steps, 2)
            rng_keys = jax.random.split(rng_key, self._nsamples_parallel * n_steps)
            rng_keys = rng_keys.reshape(self._nsamples_parallel, n_steps, -1)
            self._state, (all_states, last_info) = self._make_steps((current_state, rng_keys, self._step_args()))
            samples  = np.asarray(all_states.position).reshape(self._nsamples_parallel, n_steps, -1)
            log_post = np.asarray(all_states.logdensity).reshape(self._nsamples_parallel, n_steps)
        else:
            rng_keys = jax.random.split(rng_key, n_steps)
            self._state, (all_states, last_info) = self._make_steps((current_state, rng_keys, self._step_args()))
            samples  = np.asarray(all_states.position).reshape(n_steps, -1)
            log_post = np.asarray(all_states.logdensity).reshape(n_steps)

        if hasattr(last_info, 'num_integration_steps'):
            nsteps = np.asarray(last_info.num_integration_steps).ravel()
            self._total_likelihood_evaluations += int(nsteps.sum())
            self.logger.info(f'number of integration steps: mean {nsteps.mean():.1f}, max {int(nsteps.max())}')
        if hasattr(last_info, 'acceptance_rate'):
            acceptance_rate = np.asarray(last_info.acceptance_rate).ravel()
            self.logger.info(f'acceptance rate: mean {acceptance_rate.mean():.3f}')
        if self._total_likelihood_evaluations:
            self.logger.info(f'total likelihood evaluations(~): {self._total_likelihood_evaluations}')

        return samples, None, {'logposterior': log_post}


class BlackjaxHMC(_BlackJAXKernel):
    """Hamiltonian Monte Carlo (HMC) kernel via BlackJAX.

    .. rubric:: References
    - https://github.com/blackjax-devs/blackjax
    """

    logger = logging.getLogger('BlackjaxHMC')
    _kernel_type_name = 'hmc'
    _adaptation_fn_name = 'window_adaptation'

    def __init__(self, step_size=1e-3, inverse_mass_matrix=None,
                 num_integration_steps=60, **kwargs):
        """
        Parameters
        ----------
        step_size : float
        inverse_mass_matrix : array_like or None
        num_integration_steps : int
        **kwargs
            Extra fixed kwargs passed to ``blackjax.hmc``.
        """
        self.kernel_args = dict(step_size=step_size)
        self._imm_init = inverse_mass_matrix
        self.fixed_kernel_args = dict(num_integration_steps=num_integration_steps, **kwargs)

    def init(self, posterior, rng, **context):
        if self._imm_init is None:
            self.kernel_args['inverse_mass_matrix'] = np.ones(context['ndim'])
        else:
            self.kernel_args['inverse_mass_matrix'] = np.asarray(self._imm_init)
        super().init(posterior, rng, **context)

    def adapt(self, state, **kwargs):
        """Adapt step size and mass matrix via ``blackjax.window_adaptation``."""
        position, _, _ = state
        # Use first chain's position if batched.
        init_position = np.asarray(position)[0] if np.asarray(position).ndim > 1 else position
        steps = kwargs.pop('steps')
        rng_key = jax.random.PRNGKey(int(self._rng.integers(2**32)))
        single_state = self._init_state_single(init_position)
        (single_state, parameters), _ = self._adaptation_fn(
            self._kernel_cls, self._logposterior,
            **self.fixed_kernel_args, **kwargs).run(
            rng_key, single_state.position, num_steps=steps)
        self.kernel_args.update({name: value for name, value in parameters.items()
                                  if name not in self.fixed_kernel_args})
        self._kernel = self._kernel_cls(self._logposterior, **self._step_args(), **self.fixed_kernel_args)
        # Leave self._state = None so that the first run() call initialises it from the batched position.
        self._state = None if self._nsamples_parallel > 1 else single_state
        self.logger.info('Adaptation done.')
        _log_adaptation(self.logger, self.kernel_args)


class BlackjaxNUTS(_BlackJAXKernel):
    """No-U-Turn Sampler (NUTS) kernel via BlackJAX.

    .. rubric:: References
    - https://github.com/blackjax-devs/blackjax
    """

    logger = logging.getLogger('BlackjaxNUTS')
    _kernel_type_name = 'nuts'
    _adaptation_fn_name = 'window_adaptation'

    def __init__(self, step_size=1e-3, inverse_mass_matrix=None, **kwargs):
        """
        Parameters
        ----------
        step_size : float
        inverse_mass_matrix : array_like or None
        **kwargs
            Extra fixed kwargs passed to ``blackjax.nuts``.
        """
        self.kernel_args = dict(step_size=step_size)
        self._imm_init = inverse_mass_matrix
        self.fixed_kernel_args = dict(**kwargs)

    def init(self, posterior, rng, **context):
        if self._imm_init is None:
            self.kernel_args['inverse_mass_matrix'] = np.ones(context['ndim'])
        else:
            self.kernel_args['inverse_mass_matrix'] = np.asarray(self._imm_init)
        super().init(posterior, rng, **context)

    def adapt(self, state, **kwargs):
        """Adapt step size and mass matrix via ``blackjax.window_adaptation``."""
        position, _, _ = state
        # Use first chain's position if batched.
        init_position = np.asarray(position)[0] if np.asarray(position).ndim > 1 else position
        steps = kwargs.pop('steps')
        rng_key = jax.random.PRNGKey(int(self._rng.integers(2**32)))
        single_state = self._init_state_single(init_position)
        (single_state, parameters), _ = self._adaptation_fn(
            self._kernel_cls, self._logposterior,
            **self.fixed_kernel_args, **kwargs).run(
            rng_key, single_state.position, num_steps=steps)
        self.kernel_args.update({name: value for name, value in parameters.items()
                                  if name not in self.fixed_kernel_args})
        self._kernel = self._kernel_cls(self._logposterior, **self._step_args(), **self.fixed_kernel_args)
        self._state = None if self._nsamples_parallel > 1 else single_state
        self.logger.info('Adaptation done.')
        _log_adaptation(self.logger, self.kernel_args)


class BlackjaxMCLMC(_BlackJAXKernel):
    """Microcanonical Langevin Monte Carlo (MCLMC) kernel via BlackJAX.

    .. rubric:: References
    - https://blackjax-devs.github.io/sampling-book/algorithms/mclmc.html
    - https://arxiv.org/abs/2212.08549
    """

    logger = logging.getLogger('BlackjaxMCLMC')
    _kernel_type_name = 'mclmc'
    _adaptation_fn_name = 'mclmc_find_L_and_step_size'

    def __init__(self, L=1., step_size=0.1, **kwargs):
        self.kernel_args = dict(L=L, step_size=step_size)
        self.fixed_kernel_args = dict(**kwargs)
        self._mass_matrix = {}  # the adapted mass matrix, by the keyword of blackjax.mclmc taking it

    def _step_args(self):
        """The base's kernel parameters, with the adapted mass matrix, which is an argument of the compiled steps too."""
        return {**super()._step_args(), **{name: jnp.asarray(value, dtype=jnp.result_type(float)) for name, value in self._mass_matrix.items()}}

    def adapt(self, state, **kwargs):
        """Adapt ``L`` and ``step_size`` via ``blackjax.mclmc_find_L_and_step_size``."""
        import inspect
        import blackjax.mcmc.mclmc as mclmc_mod

        position, _, _ = state
        # Use first chain's position if batched.
        init_position = np.asarray(position)[0] if np.asarray(position).ndim > 1 else position
        steps = kwargs.pop('steps')

        single_state = self._init_state_single(init_position)
        rng_key = jax.random.PRNGKey(int(self._rng.integers(2**32)))

        mass_matrix_kwarg = (
            'inverse_mass_matrix'
            if 'inverse_mass_matrix' in inspect.signature(mclmc_mod.as_top_level_api).parameters
            else 'sqrt_diag_cov'
        )

        def mclmc_kernel_factory(mass_matrix):
            return mclmc_mod.build_kernel(
                self._logposterior,
                mass_matrix,
                mclmc_mod.isokinetic_mclachlan,
            )

        single_state, params, *_ = self._adaptation_fn(
            mclmc_kernel_factory, num_steps=steps,
            state=single_state, rng_key=rng_key, **kwargs)

        L, step_size = float(params.L), float(params.step_size)
        # A hard -inf boundary makes the energy error undefined, and `mclmc_find_L_and_step_size`
        # answers by driving L to zero -- blackjax then raises `ZeroDivisionError` from
        # `partially_refresh_momentum` (`exp(2 * step_size / L)`), or the chain comes back all
        # NaN. Reproduced on a plain Gaussian with box priors biting at 1.5 sigma: L = 0 exactly.
        # Fail here, where the cause is nameable, instead of deep inside the integrator.
        if not np.isfinite(L) or L <= 0. or not np.isfinite(step_size) or step_size <= 0.:
            raise ValueError(
                f'MCLMC adaptation returned L={L:.3g}, step_size={step_size:.3g}. This is what a hard -inf '
                'boundary in the posterior does to it -- the energy error is undefined at the '
                'wall and the tuner collapses. Restrict the priors so the sampled region has no '
                'cliff (e.g. to an emulator\'s trained box), or use a kernel that screens '
                'impossible points (emcee, pocoMC, nautilus) instead.')
        self.kernel_args.update(dict(L=L, step_size=step_size))
        adapted_mass_matrix = np.asarray(getattr(params, mass_matrix_kwarg))
        self._mass_matrix = {mass_matrix_kwarg: adapted_mass_matrix}
        self._kernel = self._kernel_cls(self._logposterior, **self._step_args(), **self.fixed_kernel_args)
        self._state = None if self._nsamples_parallel > 1 else single_state
        self.logger.info('Adaptation done.')
        self.logger.info(f"L: {self.kernel_args['L']:.3g}  step_size: {self.kernel_args['step_size']:.3g}")
        mass_matrix = adapted_mass_matrix.ravel()
        self.logger.info(f'mass_matrix ({mass_matrix_kwarg}): min {mass_matrix.min():.3g}, max {mass_matrix.max():.3g}, '
                         f'det^{{1/n}} {mass_matrix.prod() ** (1. / len(mass_matrix)):.3g}')


class BlackjaxLAPS(Kernel):
    """Late Adjusted Parallel Sampler (LAPS) via BlackJAX.

    An ensemble of ``nwalkers`` chains shares its adaptation: the ensemble moments set the
    trajectory length, the diagonal preconditioner and the step size at every step.  Warmup is
    the LAPS algorithm proper, in two phases:

    1. unadjusted MCLMC, with the step size driven by the energy-error variance and stopped early
       once the ensemble has converged (``r_end``);
    2. Metropolis-adjusted MCLMC, with the step size bisected to the target acceptance.

    Sampling then continues with adjusted MCLMC at the adapted, now fixed, parameters, one sample
    per walker per step, so each walker is an ordinary chain for the convergence checks.

    LAPS is gradient-based and needs a smooth target: a hard ``-inf`` wall stalls the phase-1
    energy-error estimate, as it does for :class:`BlackjaxMCLMC`.  It pays off with many chains --
    hundreds to thousands, on GPU -- and needs ``blackjax >= 1.6``.

    .. rubric:: References
    - https://github.com/blackjax-devs/blackjax (``blackjax.adaptation.laps``)
    """

    logger = logging.getLogger('BlackjaxLAPS')
    _sampler_cls = 'EnsembleSampler'

    def __init__(self, nwalkers=None, num_steps1=1000, num_steps2=3000, steps_per_sample=15,
                 acc_prob=None, integrator_coefficients=None, diagonal_preconditioning=True,
                 alpha=1.9, C=0.1, r_end=0.01, early_stop=True, save_frac=0.2, bias_type=3,
                 L_proposal_factor=1.25):
        """
        Parameters
        ----------
        nwalkers : int or None
            Number of chains.  ``None`` defers to ``max(128, 4 * ndim)``, rounded up to a multiple
            of the number of jax devices the chains are sharded over.
        num_steps1 : int
            Maximum number of unadjusted steps in phase 1 (fewer with ``early_stop``).
        num_steps2 : int
            Gradient-evaluation budget per chain of phase 2; the number of adjusted samples is
            ``num_steps2 // (gradient calls per integration step * steps_per_sample)``.
        steps_per_sample : int
            Integration steps per adjusted sample.
        acc_prob : float or None
            Target acceptance in phase 2.  ``None`` gives 0.7, or 0.9 above 200 dimensions.
        integrator_coefficients : list or None
            Isokinetic integrator coefficients.  ``None`` gives McLachlan, or Omelyan above 200
            dimensions.
        diagonal_preconditioning : bool
            Precondition phase 2 and sampling with the phase-1 ensemble variances.
        alpha, C, r_end, save_frac, bias_type : float, float, float, float, int
            Phase-1 tuning, as in ``blackjax.adaptation.laps.laps``: ``L = alpha sqrt(d) sigma``,
            ``C`` sets the energy-error target, ``r_end`` the early-stop threshold on the ensemble
            fluctuations over the last ``save_frac`` of the steps, ``bias_type`` which bias
            estimate the step size follows (3 = diagonal equipartition).
        early_stop : bool
            Stop phase 1 once the fluctuations fall below ``r_end``.
        L_proposal_factor : float
            Partial momentum refreshment of the adjusted kernel, in units of the trajectory length.
        """
        self.nwalkers = nwalkers
        self.num_steps1 = int(num_steps1)
        self.num_steps2 = int(num_steps2)
        self.steps_per_sample = int(steps_per_sample)
        self.acc_prob = acc_prob
        self.integrator_coefficients = integrator_coefficients
        self.diagonal_preconditioning = bool(diagonal_preconditioning)
        self.alpha, self.C, self.r_end = float(alpha), float(C), float(r_end)
        self.early_stop = bool(early_stop)
        self.save_frac = float(save_frac)
        self.bias_type = int(bias_type)
        self.L_proposal_factor = float(L_proposal_factor)

    @classmethod
    def install(cls, installer):
        installer.pip('blackjax>=1.6')

    def init(self, posterior, rng, **context):
        if not BLACKJAX_INSTALLED:
            raise ImportError("The 'blackjax' package is required but not installed.")
        try:
            from blackjax.adaptation import laps  # noqa: F401
        except ImportError as exc:
            raise ImportError(f'BlackjaxLAPS needs blackjax >= 1.6 (blackjax.adaptation.laps); '
                              f'blackjax {blackjax.__version__} is installed.') from exc
        from blackjax.mcmc.integrators import mclachlan_coefficients, omelyan_coefficients

        posterior_logpdf, _ = posterior
        self._logdensity = _fused_logdensity(lambda flat: posterior_logpdf(flat[None])[0])
        self._rng = rng
        self._ndim = context['ndim']
        devices = jax.devices()
        self._mesh = jax.sharding.Mesh(np.array(devices), ('chains',))
        # the chain axis of every array the kernel holds is sharded over the jax devices
        self._sharding = jax.sharding.NamedSharding(self._mesh, jax.sharding.PartitionSpec('chains'))
        if self.nwalkers is None:
            self.nwalkers = -(-max(128, 4 * self._ndim) // len(devices)) * len(devices)
        if self.nwalkers % len(devices):
            raise ValueError(f'nwalkers = {self.nwalkers} must be a multiple of the {len(devices)} '
                             'jax devices the chains are sharded over.')
        high_dimensional = self._ndim > 200
        self._coefficients = self.integrator_coefficients
        if self._coefficients is None:
            self._coefficients = omelyan_coefficients if high_dimensional else mclachlan_coefficients
        self._acc_prob = self.acc_prob
        if self._acc_prob is None:
            self._acc_prob = 0.9 if high_dimensional or self.integrator_coefficients is not None else 0.7
        # B updates in BABA...B are len // 2 + 1, the last one's gradient reused by the next step.
        self._gradient_calls_per_step = len(self._coefficients) // 2
        self._params = None
        self._state = None
        self._sample = None
        self._total_likelihood_evaluations = 0

    def adapt(self, state, steps=None, num_steps1=None, num_steps2=None):
        """Run both LAPS phases from the current walkers.

        ``steps`` sets both ``num_steps1`` and ``num_steps2``; either can be given on its own.
        """
        from blackjax.adaptation import laps, laps_burn_in
        from blackjax.eca import ensemble_execute_fn, run_eca
        from blackjax.mcmc.hmc import HMCState
        from blackjax.mcmc.integrators import IntegratorState, _normalized_flatten_array

        num_steps1 = int(num_steps1 or steps or self.num_steps1)
        num_steps2 = int(num_steps2 or steps or self.num_steps2)
        position, _, _ = state
        position = np.asarray(position).reshape(self.nwalkers, self._ndim)

        # Phase 1 starts from the walkers the sampler placed (`laps_burn_in.initialize` would draw
        # its own positions): velocity along +- grad log p, the sign set by the ensemble equipartition.
        def sequential_init(key, position, args):
            logdensity, logdensity_grad = jax.value_and_grad(self._logdensity)(position)
            velocity = _normalized_flatten_array(logdensity_grad)[0]
            return IntegratorState(position, velocity, logdensity, logdensity_grad), None

        def flip(key, integrator_state, signs):
            return integrator_state._replace(momentum=signs * integrator_state.momentum), None

        key_init, key_flip = jax.random.split(jax.random.PRNGKey(int(self._rng.integers(2**32))))
        integrator_state, equipartition = ensemble_execute_fn(
            sequential_init, key_init, self.nwalkers, self._mesh,
            x=jax.device_put(jnp.asarray(position), self._sharding),
            summary_statistics_fn=lambda integrator_state: -integrator_state.position * integrator_state.logdensity_grad)
        signs = -2. * (equipartition < 1.) + 1.
        integrator_state, _ = ensemble_execute_fn(flip, key_flip, self.nwalkers, self._mesh, x=integrator_state, args=signs)

        # Phase 1: unadjusted MCLMC, early-stopped on the ensemble fluctuations.
        adaptation = laps_burn_in.Adaptation(
            self._ndim, microcanonical=True, alpha=self.alpha, bias_type=self.bias_type,
            save_num=round(self.save_frac * num_steps1), C=self.C, r_end=self.r_end)
        integrator_state, adapted, info1 = run_eca(
            jax.random.PRNGKey(int(self._rng.integers(2**32))), integrator_state,
            laps_burn_in.build_kernel(self._logdensity, self._ndim, microcanonical=True),
            adaptation, num_steps1, self.nwalkers, self._mesh, superchain_size=1,
            early_stop=self.early_stop)
        nsteps1 = len(info1['step_size'])
        self._total_likelihood_evaluations += nsteps1 * self.nwalkers
        self.logger.info(f"Phase 1: {nsteps1} unadjusted steps (of {num_steps1}); r_max {float(info1['r_max'][-1]):.3g}, "
                         f"equipartition {float(info1['equi_diag'][-1]):.3g}.")

        # Phase 2: adjusted MCLMC, step size bisected to the target acceptance.
        if self.diagonal_preconditioning:
            inverse_mass_matrix = jnp.asarray(adapted.inverse_mass_matrix)
            # The step size reflects the average scale change of the preconditioning.
            adapted = adapted._replace(step_size=adapted.step_size / jnp.sqrt(jnp.mean(inverse_mass_matrix)))
        else:
            inverse_mass_matrix = jnp.ones(self._ndim)
        adapted = adapted._replace(step_size=float(adapted.step_size))
        calls_per_sample = self._gradient_calls_per_step * self.steps_per_sample
        nsamples2 = num_steps2 // calls_per_sample
        if nsamples2 < 1:
            raise ValueError(f'num_steps2 = {num_steps2} buys no adjusted sample: it needs at least '
                             f'{calls_per_sample} gradient calls.')
        adaptation = laps.Adaptation(adapted, nsamples2 // 2, self.steps_per_sample, self._acc_prob)
        kernel = self._build_adjusted_kernel()
        chain_state, adapted, info2 = run_eca(
            jax.random.PRNGKey(int(self._rng.integers(2**32))),
            HMCState(integrator_state.position, integrator_state.logdensity, integrator_state.logdensity_grad),
            lambda key, chain_state, params: kernel(key, chain_state, params.step_size, inverse_mass_matrix),
            adaptation, nsamples2, self.nwalkers, self._mesh, superchain_size=1)
        self._total_likelihood_evaluations += nsamples2 * calls_per_sample * self.nwalkers

        step_size = float(adapted.step_size)
        if not np.isfinite(step_size) or step_size <= 0.:
            raise ValueError(f'LAPS adaptation returned step_size = {step_size:.3g}. A hard -inf '
                             'boundary in the posterior does this to a gradient sampler: restrict the '
                             'priors so the sampled region has no cliff.')
        self._params = dict(step_size=step_size, inverse_mass_matrix=np.asarray(inverse_mass_matrix))
        self._state = chain_state
        self.logger.info(f"Phase 2: {nsamples2} adjusted samples; acceptance {float(info2['acc_prob'][-1]):.3f} (target {self._acc_prob:.2f}).")
        inverse_mass_matrix = self._params['inverse_mass_matrix']
        self.logger.info(f"step_size {self._params['step_size']:.3g}, L {self._params['step_size'] * self.steps_per_sample:.3g}, "
                         f'steps_per_sample {self.steps_per_sample}; inverse_mass_matrix: min {inverse_mass_matrix.min():.3g}, '
                         f'max {inverse_mass_matrix.max():.3g}.')

    def _build_adjusted_kernel(self):
        """The adjusted MCLMC step ``(key, state, step_size, inverse_mass_matrix) -> (state, info)``, for the adaptation and the sampling."""
        from blackjax.mcmc.adjusted_mclmc import build_kernel
        from blackjax.mcmc.integrators import generate_isokinetic_integrator

        kernel = build_kernel(integrator=generate_isokinetic_integrator(self._coefficients))

        def step(key, state, step_size, inverse_mass_matrix):
            return kernel(rng_key=key, state=state, logdensity_fn=self._logdensity,
                          step_size=step_size, integration_steps_params=(self.steps_per_sample,),
                          inverse_mass_matrix=inverse_mass_matrix,
                          L_proposal_factor=self.L_proposal_factor)

        return step

    def get_state(self):
        """Adapted step size and preconditioner, and the chain state, for a resumed run."""
        if self._state is None:
            return None
        return dict(**self._params, ndim=np.asarray(self._ndim), nwalkers=np.asarray(self.nwalkers),
                    chain_state=jax.device_get(self._state))

    def set_state(self, state):
        """Restore a saved adaptation and chain state; returns True so warmup is skipped."""
        if 'chain_state' not in state:
            return False
        if int(state['ndim']) != self._ndim or int(state['nwalkers']) != self.nwalkers:
            self.logger.warning(f"Saved kernel state is for {int(state['nwalkers'])} walkers in {int(state['ndim'])} dimensions, this run has "
                                f'{self.nwalkers} in {self._ndim}; re-adapting.')
            return False
        self._params = dict(step_size=float(state['step_size']),
                            inverse_mass_matrix=np.asarray(state['inverse_mass_matrix']))
        self._state = jax.tree_util.tree_map(jnp.asarray, state['chain_state'])
        inverse_mass_matrix = self._params['inverse_mass_matrix']
        self.logger.info(f"step_size {self._params['step_size']:.3g}, L {self._params['step_size'] * self.steps_per_sample:.3g}, "
                         f'steps_per_sample {self.steps_per_sample}; inverse_mass_matrix: min {inverse_mass_matrix.min():.3g}, '
                         f'max {inverse_mass_matrix.max():.3g}.')
        return True

    def run(self, n_steps, state):
        if self._params is None:
            self.logger.info(f'No adaptation requested; running LAPS warmup with num_steps1 = {self.num_steps1}, '
                             f'num_steps2 = {self.num_steps2}.')
            self.adapt(state)
        if self._sample is None:
            kernel = self._build_adjusted_kernel()

            def one_chain(chain_state, keys, step_size, inverse_mass_matrix):
                def body(chain_state, key):
                    chain_state, info = kernel(key, chain_state, step_size, inverse_mass_matrix)
                    return chain_state, (chain_state.position, chain_state.logdensity, info.acceptance_rate)
                return jax.lax.scan(body, chain_state, keys)

            # The chain axis is sharded over the mesh on input; jit partitions the vmap along it. The adapted step size and
            # inverse mass matrix are replicated arguments, so the program is the same from run to run, found again in JAX's persistent cache.
            self._sample = jax.jit(jax.vmap(one_chain, in_axes=(0, 0, None, None)))
        keys = jax.random.split(jax.random.PRNGKey(int(self._rng.integers(2**32))), self.nwalkers * n_steps)
        keys = keys.reshape(self.nwalkers, n_steps, -1)
        replicated = jax.sharding.NamedSharding(self._mesh, jax.sharding.PartitionSpec())
        step_size, inverse_mass_matrix = (jax.device_put(jnp.asarray(self._params[name], dtype=jnp.result_type(float)), replicated)
                                          for name in ('step_size', 'inverse_mass_matrix'))
        self._state, (positions, logdensity, acceptance) = self._sample(
            jax.device_put(self._state, self._sharding), jax.device_put(keys, self._sharding), step_size, inverse_mass_matrix)
        self._total_likelihood_evaluations += n_steps * self.steps_per_sample * self._gradient_calls_per_step * self.nwalkers
        self.logger.info(f'acceptance rate: mean {float(np.mean(acceptance)):.3f}; total likelihood evaluations(~): {self._total_likelihood_evaluations}')
        # (nwalkers, n_steps, ...) -> (n_steps, nwalkers, ...), the ensemble layout.
        samples = np.swapaxes(np.asarray(positions), 0, 1)
        log_post = np.swapaxes(np.asarray(logdensity), 0, 1)
        return samples, None, {'logposterior': log_post}


class BlackjaxChEES(Kernel):
    """ChEES-HMC via BlackJAX: jittered HMC whose step size and trajectory length are tuned on an ensemble of chains.

    At every step all ``nwalkers`` chains take the same number of leapfrog steps, ``ceil(h_i L)``, with ``h_i`` the
    i-th term of a Halton sequence and ``L`` the mean trajectory length in steps.  A batch of chains therefore moves in
    lockstep under ``jax.vmap``, where NUTS pays for the longest tree of the batch: this is the sampler for many chains
    on a GPU, where a batch of points costs little more than one.

    Warmup is ``blackjax.chees_adaptation``: dual averaging sets the step size from the chains' mean acceptance, Adam
    sets the trajectory length by maximising the ChEES criterion (the change of the ensemble's expected squared
    distance to its mean), and with ``mass_matrix='diagonal'`` the inverse mass matrix is the ensemble variance over
    the last ``mass_matrix_window_fraction`` of warmup.  Sampling continues with ``blackjax.dhmc`` at the adapted, now
    fixed, parameters, one sample per walker per step, so each walker is an ordinary chain for the convergence checks.

    .. rubric:: References
    - Hoffman, Radul & Sountsov 2021, https://proceedings.mlr.press/v130/hoffman21a.html
    - https://github.com/blackjax-devs/blackjax (``blackjax.chees_adaptation``)
    """

    logger = logging.getLogger('BlackjaxChEES')
    _sampler_cls = 'EnsembleSampler'
    # Sampling uses this many bits of the Halton sequence. Bits above log2(i + 1) are zero, so warmup's values are reproduced for
    # every counter warmup reaches; 30 bits stay within an int32 counter.
    _halton_bits = 30

    def __init__(self, nwalkers=None, num_warmup=1000, step_size=None, learning_rate=0.025, target_acceptance_rate=0.651,
                 jitter_amount=1., decay_rate=0.5, max_leapfrog_steps=1000, mass_matrix='diagonal',
                 mass_matrix_window_fraction=0.5):
        """
        Parameters
        ----------
        nwalkers : int or None
            Number of chains, all run in one batch.  ``None`` defers to ``max(128, 4 * ndim)``.
        num_warmup : int
            Warmup steps, when :meth:`adapt` is given no ``steps``.
        step_size : float or None
            Initial step size of warmup.  ``None`` gives ``0.1 / sqrt(ndim)``, in the sampler's rescaled space.
        learning_rate : float
            Adam learning rate of the trajectory length.
        target_acceptance_rate : float
            Mean acceptance rate dual averaging aims at.
        jitter_amount : float
            Fraction of the trajectory length that is jittered: 1 draws it in ``(0, L]``, 0 keeps it at ``L``.
        decay_rate : float
            Weight of recent warmup steps in the averages of step size and trajectory length (1 weighs all equally).
        max_leapfrog_steps : int
            Cap on the mean trajectory length, in leapfrog steps.
        mass_matrix : str or None
            ``'diagonal'`` for the inverse mass matrix of the ensemble variance, ``None`` for the identity.
        mass_matrix_window_fraction : float
            Fraction of warmup, at its end, over which the ensemble variance is accumulated.
        """
        if mass_matrix not in ('diagonal', None):
            raise ValueError(f"mass_matrix must be 'diagonal' or None, got {mass_matrix!r}.")
        self.nwalkers = nwalkers
        self.num_warmup = int(num_warmup)
        self.step_size = step_size
        self.learning_rate = float(learning_rate)
        self.target_acceptance_rate = float(target_acceptance_rate)
        self.jitter_amount = float(jitter_amount)
        self.decay_rate = float(decay_rate)
        self.max_leapfrog_steps = int(max_leapfrog_steps)
        self.mass_matrix = mass_matrix
        self.mass_matrix_window_fraction = float(mass_matrix_window_fraction)

    @classmethod
    def install(cls, installer):
        installer.pip('blackjax>=1.6')

    def init(self, posterior, rng, **context):
        if not BLACKJAX_INSTALLED:
            raise ImportError("The 'blackjax' package is required but not installed.")
        posterior_logpdf, _ = posterior
        self._logdensity = _fused_logdensity(lambda flat: posterior_logpdf(flat[None])[0])
        self._rng = rng
        self._ndim = context['ndim']
        if self.nwalkers is None:
            self.nwalkers = max(128, 4 * self._ndim)
        self._params = None
        self._state = None
        self._step = None
        self._total_likelihood_evaluations = 0

    def adapt(self, state, steps=None):
        """Run ChEES warmup from the current walkers.

        Parameters
        ----------
        state : tuple
            The current walkers, a 3-tuple whose first element holds their positions (``nwalkers * ndim`` values).
        steps : int, optional
            Number of warmup steps, ``num_warmup`` by default.
        """
        import optax
        from blackjax.adaptation.base import get_filter_adapt_info_fn

        num_warmup = int(steps or self.num_warmup)
        position, _, _ = state
        positions = jnp.asarray(np.asarray(position).reshape(self.nwalkers, self._ndim))
        step_size = self.step_size if self.step_size is not None else 0.1 / np.sqrt(self._ndim)
        filter_info = get_filter_adapt_info_fn(info_keys={'acceptance_rate', 'is_divergent', 'num_integration_steps'})
        log_every = max(num_warmup // 20, 1)

        def report(step, step_size, nsteps, acceptance, divergences):
            if int(step) <= 10 or int(step) % log_every == 0 or int(step) == num_warmup:
                self.logger.info(f'warmup step {int(step):d} / {num_warmup:d}: step_size {float(step_size):.3g}, {int(nsteps):d} leapfrog steps, '
                                 f'acceptance {float(acceptance):.3f}, {int(divergences):d} divergent chains.')

        # Warmup is one jitted program: the callback is what shows its progress.
        def adaptation_info(states, info, adaptation_state):
            jax.debug.callback(report, adaptation_state.step, adaptation_state.step_size, jnp.max(info.num_integration_steps),
                               jnp.mean(info.acceptance_rate), jnp.sum(info.is_divergent))
            return filter_info(states, info, adaptation_state)

        try:
            warmup = blackjax.chees_adaptation(
                self._logdensity, self.nwalkers, jitter_amount=self.jitter_amount,
                target_acceptance_rate=self.target_acceptance_rate, decay_rate=self.decay_rate,
                max_leapfrog_steps=self.max_leapfrog_steps, mass_matrix_estimation=self.mass_matrix,
                mass_matrix_window_fraction=self.mass_matrix_window_fraction, adaptation_info_fn=adaptation_info)
        except TypeError as exc:
            raise ImportError(f'BlackjaxChEES needs a blackjax whose chees_adaptation estimates the mass matrix '
                              f'(mass_matrix_estimation); blackjax {blackjax.__version__} is installed.') from exc

        # Warmup runs eagerly, not under jax.jit, as with the mass matrix estimated chees_adaptation calls float() on the averaged
        # step size (blackjax 1.6.2). Its scan over the warmup steps is still one compiled program; the initial state of
        # the walkers compiles the batched gradient once more. max_sampling_steps=1 keeps the number of draws out of the
        # program (see `_halton_bits`).
        start = time.time()
        (states, parameters), info = warmup.run(jax.random.PRNGKey(int(self._rng.integers(2**32))), positions, step_size,
                                                optax.adam(self.learning_rate), num_warmup, max_sampling_steps=1)
        info = info.info
        nsteps = np.asarray(info.num_integration_steps)
        self._total_likelihood_evaluations += int(nsteps.sum())
        step_size = float(parameters['step_size'])
        if not np.isfinite(step_size) or step_size <= 0.:
            raise ValueError(f'ChEES warmup returned step_size = {step_size:.3g}. A hard -inf boundary in the posterior '
                             'does this to a gradient sampler: restrict the priors so the sampled region has no cliff.')
        # The Halton counter is the same in every chain: keep it as one scalar, so that the number of leapfrog steps
        # is one scalar under vmap too.
        self._state = states._replace(random_generator_arg=jnp.asarray(states.random_generator_arg[0], dtype=int))
        self._params = dict(step_size=step_size, inverse_mass_matrix=np.asarray(parameters['inverse_mass_matrix']),
                            num_leapfrog_steps=float(parameters['integration_steps_params'][0]))
        acceptance = float(np.mean(np.asarray(info.acceptance_rate)[-max(num_warmup // 10, 1):]))
        self.logger.info(f'Warmup: {num_warmup:d} steps in {time.time() - start:.1f} s; acceptance (last 10%) {acceptance:.3f}, '
                         f'divergences {int(np.sum(np.asarray(info.is_divergent))):d}, leapfrog steps per step: mean {nsteps.mean():.1f}, '
                         f'max {nsteps.max():d}.')
        self._log_params()

    def _log_params(self):
        inverse_mass_matrix = self._params['inverse_mass_matrix']
        self.logger.info(f"step_size {self._params['step_size']:.3g}, mean trajectory {self._params['num_leapfrog_steps']:.1f} leapfrog steps; "
                         f'inverse_mass_matrix: min {inverse_mass_matrix.min():.3g}, max {inverse_mass_matrix.max():.3g}.')

    def get_state(self):
        """Return the adapted step size, trajectory length and preconditioner, and the chain state, for a resumed run.

        Returns
        -------
        state : dict or None
            ``None`` before warmup.
        """
        if self._state is None:
            return None
        return dict(**self._params, ndim=np.asarray(self._ndim), nwalkers=np.asarray(self.nwalkers),
                    chain_state=jax.device_get(self._state))

    def set_state(self, state):
        """Restore a saved adaptation and chain state.

        Parameters
        ----------
        state : dict
            The state written by :meth:`get_state`.

        Returns
        -------
        restored : bool
            ``True`` if the state was restored, so that warmup is skipped.
        """
        if 'chain_state' not in state:
            return False
        if int(state['ndim']) != self._ndim or int(state['nwalkers']) != self.nwalkers:
            self.logger.warning(f"Saved kernel state is for {int(state['nwalkers']):d} walkers in {int(state['ndim']):d} dimensions, "
                                f'this run has {self.nwalkers} in {self._ndim}; re-adapting.')
            return False
        self._params = dict(step_size=float(state['step_size']), inverse_mass_matrix=np.asarray(state['inverse_mass_matrix']),
                            num_leapfrog_steps=float(state['num_leapfrog_steps']))
        self._state = jax.tree_util.tree_map(jnp.asarray, state['chain_state'])
        self._log_params()
        return True

    def run(self, n_steps, state):
        if self._params is None:
            self.logger.info(f'No adaptation requested; running ChEES warmup with num_warmup = {self.num_warmup}.')
            self.adapt(state)
        if self._step is None:
            from blackjax.mcmc.dynamic_hmc import DynamicHMCState, halton_sequence

            jitter_amount = self.jitter_amount

            def integration_steps(counter, num_leapfrog_steps):
                jitter = halton_sequence(counter, self._halton_bits) * jitter_amount + (1. - jitter_amount)
                return jnp.asarray(jnp.ceil(jitter * num_leapfrog_steps), dtype=int)

            axes = DynamicHMCState(0, 0, 0, None)

            # The program is a single step of all chains, called in a Python loop. A scan over the steps of a call would recompile
            # for every new number of steps, and the program is the batched gradient, which takes minutes to compile. The adapted
            # parameters are its arguments, not constants, so the program is the same before and after warmup and from run to run,
            # and is found again in JAX's persistent compilation cache.
            @jax.jit
            def step_all(key, state, params):
                kernel = blackjax.dhmc(self._logdensity, step_size=params['step_size'], inverse_mass_matrix=params['inverse_mass_matrix'],
                                       next_random_arg_fn=lambda counter: counter + 1, integration_steps_fn=integration_steps,
                                       integration_steps_params=(params['num_leapfrog_steps'],))
                step = jax.vmap(kernel.step, in_axes=(0, axes), out_axes=(axes, 0))
                return step(jax.random.split(key, self.nwalkers), state)

            self._step = step_all
        keys = jax.random.split(jax.random.PRNGKey(int(self._rng.integers(2**32))), n_steps)
        # the adapted parameters, as arrays of fixed dtype, which the compiled step takes as arguments
        params = {name: jnp.asarray(value, dtype=jnp.result_type(float)) for name, value in self._params.items()}
        positions, logdensity, acceptance, divergent, nsteps = [], [], [], [], []
        for key in keys:
            self._state, info = self._step(key, self._state, params)
            positions.append(self._state.position)
            logdensity.append(self._state.logdensity)
            acceptance.append(info.acceptance_rate)
            divergent.append(info.is_divergent)
            nsteps.append(info.num_integration_steps)
        # (n_steps, nwalkers, ...), the ensemble layout.
        samples, log_post = np.asarray(jnp.stack(positions)), np.asarray(jnp.stack(logdensity))
        nsteps = np.asarray(jnp.stack(nsteps))
        self._total_likelihood_evaluations += int(nsteps.sum())
        self.logger.info(f'acceptance rate: mean {float(np.mean(np.asarray(jnp.stack(acceptance)))):.3f}; '
                         f'divergences {int(np.sum(np.asarray(jnp.stack(divergent)))):d}; leapfrog steps per step: mean {nsteps.mean():.1f}; '
                         f'total likelihood evaluations(~): {self._total_likelihood_evaluations:d}')
        return samples, None, {'logposterior': log_post}


class BlackjaxNSS(PopulationKernel):
    """Nested Slice Sampling (NSS) via BlackJAX, ``blackjax.nss``.

    Each iteration deletes the ``num_delete`` lowest-likelihood live points and replaces them in parallel: every new
    point runs ``num_inner_steps`` hit-and-run slice moves, constrained to the current likelihood contour, along
    directions drawn from the live-point covariance. The likelihood is vmapped over the ``num_delete`` points and the
    whole iteration is one jitted call, so the batch width is what decides the GPU throughput -- and the memory: a
    batch of full-shape P + B evaluations can need tens of GiB, so lower ``num_delete`` if the first iteration runs
    out of memory. Gradients are not used.

    The run stops once the evidence still held by the live points, :math:`Z_{\\rm live}`, satisfies
    :math:`\\log(1 + Z_{\\rm live} / Z) < {\\rm dlogz}` (the dynesty criterion). The returned samples are all dead
    points plus the final live points, weighted by their posterior mass. ``samples.attrs`` carries ``logevidence``
    and ``logevidence_error``, the mean and standard deviation over ``nsimulations`` simulated prior-volume
    sequences, which is the statistical error of nested sampling; the error from imperfect mixing of the inner
    slice chain is not included. With a proposal in place of the prior, the evidence is
    :math:`\\log(Z_{\\rm posterior} / Z_{\\rm proposal})`.

    Derived parameters are evaluated after sampling, on every returned point, through the pool.

    .. rubric:: References
    - https://github.com/blackjax-devs/blackjax (``blackjax.nss``)
    - Lovick et al. 2025, https://arxiv.org/abs/2509.13307
    """

    logger = logging.getLogger('BlackjaxNSS')

    def __init__(self, nlive=1000, num_delete=None, num_inner_steps=None, dlogz=0.01, nsimulations=100,
                 checkpoint_every=10, **kwargs):
        """
        Parameters
        ----------
        nlive : int
            Number of live points.
        num_delete : int or None
            Number of live points deleted and replaced per iteration, in parallel. ``None`` gives ``nlive // 2``.
        num_inner_steps : int or None
            Slice moves per new point. ``None`` gives ``max(5, 2 * ndim)``, the minimum BlackJAX recommends for
            reliable mixing: fewer can bias the evidence upward above ten dimensions.
        dlogz : float
            Stop once :math:`\\log(1 + Z_{\\rm live} / Z)` falls below this value.
        nsimulations : int
            Number of simulated prior-volume sequences for the weights and the evidence error.
        checkpoint_every : int
            With an output directory, write the run state every this many iterations; a run restarts from it.
        **kwargs
            Extra keyword arguments forwarded to ``blackjax.nss``, e.g. ``max_steps`` (stepping-out expansions per
            slice) or ``max_shrinkage``.
        """
        self.nlive = int(nlive)
        self.num_delete = self.nlive // 2 if num_delete is None else int(num_delete)
        if not 0 < self.num_delete < self.nlive:
            raise ValueError(f'num_delete = {self.num_delete} must be between 1 and nlive - 1 = {self.nlive - 1}.')
        self.num_inner_steps = num_inner_steps
        self.dlogz = float(dlogz)
        self.nsimulations = int(nsimulations)
        self.checkpoint_every = int(checkpoint_every)
        self._kwargs = kwargs
        self._step = None

    @classmethod
    def install(cls, installer):
        installer.pip('blackjax')

    def init(self, likelihood, prior, rng, **context):
        if not BLACKJAX_INSTALLED or not hasattr(blackjax, 'nss'):
            raise ImportError("A 'blackjax' version with nested slice sampling (blackjax.nss) is required.")
        # The array-returning pooled evaluators are jax functions on the main process, so they trace into the
        # jitted iteration; the ones that also return derived values convert to numpy and run through the pool.
        likelihood_logpdf, self._likelihood_logpdf_with_derived = likelihood
        prior_logpdf, _, self._prior_rvs, _ = prior
        self._rng = rng
        self._pool = context['pool']
        self._ndim = context['ndim']
        self._output_dir = context.get('output_dir')
        num_inner_steps = max(5, 2 * self._ndim) if self.num_inner_steps is None else int(self.num_inner_steps)
        self._algorithm = blackjax.nss(logprior_fn=lambda position: prior_logpdf(position[None])[0],
                                       loglikelihood_fn=lambda position: likelihood_logpdf(position[None])[0],
                                       num_inner_steps=num_inner_steps, num_delete=self.num_delete, **self._kwargs)
        self.logger.info(f'{self.nlive} live points, {self.num_delete} deleted per iteration, {num_inner_steps} slice moves per new point.')

    def run(self, max_iterations=None):
        """Run nested sampling until convergence, or for at most *max_iterations* iterations.

        Returns
        -------
        samples : numpy.ndarray, shape ``(npoints, ndim)``
            Dead and final live points, in rescaled space. **Main process only**; workers return ``None``.
        derived : numpy.ndarray
            Derived-parameter values.
        extras : dict
            ``aweight``, ``logposterior``, and ``attrs`` carrying ``logevidence``, ``logevidence_error``, the number
            of iterations, an approximate count of the likelihood evaluations (``nevaluations``) and of the batched
            likelihood passes they took (``npasses``, the cost on a vectorized device).
        """
        from blackjax.ns.base import NSInfo
        from blackjax.ns.utils import finalise, log_weights

        if not self._pool.main:
            self._pool.wait()
            return None

        if self._step is None:
            def step(rng_key, state):
                state, info = self._algorithm.step(rng_key, state)
                # (num_delete, num_inner_steps) counts. Each slice move evaluates the likelihood once per stepping-out
                # expansion and once per shrinkage. Vmapped, the expansion and shrinkage loops of a move run until the
                # slowest of the num_delete points is done: the batched passes are the per-move maxima, at least.
                counts = {getattr(path[-1], 'name', None): leaf for path, leaf in jax.tree_util.tree_leaves_with_path(info.update_info)}
                expansions, shrinks = counts['num_expansions'], counts['num_shrink']
                nevaluations = jnp.sum(expansions) + jnp.sum(shrinks)
                npasses = jnp.sum(jnp.max(expansions, axis=0)) + jnp.sum(jnp.max(shrinks, axis=0))
                return state, info.particles, nevaluations, npasses

            self._step = jax.jit(step)

        checkpoint_path = None if self._output_dir is None else self._output_dir / 'nss_state.pkl'
        if checkpoint_path is not None and checkpoint_path.exists():
            with open(checkpoint_path, 'rb') as file:
                checkpoint = pickle.load(file)
            state, dead, rng_key = (jax.tree_util.tree_map(jnp.asarray, checkpoint[name]) for name in ('state', 'dead', 'rng_key'))
            dead = list(dead)
            iteration, nevaluations, npasses = checkpoint['iteration'], checkpoint['nevaluations'], checkpoint.get('npasses', 0)
            self.logger.info(f'Restarted from {checkpoint_path} at iteration {iteration}.')
        else:
            rng_key = jax.random.PRNGKey(int(self._rng.integers(2**32)))
            rng_key, init_key = jax.random.split(rng_key)
            start = time.time()
            positions = jnp.asarray(self._prior_rvs(self.nlive, self._rng))
            state = jax.jit(self._algorithm.init)(positions, init_key)
            dead, iteration, nevaluations, npasses = [], 0, self.nlive, 1
            self.logger.info(f'Initialized {self.nlive} live points in {time.time() - start:.1f} s.')

        def write_checkpoint():
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint = dict(state=state, dead=dead, rng_key=rng_key, iteration=iteration, nevaluations=nevaluations, npasses=npasses)
            with open(checkpoint_path.with_suffix('.tmp'), 'wb') as file:
                pickle.dump(jax.device_get(checkpoint), file)
            os.replace(checkpoint_path.with_suffix('.tmp'), checkpoint_path)

        log_dlogz = np.log(np.expm1(self.dlogz))
        run_start = time.time()
        while max_iterations is None or iteration < max_iterations:
            log_live_fraction = float(state.integrator.logZ_live - state.integrator.logZ)
            if log_live_fraction < log_dlogz:
                break
            rng_key, step_key = jax.random.split(rng_key)
            state, dead_particles, step_evaluations, step_passes = self._step(step_key, state)
            dead.append(dead_particles)
            iteration += 1
            nevaluations += int(step_evaluations)
            npasses += int(step_passes)
            if iteration % self.checkpoint_every == 0:
                ndead = sum(len(particles.loglikelihood) for particles in dead)
                self.logger.info(f'[{iteration:5d}] log Z {float(state.integrator.logZ):.3f}, log(Z_live / Z) {log_live_fraction:.3f}, {ndead} dead, '
                                 f'~{nevaluations} evaluations in ~{npasses} batched passes (this iteration {int(step_evaluations)} in {int(step_passes)}), '
                                 f'{time.time() - run_start:.1f} s.')
                if checkpoint_path is not None:
                    write_checkpoint()
        else:
            self.logger.warning(f'Stopped at max_iterations = {max_iterations} before convergence.')
        # The final state too, so that a rerun on the same output directory returns this run's samples, or continues it.
        if checkpoint_path is not None:
            write_checkpoint()

        final = finalise(state, [NSInfo(particles, None) for particles in dead], update_info=False)
        rng_key, weight_key = jax.random.split(rng_key)
        log_weight = log_weights(weight_key, final, shape=self.nsimulations)
        log_evidence = np.asarray(jax.scipy.special.logsumexp(log_weight, axis=0))
        log_weight = np.asarray(log_weight.mean(axis=-1))
        samples = np.asarray(final.particles.position)
        self.logger.info(f'Finished sampling: {iteration} iterations, ~{nevaluations} likelihood evaluations, {time.time() - run_start:.1f} s, '
                         f'log Z = {log_evidence.mean():.3f} +- {log_evidence.std():.3f}.')

        # Derived values on every point, in chunks of num_delete per rank: the width the likelihood was sized for.
        chunk_size = self.num_delete * self._pool.size
        derived = []
        for chunk_start in range(0, len(samples), chunk_size):
            chunk = samples[chunk_start:chunk_start + chunk_size]
            derived.extend(blob for _, blob in self._pool.map(self._likelihood_logpdf_with_derived, chunk))
        self._pool.stop_wait()
        extras = dict(aweight=np.exp(log_weight - log_weight.max()),
                      logposterior=np.asarray(final.particles.loglikelihood + final.particles.logdensity),
                      attrs=dict(logevidence=float(log_evidence.mean()), logevidence_error=float(log_evidence.std()),
                                 niterations=iteration, nevaluations=nevaluations, npasses=npasses))
        return samples, np.array(derived), extras
