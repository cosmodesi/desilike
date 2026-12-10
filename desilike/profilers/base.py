"""BaseProfiler — core profiling logic shared by all concrete profilers."""

from __future__ import annotations

import logging
import dataclasses
import functools

import numpy as np
import jax
import jax.numpy as jnp

from ..base import build, CompiledGraph
from ..parameter import VariableCollection
from ..samples import Profiles, Covariance
from ..context import resolve_constraints, use_constraints
from ..distributed import default_mpicomm, get_mpicomm
from ..conditioning import AffineConditioner


# ── Kernel ────────────────────────────────────────────────────────────────────

class Kernel:
    """Abstract base class for profiler kernels.

    A kernel encapsulates an optimisation algorithm.  It knows nothing about
    MPI, rescaling, or parameter bookkeeping — those live in :class:`Profiler`.
    """

    logger = logging.getLogger('Kernel')

    #: Set ``True`` for gradient-based kernels; the profiler will then build
    #: ``jax.grad(chi2)`` and pass it to :meth:`run`.
    with_gradient: bool = False

    #: Set ``True`` for kernels that run several optimisations at once: :class:`Profiler` then hands all those of a step on an MPI rank
    #: (the starts of :meth:`Profiler.maximize`, the scan points of profile, grid, interval and contour) to
    #: ``run_batch(states, chi2, args=(), **kwargs)``, with ``chi2(x, *arguments)`` and one row of *args* per state, which returns the
    #: states with their results.
    vectorized: bool = False

    def init(self):
        """Lightweight one-time setup (e.g. dependency check).

        Called eagerly in :meth:`Profiler.__init__` before any chi2 is
        available.  The default implementation does nothing.
        """

    def run(self, state: ProfilerState, chi2, grad=None, **kwargs) -> ProfilerState:
        """Run one optimisation.

        Parameters
        ----------
        state : ProfilerState
            Input state: ``start`` (flat rescaled vector), ``bounds``,
            ``proposals``, ``fast``.  The result fields
            (``best``, ``logpdf``, ``cov``) are ``None`` on entry.
        chi2 : callable
            JIT-compiled ``chi2(x_rescaled) → scalar``.
        grad : callable or None
            JIT-compiled gradient of ``chi2``, or ``None`` for derivative-free
            kernels.
        **kwargs
            Algorithm-specific keyword arguments (e.g. ``max_iterations``).

        Returns
        -------
        ProfilerState
            Same object, with ``best``, ``logpdf``, and optionally ``cov``
            filled in (or left ``None`` when the optimisation failed).
        """
        raise NotImplementedError


# ── ProfilerState ─────────────────────────────────────────────────────────────

@dataclasses.dataclass
class ProfilerState:
    """Mutable snapshot of one optimisation problem in *rescaled* space.

    ``start``, ``bounds``, and ``proposals`` use the *flat* parameter layout:
    a vector param of shape ``(n,)`` occupies ``n`` consecutive elements.
    Scalar params occupy one element each.

    The result fields (``best``, ``logpdf``, ``cov``) are ``None`` before
    :meth:`Kernel.run` fills them in.
    """
    start:     np.ndarray          # shape (flat_size,) in rescaled space
    bounds:    list                # [(lo, hi), …] per flat element, rescaled
    proposals: list                # [proposal, …]  per flat element, rescaled
    fast:      bool                # True → skip hesse / covariance
    # Results (filled by Kernel.run)
    best:   np.ndarray | None = None
    logpdf: float | None = None
    cov:    np.ndarray | None = None   # (flat_size, flat_size) or None


# ── flat-layout helpers ───────────────────────────────────────────────────────

def _build_best_from_x(x_rescaled, logpost, varied_params):
    """Convert a flat rescaled result vector into a ``Profiles.best`` dict.

    Parameters
    ----------
    x_rescaled : array_like, shape ``(flat_size,)``
        Parameter values in the *rescaled* optimisation space.
    logpost : float
        Log-posterior value at this point.
    varied_params : VariableCollection
        Parameters corresponding to the elements of *x_rescaled*.

    Returns
    -------
    dict
        Keys are parameter names plus ``'logpdf'``.
        Each value has shape ``(1,)`` for scalar params or
        ``(1, *param.shape)`` for non-scalar params.
    """
    x_arr  = np.asarray(x_rescaled)
    best   = {}
    offset = 0
    for param in varied_params:
        flat_size = int(np.prod(param.shape)) if param.shape else 1
        val_flat  = x_arr[offset:offset + flat_size]
        if param.shape:
            best[param.name] = val_flat.reshape((1,) + param.shape)
        else:
            best[param.name] = np.array([float(val_flat[0])])
        offset += flat_size
    return best


def _build_error_from_cov(cov, varied_params):
    """Convert a covariance matrix diagonal into an ``error`` dict.

    Parameters
    ----------
    cov : array_like, shape ``(flat_size, flat_size)``
        Covariance matrix in the *original* (un-rescaled) parameter space.
    varied_params : VariableCollection

    Returns
    -------
    dict
        Each entry has shape ``(1,)`` for scalar params or
        ``(1, *param.shape)`` for non-scalar params.
    """
    error_flat = np.sqrt(np.abs(np.diag(np.asarray(cov))))
    error  = {}
    offset = 0
    for param in varied_params:
        flat_size = int(np.prod(param.shape)) if param.shape else 1
        err_flat  = error_flat[offset:offset + flat_size]
        if param.shape:
            error[param.name] = err_flat.reshape((1,) + param.shape)
        else:
            error[param.name] = np.array([float(err_flat[0])])
        offset += flat_size
    return error


def _pool_map(mpicomm, fn, items):
    """Map *fn* over *items*, distributing the independent runs across *mpicomm*
    ranks (round-robin) and gathering results to every rank.

    Each rank already holds *fn* (no pickling/dispatch): rank ``r`` runs
    ``items[r::size]`` serially, then an ``allgather`` reassembles the full
    result list in original order, identical on all ranks.
    """
    items = list(items)
    if not items:
        return []
    if mpicomm.size == 1 or len(items) == 1:
        return [fn(item) for item in items]
    local_results = [fn(item) for item in items[mpicomm.rank::mpicomm.size]]
    results = [None] * len(items)
    for worker_rank, chunk in enumerate(mpicomm.allgather(local_results)):
        results[worker_rank::mpicomm.size] = chunk
    return results


def _state_to_profiles(state: ProfilerState, varied_params) -> Profiles | None:
    """Convert a completed ProfilerState to a Profiles object (rescaled space)."""
    if state.best is None:
        return None
    profiles = Profiles()
    profiles.best = _build_best_from_x(state.best, state.logpdf, varied_params)
    profiles.logpdf = np.array([state.logpdf])
    if state.cov is not None and not state.fast:
        profiles.error = _build_error_from_cov(state.cov, varied_params)
        profiles.covariance = Covariance(state.cov, list(varied_params))
    return profiles


# ── Profiler ──────────────────────────────────────────────────────────────────

class Profiler:
    """Likelihood profiler: maximize, profile, grid, covariance, interval, contour.

    Parameters
    ----------
    likelihood : CompiledGraph or Calculator
        Compiled pipeline whose ``__call__(params_dict)`` returns the
        log-posterior scalar.  A calculator is compiled here.
    kernel : Kernel
        Optimisation kernel (e.g. ``Minuit()``, ``Scipy()``, ``BOBYQA()``, ``JaxMigrad()`` for all the starts at once).
    rng : np.random.Generator or int, optional
        Random number generator or integer seed.  When ``None`` a fresh
        unseeded generator is used.
    max_tries : int
        Maximum candidate draws when searching for a finite starting point.
    profiles : Profiles or path, optional
        Existing profiles to append new results to.
    rescale : bool
        Internally normalise parameters so that their expected variation
        range is ~ unity.
    covariance : array_like, optional
        ``(flat_size, flat_size)`` covariance used to set the rescaling scale.
        When ``None``, each parameter's ``ref.std()`` is used instead.
    output_fn : str or Path, optional
        If given, profiles are written here after every public method.
    mpicomm : MPI communicator, optional
        Communicator over which independent ``maximize`` runs are distributed,
        and on whose rank 0 outputs are written. Defaults to
        :func:`desilike.distributed.get_mpicomm`.

    Notes on parallelism
    --------------------
    Parallelism is used only in ``maximize`` (outer loop over independent
    starts).  ``profile`` and ``grid`` run their inner optimisations
    serially to support warm-starting.

    Distribution is SPMD over ``mpicomm``: every rank runs ``maximize`` and its
    own slice of the starts (no pickling/dispatch — each rank already holds the
    function), then results are ``allgather``-ed so every rank holds the full,
    identical result; only rank 0 writes ``output_fn``.
    """

    logger = logging.getLogger('Profiler')

    @default_mpicomm
    def __init__(self, likelihood, kernel, rng=None, max_tries=1000,
                 profiles=None, conditioner=None,
                 output_fn=None, mpicomm=None):

        # a Calculator is built here; an already-built graph is taken as is, never rebuilt
        self.likelihood = likelihood = (likelihood if isinstance(likelihood, CompiledGraph)
                                        else build(likelihood))
        self.kernel     = kernel
        self.max_tries  = int(max_tries)
        self.output_fn    = output_fn
        self.mpicomm    = mpicomm

        # ── collect varied parameters ─────────────────────────────────────
        self.varied_params = likelihood.params.select(varied=True, derived=False)
        if not self.varied_params:
            raise ValueError('No varied parameters found in the likelihood.')
        if self.mpicomm.rank == 0:
            self.logger.info('Varied parameters: %s', self.varied_params.names())
            if self.output_fn is not None:
                self.logger.info('Profiles will be written to: %s', self.output_fn)
            marg_params = [param.name for param in likelihood.params.select(solved=True) if param.derived == 'marg']
            if marg_params:
                self.logger.warning("Parameters %s are analytically marginalized (derived='marg'): the profiler maximizes the marginal "
                                    "posterior, which includes -1/2 log|F| of their Fisher matrix F; the maximum is not the best fit and "
                                    "-2 logpdf is not the chi2. For the best fit, set derived='best'.", marg_params)

        # ── flat parameter layout ─────────────────────────────────────────
        flat_offset = 0
        self._param_slices = {}
        for param in self.varied_params:
            flat_size = int(np.prod(param.shape)) if param.shape else 1
            self._param_slices[param.name] = slice(flat_offset, flat_offset + flat_size)
            flat_offset += flat_size
        self._flat_size = flat_offset

        # ── conditioner transform ─────────────────────────────────────────
        if conditioner is None:
            conditioner = AffineConditioner()
        self.conditioner = conditioner
        self.conditioner.init(self.varied_params)
        # Constraint settings: those active at construction, else soft -- an optimiser's line
        # search and finite differences need the objective continuous across a calculator's
        # valid-region boundary, which a hard (-inf) wall is not.
        self.constraints = resolve_constraints('soft')

        # ── existing profiles ─────────────────────────────────────────────
        if profiles is not None and not isinstance(profiles, Profiles):
            profiles = Profiles.read(profiles)
        self.profiles = profiles

        # ── random state ──────────────────────────────────────────────────
        self.rng = np.random.default_rng(rng)

        # ── JAX compilation ───────────────────────────────────────────────
        # The derived parameters come out of the chi2's own compiled function, as the samplers' do: they are what the chi2 computes anyway
        # (the solved parameters' best fits, the likelihood's derived outputs), so returning them costs the optimiser nothing measurable,
        # where evaluating them afterwards eagerly took minutes per run for a large pipeline (velocileptors LPT stage 2: ~6 min, 2026-12-02)
        # and a separate compiled function would compile the pipeline a second time.
        self._derived_params = [param for param in self.likelihood.params if param.derived]
        self._jit_chi2_derived = jax.jit(self._chi2_derived_rescaled)
        self._jit_chi2 = self._chi2_from_derived
        self._grad_chi2 = jax.jit(jax.grad(self._chi2_rescaled)) if kernel.with_gradient else None
        # chi2(x_free, fixed_indices, fixed_values) of the vectorized scans, by number of fixed parameters: one function, hence one
        # compilation by the kernel, for every parameter and scan point
        self._vectorized_chi2 = {}

        # ── kernel setup ──────────────────────────────────────────────────
        kernel.init()

    # ── chi2 ─────────────────────────────────────────────────────────────────

    def _chi2_rescaled(self, x):
        """χ² in conditioned space — fully JAX-traceable.

        Unpacks the flat vector ``x`` into per-parameter arrays (handling
        non-trivial shapes) before calling the likelihood.
        """
        with use_constraints(self.constraints):
            logpost = self.likelihood(self._params_rescaled(x))
        return -2.0 * logpost

    def _params_rescaled(self, x):
        """The flat conditioned vector ``x`` as a dict of per-parameter values in original space."""
        x_orig = self.conditioner.forward(x)
        params_dict = {}
        for name, param in zip(self.varied_params.names(), self.varied_params):
            val = x_orig[self._param_slices[name]]
            params_dict[name] = val.reshape(param.shape) if param.shape else val[0]
        return params_dict

    def _chi2_derived_rescaled(self, x):
        """``(χ², derived)`` in conditioned space, ``derived`` the flat values of the derived parameters (empty without any)."""
        params_dict = self._params_rescaled(x)
        with use_constraints(self.constraints):
            if not self._derived_params:
                return -2.0 * self.likelihood(params_dict), jnp.zeros(0)
            logpost, derived = self.likelihood(params_dict, return_derived=True)
        derived = [jnp.asarray(derived[param.name], dtype='f8') for param in self._derived_params]
        # the shapes, set at tracing (before any result is read), to unflatten the values in `_add_derived`
        self._derived_shapes = [value.shape for value in derived]
        return -2.0 * logpost, jnp.concatenate([jnp.ravel(value) for value in derived])

    def _chi2_from_derived(self, x):
        """χ² in conditioned space, from :meth:`_chi2_derived_rescaled` compiled (the function the optimiser calls)."""
        return self._jit_chi2_derived(x)[0]

    # ── starting points ───────────────────────────────────────────────────────

    def _get_starts(self, nstarts):
        """Return ``(nstarts, flat_size)`` array of finite-chi2 starts in rescaled space."""
        result = np.full((nstarts, self._flat_size), np.nan)
        valid  = np.zeros(nstarts, dtype=bool)

        for _try in range(self.max_tries):
            if valid.all():
                break
            missing = int((~valid).sum())

            cols = []
            for param in self.varied_params:
                flat_size = self._param_slices[param.name].stop - self._param_slices[param.name].start
                if param.ref.is_proper():
                    try:
                        key = jax.random.PRNGKey(int(self.rng.integers(2**31)))
                        vals = np.asarray(param.ref.sample(key, shape=(missing,)))
                        # Flatten any trailing param-shape axes: (missing, *param.shape) → (missing, flat_size)
                        vals = vals.reshape(missing, flat_size)
                    except Exception:
                        center = np.asarray(
                            param.value if param.value is not None else param.ref.center()
                        ).ravel()
                        if center.size != flat_size:
                            center = np.full(flat_size, float(center.mean()))
                        vals = np.tile(center, (missing, 1))
                else:
                    center = np.asarray(
                        param.value if param.value is not None else param.ref.center()
                    ).ravel()
                    if center.size != flat_size:
                        center = np.full(flat_size, float(center.mean()))
                    vals = np.tile(center, (missing, 1))
                cols.append(vals)  # each has shape (missing, flat_size_of_param)

            candidates_orig     = np.concatenate(cols, axis=1)            # (missing, flat_size)
            candidates_rescaled = np.asarray(self.conditioner.inverse(candidates_orig))

            for candidate in candidates_rescaled:
                if valid.all():
                    break
                if np.isfinite(float(self._jit_chi2(candidate))):
                    slot = np.flatnonzero(~valid)[0]
                    result[slot] = candidate
                    valid[slot]  = True

        if not valid.all():
            raise ValueError(
                f'Could not find {nstarts} valid starting points after {self.max_tries} tries. '
                'Check that the likelihood is finite somewhere in the prior region.'
            )
        return result

    def _conditioned_bounds_and_proposals(self):
        """Return ``(bounds, proposals)`` in conditioned parameter space.

        *bounds* is a list of ``(lo, hi)`` tuples, one per flat element.
        *proposals* is a list of step-size floats (``ref.std() / scale``).
        """
        prior_bounds = self.conditioner.prior_bounds()  # (ndim, 2)
        bounds = [(float(prior_bounds[k, 0]), float(prior_bounds[k, 1]))
                  for k in range(self._flat_size)]
        # local dx/dz at the centre (z = 0): the affine scale, times the transforms' slope
        _scale = np.abs(np.diag(self.conditioner.jacobian(np.zeros(self._flat_size)))) if self._flat_size else np.ones(0)
        proposals = []
        for param in self.varied_params:
            slc = self._param_slices[param.name]
            flat_size = slc.stop - slc.start
            std = param.ref.std()
            scale_val = float(_scale[slc.start])
            p_val = (float(std) / scale_val) if (std is not None and np.isfinite(float(std)) and float(std) > 0.) else 1.0
            proposals.extend([p_val] * flat_size)
        return bounds, proposals

    # ── transform profiles back to original space ─────────────────────────────

    def _transform_back(self, profiles):
        """Apply forward transform to best/start/error in-place (rescaled → original)."""
        if profiles is None:
            return profiles
        # the per-parameter scale and offset below hold for a diagonal conditioner only: a Cholesky whitening (rescale='full' with a
        # covariance) mixes the coordinates, and its points need forward() (measured: a best fit reported at y = -2.2 for -0.7)
        if not self.conditioner.is_linear or self.conditioner.is_mixing:
            return self._transform_back_nonlinear(profiles)
        names = self.varied_params.names()
        _scale = self.conditioner._scale
        _loc = self.conditioner._loc
        for slot in ('best', 'start'):
            data = getattr(profiles, slot, None)
            if data is None:
                continue
            for name, arr in data.items():
                if name not in names:
                    continue
                slc     = self._param_slices[name]
                scale_p = _scale[slc]
                loc_p   = _loc[slc]
                param   = self.varied_params[name]
                if param.shape:
                    scale_p = scale_p.reshape(param.shape)
                    loc_p   = loc_p.reshape(param.shape)
                else:
                    scale_p = float(scale_p[0])
                    loc_p   = float(loc_p[0])
                data[name] = np.asarray(arr) * scale_p + loc_p
        error = getattr(profiles, 'error', None)
        if error is not None:
            for name, arr in error.items():
                if name not in names:
                    continue
                slc     = self._param_slices[name]
                scale_p = _scale[slc]
                param   = self.varied_params[name]
                if param.shape:
                    scale_p = scale_p.reshape(param.shape)
                else:
                    scale_p = float(scale_p[0])
                error[name] = np.asarray(arr) * scale_p
        covariance = getattr(profiles, 'covariance', None)
        if covariance is not None:
            cov_array = np.asarray(covariance) * _scale[:, None] * _scale[None, :]
            profiles.covariance = Covariance(cov_array, list(self.varied_params))
        return profiles

    def _flat_runs(self, data):
        """``{name: (nruns, ...)}`` → ``(nruns, ndim)`` in the varied-parameter order."""
        return np.concatenate([np.asarray(data[name]).reshape(len(np.asarray(data[name])), -1)
                               for name in self.varied_params.names()], axis=-1)

    def _unflat_runs(self, flat, data):
        for name, param in zip(self.varied_params.names(), self.varied_params):
            slc = self._param_slices[name]
            data[name] = flat[:, slc].reshape((flat.shape[0],) + param.shape)

    def _transform_back_nonlinear(self, profiles):
        """:meth:`_transform_back` through the conditioner's transforms: points with ``forward``,
        errors and covariance with its Jacobian ``J C Jᵀ`` at each run's best fit."""
        names = self.varied_params.names()
        best = getattr(profiles, 'best', None)
        best_z = self._flat_runs(best) if best is not None and all(name in best for name in names) else None
        jacobians = [self.conditioner.jacobian(point) for point in best_z] if best_z is not None else None
        for slot in ('best', 'start'):
            data = getattr(profiles, slot, None)
            if data is None or not all(name in data for name in names):
                continue
            self._unflat_runs(np.asarray(self.conditioner.forward(self._flat_runs(data))), data)
        error = getattr(profiles, 'error', None)
        if error is not None and jacobians is not None and all(name in error for name in names):
            if self.conditioner.is_mixing:
                # a group reparameterization mixes coordinates: errors need the full covariance
                covariance = getattr(profiles, 'covariance', None)
                if covariance is not None and len(jacobians) == 1:
                    cov_x = jacobians[0] @ np.asarray(covariance) @ jacobians[0].T
                    self._unflat_runs(np.sqrt(np.diag(cov_x))[None, :], error)
                else:
                    self._unflat_runs(np.full((len(jacobians), self._flat_size), np.nan), error)
            else:
                error_z = self._flat_runs(error)
                self._unflat_runs(np.abs(np.array([np.diag(jac) for jac in jacobians])) * error_z, error)
        covariance = getattr(profiles, 'covariance', None)
        if covariance is not None and jacobians is not None:
            run_idx = int(np.argmax(profiles.logpdf)) if getattr(profiles, 'logpdf', None) is not None else 0
            jac = jacobians[min(run_idx, len(jacobians) - 1)]
            profiles.covariance = Covariance(jac @ np.asarray(covariance) @ jac.T, list(self.varied_params))
        return profiles

    def _merge_and_transform(self, raw_list):
        """Concatenate rescaled Profiles list and transform to original space."""
        raw_list = [result for result in raw_list if result is not None]
        if not raw_list:
            return Profiles()
        profiles = Profiles.concatenate(raw_list)
        return self._transform_back(profiles)

    def _add_derived(self, profiles):
        """Re-evaluate the likelihood at each run's best-fit to populate derived parameters in ``profiles.best``.

        Derived parameters (``param.derived is True``) are computed as outputs of
        the likelihood pipeline.  They are not varied during optimisation, but their
        values at the best-fit point are useful for downstream analysis.

        Through the compiled function the optimiser called (:meth:`_chi2_derived_rescaled`), once per run.
        """
        if profiles is None:
            return profiles
        derived_params = self._derived_params
        # Attach parameter metadata (priors, latex, …) so downstream consumers
        # (to_stats, select, plotting) have access to it.
        profiles.params = self.likelihood.params
        # Carry likelihood bookkeeping (ndata, nvaried) into the result.
        ndata = getattr(self.likelihood.root, 'ndata', None)
        if ndata is not None:
            nvaried = sum(int(np.prod(param.shape, dtype='intp')) for param in self.likelihood.params.select(input=True, varied=True))
            profiles.attrs.update(ndata=ndata, nvaried=nvaried)
        if not derived_params or profiles.best is None:
            return profiles
        names   = self.varied_params.names()
        nruns   = profiles.nruns
        derived_arrays = {}
        for run_idx in range(nruns):
            best = np.concatenate([np.ravel(profiles.best[name][run_idx]) for name in names])
            _, derived_flat = self._jit_chi2_derived(jnp.asarray(self.conditioner.inverse(best)))
            derived_flat, offset = np.asarray(derived_flat), 0
            for param, shape in zip(derived_params, self._derived_shapes):
                size = int(np.prod(shape, dtype='intp'))
                derived_arrays.setdefault(param.name, np.empty((nruns,) + shape))[run_idx] = derived_flat[offset:offset + size].reshape(shape)
                offset += size
        profiles.best.update(derived_arrays)
        return profiles

    # ── public API ────────────────────────────────────────────────────────────

    def maximize(self, niterations=None, start=None, **kwargs):
        """Maximize the likelihood from independent starting points.

        Parameters
        ----------
        niterations : int, optional
            Number of independent runs.  Defaults to 1.
        start : array_like, optional
            Fixed starting point(s) in *original* parameter space,
            shape ``(flat_size,)`` or ``(niterations, flat_size)``.
        **kwargs
            Passed to ``_maximize_one``.
        """
        if start is not None:
            start_arr       = np.atleast_2d(np.asarray(start, dtype='f8'))
            niterations     = niterations or len(start_arr)
            starts_rescaled = np.asarray(self.conditioner.inverse(start_arr))
        else:
            niterations     = niterations or 1
            starts_rescaled = self._get_starts(niterations)

        bounds, proposals = self._conditioned_bounds_and_proposals()

        state_tmpl = ProfilerState(
            start=starts_rescaled[0],      # placeholder; replaced per run
            bounds=bounds,
            proposals=proposals,
            fast=False,
        )

        if self.kernel.vectorized:
            # The kernel compiles the whole optimisation itself, so it takes the chi2 uncompiled: a gradient taken outside a jit of the
            # likelihood misses derivatives (measured on the emulator box's soft constraint: zero gradient in h outside the box).
            raw = self._run_vectorized([dataclasses.replace(state_tmpl, start=start) for start in starts_rescaled], self._chi2_rescaled, **kwargs)
        else:
            run_one = functools.partial(_run_one_worker, self.kernel, state_tmpl, self._jit_chi2, self._grad_chi2, kwargs)
            raw = _pool_map(self.mpicomm, run_one, list(starts_rescaled))

        profiles = self._merge_and_transform([_state_to_profiles(state, self.varied_params) for state in raw])
        self._add_derived(profiles)

        # Populate profiles.start with starting points in original space.
        # Only include starts for runs that produced a best-fit result.
        if profiles is not None and profiles.best is not None:
            successful_starts = np.array([
                s for state, s in zip(raw, starts_rescaled)
                if state.best is not None
            ])
            if successful_starts.size > 0:
                starts_orig = np.asarray(self.conditioner.forward(successful_starts))
                start_dict = {}
                for name, param in zip(self.varied_params.names(), self.varied_params):
                    slc  = self._param_slices[name]
                    vals = starts_orig[:, slc]  # (nruns, flat_size_of_param)
                    if param.shape:
                        start_dict[name] = vals.reshape((len(successful_starts),) + param.shape)
                    else:
                        start_dict[name] = vals[:, 0]  # (nruns,)
                profiles.start = start_dict

        self.profiles = (profiles if self.profiles is None
                         else Profiles.concatenate([self.profiles, profiles]))
        if self.output_fn is not None and self.mpicomm.rank == 0:
            self.profiles.write(self.output_fn)
        return self.profiles

    def covariance(self, method='jax', step=0.3, niterations=2, **kwargs):
        """Estimate parameter covariance at the best-fit point.

        Updates ``error`` in ``self.profiles`` and stores the full matrix in ``self.profiles.attrs['covariance']``.

        Parameters
        ----------
        method : str, default='jax'
            ``'jax'``: ``jax.hessian`` of :math:`\\chi^2`. ``'finite'``: central finite differences with steps of
            ``step`` times the parameter errors -- for a :math:`\\chi^2` that is rough at small steps, e.g. an emulator
            whose output carries rounding noise, where an analytic or small-step Hessian picks up the noise
            (measured on comet: Minuit's HESSE errors 2-4 times too small).
        step : float, default=0.3
            For ``method='finite'``: finite-difference step, in units of each parameter's error.
        niterations : int, default=2
            For ``method='finite'``: the first pass steps on the errors already in ``self.profiles`` (Minuit's, after
            :meth:`maximize`), each further pass on the errors of the previous one.
        """
        if self.profiles is None or self.profiles.best is None:
            self.maximize()

        argmax = int(np.argmax(self.profiles.logpdf))
        # Build best_orig as a flat vector of shape (flat_size,)
        best_orig = np.concatenate([
            np.asarray(self.profiles.best[name][argmax]).ravel()
            for name in self.varied_params.names()
        ])
        best_rescaled = np.asarray(self.conditioner.inverse(best_orig))

        if method == 'jax':
            # Hessian of χ² w.r.t. conditioned params via JAX
            hessian = np.asarray(jax.hessian(self._jit_chi2)(best_rescaled))
        elif method == 'finite':
            hessian = self._finite_difference_hessian(best_orig, best_rescaled, argmax, step=step, niterations=niterations)
        else:
            raise ValueError(f"method must be 'jax' or 'finite', got {method!r}")

        try:
            cov_rescaled = np.linalg.inv(0.5 * hessian)
        except np.linalg.LinAlgError:
            self.logger.warning('Hessian inversion failed; covariance set to NaN.')
            cov_rescaled = np.full((self._flat_size, self._flat_size), np.nan)

        # cov_orig = J cov_r J^T, J = dx/dz at the best fit (affine: the scales, or the Cholesky factor)
        cov_orig = self.conditioner.covariance_to_original(cov_rescaled, best_rescaled)
        nruns      = self.profiles.nruns

        error_dict = _build_error_from_cov(cov_orig, self.varied_params)
        if self.profiles.error is None:
            self.profiles.error = {name: np.tile(err, (nruns,) + (1,) * (err.ndim - 1))
                                   for name, err in error_dict.items()}
        else:
            for name, err in error_dict.items():
                self.profiles.error[name] = np.tile(err, (nruns,) + (1,) * (err.ndim - 1))

        # Store full covariance as a Covariance object in the dedicated slot.
        # Clone params with value = best-fit so that Covariance.center returns the best-fit point.
        from ..samples import Covariance
        best_params = []
        for param in self.varied_params:
            best_val = self.profiles.best[param.name][argmax]
            best_params.append(param.clone(value=best_val))
        self.profiles.covariance = Covariance(cov_orig, params=best_params)

        if self.output_fn is not None and self.mpicomm.rank == 0:
            self.profiles.write(self.output_fn)
        return self.profiles

    def _finite_difference_hessian(self, best_orig, best_rescaled, argmax, step=0.3, niterations=2):
        """Central finite-difference Hessian of χ² w.r.t. conditioned params at *best_rescaled*, with steps of *step*
        times the errors, refined *niterations* times (see :meth:`covariance`)."""
        nparams = best_rescaled.size
        # first-pass errors in conditioned space: those in self.profiles (Minuit's), mapped through the conditioner
        error_orig = None
        if self.profiles.error is not None:
            error_orig = np.concatenate([np.asarray(self.profiles.error[name][argmax]).ravel() for name in self.varied_params.names()])
        error_rescaled = np.ones(nparams)
        if error_orig is not None:
            for param_idx in range(nparams):
                if np.isfinite(error_orig[param_idx]) and error_orig[param_idx] > 0.:
                    shifted = best_orig.copy()
                    shifted[param_idx] += error_orig[param_idx]
                    error_rescaled[param_idx] = np.linalg.norm(np.asarray(self.conditioner.inverse(shifted)) - best_rescaled)

        def chi2(values):
            return float(self._jit_chi2(values))

        chi2_center = chi2(best_rescaled)
        for iteration in range(niterations):
            steps = step * error_rescaled
            hessian = np.zeros((nparams, nparams))
            for param_idx in range(nparams):
                shift = np.zeros(nparams)
                shift[param_idx] = steps[param_idx]
                hessian[param_idx, param_idx] = (chi2(best_rescaled + shift) - 2. * chi2_center + chi2(best_rescaled - shift)) / steps[param_idx]**2
                for other_idx in range(param_idx + 1, nparams):
                    other_shift = np.zeros(nparams)
                    other_shift[other_idx] = steps[other_idx]
                    corners = [chi2(best_rescaled + shift + other_shift), chi2(best_rescaled + shift - other_shift),
                               chi2(best_rescaled - shift + other_shift), chi2(best_rescaled - shift - other_shift)]
                    hessian[param_idx, other_idx] = hessian[other_idx, param_idx] = \
                        (corners[0] - corners[1] - corners[2] + corners[3]) / (4. * steps[param_idx] * steps[other_idx])
            if not np.all(np.isfinite(hessian)):
                self.logger.warning('Non-finite chi2 in the finite-difference Hessian (a step crossed a bound?).')
                break
            try:
                error_new = np.sqrt(np.diag(np.linalg.inv(0.5 * hessian)))
            except np.linalg.LinAlgError:
                break
            valid = np.isfinite(error_new) & (error_new > 0.)
            error_rescaled = np.where(valid, error_new, error_rescaled)
        return hessian

    def interval(self, params=None, cl=1, niterations=1, xtol=1e-3, **kwargs):
        """Compute 1-D confidence intervals via profile-likelihood bisection.

        For each requested scalar parameter, fixes it at a sequence of trial
        values and maximises over the remaining parameters, then uses
        :func:`scipy.optimize.root_scalar` to locate the two points where
        :math:`\\Delta\\chi^2 = cl^2`. With a vectorized kernel (e.g. ``JaxMigrad()``),
        all the parameters and both sides are solved at once instead, by rounds of
        points inside each bracket (:meth:`_vectorized_crossings`).

        The result is stored in ``self.profiles.interval`` as
        ``interval[name] = (lo_offset, hi_offset)`` — offsets from the
        best-fit value, each with shape ``(1,)``.

        Parameters
        ----------
        params : str or list of str, optional
            Scalar parameters to compute intervals for.
            Defaults to all varied scalar parameters.
        cl : float
            Confidence level expressed as a number of Gaussian sigmas
            (e.g. ``1`` for 68 %, ``2`` for 95 %).  If ``0 < cl < 1`` the
            value is interpreted as a probability and converted internally.
        niterations : int
            Number of independent optimizer restarts per evaluation.
        xtol : float
            Convergence tolerance for the bisection (in sigma-equivalent units).
        **kwargs
            Forwarded to ``_maximize_one``.
        """
        if self.conditioner.is_mixing:
            raise ValueError(
                'interval() is not supported when the conditioner mixes parameter dimensions '
                '(AffineConditioner with rescale="full" and a non-diagonal covariance). '
                'Use AffineConditioner(rescale="diag") instead.')

        if 0. < cl < 1.:
            from scipy import stats
            cl = float(stats.chi2(df=1).ppf(cl)) ** 0.5   # probability → sigma

        # ── resolve params ────────────────────────────────────────────────
        if params is None:
            param_names = [name for name in self.varied_params.names()
                           if not self.varied_params[name].shape]
        elif isinstance(params, str):
            param_names = [params]
        else:
            param_names = list(params)

        for name in param_names:
            if self.varied_params[name].shape:
                raise ValueError(
                    f'interval() only supports scalar parameters; '
                    f'{name!r} has shape {self.varied_params[name].shape}.'
                )

        if self.profiles is None or self.profiles.best is None:
            self.maximize()
        if self.profiles.covariance is None:
            self.covariance()

        argmax = int(np.argmax(self.profiles.logpdf))
        lp_max = float(self.profiles.logpdf[argmax])

        # Best-fit in rescaled space (needed by _interval_one)
        best_orig = np.concatenate([
            np.asarray(self.profiles.best[name][argmax]).ravel()
            for name in self.varied_params.names()
        ])
        center_r = np.asarray(self.conditioner.inverse(best_orig))

        cov_orig = np.asarray(self.profiles.covariance.value)
        interval_dict = {}

        if self.kernel.vectorized:
            # every parameter and both sides at once: the crossings of each half-line from the best fit, in steps of its sigma
            prior_bounds = self.conditioner.prior_bounds()
            flat_indices = [self._param_slices[name].start for name in param_names]
            jacobian_center = self.conditioner.jacobian(center_r)
            sigmas_r = [float(np.sqrt(max(cov_orig[flat_pidx, flat_pidx], 0.))) / abs(float(jacobian_center[flat_pidx, flat_pidx])) for flat_pidx in flat_indices]
            problem_indices = np.array([[flat_pidx] for flat_pidx in flat_indices for sign in (-1, 1)])
            origins = center_r[problem_indices]
            directions = np.array([[sign * sigma_r] for sigma_r in sigmas_r for sign in (-1, 1)])
            lower_limits, upper_limits = prior_bounds[problem_indices, 0], prior_bounds[problem_indices, 1]
            roots = self._vectorized_crossings(problem_indices, origins, directions, lower_limits, upper_limits, cl ** 2, lp_max, niterations, xtol, **kwargs)
            points = np.clip(origins + roots[:, None] * directions, lower_limits, upper_limits)[:, 0]
            offsets = [float(self.conditioner.forward_coordinate(point, flat_pidx)) - float(self.conditioner.forward_coordinate(center_r[flat_pidx], flat_pidx))
                       if np.isfinite(point) else np.nan for point, flat_pidx in zip(points, problem_indices[:, 0])]
            for name_index, name in enumerate(param_names):
                interval_dict[name] = (np.array([offsets[2 * name_index]]), np.array([offsets[2 * name_index + 1]]))
            param_names = []

        for name in param_names:
            flat_pidx = self._param_slices[name].start

            # Standard deviation in conditioned space
            cov_orig_ii = float(cov_orig[flat_pidx, flat_pidx])
            slope       = abs(float(self.conditioner.jacobian(center_r)[flat_pidx, flat_pidx]))
            sigma_r     = float(np.sqrt(max(cov_orig_ii, 0.))) / slope

            scan_ctx = self._build_scan_setup([flat_pidx])
            lo_off, hi_off = self._interval_one(
                name, flat_pidx, center_r, sigma_r, lp_max,
                scan_ctx, cl, xtol, niterations, **kwargs,
            )
            interval_dict[name] = (np.array([lo_off]), np.array([hi_off]))

        if self.profiles.interval is None:
            self.profiles.interval = interval_dict
        else:
            self.profiles.interval.update(interval_dict)

        if self.output_fn is not None and self.mpicomm.rank == 0:
            self.profiles.write(self.output_fn)
        return self.profiles

    def contour(self, params=None, cl=1, niterations=1, size=50, xtol=1e-3, **kwargs):
        """Compute 2-D profile-likelihood contours.

        For each requested pair of scalar parameters, sweeps angles around
        the best-fit Gaussian ellipse and uses
        :func:`scipy.optimize.root_scalar` at each angle to find the contour
        radius where :math:`\\Delta\\chi^2_\\text{2D} = \\text{factor}`. With a vectorized
        kernel (e.g. ``JaxMigrad()``), all the pairs and angles are solved at once instead
        (:meth:`_vectorized_crossings`).

        Results are stored in ``self.profiles.contour[cl][(name1, name2)]``
        as ``(x1_arr, x2_arr)`` — closed contour curves in original parameter
        space, shape ``(size + 1,)`` each.

        Parameters
        ----------
        params : optional
            How to specify parameter pairs:

            * ``None`` — all unique pairs of varied scalar parameters.
            * list of str — all unique pairs drawn from that list.
            * list of 2-tuples — those specific pairs.

        cl : float
            Confidence level in sigma units (``cl >= 1``) or as a probability
            (``0 < cl < 1``).
        niterations : int
            Optimizer restarts per evaluation.
        size : int
            Number of angles sampled around the contour.
        xtol : float
            Bisection tolerance (in ellipse-radius units).
        **kwargs
            Forwarded to ``_maximize_one``.
        """
        if self.conditioner.is_mixing:
            raise ValueError(
                'contour() is not supported when the conditioner mixes parameter dimensions '
                '(AffineConditioner with rescale="full" and a non-diagonal covariance). '
                'Use AffineConditioner(rescale="diag") instead.')

        from scipy import stats

        if 0. < cl < 1.:
            cl = float(stats.chi2(df=1).ppf(cl)) ** 0.5   # probability → sigma

        # Δχ² threshold for 2 degrees of freedom at the equivalent sigma level
        factor_2d = float(stats.chi2(df=2).ppf(stats.chi2(df=1).cdf(cl ** 2)))

        # ── resolve param pairs ───────────────────────────────────────────
        if params is None:
            scalar_names = [name for name in self.varied_params.names()
                            if not self.varied_params[name].shape]
            param_pairs = [
                (scalar_names[idx1], scalar_names[idx2])
                for idx1 in range(len(scalar_names))
                for idx2 in range(idx1 + 1, len(scalar_names))
            ]
        else:
            params_list = list(params)
            if params_list and isinstance(params_list[0], (list, tuple)):
                param_pairs = [(str(p1), str(p2)) for p1, p2 in params_list]
            else:
                str_names = [p if isinstance(p, str) else p.name for p in params_list]
                param_pairs = [
                    (str_names[idx1], str_names[idx2])
                    for idx1 in range(len(str_names))
                    for idx2 in range(idx1 + 1, len(str_names))
                ]

        for name1, name2 in param_pairs:
            for name in (name1, name2):
                if self.varied_params[name].shape:
                    raise ValueError(
                        f'contour() only supports scalar parameters; '
                        f'{name!r} has shape {self.varied_params[name].shape}.'
                    )

        if self.profiles is None or self.profiles.best is None:
            self.maximize()
        if self.profiles.covariance is None:
            self.covariance()

        argmax = int(np.argmax(self.profiles.logpdf))
        lp_max = float(self.profiles.logpdf[argmax])

        best_orig = np.concatenate([
            np.asarray(self.profiles.best[name][argmax]).ravel()
            for name in self.varied_params.names()
        ])
        center_r = np.asarray(self.conditioner.inverse(best_orig))
        cov_orig = np.asarray(self.profiles.covariance.value)

        contour_pairs = {}
        if self.kernel.vectorized:
            # every pair and angle at once: the crossings of each half-line from the best fit along the Gaussian ellipse, as _contour_one
            prior_bounds = self.conditioner.prior_bounds()
            jacobian_center = self.conditioner.jacobian(center_r)
            angles = np.linspace(-np.pi, np.pi, size, endpoint=False)
            problem_indices, directions = [], []
            for name1, name2 in param_pairs:
                pair_indices = [self._param_slices[name1].start, self._param_slices[name2].start]
                scales = np.abs(np.array([jacobian_center[flat_idx, flat_idx] for flat_idx in pair_indices]))
                eigenvalues, eigenvectors = np.linalg.eigh(cov_orig[np.ix_(pair_indices, pair_indices)] / np.outer(scales, scales))
                semi_axes = np.sqrt(np.maximum(eigenvalues * factor_2d, 0.))
                for angle in angles:
                    problem_indices.append(pair_indices)
                    directions.append(eigenvectors @ (semi_axes * np.array([np.cos(angle), np.sin(angle)])))
            problem_indices, directions = np.array(problem_indices), np.array(directions)
            origins = center_r[problem_indices]
            lower_limits, upper_limits = prior_bounds[problem_indices, 0], prior_bounds[problem_indices, 1]
            roots = self._vectorized_crossings(problem_indices, origins, directions, lower_limits, upper_limits, factor_2d, lp_max, niterations, xtol, **kwargs)
            points = np.clip(origins + roots[:, None] * directions, lower_limits, upper_limits)
            for pair_index, (name1, name2) in enumerate(param_pairs):
                pair_points = []
                for problem_index in range(pair_index * size, (pair_index + 1) * size):
                    point, (flat_idx1, flat_idx2) = points[problem_index], problem_indices[problem_index]
                    pair_points.append((float(self.conditioner.forward_coordinate(point[0], flat_idx1)), float(self.conditioner.forward_coordinate(point[1], flat_idx2)))
                                       if np.all(np.isfinite(point)) else (np.nan, np.nan))
                pair_points.append(pair_points[0])
                contour_points = np.array(pair_points).T
                contour_pairs[(name1, name2)] = (contour_points[0], contour_points[1])
            param_pairs = []

        for name1, name2 in param_pairs:
            flat_idx1 = self._param_slices[name1].start
            flat_idx2 = self._param_slices[name2].start

            # 2×2 covariance in conditioned space
            jac_center = self.conditioner.jacobian(center_r)
            scale_2   = np.abs(np.array([jac_center[flat_idx1, flat_idx1], jac_center[flat_idx2, flat_idx2]]))
            cov_r_2x2 = (cov_orig[np.ix_([flat_idx1, flat_idx2], [flat_idx1, flat_idx2])]
                         / np.outer(scale_2, scale_2))

            scan_ctx = self._build_scan_setup([flat_idx1, flat_idx2])
            x1_arr, x2_arr = self._contour_one(
                name1, name2, flat_idx1, flat_idx2,
                center_r, cov_r_2x2, lp_max,
                scan_ctx, factor_2d, size, xtol, niterations, **kwargs,
            )
            contour_pairs[(name1, name2)] = (x1_arr, x2_arr)

        if self.profiles.contour is None:
            self.profiles.contour = {cl: contour_pairs}
        elif cl not in self.profiles.contour:
            self.profiles.contour[cl] = contour_pairs
        else:
            self.profiles.contour[cl].update(contour_pairs)

        if self.output_fn is not None and self.mpicomm.rank == 0:
            self.profiles.write(self.output_fn)
        return self.profiles

    def profile(self, params=None, grid=None, size=30, cl=2, niterations=1, **kwargs):
        """Compute 1-D profile likelihoods.

        Only scalar parameters are supported.

        Scan points are processed sequentially to allow warm-starting of the
        inner maximisation; with a vectorized kernel (e.g. ``JaxMigrad()``) they
        are optimised all at once instead, each started from the best fit.

        Parameters
        ----------
        params : str or list[str], optional
            Parameters to profile.  Defaults to all varied scalar parameters.
        grid : array_like or list, optional
            Explicit scan values in *original* space (one per parameter).
        size : int or list[int]
            Number of scan points (ignored when *grid* is given).
        cl : float or list[float]
            Half-width of the scan in units of the parameter error.
        niterations : int
            Restarts per scan point (to reduce chance of local minima).
        """
        if self.conditioner.is_mixing:
            raise ValueError(
                'profile() is not supported when the conditioner mixes parameter dimensions '
                '(AffineConditioner with rescale="full" and a non-diagonal covariance). '
                'Use AffineConditioner(rescale="diag") instead.')

        if self.profiles is None or self.profiles.best is None:
            self.maximize()
        if self.profiles.error is None:
            self.covariance()

        all_names = self.varied_params.names()
        param_names, grids, sizes, cls_ = _parse_profile_args(params, grid, size, cl, all_names)

        # Profile likelihood is only defined for scalar parameters.
        for pname in param_names:
            param = self.varied_params[pname]
            if param.shape:
                raise ValueError(
                    f'profile() only supports scalar parameters; '
                    f'{pname!r} has shape {param.shape}.'
                )

        argmax    = int(np.argmax(self.profiles.logpdf))
        profile_results = {}

        for pname, grid_vals, npoints, cl_val in zip(param_names, grids, sizes, cls_):
            flat_pidx = self._param_slices[pname].start  # flat index of this scalar param
            scan = _build_1d_grid(pname, flat_pidx, grid_vals, npoints, cl_val, argmax, self.profiles, self.varied_params)

            scan_r = np.asarray(self.conditioner.inverse_coordinate(scan, flat_pidx))
            fixed_points_r  = scan_r.reshape(-1, 1)
            logposteriors   = self._scan([flat_pidx], fixed_points_r, niterations, **kwargs)
            profile_results[pname] = (scan, logposteriors)

        if self.profiles.profile is None:
            self.profiles.profile = {}
        self.profiles.profile.update(profile_results)

        if self.output_fn is not None and self.mpicomm.rank == 0:
            self.profiles.write(self.output_fn)
        return self.profiles

    def grid(self, params=None, grid=None, size=10, cl=2, niterations=1, **kwargs):
        """Compute best-fit log-posterior on a multi-dimensional parameter grid.

        Only scalar parameters are supported.

        Parameters
        ----------
        params : list[str], optional
            Parameters spanning the grid.
        grid : list of array_like, optional
            Explicit scan values per parameter in *original* space.
        size, cl : int/float or list thereof
        niterations : int
        """
        if self.profiles is None or self.profiles.best is None:
            self.maximize()
        if self.profiles.error is None:
            self.covariance()

        all_names = self.varied_params.names()
        param_names, grids, sizes, cls_ = _parse_profile_args(params, grid, size, cl, all_names)

        # Grid is only defined for scalar parameters.
        for pname in param_names:
            param = self.varied_params[pname]
            if param.shape:
                raise ValueError(
                    f'grid() only supports scalar parameters; '
                    f'{pname!r} has shape {param.shape}.'
                )

        flat_grid_idx = [self._param_slices[name].start for name in param_names]
        argmax        = int(np.argmax(self.profiles.logpdf))
        grids1d = [
            _build_1d_grid(pname, flat_pidx, grid_vals, npoints, cl_val, argmax, self.profiles, self.varied_params)
            for pname, flat_pidx, grid_vals, npoints, cl_val
            in zip(param_names, flat_grid_idx, grids, sizes, cls_)
        ]
        mesh       = np.meshgrid(*grids1d, indexing='ij')
        grid_shape = mesh[0].shape
        flat_pts   = np.column_stack([m.ravel() for m in mesh])  # (N, n_grid)

        # Condition fixed points (vectorised over all grid points)
        fixed_points_r  = np.column_stack([self.conditioner.inverse_coordinate(flat_pts[:, grid_idx], flat_idx)
                                           for grid_idx, flat_idx in enumerate(flat_grid_idx)])  # (N, n_grid)

        lp_grid = self._scan(flat_grid_idx, fixed_points_r, niterations, **kwargs).reshape(grid_shape)

        if self.profiles.grid is None:
            self.profiles.grid = {}
        self.profiles.grid.update({
            'params':  param_names,
            'grids':   [dim_grid.tolist() for dim_grid in grids1d],
            'logpdf':  lp_grid,
        })

        if self.output_fn is not None and self.mpicomm.rank == 0:
            self.profiles.write(self.output_fn)
        return self.profiles

    # ── helpers ───────────────────────────────────────────────────────────────

    def _build_scan_setup(self, fixed_flat_idx):
        """Precompute a reusable scan context for the given fixed flat indices.

        The context holds pre-built JIT functions, parameter collections, and
        index arrays so that ``_scan_single`` can be called repeatedly without
        recompilation.

        Parameters
        ----------
        fixed_flat_idx : list of int
            Flat-vector indices of the parameters to hold fixed.

        Returns
        -------
        dict
            Keys: ``free_params``, ``free_flat_idx``, ``free_idx_arr``,
            ``fixed_idx_arr``, ``flat_bounds_free``, ``flat_proposals_free``,
            ``jit_chi2_fixed``, ``grad_chi2_fixed``.
        """
        flat_size      = self._flat_size
        fixed_flat_set = set(fixed_flat_idx)
        free_flat_idx  = [k for k in range(flat_size) if k not in fixed_flat_set]

        # Free parameters: those whose every flat element is free.
        free_params = VariableCollection()
        for param in self.varied_params:
            slc = self._param_slices[param.name]
            if set(range(slc.start, slc.stop)) <= set(free_flat_idx):
                free_params.set(param)

        fixed_idx_arr = np.array(fixed_flat_idx, dtype=int)
        free_idx_arr  = np.array(free_flat_idx,  dtype=int) if free_flat_idx else np.array([], dtype=int)

        all_bounds, all_proposals = self._conditioned_bounds_and_proposals()
        flat_bounds_free    = [all_bounds[k]    for k in free_flat_idx]
        flat_proposals_free = [all_proposals[k] for k in free_flat_idx]

        jit_chi2_fixed = grad_chi2_fixed = None
        if free_flat_idx:
            def chi2_2arg(x_free, point_r):
                full = jnp.zeros(flat_size).at[free_idx_arr].set(x_free).at[fixed_idx_arr].set(point_r)
                return self._chi2_rescaled(full)
            jit_chi2_fixed, grad_chi2_fixed = _jit_and_grad(chi2_2arg, with_gradient=self.kernel.with_gradient)

        return dict(
            free_params=free_params,
            free_flat_idx=free_flat_idx,
            free_idx_arr=free_idx_arr,
            fixed_idx_arr=fixed_idx_arr,
            flat_bounds_free=flat_bounds_free,
            flat_proposals_free=flat_proposals_free,
            jit_chi2_fixed=jit_chi2_fixed,
            grad_chi2_fixed=grad_chi2_fixed,
        )

    def _scan_single(self, scan_ctx, fixed_value_r, niterations, last_free=None, **kwargs):
        """Optimise the free parameters for one fixed-point evaluation.

        Parameters
        ----------
        scan_ctx : dict
            Context returned by :meth:`_build_scan_setup`.
        fixed_value_r : array_like, shape ``(n_fixed,)``
            Rescaled values of the fixed parameters at this scan point.
        niterations : int
            Number of independent optimizer restarts.
        last_free : np.ndarray or None
            Previous best free-parameter vector used for warm-starting.

        Returns
        -------
        best_lp : float
            Best log-posterior found.
        best_free : np.ndarray or None
            Flat free-parameter vector at the best-fit (for warm-starting the
            next call), or ``None`` when there are no free parameters.
        """
        if not scan_ctx['free_flat_idx']:
            # All parameters fixed — direct chi2 evaluation, no optimisation.
            full_r = jnp.zeros(self._flat_size).at[scan_ctx['fixed_idx_arr']].set(jnp.asarray(fixed_value_r))
            return float(-0.5 * self._jit_chi2(full_r)), None

        point_r_jnp = jnp.asarray(fixed_value_r)
        chi2_fn = lambda x_free, _pt=point_r_jnp: scan_ctx['jit_chi2_fixed'](x_free, _pt)
        grad_fn = ((lambda x_free, _pt=point_r_jnp: scan_ctx['grad_chi2_fixed'](x_free, _pt))
                   if scan_ctx['grad_chi2_fixed'] is not None else None)

        full_starts = self._get_starts(niterations)
        starts_free = full_starts[:, scan_ctx['free_idx_arr']]
        if last_free is not None:
            # Warm-start: small perturbations around previous best
            spread      = (starts_free - starts_free.mean(axis=0)) * 0.1
            starts_free = spread + last_free[None, :]

        state_tmpl = ProfilerState(
            start=starts_free[0],  # placeholder; replaced per start
            bounds=scan_ctx['flat_bounds_free'],
            proposals=scan_ctx['flat_proposals_free'],
            fast=True,
        )

        best_lp   = -np.inf
        best_free = None
        for start in starts_free:
            state = dataclasses.replace(state_tmpl, start=start)
            state = self.kernel.run(state, chi2_fn, grad=grad_fn, **kwargs)
            if state.logpdf is not None:
                lp = float(state.logpdf)
                if lp > best_lp:
                    best_lp = lp
                    best_free = state.best

        return best_lp, best_free

    def _scan(self, fixed_flat_idx, fixed_points_r, niterations, **kwargs):
        """Maximise over free parameters at every point in a parameter scan.

        This is the common inner loop shared by :meth:`profile` and
        :meth:`grid`.  Fixed parameters are held constant at the flat-element
        indices *fixed_flat_idx*; the remaining elements are optimised.

        A single ``chi2_2arg(x_free, point_r)`` is JIT-compiled once using
        JAX scatter, so there is no per-scan-point recompilation.

        Parameters
        ----------
        fixed_flat_idx : list of int
            Flat-vector indices of the fixed elements.
        fixed_points_r : array_like, shape ``(n_points, n_fixed)``
            Rescaled values of the fixed elements at each scan point.
        niterations : int
            Number of independent restarts per scan point.

        Returns
        -------
        np.ndarray, shape ``(n_points,)``
            Best-fit log-posterior at each scan point.
        """
        fixed_points_r = np.asarray(fixed_points_r)
        if self.kernel.vectorized:
            return self._vectorized_scan(np.tile(fixed_flat_idx, (len(fixed_points_r), 1)), fixed_points_r, niterations, **kwargs)
        scan_ctx       = self._build_scan_setup(fixed_flat_idx)

        last_best_free = None
        logposteriors  = []
        for point_r in fixed_points_r:
            lp, last_best_free = self._scan_single(scan_ctx, point_r, niterations, last_best_free, **kwargs)
            logposteriors.append(lp)
        return np.array(logposteriors)

    def _run_vectorized(self, states, chi2, args=(), **kwargs):
        """Run the optimisations of *states* with a vectorized kernel: one batch per MPI rank (round-robin), gathered back in order.

        Parameters
        ----------
        states : list of ProfilerState
        chi2 : callable
            ``chi2(x_rescaled, *arguments)``, as :meth:`Kernel.run_batch` takes it.
        args : tuple of arrays, default=()
            Further arguments of *chi2*, one row per state.

        Returns
        -------
        list of ProfilerState
        """
        nbatches = min(self.mpicomm.size, len(states))
        batches = [np.arange(batch_index, len(states), nbatches) for batch_index in range(nbatches)]

        def run_batch(batch):
            return self.kernel.run_batch([states[index] for index in batch], chi2, args=tuple(np.asarray(argument)[batch] for argument in args), **kwargs)

        output = [None] * len(states)
        for batch, batch_states in zip(batches, _pool_map(self.mpicomm, run_batch, batches)):
            for index, state in zip(batch, batch_states):
                output[index] = state
        return output

    def _vectorized_scan(self, fixed_indices, fixed_values, niterations, **kwargs):
        """Best-fit log-posterior with the flat elements *fixed_indices* held at *fixed_values*, at all the points at once (vectorized kernel).

        Every point starts from the free parameters of the best fit; with *niterations* > 1, the other starts are spread around it as the
        warm starts of the sequential scan.

        Parameters
        ----------
        fixed_indices : array_like of int, shape ``(npoints, nfixed)``
            Flat indices of the fixed elements, at each point.
        fixed_values : array_like, shape ``(npoints, nfixed)``
            Their rescaled values.
        niterations : int
            Number of starts per point.

        Returns
        -------
        np.ndarray, shape ``(npoints,)``
        """
        fixed_indices = np.atleast_2d(np.asarray(fixed_indices, dtype=int))
        fixed_values = np.atleast_2d(np.asarray(fixed_values, dtype='f8'))
        npoints, nfixed = fixed_indices.shape
        flat_size = self._flat_size
        if nfixed == flat_size:
            # all the parameters fixed: the chi2 only
            full = np.zeros((npoints, flat_size))
            np.put_along_axis(full, fixed_indices, fixed_values, axis=1)
            return -0.5 * np.asarray(jax.vmap(self._jit_chi2)(jnp.asarray(full)))
        if nfixed not in self._vectorized_chi2:

            def chi2_fixed(x_free, indices, values):
                # the free elements fill the other positions, in increasing order
                positions = jnp.arange(flat_size)
                matches = positions[:, None] == indices[None, :]
                rank = jnp.sum(indices[None, :] < positions[:, None], axis=1)
                free_values = x_free[jnp.clip(positions - rank, 0, flat_size - nfixed - 1)]
                return self._chi2_rescaled(jnp.where(jnp.any(matches, axis=1), values[jnp.argmax(matches, axis=1)], free_values))

            self._vectorized_chi2[nfixed] = chi2_fixed
        argmax = int(np.argmax(self.profiles.logpdf))
        best_r = np.asarray(self.conditioner.inverse(np.concatenate([np.ravel(self.profiles.best[name][argmax]) for name in self.varied_params.names()])))
        all_bounds, all_proposals = self._conditioned_bounds_and_proposals()
        draws = self._get_starts(niterations) if niterations > 1 else np.zeros((1, flat_size))
        spreads = 0.1 * (draws - draws.mean(axis=0))
        states = []
        for point_index in range(npoints):
            free = np.setdiff1d(np.arange(flat_size), fixed_indices[point_index])
            for iteration in range(niterations):
                states.append(ProfilerState(start=best_r[free] + (spreads[iteration][free] if iteration else 0.), bounds=[all_bounds[index] for index in free],
                                            proposals=[all_proposals[index] for index in free], fast=True))
        args = (np.repeat(fixed_indices, niterations, axis=0), np.repeat(fixed_values, niterations, axis=0))
        states = self._run_vectorized(states, self._vectorized_chi2[nfixed], args, **kwargs)
        logpdf = np.array([-np.inf if state.logpdf is None else float(state.logpdf) for state in states]).reshape(npoints, niterations)
        return logpdf.max(axis=1)

    def _vectorized_crossings(self, fixed_indices, origins, directions, lower_limits, upper_limits, threshold, lp_max, niterations, xtol, **kwargs):
        """For each problem, the smallest z > 0 where the profile chi2 along ``origins + z directions`` (clipped to the limits) rises by
        *threshold* above the best fit: the crossings of :meth:`interval` and :meth:`contour`, for all the problems at once (vectorized kernel).

        A grid of z up to 8 brackets each crossing (with z = 0, the best fit, below it); rounds of 7 points inside every bracket wider than
        *xtol* narrow them, each round one call of :meth:`_vectorized_scan` for all the problems; the crossing is then the linear
        interpolation in its bracket. As the sequential bisection, the crossing is set to 8 where the chi2 has not risen at z = 8.

        Parameters
        ----------
        fixed_indices : array of int, shape ``(nproblems, nfixed)``
            Flat indices of the fixed elements.
        origins, directions, lower_limits, upper_limits : arrays, shape ``(nproblems, nfixed)``
            The half-lines and their limits, in rescaled space.
        threshold : float
            Rise of chi2 at the crossing.
        lp_max : float
            Log-posterior at the best fit.
        niterations : int
            Number of starts per point.
        xtol : float
            Width of the brackets at which the rounds stop, in units of z.

        Returns
        -------
        np.ndarray, shape ``(nproblems,)``
        """
        nproblems = len(origins)

        def rise(problems, z):
            points = np.clip(origins[problems] + z[:, None] * directions[problems], lower_limits[problems], upper_limits[problems])
            values = -2. * (self._vectorized_scan(fixed_indices[problems], points, niterations, **kwargs) - lp_max) - threshold
            # not finite (the chi2 is infinite there): above
            return np.where(np.isnan(values), np.inf, values)

        grid = np.array([0., 1. / 64., 1. / 32., 1. / 16., 1. / 8., 1. / 4., 1. / 2., 3. / 4., 1., 1.25, 1.5, 2., 2.5, 3., 4., 5., 6., 8.])
        values = np.column_stack([np.full(nproblems, -threshold),
                                  rise(np.repeat(np.arange(nproblems), grid.size - 1), np.tile(grid[1:], nproblems)).reshape(nproblems, grid.size - 1)])
        above = values > 0.
        first = np.argmax(above, axis=1)
        roots = np.full(nproblems, 8.)
        bracketed = np.flatnonzero(above.any(axis=1))
        low, high = grid[first[bracketed] - 1], grid[first[bracketed]]
        low_values, high_values = values[bracketed, first[bracketed] - 1], values[bracketed, first[bracketed]]
        fractions = np.arange(1, 8) / 8.
        while True:
            wide = np.flatnonzero(high - low > xtol)
            if not wide.size:
                break
            nodes = low[wide, None] + fractions[None, :] * (high - low)[wide, None]
            node_values = rise(np.repeat(bracketed[wide], fractions.size), nodes.ravel()).reshape(wide.size, fractions.size)
            nodes = np.column_stack([low[wide], nodes, high[wide]])
            node_values = np.column_stack([low_values[wide], node_values, high_values[wide]])
            first_above = np.argmax(node_values > 0., axis=1)
            rows = np.arange(wide.size)
            low[wide], high[wide] = nodes[rows, first_above - 1], nodes[rows, first_above]
            low_values[wide], high_values[wide] = node_values[rows, first_above - 1], node_values[rows, first_above]
        weights = np.where(np.isfinite(high_values), -low_values / np.where(np.isfinite(high_values), high_values - low_values, 1.), 0.5)
        roots[bracketed] = low + np.clip(weights, 0., 1.) * (high - low)
        return roots

    def _interval_one(self, name, flat_pidx, center_r, sigma_r, lp_max,
                      scan_ctx, cl, xtol, niterations, **kwargs):
        """Find the 1-D confidence interval for one scalar parameter.

        Uses bisection (:func:`scipy.optimize.root_scalar`) to locate the two
        :math:`\\Delta\\chi^2 = cl^2` crossing points on either side of the
        best-fit.

        Parameters
        ----------
        name : str
        flat_pidx : int
            Index into the flat parameter vector.
        center_r : np.ndarray, shape ``(flat_size,)``
            Best-fit in rescaled space.
        sigma_r : float
            Standard deviation of this parameter in rescaled space.
        lp_max : float
            Log-posterior at the best-fit.
        scan_ctx : dict
            Context from :meth:`_build_scan_setup` with this param fixed.
        cl : float
            Sigma level.
        xtol : float
            Bisection tolerance in sigma units.
        niterations : int

        Returns
        -------
        lo_offset, hi_offset : float
            Offsets from best-fit in *original* space.
            Typically ``lo_offset < 0 < hi_offset``.
        """
        from scipy.optimize import root_scalar

        factor       = cl ** 2
        center_val_r = float(center_r[flat_pidx])
        center_orig  = float(self.conditioner.forward_coordinate(center_val_r, flat_pidx))

        prior_bounds = self.conditioner.prior_bounds()
        lim_lo_r, lim_hi_r = float(prior_bounds[flat_pidx, 0]), float(prior_bounds[flat_pidx, 1])

        def _get_point_r(z):
            """Rescaled param value at normalized displacement z."""
            x = center_val_r + z * sigma_r
            if np.isfinite(lim_lo_r):
                x = max(x, float(lim_lo_r))
            if np.isfinite(lim_hi_r):
                x = min(x, float(lim_hi_r))
            return x

        def _to_orig(x_r):
            return float(self.conditioner.forward_coordinate(x_r, flat_pidx))

        interval_bounds = []
        warm = {'last_free': None}   # mutable warm-start state shared across scan calls

        for sign in (-1, 1):
            warm['last_free'] = None  # fresh warm-start for each direction

            def scan(z, _sign=sign):
                point_r = np.array([_get_point_r(_sign * z)])
                lp, best_free = self._scan_single(
                    scan_ctx, point_r, niterations, warm['last_free'], **kwargs
                )
                if best_free is not None:
                    warm['last_free'] = best_free
                return -2.0 * (lp - lp_max) - factor

            # ── find bracket ──────────────────────────────────────────────
            a = 0.5
            while scan(a) > 0. and a > 1e-7:
                a *= 0.5

            if a < 1e-7:
                interval_bounds.append(np.nan)
                continue

            b = 1.2
            while scan(b) < 0. and b < 8.:
                b *= 1.1

            if b >= 8.:
                # Scan limit reached — use current boundary as a conservative bound
                interval_bounds.append(_to_orig(_get_point_r(sign * b)) - center_orig)
                continue

            result = root_scalar(scan, bracket=(a, b), xtol=xtol)
            if result.converged:
                interval_bounds.append(_to_orig(_get_point_r(sign * result.root)) - center_orig)
            else:
                interval_bounds.append(np.nan)

        return float(interval_bounds[0]), float(interval_bounds[1])

    def _contour_one(self, name1, name2, flat_idx1, flat_idx2,
                     center_r, cov_r_2x2, lp_max,
                     scan_ctx, factor_2d, size, xtol, niterations, **kwargs):
        """Compute the 2-D profile-likelihood contour for one parameter pair.

        Sweeps angles uniformly around the Gaussian-approximation ellipse.
        At each angle, bisection locates the contour radius where
        :math:`\\Delta\\chi^2_\\text{2D} = \\text{factor\\_2d}`.

        Parameters
        ----------
        name1, name2 : str
        flat_idx1, flat_idx2 : int
        center_r : np.ndarray, shape ``(flat_size,)``
        cov_r_2x2 : np.ndarray, shape ``(2, 2)``
            2×2 covariance in *rescaled* space.
        lp_max : float
        scan_ctx : dict
            Context from :meth:`_build_scan_setup` with both params fixed.
        factor_2d : float
            :math:`\\Delta\\chi^2` threshold (2 degrees of freedom).
        size : int
            Number of angular scan points.
        xtol : float
        niterations : int

        Returns
        -------
        x1_arr, x2_arr : np.ndarray, shape ``(size + 1,)``
            Closed contour coordinates in *original* parameter space.
        """
        from scipy.optimize import root_scalar

        # Eigendecompose the 2×2 covariance to get ellipse geometry
        eigenvalues, U = np.linalg.eigh(cov_r_2x2)
        s = np.sqrt(np.maximum(eigenvalues * factor_2d, 0.))   # semi-axes in rescaled space

        center_12 = center_r[[flat_idx1, flat_idx2]].copy()

        prior_bounds = self.conditioner.prior_bounds()
        lim_lo_r1, lim_hi_r1 = float(prior_bounds[flat_idx1, 0]), float(prior_bounds[flat_idx1, 1])
        lim_lo_r2, lim_hi_r2 = float(prior_bounds[flat_idx2, 0]), float(prior_bounds[flat_idx2, 1])

        def _get_point_r(phi, z):
            """2D rescaled point at angle *phi* and radius *z*."""
            direction = U @ np.array([z * s[0] * np.cos(phi), z * s[1] * np.sin(phi)])
            raw       = center_12 + direction
            if np.isfinite(lim_lo_r1): raw[0] = max(raw[0], float(lim_lo_r1))
            if np.isfinite(lim_hi_r1): raw[0] = min(raw[0], float(lim_hi_r1))
            if np.isfinite(lim_lo_r2): raw[1] = max(raw[1], float(lim_lo_r2))
            if np.isfinite(lim_hi_r2): raw[1] = min(raw[1], float(lim_hi_r2))
            return raw  # shape (2,)

        def _to_orig_2(point_2r):
            return np.array([
                float(self.conditioner.forward_coordinate(point_2r[0], flat_idx1)),
                float(self.conditioner.forward_coordinate(point_2r[1], flat_idx2)),
            ])

        phis            = np.linspace(-np.pi, np.pi, size, endpoint=False)
        contour_points  = []
        warm            = {'last_free': None}   # persists across all angles

        for phi in phis:
            def scan(z, _phi=phi):
                point_2r = _get_point_r(_phi, z)
                lp, best_free = self._scan_single(
                    scan_ctx, point_2r, niterations, warm['last_free'], **kwargs
                )
                if best_free is not None:
                    warm['last_free'] = best_free
                return -2.0 * (lp - lp_max) - factor_2d

            # ── find bracket ──────────────────────────────────────────────
            a = 0.5
            while scan(a) > 0. and a > 1e-7:
                a *= 0.5

            if a < 1e-7:
                contour_points.append((np.nan, np.nan))
                continue

            b = 1.2
            while scan(b) < 0. and b < 8.:
                b *= 1.1

            if b >= 8.:
                pt = _to_orig_2(_get_point_r(phi, b))
                contour_points.append((float(pt[0]), float(pt[1])))
                continue

            result = root_scalar(scan, bracket=(a, b), xtol=xtol)
            if result.converged:
                pt = _to_orig_2(_get_point_r(phi, result.root))
                contour_points.append((float(pt[0]), float(pt[1])))
            else:
                contour_points.append((np.nan, np.nan))

        # Close the contour
        contour_points.append(contour_points[0])
        arr = np.array(contour_points).T   # shape (2, size + 1)
        return arr[0], arr[1]

# ── module-level helpers (picklable) ──────────────────────────────────────────

def _parse_profile_args(params, grid, size, cl, all_names):
    """Normalise params/grid/size/cl to equal-length lists."""
    if params is None:
        params = list(all_names)
    elif isinstance(params, str):
        params = [params]
    nparams = len(params)
    if not isinstance(size, (list, tuple)):
        size = [size] * nparams
    if not isinstance(cl, (list, tuple)):
        cl = [cl] * nparams
    if grid is None or (not isinstance(grid, (list, tuple)) or
                        (len(grid) > 0 and np.ndim(grid[0]) == 0)):
        grid = [grid] * nparams
    return list(params), list(grid), list(size), list(cl)


def _build_1d_grid(name, flat_pidx, grid, size, cl, argmax, profiles, varied_params):
    """Return a 1-D scan array in *original* parameter space."""
    if grid is not None:
        return np.asarray(grid, dtype='f8')
    best = float(profiles.best[name][argmax])
    err  = None
    if profiles.error is not None and name in profiles.error:
        err_val = float(profiles.error[name].ravel()[argmax])
        if np.isfinite(err_val) and err_val > 0.:
            err = err_val
    if err is None:
        param = varied_params[name]
        std   = param.ref.std()
        if std is None or not np.isfinite(std) or std <= 0.:
            raise ValueError(
                f'Cannot build grid for {name!r}: no finite error or ref.std().'
            )
        err = float(std)
    lo, hi = best - cl * err, best + cl * err
    lim = varied_params[name].prior.limits
    if np.isfinite(lim[0]):
        lo = max(lo, float(lim[0]))
    if np.isfinite(lim[1]):
        hi = min(hi, float(lim[1]))
    return np.linspace(lo, hi, int(size))


def _jit_and_grad(fn, with_gradient=False):
    """Return ``(jit_fn, grad_fn)`` for *fn*.

    Parameters
    ----------
    fn : callable
        A JAX-traceable scalar function ``f(x) -> scalar``.
    with_gradient : bool
        When ``True``, also build ``jax.grad(fn)``; otherwise *grad_fn*
        is ``None``.

    Returns
    -------
    jit_fn : callable
        ``jax.jit(fn)``
    grad_fn : callable or None
        ``jax.jit(jax.grad(fn))`` if *with_gradient*, else ``None``.
    """
    jit_fn  = jax.jit(fn)
    grad_fn = jax.jit(jax.grad(fn)) if with_gradient else None
    return jit_fn, grad_fn


def _run_one_worker(kernel, state_tmpl, chi2, grad, kwargs, x0):
    """Top-level (picklable) worker for _pool_map in Profiler.maximize()."""
    state = dataclasses.replace(state_tmpl, start=x0)
    return kernel.run(state, chi2, grad=grad, **kwargs)
