"""
Full-shape power spectrum and correlation function multipoles.

Classes
-------
KaiserPTSpectrum2Poles
    Kaiser (linear) matter power spectrum multipoles with AP distortion and Gaussian FoG damping.
KaiserTracerSpectrum2Poles
    KaiserPTSpectrum2Poles with linear bias b1 and shot noise.
KaiserTracerCorrelation2Poles
    KaiserTracerSpectrum2Poles Fourier-transformed to configuration space via FFTLog.
TNSPTSpectrum2Poles
    TNS 1-loop matter power spectrum multipoles (Taruya, Nishimichi & Saito 2010).
TNSTracerSpectrum2Poles
    TNSPTSpectrum2Poles with full 1-loop bias expansion.
TNSTracerCorrelation2Poles
    TNSTracerSpectrum2Poles Fourier-transformed to configuration space via FFTLog.
"""

import os
import warnings

import itertools
import contextlib
import functools

import numpy as np
from scipy import constants
import jax
import jax.numpy as jnp
import interpax

from ...base import Calculator, get_params
from cosmoprimo.emulators.tools.utils import cardinal_cubic_weights, lagrange_weights
from ...parameter import Parameter, Constraint, VariableCollection, training_range_constraints, range_distance
from ..primordial_cosmology import (CosmoprimoCosmology, ACECosmology, _get_fiducial, _interp_loglog,
                                   _sigma_tophat, _resample_dilated)
from .bao import ProjectToPoles, SpectrumToCorrelation
from .template import DirectSpectrum2Template, _ap_k_mu
from ...emulators.api import CalculatorEmulator, DERIVED
from ..angular.limber import cubic_spline

#: Prefix of the per-node quantities `_ScaledEmulator.compute` adds for the h preconditioning (the node's h and sigma_mpc):
#: training outputs that the transforms consume and never emit, so they are neither emulated nor pytree children of the pt.
ANCHOR = 'anchor.'
from ._multitracer import propose_params_multitracer, assign_params


@contextlib.contextmanager
def _pybird_jax():
    """Assemble pybird's biased spectra on JAX arrays.

    pybird takes its array library from ``pybird.module`` at import time, and numpy is what
    desilike wants for all of it but this step: the PT tables are built once, per instance,
    while the bias assembly sees traced parameters and would raise
    TracerArrayConversionError on ``array(...)``.  pybird's own switch
    (``pybird.config.set_jax_enabled``) is global and would put the table construction --
    FFTLog, resummation -- in JAX too, which costs minutes per build.  These are the three
    array functions ``setBias``, ``setreducePslb`` and ``setreduceCflb`` call.
    """
    import pybird.bird as bird_module
    names = ('array', 'einsum', 'zeros_like')
    saved = {name: getattr(bird_module, name) for name in names}
    for name in names:
        setattr(bird_module, name, getattr(jnp, name))
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(bird_module, name, value)


def _import_folps():
    """Import folps, guaranteeing the JAX backend.

    folps selects its backend once, at first import, from the FOLPS_BACKEND environment
    variable (module-level ``backend_manager`` / ``if backend == 'jax'`` conditionals in
    ``folps.folps``), so the selection cannot be changed after the fact.  desilike sets
    FOLPS_BACKEND='jax' at package import (see ``desilike/__init__.py``); this helper
    re-asserts it and fails loudly if folps was already imported with another backend
    (the numpy backend breaks JAX tracing with TracerArrayConversionError deep in folps).
    """
    import sys
    os.environ['FOLPS_BACKEND'] = 'jax'
    import folps
    backend = getattr(sys.modules.get('folps.folps'), 'backend', None)
    if backend != 'jax':
        raise ImportError(f"folps is running with the {backend!r} backend but desilike requires 'jax': "
                          "folps was first imported before desilike could set FOLPS_BACKEND='jax'. "
                          "Import desilike before folps, or export FOLPS_BACKEND=jax.")
    return folps


# ── redshift smearing ─────────────────────────────────────────────────────────

class RedshiftSmearing(Calculator):
    r"""
    Damping of the observed clustering by residual redshift errors.

    A redshift error displaces a galaxy along the line of sight by
    :math:`\epsilon = \delta v / (aH)_\mathrm{fid}`, in the fiducial cosmology used to turn
    redshifts into comoving distances. This wraps the **single-field** characteristic function

    .. math:: D(k\mu) = \int d\delta v\, \mathcal{P}(\delta v) e^{i k \mu \delta v / (aH)}

    so the theories can compose it themselves: :math:`D^2` for the power spectrum (the two
    galaxies of a pair are displaced independently) and :math:`D(k_1\mu_1) D(k_2\mu_2)
    D(k_3\mu_3)` for the bispectrum.

    Parameters
    ----------
    fun : callable
        ``fun(kmu, *values) -> D``, with ``kmu`` in :math:`h/\mathrm{Mpc}`. Must be
        jax-traceable, e.g. built with ``jax.numpy``.
    tracers : str, (str, str) or None, default=None
    params : list, default=None

    Notes
    -----
    To fit the kernel, give *fun* a ``params`` attribute -- a
    :class:`~desilike.parameter.Parameter` or a list of them. They become this calculator's
    parameters, and their values are passed to *fun* as trailing arguments::

        def fun(kmu, vsmear):
            return jnp.exp(-jnp.abs(kmu) * vsmear)

        fun.params = Parameter('vsmear', value=0., prior=dict(limits=[0., 20.]))

    A kernel without ``params`` is fixed and adds nothing to the theory.
    """
    def __init__(self, fun=None, tracers=None, params=None):
        # Nodes (Parameters) and their update() live in __init__.
        if not callable(fun):
            raise ValueError(f'redshift smearing kernel must be a callable, got {fun!r}')
        auto_params = getattr(fun, 'params', None) or []
        if isinstance(auto_params, Parameter):
            auto_params = [auto_params]
        auto_params = list(auto_params)
        for param in auto_params:
            if not isinstance(param, Parameter):
                raise ValueError(f'redshift smearing kernel params must be Parameter instances, got {param!r}')
        vc = propose_params_multitracer(auto_params, tracers)
        if params is not None:
            vc = vc + VariableCollection(params)
        assign_params(self, vc, tracers)
        # ordered list of this instance's Parameters, matching fun's trailing arguments
        self.params = [getattr(self, param.basename) for param in auto_params]

    def __post_init__(self, fun=None, tracers=None, params=None):
        # Non-node setup only.
        self._fun = fun

    def __call__(self):
        self.values = [param.value for param in self.params]
        return self

    def apply(self, kmu):
        """Return :math:`D(k\\mu)`. Call from a dependent's ``__call__``, so values stay traced."""
        return self._fun(kmu, *self.values)

    def tree_flatten(self):
        return [self.values], {'fun': self._fun}

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.values = children[0]
        obj._fun = aux['fun']
        return obj


_folps_bispectrum_patched = False


def _patch_folps_bispectrum():
    """Let ``BispectrumCalculator.bispectrum`` damp its integrand by a per-instance ``_redshift_smearing``.

    The attribute holds the single-field D(k mu); the wrapper forms
    D(k1 mu1) D(k2 mu2) D(k3 mu3) -- one factor per field, since the three galaxies are
    displaced independently, unlike the power spectrum where a pair gives D^2. The angular
    variables are folps' own and are **pre-AP**: folps applies the AP transform inside
    ``bispectrum()`` (see ``APtransforms``), while the displacement ``dv / (aH)_fid`` lives in
    the fiducial frame the catalogue was built in.

    folps has no hook for an extra factor on the integrand, and it cannot be applied to the
    multipoles afterwards (it depends on the angles being integrated over), so this wraps the
    method rather than forking folps. Reading the kernel off the *instance* rather than a
    module global is what lets two tracers or redshift bins in one pipeline carry different
    kernels: ``_get_spectrum3poles_folps`` builds its calculator fresh on every call. The
    wrapper is a no-op when the attribute is absent, so ``redshift_smearing=None`` is
    byte-for-byte the previous behaviour.

    Shaped like the ``extra_damping`` keyword folps ought to expose: if that ever lands
    upstream this patch can be deleted and the call site switched, with no API change here.
    """
    global _folps_bispectrum_patched
    if _folps_bispectrum_patched:
        return
    import folps.folps as _folps_module

    def make(original):

        def bispectrum(self, k1, k2, x12, mu1, phi, *args, **kwargs):
            toret = original(self, k1, k2, x12, mu1, phi, *args, **kwargs)
            damping = getattr(self, '_redshift_smearing', None)
            if damping is not None:
                k3 = jnp.sqrt(k1**2 + k2**2 + 2. * k1 * k2 * x12)
                mu2 = jnp.sqrt(1. - mu1**2) * jnp.sqrt(1. - x12**2) * jnp.cos(phi) + mu1 * x12
                mu3 = -(k1 * mu1 + k2 * mu2) / k3
                toret = toret * damping(k1 * mu1) * damping(k2 * mu2) * damping(k3 * mu3)
            return toret

        return bispectrum

    for name in ('BispectrumCalculator', 'BispectrumCalculator_fk'):
        cls = getattr(_folps_module, name, None)
        if cls is not None:
            cls.bispectrum = make(cls.bispectrum)
    _folps_bispectrum_patched = True


# ── utilities ─────────────────────────────────────────────────────────────────

def _velocileptors_default_params(prior_basis):
    """Return the 11 default auto_params for LPT/REPT Velocileptors tracer classes."""
    # 'physical' and 'physical_aap' alike (the latter is the former with the AP rescaling of the priors): an exact match sent
    # 'physical_aap' to the standard-basis priors below (sn2 ~ N(0, 100), sn4 ~ N(0, 500), ...) under the physical mapping (2026-11-15)
    if 'physical' in prior_basis:
        return [
            Parameter('b1', value=1., prior=dict(dist='uniform', limits=[0., 3.]), ref=dict(dist='norm', loc=1., scale=0.1), latex='b_1'),
            Parameter('b2', value=0., prior=dict(dist='norm', loc=0., scale=5.), ref=dict(dist='norm', loc=0., scale=1.), latex='b_2'),
            Parameter('bs', value=0., prior=dict(dist='norm', loc=0., scale=5.), ref=dict(dist='norm', loc=0., scale=1.), latex='b_s'),
            Parameter('b3', value=0., fixed=True, latex='b_3'),
            Parameter('alpha0', value=0., prior=dict(dist='norm', loc=0., scale=12.5), ref=dict(dist='norm', loc=0., scale=1.), latex=r'\alpha_0'),
            Parameter('alpha2', value=0., prior=dict(dist='norm', loc=0., scale=12.5), ref=dict(dist='norm', loc=0., scale=1.), latex=r'\alpha_2'),
            Parameter('alpha4', value=0., prior=dict(dist='norm', loc=0., scale=12.5), ref=dict(dist='norm', loc=0., scale=1.), latex=r'\alpha_4'),
            Parameter('alpha6', value=0., fixed=True, latex=r'\alpha_6'),
            Parameter('sn0', value=0., prior=dict(dist='norm', loc=0., scale=2.), ref=dict(dist='norm', loc=0., scale=1.), latex='s_{n,0}'),
            Parameter('sn2', value=0., prior=dict(dist='norm', loc=0., scale=5.), ref=dict(dist='norm', loc=0., scale=1.), latex='s_{n,2}'),
            Parameter('sn4', value=0., prior=dict(dist='norm', loc=0., scale=5.), ref=dict(dist='norm', loc=0., scale=1.), latex='s_{n,4}'),
        ]
    return [
        Parameter('b1', value=1., prior=dict(limits=[-1., 10.]), ref=dict(limits=[0.4, 0.6]), latex='b_1'),
        Parameter('b2', value=0., prior=dict(dist='norm', loc=0., scale=10.), ref=dict(dist='norm', loc=0., scale=0.5), latex='b_2'),
        Parameter('bs', value=0., prior=dict(dist='norm', loc=0., scale=5.), ref=dict(dist='norm', loc=0., scale=0.5), latex='b_s'),
        Parameter('b3', value=0., fixed=True, latex='b_3'),
        Parameter('alpha0', value=0., prior=dict(dist='norm', loc=0., scale=30.), ref=dict(dist='norm', loc=0., scale=1.), latex=r'\alpha_0'),
        Parameter('alpha2', value=0., prior=dict(dist='norm', loc=0., scale=50.), ref=dict(dist='norm', loc=0., scale=1.), latex=r'\alpha_2'),
        Parameter('alpha4', value=0., prior=dict(dist='norm', loc=0., scale=50.), ref=dict(dist='norm', loc=0., scale=1.), latex=r'\alpha_4'),
        Parameter('alpha6', value=0., fixed=True, latex=r'\alpha_6'),
        Parameter('sn0', value=0., prior=dict(dist='norm', loc=0., scale=4.), ref=dict(dist='norm', loc=0., scale=0.1), latex='s_{n,0}'),
        Parameter('sn2', value=0., prior=dict(dist='norm', loc=0., scale=100.), ref=dict(dist='norm', loc=0., scale=0.1), latex='s_{n,2}'),
        Parameter('sn4', value=0., prior=dict(dist='norm', loc=0., scale=500.), ref=dict(dist='norm', loc=0., scale=0.1), latex='s_{n,4}'),
    ]


def get_nthreads(nthreads=None):
    """Number of threads for external (velocileptors) calls; defaults to ``$OMP_NUM_THREADS`` or 1."""
    if nthreads is None:
        nthreads = os.getenv('OMP_NUM_THREADS', '1')
    return int(nthreads)


def get_physical_stochastic_settings(tracer=None):
    r"""Per-tracer satellite fraction ``fsat``, velocity dispersion ``sigv`` and halo virial radius ``rvir`` (both Mpc/h) for the
    physical_aap stochastic terms (Mark Maus, Ruiyang Zhao). ``tracer=None`` gives generic defaults (``rvir``: the LRG value).

    ``sigv`` normalises the :math:`k^2 \mu^2` term ``sn2`` (and ``sn4``), ``rvir`` the isotropic :math:`k^2` term ``sn1`` of
    :class:`FOLPSTracerSpectrum2Poles`; both use the same halo masses and redshifts (log M = 13, 13, 12, 12.7 and z = 0.2,
    0.8, 1.1, 1.4 for BGS, LRG, ELG, QSO). The isotropic :math:`k^2` dependence of the stochastic power comes from the halo scale
    (exclusion, higher-derivative and nonlinear bias, for centrals as well as satellites), not only from the satellite profile:
    hence the virial radius of the host, without ``fsat``.
    """
    def get_virial_radius(logM, z, Omega_m=0.315):
        r"""Comoving virial radius :math:`R_\mathrm{vir}` [Mpc/h] of a halo of mass :math:`10^{\log M} M_\odot/h` at redshift *z*:
        :math:`0.163 \times 10^{(\log M - 12) / 3} (1 + z) / E(z)^{2/3}`, with :math:`E(z)` of a flat :math:`\Lambda\mathrm{CDM}`
        background (*Omega_m*) -- fixed per tracer, like ``sigv``. This is :math:`R_\mathrm{200c}`, the radius enclosing 200 times
        the critical density: :math:`[3 M / (4 \pi \times 200 \rho_\mathrm{crit,0} E(z)^2)]^{1/3} = 0.163\,\mathrm{Mpc}/h` (physical)
        for :math:`M = 10^{12} M_\odot/h` at :math:`z = 0` (:math:`\rho_\mathrm{crit,0} = 2.775 \times 10^{11} h^2 M_\odot \mathrm{Mpc}^{-3}`),
        times :math:`1 + z` to comoving. The Bryan-Norman virial overdensity would give radii ~25% larger at :math:`z = 0`, converging at high z."""
        efunc = (Omega_m * (1. + z)**3 + 1. - Omega_m)**0.5
        return 0.163 * 10**((logM - 12.) / 3.) * (1. + z) / efunc**(2. / 3.)

    if tracer is not None:
        tracer = str(tracer).upper()
        settings = {'BGS': {'fsat': 0.13, 'sigv': 150 / 70. * 10**(1 / 3) * (1 + 0.2)**0.5, 'rvir': get_virial_radius(13., 0.2)},
                    'LRG': {'fsat': 0.13, 'sigv': 150 / 70. * 10**(1 / 3) * (1 + 0.8)**0.5, 'rvir': get_virial_radius(13., 0.8)},
                    'ELG': {'fsat': 0.06, 'sigv': 150 / 70. * 2.1**0.5, 'rvir': get_virial_radius(12., 1.1)},
                    'QSO': {'fsat': 0.2, 'sigv': 150 / 70. * 10**(0.7 / 3) * 2.4**0.5, 'rvir': get_virial_radius(12.7, 1.4)}}
        try:
            settings = settings[tracer]
        except KeyError as exc:
            raise ValueError(f'unknown tracer: {tracer}, please use any of {list(settings.keys())}') from exc
    else:
        settings = {'fsat': 0.1, 'sigv': 5., 'rvir': get_virial_radius(13., 0.8)}
    return settings


def _velocileptors_kvec(k, boost_prec=2):
    """Internal velocileptors evaluation k-grid spanning ``[k[0], k[-1]]`` with margin for the
    cubic AP interpolation below/above (and numerical noise at the endpoint)."""
    k = np.asarray(k, dtype='f8')
    return np.concatenate([[min(0.0005, k[0])],
                           np.geomspace(0.0015, 0.025, 10 * boost_prec, endpoint=True),
                           np.arange(0.03, max(0.5, k[-1]) + 0.015 / boost_prec, 0.01 / boost_prec)])


def _velocileptors_physical_to_standard(b1, b2, bs, b3, alpha0, alpha2, alpha4, alpha6,
                                   sn0, sn2, sn4, f, fsat, sigv, nbar, A=1., A_AP=1., rept=False):
    r"""Convert physical-basis parameters to the standard velocileptors bias vector ``[b1, b2, bs, b3, alpha0, alpha2,
    alpha4, alpha6, sn0, sn2, sn4]``.

    The sampled ``b2`` is the Eulerian :math:`b_2^E A^2 A_\mathrm{AP}^{1/2}`, as FOLPS' physical bases,
    :math:`b_2^L = b_2^E - 8/21\,b_1^L`, so that a tracer's LPT, REPT and FOLPS spectra share it.

    The first four are Lagrangian bias for LPT; for REPT (``rept=True``) they are converted to
    the Eulerian basis (:math:`b_1 = 1 + b_1^L,\ b_2 = 8/21\,b_1^L + b_2^L,\ b_s = b_s^L`), and ``b3`` is FOLPS' physical one: the
    offset of :math:`b_\mathrm{td}` from its co-evolution value :math:`23/42\,b_1^L`, the cubic bias following the tidal one,
    :math:`b_{3\mathrm{nl}} = -32/21\,(b_s + 2/5\,b_\mathrm{td})`, i.e. velocileptors' :math:`b_3 = 10\,b_{3\mathrm{nl}}`.
    ``alpha6`` is unused (``alpha6 = f^2 alpha4``), kept for a uniform signature.
    """
    b1E = b1 / (A * A_AP**0.5)
    b1L = b1E - 1.
    b2E = b2 / (A**2 * A_AP**0.5)
    bK2 = bs / (A**2 * A_AP**0.5)
    # It looks like REPT also used bsL, whose prior is already centered on 0 (coevolution)
    bsL = bK2
    # Same about b3
    b3L = b3 / (A**4 * A_AP)
    if rept:  # REPT: Eulerian bias
        # b3 as in FOLPS' physical bases (2pt3pt prior document): b3 is the offset of b_td from its co-evolution value 23/42 b1L, and the
        # cubic bias follows the tidal one, b3nl = -32/21 (bK2 + 2/5 b_td), with bK2 the Eulerian tidal bias of REPT's bs slot (velocileptors'
        # bs s^2 term = FOLPS' bs2 / 2 s^2: bK2 = bs). Previously the b3 slot was b3 itself (0 by default), whatever bs: a large bs then came
        # free in REPT but cost FOLPS b3 prior. velocileptors' b3 template is 1/10 of FOLPS' (sigma23 P): measured 0.1000 - 0.1006 over
        # 0.02 < k < 0.2 h/Mpc, P0 and P2 (the 32/315 b1L co-evolution of FOLPS vs b1L of velocileptors' standard basis: 1.6%).
        btd = b3L + 23. / 42. * b1L
        b3nl = -32. / 21. * (bsL + 2. / 5. * btd)
        bias = [b1E, b2E, bsL, 10. * b3nl]
    else:  # LPT: Lagrangian bias
        bias = [b1L, b2E - 8. / 21. * b1L, bsL, b3L]
    alpha0, alpha2, alpha4 = alpha0 / (A**2 * A_AP), alpha2 / (A**2 * A_AP), alpha4 / (A**2 * A_AP)
    alphas = [(1. + b1L)**2 * alpha0,
              f * (1. + b1L) * (alpha0 + alpha2),
              f * (f * alpha2 + (1. + b1L) * alpha4),
              f**2 * alpha4]
    sn0, sn2, sn4 = sn0 / A_AP, sn2 / A_AP, sn4 / A_AP
    stoch = [sn0 / nbar, sn2 / nbar * fsat * sigv**2, sn4 / nbar * fsat * sigv**4]
    return jnp.array(bias + alphas + stoch)


def _velocileptors_combine_bias_terms_spectrum2_poles(pktable, pars, nd=1e-4):
    """Contract a velocileptors bias table ``(n_ells, n_k, 19)`` with the 11 bias parameters."""
    b1, b2, bs, b3, alpha0, alpha2, alpha4, alpha6, sn0, sn2, sn4 = pars
    bias_monomials = jnp.array([1., b1, b1**2, b2, b1 * b2, b2**2, bs, b1 * bs, b2 * bs, bs**2, b3, b1 * b3,
                                alpha0, alpha2, alpha4, alpha6, sn0 / nd, sn2 / nd, sn4 / nd])
    return jnp.sum(pktable * bias_monomials, axis=-1)


def _weights_trapz(x):
    return np.concatenate([[x[1] - x[0]], x[2:] - x[:-2], [x[-1] - x[-2]]]) / 2.


# ── TNS perturbation theory ───────────────────────────────────────────────────

def tns_kernels(k, q, wq):
    """Precompute numpy kernel arrays for 1-loop TNS integrals at wavenumbers k."""
    jq = q**2 * wq / (4. * np.pi**2)
    k = k[:, None]
    x = q / k

    def kernel_ff(x):
        x = np.array(x)
        toret = (6. / x**2 - 79. + 50. * x**2 - 21. * x**4 + 0.75 * (1. / x - x)**3 * (2. + 7. * x**2) * 2 * np.log(np.abs((x - 1.) / (x + 1.)))) / 504.
        mask = x > 10.
        toret[mask] = - 61. / 630. + 2. / 105. / x[mask]**2 - 10. / 1323. / x[mask]**4
        dx = x - 1.
        mask = np.abs(dx) < 0.01
        toret[mask] = - 11. / 126. + dx[mask] / 126. - 29. / 252. * dx[mask]**2
        return toret / x**2

    def kernel_gg(x):
        x = np.array(x)
        toret = (6. / x**2 - 41. + 2. * x**2 - 3. * x**4 + 0.75 * (1. / x - x)**3 * (2. + x**2) * 2 * np.log(np.abs((x - 1.) / (x + 1.)))) / 168.
        mask = x > 10.
        toret[mask] = - 3. / 10. + 26. / 245. / x[mask]**2 - 38. / 2205. / x[mask]**4
        dx = x - 1.
        mask = np.abs(dx) < 0.01
        toret[mask] = - 3. / 14. - 5. / 42. * dx[mask] - 1. / 84. * dx[mask]**2
        return toret / x**2

    kernels = [2 * jq * kernel_ff(x), 2 * jq * kernel_gg(x)]

    def kernel_a(x):
        toret = np.zeros((5,) + x.shape, dtype='f8')
        logx = np.zeros_like(x)
        mask = np.abs(x - 1) > 1e-16
        logx[mask] = np.log(np.abs((x[mask] + 1) / (x[mask] - 1)))
        toret[0] = -1. / 84. / x * (2 * x * (19 - 24 * x**2 + 9 * x**4) - 9 * (x**2 - 1)**3 * logx)
        toret[1] = 1. / 112. / x**3 * (2 * x * (x**2 + 1) * (3 - 14 * x**2 + 3 * x**4) - 3 * (x**2 - 1)**4 * logx)
        toret[2] = 1. / 336. / x**3 * (2 * x * (9 - 185 * x**2 + 159 * x**4 - 63 * x**6) + 9 * (x**2 - 1)**3 * (7 * x**2 + 1) * logx)
        toret[4] = 1. / 336. / x**3 * (2 * x * (9 - 109 * x**2 + 63 * x**4 - 27 * x**6) + 9 * (x**2 - 1)**3 * (3 * x**2 + 1) * logx)
        mask = x < 1e-4
        xm = x[mask]
        toret[0][mask] = 8 * xm**8 / 735 + 24 * xm**6 / 245 - 24 * xm**4 / 35 + 8 * xm**2 / 7 - 2. / 3
        toret[1][mask] = - 16 * xm**8 / 8085 - 16 * xm**6 / 735 + 48 * xm**4 / 245 - 16 * xm**2 / 35
        toret[2][mask] = 32 * xm**8 / 1617 + 128 * xm**6 / 735 - 288 * xm**4 / 245 + 64 * xm**2 / 35 - 4. / 3
        toret[4][mask] = 24 * xm**8 / 2695 + 8 * xm**6 / 105 - 24 * xm**4 / 49 + 24 * xm**2 / 35 - 2. / 3
        mask = x > 1e2
        xm = x[mask]
        toret[0][mask] = 2. / 105 - 24 / (245 * xm**2) - 8 / (735 * xm**4) - 8 / (2695 * xm**6) - 8 / (7007 * xm**8)
        toret[1][mask] = -16. / 35 + 48 / (245 * xm**2) - 16 / (735 * xm**4) - 16 / (8085 * xm**6) - 16 / (35035 * xm**8)
        toret[2][mask] = -44. / 105 - 32 / (735 * xm**4) - 64 / (8085 * xm**6) - 96 / (35035 * xm**8)
        toret[4][mask] = -46. / 105 + 24 / (245 * xm**2) - 8 / (245 * xm**4) - 8 / (1617 * xm**6) - 8 / (5005 * xm**8)
        toret[3] = toret[1]
        return toret / x**2

    kernels.append(jq * kernel_a(x))
    return kernels


@jax.jit
def tns_pt(k, q, wq, pk_q, kernel13_d, kernel13_t, kernel_a):
    """1-loop TNS power spectrum components (JAX-jitted)."""
    k11 = k
    k = k[:, None]
    jq = q**2 * wq / (4. * np.pi**2)
    x = q / k

    # GL quadrature over mu in [0, 1] (symmetric half of [-1, 1]).
    _xf, _wf = np.polynomial.legendre.leggauss(20)
    mus = _xf[10:]
    wmus = (_wf[10:] + _wf[9::-1]) / 2.

    pk_k = jnp.interp(k11, q, pk_q)

    def get_terms(mu, wmu):
        kdq = k * q * mu
        kq2 = k**2 - 2. * kdq + q**2
        qdkq = kdq - q**2
        F2_d = 5. / 7. + 1. / 2. * qdkq * (1. / q**2 + 1. / kq2) + 2. / 7. * qdkq**2 / (q**2 * kq2)
        F2_t = 3. / 7. + 1. / 2. * qdkq * (1. / q**2 + 1. / kq2) + 4. / 7. * qdkq**2 / (q**2 * kq2)
        S = qdkq**2 / (q**2 * kq2) - 1. / 3.
        D = 2. / 7. * (mu**2 - 1.)
        pk_kq = jnp.interp(kq2**0.5, q, pk_q, left=0., right=0.)
        jq_pk_q_pk_kq = jq * pk_q * pk_kq

        _pk_b2d = wmu * jnp.sum(jq_pk_q_pk_kq * F2_d, axis=-1)
        _pk_bs2d = wmu * jnp.sum(jq_pk_q_pk_kq * F2_d * S, axis=-1)
        _pk_b2t = wmu * jnp.sum(jq_pk_q_pk_kq * F2_t, axis=-1)
        _pk_bs2t = wmu * jnp.sum(jq_pk_q_pk_kq * F2_t * S, axis=-1)
        _sig3sq = wmu * jnp.sum(105. / 16. * jq * pk_q * (D * S + 8. / 63.), axis=-1)
        _pk_b22 = wmu / 2. * jnp.sum(jq * pk_q * (pk_kq - pk_q), axis=-1)
        _pk_b2s2 = wmu / 2. * jnp.sum(jq * pk_q * (pk_kq * S - 2. / 3. * pk_q), axis=-1)
        _pk_bs22 = wmu / 2. * jnp.sum(jq * pk_q * (pk_kq * S**2 - 4. / 9. * pk_q), axis=-1)
        _pk22_dd = 2 * wmu * jnp.sum(F2_d**2 * jq_pk_q_pk_kq, axis=-1)
        _pk22_dt = 2 * wmu * jnp.sum(F2_d * F2_t * jq_pk_q_pk_kq, axis=-1)
        _pk22_tt = 2 * wmu * jnp.sum(F2_t * F2_t * jq_pk_q_pk_kq, axis=-1)

        xmu = kq2 / k**2
        kernel_A = [0] * 5
        kernel_tA = [0] * 5
        kernel_A[0] = - x**3 / 7. * (mu + 6 * mu**3 + x**2 * mu * (-3 + 10 * mu**2) + x * (-3 + mu**2 - 12 * mu**4))
        kernel_A[1] = x**4 / 14. * (mu**2 - 1) * (-1 + 7 * x * mu - 6 * mu**2)
        kernel_A[2] = x**3 / 14. * (x**2 * mu * (13 - 41 * mu**2) - 4 * (mu + 6 * mu**3) + x * (5 + 9 * mu**2 + 42 * mu**4))
        kernel_A[3] = kernel_A[1]
        kernel_A[4] = x**3 / 14. * (1 - 7 * x * mu + 6 * mu**2) * (-2 * mu + x * (-1 + 3 * mu**2))
        kernel_tA[0] = 1. / 7. * (mu + x - 2 * x * mu**2) * (3 * x + 7 * mu - 10 * x * mu**2)
        kernel_tA[1] = x / 14. * (mu**2 - 1) * (3 * x + 7 * mu - 10 * x * mu**2)
        kernel_tA[2] = 1. / 14. * (28 * mu**2 + x * mu * (25 - 81 * mu**2) + x**2 * (1 - 27 * mu**2 + 54 * mu**4))
        kernel_tA[3] = x / 14. * (1 - mu**2) * (x - 7 * mu + 6 * x * mu**2)
        kernel_tA[4] = 1. / 14. * (x - 7 * mu + 6 * x * mu**2) * (-2 * mu - x + 3 * x * mu**2)
        _A = wmu * jnp.sum(jq / x**2 * (jnp.array(kernel_A) * pk_k[:, None] + jnp.array(kernel_tA) * pk_q) * pk_kq / xmu**2, axis=-1)

        jq_pk_q_pk_kq /= x**2 * xmu
        _B = [0.] * 12
        _B[0] = wmu * jnp.sum(x**2 * (mu**2 - 1.) / 2. * jq_pk_q_pk_kq, axis=-1)
        _B[1] = wmu * jnp.sum(3. * x**2 * (mu**2 - 1.)**2 / 8. * jq_pk_q_pk_kq, axis=-1)
        _B[2] = wmu * jnp.sum(3. * x**4 * (mu**2 - 1.)**2 / xmu / 8. * jq_pk_q_pk_kq, axis=-1)
        _B[3] = wmu * jnp.sum(5. * x**4 * (mu**2 - 1.)**3 / xmu / 16. * jq_pk_q_pk_kq, axis=-1)
        _B[4] = wmu * jnp.sum(x * (x + 2. * mu - 3. * x * mu**2) / 2. * jq_pk_q_pk_kq, axis=-1)
        _B[5] = wmu * jnp.sum(- 3. * x * (mu**2 - 1.) * (-x - 2. * mu + 5. * x * mu**2) / 4. * jq_pk_q_pk_kq, axis=-1)
        _B[6] = wmu * jnp.sum(3. * x**2 * (mu**2 - 1.) * (-2. + x**2 + 6. * x * mu - 5. * x**2 * mu**2) / xmu / 4. * jq_pk_q_pk_kq, axis=-1)
        _B[7] = wmu * jnp.sum(- 3. * x**2 * (mu**2 - 1.)**2 * (6. - 5. * x**2 - 30. * x * mu + 35. * x**2 * mu**2) / xmu / 16. * jq_pk_q_pk_kq, axis=-1)
        _B[8] = wmu * jnp.sum(x * (4. * mu * (3. - 5. * mu**2) + x * (3. - 30. * mu**2 + 35. * mu**4)) / 8. * jq_pk_q_pk_kq, axis=-1)
        _B[9] = wmu * jnp.sum(x * (-8. * mu + x * (-12. + 36. * mu**2 + 12. * x * mu * (3. - 5. * mu**2) + x**2 * (3. - 30. * mu**2 + 35. * mu**4))) / xmu / 8. * jq_pk_q_pk_kq, axis=-1)
        _B[10] = wmu * jnp.sum(3. * x * (mu**2 - 1.) * (-8. * mu + x * (-12. + 60. * mu**2 + 20. * x * mu * (3. - 7. * mu**2) + 5. * x**2 * (1. - 14. * mu**2 + 21. * mu**4))) / xmu / 16. * jq_pk_q_pk_kq, axis=-1)
        _B[11] = wmu * jnp.sum(x * (8. * mu * (-3. + 5. * mu**2) - 6. * x * (3. - 30. * mu**2 + 35. * mu**4) + 6. * x**2 * mu * (15. - 70. * mu**2 + 63 * mu**4) + x**3 * (5. - 21. * mu**2 * (5. - 15. * mu**2 + 11. * mu**4))) / xmu / 16. * jq_pk_q_pk_kq, axis=-1)
        return jnp.stack([_pk_b2d, _pk_bs2d, _pk_b2t, _pk_bs2t, _sig3sq, _pk_b22, _pk_b2s2, _pk_bs22, _pk22_dd, _pk22_dt, _pk22_tt] + list(_A) + _B)

    res = jnp.sum(jax.vmap(get_terms)(mus, wmus), axis=0)
    pk_b2d, pk_bs2d, pk_b2t, pk_bs2t, sig3sq, pk_b22, pk_b2s2, pk_bs22, pk22_dd, pk22_dt, pk22_tt = res[:11]
    A, B = res[11:16], res[16:]
    A += pk_k * jnp.sum(kernel_a * pk_q, axis=-1)
    pk13_dd = 2. * jnp.sum(kernel13_d * pk_q, axis=-1) * pk_k
    pk13_tt = 2. * jnp.sum(kernel13_t * pk_q, axis=-1) * pk_k
    pk13_dt = (pk13_dd + pk13_tt) / 2.
    pk_sig3sq = sig3sq * pk_k
    pk_dd = pk_k + pk22_dd + pk13_dd
    pk_dt = pk_k + pk22_dt + pk13_dt
    pk_tt = pk_k + pk22_tt + pk13_tt
    return [pk_k, pk_dd, pk_b2d, pk_bs2d, pk_sig3sq, pk_b22, pk_b2s2, pk_bs22, pk_dt, pk_b2t, pk_bs2t, pk_tt, A, B]


# ── Kaiser model ──────────────────────────────────────────────────────────────

class KaiserPTSpectrum2Poles(Calculator):
    r"""
    Kaiser power spectrum multipoles.

    AP distortion, optional Gaussian FoG damping, and GL projection to multipoles.
    Exposes ``table`` with keys ``pk_dd``, ``pk_dt``, ``pk_tt`` (and ``pk11 = pk_dd``).

    Parameters
    ----------
    k : array, default=None
        Output wavenumbers [h/Mpc]. Defaults to np.linspace(0.01, 0.2, 101).
    template : template calculator, default=None
        Power spectrum template. A default ``DirectSpectrum2Template()`` is created if None.
    ells : tuple of int, default=(0, 2, 4)
        Multipole orders to compute.
    mu : int, default=8
        Number of Gauss-Legendre mu-bins in [0, 1].
    """

    def __init__(self, k=None, template=None, ells=(0, 2, 4), mu=8, **kwargs):
        # Nodes (Parameters + Calculator deps) and their update() live in __init__.
        self.sigmapar = Parameter('sigmapar', value=0., fixed=True, latex=r'\Sigma_{\parallel}')
        self.sigmaper = Parameter('sigmaper', value=0., fixed=True, latex=r'\Sigma_{\perp}')
        if k is None:
            k = np.linspace(0.01, 0.2, 101)
        self.k = np.asarray(k, dtype='f8')
        self.ells = tuple(ells)
        if template is None:
            template = DirectSpectrum2Template()
        self.template = template
        k_min = min(1e-4, self.k[0] / 2.)
        k_max = max(1., self.k[-1] * 2.)
        self.template.update(k=np.geomspace(k_min, k_max, int(kwargs.get('nk_template', 500))))

    def __post_init__(self, k=None, template=None, ells=(0, 2, 4), mu=8, **kwargs):
        # Non-node setup only.
        self._to_poles = ProjectToPoles(mu=mu, ells=self.ells)
        self._mu = self._to_poles.mu

    def __call__(self):
        k = self.k[:, None]
        mu = self._mu
        jac, kap, muap = self.template.ap_k_mu(k, mu)
        f = self.template.f
        sigmanl2 = kap**2 * (self.sigmapar**2 * muap**2 + self.sigmaper**2 * (1. - muap**2))
        damping = jnp.exp(-sigmanl2 / 2.)
        pkt = jac * damping * _interp_loglog(kap, self.template.k, self.template.pk_dd)
        self.table = {
            'pk_dd': self._to_poles(pkt),
            'pk_dt': self._to_poles(f * muap**2 * pkt),
            'pk_tt': self._to_poles(f**2 * muap**4 * pkt),
        }
        self.table['pk11'] = self.table['pk_dd']

    def tree_flatten(self):
        return ([self.table['pk_dd'], self.table['pk_dt'], self.table['pk_tt']],
                {'k': self.k, 'ells': self.ells})

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.table = {'pk_dd': children[0], 'pk_dt': children[1], 'pk_tt': children[2]}
        obj.table['pk11'] = obj.table['pk_dd']
        obj.k = aux['k']
        obj.ells = aux['ells']
        return obj


class KaiserTracerSpectrum2Poles(Calculator):
    r"""
    Kaiser tracer power spectrum multipoles.

    Combines ``KaiserPTSpectrum2Poles`` components with linear bias ``b1`` and shot noise ``sn0``.
    For the matter (unbiased) power spectrum set b1=1 and sn0=0.

    For cross-spectra between tracers :math:`X` and :math:`Y` the model is
    :math:`b_1^X b_1^Y P_{dd} + (b_1^X + b_1^Y) P_{d\theta} + P_{\theta\theta} + s_n`.

    Parameters
    ----------
    k : array, default=None
        Output wavenumbers [h/Mpc].
    pt : KaiserPTSpectrum2Poles, default=None
        Matter PT module. A default instance is created if None.
    ells : tuple of int, default=(0, 2, 4)
        Multipole orders.
    template : template calculator, default=None
        Passed to the pt module if provided.
    nbar : float, default=1e-4
        Number density [(Mpc/h)^-3]. ``sn0`` parameter is in units of ``1/nbar``.
    tracers : str, (str, str), or None, default=None
        Tracer namespacing of the bias parameters (auto, namespaced auto, or cross).
    """

    @classmethod
    def propose_params(cls, tracers=None):
        """Return a proposed :class:`~desilike.parameter.VariableCollection` for this theory.

        Parameters
        ----------
        tracers : str, (str, str), or None, default=None

        Returns
        -------
        VariableCollection
        """
        return propose_params_multitracer([
            Parameter('b1', value=1., prior=dict(limits=[0., 4.]),
                      ref=dict(limits=[1., 2.]), latex='b_1'),
            Parameter('sn0', value=0., prior=dict(dist='norm', loc=0., scale=1000.),
                      ref=dict(dist='norm', loc=0., scale=0.1), latex='s_{n,0}'),
        ], tracers, stochastic=('sn0',), cross=True)

    def __init__(self, k=None, pt=None, ells=(0, 2, 4), template=None, nbar=1e-4, tracers=None, params=None, **kwargs):
        # Nodes (Parameters + Calculator deps) and their update() live in __init__.
        vc = type(self).propose_params(tracers=tracers)
        if params is not None:
            vc = vc + VariableCollection(params)
        assign_params(self, vc, tracers)
        if k is None:
            k = np.linspace(0.01, 0.2, 101)
        self.k = np.asarray(k, dtype='f8')
        self.ells = tuple(ells)
        if pt is None:
            pt = KaiserPTSpectrum2Poles(**kwargs)
        self.pt = pt
        self.pt.update(k=self.k, ells=self.ells)
        if template is not None:
            self.pt.update(template=template)

    def __post_init__(self, k=None, pt=None, ells=(0, 2, 4), template=None, nbar=1e-4, tracers=None, params=None, **kwargs):
        # Non-node setup only.
        self._nbar = float(nbar)

    def __call__(self):
        sn = jnp.array([(ell == 0) for ell in self.ells], dtype='f8')[:, None] * self.sn0.value / self._nbar
        pk_dd, pk_dt, pk_tt = self.pt.table['pk_dd'], self.pt.table['pk_dt'], self.pt.table['pk_tt']
        if isinstance(self.b1, tuple):
            b1_X, b1_Y = self.b1
            self.poles = b1_X * b1_Y * pk_dd + (b1_X + b1_Y) * pk_dt + pk_tt + sn
        else:
            self.poles = self.b1**2 * pk_dd + 2. * self.b1 * pk_dt + pk_tt + sn
        return self.poles

    def tree_flatten(self):
        # `k` and `ells` in aux, as the pt classes already do: they decide what `poles` means,
        # and an emulated instance is reconstructed from exactly this -- a bare `to_calculator()`
        # would otherwise carry the constructor's default grid beside poles on the trained one.
        return [self.poles], {'k': self.k, 'ells': self.ells}

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.poles = children[0]
        obj.k, obj.ells = aux['k'], aux['ells']
        return obj


class KaiserTracerCorrelation2Poles(Calculator):
    r"""
    Kaiser tracer correlation function multipoles via FFTLog.

    propose_params delegates to :class:`KaiserTracerSpectrum2Poles`.

    Parameters
    ----------
    s : array, default=None
        Output separations [Mpc/h]. Defaults to np.linspace(20., 200., 181).
    pt : KaiserTracerSpectrum2Poles, default=None
        Tracer spectrum module. A default instance is created if None.
    ells : tuple of int, default=(0, 2, 4)
        Multipole orders.
    template : template calculator, default=None
        Passed to the pt module if provided.
    """

    @classmethod
    def propose_params(cls, tracers=None, **kwargs):
        """Delegate to :meth:`KaiserTracerSpectrum2Poles.propose_params`."""
        return KaiserTracerSpectrum2Poles.propose_params(tracers=tracers, **kwargs)

    def __init__(self, s=None, pt=None, ells=(0, 2, 4), template=None, tracers=None, params=None, **kwargs):
        # Nodes (Calculator deps) and their update() live in __init__.
        if s is None:
            s = np.linspace(20., 200., 181)
        self.s = np.asarray(s, dtype='f8')
        self.ells = tuple(ells)
        kin = np.geomspace(1e-4, 0.6, 300)
        if pt is None:
            pt = KaiserTracerSpectrum2Poles(tracers=tracers, params=params, **kwargs)
        self.pt = pt
        self.pt.update(k=kin, ells=self.ells)
        if template is not None:
            self.pt.update(template=template)

    def __post_init__(self, s=None, pt=None, ells=(0, 2, 4), template=None, tracers=None, params=None, **kwargs):
        # Non-node setup only.
        self._to_correlation = SpectrumToCorrelation(s=self.s, ells=self.ells, kin=np.geomspace(1e-4, 0.6, 300))

    def __call__(self):
        self.poles = self._to_correlation(self.pt.poles)
        return self.poles

    def tree_flatten(self):
        return [self.poles], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.poles = children[0]
        return obj


# ── TNS model ─────────────────────────────────────────────────────────────────

_TNS_TABLE_NAMES = ['pk11', 'pk_dd', 'pk_b2d', 'pk_bs2d', 'pk_sig3sq',
                      'pk_b22', 'pk_b2s2', 'pk_bs22', 'pk_dt', 'pk_b2t', 'pk_bs2t', 'pk_tt', 'A', 'B']


class TNSPTSpectrum2Poles(Calculator):
    r"""
    TNS 1-loop matter power spectrum multipoles.

    Implements the model of Taruya, Nishimichi & Saito 2010 (arXiv:0912.0244).
    TNS loop kernels are precomputed at build time (``__post_init__``).

    Parameters
    ----------
    k : array, default=None
        Output wavenumbers [h/Mpc]. Defaults to np.linspace(0.01, 0.2, 101).
    template : template calculator, default=None
        Power spectrum template. A default ``DirectSpectrum2Template()`` is created if None.
    ells : tuple of int, default=(0, 2, 4)
        Multipole orders to compute.
    mu : int, default=8
        Number of Gauss-Legendre mu-bins in [0, 1].
    fog : str, default='lorentzian'
        Finger-of-God damping kernel: 'lorentzian' or 'gaussian'.
    """

    @classmethod
    def propose_params(cls, tracers=None):
        """Return a proposed :class:`~desilike.parameter.VariableCollection` for this theory."""
        return propose_params_multitracer([
            Parameter('sigmav', value=3., prior=dict(dist='norm', loc=0., scale=20., limits=[0., 10.]),
                      ref=dict(dist='norm', loc=0., scale=0.5), fd=dict(eps=2.), latex=r'\sigma_v'),
        ], tracers)

    def __init__(self, k=None, template=None, ells=(0, 2, 4), mu=8, fog='lorentzian', tracers=None, params=None, **kwargs):
        # Nodes (Parameters + Calculator deps) and their update() live in __init__.
        vc = type(self).propose_params(tracers=tracers)
        if params is not None:
            vc = vc + VariableCollection(params)
        assign_params(self, vc, tracers)
        if k is None:
            k = np.linspace(0.01, 0.2, 101)
        self.k = np.asarray(k, dtype='f8')
        self.ells = tuple(ells)
        if template is None:
            template = DirectSpectrum2Template()
        self.template = template
        kin = np.geomspace(1e-3, max(2., self.k[-1] * 2.), 500)
        self.template.update(k=kin)

    def __post_init__(self, k=None, template=None, ells=(0, 2, 4), mu=8, fog='lorentzian', tracers=None, params=None, **kwargs):
        # Non-node setup only (the template node already ran __post_init__ via update()).
        self._fog = str(fog)
        q = self.template.k
        wq = _weights_trapz(q)
        self._k11 = np.linspace(self.k[0] * 0.7, self.k[-1] * 1.3, int(len(self.k) * 1.6 + 0.5))
        self._q = q
        self._wq = wq
        self._kernels = tns_kernels(self._k11, q, wq)
        self._to_poles = ProjectToPoles(mu=mu, ells=self.ells)
        self._mu = self._to_poles.mu

    def __call__(self):
        k = self.k[:, None]
        mu = self._mu
        jac, kap, muap = self.template.ap_k_mu(k, mu)
        f = self.template.f
        if self._fog == 'lorentzian':
            damping = 1. / (1. + (self.sigmav * kap * muap)**2 / 2.)**2.
        else:
            damping = jnp.exp(-(self.sigmav * kap * muap)**2)

        tns_result = tns_pt(self._k11, self._q, self._wq, self.template.pk_dd, *self._kernels)
        table = jnp.concatenate([x[None, :] for x in tns_result[:-2]] + tns_result[-2:], axis=0)
        # table shape: (29, n_k11); interpolate and apply AP + FoG.
        kap_flat = jnp.log10(jnp.ravel(kap))
        table_interp = interpax.interp1d(kap_flat, jnp.log10(self._k11), table.T, method='cubic', extrap=True)
        table = jac * damping * jnp.moveaxis(jnp.reshape(table_interp, kap.shape + (29,)), [0, 1], [1, 2])
        # table shape: (29, n_k, n_mu)

        A_raw = table[12:17]   # (5, n_k, n_mu)
        B_raw = table[17:]     # (12, n_k, n_mu)
        A = jnp.stack([f * A_raw[0] * muap**2,
                       f**2 * (A_raw[1] * muap**2 + A_raw[2] * muap**4),
                       f**3 * (A_raw[3] * muap**4 + A_raw[4] * muap**6)])
        B = jnp.stack([f**2 * (B_raw[0] * muap**2 + B_raw[4] * muap**4),
                       -f**3 * ((B_raw[1] + B_raw[2]) * muap**2 + (B_raw[5] + B_raw[6]) * muap**4 + (B_raw[8] + B_raw[9]) * muap**6),
                       f**4 * (B_raw[3] * muap**2 + B_raw[7] * muap**4 + B_raw[10] * muap**6 + B_raw[11] * muap**8)])

        group1 = self._to_poles(table[:8, None])                        # (8, n_ells, n_k)
        group2 = self._to_poles(f * muap**2 * table[8:11, None])        # (3, n_ells, n_k)
        group3 = self._to_poles(f**2 * muap**4 * table[11:12, None])   # (1, n_ells, n_k)
        A_poles = self._to_poles(A[:, None, :, :])                        # (3, n_ells, n_k)
        B_poles = self._to_poles(B[:, None, :, :])                        # (3, n_ells, n_k)

        self.table = {}
        for pk in group1: self.table[_TNS_TABLE_NAMES[len(self.table)]] = pk
        for pk in group2: self.table[_TNS_TABLE_NAMES[len(self.table)]] = pk
        for pk in group3: self.table[_TNS_TABLE_NAMES[len(self.table)]] = pk
        self.table['A'] = A_poles
        self.table['B'] = B_poles

    def tree_flatten(self):
        return [self.table[n] for n in _TNS_TABLE_NAMES], {'k': self.k, 'ells': self.ells}

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.table = dict(zip(_TNS_TABLE_NAMES, children))
        obj.k = aux['k']
        obj.ells = aux['ells']
        return obj


class TNSTracerSpectrum2Poles(Calculator):
    r"""
    TNS tracer power spectrum multipoles.

    Combines ``TNSPTSpectrum2Poles`` components with a full 1-loop bias expansion
    (b1, b2, bs, b3) plus shot noise.
    For the matter (unbiased) power spectrum set b1=1 and all other bias parameters to 0.

    Parameters
    ----------
    k : array, default=None
        Output wavenumbers [h/Mpc].
    pt : TNSPTSpectrum2Poles, default=None
        Matter PT module. A default instance is created if None.
    ells : tuple of int, default=(0, 2, 4)
        Multipole orders.
    template : template calculator, default=None
        Passed to the pt module if provided.
    nbar : float, default=1e-4
        Number density [(Mpc/h)^-3]. ``sn0`` parameter is in units of ``1/nbar``.
    """

    @classmethod
    def propose_params(cls, tracers=None):
        """Return a proposed :class:`~desilike.parameter.VariableCollection` for this theory.

        Parameters
        ----------
        tracers : str, (str, str), or None, default=None

        Returns
        -------
        VariableCollection
        """
        return propose_params_multitracer([
            Parameter('b1', value=1., prior=dict(limits=[0., 4.]),
                      ref=dict(limits=[1., 2.]), latex='b_1'),
            Parameter('b2', value=0., prior=dict(dist='norm', loc=0., scale=15.),
                      ref=dict(dist='norm', loc=0., scale=0.5), latex='b_2'),
            Parameter('bs', value=0., fixed=True, prior=dict(dist='norm', loc=0., scale=15.),
                      ref=dict(dist='norm', loc=0., scale=0.5), latex='b_s'),
            Parameter('b3', value=0., fixed=True, latex='b_3'),
            Parameter('sn0', value=0., prior=dict(dist='norm', loc=0., scale=1000.),
                      ref=dict(dist='norm', loc=0., scale=0.1), latex='s_{n,0}'),
            Parameter('sigmav', value=3., prior=dict(dist='norm', loc=0., scale=20., limits=[0., 10.]),
                      ref=dict(dist='norm', loc=0., scale=0.5), fd=dict(eps=2.), latex=r'\sigma_v'),
        ], tracers)

    def __init__(self, k=None, pt=None, ells=(0, 2, 4), template=None, nbar=1e-4, tracers=None, params=None, **kwargs):
        # Nodes (Parameters + Calculator deps) and their update() live in __init__.
        vc = type(self).propose_params(tracers=tracers)
        if params is not None:
            vc = vc + VariableCollection(params)
        # sigmav is owned by the PT; separate it and route to PT.
        sigmav_vc = vc.select(basename='sigmav')
        assign_params(self, vc - sigmav_vc, tracers)
        if k is None:
            k = np.linspace(0.01, 0.2, 101)
        self.k = np.asarray(k, dtype='f8')
        self.ells = tuple(ells)
        if pt is None:
            pt = TNSPTSpectrum2Poles(tracers=tracers, params=sigmav_vc if len(sigmav_vc) else None, **kwargs)
        self.pt = pt
        self.pt.update(k=self.k, ells=self.ells)
        if template is not None:
            self.pt.update(template=template)

    def __post_init__(self, k=None, pt=None, ells=(0, 2, 4), template=None, nbar=1e-4, tracers=None, params=None, **kwargs):
        # Non-node setup only.
        self._nbar = float(nbar)

    def __call__(self):
        b1, b2, bs, b3 = self.b1, self.b2, self.bs, self.b3
        bs2 = bs - 4. / 7. * (b1 - 1.)
        b3nl = b3 + 32. / 315. * (b1 - 1.)
        sn = jnp.array([(ell == 0) for ell in self.ells], dtype='f8')[:, None] * self.sn0.value / self._nbar
        self.poles = (b1**2 * self.pt.table['pk_dd'] + 2. * b1 * self.pt.table['pk_dt']
                      + self.pt.table['pk_tt'] + sn)
        self.poles += (2 * b1 * b2 * self.pt.table['pk_b2d'] + 2. * b1 * bs2 * self.pt.table['pk_bs2d']
                       + 2 * b1 * b3nl * self.pt.table['pk_sig3sq'] + b2**2 * self.pt.table['pk_b22']
                       + 2 * b2 * bs2 * self.pt.table['pk_b2s2'] + bs2**2 * self.pt.table['pk_bs22']
                       + b2 * self.pt.table['pk_b2t'] + b3nl * self.pt.table['pk_sig3sq'])
        self.poles += b1**2 * (self.pt.table['A'][0] + self.pt.table['B'][0])
        self.poles += b1 * (self.pt.table['A'][1] + self.pt.table['B'][1])
        self.poles += self.pt.table['A'][2] + self.pt.table['B'][2]
        return self.poles

    def tree_flatten(self):
        return [self.poles], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.poles = children[0]
        return obj


class TNSTracerCorrelation2Poles(Calculator):
    r"""
    TNS tracer correlation function multipoles via FFTLog.

    The FFTLog Hankel transform is linear, so a transformation matrix is precomputed
    at build time and applied as a JAX einsum in ``__call__``.

    Parameters
    ----------
    s : array, default=None
        Output separations [Mpc/h]. Defaults to np.linspace(20., 200., 181).
    pt : TNSTracerSpectrum2Poles, default=None
        Tracer spectrum module. A default instance is created if None.
    ells : tuple of int, default=(0, 2, 4)
        Multipole orders.
    template : template calculator, default=None
        Passed to the pt module if provided.
    """

    @classmethod
    def propose_params(cls, tracers=None, **kwargs):
        """Delegate to :meth:`TNSTracerSpectrum2Poles.propose_params`."""
        return TNSTracerSpectrum2Poles.propose_params(tracers=tracers, **kwargs)

    def __init__(self, s=None, pt=None, ells=(0, 2, 4), template=None, tracers=None, params=None, **kwargs):
        # Nodes (Calculator deps) and their update() live in __init__.
        if s is None:
            s = np.linspace(20., 200., 181)
        self.s = np.asarray(s, dtype='f8')
        self.ells = tuple(ells)
        kin = np.geomspace(1e-4, 0.6, 300)
        if pt is None:
            pt = TNSTracerSpectrum2Poles(tracers=tracers, params=params, **kwargs)
        self.pt = pt
        self.pt.update(k=kin, ells=self.ells)
        if template is not None:
            self.pt.update(template=template)

    def __post_init__(self, s=None, pt=None, ells=(0, 2, 4), template=None, tracers=None, params=None, **kwargs):
        # Non-node setup only.
        self._to_correlation = SpectrumToCorrelation(s=self.s, ells=self.ells, kin=np.geomspace(1e-4, 0.6, 300))

    def __call__(self):
        self.poles = self._to_correlation(self.pt.poles)
        return self.poles

    def tree_flatten(self):
        return [self.poles], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.poles = children[0]
        return obj


@functools.lru_cache(maxsize=16)
def _velocileptors_pt(name, options):
    """velocileptors' JAX ``LPT_RSD`` (``name='LPT_RSD'``) or real-space ``CLEFT`` (``name='CLEFT'``), with its FFTLog kernels on the q grid of
    ``options`` (a sorted tuple of items), built once per options."""
    options = dict(options)
    if name == 'LPT_RSD':
        from velocileptors.LPT.lpt_rsd_jax import LPT_RSD
        return LPT_RSD(**options)
    from velocileptors.LPT.cleft_jax import CLEFT
    return CLEFT(**{key: options[key] for key in ['cutoff', 'jn', 'N', 'extrap_min', 'extrap_max']})


class LPTVelocileptorsPTSpectrum2Poles(Calculator):
    r"""
    Velocileptors LPT matter power spectrum multipoles, in two stages (velocileptors' refactor-jax ``velocileptors.LPT.lpt_rsd_jax``):
    ``table`` holds the q-space functions of the linear power (stage 1, JAX: velocileptors.Utils.qfuncfft_jax), independent of f and AP and homogeneous in the
    amplitude (``lpt_rsd_jax.QFUNC_DEGREES``); :meth:`bias_table` runs the RSD integrals (resummed exponential, G series, FFTLog), AP and
    the multipoles in JAX on them (stage 2), equal to ``velocileptors.LPT.lpt_rsd_fftw.LPT_RSD.make_pltable`` to 5e-12.
    Exposes ``f``, ``qpar``, ``qper``, ``sigma8``, ``fsigma8``, ``sigma8_fid``. Emulated by :class:`LPTEmulator`.

    Parameters
    ----------
    k : array, default=None
        Output wavenumbers [h/Mpc].
    template : DirectSpectrum2Template, default=None
    ells : tuple of int, default=(0, 2, 4)
    mu : int, default=4
        Gauss-Legendre mu order for AP integration.
    **kwargs :
        Velocileptors options: ``use_Pzel``, ``kIR``, ``cutoff``, ``extrap_min``, ``extrap_max``, ``N``, ``jn``.
    """

    # JAX-native since velocileptors' stage 1 is (qfuncfft_jax, 2026-12-05): jitted with the pipeline, differentiated analytically
    # what the state is, for emulator caches keyed on options (the JAX q-functions are the numpy ones' to rounding: same tag)
    _emulator_cache_tag = 'lpt-qfuncs-v3'
    # N = 800 over 1e-2 < q < 1e4 Mpc/h (was 4000 over 1e-3 - 1e5): stage 2 x5 faster (FFTs of 2048), P0, P2 within 5e-4 of N = 4000,
    # the floor being the k interpolation of :meth:`bias_table`
    _lpt_defaults = dict(use_Pzel=False, kIR=0.2, cutoff=10, extrap_min=-4, extrap_max=2, N=800, jn=5)

    @classmethod
    def install(cls, installer):
        installer.pip('git+https://github.com/sfschen/velocileptors')

    def __init__(self, k=None, template=None, ells=(0, 2, 4), mu=4, **kwargs):
        # Nodes (Calculator deps) and their update() live in __init__.
        if k is None:
            k = _velocileptors_kvec(np.linspace(0.01, 0.5, 200))
        self.k = np.asarray(k, dtype='f8')
        self.ells = tuple(ells)
        if template is None:
            template = DirectSpectrum2Template()
        self.template = template
        self.template.update(k=np.geomspace(min(1e-4, self.k[0] / 2.), max(2., self.k[-1] * 2.), 500))

    def __post_init__(self, k=None, template=None, ells=(0, 2, 4), mu=4, **kwargs):
        # Non-node setup only.
        self.nmu = int(mu)
        self._options = tuple(sorted((name, kwargs.get(name, value)) for name, value in self._lpt_defaults.items()))

    def __call__(self):
        self.table = _velocileptors_pt('LPT_RSD', self._options).qfuncs(np.asarray(self.template.k), jnp.asarray(self.template.pk_dd))
        self.f = jnp.asarray(self.template.f)
        self.qpar = jnp.asarray(self.template.qpar)
        self.qper = jnp.asarray(self.template.qper)
        self.sigma8 = jnp.asarray(self.template.sigma8)
        self.fsigma8 = jnp.asarray(self.template.fsigma8)
        self.sigma8_fid = jnp.asarray(self.template.sigma8_fid)

    def bias_table(self, k=None):
        """The ``(len(ells), len(k), 19)`` multipoles of the 19 bias-term columns at ``k`` (default: ``self.k``): stage 2 in JAX on the
        (possibly emulated) q-functions. Run on a compact grid, its cost being linear in the number of k, and interpolated (cubic) to ``k``:
        dk = 0.0075 above 0.02 h/Mpc gives P0, P2 within 5e-4 of dk = 0.005 (0.01: 1e-3, the BAO wiggles)."""
        k = self.k if k is None else np.asarray(k)
        step = 0.0075
        kgrid = np.concatenate([np.geomspace(min(5e-4, k[0]), 0.02, 8, endpoint=False), np.arange(0.02, max(0.25, k[-1]) + 1.5 * step, step)])
        poles = _velocileptors_pt('LPT_RSD', self._options).make_pltable(self.table, self.f, kgrid, apar=self.qpar, aperp=self.qper, ngauss=self.nmu)  # (3, nk, 19)
        poles = jnp.stack([poles[(0, 2, 4).index(ell)] for ell in self.ells])
        return interpax.interp1d(jnp.asarray(k), jnp.asarray(kgrid), jnp.moveaxis(poles, 1, 0), method='cubic', extrap=True).swapaxes(0, 1)

    def real_space_table(self, k):
        r"""The ``(len(k), 13)`` real-space spectra at ``k`` [h/Mpc]: velocileptors' one-loop CLEFT (``velocileptors.LPT.cleft_jax``, equal
        to ``cleft_fftw.CLEFT.make_ptable`` to 4e-12), on the same (possibly emulated) q-functions as the multipoles -- CLEFT reads the
        q-functions of ``lpt_rsd_jax`` (its full linear displacement being their sum, whatever ``kIR``). Columns 0 to 11 are the Lagrangian
        bias basis :math:`(1, b_1, b_1^2, b_2, b_1 b_2, b_2^2, b_s, b_1 b_s, b_2 b_s, b_s^2, b_3, b_1 b_3)`, 12 the Zel'dovich spectrum.
        Cost linear in the number of ``k``."""
        return _velocileptors_pt('CLEFT', self._options).make_ptable(self.table, jnp.asarray(k))[:, 1:]

    def get_emulator_cls(self):
        """:class:`LPTEmulator`: the q-functions emulated, (w0_fld, wa_fld, logA), f and AP routed exactly, h preconditioned."""
        return LPTEmulator

    def tree_flatten(self):
        return ({'table': self.table, 'f': self.f, 'qpar': self.qpar, 'qper': self.qper, 'sigma8': self.sigma8, 'fsigma8': self.fsigma8,
                 'sigma8_fid': self.sigma8_fid},
                {'k': self.k, 'ells': self.ells, 'nmu': self.nmu, 'options': self._options})

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        for name, value in children.items():
            setattr(obj, name, value)
        obj.k, obj.ells, obj.nmu, obj._options = aux['k'], aux['ells'], aux['nmu'], aux['options']
        return obj



class LPTVelocileptorsRealSpaceSpectrum(Calculator):
    r"""
    The real-space LPT table of a :class:`LPTVelocileptorsPTSpectrum2Poles` at wavenumbers ``k``: velocileptors' one-loop CLEFT on the pt's
    q-functions (:meth:`LPTVelocileptorsPTSpectrum2Poles.real_space_table`), the 12 Lagrangian bias columns
    :math:`(1, b_1, b_1^2, b_2, b_1 b_2, b_2^2, b_s, b_1 b_s, b_2 b_s, b_s^2, b_3, b_1 b_3)` and the Zel'dovich spectrum. What the angular
    spectra read; emulated by :class:`LPTRealSpaceEmulator`.

    Parameters
    ----------
    pt : LPTVelocileptorsPTSpectrum2Poles, default=None
        The pt; ``None`` builds one with ``ells=(0,)``.
    k : array, default=None
        Wavenumbers [h/Mpc], kept up to the pt's ``cutoff``. Defaults to 80 points from 5e-4 to 10 h/Mpc.

    Attributes set by ``__call__``
    ------------------------------
    table : array (nk, 13)
        The table at ``k``.
    sigma8, sigma8_fid : float
        The pt's, normalizing the amplitude.
    """

    # what the state is, for emulator caches keyed on options (v3: the linear power cubic in the template's grid, emulated in log over a
    # power-law baseline)
    _emulator_cache_tag = 'lpt-real-space-v3'

    def __init__(self, pt=None, k=None):
        if pt is None:
            pt = LPTVelocileptorsPTSpectrum2Poles(ells=(0,))
        self.pt = pt
        # the template, for the emulator's run-time scalars (sigma8) and fiducial
        self.template = pt.template

    def __post_init__(self, pt=None, k=None):
        k = np.geomspace(5e-4, 10., 80) if k is None else np.asarray(k, dtype='f8')
        # the pt's velocileptors options, kept for the emulated class (which has no pt)
        self._options = self.pt._options
        # beyond the pt's linear-power cutoff, the table is meaningless (and turns NaN)
        self.k = k[k <= float(dict(self._options)['cutoff'])]

    def __call__(self):
        self.table = self.pt.real_space_table(self.k)
        self.sigma8, self.sigma8_fid = self.pt.sigma8, self.pt.sigma8_fid

    def get_emulator_cls(self):
        """:class:`LPTRealSpaceEmulator`."""
        return LPTRealSpaceEmulator

    def tree_flatten(self):
        return {'table': self.table, 'sigma8': self.sigma8, 'sigma8_fid': self.sigma8_fid}, {'k': self.k, 'options': self._options}

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        for name, value in children.items():
            setattr(obj, name, value)
        obj.k, obj._options = aux['k'], aux['options']
        return obj


class LPTVelocileptorsRSDTablePTSpectrum2Poles(LPTVelocileptorsPTSpectrum2Poles):
    r"""
    :class:`LPTVelocileptorsPTSpectrum2Poles` with stage 2 tabulated before AP: ``table`` holds velocileptors' 13 ``p_integrals`` terms at
    the true :math:`(k, \nu)`, on Chebyshev-Lobatto nodes in :math:`\nu^2` over [0, 1] (``nu_nodes`` of them) and a fixed k grid (to twice
    the largest output k); :meth:`bias_table` applies AP per observed Gauss-Legendre :math:`\nu` (Lagrange in the true :math:`\nu^2`,
    not-a-knot cubic spline in the true k), adds the counterterm and stochastic columns and takes the multipoles, as ``make_pltable``.
    The table is read at :math:`k s` and divided by :math:`s^3`, ``dilation`` :math:`s` being one here and the reference-frame dilation
    of the emulated table. Serves :meth:`bias_table` only. Emulated by :class:`LPTRSDTableEmulator`.

    Parameters
    ----------
    nu_nodes : int, default=9
        Number of Chebyshev-Lobatto nodes in :math:`\nu^2`.

    Other parameters are those of :class:`LPTVelocileptorsPTSpectrum2Poles`.
    """
    # what the state is, for emulator caches keyed on options
    _emulator_cache_tag = 'lpt-rsd-table-v3'  # v3: the linear power cubic in the template's grid, emulated in log over a power-law baseline

    def __init__(self, k=None, template=None, ells=(0, 2, 4), mu=4, nu_nodes=9, **kwargs):
        super().__init__(k=k, template=template, ells=ells, mu=mu, **kwargs)

    def __post_init__(self, k=None, template=None, ells=(0, 2, 4), mu=4, nu_nodes=9, **kwargs):
        super().__post_init__(k=k, template=template, ells=ells, mu=mu, **kwargs)
        self._nu2_nodes = tuple((0.5 * (1. - np.cos(np.pi * np.arange(nu_nodes) / (nu_nodes - 1)))).tolist())
        # 8 log-spaced to 0.02, then a step of 0.0075 to 0.6125 for outputs up to 0.5 (covering k' s for the AP and dilation of the box), the
        # upper end scaling with the largest output k beyond 0.5
        step = 0.0075
        self._k_table = tuple(np.concatenate([np.geomspace(5e-4, 0.02, 8, endpoint=False), np.arange(0.02, 1.24 * max(0.5, self.k[-1]), step)]).tolist())

    def __call__(self):
        super().__call__()
        qfuncs, lpt = self.table, _velocileptors_pt('LPT_RSD', self._options)
        self.table = jnp.stack([lpt._map_k(qfuncs, lpt._rsd_facs(qfuncs, self.f, nu), jnp.asarray(self._k_table)) for nu in np.sqrt(self._nu2_nodes)])
        self.dilation = 1.

    def bias_table(self, k=None):
        """The ``(len(ells), len(k), 19)`` multipoles of the 19 bias-term columns at ``k`` (default: ``self.k``), from the table, with AP: as
        ``make_pltable`` (ngauss = ``nmu``)."""
        k = jnp.asarray(self.k if k is None else k)
        # not interpax.CubicSpline: its per-column tridiagonal solves are one cuSPARSE launch each on GPU (see cubic_spline)
        k_table, table = np.array(self._k_table), jnp.moveaxis(self.table, 1, 0)
        spline = lambda k_eval: jnp.moveaxis(cubic_spline(k_eval, k_table, table), 0, 1)  # (nnu, nk, 13)
        nodes, weights = np.polynomial.legendre.leggauss(2 * self.nmu)
        nodes, weights = nodes[:self.nmu], weights[:self.nmu]  # P is even in nu: the negative half, weights doubled below
        pknu = []
        for nu in nodes:
            # the true (k, nu) of the observed ones
            factor = jnp.sqrt(1. + nu**2 * ((self.qper / self.qpar)**2 - 1.))
            k_true = factor / self.qper * k
            nu_true = nu * self.qper / self.qpar / factor
            terms = jnp.tensordot(lagrange_weights(np.array(self._nu2_nodes), nu_true**2), spline(k_true * self.dilation), axes=1) / self.dilation**3  # (nk, 13)
            columns = [terms[:, :-1]] + [(k_true**2 * nu_true**(2 * power) * terms[:, -1])[:, None] for power in range(4)]
            columns += [jnp.ones_like(k_true)[:, None], (k_true**2 * nu_true**2)[:, None], (k_true**4 * nu_true**4)[:, None]]
            pknu.append(jnp.concatenate(columns, axis=1))
        pknu = jnp.stack(pknu)  # (nmu, nk, 19)
        poles = [(2 * ell + 1) * jnp.sum((weights * np.polynomial.legendre.Legendre.basis(ell)(nodes))[:, None, None] * pknu, axis=0) for ell in self.ells]
        return jnp.stack(poles) / (self.qpar * self.qper**2)

    def real_space_table(self, k):
        raise NotImplementedError('LPTVelocileptorsRSDTablePTSpectrum2Poles serves the RSD multipoles (bias_table) only')

    def get_emulator_cls(self):
        """:class:`LPTRSDTableEmulator`."""
        return LPTRSDTableEmulator

    def tree_flatten(self):
        return ({'table': self.table, 'dilation': self.dilation, 'f': self.f, 'qpar': self.qpar, 'qper': self.qper, 'sigma8': self.sigma8,
                 'fsigma8': self.fsigma8, 'sigma8_fid': self.sigma8_fid},
                {'k': self.k, 'ells': self.ells, 'nmu': self.nmu, 'options': self._options, 'nu2_nodes': self._nu2_nodes, 'k_table': self._k_table})

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        for name, value in children.items():
            setattr(obj, name, value)
        obj.k, obj.ells, obj.nmu, obj._options = aux['k'], aux['ells'], aux['nmu'], aux['options']
        obj._nu2_nodes, obj._k_table = aux['nu2_nodes'], aux['k_table']
        return obj


class LPTVelocileptorsTracerSpectrum2Poles(Calculator):
    r"""
    Velocileptors LPT tracer power spectrum multipoles.

    Parameters
    ----------
    k : array, default=None
        Output wavenumbers [h/Mpc].
    pt : LPTVelocileptorsPTSpectrum2Poles, default=None
    ells : tuple of int, default=(0, 2, 4)
    template : template calculator, default=None
    prior_basis : str, default='physical'
        ``'physical'``: sigma8-normalised bias, Lagrangian but ``b2`` Eulerian, as FOLPS' physical bases (see
        :func:`_velocileptors_physical_to_standard`); parameters ``b1, b2, bs, b3, alpha0, ..., sn0, sn2, sn4`` with physical priors.
        ``'physical_aap'``: the same with the AP rescaling.
        Otherwise: same parameter names, standard velocileptors priors.
    fsat : float, default=None
        Satellite fraction for the physical stochastic terms.  Defaults to
        ``get_physical_stochastic_settings()['fsat']``.  Pass the output of
        :func:`get_physical_stochastic_settings` directly for a specific tracer.
    sigv : float, default=None
        Velocity dispersion for the physical stochastic terms.  Defaults to
        ``get_physical_stochastic_settings()['sigv']``.
    nbar : float, default=1e-4
        Number density [(Mpc/h)^-3]. Stochastic terms are in units of ``1/nbar``.
    """

    @classmethod
    def propose_params(cls, tracers=None, prior_basis='physical'):
        """Return a proposed :class:`~desilike.parameter.VariableCollection` for this theory.

        Parameters
        ----------
        tracers : str, (str, str), or None, default=None
        prior_basis : str, default='physical'

        Returns
        -------
        VariableCollection
        """
        return propose_params_multitracer(_velocileptors_default_params(prior_basis), tracers)

    def __init__(self, k=None, pt=None, ells=(0, 2, 4), template=None, prior_basis='physical',
                 fsat=None, sigv=None, rvir=None, nbar=1e-4, tracers=None, params=None, **kwargs):
        # Nodes (Parameters + Calculator deps) and their update() live in __init__.
        vc = type(self).propose_params(tracers=tracers, prior_basis=prior_basis)
        if params is not None:
            vc = vc + VariableCollection(params)
        assign_params(self, vc, tracers)
        if k is None:
            k = np.linspace(0.01, 0.2, 101)
        self.k = np.asarray(k, dtype='f8')
        self.ells = tuple(ells)
        if pt is None:
            pt = LPTVelocileptorsPTSpectrum2Poles(**kwargs)
        self.pt = pt
        self.pt.update(k=_velocileptors_kvec(self.k), ells=self.ells)
        if template is not None:
            self.pt.update(template=template)

    def __post_init__(self, k=None, pt=None, ells=(0, 2, 4), template=None, prior_basis='physical', fsat=None, sigv=None, rvir=None, nbar=1e-4, tracers=None, **kwargs):
        # Non-node setup only.
        self._prior_basis = prior_basis
        self._nbar = float(nbar)
        settings = get_physical_stochastic_settings()
        self._fsat = float(fsat) if fsat is not None else settings['fsat']
        self._sigv = float(sigv) if sigv is not None else settings['sigv']

    def __call__(self):
        if self._prior_basis == 'standard':
            pars = jnp.array([self.b1, self.b2, self.bs, self.b3,
                               self.alpha0, self.alpha2, self.alpha4, self.alpha6,
                               self.sn0, self.sn2, self.sn4])
        else:
            f = self.pt.fsigma8 / self.pt.sigma8
            A = self.pt.sigma8 / self.pt.sigma8_fid
            qpar = self.pt.qpar
            qper = self.pt.qper
            A_AP = 1. / (qper**2 * qpar) if 'aap' in self._prior_basis else 1.
            pars = _velocileptors_physical_to_standard(self.b1, self.b2, self.bs, self.b3,
                                                  self.alpha0, self.alpha2, self.alpha4, self.alpha6,
                                                  self.sn0, self.sn2, self.sn4,
                                                  f, self._fsat, self._sigv, self._nbar, A=A, A_AP=A_AP, rept=False)
        self.poles = _velocileptors_combine_bias_terms_spectrum2_poles(self.pt.bias_table(self.k), pars, nd=1.)
        return self.poles

    def tree_flatten(self):
        return [self.poles], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.poles = children[0]
        return obj


class LPTVelocileptorsTracerCorrelation2Poles(Calculator):
    r"""
    Velocileptors LPT tracer correlation function multipoles via FFTLog.

    Parameters
    ----------
    s : array, default=None
        Output separations [Mpc/h].
    pt : LPTVelocileptorsTracerSpectrum2Poles, default=None
    ells : tuple of int, default=(0, 2, 4)
    template : template calculator, default=None
    prior_basis : str, default='physical'
    """

    @classmethod
    def propose_params(cls, tracers=None, **kwargs):
        """Delegate to :meth:`LPTVelocileptorsTracerSpectrum2Poles.propose_params`."""
        return LPTVelocileptorsTracerSpectrum2Poles.propose_params(tracers=tracers, **kwargs)

    def __init__(self, s=None, pt=None, ells=(0, 2, 4), template=None, prior_basis='physical', tracers=None, params=None, **kwargs):
        # Nodes (Calculator deps) and their update() live in __init__.
        if s is None:
            s = np.linspace(20., 200., 181)
        self.s = np.asarray(s, dtype='f8')
        self.ells = tuple(ells)
        kin = np.geomspace(1e-4, 0.6, 300)
        if pt is None:
            pt = LPTVelocileptorsTracerSpectrum2Poles(prior_basis=prior_basis, tracers=tracers, params=params, **kwargs)
        self.pt = pt
        self.pt.update(k=kin, ells=self.ells)
        if template is not None:
            self.pt.update(template=template)

    def __post_init__(self, s=None, pt=None, ells=(0, 2, 4), template=None, prior_basis='physical', tracers=None, params=None, **kwargs):
        # Non-node setup only.
        self._to_correlation = SpectrumToCorrelation(s=self.s, ells=self.ells, kin=np.geomspace(1e-4, 0.6, 300))

    def __call__(self):
        self.poles = self._to_correlation(self.pt.poles)
        return self.poles

    def tree_flatten(self):
        return [self.poles], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.poles = children[0]
        return obj


class REPTVelocileptorsPTSpectrum2Poles(Calculator):
    r"""
    Velocileptors REPT matter power spectrum multipoles, in two stages.

    Stage 1 (:meth:`__call__`, ``velocileptors.EPT.ept_fullresum_varyDz_nu_fftw.REPT``, numpy): ``table``, a dict of its one-loop tables
    from the linear power on its ``kv`` grid (``(ncolumns, nkv)`` arrays), plus ``fk_over_f``. They are independent of f, AP and the IR
    damping, and homogeneous in the linear amplitude: plin and sigma^2_bao as A, the loop tables as A^2 (measured log ratios 1.000000 /
    2.000000), but for the first column of pk, vk, s0, s2, where velocileptors subtracts the linear power and leaves a degree-1 remainder
    <~ 1e-3 P_L. Stage 2 (:meth:`bias_table`, JAX): velocileptors' ``compute_redshift_space_power_multipoles_tables``, transcribed. The
    split is what lets :class:`REPTEmulator` route (w0_fld, wa_fld, logA), f and AP exactly, as :class:`FOLPSDEmulator` does for folps.
    Exposes ``f``, ``qpar``, ``qper``, ``sigma8``, ``fsigma8``, ``sigma8_fid``.

    Parameters
    ----------
    k : array, default=None
        Output wavenumbers [h/Mpc].
    template : DirectSpectrum2Template, default=None
    ells : tuple of int, default=(0, 2, 4)
    mu : int, default=4
    **kwargs :
        REPT options: ``rbao``, ``sbao``, ``beyond_gauss``, ``one_loop``, ``shear``, ``cutoff``, ``jn``, ``N``, ``extrap_min``, ``extrap_max``, ``import_wisdom``, ``nthreads``.
    """

    _is_external = True
    # what the state is, for emulator caches keyed on options: bumped with any change of the state layout
    _emulator_cache_tag = 'rept-stage1-v2'
    _rept_defaults = dict(rbao=110, sbao=None, beyond_gauss=True, one_loop=True, shear=True, cutoff=20, jn=5, N=4000, extrap_min=-4, extrap_max=3, import_wisdom=False)
    # velocileptors' stage-1 tables kept: short name -> (REPT attribute, number of columns after k)
    _tables = {'pk': ('pktable', 7), 'vk': ('vktable', 7), 's0': ('s0ktable', 5), 's2': ('s2ktable', 5), 'g1': ('g1ktable', 2), 'g3': ('g3ktable', 2)}
    # REPT.compute_redshift_space_power_table_at_mu: the (pk, vk, s, g) columns (1-based; 0: no such term) and whether the kk term enters,
    # of the 12 bias terms [1, b1, b1^2, b2, b1 b2, b2^2, bs, b1 bs, b2 bs, bs^2, b3, b1 b3]; then alpha0, alpha2, alpha4, alpha6, sn, sn2, sn4
    _bias_columns = [(0, 0, 1, 1, 1), (0, 1, 2, 2, 0), (1, 2, 3, 0, 0), (0, 3, 4, 0, 0), (2, 4, 0, 0, 0), (4, 0, 0, 0, 0),
                     (0, 5, 5, 0, 0), (3, 6, 0, 0, 0), (5, 0, 0, 0, 0), (6, 0, 0, 0, 0), (0, 7, 0, 0, 0), (7, 0, 0, 0, 0)]

    @classmethod
    def install(cls, installer):
        installer.pip('git+https://github.com/sfschen/velocileptors')

    def __init__(self, k=None, template=None, ells=(0, 2, 4), mu=4, **kwargs):
        # Nodes (Calculator deps) and their update() live in __init__.
        if k is None:
            k = _velocileptors_kvec(np.linspace(0.01, 0.5, 200))
        self.k = np.asarray(k, dtype='f8')
        self.ells = tuple(ells)
        if template is None:
            template = DirectSpectrum2Template()
        self.template = template
        self.template.update(with_now='peakaverage')
        self.template.update(k=np.geomspace(min(1e-4, self.k[0] / 2.), max(2., self.k[-1] * 2.), 500))

    def __post_init__(self, k=None, template=None, ells=(0, 2, 4), mu=4, **kwargs):
        # Non-node setup only.
        self.nmu = int(mu)
        self._options = {name: kwargs.get(name, val) for name, val in self._rept_defaults.items()}
        self._options['threads'] = get_nthreads(kwargs.get('nthreads'))

    def __call__(self):
        from scipy.interpolate import interp1d
        from velocileptors.EPT.ept_fullresum_varyDz_nu_fftw import REPT
        options = {name: value for name, value in self._options.items() if value is not None}
        rept = REPT(np.asarray(self.template.k), np.asarray(self.template.pk_dd), pnw=np.asarray(self.template.pknow_dd), kmin=self.k[0],
                    kmax=self.k[-1], nk=200, **options)
        self.f = float(self.template.f)
        table = {'kv': np.asarray(rept.kv, dtype='f8'), 'plin_nw': np.asarray(rept.plin_nw, dtype='f8'),
                 'plin_w': np.asarray(rept.plin_w, dtype='f8'), 'sigma2_bao': np.asarray(rept.sigma_squared_bao, dtype='f8')}
        for short, (name, ncolumns) in self._tables.items():
            for part in ('nw', 'w'):
                table[f'{short}_{part}'] = np.asarray(getattr(rept, f'{name}_{part}')[:, 1:ncolumns + 1].T, dtype='f8')
        for part in ('nw', 'w'):
            table[f'kk_{part}'] = np.array([getattr(rept, f'k{index:d}_{part}') for index in (0, 2, 4)], dtype='f8')
        # the scale dependence of the growth rate (massive neutrinos), as a shape: f itself comes with the background scalars
        log10_fk = np.log10(np.clip(np.asarray(self.template.fk), 1e-30, None))
        fk = 10.**interp1d(np.log10(np.asarray(self.template.k)), log10_fk, kind='cubic', fill_value='extrapolate', assume_sorted=True)(np.log10(rept.kv))
        table['fk_over_f'] = np.asarray(fk / self.f, dtype='f8')
        self.table = table
        self.qpar = float(self.template.qpar)
        self.qper = float(self.template.qper)
        self.sigma8 = float(self.template.sigma8)
        self.fsigma8 = float(self.template.fsigma8)
        self.sigma8_fid = float(self.template.sigma8_fid)

    def bias_table(self, k=None):
        r"""The ``(len(ells), len(k), 19)`` multipoles of the 19 bias-term columns at ``k`` (default: ``self.k``), from the (possibly emulated)
        stage-1 ``table``, in JAX: ``REPT.compute_redshift_space_power_multipoles_tables`` (``Dz = 1``), transcribed. Per observed
        :math:`\mu` node, the true :math:`\mu` and :math:`k` from AP, the IR damping :math:`\exp[-k^2 \Sigma^2 (1 + f(2 + f)\mu^2) / 2]`, the f
        expansion of the moments, the counterterm and stochastic columns, divided by the AP volume; then the Gauss-Legendre multipoles over
        ``2 nmu`` nodes (P is even in :math:`\mu`: the ``nmu`` negative ones, doubled). One cubic interpolation, from the true to the
        observed k. f is scale dependent (``fk_over_f``)."""
        table = self.table
        k = self.k if k is None else k
        kv = table['kv']
        growth = table['fk_over_f'] * self.f
        nodes, weights = np.polynomial.legendre.leggauss(2 * self.nmu)
        nodes, weights = nodes[:self.nmu], weights[:self.nmu]
        ratio = self.qpar / self.qper
        damp_base = -0.5 * kv**2 * table['sigma2_bao']
        plin_nw, plin_w = table['plin_nw'], table['plin_w']
        # each table with a leading row of zeros, so that column 0 ("no such term") reads zero
        columns_of = {f'{short}_{part}': jnp.concatenate([jnp.zeros_like(kv)[None, :], jnp.asarray(table[f'{short}_{part}'])], axis=0)
                      for short in self._tables for part in ('nw', 'w')}
        pkmu = []
        for node in nodes:
            ap_factor = jnp.sqrt(1. + node**2 * (1. / ratio**2 - 1.))
            mu = node / ratio / ap_factor
            damp_exp = damp_base * (1. + growth * (2. + growth) * mu**2)
            damp_fac = jnp.exp(damp_exp)
            linear = plin_nw + damp_fac * plin_w - damp_exp * damp_fac * plin_w  # linear theory + its IR-resummation compensation
            columns = []
            for pk_index, vk_index, s_index, g_index, with_kk in self._bias_columns:
                value = 0.
                for part, damp in (('nw', 1.), ('w', damp_fac)):
                    term = (columns_of[f'pk_{part}'][pk_index] - growth * kv * mu**2 * columns_of[f'vk_{part}'][vk_index]
                            - 0.5 * growth**2 * kv**2 * mu**2 * (columns_of[f's0_{part}'][s_index] + 0.5 * columns_of[f's2_{part}'][s_index] * (3. * mu**2 - 1.))
                            + 1. / 6. * growth**3 * (kv * mu)**3 * (columns_of[f'g1_{part}'][g_index] * mu + columns_of[f'g3_{part}'][g_index] * mu**3))
                    if with_kk:
                        kk = table[f'kk_{part}']
                        term = term + 1. / 24. * growth**4 * (kv * mu)**4 * (kk[0] + kk[1] * mu**2 + kk[2] * mu**4)
                    value = value + damp * term
                if pk_index == 1: value = value + linear
                if vk_index == 1: value = value + 2. * growth * mu**2 * linear
                if s_index == 1: value = value + growth**2 * mu**4 * linear
                columns.append(value)
            damped = plin_nw + damp_fac * plin_w
            columns += [kv**2 * mu**(2 * power) * damped for power in range(4)]
            columns += [jnp.ones_like(kv), kv**2 * mu**2, kv**4 * mu**4]
            columns = jnp.stack(columns, axis=-1)  # (nkv, 19)
            kobs = kv * self.qper / ap_factor
            pkmu.append(interpax.interp1d(jnp.asarray(k), kobs, columns, method='cubic', extrap=True) / (self.qper**2 * self.qpar))
        pkmu = jnp.stack(pkmu, axis=0)  # (nmu, nk, 19)
        poles = []
        for ell in self.ells:
            legendre = np.polynomial.legendre.Legendre.basis(ell)(nodes)
            poles.append((2 * ell + 1) * jnp.sum((weights * legendre)[:, None, None] * pkmu, axis=0))
        return jnp.stack(poles, axis=0)

    def get_emulator_cls(self):
        """:class:`REPTEmulator`: (w0_fld, wa_fld, logA), f and AP routed exactly, as :class:`FOLPSDEmulator` for folps."""
        return REPTEmulator

    def tree_flatten(self):
        return ({'table': self.table, 'f': self.f, 'qpar': self.qpar, 'qper': self.qper, 'sigma8': self.sigma8, 'fsigma8': self.fsigma8,
                 'sigma8_fid': self.sigma8_fid},
                {'k': self.k, 'ells': self.ells, 'nmu': self.nmu})

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        for name, value in children.items():
            setattr(obj, name, value)
        obj.k = aux['k']
        obj.ells = aux['ells']
        obj.nmu = aux['nmu']
        return obj


class REPTVelocileptorsTracerSpectrum2Poles(Calculator):
    r"""
    Velocileptors REPT tracer power spectrum multipoles.

    Differs from LPT in the physical-prior bias conversion and co-evolution correction applied to ``bs``/``b3``: in the physical
    bases ``b3`` is FOLPS' (offset of b_td from co-evolution, the cubic bias tied to ``bs``), see :func:`_velocileptors_physical_to_standard`.

    Parameters
    ----------
    k : array, default=None
    pt : REPTVelocileptorsPTSpectrum2Poles, default=None
    ells : tuple of int, default=(0, 2, 4)
    template : template calculator, default=None
    prior_basis : str, default='physical'
    fsat, sigv, nbar : same as LPTVelocileptorsTracerSpectrum2Poles.
    """

    @classmethod
    def propose_params(cls, tracers=None, prior_basis='physical'):
        """Return a proposed :class:`~desilike.parameter.VariableCollection` for this theory.

        Parameters
        ----------
        tracers : str, (str, str), or None, default=None
        prior_basis : str, default='physical'

        Returns
        -------
        VariableCollection
        """
        return propose_params_multitracer(_velocileptors_default_params(prior_basis), tracers)

    def __init__(self, k=None, pt=None, ells=(0, 2, 4), template=None, prior_basis='physical',
                 fsat=None, sigv=None, rvir=None, nbar=1e-4, tracers=None, params=None, **kwargs):
        # Nodes (Parameters + Calculator deps) and their update() live in __init__.
        vc = type(self).propose_params(tracers=tracers, prior_basis=prior_basis)
        if params is not None:
            vc = vc + VariableCollection(params)
        assign_params(self, vc, tracers)
        if k is None:
            k = np.linspace(0.01, 0.2, 101)
        self.k = np.asarray(k, dtype='f8')
        self.ells = tuple(ells)
        if pt is None:
            pt = REPTVelocileptorsPTSpectrum2Poles(**kwargs)
        self.pt = pt
        self.pt.update(k=_velocileptors_kvec(self.k), ells=self.ells)
        if template is not None:
            self.pt.update(template=template)

    def __post_init__(self, k=None, pt=None, ells=(0, 2, 4), template=None, prior_basis='physical', fsat=None, sigv=None, rvir=None, nbar=1e-4, tracers=None, **kwargs):
        # Non-node setup only.
        self._prior_basis = prior_basis
        self._nbar = float(nbar)
        settings = get_physical_stochastic_settings()
        self._fsat = float(fsat) if fsat is not None else settings['fsat']
        self._sigv = float(sigv) if sigv is not None else settings['sigv']

    def __call__(self):
        if self._prior_basis == 'standard':
            pars = jnp.array([self.b1, self.b2, self.bs - (2. / 7.) * (self.b1 - 1.), 3. * self.b3 + (self.b1 - 1.),
                               self.alpha0, self.alpha2, self.alpha4, self.alpha6,
                               self.sn0, self.sn2, self.sn4])
        else:
            f = self.pt.fsigma8 / self.pt.sigma8
            A = self.pt.sigma8 / self.pt.sigma8_fid
            qpar = self.pt.qpar
            qper = self.pt.qper
            A_AP = 1. / (qper**2 * qpar) if 'aap' in self._prior_basis else 1.
            pars = _velocileptors_physical_to_standard(self.b1, self.b2, self.bs, self.b3,
                                                  self.alpha0, self.alpha2, self.alpha4, self.alpha6,
                                                  self.sn0, self.sn2, self.sn4,
                                                  f, self._fsat, self._sigv, self._nbar, A=A, A_AP=A_AP, rept=True)
        self.poles = _velocileptors_combine_bias_terms_spectrum2_poles(self.pt.bias_table(self.k), pars, nd=1.)
        return self.poles

    def tree_flatten(self):
        return [self.poles], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.poles = children[0]
        return obj


class REPTVelocileptorsTracerCorrelation2Poles(Calculator):
    r"""
    Velocileptors REPT tracer correlation function multipoles via FFTLog.

    Parameters
    ----------
    s : array, default=None
    pt : REPTVelocileptorsTracerSpectrum2Poles, default=None
    ells : tuple of int, default=(0, 2, 4)
    template : template calculator, default=None
    prior_basis : str, default='physical'
    """

    @classmethod
    def propose_params(cls, tracers=None, **kwargs):
        """Delegate to :meth:`REPTVelocileptorsTracerSpectrum2Poles.propose_params`."""
        return REPTVelocileptorsTracerSpectrum2Poles.propose_params(tracers=tracers, **kwargs)

    def __init__(self, s=None, pt=None, ells=(0, 2, 4), template=None, prior_basis='physical', tracers=None, params=None, **kwargs):
        # Nodes (Calculator deps) and their update() live in __init__.
        if s is None:
            s = np.linspace(20., 200., 181)
        self.s = np.asarray(s, dtype='f8')
        self.ells = tuple(ells)
        kin = np.geomspace(1e-4, 0.6, 300)
        if pt is None:
            pt = REPTVelocileptorsTracerSpectrum2Poles(prior_basis=prior_basis, tracers=tracers, params=params, **kwargs)
        self.pt = pt
        self.pt.update(k=kin, ells=self.ells)
        if template is not None:
            self.pt.update(template=template)

    def __post_init__(self, s=None, pt=None, ells=(0, 2, 4), template=None, prior_basis='physical', tracers=None, params=None, **kwargs):
        # Non-node setup only.
        self._to_correlation = SpectrumToCorrelation(s=self.s, ells=self.ells, kin=np.geomspace(1e-4, 0.6, 300))

    def __call__(self):
        self.poles = self._to_correlation(self.pt.poles)
        return self.poles

    def tree_flatten(self):
        return [self.poles], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.poles = children[0]
        return obj


class PyBirdPTSpectrum2Poles(Calculator):
    r"""
    PyBird matter power spectrum multipoles (non-JAX).

    PT always uses eftoflss basis with fixed km=0.7 and kr=0.25.
    Configure tracer-specific km and kr on PyBirdTracerSpectrum2Poles.

    Wraps ``pybird.bird.Bird`` + pybird loop integrals.
    Exposes ``P11l``, ``Ploopl``, ``Pctl``, ``Pstl``, ``Pnnlol`` arrays and metadata.

    Parameters
    ----------
    k : array, default=None
    template : DirectSpectrum2Template, default=None
    ells : tuple of int, default=(0, 2, 4)
    accboost : int, default=1
    fftaccboost : int, default=2
    fftbias : float, default=-1.6
    with_stoch : bool, default=True
    with_resum : str or bool, default='full'
    with_ap : bool, default=True
    LambdaIR : float, default=None
        IR cutoff passed to PyBird Resum. None uses 0.1 for with_resum='full', otherwise 1.0.
    """

    _is_external = True

    @classmethod
    def install(cls, installer):
        installer.pip('git+https://github.com/pierrexyz/pybird')

    def __init__(self, k=None, template=None, ells=(0, 2, 4),
                 accboost=1, fftaccboost=2, fftbias=-1.6,
                 with_stoch=True, with_resum='full', with_ap=True, LambdaIR=None, **kwargs):
        # Nodes (Calculator deps) and their update() live in __init__.
        if k is None:
            k = np.linspace(0.01, 0.2, 101)
        self.k = np.asarray(k, dtype='f8')
        self.ells = tuple(ells)
        if template is None:
            template = DirectSpectrum2Template()
        self.template = template

    def __post_init__(self, k=None, template=None, ells=(0, 2, 4),
                      accboost=1, fftaccboost=2, fftbias=-1.6,
                      with_stoch=True, with_resum='full', with_ap=True, LambdaIR=None, **kwargs):
        # Non-node setup only (pybird Common/NonLinear/Resum/Projection are not Nodes).
        self._with_stoch = bool(with_stoch)
        self._with_nnlo = False
        self._with_resum = with_resum
        self._with_ap = bool(with_ap)
        # Fixed PT metadata; tracer-specific scales only enter the bias coefficients.
        self.km = 0.7
        self.kr = 0.25
        from pybird.common import Common
        from pybird.nonlinear import NonLinear
        from pybird.resum import Resum
        from pybird.projection import Projection
        if self.k[0] * 0.8 < 1e-3:
            import warnings
            warnings.warn('pybird does not predict P(k) for k < 0.001 h/Mpc; nan will be replaced by 0')
        # Work around PyBird's IR resummation shape mismatch for Nl < 3 and kmax <= 0.25.
        kmax = self.k[-1] * 1.25
        if with_resum and len(self.ells) < 3 and kmax <= 0.25:
            kmax = 0.26
        self._co = Common(Nl=len(self.ells), kmin=1e-3, kmax=kmax,
                          km=self.km, kr=self.kr, nd=1e-4, eft_basis='eftoflss',
                          halohalo=True, with_cf=False, with_time=True,
                          accboost=float(accboost), optiresum=(with_resum == 'opti'),
                          with_uvmatch=False, exact_time=False, quintessence=False,
                          with_tidal_alignments=False, nonequaltime=False, keep_loop_pieces_independent=False)
        self._nonlinear = NonLinear(load_matrix=False, save_matrix=False, NFFT=256 * int(fftaccboost), fftbias=fftbias, co=self._co)
        # NOTE: theory prediction is sensitive to the chosen value of LambdaIR, better to check with the author
        if LambdaIR is None:
            LambdaIR = 0.1 if with_resum == 'full' else 1.0
        self._resum = Resum(LambdaIR=LambdaIR, NFFT=192, co=self._co)
        self._projection = Projection(self.k, with_ap=with_ap, H_fid=None, D_fid=None, co=self._co)

    def __call__(self):
        from pybird.bird import Bird
        cosmo = {'kk': np.asarray(self.template.k), 'pk_lin': np.asarray(self.template.pk_dd),
                 'pk_lin_2': None, 'f': float(self.template.f), 'DA': 1., 'H': 1.}
        self._pt = Bird(cosmo, with_bias=False, eft_basis=self._co.eft_basis, with_stoch=self._with_stoch,
                        with_nnlo_counterterm=False, co=self._co)
        self._nonlinear.PsCf(self._pt)
        self._pt.setPsCfl()
        if self._with_resum:
            self._resum.PsCf(self._pt, makeIR=True, makeQ=True, setIR=True, setPs=True, setCf=False)
        if self._with_ap:
            self._projection.AP(self._pt, q=(float(self.template.qper), float(self.template.qpar)))
        self._projection.xdata(self._pt)
        self.sigma8 = self.template.sigma8
        self.sigma8_fid = self.template.sigma8_fid
        self.qpar = self.template.qpar
        self.qper = self.template.qper

    def tree_flatten(self):
        _z = jnp.zeros((len(self.ells), 1, len(self.k)))
        P11l = jnp.asarray(self._pt.P11l)
        Ploopl = jnp.asarray(self._pt.Ploopl)
        Pctl = jnp.asarray(self._pt.Pctl)
        Pstl = jnp.asarray(self._pt.Pstl) if self._with_stoch else _z
        Pnnlol = jnp.asarray(self._pt.Pnnlol) if self._with_nnlo else _z
        f = jnp.asarray(self._pt.f)
        return ([P11l, Ploopl, Pctl, Pstl, Pnnlol, f,
                 self.sigma8, self.sigma8_fid, self.qpar, self.qper],
                {'k': self.k, 'ells': self.ells, 'km': self.km, 'kr': self.kr,
                 'eft_basis': self._pt.eft_basis,
                 'with_stoch': self._with_stoch, 'with_nnlo': self._with_nnlo, 'co': self._co})

    @classmethod
    def tree_unflatten(cls, aux, children):
        from pybird.bird import Bird
        obj = object.__new__(cls)
        pt = Bird.__new__(Bird)
        (pt.P11l, pt.Ploopl, pt.Pctl, pt.Pstl, pt.Pnnlol, pt.f,
         obj.sigma8, obj.sigma8_fid, obj.qpar, obj.qper) = children
        pt.eft_basis = aux['eft_basis']
        pt.with_stoch = aux['with_stoch']
        pt.with_nnlo_counterterm = aux['with_nnlo']
        pt.with_bias = False
        pt.co = aux['co']
        pt.with_tidal_alignments = pt.co.with_tidal_alignments
        obj._pt = pt
        obj.k = aux['k']
        obj.ells = aux['ells']
        obj.km = aux['km']
        obj.kr = aux['kr']
        obj._with_stoch = aux['with_stoch']
        obj._with_nnlo = aux['with_nnlo']
        obj._co = aux['co']
        return obj


def _cross_counterterms_mu4(auto_X, auto_Y, b1X, b1Y, f):
    """Convert auto spectrum-level counterterms to cross spectrum-level coefficients up to mu^4.

    Here pair level means power-spectrum level: the inputs describe the XX and YY auto
    pairs, not the XY cross pair. auto_X/Y contain (t0, t2, t4), including signs and f
    factors, with T_X = t0 + t2 mu^2 + t4 mu^4; the common k^2 P_lin is omitted below.

    First recover the field-level parameterization F_X = d0X + d2X mu^2 + d4X mu^4 by matching
    [2 Z_X F_X]_{<=mu^4} = T_X, where Z_X = b1X + f mu^2; do the same for Y.
    Next pair each field-level parameterization with the OTHER tracer's Z1: Z_X F_Y + Z_Y F_X.
    Finally return its mu^0, mu^2 and mu^4 coefficients for the XY pair. Averaging
    T_X and T_Y would instead keep each correction paired with its OWN tracer's Z1.

    The inverse is defined only through mu^4, not by the full ratio T_X / (2 Z_X).
    The generated mu^6 term is discarded before multipole projection, as in the auto model.
    Equal tracers recover the input auto coefficients. Both b1X and b1Y must be nonzero;
    at b1 = 0 a general spectrum-level polynomial has no such field-level inverse.
    """
    d0X = auto_X[0] / (2. * b1X)
    d2X = (auto_X[1] / 2. - f * d0X) / b1X
    d4X = (auto_X[2] / 2. - f * d2X) / b1X
    d0Y = auto_Y[0] / (2. * b1Y)
    d2Y = (auto_Y[1] / 2. - f * d0Y) / b1Y
    d4Y = (auto_Y[2] / 2. - f * d2Y) / b1Y
    return (b1Y * d0X + b1X * d0Y,
            b1Y * d2X + b1X * d2Y + f * (d0X + d0Y),
            b1Y * d4X + b1X * d4Y + f * (d2X + d2Y))


class PyBirdTracerSpectrum2Poles(Calculator):
    r"""
    PyBird tracer power spectrum multipoles.

    Westcoast uses b2p4/b2m4 and ce0/cemono/cequad. Eastcoast uses
    b2t/b2g/db3g, dimensional counterterms c0/c2/c4 and dimensionless Pshot/a0/a2.
    Its sampled db3g has a zero-centred unit-width Gaussian prior, with
    b3g = db3g + 23/42 (b1 - 1) evaluated using the current b1.
    Eastcoast parameterizes counterterms at spectrum level (the auto XX or YY power spectrum).
    In cross mode, recover each field-level parameterization, pair it with the OTHER tracer's Z1,
    then truncate at mu^4 to obtain XY spectrum-level coefficients; both b1 must be nonzero.
    DESI uses b1/b2/dbk2/dbtd and dimensional counterterms alpha0/alpha2/alpha4.
    Its sampled dbk2 and dbtd are zero-centred deviations from the coevolution relations
    bK2 = -2/7 (b1 - 1) and btd = 23/42 (b1 - 1), with Gaussian widths 20 and 1.
    These shifts use the current b1.
    DESI stochastic terms are [sn0 + sn1 (k/knl)^2 + sn2 fsat sigv^2 k^2 mu^2] / nbar, with knl=0.3 h/Mpc.
    sn1 is fixed at zero by default; when freed, its Gaussian prior has mean zero and standard deviation 2.
    Stochastic terms are normalized by nbar and km in _bias_coefficients.
    The PT basis is always eftoflss, independently of this tracer's prior_basis.

    Parameters
    ----------
    k : array, default=None
    pt : PyBirdPTSpectrum2Poles, default=None
    ells : tuple of int, default=(0, 2, 4)
    template : template calculator, default=None
    prior_basis : str, default='DESI'
        One of ``'eftoflss'``, ``'westcoast'``, ``'eastcoast'``, ``'DESI'``.
    rescaling : {None, 'sigma8', 'AP', 'sigma8+AP'}, default='sigma8+AP'
        DESI parameter rescaling (ignored for other prior bases): b1 / (A sqrt(A_AP)), b2 and dbk2 / (A**2 sqrt(A_AP)),
        dbtd / (A**4 A_AP). Disabled factors equal one. Coevolution shifts follow rescaling.
        alpha0/alpha2/alpha4 scale as 1 / (A**2 A_AP); sn0/sn1/sn2 as 1 / A_AP.
        Independent of PT's with_ap.
    nbar : float, default=1e-4
        Number density [(Mpc/h)^-3].
    km, kr : float or pair of floats, default=0.7, 0.25
        Tracer scales for counterterm and stochastic normalization. A pair gives
        one scale per tracer in a cross spectrum; eastcoast counterterms are dimensional.
    cross_sharing_mode : {'bias', 'bias+ctr'}, default='bias+ctr'
        'bias+ctr' shares cross bias and counterterm parameters with autos.
        'bias' shares only bias; cross counterterm parameters are independent of autos.
        Cross stochastic parameters are never shared with autos.
    fsat, sigv : float, default=None
        DESI stochastic normalization; defaults are 0.1 and 5.
        Cross spectra use one spectrum-level fsat and sigv, passed explicitly if needed.
    """

    @classmethod
    def _auto_params(cls, prior_basis):
        """Return default auto_params list for the given prior basis (shared with Correlation variant)."""
        prior_basis = prior_basis or 'eftoflss'
        if prior_basis == 'eftoflss':
            bias = [
                Parameter('b1', value=1.6, prior=dict(limits=[0., 4.]), ref=dict(dist='norm', loc=1.6, scale=0.1), latex='b_1'),
                Parameter('b2', value=0., prior=None, ref=dict(dist='norm', loc=0., scale=1.), latex='b_2'),
                Parameter('b3', value=0., prior=None, ref=dict(dist='norm', loc=0., scale=1.), latex='b_3'),
                Parameter('b4', value=0., prior=None, ref=dict(dist='norm', loc=0., scale=1.), latex='b_4'),
            ]
            counterterms = [
                Parameter('cct', value=0., prior=None, fixed=False, ref=dict(dist='norm', loc=0., scale=1.), latex='c_{ct}'),
                Parameter('cr1', value=0., prior=None, fixed=False, ref=dict(dist='norm', loc=0., scale=1.), latex='c_{r1}'),
                Parameter('cr2', value=0., prior=None, fixed=False, ref=dict(dist='norm', loc=0., scale=1.), latex='c_{r2}'),
            ]
            stochastic = [
                Parameter('ce0', value=0., prior=None, fixed=False,
                          ref=dict(dist='norm', loc=0., scale=1.), latex=R'\epsilon_0'),
                Parameter('ce1', value=0., prior=None, fixed=True,
                          ref=dict(dist='norm', loc=0., scale=1.), latex=R'\epsilon_1'),
                Parameter('ce2', value=0., prior=None, fixed=False,
                          ref=dict(dist='norm', loc=0., scale=1.), latex=R'\epsilon_2'),
            ]
        elif prior_basis == 'DESI':
            bias = [
                Parameter('b1', value=1.6, prior=dict(limits=[0.1, 8.]), ref=dict(dist='norm', loc=1.6, scale=0.1), latex='b_1'),
                Parameter('b2', value=0., prior=dict(dist='norm', loc=0., scale=20.), ref=dict(dist='norm', loc=0., scale=1.), latex='b_2'),
                Parameter('dbk2', value=0., prior=dict(dist='norm', loc=0., scale=20.), ref=dict(dist='norm', loc=0., scale=1.), latex=R'\Delta b_{K^2}'),
                Parameter('dbtd', value=0., prior=dict(dist='norm', loc=0., scale=1.), ref=dict(dist='norm', loc=0., scale=1.), latex=R'\Delta b_\mathrm{td}'),
            ]
            counterterms = [
                Parameter('alpha0', value=0., prior=dict(dist='norm', loc=0., scale=50.), fixed=False,
                          ref=dict(dist='norm', loc=0., scale=1.), latex=R'\alpha_0'),
                Parameter('alpha2', value=0., prior=dict(dist='norm', loc=0., scale=50.), fixed=False,
                          ref=dict(dist='norm', loc=0., scale=1.), latex=R'\alpha_2'),
                Parameter('alpha4', value=0., prior=dict(dist='norm', loc=0., scale=50.), fixed=False,
                          ref=dict(dist='norm', loc=0., scale=1.), latex=R'\alpha_4'),
            ]
            stochastic = [
                Parameter('sn0', value=0., prior=dict(dist='norm', loc=0., scale=2.), fixed=False,
                          ref=dict(dist='norm', loc=0., scale=1.), latex='s_{n,0}'),
                Parameter('sn1', value=0., prior=dict(dist='norm', loc=0., scale=2.), fixed=True,
                          ref=dict(dist='norm', loc=0., scale=1.), latex='s_{n,1}'),
                Parameter('sn2', value=0., prior=dict(dist='norm', loc=0., scale=5.), fixed=False,
                          ref=dict(dist='norm', loc=0., scale=1.), latex='s_{n,2}'),
            ]
        elif prior_basis == 'westcoast':
            bias = [
                Parameter('b1', value=1.6, prior=dict(limits=[0., 4.]), ref=dict(dist='norm', loc=1.6, scale=0.1), latex='b_1'),
                Parameter('b2p4', value=0., prior=None, ref=dict(dist='norm', loc=0., scale=1.), latex='b_{2+4}'),
                Parameter('b2m4', value=0., prior=None, ref=dict(dist='norm', loc=0., scale=1.), latex='b_{2-4}'),
                Parameter('b3', value=0., prior=None, ref=dict(dist='norm', loc=0., scale=1.), latex='b_3'),
            ]
            counterterms = [
                Parameter('cct', value=0., prior=None, fixed=False, ref=dict(dist='norm', loc=0., scale=1.), latex='c_{ct}'),
                Parameter('cr1', value=0., prior=None, fixed=False, ref=dict(dist='norm', loc=0., scale=1.), latex='c_{r1}'),
                Parameter('cr2', value=0., prior=None, fixed=False, ref=dict(dist='norm', loc=0., scale=1.), latex='c_{r2}'),
            ]
            stochastic = [
                Parameter('ce0', value=0., prior=None, fixed=False,
                          ref=dict(dist='norm', loc=0., scale=1.), latex=R'\epsilon_0'),
                Parameter('cemono', value=0., prior=None, fixed=True,
                          ref=dict(dist='norm', loc=0., scale=1.), latex=R'\epsilon_{\mathrm{mono}}'),
                Parameter('cequad', value=0., prior=None, fixed=False,
                          ref=dict(dist='norm', loc=0., scale=1.), latex=R'\epsilon_{\mathrm{quad}}'),
            ]
        elif prior_basis == 'eastcoast':
            # 2112.04515 Eq(11, 12)
            bias = [
                Parameter('b1', value=1.6, prior=dict(limits=[0., 4.]), ref=dict(dist='norm', loc=1.6, scale=0.1), latex='b_1'),
                Parameter('b2t', value=0., prior=dict(dist='norm', loc=0., scale=1.), ref=dict(dist='norm', loc=0., scale=1.), latex='b_{2t}'),
                Parameter('b2g', value=0., prior=dict(dist='norm', loc=0., scale=1.), ref=dict(dist='norm', loc=0., scale=1.), latex=R'b_{\mathcal{G}_2}'),
                Parameter('db3g', value=0., prior=dict(dist='norm', loc=0., scale=1.),
                          ref=dict(dist='norm', loc=0., scale=1.), latex=R'\Delta b_{\Gamma_3}'),
            ]
            counterterms = [
                Parameter('c0', value=0., prior=dict(dist='norm', loc=0., scale=30.), fixed=False, ref=dict(dist='norm', loc=0., scale=1.), latex='c_0'),
                Parameter('c2', value=0., prior=dict(dist='norm', loc=30., scale=30.), fixed=False, ref=dict(dist='norm', loc=0., scale=1.), latex='c_2'),
                Parameter('c4', value=0., prior=dict(dist='norm', loc=0., scale=30.), fixed=False, ref=dict(dist='norm', loc=0., scale=1.), latex='c_4'),
            ]
            stochastic = [
                Parameter('Pshot', value=0., prior=None, fixed=False,
                          ref=dict(dist='norm', loc=0., scale=1.), latex=R'P_{\mathrm{shot}}'),
                Parameter('a0', value=0., prior=None, fixed=True, ref=dict(dist='norm', loc=0., scale=1.), latex='a_0'),
                Parameter('a2', value=0., prior=None, fixed=False, ref=dict(dist='norm', loc=0., scale=1.), latex='a_2'),
            ]
        else:
            raise ValueError(f'Unknown PyBird prior_basis: {prior_basis!r}')
        return bias + counterterms + stochastic

    @staticmethod
    def _counterterm_names(prior_basis):
        if prior_basis == 'DESI':
            return ('alpha0', 'alpha2', 'alpha4')
        if prior_basis == 'eastcoast':
            return ('c0', 'c2', 'c4')
        return ('cct', 'cr1', 'cr2')

    @staticmethod
    def _stochastic_names(prior_basis):
        if prior_basis == 'DESI':
            return ('sn0', 'sn1', 'sn2')
        if prior_basis == 'westcoast':
            return ('ce0', 'cemono', 'cequad')
        if prior_basis == 'eastcoast':
            return ('Pshot', 'a0', 'a2')
        return ('ce0', 'ce1', 'ce2')

    @classmethod
    def propose_params(cls, tracers=None, prior_basis='DESI', cross_sharing_mode='bias+ctr', **kwargs):
        """Return a proposed :class:`~desilike.parameter.VariableCollection` for this theory.

        Parameters
        ----------
        tracers : str, (str, str), or None, default=None
        prior_basis : str, default='DESI'

        Returns
        -------
        VariableCollection
        """
        if cross_sharing_mode not in ('bias', 'bias+ctr'):
            raise ValueError(f'Unknown PyBird cross_sharing_mode: {cross_sharing_mode!r}')
        not_shared = cls._stochastic_names(prior_basis)
        if 'ctr' not in cross_sharing_mode:
            # The helper's stochastic argument selects cross parameters that are not shared with autos.
            not_shared += cls._counterterm_names(prior_basis)
        return propose_params_multitracer(cls._auto_params(prior_basis), tracers, stochastic=not_shared, cross=True)

    def __init__(self, k=None, pt=None, ells=(0, 2, 4), template=None, prior_basis='DESI',
                 nbar=1e-4, tracers=None, params=None, km=0.7, kr=0.25, fsat=None, sigv=None,
                 rescaling='sigma8+AP', cross_sharing_mode='bias+ctr', **kwargs):
        # Nodes (Parameters + Calculator deps) and their update() live in __init__.
        vc = type(self).propose_params(tracers=tracers, prior_basis=prior_basis, cross_sharing_mode=cross_sharing_mode)
        if params is not None:
            vc = vc + VariableCollection(params)
        assign_params(self, vc, tracers)
        if k is None:
            k = np.linspace(0.01, 0.2, 101)
        self.k = np.asarray(k, dtype='f8')
        self.ells = tuple(ells)
        self._prior_basis = prior_basis or 'eftoflss'
        if pt is None:
            pt = PyBirdPTSpectrum2Poles(**kwargs)
        self.pt = pt
        self.pt.update(k=self.k, ells=self.ells)
        if template is not None:
            self.pt.update(template=template)

    def __post_init__(self, k=None, pt=None, ells=(0, 2, 4), template=None, prior_basis='DESI',
                      nbar=1e-4, tracers=None, km=0.7, kr=0.25, fsat=None, sigv=None,
                      rescaling='sigma8+AP', cross_sharing_mode='bias+ctr', **kwargs):
        # Non-node setup only.
        self._cross_sharing_mode = cross_sharing_mode
        self._nbar = float(nbar)
        self._rescaling = rescaling if self._prior_basis == 'DESI' else None
        if self._rescaling not in (None, 'sigma8', 'AP', 'sigma8+AP'):
            raise ValueError(f'Unknown parameter rescaling method: {rescaling!r}')
        if self._prior_basis == 'DESI':
            settings = get_physical_stochastic_settings()
            self._fsat = float(fsat) if fsat is not None else settings['fsat']
            self._sigv = float(sigv) if sigv is not None else settings['sigv']
        if isinstance(self.b1, tuple):
            self.km = km if isinstance(km, tuple) else (float(km),) * 2
            self.kr = kr if isinstance(kr, tuple) else (float(kr),) * 2
        else:
            self.km = float(km)
            self.kr = float(kr)

    def _rescale_params(self, b1, b2, dbk2, dbtd, alpha0, alpha2, alpha4, sn0, sn1, sn2):
        """Rescale DESI parameters before shifting the coevolution centres or changing basis.

        S = sigma8(z) / sigma8_fid(z); A_AP = 1 / (qper**2 * qpar).
        The AP factor uses the template dilation, independently of PT's with_ap.
        Counterterms scale as 1 / (S**2 * A_AP), stochastic terms as 1 / A_AP.
        """
        S = self.pt.sigma8 / self.pt.sigma8_fid if self._rescaling in ('sigma8', 'sigma8+AP') else 1.
        A_AP = 1. / (self.pt.qper**2 * self.pt.qpar) if self._rescaling in ('AP', 'sigma8+AP') else 1.
        b1 = b1 / (S * A_AP**0.5)
        b2 = b2 / (S**2 * A_AP**0.5)
        dbk2 = dbk2 / (S**2 * A_AP**0.5)
        dbtd = dbtd / (S**4 * A_AP)
        alpha0 = alpha0 / (A_AP * S**2)
        alpha2 = alpha2 / (A_AP * S**2)
        alpha4 = alpha4 / (A_AP * S**2)
        sn0 = sn0 / A_AP
        sn1 = sn1 / A_AP
        sn2 = sn2 / A_AP
        return b1, b2, dbk2, dbtd, alpha0, alpha2, alpha4, sn0, sn1, sn2

    def _build_params(self, f, idx=None):
        """Return scalar bias, counterterm and stochastic parameters for one tracer. For cross-spectra,
        ``idx`` in ``{0, 1}`` selects tracer X or Y from the tuple-valued (per-tracer) bias attributes;
        Cross stochastic parameters and counterterms not shared with autos are scalars, not indexed by idx.

        km, kr and nbar normalization is applied in _bias_coefficients.
        eftoflss/westcoast/DESI return field-level cct, cr1, cr2. Eastcoast returns
        ct0, ct2, ct4 (tilde c0, c2, c4), which parameterize each tracer's AUTO spectrum-level
        counterterm -2 [ct0 + f ct2 mu^2 + f^2 ct4 mu^4] k^2 P11. In cross mode these
        are not yet XY coefficients when shared with autos: _bias_coefficients recovers and cross-pairs
        the fields.
        All bases return ce0, ce1, ce2 multiplying [1, (k/km)^2, f (k/km)^2 mu^2] / nbar.
        DESI absorbs fsat, sigv and the pair's km product into ce2; this conversion requires f != 0.
        Eastcoast a0 and a2 instead use fixed knl=0.45 h/Mpc; their conversion
        compensates for the km normalization applied in _bias_coefficients.
        """
        def get(name):
            val = getattr(self, name)
            return val[idx] if (idx is not None and isinstance(val, tuple)) else val
        prior_basis = self._prior_basis
        b1 = get('b1')

        if prior_basis == 'eftoflss':
            # galaxy biases
            b2, b3, b4 = get('b2'), get('b3'), get('b4')
            # counterterms
            cct, cr1, cr2 = get('cct'), get('cr1'), get('cr2')
            # stochastic terms
            ce0, ce1, ce2 = get('ce0'), get('ce1'), get('ce2')
            return dict(b1=b1, b2=b2, b3=b3, b4=b4, cct=cct, cr1=cr1, cr2=cr2, ce0=ce0, ce1=ce1, ce2=ce2)
        elif prior_basis == 'DESI':
            b1, b2_desi, dbk2, dbtd, alpha0, alpha2, alpha4, sn0, sn1, sn2 = self._rescale_params(
                b1, get('b2'), get('dbk2'), get('dbtd'),
                get('alpha0'), get('alpha2'), get('alpha4'), get('sn0'), get('sn1'), get('sn2'))
            # Shift the rescaled deviations using the rescaled Eulerian b1.
            bk2 = dbk2 - 2. / 7. * (b1 - 1.)
            btd = dbtd + 23. / 42. * (b1 - 1.)
            b2 = b1 + 7. / 2. * bk2
            b3 = b1 + 15. * bk2 + 6. * btd
            b4 = 0.5 * b2_desi - 17. / 6. * bk2
            # EFT auto counterterms are 2 (b1 + f mu^2) (cct/km^2 + cr1/kr^2 mu^2 + cr2/kr^2 mu^4) k^2 P_lin
            # DESI counterterms are (b1 + f mu^2) (b1 alpha0 + f alpha2 mu^2 + f alpha4 mu^4) k^2 P_lin
            # The 1/2 factors reproduce the DESI expression; km and kr cancel in _bias_coefficients.
            km = self.km[idx] if idx is not None else self.km
            kr = self.kr[idx] if idx is not None else self.kr
            cct = 0.5 * b1 * alpha0 * km**2
            cr1 = 0.5 * f * alpha2 * kr**2
            cr2 = 0.5 * f * alpha4 * kr**2
            # Cancel the pair's km normalization and the EFT stochastic growth-rate factor.
            km2 = self.km[0] * self.km[1] if isinstance(self.km, tuple) else self.km**2
            ce0 = sn0
            # Isotropic k^2 stochastic term; cancel km so its physical scale is fixed at knl.
            knl = 0.3
            ce1 = sn1 * km2 / knl**2
            ce2 = sn2 * self._fsat * self._sigv**2 * km2 / f
            return dict(b1=b1, b2=b2, b3=b3, b4=b4, cct=cct, cr1=cr1, cr2=cr2, ce0=ce0, ce1=ce1, ce2=ce2)
        elif prior_basis == 'westcoast':
            # galaxy biases
            b2 = (get('b2p4') + get('b2m4')) / 2.**0.5
            b4 = (get('b2p4') - get('b2m4')) / 2.**0.5
            b3 = get('b3')
            # counterterms
            cct, cr1, cr2 = get('cct'), get('cr1'), get('cr2')
            # stochastic terms: 1909.05271 Eq(35) missed the f factor
            ce0 = get('ce0')
            ce1 = get('cemono') - 0.5 * get('cequad')
            ce2 = 1.5 * get('cequad') / f
            return dict(b1=b1, b2=b2, b3=b3, b4=b4, cct=cct, cr1=cr1, cr2=cr2, ce0=ce0, ce1=ce1, ce2=ce2)
        elif prior_basis == 'eastcoast':
            # galaxy biases: 2208.05929 Eq(1)
            b2g, b2t = get('b2g'), get('b2t')
            # Sample the deviation from the relation evaluated at the current b1.
            b3g = get('db3g') + 23. / 42. * (b1 - 1.)
            b2 = b1 + 7./2.*b2g
            b3 = b1 + 15.*b2g + 6.*b3g
            b4 = 0.5*b2t - 7./2.*b2g
            # counterterms
            # inversion of 2004.10607 Eq(2.23)
            # note eftoflss basis allows k^2 * mu^6 term, so an exact mapping from eastcoast to eftoflss is not possible
            c0, c2, c4 = get('c0'), get('c2'), get('c4')
            ct0 = c0 - f / 3. * c2 + 3. / 35. * f**2 * c4
            ct2 = c2 - 6. / 7. * f * c4
            ct4 = c4
            # stochastic terms: comparing 2003.07956 Eq(10) with 2112.04515 Eq(13)
            # note Poisson shot noise has already been subtracted from data
            knl = 0.45
            # Cancel the later km normalization, using the pair's km product for cross spectra.
            km2 = self.km[0] * self.km[1] if isinstance(self.km, tuple) else self.km**2
            ce0 = get('Pshot')
            ce1 = get('a0') * km2 / knl**2
            ce2 = get('a2') * km2 / (f * knl**2)
            return dict(b1=b1, b2=b2, b3=b3, b4=b4, ct0=ct0, ct2=ct2, ct4=ct4, ce0=ce0, ce1=ce1, ce2=ce2)
        else:
            raise ValueError(f'Unknown PyBird prior_basis: {prior_basis!r}')

    def _bias_coefficients(self, f):
        """Coefficients in fixed eftoflss table order; auto uses equal X and Y biases."""
        if isinstance(self.b1, tuple):
            biasX, biasY = self._build_params(f, idx=0), self._build_params(f, idx=1)
            kmX, kmY = self.km
            krX, krY = self.kr
        else:
            biasX = biasY = self._build_params(f)
            kmX = kmY = self.km
            krX = krY = self.kr
        b1X, b2X, b3X, b4X = (biasX[f'b{i}'] for i in (1, 2, 3, 4))
        b1Y, b2Y, b3Y, b4Y = (biasY[f'b{i}'] for i in (1, 2, 3, 4))
        b11 = jnp.array([b1X * b1Y, (b1X + b1Y) * f, f**2])
        bloop = jnp.array([
            1., 0.5 * (b1X + b1Y), 0.5 * (b2X + b2Y), 0.5 * (b3X + b3Y), 0.5 * (b4X + b4Y),
            b1X * b1Y, 0.5 * (b1X * b2Y + b1Y * b2X), 0.5 * (b1X * b3Y + b1Y * b3X),
            0.5 * (b1X * b4Y + b1Y * b4X), b2X * b2Y, 0.5 * (b2X * b4Y + b2Y * b4X), b4X * b4Y])
        # The fixed eftoflss PT table has six counterterm columns, with angular factors
        # [1, mu^2, mu^4, mu^2, mu^4, mu^6] multiplying k^2 P11 before projection.
        # For auto spectra these arise from expanding 2 (b1 + f mu^2) times the
        # three normalized counterterms; six coefficients do not mean six free parameters.
        # Eastcoast uses only the first three columns, so its remaining coefficients are zero.
        if self._prior_basis == 'eastcoast':
            ct0X, ct2X, ct4X = biasX['ct0'], biasX['ct2'], biasX['ct4']
            ct0Y, ct2Y, ct4Y = biasY['ct0'], biasY['ct2'], biasY['ct4']
            if isinstance(self.b1, tuple) and 'ctr' in self._cross_sharing_mode:
                # Eastcoast parameterizes counterterm at spectrum level:
                # -2 (ct0 + f ct2 mu^2 + f^2 ct4 mu^4).
                # Simply averaging two eastcoast counterterm parameters in the cross mode is incorrect.
                # The following recovers the field level parameter, pair it with the OTHER tracer's Z1,
                # then truncate at mu^4 as in the auto model.
                auto_X = (-2. * ct0X, -2. * f * ct2X, -2. * f**2 * ct4X)
                auto_Y = (-2. * ct0Y, -2. * f * ct2Y, -2. * f**2 * ct4Y)
                ct0, ct2, ct4 = _cross_counterterms_mu4(auto_X, auto_Y, b1X, b1Y, f)
                bct = jnp.array([ct0, ct2, ct4, 0., 0., 0.])
            else:
                # Auto or independent cross spectrum-level coefficients: no field inversion or b1 division.
                bct = -2. * jnp.array([ct0X, f * ct2X, f**2 * ct4X, 0., 0., 0.])
        else:
            cctX, cr1X, cr2X = biasX['cct'], biasX['cr1'], biasX['cr2']
            cctY, cr1Y, cr2Y = biasY['cct'], biasY['cr1'], biasY['cr2']
            cctX, cr1X, cr2X = cctX / kmX**2, cr1X / krX**2, cr2X / krX**2
            cctY, cr1Y, cr2Y = cctY / kmY**2, cr1Y / krY**2, cr2Y / krY**2
            # Each field counterterm pairs with the OTHER tracer's linear bias.
            bct = jnp.array([b1Y * cctX + b1X * cctY, b1Y * cr1X + b1X * cr1Y,
                             b1Y * cr2X + b1X * cr2Y, f * (cctX + cctY),
                             f * (cr1X + cr1Y), f * (cr2X + cr2Y)])
        km2 = kmX * kmY
        bst = jnp.array([biasX['ce0'], biasX['ce1'] / km2, f * biasX['ce2'] / km2]) / self._nbar
        return b11, bloop, bct, bst

    def _contract(self, prefix):
        # PT has no public table accessor; Bird holds the dynamic PyTree arrays.
        bird = self.pt._pt
        b11, bloop, bct, bst = self._bias_coefficients(bird.f)
        poles = (jnp.einsum('b,lbx->lx', b11, getattr(bird, prefix + '11l'))
                 + jnp.einsum('b,lbx->lx', bloop, getattr(bird, prefix + 'loopl'))
                 + jnp.einsum('b,lbx->lx', bct, getattr(bird, prefix + 'ctl')))
        if bird.with_stoch:
            poles = poles + jnp.einsum('b,lbx->lx', bst, getattr(bird, prefix + 'stl'))
        return jnp.nan_to_num(poles, nan=0., posinf=jnp.inf, neginf=-jnp.inf)

    def __call__(self):
        self.poles = self._contract('P')
        return self.poles

    def tree_flatten(self):
        return [self.poles], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.poles = children[0]
        return obj


class PyBirdPTCorrelation2Poles(Calculator):
    r"""
    PyBird matter correlation function multipoles (non-JAX).

    PT always uses eftoflss basis with fixed km=0.7 and kr=0.25.
    Configure tracer-specific km and kr on PyBirdTracerCorrelation2Poles.

    Parameters
    ----------
    s : array, default=None
    template : DirectSpectrum2Template, default=None
    ells : tuple of int, default=(0, 2, 4)
    accboost, fftaccboost, fftbias, with_stoch, with_resum, with_ap, LambdaIR : same as PyBirdPTSpectrum2Poles.
    """

    _is_external = True

    @classmethod
    def install(cls, installer):
        installer.pip('git+https://github.com/pierrexyz/pybird')

    def __init__(self, s=None, template=None, ells=(0, 2, 4),
                 accboost=1, fftaccboost=2, fftbias=-1.6,
                 with_stoch=False, with_resum='full', with_ap=True, LambdaIR=None, **kwargs):
        # Nodes (Calculator deps) and their update() live in __init__.
        if s is None:
            s = np.linspace(20., 200., 181)
        self.s = np.asarray(s, dtype='f8')
        self.ells = tuple(ells)
        if template is None:
            template = DirectSpectrum2Template()
        self.template = template

    def __post_init__(self, s=None, template=None, ells=(0, 2, 4),
                      accboost=1, fftaccboost=2, fftbias=-1.6,
                      with_stoch=False, with_resum='full', with_ap=True, LambdaIR=None, **kwargs):
        # Non-node setup only (pybird Common/NonLinear/Resum/Projection are not Nodes).
        self._with_stoch = bool(with_stoch)
        self._with_nnlo = False
        self._with_resum = with_resum
        self._with_ap = bool(with_ap)
        # Fixed PT metadata; tracer-specific scales only enter the bias coefficients.
        self.km = 0.7
        self.kr = 0.25
        from pybird.common import Common
        from pybird.nonlinear import NonLinear
        from pybird.resum import Resum
        from pybird.projection import Projection
        # Nl=3, whatever was asked for: pybird's IR resummation in configuration space
        # (`Resum.Ps2Cf`) contracts a damping window hardcoded to the three multipoles
        # (0, 2, 4) against co.Nl, so it only runs at Nl = 3 -- pybird's own default of 2
        # included.  Compute all three and keep the ones wanted, in the tracer below.
        self._co = Common(Nl=3, kmin=1e-3, kmax=0.25, km=self.km, kr=self.kr, nd=1e-4,
                          eft_basis='eftoflss', halohalo=True, with_cf=True, with_time=True,
                          accboost=float(accboost), optiresum=(with_resum == 'opti'),
                          with_uvmatch=False, exact_time=False, quintessence=False,
                          with_tidal_alignments=False, nonequaltime=False, keep_loop_pieces_independent=False)
        self._nonlinear = NonLinear(load_matrix=False, save_matrix=False, NFFT=256 * int(fftaccboost), fftbias=fftbias, co=self._co)
        if LambdaIR is None:
            LambdaIR = 0.1 if with_resum == 'full' else 1.0
        self._resum = Resum(LambdaIR=LambdaIR, NFFT=192, co=self._co)
        self._projection = Projection(self.s, with_ap=with_ap, H_fid=None, D_fid=None, co=self._co)

    def __call__(self):
        from pybird.bird import Bird
        cosmo = {'kk': np.asarray(self.template.k), 'pk_lin': np.asarray(self.template.pk_dd),
                 'pk_lin_2': None, 'f': float(self.template.f), 'DA': 1., 'H': 1.}
        self._pt = Bird(cosmo, with_bias=False, eft_basis=self._co.eft_basis, with_stoch=self._with_stoch,
                        with_nnlo_counterterm=False, co=self._co)
        self._nonlinear.PsCf(self._pt)
        self._pt.setPsCfl()
        if self._with_resum:
            self._resum.PsCf(self._pt, makeIR=True, makeQ=True, setIR=True, setPs=True, setCf=True)
        if self._with_ap:
            self._projection.AP(self._pt, q=(float(self.template.qper), float(self.template.qpar)))
        self._projection.xdata(self._pt)
        self.sigma8 = self.template.sigma8
        self.sigma8_fid = self.template.sigma8_fid
        self.qpar = self.template.qpar
        self.qper = self.template.qper

    def tree_flatten(self):
        # Expose both Cf and Ps loop arrays: setreduceCflb ends with a call to
        # setreducePslb (NNLO bookkeeping), which needs the P-arrays even though
        # the tracer only reads fullCf.
        _zc = jnp.zeros((self._co.Nl, 1, len(self.s)))
        C11l = jnp.asarray(self._pt.C11l)
        Cloopl = jnp.asarray(self._pt.Cloopl)
        Cctl = jnp.asarray(self._pt.Cctl)
        Cstl = jnp.asarray(self._pt.Cstl) if self._with_stoch else _zc
        Cnnlol = jnp.asarray(self._pt.Cnnlol) if self._with_nnlo else _zc
        P11l = jnp.asarray(self._pt.P11l)
        Ploopl = jnp.asarray(self._pt.Ploopl)
        Pctl = jnp.asarray(self._pt.Pctl)
        _zp = jnp.zeros((self._co.Nl, 1, P11l.shape[-1]))
        Pstl = jnp.asarray(self._pt.Pstl) if self._with_stoch else _zp
        Pnnlol = jnp.asarray(self._pt.Pnnlol) if self._with_nnlo else _zp
        return ([C11l, Cloopl, Cctl, Cstl, Cnnlol, P11l, Ploopl, Pctl, Pstl, Pnnlol,
                 self.sigma8, self.sigma8_fid, self.qpar, self.qper],
                {'s': self.s, 'ells': self.ells, 'km': self.km, 'kr': self.kr,
                 'f': float(self._pt.f), 'eft_basis': self._pt.eft_basis,
                 'with_stoch': self._with_stoch, 'with_nnlo': self._with_nnlo, 'co': self._co})

    @classmethod
    def tree_unflatten(cls, aux, children):
        from pybird.bird import Bird
        obj = object.__new__(cls)
        pt = Bird.__new__(Bird)
        (pt.C11l, pt.Cloopl, pt.Cctl, pt.Cstl, pt.Cnnlol,
         pt.P11l, pt.Ploopl, pt.Pctl, pt.Pstl, pt.Pnnlol,
         obj.sigma8, obj.sigma8_fid, obj.qpar, obj.qper) = children
        pt.f = aux['f']
        pt.eft_basis = aux['eft_basis']
        pt.with_stoch = aux['with_stoch']
        pt.with_nnlo_counterterm = aux['with_nnlo']
        pt.with_bias = False
        pt.co = aux['co']
        pt.with_tidal_alignments = pt.co.with_tidal_alignments
        obj._pt = pt
        obj.s = aux['s']
        obj.ells = aux['ells']
        obj.km = aux['km']
        obj.kr = aux['kr']
        obj._with_stoch = aux['with_stoch']
        obj._with_nnlo = aux['with_nnlo']
        obj._co = aux['co']
        return obj


class PyBirdTracerCorrelation2Poles(Calculator):
    r"""
    PyBird tracer correlation function multipoles.

    Parameters
    ----------
    s : array, default=None
    pt : PyBirdPTCorrelation2Poles, default=None
    ells : tuple of int, default=(0, 2, 4)
    template : template calculator, default=None
    prior_basis : str, default='DESI'
        Same choices and parameter conventions as PyBirdTracerSpectrum2Poles.
    rescaling : {None, 'sigma8', 'AP', 'sigma8+AP'}, default='sigma8+AP'
        DESI parameter rescaling (ignored for other prior bases): b1 / (A sqrt(A_AP)), b2 and dbk2 / (A**2 sqrt(A_AP)),
        dbtd / (A**4 A_AP). Disabled factors equal one. Coevolution shifts follow rescaling.
        alpha0/alpha2/alpha4 scale as 1 / (A**2 A_AP); sn0/sn1/sn2 as 1 / A_AP.
        Independent of PT's with_ap.
    nbar : float, default=1e-4
        Number density [(Mpc/h)^-3].
    km, kr : float or pair of floats, default=0.7, 0.25
        Tracer scales for counterterm and stochastic normalization. A pair gives
        one scale per tracer in a cross spectrum; eastcoast counterterms are dimensional.
    fsat, sigv : float, default=None
        DESI stochastic normalization; defaults are 0.1 and 5 Mpc/h, as in FOLPS physical.
        Cross spectra use one spectrum-level fsat and sigv, passed explicitly if needed.
    """

    @classmethod
    def propose_params(cls, tracers=None, prior_basis='DESI'):
        """Return a proposed :class:`~desilike.parameter.VariableCollection` for this theory.

        Cross-correlations are not supported for the correlation function; use a single tracer name.

        Parameters
        ----------
        tracers : str or None, default=None
        prior_basis : str, default='DESI'

        Returns
        -------
        VariableCollection
        """
        return propose_params_multitracer(PyBirdTracerSpectrum2Poles._auto_params(prior_basis),
                                           tracers, stochastic=PyBirdTracerSpectrum2Poles._stochastic_names(prior_basis))  # no cross

    def __init__(self, s=None, pt=None, ells=(0, 2, 4), template=None, prior_basis='DESI',
                 nbar=1e-4, tracers=None, params=None, km=0.7, kr=0.25, fsat=None, sigv=None,
                 rescaling='sigma8+AP', **kwargs):
        # Nodes (Parameters + Calculator deps) and their update() live in __init__.
        vc = type(self).propose_params(tracers=tracers, prior_basis=prior_basis)
        if params is not None:
            vc = vc + VariableCollection(params)
        assign_params(self, vc, tracers)
        if s is None:
            s = np.linspace(20., 200., 181)
        self.s = np.asarray(s, dtype='f8')
        self.ells = tuple(ells)
        self._prior_basis = prior_basis if prior_basis is not None else 'eftoflss'
        if pt is None:
            pt = PyBirdPTCorrelation2Poles(**kwargs)
        self.pt = pt
        self.pt.update(s=self.s, ells=self.ells)
        if template is not None:
            self.pt.update(template=template)

    def __post_init__(self, s=None, pt=None, ells=(0, 2, 4), template=None, prior_basis='DESI',
                      nbar=1e-4, tracers=None, km=0.7, kr=0.25, fsat=None, sigv=None, rescaling='sigma8+AP', **kwargs):
        # Non-node setup only.
        self._nbar = float(nbar)
        self._rescaling = rescaling if self._prior_basis == 'DESI' else None
        if self._rescaling not in (None, 'sigma8', 'AP', 'sigma8+AP'):
            raise ValueError(f'Unknown parameter rescaling method: {rescaling!r}')
        if self._prior_basis == 'DESI':
            settings = get_physical_stochastic_settings()
            self._fsat = float(fsat) if fsat is not None else settings['fsat']
            self._sigv = float(sigv) if sigv is not None else settings['sigv']
        self.km = float(km)
        self.kr = float(kr)

    _stochastic_names = staticmethod(PyBirdTracerSpectrum2Poles._stochastic_names)
    _rescale_params = PyBirdTracerSpectrum2Poles._rescale_params
    _build_params = PyBirdTracerSpectrum2Poles._build_params
    _bias_coefficients = PyBirdTracerSpectrum2Poles._bias_coefficients
    _contract = PyBirdTracerSpectrum2Poles._contract

    def __call__(self):
        # pybird always computed (0, 2, 4) here -- see the Nl=3 note in PyBirdPTCorrelation2Poles.
        self.poles = self._contract('C')[:len(self.ells)]
        return self.poles

    def tree_flatten(self):
        return [self.poles], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.poles = children[0]
        return obj


class FOLPSPTSpectrum2Poles(Calculator):
    r"""
    FOLPS matter power spectrum multipoles.

    Wraps ``folps.NonLinearPowerSpectrumCalculator`` loop tables.
    Exposes ``kap``, ``muap``, ``jac``, ``table``, ``table_now``,
    ``f``, ``f0``, ``qpar``, ``qper``, ``sigma8``, ``fsigma8``.

    Parameters
    ----------
    k : array, default=None
    template : DirectSpectrum2Template, default=None
    ells : tuple of int, default=(0, 2, 4)
    mu : int, default=6
    kernels : str, default='fk'
    rbao : float, default=104.
    A_full : bool, default=True
    remove_DeltaP : bool, default=False
    nk : int, default=480
        Points on folps' loop-table output grid, log-spaced over its own ``[0.001, 0.5]``.
        folps' own default is 120; ``None`` leaves it there.

        That grid sets the accuracy of everything downstream, because everything downstream
        interpolates off it: ``get_rsd_pkmu`` samples it at ``(kap, muap)``, and an emulator
        preconditioning in ``h`` resamples it again at ``k / s``.  At 120 points the BAO wiggles
        get ~4 samples per period near :math:`k = 0.3`, so a cubic interpolation off it carries
        a few :math:`10^{-3}`, and that error moves as the wiggles slide across the grid --
        which makes it a function of ``h``, not a constant offset.

        Measured (z = 0.8, ``h`` in [0.500, 0.900], everything else fiducial, ``nfftlog=256``),
        max :math:`|\Delta P / P|` over the multipoles against a converged FOLPSD
        (``nfftlog=512``, ``nk=960``), median over the scan and worst point: 2.6e-03 / 3.3e-02
        at folps' 120, 3.2e-04 / 5.0e-03 at 240, 1.7e-04 / 3.6e-03 at 480.

        Cost, on an uncontended node (best of 3 x 10 calls): 567 ms at 120, 594 at 480, 575 at
        960 -- inside the ~5% run-to-run scatter, so the exact path is Boltzmann- and
        dispatch-bound and ``nk`` is effectively free there.  (An earlier 634 -> 748 ms, quoted
        here as 18%, was a shared node; it is contention, not ``nk``.)  What it does cost is
        downstream: the bias assembly, which interpolates the table onto ``(kap, muap)``, goes
        64.8 -> 69.9 ms, and an emulator's state is multiplied by four.
    nfftlog : int, default=256
        Points on folps' internal FFTLog grid, fixed over ``[1e-7, 100]``.  folps' own default
        is 128, i.e. :math:`\Delta \log k = 0.162`, which aliases the BAO wiggles: the loop
        columns then carry a ~3% error oscillating in ``h`` with period
        :math:`\Delta \log h = 0.162` (:math:`\Delta h \simeq 0.11` at ``h = 0.67``), since the
        wiggles sit at fixed physical ``k`` while the grid is fixed in h/Mpc.  256 removes it --
        worst loop column, deg-3 residual in ``h`` over [0.500, 0.900]: 3.3e-02 at 128,
        3.9e-03 at 256, 4.0e-03 at 512.
    selection : bool, default=False
        Full one-loop line-of-sight selection model (anisotropic bias beyond its linear,
        tree-level form; FolpsD branch ``feature/selection-1loop-eds``, ``folps.selection_model``).
        Off by default: nothing changes. When ``True``:

        - requires ``kernels='EdS'`` (the selection kernels are derived for EdS growth with a
          constant ``f0``), ``A_full=True`` and ``remove_DeltaP=False``;
        - the selection loop tables are built per cosmology from the same loop-table call
          (``folps.build_selection_tables``) and carried in the state as ``selection_tables``;
        - the spectrum is evaluated with folps' ``model='EFT'``: **no FoG damping** (``X_FoG``
          must stay fixed at 0) and the GTNS term is kept, also when every selection
          coordinate is zero. This baseline therefore differs from the default FOLPSD one
          (which drops GTNS for ``damping_method='tree+...'``) even without selection;
        - the tracer's ``bA`` is mapped to the linear selection coordinate exactly
          (``folps.tree_bA_to_linear_djs``: :math:`b_1 \to b_1 - b_A/3`,
          :math:`s_\eta = -b_A / f_0`) and the 8 nonlinear coordinates are the tracer
          parameters ``sel_*`` (see :class:`FOLPSTracerSpectrum2Poles`);
        - no emulator (the selection tables are not in :class:`FOLPSDEmulator`'s state):
          evaluate the theory exactly.
    selection_cache_dir : str, default=None
        Directory where folps caches the (cosmology-independent) selection matrices on disk;
        ``None`` keeps them in memory only (they are rebuilt once per process).
    """
    # what the pytree state means, for emulator caches keyed on it: the h-preconditioning anchors left
    # the children on 2026-11-16 (now `_ScaledEmulator.compute` outputs)
    _emulator_cache_tag = 'folps-noanchor-v1'

    @classmethod
    def install(cls, installer):
        installer.pip('git+https://github.com/cosmodesi/FolpsD')

    def __init__(self, k=None, template=None, ells=(0, 2, 4), mu=6, kernels='fk', rbao=104., A_full=True, remove_DeltaP=False, **kwargs):
        # Nodes (Calculator deps) and their update() live in __init__.
        if k is None:
            k = np.linspace(0.01, 0.2, 101)
        self.k = np.asarray(k, dtype='f8')
        self.ells = tuple(ells)
        if template is None:
            template = DirectSpectrum2Template()
        self.template = template
        self.template.update(with_now='peakaverage')

    def __post_init__(self, k=None, template=None, ells=(0, 2, 4), mu=6, kernels='fk', rbao=104.,
                      A_full=True, remove_DeltaP=False, damping_method='tree+loop',
                      use_GTNS=None, nfftlog=256, nk=480, selection=False, selection_cache_dir=None, **kwargs):
        # Non-node setup only.
        self._nk = None if nk is None else int(nk)
        self._kernels = str(kernels)
        self._rbao = float(rbao)
        self._A_full = bool(A_full)
        self._remove_DeltaP = bool(remove_DeltaP)
        self._to_poles = ProjectToPoles(mu=mu, ells=self.ells)
        self._selection = bool(selection)
        self._selection_cache_dir = selection_cache_dir
        folpsv2 = _import_folps()
        if self._selection:
            if not hasattr(folpsv2, 'build_selection_tables'):
                raise ImportError('selection=True needs the FolpsD one-loop selection model (branch feature/selection-1loop-eds); '
                                  f'the installed folps ({folpsv2.__file__}) does not provide build_selection_tables')
            if self._kernels != 'EdS':
                raise ValueError(f"selection=True requires kernels='EdS' (the selection kernels assume EdS growth), got kernels={self._kernels!r}")
            if not self._A_full or self._remove_DeltaP:
                raise ValueError('selection=True requires A_full=True and remove_DeltaP=False (complete one-loop baseline)')
        self._matrices = folpsv2.MatrixCalculator(nfftlog=int(nfftlog), A_full=A_full, use_TNS_model=remove_DeltaP).get_mmatrices()

    def __call__(self):
        folpsv2 = _import_folps()
        import folps.folps as _folps_module
        # calculate_loop_table / P22type read the module-global A_full_status (set by whichever
        # MatrixCalculator was constructed last in the process), not the matrices passed in:
        # re-assert this instance's settings so pts with different A_full can coexist
        # (e.g. spectrum2 with A_full=True next to a spectrum3 pt with A_full=False).
        _folps_module.A_full_status = self._A_full
        _folps_module.use_TNS_model_status = self._remove_DeltaP
        cosmo_params = {'pkttlin': self.template.pk_dd * self.template.fk**2,
                        'f0': self.template.f0}
        folps_nlps = folpsv2.NonLinearPowerSpectrumCalculator(
            mmatrices=self._matrices, kernels=self._kernels, rbao=self._rbao, **cosmo_params)
        if self._nk is not None:
            # The output grid is free: the M22 matrices are contracted against `K**eta` per
            # output k (folps' `precvec`), so they do not depend on it.  Only its density costs
            # anything, and it buys the accuracy of every interpolation off the table -- see
            # `nk` in the class docstring.
            folps_nlps.kTout = np.geomspace(folps_nlps.kminout, folps_nlps.kmaxout, self._nk)
        table, table_now = folps_nlps.calculate_loop_table(
            k=self.template.k, pklin=self.template.pk_dd,
            pknow=self.template.pknow_dd, **cosmo_params)
        jac, kap, muap = self.template.ap_k_mu(self.k[:, None], self._to_poles.mu)
        self.kap = kap
        self.muap = muap
        self.jac = jac
        # FOLPS returns mixed shapes: most loop terms are (nk_table,) arrays but the
        # trailing entries (sigma2w, f0, and the NW sigma2/delta_sigma2) are scalars,
        # which interp_table passes through unchanged.  Keep them as a tuple of
        # per-element arrays (0-d for scalars) rather than a single rectangular array.
        self.table = tuple(jnp.asarray(t) for t in table)
        self.table_now = tuple(jnp.asarray(t) for t in table_now)
        # one-loop selection templates, from the same calculator call as table / table_now (folps checks the pairing)
        self.selection_tables = folpsv2.build_selection_tables(folps_nlps, cache_dir=self._selection_cache_dir) if self._selection else None
        self.f = self.template.f
        self.f0 = self.template.f0
        self.qpar = self.template.qpar
        self.qper = self.template.qper
        self.sigma8 = self.template.sigma8
        self.fsigma8 = self.template.fsigma8
        self.sigma8_fid = self.template.sigma8_fid

    def tree_flatten(self):
        # table / table_now are tuples of per-element arrays; flatten each element
        # as a separate child so JAX preserves their individual shapes.
        table = list(self.table)
        table_now = list(self.table_now)
        children = ([self.kap, self.muap, self.jac] + table + table_now
                    + [self.f, self.f0, self.qpar, self.qper, self.sigma8, self.fsigma8,
                       self.sigma8_fid])
        selection = getattr(self, '_selection', False)
        if selection:  # folps registers SelectionLoopTables as a pytree; appended last so the default layout is unchanged
            children.append(self.selection_tables)
        aux = {'k': self.k, 'ells': self.ells,
               'mu': self._to_poles.mu, 'wmu': self._to_poles.wmu,
               'A_full': self._A_full, 'remove_DeltaP': self._remove_DeltaP,
               'n_table': len(table), 'n_table_now': len(table_now)}
        if selection:  # key only present in selection mode: default aux (emulator cache keys) unchanged
            aux['selection'] = True
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.k = aux['k']
        obj.ells = aux['ells']
        it = iter(children)
        obj.kap = next(it)
        obj.muap = next(it)
        obj.jac = next(it)
        obj.table = tuple(next(it) for _ in range(aux['n_table']))
        obj.table_now = tuple(next(it) for _ in range(aux['n_table_now']))
        obj.f = next(it)
        obj.f0 = next(it)
        obj.qpar = next(it)
        obj.qper = next(it)
        obj.sigma8 = next(it)
        obj.fsigma8 = next(it)
        obj.sigma8_fid = next(it)
        obj._selection = aux.get('selection', False)
        obj.selection_tables = next(it) if obj._selection else None
        obj._A_full = aux['A_full']
        obj._remove_DeltaP = aux['remove_DeltaP']
        obj._to_poles = ProjectToPoles.__new__(ProjectToPoles)
        obj._to_poles.mu = aux['mu']
        obj._to_poles.wmu = aux['wmu']
        obj._to_poles.ells = aux['ells']
        return obj

    def get_emulator_cls(self):
        """The exact-scaling emulator for this pt.



        :class:`FOLPSDEmulator` routes (w0_fld, wa_fld, logA) exactly through the background
        scalars instead of expanding them -- measured median max|dP/P| 3.6e-05 against
        2.1e-02 for the plain expansion, at half the nodes.

        An instance method, not a classmethod, so that a subclass can override it.
        :func:`desilike.emulators.Emulator` picks the result up on its own; pass
        ``cls=CalculatorEmulator`` to force the generic expansion.
        """
        if getattr(self, '_selection', False):
            raise NotImplementedError('selection=True is not emulated (FOLPSDEmulator does not carry the selection tables): '
                                      'evaluate the theory exactly')
        return FOLPSDEmulator

    def _selection_options(self, pars, pars_b, bA, selection):
        r"""Selection-mode arguments of folps' ``get_rsd_pkmu``: ``(pars, pars_b, options)``.

        ``bA`` (folps basis, one value per tracer) is mapped exactly onto the linear coordinate,
        :math:`b_1 \to b_1 - b_A/3` and :math:`s_\eta = -b_A/f_0` (``folps.tree_bA_to_linear_djs``),
        with the constant :math:`f_0` of the EdS tables. ``selection`` is ``None`` or one tuple of the
        8 nonlinear coordinates per tracer, in ``folps.SelectionBias`` field order after ``s_eta``.
        """
        folpsv2 = _import_folps()
        ntracers = 1 if pars_b is None else 2
        bA = (0., 0.) if bA is None else tuple(bA)
        selection = (None, None) if selection is None else tuple(selection)
        tracer_pars, tracer_selections = [], []
        for itracer, tracer_par in enumerate([pars, pars_b][:ntracers]):
            b1, s_eta = folpsv2.tree_bA_to_linear_djs(tracer_par[0], bA[itracer], self.f0)
            tracer_par = list(tracer_par)
            tracer_par[0] = b1
            tracer_pars.append(tracer_par)
            nonlinear = selection[itracer] if selection[itracer] is not None else (0.,) * 8
            tracer_selections.append(folpsv2.SelectionBias(s_eta, *nonlinear))
        options = dict(selection=tracer_selections[0], selection_tables=self.selection_tables)
        if ntracers == 2:
            options['selection_b'] = tracer_selections[1]
        return tracer_pars[0], (tracer_pars[1] if ntracers == 2 else None), options

    def combine_bias_terms_spectrum2_poles(self, pars, bias_scheme, damping, damping_method=None, use_GTNS=None,
                                           redshift_smearing=None, sn1=None, sn4=None, *, pars_b=None, cross_nuisance=None,
                                           cross_damping_mode='single', bA=None, selection=None):
        r"""Evaluate power-spectrum multipoles for *pars*.

        Reads only from attributes set by ``__call__`` (or ``tree_unflatten`` when
        emulated) — no access to ``self.template``.
        ``pars_b`` selects a cross spectrum; both tracer vectors use ``bias_scheme``.
        ``cross_nuisance`` contains the already-combined Folps spectrum-level coefficients,
        stochastic normalization and single pair FoG parameter. In 'geometric' mode,
        FoG parameters are read from the two tracer vectors instead.

        ``redshift_smearing`` is a callable returning the single-field characteristic function
        D(k mu) of the line-of-sight displacement; P(k, mu) is damped by its **square**, since
        the two galaxies of a pair are displaced independently. For a cross spectrum it may be a
        pair of callables (D_A, D_B), one per field, and P(k, mu) is damped by D_A D_B. It is
        passed as an argument rather than read from an attribute so the emulated path works: a
        callable would not survive ``tree_flatten`` / ``tree_unflatten``.

        ``bA`` is the anisotropic linear bias of each tracer, ``(bA_a, bA_b)`` (already in the folps basis, see
        :class:`FOLPSTracerSpectrum2Poles`), ``None`` for none: the tree-level kernel becomes
        :math:`b_1 + f\mu^2 + b_A (\mu^2 - 1/3)`, folps' ``get_rsd_pkmu`` option.

        ``sn1`` is the amplitude of the isotropic stochastic term :math:`s_{n,1} k^2` (already
        normalised, see :class:`FOLPSTracerSpectrum2Poles`), ``None`` for none. It is added to
        :math:`P(k, \mu)` where folps evaluates its own stochastic terms: at the AP-distorted
        :math:`k`, with the same volume Jacobian, before the redshift-smearing damping and the
        multipole projection -- the AP rescaling ``sn0`` and ``sn2`` get. At :math:`q_\parallel =
        q_\perp = 1` it enters the monopole only. It is not damped by the FoG kernel, which folps
        applies to its stochastic terms only for ``damping_method`` with ``'sn'``.

        ``sn4`` is the amplitude of the :math:`k^4 \mu^4` stochastic term (already normalised), ``None`` for none; added as ``sn1``,
        at the AP-distorted :math:`k, \mu`.

        ``selection`` (selection mode only, see ``selection`` in the class docstring): one tuple per tracer of the 8 nonlinear
        selection coordinates (already normalised), ``None`` for all zero. In selection mode ``bA`` is the linear coordinate.
        """
        # For emulator
        folpsv2 = _import_folps()
        import folps.folps as _folps_module
        _folps_module.A_full_status = self._A_full
        _folps_module.use_TNS_model_status = self._remove_DeltaP
        in_selection = getattr(self, '_selection', False)
        if selection is not None and not in_selection:
            raise ValueError("nonlinear selection coordinates need the pt in selection mode (selection=True, kernels='EdS')")
        # selection mode: folps' EFT model (no FoG damping, GTNS kept), also when every coordinate is zero
        folps_rsdmps = folpsv2.RSDMultipolesPowerSpectrumCalculator(model='EFT' if in_selection else 'FOLPSD')
        pars = folps_rsdmps.set_bias_scheme(pars=pars, bias_scheme=bias_scheme)
        cross_options = {}
        if pars_b is not None:
            pars_b = folps_rsdmps.set_bias_scheme(pars=pars_b, bias_scheme=bias_scheme)
        if in_selection:
            pars, pars_b, cross_options = self._selection_options(pars, pars_b, bA, selection)
            damping, damping_method = None, None  # ignored by the EFT model
        elif bA is not None:
            cross_options['bA'] = bA
        if pars_b is not None:
            # cross_nuisance is already in Folps' spectrum-level convention; only convert the two bias vectors.
            cross_options.update(pars_b=pars_b, cross_nuisance=cross_nuisance,
                                 cross_damping_mode=cross_damping_mode)
        pkmu = self.jac * folps_rsdmps.get_rsd_pkmu(self.kap, self.muap, pars, tuple(self.table), tuple(self.table_now), IR_resummation=True, damping=damping, damping_method=damping_method, use_GTNS=use_GTNS, **cross_options)
        if sn1 is not None:
            pkmu = pkmu + self.jac * sn1 * self.kap**2
        if sn4 is not None:
            pkmu = pkmu + self.jac * sn4 * (self.kap * self.muap)**4
        if redshift_smearing is not None:
            # observed (pre-AP) k, mu: the displacement is dv / (aH)_fid, in the fiducial frame
            # the catalogue was built in, not in the AP-distorted frame kap, muap.
            kmu = self.k[:, None] * self._to_poles.mu
            if isinstance(redshift_smearing, (tuple, list)):  # cross spectrum: one D per field
                pkmu = pkmu * redshift_smearing[0](kmu) * redshift_smearing[1](kmu)
            else:
                pkmu = pkmu * redshift_smearing(kmu)**2
        return self._to_poles(pkmu)

    def combine_bias_terms_spectrum3_poles(self, pars, k1k2, multipoles, **options):
        """Evaluate bispectrum multipoles for *pars*.

        Builds the ``[k, pk_lin, pk_lin_now, fk]`` input from ``self.table``/``self.table_now``
        — no access to ``self.template``, so this works with emulated calculators.
        ``self.table[0]`` is the loop k-grid; ``self.table[1]`` is pk_lin;
        ``self.table_now[1]`` is pk_lin_now; ``self.table[2] * self.f0`` is fk.

        The k-grid is detached: it is a fixed grid, but an emulated calculator emits it as a
        traced output (the Taylor emulator expands every ``tree_flatten`` child, with all
        non-constant coefficients exactly zero for this one). folps then interpolates the power
        spectrum on it, and differentiating ``jnp.interp`` with respect to its own abscissa is
        NaN at one node -- which ``0 * NaN = NaN`` propagates into every cosmological gradient,
        breaking gradient-based samplers. The true gradient through a constant grid is zero, so
        ``stop_gradient`` leaves values bit-identical.
        """
        # For emulator
        k_pkl_pklnw_fk = jnp.array([jax.lax.stop_gradient(self.table[0]), self.table[1], self.table_now[1], self.table[2] * self.f0])
        return _get_spectrum3poles_folps(pars, k1k2, k_pkl_pklnw_fk, self.f0, self.qpar, self.qper, multipoles=multipoles, **options)


def _format_spectrum3_ells(ells, basis=None):
    """Return ``(ells, basis)``, the basis inferred from the shape of *ells* when not given.

    The same convention as jaxpower's ``_format_ells``: the Sugiyama basis indexes multipoles by
    a ``(l1, l2, L)`` triplet and its wavenumbers by a ``(k1, k2)`` pair, the Scoccimarro basis
    by a single integer and a ``(k1, k2, k3)`` triangle.  Inferring rather than asking is what
    lets :class:`~desilike.observables.galaxy_clustering.Spectrum3PolesObservable` switch the
    theory over on its own: it passes the window's own ``ells`` straight through.
    """
    ells = [ells] if np.ndim(ells) == 0 else list(ells)
    inferred = 'sugiyama' if np.ndim(ells[0]) else 'scoccimarro'
    if basis is None:
        basis = inferred
    elif inferred not in str(basis):
        # The one spelling this cannot read: :class:`GeoFPTAXTracerSpectrum3Poles` names its
        # Scoccimarro multipoles with triplets too, ``(0, 0, 0)``, ``(2, 0, 0)``, ``(0, 2, 0)``,
        # ``(0, 0, 2)``, which is ambiguous against the Sugiyama ones and additionally encodes
        # the leg the expansion is about.  Here it is always the third leg, jaxpower's.
        raise ValueError(f'basis={basis!r} does not match ells={ells}, which are {inferred}. In the '
                         'scoccimarro basis the multipoles are plain integers, as jaxpower names '
                         'them, and are taken about the third leg; to expand about another leg, '
                         'permute the columns of k instead')
    if 'scoccimarro' in basis:
        return tuple(int(ell) for ell in ells), 'scoccimarro'
    return tuple(tuple(int(e) for e in ell) for ell in ells), 'sugiyama'


def _resolve_spectrum3_multipoles(multipoles, basis='sugiyama'):
    """Map requested bispectrum multipole names onto the ones folps computes.

    Returns ``(folps_multipoles, provided)``: the list to ask folps for, and, per requested
    multipole, ``(name, swap)`` with ``name`` False when folps has neither it nor its
    index-swapped partner (that entry is then zero).  Note the swap transposes a 1-D array,
    i.e. it is a no-op, so it is correct only on the ``k1 == k2`` diagonal.
    """
    if 'scoccimarro' in basis:
        # No index-swapped partner to look for: one integer, not an (l1, l2) pair.
        available = ['B0', 'B2', 'B4']
        provided = [(multipole, False) if multipole in available else (False, False)
                    for multipole in multipoles]
        return [multipole for multipole, _ in provided if multipole], provided
    available = ['B000', 'B110', 'B220', 'B112', 'B202', 'B022', 'B222']
    folps_multipoles, provided = [], []
    for multipole in multipoles:
        if multipole in available:
            folps_multipoles.append(multipole)
            provided.append((multipole, False))
        elif (swapped := multipole[0] + multipole[2:0:-1] + multipole[3:]) in available:
            folps_multipoles.append(swapped)
            provided.append((swapped, True))
        else:
            provided.append((False, False))
    return folps_multipoles, provided


class FOLPSPTSpectrum3Poles(FOLPSPTSpectrum2Poles):
    r"""
    FOLPS linear inputs for the bispectrum.

    Same parameters, template and AP interface as :class:`FOLPSPTSpectrum2Poles`, but
    ``__call__`` evaluates only what the bispectrum reads: ``folps.get_linear`` returns
    ``[k, pk_lin, pk_lin_now, fk]`` and explicitly does not need the one-loop table.

    ``nk`` matters here for the same reason as on the power-spectrum pt -- those four rows are
    interpolated onto folps' output grid and read off it again -- but ``nfftlog`` does not:
    ``get_linear`` never contracts the FFTLog matrices, so it stays at folps' 128 rather than
    paying for a build it discards.  Measured (z = 0.8, ``h`` in [0.500, 0.900], equilateral
    ``k`` in [0.02, 0.20], B000 and B202) against ``nk=960``, median / worst
    max :math:`|\Delta B / B|`: 3.5e-04 / 6.7e-04 at folps' 120, 7.5e-05 / 1.6e-04 at 240,
    1.0e-05 / 3.1e-05 at 480.

    This exists for the emulator.  :meth:`combine_bias_terms_spectrum3_poles` uses exactly those
    four arrays, but on a :class:`FOLPSPTSpectrum2Poles` they are 4 of its 84 ``tree_flatten``
    children, so a Taylor emulator built over it expands the entire one-loop table — ~3.8 MB of
    coefficients per tracer, and the finite-difference stencils to fit them — and then discards
    all of it.  Here the emulated state is one ``(4, n_k)`` array plus the AP/normalisation
    scalars, ~20x smaller and correspondingly cheaper to fit and to evaluate.

    Note the loop table is not merely unemulated but *not computed*, so this is also faster than
    :class:`FOLPSPTSpectrum2Poles` on the un-emulated path.
    """

    def __init__(self, k=None, template=None, ells=None, mu=6, kernels='fk', rbao=104.,
                 A_full=True, remove_DeltaP=False, **kwargs):
        # Nodes (Calculator deps) and their update() live in __init__.  `ells` defaults to
        # None rather than to the power spectrum's (0, 2, 4) for the signature to be the
        # parent's, and is resolved here.
        if ells is None:
            ells = (0, 2, 4)
        if k is None:
            k = np.linspace(0.01, 0.2, 101)
        self.k = np.asarray(k, dtype='f8')
        self.ells = tuple(ells)
        if template is None:
            template = DirectSpectrum2Template()
        self.template = template
        self.template.update(with_now='peakaverage')

    def __post_init__(self, k=None, template=None, ells=None, mu=6, kernels='fk', rbao=104.,
                      A_full=True, remove_DeltaP=False, model='FOLPSD', damping='lor',
                      precision=(4, 16, 4), renormalized=True, interpolation_method='linear',
                      scaling=None, nfftlog=128, nk=480, **kwargs):
        # Non-node setup only.  Deliberately not the parent's: that builds a ProjectToPoles over
        # ``ells``, which this calculator never uses and which cannot even be constructed when
        # ``ells`` are bispectrum triplets.
        self._nk = None if nk is None else int(nk)
        self._kernels = str(kernels)
        self._rbao = float(rbao)
        self._A_full = bool(A_full)
        self._remove_DeltaP = bool(remove_DeltaP)
        folpsv2 = _import_folps()
        self._matrices = folpsv2.MatrixCalculator(nfftlog=int(nfftlog), A_full=A_full, use_TNS_model=remove_DeltaP).get_mmatrices()

    def __call__(self):
        folpsv2 = _import_folps()
        cosmo_params = {'pkttlin': self.template.pk_dd * self.template.fk**2,
                        'f0': self.template.f0}
        folps_nlps = folpsv2.NonLinearPowerSpectrumCalculator(
            mmatrices=self._matrices, kernels=self._kernels, rbao=self._rbao, **cosmo_params)
        if self._nk is not None:
            folps_nlps.kTout = np.geomspace(folps_nlps.kminout, folps_nlps.kmaxout, self._nk)
        linear = folps_nlps.get_linear(
            k=self.template.k, pklin=self.template.pk_dd, pknow=self.template.pknow_dd, **cosmo_params)
        # Same four rows FOLPSPTSpectrum2Poles.combine_bias_terms_spectrum3_poles builds from
        # table / table_now: get_linear's 'f_k' is f0 * Fkoverf0, i.e. its 'table[2] * f0'.
        self.k_pkl_pklnw_fk = jnp.array([linear['k'], linear['pk_l'], linear['pk_l_NW'], linear['f_k']])
        self.f = self.template.f
        self.f0 = self.template.f0
        self.qpar = self.template.qpar
        self.qper = self.template.qper
        self.sigma8 = self.template.sigma8
        self.fsigma8 = self.template.fsigma8
        self.sigma8_fid = self.template.sigma8_fid

    def get_emulator_cls(self):
        """The exact-scaling emulator for this pt.

        Overridden
        here rather than inherited: the power spectrum's would deploy the wrong reconstruction.
        """
        return FOLPSD3PolesEmulator

    def tree_flatten(self):
        children = [self.k_pkl_pklnw_fk, self.f, self.f0, self.qpar, self.qper,
                    self.sigma8, self.fsigma8, self.sigma8_fid]
        aux = {'k': self.k, 'ells': self.ells}
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.k, obj.ells = aux['k'], aux['ells']
        # [:8]: an emulator saved before 2026-11-16 also carries the two h-preconditioning anchors, which are not state any more
        (obj.k_pkl_pklnw_fk, obj.f, obj.f0, obj.qpar, obj.qper,
         obj.sigma8, obj.fsigma8, obj.sigma8_fid) = children[:8]
        return obj

    def combine_bias_terms_spectrum2_poles(self, *args, **kwargs):
        """Not available: this calculator carries no loop table (use :class:`FOLPSPTSpectrum2Poles`)."""
        raise NotImplementedError(f'{self.__class__.__name__} computes bispectrum inputs only; '
                                  'use FOLPSPTSpectrum2Poles for the power spectrum')

    def combine_bias_terms_spectrum3_poles(self, pars, k1k2, multipoles, bias_scheme='folps',
                                           redshift_smearing=None, **options):
        """Evaluate bispectrum multipoles for *pars*.

        The k-grid is detached for the same reason as in
        :meth:`FOLPSPTSpectrum2Poles.combine_bias_terms_spectrum3_poles`: it is a fixed grid,
        but an emulated calculator emits it as a traced output, and differentiating
        ``jnp.interp`` with respect to its own abscissa is NaN at one node, which
        ``0 * NaN = NaN`` propagates into every cosmological gradient.

        """
        k_pkl_pklnw_fk = jnp.concatenate([jax.lax.stop_gradient(self.k_pkl_pklnw_fk[:1]), self.k_pkl_pklnw_fk[1:]])
        return _get_spectrum3poles_folps(pars, k1k2, k_pkl_pklnw_fk, self.f0, self.qpar, self.qper,
                                         multipoles=multipoles, bias_scheme=bias_scheme,
                                         redshift_smearing=redshift_smearing, **options)


_FOLPS_PRIOR_BASES = ('standard', 'physical', 'physical_aap', 'tcm_chudaykin_aap')
# Nonlinear one-loop selection coordinates (FolpsD selection model), in folps.SelectionBias field order after the linear
# s_eta (which bA sets): 4 quadratic, then 4 cubic. Parameter name, latex.
_FOLPS_SELECTION_PARAMS = (('sel_delta_eta', r's_{\delta\eta}'), ('sel_eta2', r's_{\eta^2}'), ('sel_KK_par', r's_{(KK)_\parallel}'),
                           ('sel_Pi2_par', r's_{\Pi^{[2]}_\parallel}'), ('sel_delta_Pi2_par', r's_{\delta\Pi^{[2]}_\parallel}'),
                           ('sel_eta_Pi2_par', r's_{\eta\Pi^{[2]}_\parallel}'), ('sel_KPi2_par', r's_{(K\Pi^{[2]})_\parallel}'),
                           ('sel_Pi3_par', r's_{\Pi^{[3]}_\parallel}'))


class FOLPSTracerSpectrum2Poles(Calculator):
    r"""
    FOLPS tracer power spectrum multipoles.

    Parameters
    ----------
    tracers : str, (str, str), or None, default=None
        Passing a pair uses the cross spectrum model.
    k : array, default=None
    pt : FOLPSPTSpectrum2Poles, default=None
    ells : tuple of int, default=(0, 2, 4)
    template : template calculator, default=None
    prior_basis : str, default='physical_aap'
        Bias / counterterm / stochastic parameterization (mirrors FOLPSv2 in desilike_bak):

        - ``'standard'``: standard Eulerian bias as in the FOLPS paper (arXiv:2404.07269);
          parameters ``b1, b2, bs, b3, alpha0, alpha2, alpha4, ct, sn0, sn2, X_FoG``.
        - ``'physical'``: physical (velocileptors-DR1) Lagrangian basis, **no** AP rescaling.
        - ``'physical_aap'`` (default): physical basis with AP rescaling (2pt3pt prior document).
        - ``'tcm_chudaykin_aap'``: physical basis with AP rescaling and the class-PT counterterm
          basis (Chudaykin et al.); uses ``bias_scheme='classpt'``.
    fsat : float, default=None
        Satellite fraction for the physical stochastic terms.  Defaults to
        ``get_physical_stochastic_settings()['fsat']``.  Pass the output of
        :func:`get_physical_stochastic_settings` directly for a specific tracer.
    sigv : float, default=None
        Velocity dispersion for the physical stochastic terms.  Defaults to
        ``get_physical_stochastic_settings()['sigv']``.
    rvir : float, default=None
        Halo virial radius [Mpc/h] normalising the isotropic stochastic term ``sn1``.  Defaults to
        ``get_physical_stochastic_settings()['rvir']``.
    nbar : float, default=1e-4
        Number density [(Mpc/h)^-3]. Stochastic parameters are in units of ``1/nbar``.
        Cross spectra use one explicit spectrum-level nbar, fsat and sigv.

    Stochastic terms, physical bases: :math:`P_\mathrm{stoch}(k, \mu) = [s_{n,0} + s_{n,1} R_\mathrm{vir}^2 k^2
    + s_{n,2} f_\mathrm{sat} \sigma_v^2 k^2 \mu^2 + s_{n,4} f_\mathrm{sat} \sigma_v^4 k^4 \mu^4] / \bar{n}`, each with the AP rescaling of its basis.

    - ``sn4``, the :math:`k^4 \mu^4` term (velocileptors' ``sn4`` normalisation), is **off by default** (fixed at 0), used only when
      free, as ``sn1``; prior :math:`\mathcal{N}(0, 5)`. In the AbacusHF c000 boxes P0 + P2 to kmax 0.2 prefers sn4 ~ +1 - 2 (LRG, BGS),
      and without it sigma8 is biased high by ~3% (2026-11-15).

    - ``sn1``, the isotropic :math:`k^2` term, is **off by default** (fixed at 0), so the baseline is unchanged. It is used only
      when free (a fixed ``sn1`` is ignored, whatever its value); free it to fit
      it (``params={'sn1': {'fixed': False}}``; full_shape's ``theory`` option ``sn1=True`` also marginalises it analytically,
      being linear in the model). Prior :math:`\mathcal{N}(0, 5)`, the width of ``sn2``. At :math:`q_\parallel = q_\perp = 1`
      it enters the monopole only, :math:`\Delta P_0 = s_{n,1} R_\mathrm{vir}^2 k^2 / \bar{n}`.
    - The halo model predicts :math:`s_{n,1} < 0` (the profile and exclusion suppress the small-scale power), but the prior is
      centred on 0, as for ``sn0`` and ``sn2``. Measured in the AbacusHF LRG z = 0.5 boxes (real space,
      :math:`\bar{n} P_\mathrm{err} = \bar{n} [P_{gg} - P_{gm}^2 / P_{mm}]`): a :math:`k^2` slope of -0.5 (all) to -0.8 (centrals)
      (Mpc/h)^2, i.e. :math:`s_{n,1} \sim -2.3` to -3.7 in these units (:math:`R_\mathrm{vir}^2 = 0.22` (Mpc/h)^2 for LRG), within the prior.
    - Not available with the MG fkptjax pt (raises if ``sn1`` is used); the IDE one (:class:`FKPTJAXIDEPTSpectrum2Poles`)
      adds it as the FOLPS pt does. The h-preconditioned emulator divides it by
      :math:`(h / h_\\mathrm{fid})^5`, as folps' k^2 shot term, since it is built from the same dilated k and jacobian.
    Anisotropic linear bias ``bA`` (each tracer), **off by default** (fixed at 0, a fixed ``bA`` is ignored, whatever its value):
    the tree-level kernel becomes :math:`b_1 + f\mu^2 + b_A (\mu^2 - 1/3)`, the linear form of a selection-dependent anisotropic
    bias (e.g. a selection on intrinsic alignments). It enters the IR-resummed tree-level term only, not the loops. It is normalised as
    ``b1`` in each basis (physical bases: divided by :math:`A A_\mathrm{AP}^{1/2}`, A the amplitude rescaling); a cross spectrum
    uses each tracer's own ``bA``. Prior :math:`\mathcal{N}(0, 2)` (physical bases).

    One-loop selection model (pt with ``selection=True, kernels='EdS'``, see :class:`FOLPSPTSpectrum2Poles`): ``bA`` becomes the
    linear line-of-sight selection coordinate, propagated through the loops, and the 8 nonlinear coordinates of
    ``folps.SelectionBias`` are the parameters ``sel_delta_eta``, ``sel_eta2``, ``sel_KK_par``, ``sel_Pi2_par`` (quadratic) and
    ``sel_delta_Pi2_par``, ``sel_eta_Pi2_par``, ``sel_KPi2_par``, ``sel_Pi3_par`` (cubic), **off by default** (fixed at 0; used only
    when free or tied by an expression, as ``bA``). They are normalised as the bias of the same order in each basis (physical bases:
    divided by :math:`A^n A_\mathrm{AP}^{1/2}`, n = 2 quadratic, 3 cubic). Their prior :math:`\mathcal{N}(0, 10)` is a placeholder,
    not a recommendation: set it explicitly. They must be sampled (not linear in the model). Freeing them without the selection
    mode raises. In selection mode ``X_FoG`` must stay fixed at 0 (folps' EFT model has no FoG damping).

    mu : int, default=6
        Number of :math:`\mu` bins for multipole integration.

        Note this quadrature is exact for the undamped :math:`P(k, \mu)`, a polynomial in
        :math:`\mu`, but not once ``redshift_smearing`` multiplies it: D has a
        :math:`|\mu|` cusp at :math:`\mu = 0` where Gauss-Legendre converges only like
        ``1/mu``. At the default the residual is a few :math:`10^{-4}` of :math:`P_0`.
    damping : str, default='lor'
        Damping kernel for the Finger-of-God effect: 'exp', 'lor' or 'vdg'.
    cross_sharing_mode : str, default='bias+ctr'
        ``'bias'`` shares cross bias parameters with autos; cross counterterms and X_FoG are not shared.
        ``'bias+ctr'`` also shares counterterms with autos; cross X_FoG is not shared.
        ``'bias+ctr+damping'`` additionally shares each tracer's auto X_FoG,
        with geometric cross damping sqrt(W_A * W_B). Cross stochastic parameters are never shared with autos.
    redshift_smearing : callable, (callable, callable) or None, default=None
        Damping from residual redshift errors: the jax-traceable single-field characteristic
        function :math:`D(k\mu)`, wrapped in a :class:`RedshiftSmearing` (see there for the
        ``params`` protocol that makes the kernel fittable).  :math:`P(k, \mu)` is damped by
        :math:`D^2`, since the two galaxies of a pair are displaced independently.
        For a cross spectrum (``tracers`` a pair), one kernel per field, :math:`(D_A, D_B)` (a single
        callable stands for both), and :math:`P(k, \mu)` is damped by :math:`D_A D_B`. Each field's
        kernel is namespaced by its own tracer, so the parameters of a fittable kernel are those of
        that tracer's auto spectrum.

        The factor multiplies the full :math:`P(k, \mu)`, stochastic terms included: only the
        Poisson self-pair term is undamped, and the estimator subtracts that.  It uses the
        *observed* (pre-AP) :math:`k, \mu`, not the AP-distorted ones.
    damping_method : str, default=None
        What the FoG damping multiplies:

        - ``'tree+loop'``: the tree-level Kaiser term and the loop bracket only.
        - ``'tree+loop+ctr'`` (default; ``None`` is an alias): additionally the counterterms.
        - ``'tree+loop+ctr+sn'`` (alias ``'all'``): additionally the shot noise.

        Legacy ``'tree'`` / ``'tree-gtns'`` are deprecated and raise (use ``'tree+loop+ctr'``).
        The fkptjax pt does not implement the tree-level damping and keeps the original
        FOLPSD convention (tree-level Kaiser undamped, GTNS kept).
    use_GTNS : bool, default=None
        Whether to keep :math:`\mathrm{GTNS} = -(k\mu f_0)^2\sigma_w^2 P_\mathrm{Kaiser}`, the
        perturbative FoG suppression of the tree-level spectrum, in the damped loop bracket.

        - ``None`` (default): follow ``damping_method`` — GTNS is kept for ``'loop+ctr'``
          (where the tree-level Kaiser term is undamped, so nothing resums it) and dropped for
          every ``'tree+...'`` method (where the tree-level damping resums it
          non-perturbatively, so keeping both would double count at :math:`O(\lambda^2)`).
        - ``True`` / ``False``: force it on / off regardless of ``damping_method``.

        ``use_GTNS`` is orthogonal to the tree-level damping, so ``damping_method='tree+loop+ctr'``
        with ``use_GTNS=True`` damps the tree level *and* keeps GTNS — the (double-counting)
        convention of comet's ``VDG_infty``, which multiplies the full PT spectrum, its own
        perturbative :math:`\sigma_v^2` terms included, by :math:`W_\infty`.
        The fkptjax pt always keeps GTNS and only accepts ``None`` / ``True``.
    """

    @classmethod
    def propose_params(cls, tracers=None, prior_basis='physical_aap', cross_sharing_mode='bias+ctr', **kwargs):
        """Return a proposed :class:`~desilike.parameter.VariableCollection` for this theory.

        Parameters
        ----------
        tracers : str, (str, str), or None, default=None
        prior_basis : str, default='physical_aap'
            One of ``'standard'``, ``'physical'``, ``'physical_aap'``, ``'tcm_chudaykin_aap'``.
        cross_sharing_mode : str, default='bias+ctr'
            ``'bias'`` shares biases only; ``'bias+ctr'`` also shares counterterms.
            ``'bias+ctr+damping'`` additionally shares each tracer's X_FoG and uses geometric damping.

        Returns
        -------
        VariableCollection
        """
        if 'cross_damping_mode' in kwargs:
            raise TypeError('Use cross_sharing_mode instead of the removed cross_damping_mode tracer option')
        if prior_basis not in _FOLPS_PRIOR_BASES:
            raise ValueError(f"Unknown prior_basis={prior_basis!r}; valid: {list(_FOLPS_PRIOR_BASES)}.")
        if cross_sharing_mode not in ('bias', 'bias+ctr', 'bias+ctr+damping'):
            raise ValueError(f'Unknown FOLPS cross_sharing_mode: {cross_sharing_mode!r}')
        physical = (prior_basis != 'standard')
        if physical:
            auto_params = [
                Parameter('b1', value=1.5, prior=dict(dist='uniform', limits=[0.1, 8.]), ref=dict(dist='norm', loc=1.5, scale=0.1), latex='b_1'),
                Parameter('b2', value=0., prior=dict(dist='norm', loc=0., scale=20.), ref=dict(dist='norm', loc=0., scale=1.), latex='b_2'),
                Parameter('bs', value=0., prior=dict(dist='norm', loc=0., scale=20.),
                          ref=dict(dist='norm', loc=0., scale=1.), latex='b_s'),
                Parameter('b3', value=0., prior=dict(dist='norm', loc=0., scale=1.),
                          ref=dict(dist='norm', loc=0., scale=1.), latex='b_3'),
                # alpha0 N(0, 12.5^2) (TG-2pt3pt / C3-CMBx), alpha2 N(0, 50^2) (both 50 before 2026-12-02): alpha2 carries the FoG damping
                # beyond the linear one of GTNS, which N(0, 12.5^2) truncates (LRG / BGS P + B logA -0.5 to -0.7 sigma on the AbacusHF boxes)
                Parameter('alpha0', value=0., prior=dict(dist='norm', loc=0., scale=12.5), ref=dict(dist='norm', loc=0., scale=1.), latex=r'\alpha_0'),
                Parameter('alpha2', value=0., prior=dict(dist='norm', loc=0., scale=50.), ref=dict(dist='norm', loc=0., scale=1.), latex=r'\alpha_2'),
                Parameter('alpha4', value=0., prior=dict(dist='norm', loc=0., scale=12.5), ref=dict(dist='norm', loc=0., scale=1.), latex=r'\alpha_4'),
                Parameter('ct', value=0., fixed=True, latex='c_t'),
                Parameter('X_FoG', value=0., fixed=True, prior=dict(dist='uniform', limits=[0, 10]), latex=r'X_{\mathrm{FoG}}'),
                Parameter('sn0', value=0., prior=dict(dist='norm', loc=0., scale=2.), ref=dict(dist='norm', loc=0., scale=1.), latex='s_{n,0}'),
                Parameter('sn2', value=0., prior=dict(dist='norm', loc=0., scale=5.), ref=dict(dist='norm', loc=0., scale=1.), latex='s_{n,2}'),
                # isotropic k^2 stochastic term, off (fixed at 0) by default; same width as sn2, so that the two scale alike
                Parameter('sn1', value=0., fixed=True, prior=dict(dist='norm', loc=0., scale=5.), ref=dict(dist='norm', loc=0., scale=1.), latex='s_{n,1}'),
                # k^4 mu^4 stochastic term (fsat sigv^4 / nbar), off (fixed at 0) by default; the width of velocileptors' sn4
                Parameter('sn4', value=0., fixed=True, prior=dict(dist='norm', loc=0., scale=5.), ref=dict(dist='norm', loc=0., scale=1.), latex='s_{n,4}'),
                # anisotropic linear bias (selection effects), off (fixed at 0) by default
                Parameter('bA', value=0., fixed=True, prior=dict(dist='norm', loc=0., scale=2.), ref=dict(dist='norm', loc=0., scale=0.1), latex='b_A'),
            ] + [Parameter(name, value=0., fixed=True, prior=dict(dist='norm', loc=0., scale=10.), ref=dict(dist='norm', loc=0., scale=0.1), latex=latex)
                 for name, latex in _FOLPS_SELECTION_PARAMS]
        else:
            auto_params = [
                Parameter('b1', value=1., prior=dict(limits=[0., 10.]), ref=dict(limits=[1.4, 1.6]), latex='b_1'),
                Parameter('b2', value=0., prior=dict(limits=[-50., 50.]), ref=dict(limits=[-1., 1.]), latex='b_2'),
                Parameter('bs', value=0., prior=None, ref=dict(limits=[-1., 1.]), latex='b_s'),
                Parameter('b3', value=0., fixed=True, latex='b_3'),
                Parameter('alpha0', value=0., prior=None, ref=dict(dist='norm', loc=0., scale=1.), latex=r'\alpha_0'),
                Parameter('alpha2', value=0., prior=None, ref=dict(dist='norm', loc=0., scale=1.), latex=r'\alpha_2'),
                Parameter('alpha4', value=0., prior=None, ref=dict(dist='norm', loc=0., scale=1.), latex=r'\alpha_4'),
                Parameter('ct', value=0., fixed=True, latex='c_t'),
                Parameter('X_FoG', value=0., fixed=True, prior=dict(dist='uniform', limits=[0, 10]), latex=r'X_{\mathrm{FoG}}'),
                Parameter('sn0', value=0., prior=None, ref=dict(dist='norm', loc=0., scale=0.1), latex='s_{n,0}'),
                Parameter('sn2', value=0., prior=None, ref=dict(dist='norm', loc=0., scale=0.1), latex='s_{n,2}'),
                Parameter('sn1', value=0., fixed=True, prior=None, ref=dict(dist='norm', loc=0., scale=0.1), latex='s_{n,1}'),
                Parameter('sn4', value=0., fixed=True, prior=None, ref=dict(dist='norm', loc=0., scale=0.1), latex='s_{n,4}'),
                Parameter('bA', value=0., fixed=True, prior=None, ref=dict(dist='norm', loc=0., scale=0.1), latex='b_A'),
            ] + [Parameter(name, value=0., fixed=True, prior=None, ref=dict(dist='norm', loc=0., scale=0.1), latex=latex)
                 for name, latex in _FOLPS_SELECTION_PARAMS]
        not_shared = ('sn0', 'sn2', 'sn1', 'sn4')
        if 'damping' not in cross_sharing_mode:
            not_shared += ('X_FoG',)
        if 'ctr' not in cross_sharing_mode:
            # The helper's stochastic argument selects cross parameters that are not shared with autos.
            not_shared += ('alpha0', 'alpha2', 'alpha4', 'ct')
        return propose_params_multitracer(auto_params, tracers, stochastic=not_shared, cross=True)

    def __init__(self, k=None, pt=None, ells=(0, 2, 4), template=None, prior_basis='physical_aap',
                 fsat=None, sigv=None, rvir=None, nbar=1e-4, mu=6, damping='lor', damping_method='tree+loop+ctr',
                 use_GTNS=None, redshift_smearing=None, tracers=None, params=None, cross_sharing_mode='bias+ctr',
                 **kwargs):
        # Reject the removed option rather than silently forwarding it to PT through **kwargs.
        if 'cross_damping_mode' in kwargs:
            raise TypeError('Use cross_sharing_mode instead of the removed cross_damping_mode tracer option')
        # Nodes (Parameters + Calculator deps) and their update() live in __init__.
        vc = type(self).propose_params(tracers=tracers, prior_basis=prior_basis, cross_sharing_mode=cross_sharing_mode)
        if params is not None:
            vc = vc + VariableCollection(params)
        assign_params(self, vc, tracers)
        if redshift_smearing is None:
            self.redshift_smearing = None
        elif isinstance(self.b1, tuple):
            # cross spectrum: one kernel per field, namespaced by that field's tracer (shared with its auto spectrum)
            funs = tuple(redshift_smearing) if isinstance(redshift_smearing, (tuple, list)) else (redshift_smearing,) * 2
            if len(funs) != 2:
                raise ValueError(f'a cross spectrum takes one redshift smearing kernel per field, got {len(funs)}')
            self.redshift_smearing = tuple(RedshiftSmearing(fun, tracers=tracer) for fun, tracer in zip(funs, tracers))
        else:
            self.redshift_smearing = RedshiftSmearing(redshift_smearing, tracers=tracers)
        if k is None:
            k = np.linspace(0.01, 0.2, 101)
        self.k = np.asarray(k, dtype='f8')
        self.ells = tuple(ells)
        if pt is None:
            pt = FOLPSPTSpectrum2Poles(**kwargs)
        self.pt = pt
        self.pt.update(k=self.k, ells=self.ells, mu=mu)
        if template is not None:
            self.pt.update(template=template)

    def __post_init__(self, k=None, pt=None, ells=(0, 2, 4), template=None, prior_basis='physical_aap',
                      fsat=None, sigv=None, rvir=None, nbar=1e-4, mu=6, damping='lor', damping_method='tree+loop+ctr',
                      use_GTNS=None, redshift_smearing=None, tracers=None, cross_sharing_mode='bias+ctr',
                      **kwargs):
        # Non-node setup only.
        self._prior_basis = str(prior_basis)
        self._damping = str(damping)
        self._cross_sharing_mode = cross_sharing_mode
        self._cross_damping_mode = 'geometric' if 'damping' in cross_sharing_mode else 'single'
        if damping_method in ('tree', 'tree-gtns'):
            raise ValueError(f"damping_method={damping_method!r} is deprecated; use 'tree+loop+ctr' (GTNS removed)")
        if damping_method not in (None, 'loop+ctr', 'tree+loop', 'tree+loop+ctr', 'tree+loop+ctr+sn', 'all'):
            raise ValueError(f"damping_method must be 'tree+loop+ctr' (default; None is an alias), 'tree+loop' or 'tree+loop+ctr+sn' (alias 'all'), got {damping_method!r}")
        self._damping_method = damping_method
        if use_GTNS not in (None, True, False):
            raise ValueError(f'use_GTNS must be None (follow damping_method), True or False, got {use_GTNS!r}')
        self._use_GTNS = use_GTNS
        self._nbar = float(nbar)
        # Physical stochastic settings: pass fsat/sigv directly (e.g. the output of
        # get_physical_stochastic_settings); defaults are the generic settings.
        settings = get_physical_stochastic_settings()
        self._fsat = float(fsat) if fsat is not None else settings['fsat']
        self._sigv = float(sigv) if sigv is not None else settings['sigv']
        self._rvir = float(rvir) if rvir is not None else settings['rvir']
        self._to_poles = ProjectToPoles(mu=mu, ells=self.ells)

    def _build_params(self, idx=None):
        """Convert parameters for one tracer to the Folps parameter vector.

        In every basis, the returned alpha0/alpha2/alpha4 are spectrum-level coefficients
        of (alpha0 + alpha2 mu^2 + alpha4 mu^4) k^2 P_lin. Physical-basis field inputs
        are combined with that tracer's own Z1 here; standard/class-PT inputs already
        use a spectrum-level parameterization. For auto spectra or cross counterterms
        shared with autos, these are auto coefficients. _cross_nuisance constructs the XY coefficients.
        """

        def get(name):
            param = getattr(self, name)
            if isinstance(param, tuple):
                param = param[idx]
            return param.value

        sigma8 = self.pt.sigma8
        fsigma8 = self.pt.fsigma8
        f = fsigma8 / sigma8
        qpar = self.pt.qpar
        qper = self.pt.qper
        A_AP = 1. / (qper**2 * qpar)
        # Amplitude rescaling (Class-PT style)
        A = sigma8 / self.pt.sigma8_fid

        bias_scheme = 'folps'
        if self._prior_basis == 'standard':
            b1, b2, bs, b3 = get('b1'), get('b2'), get('bs'), get('b3')
            alpha0, alpha2, alpha4, ct = get('alpha0'), get('alpha2'), get('alpha4'), get('ct')
            sn0, sn2, X_FoG = get('sn0'), get('sn2'), get('X_FoG')
            pars = [b1, b2, bs, b3, alpha0, alpha2, alpha4, ct, sn0, sn2, 1. / self._nbar, X_FoG]
            sn1 = get('sn1') / self._nbar
            sn4 = get('sn4') / self._nbar

        elif self._prior_basis in ['physical', 'physical_aap']:  # physical basis with AP rescaling
            if 'aap' not in self._prior_basis: A_AP = 1.
            b1L = get('b1') / (A * A_AP**0.5) - 1.
            b2L = get('b2') / (A**2 * A_AP**0.5)
            b1E = 1. + b1L
            b2E = b2L
            bK2 = get('bs') / (A**2 * A_AP**0.5) - 2. / 7. * b1L
            btd = get('b3') / (A**4 * A_AP) + 23. / 42. * b1L
            bsE = 2. * bK2
            b3E = 64. / 105. * (-5. / 4. * bsE - btd)
            a0t, a2t, a4t = get('alpha0') / (A**2 * A_AP), get('alpha2') / (A**2 * A_AP), get('alpha4') / (A**2 * A_AP)
            alpha0 = b1E**2 * a0t
            alpha2 = b1E * f * (a0t + a2t)
            alpha4 = f**2 * a2t + b1E * f * a4t
            sn0 = get('sn0') / A_AP / self._nbar
            sn2 = get('sn2') / A_AP / self._nbar * self._fsat * self._sigv**2
            sn1 = get('sn1') / A_AP / self._nbar * self._rvir**2
            sn4 = get('sn4') / A_AP / self._nbar * self._fsat * self._sigv**4
            ct = get('ct') / (A**2 * A_AP)
            pars = [b1E, b2E, bsE, b3E, alpha0, alpha2, alpha4, ct,
                               sn0, sn2, 1., get('X_FoG')]

        else:  # 'tcm_chudaykin_aap': physical + AP with the class-PT counterterm basis
            bias_scheme = 'classpt'
            b1L = get('b1') / A - 1.
            b2L = get('b2') / A**2
            bsL = get('bs') / A**2
            b3 = get('b3') / A
            c0, c2, c4 = get('alpha0') / (A**2 * A_AP), get('alpha2') / (A**2 * A_AP), get('alpha4') / (A**2 * A_AP)
            ct0 = -2. / 105. * (105. * c0 - 35. * c2 * f + 9. * c4 * f**2)
            ct2 = -2. / 7. * f * (7. * c2 - 6. * f * c4)
            ct4 = -2. * f**2 * c4
            sn0 = get('sn0') / self._nbar
            sn2 = get('sn2') / self._nbar * self._fsat * self._sigv**2
            sn1 = get('sn1') / self._nbar * self._rvir**2
            sn4 = get('sn4') / self._nbar * self._fsat * self._sigv**4
            pars = [1. + b1L, b2L, bsL, b3, ct0, ct2, ct4, 0.,
                               sn0, sn2, 1., get('X_FoG')]

        return pars, (sn1, sn4), bias_scheme

    def _cross_nuisance(self, pars_a, pars_b):
        """Build Folps' cross spectrum-level counterterms from per-tracer field-level parameterizations.

        Physical-basis field inputs are read directly from the tracer parameters;
        standard/class-PT field-level parameterizations are recovered from the auto vectors.
        Shared counterterms cross-pair the fields and retain only mu^0, mu^2 and mu^4.
        Independent physical counterterms use the same field inputs on both legs; independent
        standard/class-PT counterterms directly specify XY power and bypass the field inversion.
        Append the XY stochastic terms and the pair FoG slot (unused in geometric mode).
        """
        if 'ctr' in self._cross_sharing_mode:
            ct = (pars_a[7] + pars_b[7]) / 2.
        else:
            ct = pars_a[7]
        if self._prior_basis in ('physical', 'physical_aap'):
            A = self.pt.sigma8 / self.pt.sigma8_fid
            A_AP = 1. / (self.pt.qper**2 * self.pt.qpar) if self._prior_basis == 'physical_aap' else 1.
            norm = A**2 * A_AP
            def get_values(params, norm):
                params = params if isinstance(params, tuple) else (params,) * 2
                return tuple(param.value / norm for param in params)

            a0a, a0b = get_values(self.alpha0, norm)
            a2a, a2b = get_values(self.alpha2, norm)
            a4a, a4b = get_values(self.alpha4, norm)
            b1a, b1b = pars_a[0], pars_b[0]
            f = self.pt.fsigma8 / self.pt.sigma8
            # Physical inputs directly specify the field-level parameterization F_X = C_X / 2,
            # with C_X = b1_X a0_X + f a2_X mu^2 + f a4_X mu^4. Cross-pair as
            # Z1_A F_B + Z1_B F_A = 1/2 [Z1_A C_B + Z1_B C_A], then truncate at mu^4.
            # Read the field inputs directly, not the already-combined auto coefficients
            # in pars_a/b; unlike the inverse below, this does not require division by b1.
            alpha0 = b1a * b1b * (a0a + a0b) / 2.
            alpha2 = f * (b1a * a2b + b1b * a2a + b1a * a0a + b1b * a0b) / 2.
            alpha4 = (f**2 * (a2a + a2b) + f * (b1a * a4b + b1b * a4a)) / 2.
        elif 'ctr' not in self._cross_sharing_mode:
            # Independent standard/class-PT parameters already describe XY power after basis conversion.
            # Do not reinterpret them as two auto spectra or invert their field-level parameterizations.
            alpha0, alpha2, alpha4 = pars_a[4:7]
        else:
            # Standard/class-PT parameterize counterterms at auto spectrum level (AA and BB).
            # pars_a/b already contain the signs, f factors and parameter rescaling.
            # Recover each field-level parameterization through mu^4, pair it with the OTHER tracer's
            # Z1, then truncate at mu^4 to obtain the AB spectrum-level coefficients.
            # Simply averaging the two auto coefficients does not perform this cross pairing.
            # The inverse uses the rescaled Eulerian b1 in each vector, not the sampled b1.
            f = self.pt.fsigma8 / self.pt.sigma8
            alpha0, alpha2, alpha4 = _cross_counterterms_mu4(pars_a[4:7], pars_b[4:7], pars_a[0], pars_b[0], f)
        # Both vectors contain the same pair sn0, sn2 and 1/nbar. Geometric damping
        # reads X_FoG from each tracer vector; Folps ignores the pair FoG slot in that mode.
        X_FoG = pars_a[-1] if self._cross_damping_mode == 'single' else 0.
        return [alpha0, alpha2, alpha4, ct, *pars_a[8:11], X_FoG]

    def __call__(self):
        cross_options = {}
        if isinstance(self.b1, tuple):
            pars, (sn1, sn4), bias_scheme = self._build_params(idx=0)
            pars_b, _, _ = self._build_params(idx=1)
            cross_options = dict(pars_b=pars_b, cross_nuisance=self._cross_nuisance(pars, pars_b),
                                 cross_damping_mode=self._cross_damping_mode)
        else:
            pars, (sn1, sn4), bias_scheme = self._build_params()
        if self.redshift_smearing is None:
            redshift_smearing = None
        elif isinstance(self.redshift_smearing, tuple):  # cross spectrum: D_A D_B
            redshift_smearing = tuple(smearing.apply for smearing in self.redshift_smearing)
        else:
            redshift_smearing = self.redshift_smearing.apply
        # sn1 off (fixed, at 0 by default): not passed at all, so that the baseline is bit-identical. Decided on the static
        # `fixed` flag, since even a fixed parameter's value is traced: sn1 has to be freed to be used.
        kw_sn1 = {} if self.sn1.fixed else {'sn1': sn1}
        if not self.sn4.fixed: kw_sn1['sn4'] = sn4  # sn4 likewise: off (fixed) -> not passed
        # bA off (all fixed): not passed, bit-identical baseline; as sn1, decided on the static `fixed` flag
        params_bA = self.bA if isinstance(self.bA, tuple) else (self.bA,)
        # a parameter tied to another by an expression (derived str, e.g. b_A(h0) = -b_A(h1)) is active although not varied
        inactive = lambda param: param.fixed and not isinstance(param.derived, str)
        kw_bA = {}
        A = self.pt.sigma8 / self.pt.sigma8_fid

        def norm_order(n):
            # normalisation of an order-n bias in the prior basis (n = 1: as b1)
            if self._prior_basis in ('physical', 'physical_aap'):
                A_AP = 1. / (self.pt.qper**2 * self.pt.qpar) if self._prior_basis == 'physical_aap' else 1.
                return A**n * A_AP**0.5
            if self._prior_basis == 'standard':
                return 1.
            return A**n  # 'tcm_chudaykin_aap'

        if not all(inactive(param) for param in params_bA):
            # (bA_a, bA_b), normalised as b1 in the prior basis
            norm = norm_order(1)
            kw_bA['bA'] = tuple(param.value / norm for param in (params_bA * 2 if len(params_bA) == 1 else params_bA))
        # one-loop selection: the 8 nonlinear coordinates, per tracer; off (all fixed) -> not passed
        params_sel = [getattr(self, name) for name, _ in _FOLPS_SELECTION_PARAMS]
        params_sel = [param if isinstance(param, tuple) else (param,) for param in params_sel]
        if not all(inactive(param) for params in params_sel for param in params):
            if not getattr(self.pt, '_selection', False):
                raise ValueError("the selection parameters sel_* need the pt in selection mode: pass selection=True, kernels='EdS'")
            ntracers = 2 if isinstance(self.b1, tuple) else 1
            kw_bA['selection'] = tuple(tuple(params[min(itracer, len(params) - 1)].value / norm_order(2 if iparam < 4 else 3)
                                             for iparam, params in enumerate(params_sel)) for itracer in range(ntracers))
        if getattr(self.pt, '_selection', False):
            params_X = self.X_FoG if isinstance(self.X_FoG, tuple) else (self.X_FoG,)
            if not all(inactive(param) for param in params_X):
                raise ValueError("selection mode (folps' EFT model) has no FoG damping: X_FoG must stay fixed (it is ignored)")
        self.poles = self.pt.combine_bias_terms_spectrum2_poles(pars, bias_scheme, self._damping, damping_method=self._damping_method, use_GTNS=self._use_GTNS,
                                                                redshift_smearing=redshift_smearing, **kw_sn1, **kw_bA, **cross_options)
        return self.poles


    def tree_flatten(self):
        # `k` and `ells` in aux, as the pt classes already do: they decide what `poles` means,
        # and an emulated instance is reconstructed from exactly this -- a bare `to_calculator()`
        # would otherwise carry the constructor's default grid beside poles on the trained one.
        return [self.poles], {'k': self.k, 'ells': self.ells}

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.poles = children[0]
        obj.k, obj.ells = aux['k'], aux['ells']
        return obj


class FOLPSTracerCorrelation2Poles(Calculator):
    r"""
    FOLPS tracer correlation function multipoles via FFTLog.

    No isotropic stochastic term ``sn1`` here (see :class:`FOLPSTracerSpectrum2Poles`): a constant times :math:`k^2` Fourier-
    transforms to :math:`\nabla^2 \delta_D(s)`, which vanishes at :math:`s > 0`, like the ``sn0`` and ``sn2`` terms.

    Parameters
    ----------
    s : array, default=None
    pt : FOLPSTracerSpectrum2Poles, default=None
    ells : tuple of int, default=(0, 2, 4)
    template : template calculator, default=None
    prior_basis : str, default='physical_aap'
        See :class:`FOLPSTracerSpectrum2Poles`.
    cross_sharing_mode : str, default='bias+ctr'
        Forwarded to :class:`FOLPSTracerSpectrum2Poles`; supports the same three sharing modes.
    fsat, sigv, nbar : forwarded to :class:`FOLPSTracerSpectrum2Poles`.
    """

    @classmethod
    def propose_params(cls, tracers=None, **kwargs):
        """Delegate to :meth:`FOLPSTracerSpectrum2Poles.propose_params`."""
        return FOLPSTracerSpectrum2Poles.propose_params(tracers=tracers, **kwargs)

    def __init__(self, s=None, pt=None, ells=(0, 2, 4), template=None, prior_basis='physical_aap', tracers=None, **kwargs):
        # Nodes (Calculator deps) and their update() live in __init__.
        if s is None:
            s = np.linspace(20., 200., 181)
        self.s = np.asarray(s, dtype='f8')
        self.ells = tuple(ells)
        kin = np.geomspace(1e-4, 0.6, 300)
        if pt is None:
            pt = FOLPSTracerSpectrum2Poles(prior_basis=prior_basis, tracers=tracers, **kwargs)
        self.pt = pt
        self.pt.update(k=kin, ells=self.ells)
        if template is not None:
            self.pt.update(template=template)

    def __post_init__(self, s=None, pt=None, ells=(0, 2, 4), template=None, prior_basis='physical_aap', tracers=None, **kwargs):
        # Non-node setup only.
        self._to_correlation = SpectrumToCorrelation(s=self.s, ells=self.ells, kin=np.geomspace(1e-4, 0.6, 300))

    def __call__(self):
        self.poles = self._to_correlation(self.pt.poles)
        return self.poles

    def tree_flatten(self):
        return [self.poles], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.poles = children[0]
        return obj

#@jax.jit(static_argnames=['multipoles', 'precision', 'damping', 'interpolation_method', 'bias_scheme', 'model', 'renormalized'])
def _get_spectrum3poles_folps(pars, k1k2, k_pkl_pklnw_fk,
                              f0, qpar, qper, multipoles=('B000', 'B202'),
                              precision=(4, 16, 4), damping='lor',
                              interpolation_method='linear',
                              bias_scheme='folps', model='FOLPSD',
                              renormalized=True, use_fk=False, redshift_smearing=None,
                              basis='sugiyama', mg_kernel_fn=None, calculator_cls=None):
    # calculator_cls: optional replacement for folps' BispectrumCalculator(_fk), called as
    # ``calculator_cls(model=model)`` (e.g. fkptjax's IDE calculator with its kernel coefficients
    # bound); it must take the same Sugiyama_Bell / Scoccimarro_Bell arguments as the class it
    # replaces (``use_fk`` selects which).  Everything else here (triplet rotation, multipole
    # selection, redshift smearing) applies to it unchanged.
    folpsv2 = _import_folps()
    f0 = jnp.asarray(f0)
    bpars = jnp.asarray(pars)

    ells, provided = _resolve_spectrum3_multipoles(multipoles, basis=basis)

    BispectrumClass = (
        folpsv2.BispectrumCalculator_fk
        if use_fk else
        folpsv2.BispectrumCalculator
    )
    if calculator_cls is not None:
        bispectrum = calculator_cls(model=model)
        BispectrumClass = type(bispectrum)
    else:
        bispectrum = BispectrumClass(model=model)
    if redshift_smearing is not None:
        # Set on the instance, which is built fresh here on every call, so two tracers or
        # redshift bins in the same pipeline each get their own kernel. Read back by the
        # wrapper installed by _patch_folps_bispectrum(), which also forms the triple product.
        _patch_folps_bispectrum()
        bispectrum._redshift_smearing = redshift_smearing

    if 'scoccimarro' in basis:
        # folps expands in the mu of its FIRST leg; jaxpower's estimator puts the Y_lm on the
        # third (`meshes[2]`), and the Scoccimarro binning sorts k1 <= k2 <= k3, so that is a
        # different leg and every ell > 0 would disagree.  Rotate the triplet: the bispectrum is
        # symmetric under permutations, and folps rebuilds the internal angle x12 from whichever
        # triplet it is handed, so this only moves which leg the Legendre expansion is about.
        k1k2 = jnp.asarray(k1k2)[:, [2, 0, 1]]
        # `renormalized` has no counterpart here: the (2l + 1) / 2 factors are always applied.
        raw = bispectrum.Scoccimarro_Bell(
            k1k2,
            f0,
            bpars,
            qpar,
            qper,
            k_pkl_pklnw_fk,
            precision=precision,
            damping=damping,
            multipoles=ells,
            bias_scheme=bias_scheme,
            interpolation_method=interpolation_method,
        )
        # Scoccimarro_Bell returns (B0, B2, B4, x), with None in the slots it was not asked for.
        slots = {'B0': 0, 'B2': 1, 'B4': 2}
        result = [raw[slots[ell]] for ell in ells]
    elif use_fk:
        result = bispectrum.Sugiyama_Bell(
            f0,
            bpars,
            k_pkl_pklnw_fk,
            k1k2pairs=k1k2,
            qpar=qpar,
            qper=qper,
            precision=precision,
            damping=damping,
            multipoles=ells,
            bias_scheme=bias_scheme,
            renormalize=renormalized,
            interpolation_method=interpolation_method,
            mg_kernel_fn=mg_kernel_fn,
        )
    else:
        result = bispectrum.Sugiyama_Bell(
            f=f0,
            bpars=bpars,
            k_pkl_pklnw=k_pkl_pklnw_fk,
            k1k2pairs=k1k2,
            qpar=qpar,
            qper=qper,
            precision=precision,
            damping=damping,
            multipoles=ells,
            bias_scheme=bias_scheme,
            renormalize=renormalized,
            interpolation_method=interpolation_method,
        )

    toret = []
    for ell, (_ell, swap) in zip(multipoles, provided):
        if _ell:
            tmp = result[ells.index(_ell)]
            if swap:
                tmp = tmp.T
            toret.append(tmp)
        else:
            toret.append(jnp.zeros(len(k1k2)))
    BispectrumClass._tables_cache = {}  # to avoid leak
    return jnp.array(toret)


class FOLPSTracerSpectrum3Poles(Calculator):
    r"""
    FOLPS tracer bispectrum multipoles.

    Computes the redshift-space bispectrum multipoles ``B_{l1 l2 L}(k1, k2)`` from the
    linear power spectrum via ``folps.BispectrumCalculator.Sugiyama_Bell``.

    The (residual) stochastic term is

    .. math::

        B_\mathrm{stoch} = \frac{1}{\bar{n}} \sum_i \left[b_1 B_\mathrm{shot} + f \mu_i^2 P_\mathrm{shot}\right] Z_1(k_i) P_\mathrm{IR}(k_i)
        + \frac{A_\mathrm{shot}}{\bar{n}^2},

    with :math:`B_\mathrm{shot}` = ``snb0``, :math:`P_\mathrm{shot}` = ``sn0``, the power spectrum's (one parameter in a joint
    P + B fit) and :math:`A_\mathrm{shot}` = ``sn0b``, a free constant. Poisson is ``snb0 = sn0 = sn0b = 1``.

    Parameters
    ----------
    k : array, shape (N, 2) or (N, 3), default=None
        Output wavenumbers [h/Mpc]: ``(k1, k2)`` pairs in the Sugiyama basis, ``(k1, k2, k3)``
        triangles in the Scoccimarro one.  Defaults to a diagonal grid ``k1 == k2`` over
        ``np.linspace(0.01, 0.1, 11)`` (the case handled by Sugiyama_Bell).
    pt : FOLPSPTSpectrum3Poles, default=None
        PT calculator providing ``sigma8``, ``fsigma8``, ``qpar``, ``qper`` and the
        underlying template.  Defaults to a new :class:`FOLPSPTSpectrum3Poles`, which computes
        the linear inputs only; pass a :class:`FOLPSPTSpectrum2Poles` to share one PT
        calculator with a power spectrum theory instead.
    template : template calculator, default=None
        Forwarded to ``pt`` if given.  Defaults to :class:`DirectSpectrum2Template`.
    ells : tuple, default=((0, 0, 0), (2, 0, 2))
        Bispectrum multipoles, **and** the basis they are expressed in, since the two conventions
        index them differently -- as jaxpower's estimator does:

        - Sugiyama: triplets ``(l1, l2, L)``.  Available: (0,0,0), (1,1,0), (2,2,0), (2,0,2),
          (0,2,2), (1,1,2), (2,2,2); ``k`` is then ``(k1, k2)`` pairs.
        - Scoccimarro: plain integers, the Legendre order of the expansion about the
          line of sight.  Available: 0, 2, 4; ``k`` is then ``(k1, k2, k3)`` triangles.

        So a Scoccimarro window drives the theory into the Scoccimarro basis by itself:
        :class:`~desilike.observables.galaxy_clustering.Spectrum3PolesObservable` passes its
        ``ells`` straight through.  Note :class:`GeoFPTAXTracerSpectrum3Poles` spells its own
        Scoccimarro multipoles as triplets instead, which is ambiguous against the Sugiyama ones;
        this class takes jaxpower's integers.
    basis : str, default=None
        ``'sugiyama'`` or ``'scoccimarro'``, to assert what ``ells`` already says rather than to
        change it.
    prior_basis : str, default='physical_aap'
        Bias / counterterm / stochastic parameterization:

        - ``'standard'``: Eulerian FOLPS bias; parameters ``b1, b2, bs, c1, c2, sn0, snb0, sn0b, X_FoG``.
        - ``'physical'``: physical (velocileptors-DR1) Lagrangian basis, no AP rescaling.
        - ``'physical_aap'`` (default): physical basis with AP rescaling (2pt3pt prior document).
        - ``'tcm_chudaykin_aap'``: physical basis with AP rescaling and class-PT counterterm basis.
    fsat : float, default=None
        Satellite fraction for the physical stochastic terms.
    sigv : float, default=None
        Velocity dispersion for the physical stochastic terms.
    nbar : float, default=1e-4
        Number density [(Mpc/h)^-3]. Stochastic parameters are in units of ``1/nbar``.
    model : str, default='FOLPSD'
    damping : str, default='lor'
    precision : tuple, default=(4, 16, 4)
        Gauss-Legendre orders ``(Nphi, Nx, Nmu)`` for the angular integration.  The Scoccimarro
        basis has no ``Nx`` axis -- the triangle fixes that angle -- so it takes ``(Nphi, Nmu)``,
        and a 3-tuple given there drops its middle entry.  The measurements below are for the
        Sugiyama basis; the two shared axes are the ones they find already converged.

        The three axes are not equally hard.  Scored in :math:`\Delta\chi^2` through the real
        LRG3 window and the joint P+B covariance, against a converged ``(20, 40, 40)`` rule and
        over 1541 draws from the reference distribution, each axis on its own (the other two
        converged) gives median :math:`\Delta\chi^2`:

        ==== ======== ======== ========
        n    ``Nphi`` ``Nx``   ``Nmu``
        ==== ======== ======== ========
        4    1.8e-3   8.8e-1   8.9e-7
        5    3.9e-5   2.1e-1   2.2e-8
        8    8.6e-10  1.2e-1   2.1e-10
        10   1.7e-11  5.4e-2   2.7e-11
        16   --       2.3e-3   --
        20   --       8.5e-4   --
        ==== ======== ======== ========

        ``Nphi`` and ``Nmu`` converge spectrally and are ten orders of magnitude past any useful
        budget at the old ``(8, 10, 10)``; ``Nx`` converges slowly and carries the whole error.
        So the old default was mis-allocated rather than over-resolved: ``(4, 16, 4)`` is 256
        nodes against 800, **2.8x faster and 22x more accurate** (max :math:`\Delta\chi^2`
        1.98 -> 0.089, p99 0.90 -> 0.037).  Raise to ``(5, 20, 4)`` for max 0.022 at 1.6x, or
        back to ``(8, 10, 10)`` to reproduce older runs.
    renormalized : bool, default=True
    interpolation_method : str, default='linear'
    redshift_smearing : callable or None, default=None
        Damping from residual redshift errors; see :class:`RedshiftSmearing`.  Supply the same
        **single-field** characteristic function :math:`D(k\mu)`: here it enters as
        :math:`D(k_1\mu_1) D(k_2\mu_2) D(k_3\mu_3)`, one factor per field, since the three
        galaxies are displaced independently -- unlike the power spectrum, where a pair gives
        :math:`D^2`.

        It multiplies the full integrand, stochastic terms included, and uses the *observed*
        (pre-AP) :math:`k_i \mu_i`. Since folps offers no hook for this, it is applied by a
        wrapper installed on ``BispectrumCalculator.bispectrum``
        (:func:`_patch_folps_bispectrum`), driven by a per-call instance attribute so that
        several tracers or redshift bins each get their own kernel.

    Reference
    ---------
    arXiv:2404.07269
    """
    @classmethod
    def install(cls, installer):
        installer.pip('git+https://github.com/cosmodesi/FolpsD')

    @classmethod
    def propose_params(cls, tracers=None, prior_basis='physical_aap'):
        """Return a proposed :class:`~desilike.parameter.VariableCollection` for this theory.

        Parameters
        ----------
        tracers : str or None, default=None
        prior_basis : str, default='physical_aap'

        Returns
        -------
        VariableCollection
        """
        if prior_basis not in _FOLPS_PRIOR_BASES:
            raise ValueError(f"Unknown prior_basis={prior_basis!r}; valid: {list(_FOLPS_PRIOR_BASES)}.")
        physical = (prior_basis != 'standard')
        if physical:
            auto_params = [
                Parameter('b1', value=1.5, prior=dict(dist='uniform', limits=[0.1, 8.]), ref=dict(dist='norm', loc=1.5, scale=0.1), latex='b_1'),
                Parameter('b2', value=0., prior=dict(dist='norm', loc=0., scale=20.), ref=dict(dist='norm', loc=0., scale=1.), latex='b_2'),
                Parameter('bs', value=0., prior=dict(dist='norm', loc=0., scale=20.),
                          ref=dict(dist='norm', loc=0., scale=1.), latex='b_s'),
                # Z1 counterterm k^2 mu^2 / k_NL^2: the P one alpha2 (c1 = -k_NL^2 f alpha2 / 2), N(0, 2^2) ~ alpha2 ~ N(0, 50^2)
                Parameter('c1', value=0., prior=dict(dist='norm', loc=0., scale=2.), ref=dict(dist='norm', loc=0., scale=1.), latex='c_1'),
                Parameter('c2', value=0., fixed=True, prior=dict(dist='norm', loc=0., scale=20.), ref=dict(dist='norm', loc=0., scale=1.), latex='c_2'),
                # P_shot: the power spectrum's sn0, declared as there so that a joint P + B fit unifies them by name
                Parameter('sn0', value=0., prior=dict(dist='norm', loc=0., scale=2.), ref=dict(dist='norm', loc=0., scale=1.), latex='s_{n,0}'),
                Parameter('snb0', value=0., prior=dict(dist='norm', loc=0., scale=1.), ref=dict(dist='norm', loc=0., scale=1.), latex='s_{nb,0}'),
                # A_shot: the free constant (residual) stochastic term, in units of 1 / nbar^2
                Parameter('sn0b', value=0., prior=dict(dist='norm', loc=0., scale=2.), ref=dict(dist='norm', loc=0., scale=1.), latex=r'A_{\mathrm{shot}}'),
                # the same declaration as the power spectrum's: one tracer's Finger-of-God
                # parameter is one parameter, and a joint P+B fit unifies them by name --
                # which a build refuses when the two declarations disagree (they differed
                # in `ref`, since an unset prior leaves it unbounded)
                Parameter('X_FoG', value=0., fixed=True, prior=dict(dist='uniform', limits=[0, 10]), latex=r'X_{\mathrm{FoG}}'),
            ]
        else:
            auto_params = [
                Parameter('b1', value=1., prior=dict(limits=[0., 10.]), ref=dict(limits=[1.4, 1.6]), latex='b_1'),
                Parameter('b2', value=0., prior=dict(limits=[-50., 50.]), ref=dict(limits=[-1., 1.]), latex='b_2'),
                Parameter('bs', value=0., prior=None, ref=dict(limits=[-1., 1.]), latex='b_s'),
                Parameter('c1', value=0., prior=None, ref=dict(dist='norm', loc=0., scale=1.), latex='c_1'),
                Parameter('c2', value=0., prior=None, ref=dict(dist='norm', loc=0., scale=1.), latex='c_2'),
                Parameter('sn0', value=0., prior=None, ref=dict(dist='norm', loc=0., scale=0.1), latex='s_{n,0}'),
                Parameter('snb0', value=0., prior=None, ref=dict(dist='norm', loc=0., scale=1.), latex='s_{nb,0}'),
                Parameter('sn0b', value=0., prior=None, ref=dict(dist='norm', loc=0., scale=1.), latex=r'A_{\mathrm{shot}}'),
                # the same declaration as the power spectrum's: one tracer's Finger-of-God
                # parameter is one parameter, and a joint P+B fit unifies them by name --
                # which a build refuses when the two declarations disagree (they differed
                # in `ref`, since an unset prior leaves it unbounded)
                Parameter('X_FoG', value=0., fixed=True, prior=dict(dist='uniform', limits=[0, 10]), latex=r'X_{\mathrm{FoG}}'),
            ]
        return propose_params_multitracer(auto_params, tracers)  # no cross (bispectra not implemented)

    def __init__(self, k=None, pt=None, ells=((0, 0, 0), (2, 0, 2)), template=None,
                 prior_basis='physical_aap', redshift_smearing=None, tracers=None, params=None,
                 basis=None, **kwargs):
        # Nodes (Parameters + Calculator deps) and their update() live in __init__.
        vc = type(self).propose_params(tracers=tracers, prior_basis=prior_basis)
        if params is not None:
            vc = vc + VariableCollection(params)
        assign_params(self, vc, tracers)
        self.redshift_smearing = None if redshift_smearing is None else RedshiftSmearing(redshift_smearing, tracers=tracers)
        self.ells, self._basis = _format_spectrum3_ells(ells, basis=basis)
        ndim = 3 if self._basis == 'scoccimarro' else 2
        if k is None:
            k = np.column_stack([np.linspace(0.01, 0.1, 11)] * ndim)
        self.k = np.atleast_2d(np.asarray(k, dtype='f8'))
        if self.k.shape[-1] != ndim:
            raise ValueError(f'the {self._basis} basis takes k of shape (N, {ndim:d}), '
                             f'got {self.k.shape}')
        if pt is None:
            pt = FOLPSPTSpectrum3Poles(**kwargs)
        self.pt = pt
        if template is not None:
            self.pt.update(template=template)

    def __post_init__(self, k=None, pt=None, ells=((0, 0, 0), (2, 0, 2)), template=None,
                      prior_basis='physical_aap', fsat=None, sigv=None, rvir=None,
                      nbar=1e-4, model='FOLPSD', damping='lor', precision=(4, 16, 4),
                      renormalized=True, interpolation_method='linear', redshift_smearing=None,
                      tracers=None, basis=None, **kwargs):
        # Non-node setup only.
        self._prior_basis = str(prior_basis)
        self._nbar = float(nbar)
        settings = get_physical_stochastic_settings()
        self._fsat = float(fsat) if fsat is not None else settings['fsat']
        self._sigv = float(sigv) if sigv is not None else settings['sigv']
        precision = tuple(precision)
        if self._basis == 'scoccimarro':
            if len(precision) == 3:
                # A 3-tuple is a Sugiyama (Nphi, Nx, Nmu), which says nothing about this basis:
                # there is no Nx axis (the triangle fixes that angle), and carrying its Nmu over
                # would be actively wrong -- the default Nmu = 4 is *degenerate* for ell = 4, the
                # Gauss-Legendre nodes being the roots of P_Nmu, so that projection comes out
                # identically zero rather than merely inaccurate.  Use folps' own default.
                precision = (10, 10)
            if precision[-1] <= max(self.ells):
                raise ValueError(f'precision={precision} cannot give ell = {max(self.ells):d}: the '
                                 f'{precision[-1]:d} Gauss-Legendre nodes are the roots of '
                                 f'P_{precision[-1]:d}, so that projection is identically zero')
        self._options = dict(model=str(model), damping=str(damping),
                             precision=precision, renormalized=bool(renormalized),
                             interpolation_method=str(interpolation_method), basis=self._basis)

    def __call__(self):
        sigma8 = self.pt.sigma8
        qpar = self.pt.qpar
        qper = self.pt.qper
        A_AP = 1. / (qper**2 * qpar)
        A = sigma8 / self.pt.sigma8_fid

        bias_scheme = 'folps'
        kNL = 0.3

        # FOLPS bispectrum bias order is (b1, b2, bs, c1, c2, Bshot, Pshot, Ashot, X_FoG):
        # snb0 fills the Bshot slot, sn0 (the power spectrum's) the Pshot slot, sn0b the free constant Ashot (units 1 / nbar^2)
        if self._prior_basis == 'standard':
            pars = [self.b1.value, self.b2.value, self.bs.value, self.c1.value, self.c2.value,
                    self.snb0.value, self.sn0.value, self.sn0b.value, self.X_FoG.value]

        elif self._prior_basis in ['physical', 'physical_aap']:  # physical basis with AP rescaling
            if 'aap' not in self._prior_basis: A_AP = 1.
            b1L = self.b1.value / (A * A_AP**0.5) - 1.
            b1E = 1. + b1L
            b2E = self.b2.value / (A**2 * A_AP**0.5)
            bK2 = self.bs.value / (A**2 * A_AP**0.5) - 2. / 7. * b1L
            bsE = 2. * bK2
            c1 = self.c1.value / kNL**2 / (A**2 * A_AP)
            c2 = self.c2.value / kNL**2 / (A**2 * A_AP)
            pars = [b1E, b2E, bsE, c1, c2,
                    self.snb0.value / A_AP / self._nbar, self.sn0.value / A_AP / self._nbar,
                    self.sn0b.value / A_AP**2 / self._nbar**2, self.X_FoG.value]

        else:  # 'tcm_chudaykin_aap'
            bias_scheme = 'classpt'
            b1L = self.b1.value / A - 1.
            b2L = self.b2.value / A**2
            bsL = self.bs.value / A**2
            c1 = self.c1.value / kNL**2 / (A**2 * A_AP)
            c2 = self.c2.value / kNL**2 / (A**2 * A_AP)
            pars = [1. + b1L, b2L, bsL, c1, c2,
                    self.snb0.value / self._nbar, self.sn0.value / self._nbar,
                    self.sn0b.value / self._nbar**2, self.X_FoG.value]

        if self._basis == 'scoccimarro':
            multipoles = tuple(f'B{ell:d}' for ell in self.ells)
        else:
            multipoles = tuple('B{:d}{:d}{:d}'.format(*ell) for ell in self.ells)
        redshift_smearing = None if self.redshift_smearing is None else self.redshift_smearing.apply
        options = dict(self._options)
        self.poles = self.pt.combine_bias_terms_spectrum3_poles(pars, self.k, multipoles, bias_scheme=bias_scheme,
                                                                redshift_smearing=redshift_smearing, **options)
        return self.poles


    def tree_flatten(self):
        return [self.poles], {'k': self.k, 'ells': self.ells}

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.poles = children[0]
        obj.k = aux['k']
        obj.ells = aux['ells']
        return obj


class FKPTJAXPTSpectrum2Poles(Calculator):
    r"""
    FKPT (beyond-EdS PT with optional modified-gravity kernels) matter power spectrum multipoles.

    Wraps ``fkptjax.kfuncs_to_tables.Kfuncs_to_tables`` to build FOLPS-format loop tables, then
    reuses the FOLPS RSD machinery via ``fkptjax.pipelines.poles_from_tables`` to project to
    multipoles. Modeled on :class:`FOLPSPTSpectrum2Poles`, and deliberately exposes the same
    output attributes (``sigma8``, ``fsigma8``, ``sigma8_fid``, ``qpar``, ``qper``, ``f0``) and
    the same ``combine_bias_terms_spectrum2_poles(pars, bias_scheme, damping)`` /
    ``combine_bias_terms_spectrum3_poles(pars, k1k2, multipoles, **kwargs)`` signatures, so this
    calculator is a drop-in ``pt=`` dependency for :class:`FOLPSTracerSpectrum2Poles` and
    :class:`FOLPSTracerSpectrum3Poles` — no separate FKPT-specific tracer class is needed; the
    bias parametrization (and ``prior_basis`` options) are exactly FOLPS's own.

    By default the kernels are evaluated live. An optional ``ingredients_provider``
    can replace the loop-kernel solves with a separately trained approximation.

    Parameters
    ----------
    k : array, default=None
    template : DirectSpectrum2Template, default=None
    ells : tuple of int, default=(0, 2, 4)
    mu : int, default=6
    model : str, default='HDKI'
        One of 'LCDM'/'GR', 'HS', 'NDGP', 'HDKI', 'PHENOM'.
    mg_variant : str, default='mu_OmDE'
        For model='HDKI': 'mu_OmDE', 'BZ', or 'BZ_Mass'. For model='PHENOM': 'binning' (the
        only supported variant; binned mu/Sigma parameterization).
    beyond_eds : bool, default=True
        If False, use EdS growth coefficients while retaining f(k) (sMGPT's EdSfk).
    kernel_mode : str, default=None
        Explicit selection: 'full', 'fkpt', 'eds', or 'eds_fk'. Overrides beyond_eds
        and fkpt_approximation when supplied. 'eds' also replaces f(k) by f0 in both
        spectra; 'eds_fk' retains the scale-dependent linear velocity. Full kernels
        currently omit nonlinear screening sources, as in sMGPT's NoScreen branch.
    fkpt_approximation : bool, default=True
        ``True`` (default, unchanged historical behaviour): beyond-EdS kernels use the fkPT
        large-scale-limit approximation -- a single scalar ``A``/``ApOverf0``/``CFD3``/``CFD3p``
        reused for every loop mode. ``False``: the genuine, non-squeezed (external k, loop q,
        angle) full kernels are computed on the Q/R quadrature grids instead
        (``fkptjax.MG_kernels``), via the eager ``Kfuncs_to_tables`` builder (see Notes). Only matters when ``beyond_eds=True``; more expensive
        than the default. See ``Kfuncs_to_tables``'s own docstring for the full description
        and validation status of this path.
    use_numba : bool, default=False
        Opt-in numba fast path for the PHENOM/binning MG ODE right-hand side.
    z_div, z_TGR, z_tw, scale_bins, k_TGR, k_c, k_S, k_tw :
        Binning constants for model='PHENOM', mg_variant='binning'. Fixed configuration
        (not sampled); defaults match the original fkptjax_muMG desilike wrapper.
    mg_params_override : dict, default=None
        Explicit MG parameter overrides, applied on top of the resolved per-model parameters.
    growth_source : str, default='ode'
        Where the linear-growth rate f(k) comes from, via the eager ``Kfuncs_to_tables``
        builder, for any model/mg_variant.

        - 'ode': fkptjax integrates its own growth ODE (previous behaviour).
        - 'template': take f(k) and f0 from ``template.fk`` / ``template.f0``.

        Use 'template' when the template is served by an emulator, or more generally to make
        the loop kernels and the linear spectrum consistent by construction: the ODE and
        ``template.fk``/``f0`` (``sqrt(P_theta_cb/P_delta_cb)``) are otherwise two independent
        statements about the same cosmology's growth, with nothing forcing them to agree.
        Note this replaces the LINEAR growth only -- with ``beyond_eds=True`` the beyond-EdS
        kernel constants still come from their own third-order ODE in the MG parameters
        (``kernel_constants``), and ``include_neutrino_corrections=True``'s correction to the
        ODE has no effect once ``fk`` is supplied externally (the two are redundant, not
        additive, if combined -- see ``Kfuncs_to_tables``'s docstring). Requires an fkptjax
        whose ``Kfuncs_to_tables`` accepts ``fk``/``f0``.

    Notes
    -----
    ``fkptjax.kfuncs_to_tables.Kfuncs_to_tables`` (the eager table builder, used for every
    model, including PHENOM/binning) concretizes its MG/cosmology parameters internally to
    drive a scipy-based ODE solve, so this calculator is **not** analytically
    differentiable/jittable with respect to those parameters (this is the original
    fkptjax_muMG branch's "Wall 2"). ``_is_external = True`` makes desilike wrap it via
    ``pure_callback`` + finite-difference gradients.

    An earlier version of this class routed model='PHENOM', mg_variant='binning' through
    ``fkptjax.kfuncs_to_tables.Kfuncs_to_tables_jax`` instead (a diffrax-based ODE solve
    that kept ``mu1..mu4`` and the cosmology traced, genuinely jit/vmap/grad-able, with
    ``_is_external=False`` only in that case). That route is deprecated here: every model
    now shares the one eager builder above, so the full (non-squeezed) beyond-EdS kernel
    treatment (``fkpt_approximation=False``) and the bispectrum's per-triangle A/B feed
    (see ``combine_bias_terms_spectrum3_poles``) only need wiring through a single code
    path. ``Kfuncs_to_tables_jax`` itself is unaffected in ``fkptjax`` -- it remains in use
    by that package's own validation examples -- it can be selected explicitly with ``use_jax_tables=True``.
    """

    def __init__(self, k=None, template=None, ells=(0, 2, 4), mu=6,
                 model='HDKI', mg_variant='mu_OmDE', beyond_eds=True,
                 fkpt_approximation=True, kernel_mode=None,
                 use_numba=False, include_neutrino_corrections=False,
                 n_HS=1., beta2=1. / 6., screening=1, omegaBD=0.,
                 gamma_0=0.545454, gamma_a=0., t_k=100., d_s=0.0001,
                 eftcamb_h1_interp=None, eftcamb_h3_interp=None, eftcamb_h5_interp=None,
                 z_div=1., z_TGR=2., z_tw=0.05, scale_bins=True,
                 k_TGR=0.01, k_c=0.1, k_S=0.2, k_tw=0.001,
                 mg_params_override=None, growth_source='ode', ingredients_provider=None,
                 fkpt_nquad_steps=300, fkpt_nq=10, fkpt_nr=10,
                 use_jax_tables=False, **kwargs):
        # Nodes (Calculator deps, Parameters) and their update() live in __init__.
        if k is None:
            k = np.linspace(0.01, 0.2, 101)
        self.k = np.asarray(k, dtype='f8')
        self.ells = tuple(ells)
        if template is None:
            template = DirectSpectrum2Template()
        self.template = template
        self.template.update(with_now='peakaverage')

        # Fixed at the GR limit (0.) by default, like the other MG parameters below;
        # fixed=False sampling is opt-in (only for model='HDKI', mg_variant='mu_OmDE').
        self.mu0 = Parameter('mu0', value=0., fixed=True,
                              prior=dict(dist='uniform', limits=[-3., 1.]),
                              ref=dict(dist='norm', loc=0., scale=0.05), latex=r'\mu_0')
        self.beta_1 = Parameter('beta_1', value=1., fixed=True, latex=r'\beta_1')
        self.lambda_1 = Parameter('lambda_1', value=0., fixed=True, latex=r'\lambda_1')
        self.exp_s = Parameter('exp_s', value=0., fixed=True, latex='s')
        # BZ_Mass modified-gravity parameters (model='HDKI', mg_variant='BZ_Mass').
        # Fixed at the GR limit by default; fixed=False sampling is opt-in.
        self.mu_kinf_BZmass = Parameter('mu_kinf_BZmass', value=1., fixed=True,
                                         prior=dict(dist='uniform', limits=[0., 3.]),
                                         ref=dict(dist='norm', loc=1., scale=0.05), latex=r'\mu_{k\to\infty}')
        self.lambda_a_BZmass = Parameter('lambda_a_BZmass', value=0., fixed=True, latex=r'\lambda_a')
        self.lambda_dS_BZmass = Parameter('lambda_dS_BZmass', value=0., fixed=True, latex=r'\lambda_{dS}')
        self.fR0_HS = Parameter('fR0_HS', value=1e-15, fixed=True, latex=r'f_{R_0}')
        self.r_c = Parameter('r_c', value=1.e30, fixed=True, latex='r_c')
        # Binned mu/Sigma modified-gravity parameters (model='PHENOM', mg_variant='binning').
        # Fixed at the GR limit (1.) by default; fixed=False sampling is opt-in.
        self.mu1 = Parameter('mu1', value=1., fixed=True, latex=r'\mu_1')
        self.mu2 = Parameter('mu2', value=1., fixed=True, latex=r'\mu_2')
        self.mu3 = Parameter('mu3', value=1., fixed=True, latex=r'\mu_3')
        self.mu4 = Parameter('mu4', value=1., fixed=True, latex=r'\mu_4')
        self.gamma_0 = Parameter('gamma_0', value=float(gamma_0), fixed=True, latex=r'\gamma_0')
        self.gamma_a = Parameter('gamma_a', value=float(gamma_a), fixed=True, latex=r'\gamma_a')
        self.t_k = Parameter('t_k', value=float(t_k), fixed=True, latex=r't_k')
        self.d_s = Parameter('d_s', value=float(d_s), fixed=True, latex=r'd_s')

    def __post_init__(self, k=None, template=None, ells=(0, 2, 4), mu=6,
                      model='HDKI', mg_variant='mu_OmDE', beyond_eds=True,
                      fkpt_approximation=True, kernel_mode=None,
                      use_numba=False, include_neutrino_corrections=False,
                      n_HS=1., beta2=1. / 6., screening=1, omegaBD=0.,
                      gamma_0=0.545454, gamma_a=0., t_k=100., d_s=0.0001,
                      eftcamb_h1_interp=None, eftcamb_h3_interp=None, eftcamb_h5_interp=None,
                      z_div=1., z_TGR=2., z_tw=0.05, scale_bins=True,
                      k_TGR=0.01, k_c=0.1, k_S=0.2, k_tw=0.001,
                      mg_params_override=None, growth_source='ode',
                      ingredients_provider=None,
                      fkpt_nquad_steps=300, fkpt_nq=10, fkpt_nr=10,
                      use_jax_tables=False, **kwargs):
        # Non-node setup only.  fkptjax imports folps internally: assert the JAX backend now.
        _import_folps()
        self._model = str(model)
        self._mg_variant = str(mg_variant) if mg_variant is not None else None
        self._beyond_eds = bool(beyond_eds)
        self._fkpt_approximation = bool(fkpt_approximation)
        modes = {'full': (True, False), 'fkpt': (True, True),
                 'eds': (False, True), 'eds_fk': (False, True)}
        if kernel_mode is not None:
            if kernel_mode not in modes:
                raise ValueError(f'Unknown kernel_mode={kernel_mode!r}; choose from {tuple(modes)}')
            self._beyond_eds, self._fkpt_approximation = modes[kernel_mode]
        self._eds_constant_growth = kernel_mode == 'eds'
        if self._beyond_eds and not self._fkpt_approximation:
            if self._model.upper() == 'HDKI' and (self._mg_variant or '').upper() in ('EFT_DE', 'EFTDE'):
                raise NotImplementedError('Full EFT_DE kernels require translation of the EFTCAMB interpolators')
            if self._model.upper() == 'HS' and screening:
                raise NotImplementedError('Full HS kernels currently require screening=0 (NoScreen)')
        self._use_numba = bool(use_numba)
        self._include_neutrino_corrections = bool(include_neutrino_corrections)
        self._hs_kwargs = dict(
            n_HS=float(n_HS),
            beta2=float(beta2),
            screening=int(screening),
            omegaBD=float(omegaBD),
        )
        self._eft_kwargs = dict(
            eftcamb_h1_interp=eftcamb_h1_interp,
            eftcamb_h3_interp=eftcamb_h3_interp,
            eftcamb_h5_interp=eftcamb_h5_interp,
        )
        self._binning_kwargs = dict(z_div=float(z_div), z_TGR=float(z_TGR), z_tw=float(z_tw),
                                     scale_bins=bool(scale_bins), k_TGR=float(k_TGR), k_c=float(k_c),
                                     k_S=float(k_S), k_tw=float(k_tw))
        self._mg_params_override = dict(mg_params_override or {})
        # Bind an optional pre-trained ingredient provider to the live MG parameters
        # on every call. Its accuracy is separate from the live-kernel validation.
        self._ingredients_provider = ingredients_provider
        self._to_poles = ProjectToPoles(mu=mu, ells=self.ells)
        self._fkpt_kmin = float(min(1e-3, float(np.min(self.k))))
        self._fkpt_kmax = float(max(1.0, float(np.max(self.k))))
        self._fkpt_Nk_kernel = int(min(len(self.k), 120))
        # Expose the loop quadrature for reproducible convergence checks.
        self._fkpt_nquad_steps = int(fkpt_nquad_steps)
        self._fkpt_NQ = int(fkpt_nq)
        self._fkpt_NR = int(fkpt_nr)
        # Optional JAX table builder; the wrapper retains external-callback semantics.
        self._use_jax_tables = bool(use_jax_tables)

        model_u = self._model.strip().upper()
        variant_u = (self._mg_variant or '').strip().upper()
        self._is_binning = (model_u == 'PHENOM' and variant_u == 'BINNING')

        # growth_source: where f(k) for the linear-growth sector comes from.
        #   'ode'      -- fkptjax integrates the binned mu growth ODE itself (default,
        #                 previous behaviour).
        #   'template' -- take f(k) and f0 from the template, which already derives them
        #                 as sqrt(P_theta/P_delta) and sqrt(P_theta/P_delta)|_{k->0}.
        # The second route matters when the template is served by an emulator: the ODE
        # and the emulated P_theta are then two independent statements about the same
        # cosmology's growth, and nothing forces them to agree. Taking f(k) from the
        # template makes the loop kernels and the linear spectrum consistent by
        # construction, and skips the diffrax solve over the full extrapolated k grid.
        #
        # Scope: this replaces the LINEAR growth only. With beyond_eds=True the
        # beyond-EdS kernel constants still come from their own third-order ODE, which
        # needs the MG parameters directly (fkptjax.jax_ode.kernel_constants_jax), so
        # mu1..mu4 remain live either way.
        self._growth_source = str(growth_source).strip().lower()
        if self._growth_source not in ('ode', 'template'):
            raise ValueError(f"growth_source must be 'ode' or 'template', got {growth_source!r}")

        # Kfuncs_to_tables_jax (the JAX/diffrax binning route) is deprecated as this
        # class's production path: every model, including PHENOM/binning, now goes
        # through the eager Kfuncs_to_tables builder below. This keeps a single code
        # path to wire the full (non-squeezed) beyond-EdS kernel treatment through
        # (both here and for the bispectrum), instead of maintaining it in two
        # builders. Kfuncs_to_tables_jax itself is untouched in fkptjax (still used by
        # its own validation examples); it can be selected explicitly with ``use_jax_tables=True``.
        self._is_external = True

    def _mg_kwargs(self):
        """FKPT MG keyword arguments relevant to the chosen model/variant.

        Reads MG parameter values from ``self.<name>.value`` (set by the pipeline before
        ``__call__``), resolves which ones the chosen model/variant actually consumes, and
        applies ``mg_params_override`` on top.
        """
        model_u = self._model.strip().upper()
        variant_u = (self._mg_variant or '').strip().upper()
        if model_u == 'HS':
            out = dict(fR0_HS=self.fR0_HS.value, **self._hs_kwargs)
        elif model_u == 'NDGP':
            out = dict(r_c=self.r_c.value)
        elif model_u in ('LCDM', 'GR'):
            out = {}
        elif model_u == 'HDKI':
            if variant_u in ('MU_OMDE', 'MUOMDE'):
                out = dict(mu0=self.mu0.value)
            elif variant_u == 'BZ':
                out = dict(beta_1=self.beta_1.value, lambda_1=self.lambda_1.value, exp_s=self.exp_s.value)
            elif variant_u in ('BZ_MASS', 'BZMASS'):
                out = dict(mu_kinf_BZmass=self.mu_kinf_BZmass.value,
                           lambda_a_BZmass=self.lambda_a_BZmass.value,
                           lambda_dS_BZmass=self.lambda_dS_BZmass.value)
            elif variant_u in ('EFT_DE', 'EFTDE'):
                out = dict(self._eft_kwargs)
            else:
                raise ValueError(
                    f"Unknown mg_variant={self._mg_variant!r} for model='HDKI'. "
                    "Expected 'mu_OmDE', 'BZ', 'BZ_Mass', or 'EFT_DE'."
                )
        elif model_u == 'PHENOM':
            if variant_u == 'BINNING':
                out = dict(mu1=self.mu1.value, mu2=self.mu2.value,
                           mu3=self.mu3.value, mu4=self.mu4.value)
            elif variant_u in ('GROWTH_INDEX', 'GROWTH_INDEX_YUKAWA'):
                out = dict(
                    gamma_0=self.gamma_0.value,
                    gamma_a=self.gamma_a.value,
                    t_k=self.t_k.value,
                    d_s=self.d_s.value,
                )
            else:
                raise ValueError(
                    f"Unknown mg_variant={self._mg_variant!r} for model='PHENOM'. "
                    "Expected 'binning', 'growth_index', or 'growth_index_yukawa'."
                )
        else:
            raise ValueError(
                f"Unknown or unsupported model={self._model!r}. "
                "Expected 'LCDM'/'GR', 'HS', 'NDGP', 'HDKI', or 'PHENOM'."
            )
        out.update(self._mg_params_override)
        if model_u == 'HDKI' and variant_u in ('EFT_DE', 'EFTDE'):
            required = (
                'eftcamb_h1_interp',
                'eftcamb_h3_interp',
                'eftcamb_h5_interp',
            )
            missing = [name for name in required if out.get(name) is None]
            if missing:
                raise ValueError(
                    "HDKI/EFT_DE requires the EFTCAMB interpolators: "
                    + ', '.join(missing)
                )
        return out

    def __call__(self):
        from fkptjax.pipelines import make_table_state

        qpar = self.template.qpar
        qper = self.template.qper
        jac, kap, muap = self.template.ap_k_mu(self.k[:, None], self._to_poles.mu)

        Om = self.template.cosmo['Omega_m']
        xnow = -3.912023
        mg_kwargs = self._mg_kwargs()
        if self._is_binning:
            mg_kwargs.update(self._binning_kwargs)

        neutrino_correction = self._get_neutrino_correction(
            self.template.cosmo,
            xnow=xnow,
        )
        if self._growth_source == 'template':
            # self.template.fk / .f0 are set by the template's own __call__ as
            # sqrt(P_theta/P_delta) on self.template.k and at k0 = 1e-3 respectively.
            # Passing f0 explicitly matters: fkptjax would otherwise re-estimate it by
            # averaging f(k) below f0_kmax, a different definition that would drift
            # from the template's value.
            for _attr in ('fk', 'f0'):
                if getattr(self.template, _attr, None) is None:
                    raise ValueError(
                        f"growth_source='template' needs template.{_attr}, which "
                        f"{type(self.template).__name__} did not set")
            mg_kwargs['fk'] = self.template.fk
            mg_kwargs['f0'] = self.template.f0

        if self._eds_constant_growth:
            # Pure EdS velocity kernels require a constant linear growth rate too.
            # Keep the chosen model's linear density spectrum and its large-scale f0.
            mg_kwargs['f0'] = self.template.f0
            mg_kwargs['fk'] = jnp.full_like(self.template.k, self.template.f0)

        from fkptjax.kfuncs_to_tables import Kfuncs_to_tables, Kfuncs_to_tables_jax
        _table_builder = Kfuncs_to_tables_jax if self._use_jax_tables else Kfuncs_to_tables
        if self._growth_source == 'template':
            # Fail loudly on an fkptjax that predates the external-f(k) feature:
            # **mg_kwargs would otherwise raise a bare TypeError, or worse, a
            # permissive **kwargs signature would swallow fk and silently keep
            # solving the ODE -- exactly the inconsistency this option removes.
            import inspect
            _sig = inspect.signature(_table_builder).parameters
            _missing = [p for p in ('fk', 'f0') if p not in _sig]
            if _missing:
                raise NotImplementedError(
                    f"growth_source='template' needs an fkptjax whose "
                    f"{_table_builder.__name__} accepts {_missing}; the installed one "
                    f"does not. Update fkptjax or use growth_source='ode'.")
        ingredients_fn = None
        if self._beyond_eds and not self._fkpt_approximation and self._ingredients_provider is not None:
            # Bind fresh to the CURRENT live parameter values every call -- mirrors how
            # `combine_bias_terms_spectrum3_poles` rebuilds `mg_kernel_fn` fresh rather
            # than caching it. Filtered to the provider's own trained names, since
            # `mg_kwargs` carries whatever this model/variant needs (e.g. `mu0` for
            # HDKI/mu_OmDE, `mu1..mu4` for PHENOM/binning) and the provider only knows
            # the subset it was actually trained over.
            provider = self._ingredients_provider
            bind_kwargs = {name: mg_kwargs[name] for name in provider.param_names if name in mg_kwargs}
            ingredients_fn = provider.bind(**bind_kwargs)

        if self._use_jax_tables:
            if neutrino_correction is not None:
                raise NotImplementedError(
                    "use_jax_tables=True does not support neutrino_correction "
                    "(Kfuncs_to_tables_jax only accepts NeutrinoTransferCorrection-like "
                    "objects for that, untested here) -- use --no-include-neutrino-"
                    "corrections or use_jax_tables=False.")
            table_w, table_now, kernel_constants = _table_builder(
                k=self.template.k, pk=self.template.pk_dd, pk_now=self.template.pknow_dd,
                z=float(self.template.z), Om=Om,
                kmin=self._fkpt_kmin, kmax=self._fkpt_kmax, Nk_kernel=self._fkpt_Nk_kernel,
                nquadSteps=self._fkpt_nquad_steps, NQ=self._fkpt_NQ, NR=self._fkpt_NR,
                xnow=xnow, f0_kmax=1e-3,
                beyond_eds=self._beyond_eds, fkpt_approximation=self._fkpt_approximation,
                model=self._model, mg_variant=self._mg_variant,
                return_kernel_constants=True,
                ingredients_fn=ingredients_fn,
                **mg_kwargs,
            )
        else:
            table_w, table_now, kernel_constants = _table_builder(
                k=self.template.k, pk=self.template.pk_dd, pk_now=self.template.pknow_dd,
                z=float(self.template.z), Om=Om,
                kmin=self._fkpt_kmin, kmax=self._fkpt_kmax, Nk_kernel=self._fkpt_Nk_kernel,
                nquadSteps=self._fkpt_nquad_steps, NQ=self._fkpt_NQ, NR=self._fkpt_NR,
                xnow=xnow, ode_method='RKQS', f0_kmax=1e-3,
                beyond_eds=self._beyond_eds, fkpt_approximation=self._fkpt_approximation,
                model=self._model, mg_variant=self._mg_variant,
                use_numba=self._use_numba,
                neutrino_correction=neutrino_correction,
                return_kernel_constants=True,
                ingredients_fn=ingredients_fn,
                **mg_kwargs,
            )
        self._table_w = table_w
        self._table_now = table_now
        self._kernel_constants = kernel_constants
        self._table_state = make_table_state(table_w, table_now, kernel_constants=kernel_constants)

        self.jac = jac
        self.kap = kap
        self.muap = muap
        self.qpar = qpar
        self.qper = qper
        self.sigma8 = self.template.sigma8
        self.fsigma8 = self.template.fsigma8
        self.sigma8_fid = self.template.sigma8_fid
        self.f0 = self._table_state.f0
        self.fk = self._table_state.fk
        # the template's growth rate, so an emulator can route f0 against it: f0 comes from
        # fkpt's own growth (an ODE in Omega_m) and the two are not the same number
        self.f = self.template.f

        # Carry the nonlinear model as a pytree so callbacks and emulated calculators
        # can evaluate per-triangle kernels without accessing live Parameter objects.
        from fkptjax import mg_jax as _bj_call
        from fkptjax.kfuncs_to_tables import _resolve_mg_kind as _resolve_mg_kind_call

        model_u_call = self._model.strip().upper()
        variant_u_call = (self._mg_variant or '').strip().upper()
        mg_kwargs_for_P = dict(mg_kwargs, neutrino_correction=neutrino_correction)
        if model_u_call == 'HDKI' and variant_u_call in ('BZ_MASS', 'BZMASS'):
            for _old, _new in (('mu_kinf_BZmass', 'mu_kinf'),
                               ('lambda_a_BZmass', 'lambda_a'),
                               ('lambda_dS_BZmass', 'lambda_dS')):
                if _old in mg_kwargs_for_P:
                    mg_kwargs_for_P[_new] = mg_kwargs_for_P.pop(_old)
        import inspect as _inspect_call
        _valid_call = set(_inspect_call.signature(_bj_call.pack_constants_jnp).parameters)
        mg_kwargs_for_P = {name: value for name, value in mg_kwargs_for_P.items() if name in _valid_call}
        kind_call = _resolve_mg_kind_call(self._model, self._mg_variant)
        self._P = _bj_call.pack_constants_jnp(om=Om, ol=1.0 - Om, kind=kind_call, **mg_kwargs_for_P)
        self._xstop = jnp.log(1.0 / (1.0 + jnp.asarray(self.template.z, dtype=jnp.float64)))

    def combine_bias_terms_spectrum2_poles(self, pars, bias_scheme, damping, damping_method=None, use_GTNS=None, redshift_smearing=None,
                                           sn1=None, sn4=None):
        """Evaluate power-spectrum multipoles for the FOLPS-ordered bias vector *pars*.

        Matches :meth:`FOLPSPTSpectrum2Poles.combine_bias_terms_spectrum2_poles`'s signature
        exactly, so a :class:`FOLPSTracerSpectrum2Poles` can take this calculator as its ``pt``
        directly (same bias parametrization, same 12-element ordering, ``IR_resummation=True``
        hardcoded as in FOLPS). Reads only from attributes set by ``__call__`` (or
        ``tree_unflatten`` when emulated).
        """
        # fkptjax only implements the original FOLPSD convention (tree-level Kaiser undamped,
        # GTNS kept); its None default keeps that, unlike the FOLPS pt where None = 'tree+loop+ctr'.
        if damping_method not in (None, 'loop+ctr'):
            raise NotImplementedError(f"damping_method={damping_method!r} is not supported by the fkptjax pipeline (use the FOLPS pt)")
        if use_GTNS not in (None, True):
            raise NotImplementedError(f"use_GTNS={use_GTNS!r} is not supported by the fkptjax pipeline, which always keeps GTNS (use the FOLPS pt)")
        # fkptjax has no hook for the redshift_smearing damping; accept the kwarg (the caller in
        # FOLPSTracerSpectrum2Poles.__call__ always passes it) but only the None no-op is supported.
        if redshift_smearing is not None:
            raise NotImplementedError('redshift_smearing is not supported by the fkptjax pipeline (use the FOLPS pt)')
        # fkptjax builds the multipoles itself, with no hook for an extra stochastic term
        if sn1 is not None or sn4 is not None:
            raise NotImplementedError('sn1 and sn4 are not supported by the fkptjax pipeline (use the FOLPS pt)')
        from fkptjax.pipelines import poles_from_tables

        return poles_from_tables(
            self._table_state, jac=self.jac, kap=self.kap, muap=self.muap,
            pars=jnp.asarray(pars), mu=self._to_poles.mu, wmu=self._to_poles.wmu, ells=self.ells,
            bias_scheme=bias_scheme, IR_resummation=True, damping=damping,
            to_poles=self._to_poles,
        )

    def combine_bias_terms_spectrum3_poles(self, pars, k1k2, multipoles, **kwargs):
        """Evaluate bispectrum multipoles for *pars* (FKPT bias vector, Sugiyama_Bell basis).

        Reads only from attributes set by ``__call__`` (or ``tree_unflatten`` when emulated).
        Includes ``calA``/``calAp`` (beyond-EdS kernel constants) in ``k_pkl_pklnw_fk``, unlike
        the FOLPS analogue, since they matter when ``beyond_eds=True``. These are the flat,
        squeezed-large-scale-limit scalars (fallback for ``fkpt_approximation=True``, or when
        ``beyond_eds=False``).

        When ``fkpt_approximation=False`` (and ``beyond_eds=True``), also builds
        ``mg_kernel_fn`` -- a closure around ``fkptjax.MG_kernels.A_B_grid`` -- and passes it
        through to folps' ``bispectrum()``/``Z2``, which use it to evaluate the genuine,
        non-squeezed :math:`\\mathcal A(k_f,k_1,k_2)`/:math:`\\mathcal B(k_f,k_1,k_2)` at the
        real AP-transformed triangle legs of each cyclic term, instead of reusing the flat
        scalar above for both roles. Mirrors the power-spectrum full-kernel path
        (``fkpt_approximation=False`` in ``Kfuncs_to_tables``) for the bispectrum.

        The k-grid is detached for the same reason as in
        :meth:`FOLPSPTSpectrum2Poles.combine_bias_terms_spectrum3_poles`: emulated, it arrives as
        a traced (but constant) output, and differentiating folps' interpolation with respect to
        its own abscissa gives NaN gradients.
        """
        calA, calAp = self._kernel_constants[0], self._kernel_constants[1]
        calA_arr = jnp.ones_like(self._table_w[0]) * calA
        calAp_arr = jnp.ones_like(self._table_w[0]) * calAp
        k_pkl_pklnw_fk = jnp.array([
            jax.lax.stop_gradient(self._table_w[0]), self._table_w[1], self._table_now[1], self._table_w[2] * self.f0,
            calA_arr, calAp_arr,
        ])

        mg_kernel_fn = None
        if self._beyond_eds and not self._fkpt_approximation:
            from fkptjax import MG_kernels as _mgk

            model_u = self._model.strip().upper()
            variant_u = (self._mg_variant or '').strip().upper()
            if model_u == 'HDKI' and variant_u in ('EFT_DE', 'EFTDE'):
                raise NotImplementedError(
                    "fkpt_approximation=False's bispectrum A/B feed does not yet support "
                    "HDKI/EFT_DE: its eftcamb_h1_interp/h3/h5 convention needs translating "
                    "to pack_constants_jnp's eftde_*_grid inputs separately."
                )

            # `self._P`/`self._xstop` are built ONCE in `__call__` and carried as genuine
            # tree_flatten children (see there for why) -- this is what makes mg_kernel_fn
            # work on an EMULATED pt too, not just a live one: no live Parameter access or
            # `self.template` needed here at all anymore.
            P = self._P
            xnow = -3.912023
            xstop = self._xstop

            def mg_kernel_fn(kf, k1, k2):
                # Matches the production power-spectrum solver. BZ_Mass validation
                # on the 36 x 16 x 3 triangle mesh gives absolute RK4-vs-adaptive
                # differences <3e-7 in A/B and <9e-7 in Ap/Bp. Relative derivative
                # errors alone are misleading near their zero crossings.
                A, B, Ap, Bp = _mgk.A_B_grid(kf, k1, k2, P, xnow, xstop, solver='rk4', n_steps=64)
                return A, Ap, B, Bp

        # `mg_kernel_fn` is only threaded through folps' Sugiyama_Bell (the `use_fk` branch of
        # `_get_spectrum3poles_folps`), not through Scoccimarro_Bell.  Without this check the
        # scoccimarro basis would silently fall back to the flat squeezed calA/calAp for both the
        # A and B roles -- i.e. quietly return the very approximation `fkpt_approximation=False`
        # asked to switch off.  Fail loudly instead.  `basis` always arrives here: the tracer puts
        # it in `self._options`.
        if mg_kernel_fn is not None and 'scoccimarro' in kwargs.get('basis', 'sugiyama'):
            raise NotImplementedError("fkpt_approximation=False (kernel_mode='full') is not wired through the "
                                      "scoccimarro basis: folps' Scoccimarro_Bell does not receive mg_kernel_fn, so "
                                      "the genuine non-squeezed A/B would be silently replaced by the flat squeezed "
                                      "scalars.  Use basis='sugiyama', or fkpt_approximation=True.")

        return _get_spectrum3poles_folps(
            pars, k1k2, k_pkl_pklnw_fk,
            self.f0, self.qpar, self.qper,
            multipoles=multipoles,
            use_fk=True,
            mg_kernel_fn=mg_kernel_fn,
            **kwargs,
        )

    @staticmethod
    def _resolve_cosmo_provider(cosmo, method):
        """Return an object exposing the requested cosmology method."""
        for candidate in (
            cosmo,
            getattr(cosmo, '_cosmo', None),
            getattr(cosmo, 'cosmo', None),
        ):
            if candidate is not None and hasattr(candidate, method):
                return candidate
        return None

    def _get_neutrino_correction(self, cosmo, *, xnow):
        """Build the internal massive-neutrino FKPT source correction."""
        if not self._include_neutrino_corrections:
            return None

        provider = self._resolve_cosmo_provider(cosmo, 'get_transfer')
        if provider is None:
            raise AttributeError(
                "include_neutrino_corrections=True requires a "
                "cosmology object exposing get_transfer()."
            )

        try:
            transfer_table = provider.get_transfer().table()
        except Exception as exc:
            raise RuntimeError(
                "Could not obtain the transfer table required for "
                "massive-neutrino FKPT corrections."
            ) from exc

        from fkptjax.neutrinos import NeutrinoTransferCorrection

        correction = NeutrinoTransferCorrection.from_cosmoprimo_transfer_table(
            transfer_table,
            numerator='delta_tot',
            denominator='delta_nonu',
        )

        eta_start = float(xnow)
        eta_stop = float(np.log(1. / (1. + float(self.template.z))))
        eta_values = np.asarray(correction.eta, dtype='f8')
        eta_min = float(np.min(eta_values))
        eta_max = float(np.max(eta_values))

        if (
            eta_min > eta_start + 1.e-12
            or eta_max < eta_stop - 1.e-12
        ):
            z_required = float(np.exp(-eta_start) - 1.)
            raise ValueError(
                "The transfer table does not cover the complete "
                "FKPT ODE interval. "
                f"Transfer outputs are required through at least "
                f"z={z_required:.3f}; available eta range is "
                f"[{eta_min:.6f}, {eta_max:.6f}]."
            )

        return correction

    @classmethod
    def get_emulator_cls(cls):
        """The exact-scaling emulator for the fkpt pt:
        :class:`FKPTEmulator`.

        Amplitude only: fkpt's growth is derived internally from (z, Omega_m) and is blind to
        w0/wa, so it must NOT be rescaled.  See that class for the beyond-EdS caveat.
        """
        return FKPTEmulator

    def tree_flatten(self):
        kernel_constants = self._kernel_constants
        children = ([self.jac, self.kap, self.muap, self.qpar, self.qper, self.sigma8,
                     self.fsigma8, self.sigma8_fid, self.f, self.f0]
                    + list(self._table_w) + list(self._table_now) + list(kernel_constants or ())
                    # `_P` (a nested MGConstants pytree) and `_xstop`: see __call__'s own
                    # comment -- needed so combine_bias_terms_spectrum3_poles's mg_kernel_fn
                    # works on an EMULATED pt too, not just a live one.
                    + [self._P, self._xstop])
        aux = {'k': self.k, 'ells': self.ells, 'mu': self._to_poles.mu, 'wmu': self._to_poles.wmu,
               'n_table_w': len(self._table_w), 'n_table_now': len(self._table_now),
               'has_kernel_constants': kernel_constants is not None,
               # Static (non-MG-parameter-dependent) config the bispectrum's mg_kernel_fn
               # needs and which is otherwise only ever set by __post_init__ -- never present
               # on an emulated instance, which skips __init__/__post_init__ entirely.
               'beyond_eds': self._beyond_eds, 'fkpt_approximation': self._fkpt_approximation,
               'model': self._model, 'mg_variant': self._mg_variant}
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        from fkptjax.pipelines import make_table_state

        obj = object.__new__(cls)
        it = iter(children)
        obj.jac = next(it)
        obj.kap = next(it)
        obj.muap = next(it)
        obj.qpar = next(it)
        obj.qper = next(it)
        obj.sigma8 = next(it)
        obj.fsigma8 = next(it)
        obj.sigma8_fid = next(it)
        obj.f = next(it)
        f0 = next(it)
        obj._table_w = tuple(next(it) for _ in range(aux['n_table_w']))
        obj._table_now = tuple(next(it) for _ in range(aux['n_table_now']))
        obj._kernel_constants = tuple(next(it) for _ in range(4)) if aux['has_kernel_constants'] else None
        obj._P = next(it)
        obj._xstop = next(it)
        obj._table_state = make_table_state(obj._table_w, obj._table_now, kernel_constants=obj._kernel_constants)
        # after `make_table_state`, which derives its own f0 from the tables: the child is the
        # routed one, and the two agree only if both were rescaled by the same growth ratio
        obj.f0 = f0
        obj.k = aux['k']
        obj.ells = aux['ells']
        obj.fk = obj._table_state.fk
        obj._to_poles = ProjectToPoles.__new__(ProjectToPoles)
        obj._to_poles.mu = aux['mu']
        obj._to_poles.wmu = aux['wmu']
        obj._to_poles.ells = aux['ells']
        obj._beyond_eds = aux['beyond_eds']
        obj._fkpt_approximation = aux['fkpt_approximation']
        obj._model = aux['model']
        obj._mg_variant = aux['mg_variant']
        return obj


def _check_ide_kernels(ide_kernels):
    if ide_kernels not in ('full', 'eds'):
        raise ValueError(f"ide_kernels must be 'full' or 'eds', got {ide_kernels!r}")
    return str(ide_kernels)


def _ide_kernel_coefficients(ide, ide_kernels):
    """The coefficients the loop / bispectrum KERNELS use: ``ide`` ('full') or its EdS limit ('eds'). The IR damping
    always uses ``ide`` itself."""
    if ide_kernels == 'eds':
        from fkptjax.ide import eds_kernel_coefficients
        return eds_kernel_coefficients(ide)
    return ide


class FKPTJAXIDEPTSpectrum2Poles(FKPTJAXPTSpectrum2Poles):
    r"""
    FKPT one-loop power spectrum multipoles with the interacting-dark-energy (IDE) kernels.

    Drop-in ``pt`` for :class:`FOLPSTracerSpectrum2Poles` / :class:`FKPTJAXTracerSpectrum2Poles`,
    like :class:`FKPTJAXPTSpectrum2Poles` (same outputs, same
    ``combine_bias_terms_spectrum2_poles``), but the loop kernels are fkptjax's exact,
    scale-independent IDE kernels (``fkptjax.ide``) instead of the MG ones:

    - the IDE background -- :math:`E = 2 + d\ln H/dN`, :math:`Q_p = 1.5\,\Omega_{cb}(z)` and the
      dilution rate :math:`g(z)` of the chosen ISiTIDE coupling -- is built from
      ``background.efunc``/``Omega_cdm``/``Omega_b``/``Omega_de`` (and ``params.beta``), requested
      from ``template.cosmo`` through the requirements API on a uniform grid in
      :math:`N = \ln a` from ``ide_z_ini`` to ``template.z``
      (``fkptjax.ide_isitide.ide_background``);
    - ``fkptjax.ide.ide_kernel_coeffs`` gives the kernel coefficients at ``template.z``
      (``self.ide``, an ``IDEKernelCoeffs`` pytree);
    - ``Kfuncs_to_tables(..., ide=self.ide)`` builds the loop tables from the template's
      :math:`P_{cb}` (``pk_dd``/``pknow_dd``), with :math:`f_0 = f(k) = f_Q` (``self.f0 = ide.fQ``), the velocity growth rate :math:`f_Q = f + g`;
    - the FOLPS projection uses the IDE IR damping (:math:`\Gamma_1`, :math:`f_\Psi` from ``self.ide``).

    Parameters
    ----------
    k, template, ells, mu :
        As for :class:`FKPTJAXPTSpectrum2Poles`. ``template`` must carry a cosmology
        (``template.cosmo``), e.g. :class:`DirectSpectrum2Template` on an ``isitide`` engine.
    ide_model : str, default='IDEModel1'
        ISiTIDE ``dark_energy_model`` of ``template.cosmo`` (see
        ``fkptjax.ide_isitide.SUPPORTED_MODELS``): it fixes how :math:`g` follows from the
        background. Q proportional to rho_de (Models 1, 3) and to rho_c (Models 2, 4; g = 0) are
        exact; Models 5/6 use the linear-coupling approximation documented in
        ``fkptjax.ide_isitide``.
    ide_ic : str, default='growing'
        Initial data of the growth system at ``ide_z_ini``: 'growing' (growing mode of the
        coupled system with E, A_Phi, g frozen there) or 'eds' (EdS growing mode, as in fkpt and
        fkpt-DMdilution; leaves ~0.25-0.7% errors in the second/third-order coefficients of
        Model 2 at beta = 0.1-0.3).
    ide_z_ini : float, default=50.
        Start of the growth integration.
    ide_n_grid : int, default=2000
        Number of uniform N nodes on which the background is requested.
    fkpt_nquad_steps, fkpt_nq, fkpt_nr, use_jax_tables :
        As for :class:`FKPTJAXPTSpectrum2Poles`.
    loops : bool, default=True
        Build the one-loop tables (needed by the power spectrum). ``False`` skips them, for a
        bispectrum-only pt; ``combine_bias_terms_spectrum2_poles`` then raises.
    ide_kernels : str, default='full'
        'full': fkptjax's exact IDE kernels. 'eds': the EdS kernels (``fkptjax.ide.eds_kernel_coefficients``: Gamma1
        = L = F = S = 1, primes and mass weights 0, f/fQ = 1) in the loop tables and the bispectrum, everything else
        unchanged -- f_Q, the IDE BAO damping (Gamma1, fPsi), the linear P_cb, the fkpt loop numerics and RSD
        assembly -- so 'full' vs 'eds' isolates the second- and third-order kernels.
    bispectrum_nk : int, default=1600
        Number of log-spaced points of the linear P_cb fed to the tree-level bispectrum: the
        template's P_cb (and no-wiggle P_cb), cubic-spline resampled in ln k over the template's
        k range. FOLPS interpolates it linearly at the triangle legs, so the grid sets the
        accuracy: |dB/B| <~ 2e-5 at 1600 points against a converged grid, ~1e-3 on the template's
        400 points as is, and 0.3-0.4% at k <= 0.12 on the loop tables' <= 120-point grid (which
        is therefore not used).

    Notes
    -----
    External (``_is_external = True``), like :class:`FKPTJAXPTSpectrum2Poles`. Its emulator
    is the generic :class:`CalculatorEmulator` (the IDE coefficients ride as degree-0
    children); the exact-scaling :class:`FKPTEmulator` assumes the MG growth and is not
    used.

    The tree-level bispectrum (``combine_bias_terms_spectrum3_poles``, for
    :class:`FKPTJAXTracerSpectrum3Poles`) uses the same ``self.ide`` as the power spectrum:
    fkptjax's IDE second-order kernels (F2, G2 with Gamma1, L, WL, r_G), f_Q in Z1/Z2 and in the
    shot-noise and FoG terms, and the IDE BAO damping (Gamma1, f_Psi) of each leg. A P+B fit
    passes one instance of this class to both tracers, so P and B share the coefficients.
    """
    _IDE_BACKGROUND = ('efunc', 'Omega_cdm', 'Omega_b', 'Omega_de')

    def __init__(self, k=None, template=None, ells=(0, 2, 4), mu=6, ide_model='IDEModel1',
                 ide_ic='growing', ide_z_ini=50., ide_n_grid=2000,
                 fkpt_nquad_steps=300, fkpt_nq=10, fkpt_nr=10, use_jax_tables=False, loops=True,
                 bispectrum_nk=1600, ide_kernels='full', **kwargs):
        # Nodes only (no MG parameters: the IDE coupling comes from the cosmology).
        if k is None:
            k = np.linspace(0.01, 0.2, 101)
        self.k = np.asarray(k, dtype='f8')
        self.ells = tuple(ells)
        if template is None:
            template = DirectSpectrum2Template()
        self.template = template
        self.template.update(with_now='peakaverage')

    def __post_init__(self, k=None, template=None, ells=(0, 2, 4), mu=6, ide_model='IDEModel1',
                      ide_ic='growing', ide_z_ini=50., ide_n_grid=2000,
                      fkpt_nquad_steps=300, fkpt_nq=10, fkpt_nr=10, use_jax_tables=False, loops=True,
                      bispectrum_nk=1600, ide_kernels='full', **kwargs):
        _import_folps()
        from fkptjax.ide_isitide import SUPPORTED_MODELS, ide_grid
        self._ide_kernels = _check_ide_kernels(ide_kernels)
        self._loops = bool(loops)
        self._bispectrum_nk = int(bispectrum_nk)
        if ide_model not in SUPPORTED_MODELS:
            raise ValueError(f'ide_model={ide_model!r} is not supported; choose from {SUPPORTED_MODELS}')
        if ide_ic not in ('growing', 'eds'):
            raise ValueError(f"ide_ic must be 'growing' or 'eds', got {ide_ic!r}")
        cosmo = getattr(self.template, 'cosmo', None)
        if cosmo is None or not hasattr(cosmo, 'add_requirements'):
            raise ValueError(f'{type(self).__name__} needs a template with a cosmology '
                             f'(e.g. DirectSpectrum2Template), got {type(self.template).__name__}')
        self._ide_model = str(ide_model)
        self._ide_ic = str(ide_ic)
        self._ide_z_ini = float(ide_z_ini)
        self._to_poles = ProjectToPoles(mu=mu, ells=self.ells)
        self._fkpt_kmin = float(min(1e-3, float(np.min(self.k))))
        self._fkpt_kmax = float(max(1.0, float(np.max(self.k))))
        self._fkpt_Nk_kernel = int(min(len(self.k), 120))
        self._fkpt_nquad_steps = int(fkpt_nquad_steps)
        self._fkpt_NQ = int(fkpt_nq)
        self._fkpt_NR = int(fkpt_nr)
        self._use_jax_tables = bool(use_jax_tables)
        # attributes the inherited methods read
        self._model, self._mg_variant = 'IDE', self._ide_model
        self._beyond_eds, self._fkpt_approximation = True, True
        self._is_external = True
        # IDE background on a uniform N grid from z_ini to the template redshift
        self._ide_N = ide_grid(z_ini=self._ide_z_ini, z_out_min=float(self.template.z), n_grid=int(ide_n_grid))
        self._ide_z = 1. / np.exp(self._ide_N) - 1.
        requirements = {f'background.{name}': [{'z': self._ide_z}] for name in self._IDE_BACKGROUND}
        requirements['params.beta'] = None
        requirements['params.Omega_m'] = None  # IDE MOD (B-040): the loop tables read it
        cosmo.add_requirements(requirements)

    def __call__(self):
        from fkptjax.ide import ide_kernel_coeffs
        from fkptjax.ide_isitide import ide_background
        from fkptjax.kfuncs_to_tables import Kfuncs_to_tables, Kfuncs_to_tables_jax
        from fkptjax.pipelines import make_table_state

        template, cosmo = self.template, self.template.cosmo
        jac, kap, muap = template.ap_k_mu(self.k[:, None], self._to_poles.mu)
        background = cosmo.get_background()
        values = [np.asarray(getattr(background, name)(self._ide_z)) for name in self._IDE_BACKGROUND]
        bg = ide_background(self._ide_model, float(cosmo.get('params.beta')), self._ide_N, *values)  # clipped, as the emulated background
        z = float(template.z)
        ide = ide_kernel_coeffs(z, bg, z_ini=self._ide_z_ini, ic=self._ide_ic)

        self.ide = ide
        self._kernel_constants = ide
        # linear P_cb for the tree-level bispectrum: the template's, resampled (cubic in ln k) onto
        # bispectrum_nk log points, since FOLPS interpolates it linearly (see the class docstring)
        from scipy.interpolate import CubicSpline
        lnk = np.log(np.asarray(template.k))
        lnkf = np.linspace(lnk[0], lnk[-1], self._bispectrum_nk)
        self._linear = (jnp.asarray(np.exp(lnkf)),
                        jnp.asarray(CubicSpline(lnk, np.asarray(template.pk_dd))(lnkf)),
                        jnp.asarray(CubicSpline(lnk, np.asarray(template.pknow_dd))(lnkf)))
        if self._loops:
            builder = Kfuncs_to_tables_jax if self._use_jax_tables else Kfuncs_to_tables
            kernel_ide = _ide_kernel_coefficients(ide, self._ide_kernels)
            table_w, table_now, _ = builder(
                k=template.k, pk=template.pk_dd, pk_now=template.pknow_dd, z=z, Om=cosmo['Omega_m'],
                kmin=self._fkpt_kmin, kmax=self._fkpt_kmax, Nk_kernel=self._fkpt_Nk_kernel,
                nquadSteps=self._fkpt_nquad_steps, NQ=self._fkpt_NQ, NR=self._fkpt_NR,
                ide=kernel_ide, return_kernel_constants=True)
            self._table_w = table_w
            self._table_now = table_now
            # the damping (tables_to_pkmu) reads the table state's ide: the full coefficients
            self._table_state = make_table_state(table_w, table_now, kernel_constants=kernel_ide, ide=ide)
        else:  # bispectrum only: no loop tables
            self._table_w = self._table_now = self._table_state = None

        self.jac = jac
        self.kap = kap
        self.muap = muap
        self.qpar = template.qpar
        self.qper = template.qper
        self.sigma8 = template.sigma8
        self.fsigma8 = template.fsigma8
        self.sigma8_fid = template.sigma8_fid
        self.f0 = self._table_state.f0 if self._loops else ide.fQ  # = ide.fQ
        self.fk = self._table_state.fk if self._loops else None
        self.f = template.f
        self._P, self._xstop = None, None  # MG bispectrum feed: unused for IDE

    def combine_bias_terms_spectrum2_poles(self, pars, bias_scheme, damping, damping_method=None, use_GTNS=None,
                                           redshift_smearing=None, sn1=None, sn4=None):
        """As :meth:`FKPTJAXPTSpectrum2Poles.combine_bias_terms_spectrum2_poles`, plus the parametric
        redshift-smearing damping (QSO 'pdf+gauss' / 'pdf+lor') and the stochastic terms ``sn1`` (isotropic
        :math:`k^2`) and ``sn4`` (:math:`k^4 \\mu^4`), all of which the base (MG) fkptjax pt refuses.

        With any of them, the multipoles are assembled as the base's own path does (``poles_from_tables``
        with ``to_poles``: ``to_poles(jac * tables_to_pkmu(..., ide=...))``), with the additions of
        :meth:`FOLPSPTSpectrum2Poles.combine_bias_terms_spectrum2_poles`: ``jac * sn1 * kap**2`` and
        ``jac * sn4 * (kap * muap)**4`` added to :math:`P(k, \\mu)` at the AP-distorted :math:`k, \\mu` (``sn1``, ``sn4`` as
        normalised by :class:`FOLPSTracerSpectrum2Poles`: sn1 Rvir^2 / nbar, sn4 fsat sigv^4 / nbar), then :math:`P(k, \\mu)`
        multiplied by :math:`D^2(k\\mu)` at the observed (pre-AP) :math:`k, \\mu` before the projection -- the FOLPS
        convention, and the one the MG pt (``tools_MG.MGPTSpectrum2Poles``) uses.
        """
        if not self._loops:
            raise ValueError(f'{type(self).__name__} was built with loops=False (bispectrum only); '
                             'the power spectrum needs loops=True')
        if redshift_smearing is None and sn1 is None and sn4 is None:
            return super().combine_bias_terms_spectrum2_poles(pars, bias_scheme, damping, damping_method=damping_method,
                                                              use_GTNS=use_GTNS)
        # the base's checks (fkpt's FOLPSD convention), then its assembly with sn1, sn4 and the damping inserted
        if damping_method not in (None, 'loop+ctr'):
            raise NotImplementedError(f"damping_method={damping_method!r} is not supported by the fkptjax pipeline")
        if use_GTNS not in (None, True):
            raise NotImplementedError(f"use_GTNS={use_GTNS!r} is not supported by the fkptjax pipeline")
        from fkptjax.pipelines import tables_to_pkmu
        state = self._table_state
        pkmu = self.jac * tables_to_pkmu(self.kap, self.muap, jnp.asarray(pars), state.table_all, ncols=state.ncols,
                                         bias_scheme=bias_scheme, IR_resummation=True, damping=damping, ide=state.ide)
        if sn1 is not None:
            pkmu = pkmu + self.jac * sn1 * self.kap**2
        if sn4 is not None:
            pkmu = pkmu + self.jac * sn4 * (self.kap * self.muap)**4
        if redshift_smearing is not None:
            pkmu = pkmu * redshift_smearing(jnp.asarray(self.k)[:, None] * self._to_poles.mu)**2
        return self._to_poles(pkmu)

    def _bispectrum_linear(self):
        """(k, P_lin, P_lin no-wiggle) fed to the tree-level bispectrum: the template's P_cb on
        ``bispectrum_nk`` log points."""
        return self._linear

    def combine_bias_terms_spectrum3_poles(self, pars, k1k2, multipoles, **kwargs):
        """Tree-level bispectrum multipoles with the IDE kernels, for the FOLPS bias vector *pars*.

        Goes through :func:`_get_spectrum3poles_folps` (so the Scoccimarro triplet rotation,
        multipole selection and redshift smearing are the FOLPS path's) with fkptjax's
        ``IDEBispectrumCalculator`` bound to ``self.ide`` as the calculator. Reads only
        ``tree_flatten`` children, so it works on an emulated pt. The k-grid is detached for
        the reason given in :meth:`FOLPSPTSpectrum2Poles.combine_bias_terms_spectrum3_poles`.
        """
        import functools
        from fkptjax.ide_bispectrum import get_calculator_cls
        k, pk, pknow = self._bispectrum_linear()
        k = jax.lax.stop_gradient(jnp.asarray(k))
        k_pkl_pklnw_fk = jnp.array([k, pk, pknow, jnp.ones_like(k) * self.ide.fQ])
        calculator_cls = functools.partial(get_calculator_cls(), _ide_kernel_coefficients(self.ide, getattr(self, '_ide_kernels', 'full')),
                                           damping_ide=self.ide)
        return _get_spectrum3poles_folps(pars, k1k2, k_pkl_pklnw_fk, self.f0, self.qpar, self.qper,
                                         multipoles=multipoles, use_fk=True, calculator_cls=calculator_cls,
                                         **kwargs)

    @classmethod
    def get_emulator_cls(cls):
        """:class:`IDEFKPTEmulator`: the amplitude (``logA``) routed exactly, everything else --
        including ``w0_fld`` / ``wa_fld`` and the IDE parameters -- on the grid. (The MG
        :class:`FKPTEmulator` would also route w0 / wa and rescale by the MG growth, neither valid
        for IDE.) Pass ``cls=CalculatorEmulator`` for the generic expansion."""
        return IDEFKPTEmulator

    def tree_flatten(self):
        if self._loops:
            tables = list(self._table_w) + list(self._table_now)
            n_w, n_now = len(self._table_w), len(self._table_now)
        else:
            tables, n_w, n_now = [], 0, 0
        children = ([self.jac, self.kap, self.muap, self.qpar, self.qper, self.sigma8,
                     self.fsigma8, self.sigma8_fid, self.f, self.f0]
                    + tables + list(self._linear) + list(self.ide))
        aux = {'k': self.k, 'ells': self.ells, 'mu': self._to_poles.mu, 'wmu': self._to_poles.wmu,
               'n_table_w': n_w, 'n_table_now': n_now, 'ide_model': self._ide_model, 'loops': self._loops,
               'ide_kernels': getattr(self, '_ide_kernels', 'full')}
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        from fkptjax.ide import IDEKernelCoeffs
        from fkptjax.pipelines import make_table_state

        obj = object.__new__(cls)
        it = iter(children)
        (obj.jac, obj.kap, obj.muap, obj.qpar, obj.qper, obj.sigma8,
         obj.fsigma8, obj.sigma8_fid, obj.f) = (next(it) for _ in range(9))
        f0 = next(it)
        obj._loops = aux['loops']
        if obj._loops:
            obj._table_w = tuple(next(it) for _ in range(aux['n_table_w']))
            obj._table_now = tuple(next(it) for _ in range(aux['n_table_now']))
        else:
            obj._table_w = obj._table_now = None
        obj._linear = tuple(next(it) for _ in range(3))
        obj.ide = IDEKernelCoeffs(*(next(it) for _ in IDEKernelCoeffs._fields))
        obj._ide_kernels = aux.get('ide_kernels', 'full')
        obj._kernel_constants = _ide_kernel_coefficients(obj.ide, obj._ide_kernels)
        obj._table_state = (make_table_state(obj._table_w, obj._table_now, kernel_constants=obj._kernel_constants, ide=obj.ide)
                            if obj._loops else None)
        obj.f0 = f0
        obj.fk = obj._table_state.fk if obj._loops else None
        obj.k = aux['k']
        obj.ells = aux['ells']
        obj._to_poles = ProjectToPoles.__new__(ProjectToPoles)
        obj._to_poles.mu = aux['mu']
        obj._to_poles.wmu = aux['wmu']
        obj._to_poles.ells = aux['ells']
        obj._ide_model = aux['ide_model']
        obj._model, obj._mg_variant = 'IDE', aux['ide_model']
        obj._beyond_eds, obj._fkpt_approximation = True, True
        obj._P, obj._xstop = None, None
        return obj


class IDEKernelCoefficients(Calculator):
    r"""
    The IDE kernel coefficients at one redshift (``fkptjax.ide.IDEKernelCoeffs``), as their own node.

    This is the cosmology-dependent part of :class:`FKPTJAXIDEPTSpectrum2Poles`, in JAX: the ISiTIDE
    background (``background.efunc/Omega_cdm/Omega_b/Omega_de`` on a uniform :math:`N = \ln a` grid and
    ``params.beta``) turned into the scale-independent kernel amplitudes (:math:`\Gamma_1, L, W_L, F, W_F,
    S, W_S`, primes, :math:`f, f_Q, f_\Psi`) by ``fkptjax.ide.ide_kernel_coeffs``. On its own node it can
    be emulated on its own, over the background parameters only (``n_s`` and ``logA`` do not enter): a
    handful of smooth scalars, which is what makes the IDE hybrid (:class:`FKPTJAXIDEHybridPTSpectrum2Poles`)
    cheap.

    Parameters
    ----------
    cosmo : CosmoprimoCosmology
        ISiTIDE cosmology (engine ``'isitide'``).
    z : float
        Redshift of the coefficients.
    ide_model, ide_ic, ide_z_ini, ide_n_grid :
        As for :class:`FKPTJAXIDEPTSpectrum2Poles`.
    """
    _IDE_BACKGROUND = ('efunc', 'Omega_cdm', 'Omega_b', 'Omega_de')

    def __init__(self, cosmo=None, z=1., ide_model='IDEModel1', ide_ic='growing', ide_z_ini=50., ide_n_grid=2000):
        if cosmo is None:
            raise ValueError(f'{type(self).__name__} needs an ISiTIDE cosmology (cosmo=...)')
        self.cosmo = cosmo

    def __post_init__(self, cosmo=None, z=1., ide_model='IDEModel1', ide_ic='growing', ide_z_ini=50., ide_n_grid=2000):
        from fkptjax.ide_isitide import SUPPORTED_MODELS, ide_grid
        if ide_model not in SUPPORTED_MODELS:
            raise ValueError(f'ide_model={ide_model!r} is not supported; choose from {SUPPORTED_MODELS}')
        if ide_ic not in ('growing', 'eds'):
            raise ValueError(f"ide_ic must be 'growing' or 'eds', got {ide_ic!r}")
        self.z = float(z)
        self._ide_model, self._ide_ic, self._ide_z_ini = str(ide_model), str(ide_ic), float(ide_z_ini)
        self._ide_N = ide_grid(z_ini=self._ide_z_ini, z_out_min=self.z, n_grid=int(ide_n_grid))
        self._ide_z = 1. / np.exp(self._ide_N) - 1.
        requirements = {f'background.{name}': [{'z': self._ide_z}] for name in self._IDE_BACKGROUND}
        requirements['params.beta'] = None
        requirements['params.Omega_m'] = None
        self.cosmo.add_requirements(requirements)
        self._is_external = False  # IDE MOD (B-048): ide_background is JAX, so gradients are autodiff

    def __call__(self):
        from fkptjax.ide import ide_kernel_coeffs
        from fkptjax.ide_isitide import ide_background
        background = self.cosmo.get_background()
        values = [getattr(background, name)(self._ide_z) for name in self._IDE_BACKGROUND]
        bg = ide_background(self._ide_model, self.cosmo.get('params.beta'), self._ide_N, *values)  # clipped, as the emulated background
        self.ide = ide_kernel_coeffs(self.z, bg, z_ini=self._ide_z_ini, ic=self._ide_ic)
        self.Omega_m = jnp.asarray(self.cosmo['Omega_m'], dtype='f8')

    def tree_flatten(self):
        return list(self.ide) + [self.Omega_m], {'z': self.z, 'ide_model': self._ide_model}

    @classmethod
    def tree_unflatten(cls, aux, children):
        from fkptjax.ide import IDEKernelCoeffs
        obj = object.__new__(cls)
        children = list(children)
        obj.ide = IDEKernelCoeffs(*children[:len(IDEKernelCoeffs._fields)])
        obj.Omega_m = children[len(IDEKernelCoeffs._fields)]
        obj.z = aux['z']
        obj._ide_model = aux['ide_model']
        return obj


class FKPTJAXIDEHybridPTSpectrum2Poles(FKPTJAXIDEPTSpectrum2Poles):
    r"""
    :class:`FKPTJAXIDEPTSpectrum2Poles` with the one-loop tables computed live, in JAX, from emulable inputs
    (the "IDE hybrid" emulation, the IDE counterpart of the MG hybrid in ``tools_MG``).

    The IDE kernels are scale-independent, so the cosmology reaches the loop tables only through the
    linear :math:`P_{cb}` (and its no-wiggle version) and a handful of scalars at the redshift. The hybrid
    therefore emulates those -- the template, and the coefficients (:class:`IDEKernelCoefficients`) --
    and builds the tables at run time with ``fkptjax.kfuncs_to_tables.Kfuncs_to_tables_jax(..., ide=...)``,
    which reproduces the numpy builder of the exact pt to machine precision. Unlike the exact pt it is not
    external: with emulated inputs the whole pt is a JAX function (one compiled likelihood, on GPU).

    The amplitude and the tilt are exact: the template emulator is trained at fixed ``logA`` (``logA_ref``) and
    ``n_s`` (``n_s_ref``), and the pt rescales :math:`P_{cb}` and its no-wiggle version by
    :math:`e^{\Delta \log A} (k h / k_{\rm pivot})^{\Delta n_s}` (the primordial spectrum multiplies every
    transfer function) and :math:`\sigma_8, f\sigma_8` by the square root of the ratio of the top-hat
    integrals of the rescaled and the reference :math:`P_{cb}` on the template's k grid (grid errors cancel),
    from the shared ``logA``, ``n_s`` and ``h`` Parameters at run time. With ``logA_ref=None`` / ``n_s_ref=None``
    (default) that part is not rescaled: the exact template is used as is.

    Parameters
    ----------
    k, template, ells, mu, fkpt_nquad_steps, fkpt_nq, fkpt_nr, loops, bispectrum_nk :
        As for :class:`FKPTJAXIDEPTSpectrum2Poles`.
    coefficients : IDEKernelCoefficients
        The IDE coefficients node at the template's redshift (exact or emulated).
    logA : Parameter, optional
        The cosmology's ``logA`` Parameter (shared), read at run time for the amplitude rescaling.
    logA_ref : float, optional
        ``logA`` at which the template emulator was trained; ``None`` (exact template): no rescaling.
    n_s, h : Parameter, optional
        The cosmology's ``n_s`` and ``h`` Parameters (shared), read at run time for the tilt rescaling.
    n_s_ref : float, optional
        ``n_s`` at which the template emulator was trained; ``None`` (exact template): no rescaling.
    k_pivot : float, default=0.05
        Pivot scale of the primordial spectrum, in 1/Mpc.
    """
    def __init__(self, k=None, template=None, coefficients=None, logA=None, logA_ref=None, n_s=None, h=None,
                 n_s_ref=None, k_pivot=0.05, ells=(0, 2, 4), mu=6,
                 fkpt_nquad_steps=300, fkpt_nq=10, fkpt_nr=10, loops=True, bispectrum_nk=1600, ide_kernels='full', **kwargs):
        if k is None:
            k = np.linspace(0.01, 0.2, 101)
        self.k = np.asarray(k, dtype='f8')
        self.ells = tuple(ells)
        if template is None:
            template = DirectSpectrum2Template()
        self.template = template
        if hasattr(self.template, 'update'):   # an emulated template is already configured
            self.template.update(with_now='peakaverage')
        if coefficients is None:
            raise ValueError(f'{type(self).__name__} needs an IDEKernelCoefficients node (coefficients=...)')
        self.coefficients = coefficients
        if logA_ref is not None and logA is None:
            raise ValueError('logA_ref is given: pass the logA Parameter (logA=...) to rescale the amplitude')
        if logA is not None:
            self.logA = logA
        if n_s_ref is not None and (n_s is None or h is None):
            raise ValueError('n_s_ref is given: pass the n_s and h Parameters (n_s=..., h=...) to rescale the tilt')
        if n_s is not None:
            self.n_s = n_s
        if h is not None:
            self.h = h

    def __post_init__(self, k=None, template=None, coefficients=None, logA=None, logA_ref=None, n_s=None, h=None,
                      n_s_ref=None, k_pivot=0.05, ells=(0, 2, 4), mu=6,
                      fkpt_nquad_steps=300, fkpt_nq=10, fkpt_nr=10, loops=True, bispectrum_nk=1600, ide_kernels='full', **kwargs):
        _import_folps()
        self._ide_kernels = _check_ide_kernels(ide_kernels)
        self._loops = bool(loops)
        self._bispectrum_nk = int(bispectrum_nk)
        self._logA_ref = None if logA_ref is None else float(logA_ref)
        self._n_s_ref = None if n_s_ref is None else float(n_s_ref)
        self._k_pivot = float(k_pivot)
        self._to_poles = ProjectToPoles(mu=mu, ells=self.ells)
        self._fkpt_kmin = float(min(1e-3, float(np.min(self.k))))
        self._fkpt_kmax = float(max(1.0, float(np.max(self.k))))
        self._fkpt_Nk_kernel = int(min(len(self.k), 120))
        self._fkpt_nquad_steps = int(fkpt_nquad_steps)
        self._fkpt_NQ = int(fkpt_nq)
        self._fkpt_NR = int(fkpt_nr)
        # attributes the inherited methods read
        self._ide_model = getattr(self.coefficients, '_ide_model', 'IDEModel1')
        self._model, self._mg_variant = 'IDE', self._ide_model
        self._beyond_eds, self._fkpt_approximation = True, True
        self._is_external = False
        # The template's k grid is only known once the template has been CALLED: an emulated template gets its
        # state (k included) in its __call__, which runs after this __post_init__ when a graph is rebuilt (run_fit).
        # So the k-dependent setup is done at the first __call__ (k is static, concrete, even under a jax trace).
        self._template_k = None

    def _setup_template_k(self, k):
        from fkptjax.kfuncs_to_tables import build_jax_static_ctx
        k = np.asarray(k, dtype='f8')
        if self._template_k is not None and self._template_k.shape == k.shape and np.allclose(self._template_k, k):
            return
        self._template_k = k
        self._lnk_template = np.log(k)
        self._lnk_linear = np.linspace(self._lnk_template[0], self._lnk_template[-1], self._bispectrum_nk)
        # sigma8 integrand weights on the template grid: W(kR)^2 k^3 / (2 pi^2) dln k, R = 8 Mpc/h (trapezoid in ln k)
        x = 8. * k
        window = 3. * (np.sin(x) - x * np.cos(x)) / x**3
        self._sigma8_weights = window**2 * k**3 / (2. * np.pi**2) * np.gradient(self._lnk_template)
        # cosmology-independent pieces of the jax loop (kernel grid, calculator, BAO p-grid): built once per grid
        self._static_ctx = (build_jax_static_ctx(k, kmin=self._fkpt_kmin, kmax=self._fkpt_kmax,
                                                 Nk_kernel=self._fkpt_Nk_kernel, nquadSteps=self._fkpt_nquad_steps,
                                                 NQ=self._fkpt_NQ, NR=self._fkpt_NR)
                            if self._loops else None)

    def __call__(self):
        from fkptjax.kfuncs_to_tables import Kfuncs_to_tables_jax
        from fkptjax.pipelines import make_table_state

        template, ide = self.template, self.coefficients.ide
        z = self.coefficients.z
        self._setup_template_k(template.k)
        if self._logA_ref is None:
            scale = 1.
        else:
            scale = jnp.exp(self.logA.value - self._logA_ref)
        sigma8_scale = jnp.sqrt(scale)
        if self._n_s_ref is None:
            tilt = 1.
        else:   # P(k) of the template at n_s_ref, tilted to n_s: (k h / k_pivot)^(n_s - n_s_ref) on k in h/Mpc
            tilt = (jnp.asarray(self._template_k) * self.h.value / self._k_pivot) ** (self.n_s.value - self._n_s_ref)
            weights = jnp.asarray(self._sigma8_weights)
            sigma8_scale = sigma8_scale * jnp.sqrt(jnp.sum(weights * template.pk_dd * tilt) / jnp.sum(weights * template.pk_dd))
        pk, pknow = template.pk_dd * scale * tilt, template.pknow_dd * scale * tilt
        jac, kap, muap = template.ap_k_mu(self.k[:, None], self._to_poles.mu)

        self.ide = ide
        self._kernel_constants = ide
        # linear P_cb for the tree-level bispectrum, cubic in ln k on bispectrum_nk log points (see the parent)
        lnkf = jnp.asarray(self._lnk_linear)
        self._linear = (jnp.exp(lnkf),
                        interpax.interp1d(lnkf, jnp.asarray(self._lnk_template), pk, method='cubic'),
                        interpax.interp1d(lnkf, jnp.asarray(self._lnk_template), pknow, method='cubic'))
        if self._loops:
            kernel_ide = _ide_kernel_coefficients(ide, self._ide_kernels)
            table_w, table_now, _ = Kfuncs_to_tables_jax(
                k=jnp.asarray(self._template_k), pk=pk, pk_now=pknow, z=z, Om=self.coefficients.Omega_m,
                kmin=self._fkpt_kmin, kmax=self._fkpt_kmax, Nk_kernel=self._fkpt_Nk_kernel,
                nquadSteps=self._fkpt_nquad_steps, NQ=self._fkpt_NQ, NR=self._fkpt_NR,
                ide=kernel_ide, return_kernel_constants=True, static_ctx=self._static_ctx)
            self._table_w = table_w
            self._table_now = table_now
            self._table_state = make_table_state(table_w, table_now, kernel_constants=kernel_ide, ide=ide)
        else:  # bispectrum only: no loop tables
            self._table_w = self._table_now = self._table_state = None

        self.jac = jac
        self.kap = kap
        self.muap = muap
        self.qpar = template.qpar
        self.qper = template.qper
        self.sigma8 = template.sigma8 * sigma8_scale
        self.fsigma8 = template.fsigma8 * sigma8_scale
        self.sigma8_fid = template.sigma8_fid
        self.f0 = self._table_state.f0 if self._loops else ide.fQ  # = ide.fQ
        self.fk = self._table_state.fk if self._loops else None
        self.f = template.f
        self._P, self._xstop = None, None  # MG bispectrum feed: unused for IDE

    @classmethod
    def get_emulator_cls(cls):
        """Not emulated as a whole: its inputs (template, coefficients) are, and the tables are live."""
        raise NotImplementedError(f'{cls.__name__} is the IDE hybrid: emulate its template and coefficients, not the pt')


class FKPTJAXTracerSpectrum2Poles(FOLPSTracerSpectrum2Poles):
    r"""
    :class:`FOLPSTracerSpectrum2Poles` with :class:`FKPTJAXPTSpectrum2Poles` as the default
    ``pt`` dependency (FKPT kernels instead of FOLPS), keeping FOLPS's bias parametrization and
    ``prior_basis`` options unchanged. Equivalent to
    ``FOLPSTracerSpectrum2Poles(pt=FKPTJAXPTSpectrum2Poles(**kwargs), ...)``; ``**kwargs`` not
    consumed by this class's own signature (e.g. ``model``, ``mg_variant``, ``beyond_eds``) are
    forwarded to :class:`FKPTJAXPTSpectrum2Poles` when ``pt`` is not given explicitly.
    """

    def __init__(self, k=None, pt=None, ells=(0, 2, 4), template=None, prior_basis='physical_aap',
                 fsat=None, sigv=None, rvir=None, nbar=1e-4, mu=6, damping='lor', damping_method=None,
                 use_GTNS=None, tracers=None, params=None, **kwargs):
        if pt is None:
            pt = FKPTJAXPTSpectrum2Poles(**kwargs)
            kwargs = {}
        super().__init__(k=k, pt=pt, ells=ells, template=template, prior_basis=prior_basis,
                         fsat=fsat, sigv=sigv, nbar=nbar, mu=mu, damping=damping, damping_method=damping_method,
                         use_GTNS=use_GTNS, tracers=tracers, params=params, **kwargs)

    def __post_init__(self, *args, damping_method=None, **kwargs):
        # build() replays the subclass's original arguments, not the arguments
        # forwarded by __init__. Keep its FKPT default in both lifecycle methods.
        super().__post_init__(*args, damping_method=damping_method, **kwargs)


class FKPTJAXTracerSpectrum3Poles(FOLPSTracerSpectrum3Poles):
    r"""
    :class:`FOLPSTracerSpectrum3Poles` with :class:`FKPTJAXPTSpectrum2Poles` as the default
    ``pt`` dependency, keeping FOLPS's bias parametrization and ``prior_basis`` options
    unchanged. ``**kwargs`` not consumed by this class's own signature are forwarded to
    :class:`FKPTJAXPTSpectrum2Poles` when ``pt`` is not given explicitly.
    """

    def __init__(self, k=None, pt=None, ells=((0, 0, 0), (2, 0, 2)), template=None,
                 prior_basis='physical_aap', tracers=None, params=None, **kwargs):
        if pt is None:
            pt = FKPTJAXPTSpectrum2Poles(**kwargs)
            kwargs = {}
        super().__init__(k=k, pt=pt, ells=ells, template=template, prior_basis=prior_basis,
                         tracers=tracers, params=params, **kwargs)


# Input vector convention of the jaxeffort multipole networks: matches both
# JAXEffortPTSpectrum2Poles.__call__'s theta and the rows of the networks' in_MinMax.
_JAXEFFORT_THETA_NAMES = ('z', 'logA', 'n_s', 'H0', 'omega_b', 'omega_cdm', 'm_ncdm_tot', 'w0_fld', 'wa_fld')


def _jaxeffort_training_ranges(model='velocileptors_rept_mnuw0wacdm', basis='cosmo'):
    """Return the jaxeffort networks' training ranges (their ``in_MinMax`` input
    normalization), intersected across multipoles, as ``{parameter name: (low, high)}``.

    Outside these ranges the MLPs would silently extrapolate;
    :meth:`JAXEffortPTSpectrum2Poles.__call__` masks its tables to NaN instead.

    *basis*: ``'cosmo'`` for desilike cosmological parameter names (``'H0'`` → ``'h'``,
    scaled by 1/100; ``'m_ncdm_tot'`` → ``'m_ncdm'``; the ``'z'`` coordinate is dropped),
    ``'emulator'`` for the networks' native input names (:data:`_JAXEFFORT_THETA_NAMES`,
    including ``'z'``).
    """
    if basis not in ('cosmo', 'emulator'):
        raise ValueError(f"basis must be 'cosmo' or 'emulator', got {basis!r}")
    import jaxeffort
    training_ranges = {}
    for emulator in jaxeffort.trained_emulators.get(model, {}).values():
        if emulator is None:
            continue
        in_minmax = np.asarray(emulator.P11.in_MinMax)
        if len(in_minmax) != len(_JAXEFFORT_THETA_NAMES):
            raise ValueError(f'jaxeffort model {model!r}: {len(in_minmax)} network inputs, expected {_JAXEFFORT_THETA_NAMES}')
        for name, (low, high) in zip(_JAXEFFORT_THETA_NAMES, in_minmax):
            previous_low, previous_high = training_ranges.get(name, (-np.inf, np.inf))
            training_ranges[name] = (max(float(low), previous_low), min(float(high), previous_high))
    if basis == 'emulator':
        return training_ranges
    training_ranges.pop('z', None)
    if 'H0' in training_ranges:
        low, high = training_ranges.pop('H0')
        training_ranges['h'] = (low / 100., high / 100.)
    if 'm_ncdm_tot' in training_ranges:
        training_ranges['m_ncdm'] = training_ranges.pop('m_ncdm_tot')
    return training_ranges


def _jaxeffort_truncate_priors(params, model='velocileptors_rept_mnuw0wacdm'):
    """Intersect each parameter's prior in *params* (in place) with the jaxeffort training
    ranges: outside them :class:`JAXEffortPTSpectrum2Poles` violates its training-range
    constraint (a hard wall for a sampler) — an effective prior truncation regardless; making it
    explicit keeps prior draws (e.g. the initial particles of nested / SMC samplers) inside, and
    gives a profiler the box as its bounds."""
    from ...parameter import truncate_priors as truncate_priors_to_ranges
    return truncate_priors_to_ranges(params, _jaxeffort_training_ranges(model=model, basis='cosmo'))


class JAXEffortPTSpectrum2Poles(Calculator):
    r"""
    Bias-independent PT component tables from a JAXEffort emulator.

    Evaluates, per multipole, the stacked ``(P11, Ploop, Pct, stochastic)`` component table
    on the emulator k grid -- the cosmology-dependent, bias-independent part of the JAXEffort
    prediction.  :class:`JAXEffortTracerSpectrum2Poles` contracts this table with the
    emulator's ``bias_combination`` coefficient vector, exactly reproducing the monolithic
    ``MultipoleEmulators.get_Pl``.

    Cosmological parameters are supplied via a :class:`~desilike.theories.primordial_cosmology.PrimordialCosmology`
    dependency (``cosmo``), accessed as ``cosmo['h']``, ``cosmo['omega_cdm']``, etc.

    Parameters
    ----------
    cosmo : PrimordialCosmology or None, default=None
        Cosmology calculator.  When ``None`` a default :class:`~desilike.theories.primordial_cosmology.ACECosmology`
        with ``engine='ace'`` (packaged jaxace / jaxmapse emulators) is created internally.
    k : array, default=None
        Output wavenumbers [h/Mpc], inherited by the tracer calculator.
        Defaults to ``np.linspace(0.01, 0.2, 101)``.
    ells : tuple of int, default=(0, 2, 4)
        Multipole orders.
    z : float, default=0.5
        Effective redshift.
    model : str, default='velocileptors_rept_mnuw0wacdm'
        JAXEffort trained-emulator key.
    with_amplitude : bool, default=False
        Register ``fourier.sigma8_z`` and expose the amplitude ratio
        ``A = sigma8_z / sigma8_z_fid`` (set by :class:`JAXEffortTracerSpectrum2Poles`
        for the physical bias basis).

    Attributes set by ``__call__``
    --------------------------------
    table : jnp.ndarray, shape (n_ells, n_k_emulator, n_components)
        Stacked PT component tables.
    f, qpar, qper, A : floats
        Growth rate, AP distortion ratios, amplitude ratio (1 when ``with_amplitude=False``).

    Reference
    ---------
    https://github.com/CosmologicalEmulators/jaxeffort
    """
    @classmethod
    def install(cls, installer):
        installer.pip('git+https://github.com/CosmologicalEmulators/jaxeffort')

    @classmethod
    def propose_params(cls, tracers=None):
        """Return a proposed (empty) :class:`~desilike.parameter.VariableCollection`: this
        calculator owns no parameters; cosmological parameters come from the ``cosmo`` dependency."""
        return propose_params_multitracer([], tracers)

    @classmethod
    def training_ranges(cls, model='velocileptors_rept_mnuw0wacdm', basis='cosmo'):
        """Return the jaxeffort networks' training ranges as ``{parameter name: (low, high)}``:
        ``basis='cosmo'`` for desilike cosmological parameter names, ``'emulator'`` for the
        networks' native input names; see :func:`_jaxeffort_training_ranges`."""
        return _jaxeffort_training_ranges(model=model, basis=basis)

    @classmethod
    def truncate_priors(cls, params, model='velocileptors_rept_mnuw0wacdm'):
        """Intersect each parameter's prior in *params* (in place) with the jaxeffort training
        ranges, and return *params*; see :func:`_jaxeffort_truncate_priors`."""
        return _jaxeffort_truncate_priors(params, model=model)

    def __init__(self, z=0.5, k=None, ells=(0, 2, 4), tracers=None, cosmo=None, fiducial='DESI',
                 model='velocileptors_rept_mnuw0wacdm', with_amplitude=False, params=None, **kwargs):
        vc = type(self).propose_params(tracers=tracers)
        if params is not None:
            vc = vc + VariableCollection(params)
        assign_params(self, vc, tracers)
        if k is None:
            k = np.linspace(0.01, 0.2, 101)
        self.k = np.asarray(k, dtype='f8')
        if ells is None:
            ells = (0, 2, 4)
        self.ells = tuple(ells)
        self.z = float(z)
        if cosmo is None:
            cosmo = ACECosmology(engine='ace', fiducial=fiducial)
        self.cosmo = cosmo  # Calculator dep; _trace_graph discovers it from __dict__
        # out-of-training-range violation, read by the Posterior (hard or soft wall)
        self.training_range = _training_constraint('jaxeffort', tracers, 'spectrum2')

    def __post_init__(self, z=0.5, k=None, ells=(0, 2, 4), tracers=None, cosmo=None, fiducial='DESI',
                      model='velocileptors_rept_mnuw0wacdm', with_amplitude=False, params=None, **kwargs):
        self._model = str(model)
        self._with_amplitude = bool(with_amplitude)
        requirements = {
            'background.efunc':                        [{'z': self.z}],
            'background.comoving_transverse_distance': [{'z': self.z}],
            'background.growth_factor':                [{'z': self.z}],
            'background.growth_rate':                  [{'z': self.z}],
            **{f'params.{name}': None for name in _JAXEFFORT_THETA_NAMES[1:]},
        }
        if self._with_amplitude:
            # Amplitude ratio for the physical (sigma8-normalized) bias basis.
            requirements['fourier.sigma8_z'] = [{'of': 'delta_cb', 'z': self.z}]
        self.cosmo.add_requirements(requirements)
        import jaxeffort
        self._emulators = [jaxeffort.trained_emulators[self._model][str(ell)] for ell in self.ells]
        self._kgrid = np.asarray(self._emulators[0].P11.k_grid)
        # Out-of-training-range guard data: the networks' input box (rows follow _JAXEFFORT_THETA_NAMES),
        # intersected across multipoles; __call__ masks the tables to NaN outside it.
        in_minmaxs = [np.asarray(emulator.P11.in_MinMax) for emulator in self._emulators]
        for in_minmax in in_minmaxs:
            if len(in_minmax) != len(_JAXEFFORT_THETA_NAMES):
                raise ValueError(f'jaxeffort model {self._model!r}: {len(in_minmax)} network inputs, expected {_JAXEFFORT_THETA_NAMES}')
        self._in_minmax = np.stack([np.max([in_minmax[:, 0] for in_minmax in in_minmaxs], axis=0),
                                    np.min([in_minmax[:, 1] for in_minmax in in_minmaxs], axis=0)], axis=-1)
        z_low, z_high = self._in_minmax[0]
        if not z_low <= self.z <= z_high:
            warnings.warn(f'z = {self.z} is outside the jaxeffort emulator training range ({z_low}, {z_high}): '
                          'every point violates its training-range constraint')
        _warn_prior_beyond_ranges(self.cosmo, type(self).training_ranges(model=self._model), 'jaxeffort emulator')
        # Fiducial distances for AP (fixed); same distance formulas as in __call__
        fiducial = _get_fiducial(fiducial, calculator=self.cosmo)
        ba = fiducial.get_background()
        self._DH_fid = float(constants.c / 1e3 / (100. * ba.efunc(self.z)))
        self._DM_fid = float(ba.comoving_transverse_distance(self.z))
        self._f_fid = ba.growth_rate(self.z)
        if self._with_amplitude:
            self._sigma8_z_fid = float(fiducial.get_fourier().sigma8_z(of='delta_cb', z=self.z))

    def __call__(self):
        # Read cosmological parameters from the cosmology dep (network input convention:
        # see _JAXEFFORT_THETA_NAMES).
        ba = self.cosmo.get_background()
        theta = jnp.array([self.z] + [self.cosmo[name] for name in _JAXEFFORT_THETA_NAMES[1:]])
        # Out-of-training-range guard: the MLPs extrapolate silently outside their training box,
        # so they are evaluated at the clipped inputs, and the distance outside the box (in units
        # of its width) is the `jaxeffort_range_spectrum2` Constraint -- a hard (-inf) or soft wall
        # in the Posterior, like ACECosmology's and the comet calculators' guards.
        low, high = self._in_minmax[:, 0], self._in_minmax[:, 1]
        self.training_range.value = jnp.sum((jnp.maximum(low - theta, 0.) + jnp.maximum(theta - high, 0.)) / (high - low))
        theta = jnp.clip(theta, low, high)
        D = ba.growth_factor(self.z)
        self.f = ba.growth_rate(self.z)
        # Alcock-Paczynski distortion (qpar = D_H / D_H_fid, qper = D_M / D_M_fid).
        DH = constants.c / 1e3 / (100. * ba.efunc(self.z))
        DM = ba.comoving_transverse_distance(self.z)
        self.qpar = DH / self._DH_fid
        self.qper = DM / self._DM_fid
        # Amplitude ratio for the physical bias basis: sigma8_z / sigma8_z_fid.
        self.A = (self.cosmo.get_fourier().sigma8_z(of='delta_cb', z=self.z) / self._sigma8_z_fid
                  if self._with_amplitude else jnp.asarray(1.))
        # Per-multipole stacked component tables (P11, Ploop, Pct, stochastic) on the emulator
        # k grid, shape (n_ells, n_k_emulator, n_components); the tracer calculator contracts the
        # last axis with bias_combination(biases), reproducing MultipoleEmulators.get_Pl exactly.
        table = jnp.stack([jnp.hstack(emu.get_multipole_components(theta, D) + (emu.stoch_model(emu.P11.k_grid),))
                           for emu in self._emulators])
        self.table = table
        return self.table

    def tree_flatten(self):
        children = [self.table, self.f, self.qpar, self.qper, self.A]
        aux = {'z': self.z, 'k': self.k, 'ells': self.ells}
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.table, obj.f, obj.qpar, obj.qper, obj.A = children
        obj.z = aux['z']
        obj.k = aux['k']
        obj.ells = aux['ells']
        return obj


class JAXEffortTracerSpectrum2Poles(Calculator):
    r"""
    Tracer power-spectrum multipoles from a JAXEffort emulator.

    Combines the bias-independent component tables of a :class:`JAXEffortPTSpectrum2Poles`
    dependency (``pt``) with the emulator's ``bias_combination`` coefficient vector, then
    applies the Alcock-Paczynski distortion and projects onto multipoles.

    Parameters
    ----------
    pt : JAXEffortPTSpectrum2Poles, default=None
        PT calculator.  When ``None`` a default one is created; ``z``, ``k``, ``ells``,
        ``cosmo``, ``fiducial`` and ``model`` are forwarded to it.
    cosmo : PrimordialCosmology or None, default=None
        Cosmology calculator, forwarded to ``pt``.  When ``None`` the PT creates a default
        :class:`~desilike.theories.primordial_cosmology.ACECosmology` with ``engine='ace'``.
    k : array, default=None
        Output wavenumbers [h/Mpc].  Defaults to ``np.linspace(0.01, 0.2, 101)``.
    ells : tuple of int, default=(0, 2, 4)
        Multipole orders.
    z : float, default=0.5
        Effective redshift.
    mu : int, default=8
        Number of Gauss-Legendre mu-bins in [0, 1].
    model : str, default='velocileptors_rept_mnuw0wacdm'
        JAXEffort trained-emulator key.
    prior_basis : str, default='standard'
        ``'physical'``: sigma8-normalized bias, Lagrangian but ``b2`` Eulerian (same as :class:`REPTVelocileptorsTracerSpectrum2Poles`);
        parameters ``b1, b2, bs, ...`` with physical priors, normalized by the amplitude ratio
        ``A = sigma8_z / sigma8_z_fid`` from the PT.
        ``'standard'``: standard velocileptors REPT basis.
    fsat, sigv, nbar : floats
        Physical-basis stochastic settings; forwarded to :func:`_velocileptors_physical_to_standard`.

    Reference
    ---------
    https://github.com/CosmologicalEmulators/jaxeffort
    """
    @classmethod
    def install(cls, installer):
        installer.pip('git+https://github.com/CosmologicalEmulators/jaxeffort')

    @classmethod
    def propose_params(cls, tracers=None, prior_basis='standard'):
        """Return a proposed :class:`~desilike.parameter.VariableCollection` for the bias parameters
        (the velocileptors defaults, shared with :class:`REPTVelocileptorsTracerSpectrum2Poles`).

        Cosmological parameters come from the ``pt`` dependency's cosmology calculator
        and are not included here.

        Parameters
        ----------
        tracers : str or None, default=None
        prior_basis : str, default='standard'

        Returns
        -------
        VariableCollection
        """
        return propose_params_multitracer(_velocileptors_default_params(prior_basis), tracers)

    @classmethod
    def training_ranges(cls, model='velocileptors_rept_mnuw0wacdm', basis='cosmo'):
        """Return the jaxeffort networks' training ranges as ``{parameter name: (low, high)}``:
        ``basis='cosmo'`` for desilike cosmological parameter names, ``'emulator'`` for the
        networks' native input names; see :func:`_jaxeffort_training_ranges`."""
        return _jaxeffort_training_ranges(model=model, basis=basis)

    @classmethod
    def truncate_priors(cls, params, model='velocileptors_rept_mnuw0wacdm'):
        """Intersect each parameter's prior in *params* (in place) with the jaxeffort training
        ranges, and return *params*; see :func:`_jaxeffort_truncate_priors`."""
        return _jaxeffort_truncate_priors(params, model=model)

    def __init__(self, k=None, ells=None, z=None, pt=None, cosmo=None, prior_basis='standard', model='velocileptors_rept_mnuw0wacdm', tracers=None, params=None, fiducial='DESI', **kwargs):
        self._prior_basis = str(prior_basis)
        self._model = str(model)
        # ── PT dep (owns the cosmology dep and the bias-independent component tables) ──
        if pt is None:
            pt = JAXEffortPTSpectrum2Poles(tracers=tracers, model=model)
        self.pt = pt
        # z and cosmo only when given, so that omitted values fall through to the PT's own
        # defaults (z=0.5, ACECosmology(engine='ace')) instead of being clobbered by None.
        pt_kwargs = {name: value for name, value in dict(z=z, cosmo=cosmo).items() if value is not None}
        self.pt.update(**pt_kwargs, k=k, ells=ells, tracers=tracers, fiducial=fiducial, model=model,
                       with_amplitude='physical' in self._prior_basis)
        # ── velocileptors bias ──
        vc = type(self).propose_params(tracers=tracers, prior_basis=prior_basis)
        if params is not None:
            vc = vc + VariableCollection(params)
        assign_params(self, vc, tracers)

    def __post_init__(self, k=None, ells=None, z=None, pt=None, cosmo=None, mu=8, prior_basis='standard',
                      fsat=None, sigv=None, rvir=None, nbar=1e-4,
                      model='velocileptors_rept_mnuw0wacdm', fiducial='DESI', **kwargs):
        self.k = self.pt.k
        self.ells = self.pt.ells
        self.z = self.pt.z
        settings = get_physical_stochastic_settings()
        self._fsat = float(fsat) if fsat is not None else settings['fsat']
        self._sigv = float(sigv) if sigv is not None else settings['sigv']
        self._nbar = float(nbar)
        self._to_poles = ProjectToPoles(mu=mu, ells=self.ells)
        from scipy import special
        # Legendre coefficients (highest power first, for jnp.polyval) per multipole.
        self._legendre_coeffs = [np.asarray(special.legendre(ell).c) for ell in self.ells]
        import jaxeffort
        # Static per-multipole bias-combination callables and emulator k grid (cosmology-independent).
        self._bias_combinations = [jaxeffort.trained_emulators[self._model][str(ell)].bias_combination for ell in self.ells]
        self._kgrid = np.asarray(jaxeffort.trained_emulators[self._model][str(self.ells[0])].P11.k_grid)

    def __call__(self):
        f = self.pt.f
        qpar, qper = self.pt.qpar, self.pt.qper
        A_AP = 1. / (qper**2 * qpar)

        if self._prior_basis in ['physical', 'physical_aap']:
            biases = _velocileptors_physical_to_standard(
                self.b1.value, self.b2.value, self.bs.value, self.b3.value,
                self.alpha0.value, self.alpha2.value, self.alpha4.value, self.alpha6.value,
                self.sn0.value, self.sn2.value, self.sn4.value,
                f, self._fsat, self._sigv, self._nbar, A=self.pt.A,
                A_AP=A_AP if 'aap' in self._prior_basis else 1., rept='rept' in self._model)
        else:
            b1, b2 = self.b1.value, self.b2.value
            bs, b3 = self.bs.value, self.b3.value
            a0, a2, a4, a6 = self.alpha0.value, self.alpha2.value, self.alpha4.value, self.alpha6.value
            sn0, sn2, sn4 = self.sn0.value, self.sn2.value, self.sn4.value
            if 'rept' in self._model:  # velocileptors REPT co-evolution of bs / b3
                bs, b3 = bs - (2. / 7.) * (b1 - 1.), 3. * b3 + (b1 - 1.)
            biases = jnp.array([b1, b2, bs, b3, a0, a2, a4, a6, sn0, sn2, sn4])

        # Contract each multipole's component table with its bias coefficient vector:
        # exactly MultipoleEmulators.get_Pl's stacked_array @ bias_combination(biases).
        poles = [table @ bias_combination(biases)
                 for table, bias_combination in zip(self.pt.table, self._bias_combinations)]  # each on self._kgrid

        jac, kap, muap = _ap_k_mu(self.k[:, None], self._to_poles.mu, qpar, qper)  # (n_k, n_mu)
        pkmu = jnp.zeros_like(kap)
        for leg_coeffs, pole in zip(self._legendre_coeffs, poles):
            pole_at_kap = interpax.interp1d(kap.ravel(), self._kgrid, pole, method='cubic', extrap=True).reshape(kap.shape)
            pkmu = pkmu + pole_at_kap * jnp.polyval(leg_coeffs, muap)
        pkmu = jac * pkmu
        self.poles = self._to_poles(pkmu)
        return self.poles

    def tree_flatten(self):
        return [self.poles], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.poles = children[0]
        return obj


def _training_constraint(emulator, tracers, stat):
    """The ``<emulator>_range_<stat>`` Constraint, in the tracer namespace (one per tracer and statistic):
    an emulator-backed theory's distance outside its training box, in units of the box width."""
    if isinstance(tracers, str):
        namespace = tracers
    elif tracers:
        namespace = tracers[0] if len(set(tracers)) == 1 else 'x'.join(tracers)
    else:
        namespace = None
    return Constraint(f'{emulator}_range_{stat}', namespace=namespace, scale=0.01,
                      description=f'distance outside the {emulator} training box ({stat}), in units of the box width')


def _comet_training_constraints(tracers, stat, model='VDG_infty'):
    """The COMET calculators' ``training_range`` constraints, ``{comet input: Constraint}``.

    One per ranged cosmological input, ``comet_range_<parameter>`` (``comet_range_omega_cdm``, ``comet_range_m_ncdm``, ...): the
    input's distance outside its training range, in units of the range width. It depends on the cosmology only, so it carries no
    namespace: the graph unifies the copies of every COMET calculator (tracer, statistic) into one constraint, applied once.
    Plus ``'derived'``, ``<tracer>.comet_range_derived_<stat>``: 1 when comet flags its derived GP inputs (``s12``, ``f``) out of
    range, which it records only as in or out.
    The Posterior can then treat each input apart, e.g. a soft wall on the neutrino mass alone (:func:`~desilike.context.override`)."""
    to_cosmo = dict(_CONVERSION_COMET, Mnu='m_ncdm')
    comet_names = [name for name in _comet_training_ranges(model=model, basis='emulator') if name in to_cosmo]
    constraints = training_range_constraints('comet', [to_cosmo[name] for name in comet_names])
    constraints = {name: constraints[to_cosmo[name]] for name in comet_names}
    constraints['derived'] = _training_constraint('comet', tracers, f'derived_{stat}')
    return constraints


def _comet_range_violation(md, constraints, params, xp=jnp):
    """Set the COMET calculators' ``training_range`` constraints (:func:`_comet_training_constraints`) from comet's inputs
    *params*, and return their sum, the distance outside comet's training domain (0 inside).

    By default PTEmu clips its GP inputs, so the outputs stay finite (the prediction at the nearest edge); with the COMET
    calculators' ``clip=False`` it extrapolates instead, the constraints reporting the same distances. comet flags the derived
    GP inputs (``s12``, ``f``) out of range in ``PTEmu._range_nan_factor`` (NaN when out, ``None`` on the numpy path)."""
    for name, constraint in constraints.items():
        if name != 'derived':
            constraint.value = range_distance(params[name], md.params_ranges[name], xp=xp)
    constraints['derived'].value = xp.zeros(()) if md._range_nan_factor is None else xp.where(xp.isfinite(md._range_nan_factor), 0., 1.)
    return sum(constraint.value for constraint in constraints.values())


def _warn_prior_beyond_ranges(cosmo, ranges, emulator_label):
    """Warn when a varied cosmological parameter's prior extends beyond *ranges*
    (``{desilike parameter name: (low, high)}`` training ranges): such samples violate the
    calculator's training-range constraint (for a sampler, an effective prior truncation)."""
    params = get_params(cosmo)
    for basename, (low, high) in ranges.items():
        param = params.get(basename, None)
        if param is None or param.fixed:
            continue
        prior_limits = getattr(param.prior, 'limits', None)
        if prior_limits is not None and (prior_limits[0] < low or prior_limits[1] > high):
            warnings.warn(f'parameter {basename!r} prior range {tuple(prior_limits)} extends beyond the {emulator_label} '
                          f'training range ({low}, {high}): samples outside violate its training-range constraint '
                          '(for a sampler, an effective prior truncation)')


def _comet_ranges_to_cosmo(params_ranges):
    """Convert comet-space training ranges (``PTEmu.params_ranges``) to desilike
    cosmological-parameter ranges: ``wc`` → ``omega_cdm``, ``Mnu`` → ``m_ncdm``, comet ``As``
    (1e-9 units) reported both as ``A_s`` (SI) and ``logA``; the derived GP coordinates
    (``s12``, ``f``) have no free cosmological parameter and are dropped."""
    # _CONVERSION_COMET maps comet name → desilike cosmo param name.
    # 'Mnu' → 'm_ncdm_tot' but the free parameter in CosmoprimoCosmology is 'm_ncdm'.
    _comet_to_desilike = dict(_CONVERSION_COMET, Mnu='m_ncdm')
    limits = {}
    for comet_name, (low, high) in params_ranges.items():
        desilike_name = _comet_to_desilike.get(comet_name)
        if desilike_name is None:
            continue
        if comet_name == 'As':
            # comet As is in 1e-9 units; desilike A_s is in SI (×1e-9)
            limits[desilike_name] = (low * 1e-9, high * 1e-9)
            limits['logA'] = (np.log(low * 10.), np.log(high * 10.))
        else:
            limits[desilike_name] = (float(low), float(high))
    return limits


def _comet_warn_prior_ranges(cosmo, params_ranges):
    """Warn when a varied cosmological parameter's prior extends beyond the comet emulator
    training range: such samples violate its training-range constraint (see :func:`_warn_prior_beyond_ranges`)."""
    _warn_prior_beyond_ranges(cosmo, _comet_ranges_to_cosmo(params_ranges), 'comet emulator')


def _comet_training_ranges(model='VDG_infty', basis='cosmo'):
    """Return the comet emulator's training ranges (``PTEmu.params_ranges``) as
    ``{parameter name: (low, high)}``.

    These are the ranges enforced by the COMET calculators' out-of-range guard (see
    :func:`_comet_range_violation`): a parameter outside them violates the calculators'
    ``training_range`` constraints.

    *basis*: ``'cosmo'`` for desilike cosmological parameter names (``'wc'`` →
    ``'omega_cdm'``, ``'Mnu'`` → ``'m_ncdm'``, comet ``'As'`` (1e-9 units) reported both as
    ``'A_s'`` (SI) and ``'logA'``; the derived GP coordinates ``s12``, ``f`` are dropped),
    ``'emulator'`` for native comet parameter names and units, including the derived GP
    coordinates.
    """
    if basis not in ('cosmo', 'emulator'):
        raise ValueError(f"basis must be 'cosmo' or 'emulator', got {basis!r}")
    params_ranges = {name: (float(low), float(high)) for name, (low, high) in _load_comet_model(model).params_ranges.items()}
    if basis == 'emulator':
        return params_ranges
    return _comet_ranges_to_cosmo(params_ranges)


def _comet_truncate_priors(params, model='VDG_infty'):
    """Intersect each parameter's prior in *params* (in place) with the comet training
    ranges: outside them the COMET calculators violate their training-range constraint (a hard
    wall for a sampler) — an effective prior truncation regardless; making it explicit keeps prior
    draws (e.g. the initial particles of nested / SMC samplers) inside, and gives a profiler the
    box as its bounds."""
    from ...parameter import truncate_priors as truncate_priors_to_ranges
    return truncate_priors_to_ranges(params, _comet_training_ranges(model=model, basis='cosmo'))


_CONVERSION_COMET = {'wc': 'omega_cdm', 'wb': 'omega_b', 'h': 'h', 'ns': 'n_s', 'As': 'A_s', 'Mnu': 'm_ncdm_tot',
                     'w0': 'w0_fld', 'wa': 'wa_fld', 'Ok': 'Omega_k'}


def _load_comet_model(model, use_mpc=False, clip=True):
    """Return a fresh PTEmu instance for *model*.

    Each call creates a new instance with independent mutable state (params,
    Pk_lin, Pk_ratios, …) so that separate PT nodes never share state.
    The expensive read-only data (FITS training tables and pickle GP objects)
    is cached at the comet-emu file level and shared across instances.
    *clip*: PTEmu clips its inputs to the training ranges (default), or extrapolates
    (``clip=False``); passed only when False, so a comet without the option still loads.
    """
    from comet.PTEmu import PTEmu
    return PTEmu(model=model, use_Mpc=use_mpc, **({} if clip else {'clip': False}))


def _comet_ap_params(cosmo_base, cosmo_fid, z, use_mpc=False, xp=None):
    """Alcock-Paczynski dilation parameters (qpar, qper) relative to a fiducial cosmology.

    When use_mpc=False the fiducial Hz and Dm are converted to Mpc/h units before
    forming the ratios, matching PTEmu's internal convention (PTEmu.py lines 762-764).
    Returns squeezed scalars/arrays; dtype follows *xp* (jnp → JAX arrays, np → numpy).
    """
    if xp is None:
        xp = jnp
    Hz_fid = cosmo_fid.Hz(z)
    Dm_fid = cosmo_fid.comoving_transverse_distance(z)
    h = h_fid = 1.
    if not use_mpc:
        h = cosmo_base.H0 / 100.
        h_fid = cosmo_fid.H0 / 100.
    qpar = xp.squeeze((Hz_fid / h_fid) / (cosmo_base.Hz(z) / h))
    qper = xp.squeeze((cosmo_base.comoving_transverse_distance(z) * h) / (Dm_fid * h_fid))
    return qpar, qper


def _comet_growth_rate(cosmo_base, z, xp=None):
    """Growth rate f(z), squeezed; dtype follows *xp* (jnp → JAX arrays, np → numpy).

    The physical-basis amplitude rescaling A = sigma8(z) / sigma8_ref(z) is computed from comet's
    own emulated linear P(k) (see ``PTEmu.sigmaR_from_pklin``), matching FOLPSD's
    ``A = pt.sigma8 / pt.sigma8_fid``.  The former sqrt(As/As_fid) * D(z)/D_fid(z) is *not* that
    quantity once the transfer-function shape moves, so it is deliberately not offered here.
    """
    if xp is None:
        xp = jnp
    return xp.squeeze(cosmo_base.growth_rate(z))


def _cosmo_to_comet(cosmo):
    comet_cosmo = {}
    for comet_name, name in _CONVERSION_COMET.items():
        comet_cosmo[comet_name] = cosmo[name]
    comet_cosmo['As'] *= 1e9  # comet uses As in units of 1e-9
    return comet_cosmo


def _comet_setup_cosmo(cosmo, fiducial):
    """Create (if needed) the CosmoprimoCosmology dep shared by COMET calculators."""
    if cosmo is None:
        cosmo = CosmoprimoCosmology(engine='eisenstein_hu', fiducial=fiducial)
    return cosmo


def _comet_register_cosmo_requirements(cosmo):
    """Register params.* requirements on the cosmo dep.  Call from __post_init__.

    'params.<name>' is needed for 'A_s'/'m_ncdm_tot' (derived quantities, not raw free
    Parameters of CosmoprimoCosmology) to stay jit-safe — see CosmoprimoCosmology's
    docstring / __getitem__.  No background/fourier requirements: qpar/qper/sigma8 come
    entirely from comet's own JAX-native background/growth code.
    """
    cosmo.add_requirements({f'params.{name}': None for name in _CONVERSION_COMET.values()})


def _comet_params_to_cosmology(params, z, de_model, backend='jax'):
    """Build a JAXCosmology (jax backend) or Cosmology (numpy backend) from a comet-style params dict.

    ``z`` is accepted for API compatibility (callers always pass it) but is
    *not* stored on the returned object — all methods require an explicit ``z``
    argument so that JAX tracing stays correct under jit/grad.
    """
    wnu = params['Mnu'] / 93.14
    h   = params['h']
    Om0 = (params['wc'] + params['wb'] + wnu) / h ** 2
    H0  = 100.0 * h
    if backend == 'numpy':
        from comet.cosmology import Cosmology
        cosmo = Cosmology(Om0=float(Om0), H0=float(H0), Ok0=float(params['Ok']),
                          de_model=de_model, w0=float(params['w0']), wa=float(params['wa']))
        cosmo.As = float(params['As'])
        return cosmo
    from comet.cosmology import JAXCosmology
    cosmo = JAXCosmology(Om0=Om0, H0=H0, Ok0=params['Ok'],
                         de_model=de_model, w0=params['w0'], wa=params['wa'])
    cosmo.As = jnp.atleast_1d(jnp.asarray(params['As'], dtype=jnp.float64))
    return cosmo


def _comet_setup_fiducial(cosmo, z, model, fiducial, use_mpc=False, backend='jax', clip=True):
    """Shared cosmology-only __post_init__ setup (de_model detection, comet model
    loading, fiducial Cosmology), used by COMETPTSpectrum2Poles/3Poles and by
    direct-mode (pt=False) COMETTracerSpectrum2Poles/3Poles.
    Returns (de_model, md, fid_comet, cosmo_fid)."""
    fiducial = _get_fiducial(fiducial, cosmo)
    params = get_params(cosmo)
    w0_fixed, wa_fixed = params['w0_fld'].fixed, params['wa_fld'].fixed
    if (w0_fixed, wa_fixed) == (True, True): de_model = 'lambda'
    elif (w0_fixed, wa_fixed) == (False, True): de_model = 'w0'
    else: de_model = 'w0wa'
    md = _load_comet_model(model, use_mpc=use_mpc, clip=clip)
    fid_comet = _cosmo_to_comet(fiducial) | dict(z=float(z))
    cosmo_fid = _comet_params_to_cosmology(fid_comet, z, de_model, backend=backend)
    return de_model, md, fid_comet, cosmo_fid


def _comet_redshift_smearing(redshift_smearing, tracers=None, backend='jax'):
    """Wrap a redshift-smearing kernel for the COMET classes, or return None.

    The kernel is jax-traceable by contract (see :class:`RedshiftSmearing`), and comet only
    honours ``extra_damping`` on its jax path, so the numpy backend is refused here rather
    than failing later inside comet.

    An already-wrapped :class:`RedshiftSmearing` passes straight through, so a tracer and its
    PT can hold the *same* node: the damping is applied by the PT, but the parameter has to be
    visible one level up, where the FOLPS classes put it and where the pipeline reads nuisance
    priors from (``get_params(theory, level=1)``).
    """
    if redshift_smearing is None:
        return None
    if backend == 'numpy':
        raise NotImplementedError('redshift_smearing requires the jax backend: the kernel is '
                                  "jax-traceable, and comet's extra_damping is jax-only")
    if isinstance(redshift_smearing, RedshiftSmearing):
        return redshift_smearing
    return RedshiftSmearing(redshift_smearing, tracers=tracers)


def _comet_spectrum2_extra_damping(redshift_smearing):
    """Compose the single-field kernel into comet's ``extra_damping`` for the power spectrum.

    The two galaxies of a pair are displaced independently, hence :math:`D^2`. comet calls
    this with the observed (pre-AP) :math:`k\\mu`, so the composition is the same one
    :meth:`FOLPSPTSpectrum2Poles.combine_bias_terms_spectrum2_poles` applies to ``pkmu``.
    """
    if redshift_smearing is None:
        return None
    return lambda kmu: redshift_smearing.apply(kmu)**2


def _comet_spectrum3_extra_damping(redshift_smearing):
    """Compose the single-field kernel into comet's ``extra_damping`` for the bispectrum.

    One factor per field -- the three galaxies are displaced independently, unlike a pair,
    which gives :math:`D^2` above. comet calls this with the observed (pre-AP)
    :math:`k_i \\mu_i`, matching the folps convention in :func:`_patch_folps_bispectrum`.
    """
    if redshift_smearing is None:
        return None
    apply = redshift_smearing.apply
    return lambda k1mu1, k2mu2, k3mu3: apply(k1mu1) * apply(k2mu2) * apply(k3mu3)


class COMETPTSpectrum2Poles(Calculator):
    _diagrams = (
        'P0L_b1b1', 'PNL_b1', 'PNL_id',
        'Pctr_c0', 'Pctr_c2', 'Pctr_c4',
        'Pctr_b1b1cnlo', 'Pctr_b1cnlo', 'Pctr_cnlo',
        'P1L_b1b1', 'P1L_b1b2', 'P1L_b1g2', 'P1L_b1g21',
        'P1L_b2b2', 'P1L_b2g2', 'P1L_g2g2', 'P1L_b2', 'P1L_g2', 'P1L_g21',
        'Pnoise_NP0', 'Pnoise_NP20', 'Pnoise_NP22',
        # DESIct only: the L6 part of alpha4's mu^6 counterterm, and the k^4 mu^4 shot noise.
        'Pctr_c6', 'Pnoise_NP4',
    )

    @classmethod
    def propose_params(cls, tracers=None, model='VDG_infty'):
        params = []
        if 'VDG' in model:
            avir = Parameter('avir', value=0.0, prior=dict(limits=[0.0, 20.0]),
                             ref=dict(dist='norm', loc=0.0, scale=1.0, limits=(0.0, 20.0)), latex=R'a_{\mathrm{vir}}')
            params += [avir]
        return propose_params_multitracer(params, tracers)

    @classmethod
    def training_ranges(cls, model='VDG_infty', basis='cosmo'):
        """Return the comet emulator's training ranges as ``{parameter name: (low, high)}``:
        ``basis='cosmo'`` for desilike cosmological parameter names, ``'emulator'`` for native
        comet names and units; see :func:`_comet_training_ranges`."""
        return _comet_training_ranges(model=model, basis=basis)

    @classmethod
    def truncate_priors(cls, params, model='VDG_infty'):
        """Intersect each parameter's prior in *params* (in place) with the comet training
        ranges, and return *params*; see :func:`_comet_truncate_priors`."""
        return _comet_truncate_priors(params, model=model)

    def __init__(self, z=1.0, k=None, ells=(0, 2, 4), tracers=None, cosmo=None, fiducial='DESI', model='VDG_infty', params=None, backend='jax',
                 redshift_smearing=None, s_ratio='sigma8', clip=True, **kwargs):
        vc = self.propose_params(tracers=tracers, model=model)
        if params is not None:
            vc = vc + VariableCollection(params)
        assign_params(self, vc, tracers)
        # out-of-training-range violation, read by the Posterior (hard or soft wall)
        self.training_range = _comet_training_constraints(tracers, 'spectrum2', model=model)
        self.z = float(z)
        if k is None:
            k = np.linspace(0.01, 0.2, 101)
        self.k = np.asarray(k, dtype='f8')
        if ells is None:
            ells = (0, 2, 4)
        self.ells = tuple(ells)
        self.cosmo = _comet_setup_cosmo(cosmo, fiducial)  # Calculator dep; _trace_graph discovers it from __dict__
        self._backend = backend
        self.redshift_smearing = _comet_redshift_smearing(redshift_smearing, tracers=tracers, backend=backend)

    def __post_init__(self, z=1.0, k=None, ells=None, tracers=None, fiducial='DESI', model='VDG_infty', params=None,
                      redshift_smearing=None, s_ratio='sigma8', clip=True, **kwargs):
        _comet_register_cosmo_requirements(self.cosmo)
        self._use_mpc = False
        self._model = model
        self._s_ratio = s_ratio   # checked by _comet_s_ratio_radius, below
        self._de_model, self._md, self._fid_comet, self._cosmo_fid = _comet_setup_fiducial(
            self.cosmo, self.z, model, fiducial, use_mpc=self._use_mpc, backend=self._backend, clip=clip)
        _comet_warn_prior_ranges(self.cosmo, self._md.params_ranges)
        # Reference amplitude for the physical-basis rescaling S = sigma_R(z)/sigma_R_ref(z),
        # taken from comet's own emulated linear P(k) so that S carries the full
        # transfer-function shape response.  Computed once here (concrete, never traced).
        self._sigma_ref_fid = _comet_sigma_ref_fid(self._md, self._s_ratio, self._fid_comet, self.z, self._de_model)

    def __call__(self):
        _use_jax = (self._backend == 'jax')
        xp = jnp if _use_jax else np
        _wrap = jnp.asarray if _use_jax else float
        params = {k: _wrap(v) for k, v in _cosmo_to_comet(self.cosmo).items()}
        params['z'] = float(self.z)
        avir = self.avir.value if 'VDG' in self._model else None
        md = self._md
        cosmo_base = _comet_params_to_cosmology(params, self.z, self._de_model, backend=self._backend)

        qpar, qper = _comet_ap_params(cosmo_base, self._cosmo_fid, self.z, use_mpc=self._use_mpc, xp=xp)
        f = _comet_growth_rate(cosmo_base, self.z, xp=xp)
        self.qpar, self.qper, self.f = qpar, qper, f

        # table shape: (ndiagrams, nells, nk) -- the 19 PT diagrams + 3 noise templates, plus
        # the DESIct c6 and k^4 mu^4 noise templates (no octopole/P6 contribution), matching
        # the original PX_ell(X_list=self._diagrams) call's scope: P6 was never in self._diagrams,
        # so COMETTracerSpectrum2Poles's bias-recombination coeff array never included it.
        # Pass dummy zero bias params so PX_ell runs the full diagram decomposition
        # without any bias combination (each diagram is independent of bias coefficients).
        if avir is not None:
            params['avir'] = _wrap(avir)
        params |= {k: _wrap(v) for k, v in
                   dict(b1=1.0, b2=0.0, g2=0.0, g21=0.0, c0=0.0, c2=0.0, c4=0.0, cnlo=0.0,
                        NP0=0.0, NP20=0.0, NP22=0.0).items()}
        q_tr_lo = (_wrap(qper), _wrap(qpar))
        px = md.PX_ell(self.k, params, list(self.ells), X_list=list(self._diagrams),
                       de_model=self._de_model, q_tr_lo=q_tr_lo, ell_for_recon=[0, 2, 4, 6],
                       **_comet_extra_damping_kwargs(_comet_spectrum2_extra_damping(self.redshift_smearing)))
        # px['ell0'] etc. each shape (nk, nX); asarray(list(...)) → (nell, nk, nX);
        # moveaxis(2→0) → (nX, nell, nk)
        self.table = xp.moveaxis(xp.asarray(list(px.values())), 2, 0)
        # Physical-basis amplitude rescaling from the linear P(k) the emulator has just
        # produced -- no second evaluation.  It replaces sqrt(As/As_fid) * D/D_fid, which is
        # the same quantity only at fixed transfer function: that misses the shape response
        # and is off by 6.6% at 1 sigma in omega_cdm, where sigma8-based S matches folps to
        # 0.0004%.
        self.A = _comet_amplitude(md, self._s_ratio, self.cosmo['h'], self._use_mpc, self._sigma_ref_fid)
        self.h = self.cosmo['h']
        # PTEmu clipped its GP inputs (clip=True, the default) or extrapolated (clip=False): the outputs are finite outside the training domain; the
        # distances outside are the `training_range` Constraints, hard or soft walls in the Posterior.
        # The numpy (external) path still masks to NaN.
        violation = _comet_range_violation(md, self.training_range, params, xp=xp)
        if not _use_jax:
            self.table, self.qpar, self.qper, self.A, self.f = [xp.where(violation == 0., value, xp.nan)
                                                                  for value in (self.table, self.qpar, self.qper, self.A, self.f)]
        if _use_jax:
            md.clear_jax_state()

    def tree_flatten(self):
        children = [self.qpar, self.qper, self.table, self.f, self.A, self.h]
        auw = {'z': self.z, 'k': self.k, 'ells': self.ells}
        return children, auw

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.qpar, obj.qper, obj.table, obj.f, obj.A, obj.h = children
        obj.z = aux['z']
        obj.k = aux['k']
        obj.ells = aux['ells']
        return obj


def _comet_extra_damping_kwargs(kernel):
    """`{'extra_damping': kernel}`, or nothing when there is no kernel.

    The keyword exists only on our comet fork; upstream has no `extra_damping` parameter, so
    passing it unconditionally would break every call against upstream comet. Omitting it when it
    is None keeps both working, and it is None whenever redshift smearing is off.
    """
    return {} if kernel is None else {'extra_damping': kernel}


def _comet_conventions(conventions):
    """Whether *conventions* is the COMET team's (``'comet'``) rather than desilike's (``'desi'``, the
    default), established against the COMET team's own LRG3 chain (see the comparison write-up in
    claude_comparison_folpsD_comet).  The COMET team's convention:

    - stochastic terms in comet's own parametrisation: NP20 and NP22 independent columns, no k^4 mu^4 term (sn4 fixed at 0);
    - their nuisance widths where they differ from desilike's: alpha4 fixed at 0.

    Both use comet's pair-noise term (b1 MB0 + NP0 f mu^2), without the document's factor 2 on SN_0 (which
    fails the Poisson limit), a free bispectrum constant N^B_0 ~ N(0, 2) not tied to SN_0^2 (the VDG-paper choice; ``sn0b``
    in the physical bases), and centre the b_K^2 / b_td co-evolution priors on the sampled b1.
    """
    if conventions not in (None, 'desi', 'comet'):
        raise ValueError(f"conventions must be 'desi' or 'comet', not {conventions!r}")
    return conventions == 'comet'


def _comet_s_ratio_radius(s_ratio, h, use_mpc):
    """Radius to hand comet's ``sigmaR`` for the physical-basis amplitude ratio S.

    comet splines its linear P(k) in Mpc when *use_mpc*, else in Mpc/h, and R must be in the
    same units. ``'sigma8'`` is R = 8 Mpc/h, the DESI convention. ``'sigma12'`` is R = 12 Mpc,
    comet's own internal amplitude variable: it is what comet works in, and being tied to an
    absolute length rather than to h it carries no h dependence of its own, which is reported
    to reduce prior-volume effects in the nuisance reparametrisation.
    """
    if s_ratio == 'sigma8':
        return 8. / h if use_mpc else 8.
    if s_ratio == 'sigma12':
        return 12. if use_mpc else 12. * h
    raise ValueError(f"s_ratio must be 'sigma8' or 'sigma12', not {s_ratio!r}")


def _comet_sigma_ref_fid(md, s_ratio, fid_comet, z, de_model):
    """The fiducial S denominator: sigma8 or sigma12 of comet's own emulated linear P(k)."""
    R = _comet_s_ratio_radius(s_ratio, fid_comet['h'], md.use_Mpc)
    return float(md.sigmaR_fixed(R, dict(fid_comet, z=float(z)), de_model))


def _comet_amplitude(md, s_ratio, h, use_mpc, sigma_ref_fid):
    """S = sigma_R(z) / sigma_R_fid(z) from the linear P(k) the emulator has just produced."""
    R = _comet_s_ratio_radius(s_ratio, h, use_mpc)
    return md.sigmaR_from_pklin(R, md.Pk_lin, h=None if use_mpc else h) / sigma_ref_fid


def _comet_amplitude_fixed(md, s_ratio, cosmo_params, z, de_model, use_mpc, sigma_ref_fid):
    """Same S, but evaluating the emulator: the ``pt=False`` paths need A *before* the
    spectrum call, so there is no linear P(k) to read yet and ``sigmaR_fixed`` produces it."""
    R = _comet_s_ratio_radius(s_ratio, cosmo_params['h'], use_mpc)
    return md.sigmaR_fixed(R, dict(cosmo_params, z=float(z)), de_model) / sigma_ref_fid


# In the physical / physical_aap bases COMET's bias, counterterm and stochastic parameters are
# renamed to FOLPSD's names, so the two codes' physical_aap parameters are literally the same
# names for the same physical quantities, with the same normalization (see the correspondence
# table in the comparison notebooks).  comet's own names are kept for its native bases.
# DESIct's stochastic terms follow comet's SN basis, SN0 + SN20 k^2 + SN22 k^2 mu^2 + SN4 k^4 mu^4,
# which is the prior document's SN0 + SN1 k^2 + SN2 k^2 mu^2 + SN4 k^4 mu^4: SN20 -> sn1, SN22 -> sn2.
# The COMET team's convention keeps comet's columns instead, NP20 (k^2) and NP22 (k^2 L_2(mu)) -> sn2
# and sn22 (NP22 has no FOLPSD counterpart, but sits in the same s_n family); NP0 -> sn0 is also the
# bispectrum's pair noise.
# The bispectrum's own renames (NB0 -> sn0b, the EFT cB1 / cB2 -> FOLPSD's c1 / c2) are in
# COMETTracerSpectrum3Poles._PHYSICAL_NAME_OVERRIDES.  `avir`
# keeps its name deliberately -- FOLPSD's X_FoG is *not* the same knob for the power spectrum
# (it depends on damping_method / use_GTNS), and neither is a parameter of the prior document.
_COMET_PHYSICAL_NAMES = {'b2d': 'b2', 'bk2': 'bs', 'btd': 'b3',
                         'a0': 'alpha0', 'a2': 'alpha2', 'a4': 'alpha4',
                         'SN0': 'sn0', 'SN20': 'sn1', 'SN22': 'sn2', 'SN4': 'sn4',
                         'NP0': 'sn0', 'NP20': 'sn2', 'NP22': 'sn22', 'MB0': 'snb0'}


def _comet_physical_name(name, prior_basis, overrides=None):
    """comet's parameter *name* under *prior_basis*: FOLPSD's name in the physical bases, or that of *overrides*."""
    if 'physical' in prior_basis:
        overrides = overrides or {}
        return overrides.get(name, _COMET_PHYSICAL_NAMES.get(name, name))
    return name


class COMETTracerSpectrum2Poles(Calculator):

    # Physical-basis names that differ from _COMET_PHYSICAL_NAMES for this class (see COMETTracerSpectrum3Poles).
    _PHYSICAL_NAME_OVERRIDES = {}

    @classmethod
    def propose_params(cls, tracers=None, prior_basis='EggScoSmi+Comet', model='VDG_infty',
                       conventions=None):
        comet_conventions = _comet_conventions(conventions)
        params = []
        if 'physical' in prior_basis:
            bias_basis, counterterm_basis = 'DESI', 'DESIct'
        else:
            bias_basis, counterterm_basis = prior_basis.split('+')
        if bias_basis == 'EggScoSmi':
            params += [
                Parameter('b1', value=1.5, prior=dict(dist='uniform', limits=(0.1, 8.0)), ref=dict(dist='norm', loc=1.5, scale=0.1), latex=R'b_1'),
                Parameter('b2', value=0.0, prior=dict(dist='uniform', limits=(-50.0, 50.0)), ref=dict(dist='uniform', limits=(-1.0, 1.0)), latex=R'b_2'),
                Parameter('g2', value=0.0, prior=None, ref=dict(dist='uniform', limits=(-1.0, 1.0)), latex=R'\gamma_2'),
                Parameter('g21', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=0.5), latex=R"\gamma_{21}", fixed=True)
            ]
        elif bias_basis == 'AssBauGre':
            params += [
                Parameter('b1', value=1.5, prior=dict(dist='uniform', limits=(0.1, 8.0)), ref=dict(dist='norm', loc=1.5, scale=0.1), latex=R'b_1'),
                Parameter('b2', value=0.0, prior=dict(dist='uniform', limits=(-50.0, 50.0)), ref=dict(dist='uniform', limits=(-1.0, 1.0)), latex=R'b_2'),
                Parameter('bG2', value=0.0, prior=None, ref=dict(dist='uniform', limits=(-1.0, 1.0)), latex=R'b_{\mathcal{G}_2}'),
                Parameter('bGam3', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=0.5), latex=R'b_{\Gamma_3}', fixed=True)
            ]
        elif bias_basis == 'AmiGleKok':
            params += [
                Parameter('b1t', value=1.5, prior=dict(dist='uniform', limits=(0.1, 8.0)), ref=dict(dist='norm', loc=1.5, scale=0.1), latex=R'\tilde{b}_1'),
                Parameter('b2t', value=0.0, prior=dict(dist='uniform', limits=(-50.0, 50.0)), ref=dict(dist='uniform', limits=(-1.0, 1.0)), latex=R'\tilde{b}_2'),
                Parameter('b3t', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=0.5), latex=R'\tilde{b}_3', fixed=True),
                Parameter('b4t', value=0.0, prior=None, ref=dict(dist='uniform', limits=(-1.0, 1.0)), latex=R'\tilde{b}_4'),
            ]
        elif bias_basis == 'DESI':
            if 'physical' in prior_basis:
                params += [
                    Parameter('b1', value=1.5, prior=dict(dist='uniform', limits=(0.1, 8.0)), ref=dict(dist='norm', loc=1.5, scale=0.1), latex=R'b_1'),
                    Parameter('b2', value=0.0, prior=dict(dist='norm', loc=0.0, scale=20.0), ref=dict(dist='uniform', limits=(-1.0, 1.0)), latex=R'b_2'),
                    Parameter('bs', value=0.0, prior=dict(dist='norm', loc=0.0, scale=20.0), ref=dict(dist='uniform', limits=(-1.0, 1.0)), latex=R'b_{K^2}'),
                    Parameter('b3', value=0.0, prior=dict(dist='norm', loc=0.0, scale=1.0), ref=dict(dist='norm', loc=0.0, scale=0.5), latex=R'b_{\mathrm{td}}'),
                ]
            else:
                params += [
                    Parameter('b1', value=1.5, prior=dict(dist='uniform', limits=(0.1, 8.0)), ref=dict(dist='norm', loc=1.5, scale=0.1), latex=R'b_1'),
                    Parameter('b2d', value=0.0, prior=dict(dist='norm', loc=0.0, scale=20.0), ref=dict(dist='uniform', limits=(-1.0, 1.0)), latex=R'b_2'),
                    Parameter('bk2', value=0.0, prior=None, ref=dict(dist='uniform', limits=(-1.0, 1.0)), latex=R'b_{K^2}'),
                    Parameter('btd', value=0.0, fixed=True, prior=None, ref=dict(dist='norm', loc=0.0, scale=0.5), latex=R'b_{\mathrm{td}}'),
                ]
        else:
            raise NotImplementedError(prior_basis)
        if counterterm_basis == 'Comet':
            params += [
                Parameter('c0', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=1.0), latex=R'c_0'),
                Parameter('c2', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=1.0), latex=R'c_2'),
                Parameter('c4', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=1.0), latex=R'c_4'),
                Parameter('NP0', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=0.1), latex=R'N^P_0'),
                Parameter('NP20', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=0.1), latex=R'N^P_{2, 0}'),
                Parameter('NP22', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=0.1), latex=R'N^P_{2, 2}'),
            ]
            params += [Parameter('cnlo', value=0.0, fixed='VDG' in model, prior=None, ref=dict(dist='norm', loc=0.0, scale=0.1), latex=R'c_{\mathrm{nlo}}')]
        elif counterterm_basis == 'ClassPT':
            params += [
                Parameter('c0s', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=1.0), latex=R'c_0^{\ast}'),
                Parameter('c2s', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=1.0), latex=R'c_2^{\ast}'),
                Parameter('c4s', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=1.0), latex=R'c_4^{\ast}'),
                Parameter('NP0', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=0.1), latex=R'N^P_0'),
                Parameter('NP20s', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=0.1), latex=R'N^{P,\ast}_{2, 0}'),
                Parameter('NP22s', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=0.1), latex=R'N^{P,\ast}_{2, 2}'),
            ]
            params += [Parameter('cnlos', value=0.0, fixed='VDG' in model, prior=None, ref=dict(dist='norm', loc=0.0, scale=0.1), latex=R'c_{\mathrm{nlo}}^{\ast}')]
        elif counterterm_basis == 'PBJ':
            params += [
                Parameter('c0t', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=1.0), latex=R'\tilde{c}_{0}'),
                Parameter('c2t', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=1.0), latex=R'\tilde{c}_{2}'),
                Parameter('c4t', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=1.0), latex=R'\tilde{c}_{4}'),
                Parameter('NP0', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=0.1), latex=R'N^P_0'),
                Parameter('eps0', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=0.1), latex=R'\epsilon_{0}'),
                Parameter('eps2', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=0.1), latex=R'\epsilon_{2}'),
            ]
            params += [Parameter('cnlo', value=0.0, fixed='VDG' in model, prior=None, ref=dict(dist='norm', loc=0.0, scale=0.1), latex=R'c_{\mathrm{nlo}}')]
        elif counterterm_basis == 'DESIct':
            # no nnlo counterterm
            if 'physical' in prior_basis:
                params += [
                    Parameter('alpha0', value=0.0, prior=dict(dist='norm', loc=0.0, scale=12.5), ref=dict(dist='norm', loc=0.0, scale=1.0), latex=R'\alpha_0'),
                    Parameter('alpha2', value=0.0, prior=dict(dist='norm', loc=0.0, scale=50.0), ref=dict(dist='norm', loc=0.0, scale=1.0), latex=R'\alpha_2'),
                    Parameter('alpha4', value=0.0, prior=dict(dist='norm', loc=0.0, scale=12.5), ref=dict(dist='norm', loc=0.0, scale=1.0), latex=R'\alpha_4'),
                    # Same priors as FOLPSTracerSpectrum2Poles' physical basis: these are the
                    # same physical quantities with the same normalization, so a differing prior
                    # width would show up as a model difference in a FOLPSD/COMET comparison
                    # (sn2 is analytically marginalized, so its width enters the marginal likelihood).
                    Parameter('sn0', value=0.0, prior=dict(dist='norm', loc=0.0, scale=2.), ref=dict(dist='norm', loc=0.0, scale=1.), latex=R's_{n,0}'),
                    Parameter('sn2', value=0.0, prior=dict(dist='norm', loc=0.0, scale=5.), ref=dict(dist='norm', loc=0.0, scale=1.), latex=R's_{n,2}'),
                ]
                if comet_conventions:
                    # In the COMET team's convention sn2 and sn22 ARE comet's NP20 and NP22, each carrying
                    # the same fsat sigma_v^2 rescaling (see _get_canonical_params), so they are
                    # the same physical quantity in the same units and take the same prior.
                    params += [Parameter('sn22', value=0.0, prior=dict(dist='norm', loc=0.0, scale=5.), ref=dict(dist='norm', loc=0.0, scale=5.), latex=R's_{n,22}')]
                else:
                    # The prior document's SN_1 k^2, comet's SN20, normalized by R_vir^2 (same prior as FOLPSD's sn1, but free).
                    params += [Parameter('sn1', value=0.0, prior=dict(dist='norm', loc=0.0, scale=5.), ref=dict(dist='norm', loc=0.0, scale=1.), latex=R's_{n,1}')]
                # The prior document's SN_4 k^4 mu^4, normalized by fsat sigma_v^4 (same prior as velocileptors' physical sn4).
                # Fixed at zero by default, as FOLPSTracerSpectrum2Poles' sn4 (same prior and normalization): free it to fit it.
                params += [Parameter('sn4', value=0.0, fixed=True, prior=dict(dist='norm', loc=0.0, scale=5.), ref=dict(dist='norm', loc=0.0, scale=1.), latex=R's_{n,4}')]
            else:
                params += [
                    Parameter('a0', value=0.0, prior=dict(dist='norm', loc=0.0, scale=50.0), ref=dict(dist='norm', loc=0.0, scale=1.0), latex=R'a_0'),
                    Parameter('a2', value=0.0, prior=dict(dist='norm', loc=0.0, scale=50.0), ref=dict(dist='norm', loc=0.0, scale=1.0), latex=R'a_2'),
                    Parameter('a4', value=0.0, prior=dict(dist='norm', loc=0.0, scale=50.0), ref=dict(dist='norm', loc=0.0, scale=1.0), latex=R'a_4'),
                    # comet's DESIct stochastic terms, SN0 + SN20 k^2 + SN22 k^2 mu^2 + SN4 k^4 mu^4, in units of 1/nbar.
                    Parameter('SN0', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=0.1), latex=R'S_{N,0}'),
                    Parameter('SN20', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=0.1), latex=R'S_{N,20}'),
                    Parameter('SN22', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=0.1), latex=R'S_{N,22}'),
                    Parameter('SN4', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=0.1), latex=R'S_{N,4}'),
                ]
        else:
            raise NotImplementedError(counterterm_basis)
        if 'VDG' in model:
            avir = Parameter('avir', value=0.0, prior=dict(limits=[0.0, 20.0]),
                             ref=dict(dist='norm', loc=0.0, scale=1.0, limits=(0.0, 20.0)), latex=R'a_{\mathrm{vir}}')
            params += [avir]
        params = propose_params_multitracer(params, tracers)
        if comet_conventions and 'physical' in prior_basis:
            for param in params.select(basename='alpha4'):
                param.update(value=0., fixed=True, derived=False)   # their `set_and_fix_param('a4', 0.)`
            for param in params.select(basename='sn4'):
                param.update(value=0., fixed=True, derived=False)   # comet's own parametrisation has no k^4 mu^4 term
        return params

    @classmethod
    def training_ranges(cls, model='VDG_infty', basis='cosmo'):
        """Return the comet emulator's training ranges as ``{parameter name: (low, high)}``:
        ``basis='cosmo'`` for desilike cosmological parameter names, ``'emulator'`` for native
        comet names and units; see :func:`_comet_training_ranges`."""
        return _comet_training_ranges(model=model, basis=basis)

    @classmethod
    def truncate_priors(cls, params, model='VDG_infty'):
        """Intersect each parameter's prior in *params* (in place) with the comet training
        ranges, and return *params*; see :func:`_comet_truncate_priors`."""
        return _comet_truncate_priors(params, model=model)

    def __init__(self, z=None, k=None, ells=None, tracers=None, pt=None, cosmo=None, fiducial='DESI', model='VDG_infty', prior_basis='EggScoSmi+Comet', nbar=1e-4, params=None, fsat=None, sigv=None, rvir=None, backend='jax',
                 redshift_smearing=None, conventions=None, clip=True):
        vc = type(self).propose_params(tracers=tracers, prior_basis=prior_basis, model=model,
                                       conventions=conventions)
        if params is not None:
            vc = vc + VariableCollection(params)
        # avir is owned by the PT (or, when pt=False below, by this calculator itself).
        avir_vc = vc.select(basename='avir')
        assign_params(self, vc - avir_vc, tracers)
        self._prior_basis = prior_basis
        self._direct = (pt is False)
        self._backend = backend
        if self._direct:
            # No separate PT calculator dependency: own the cosmology dep directly
            # and evaluate comet's Pell() (monolithic, bias-combined) in __call__,
            # instead of sharing PX_ell()'s decomposed table + a coeff/einsum
            # recombination -- see _call_direct(). avir is then owned by *this*
            # calculator (there is no PT to route it to).
            if len(avir_vc):
                assign_params(self, avir_vc, tracers)
            # out-of-training-range violation, read by the Posterior (hard or soft wall)
            self.training_range = _comet_training_constraints(tracers, 'spectrum2', model=model)
            self.cosmo = _comet_setup_cosmo(cosmo, fiducial)  # Calculator dep; _trace_graph discovers it from __dict__
            self.pt = None
            if backend == 'numpy':
                self._is_external = True
            self.redshift_smearing = _comet_redshift_smearing(redshift_smearing, tracers=tracers, backend=backend)
        else:
            if pt is None:
                pt = COMETPTSpectrum2Poles(tracers=tracers, model=model, params=avir_vc if len(avir_vc) else None, backend=backend, clip=clip)
            self.pt = pt
            # The damping rides comet's own mu quadrature, inside PX_ell(), so the PT is what
            # applies it -- but the node is held here too, so that logvsmear sits at the same
            # depth as for the FOLPS classes. Forwarded only when given, so a pt that carries
            # its own kernel keeps it.
            self.redshift_smearing = _comet_redshift_smearing(redshift_smearing, tracers=tracers, backend=backend)
            pt_kwargs = {name: value for name, value in dict(z=z, cosmo=cosmo, redshift_smearing=self.redshift_smearing).items() if value is not None}
            self.pt.update(**pt_kwargs, k=k, ells=ells, tracers=tracers, fiducial=fiducial, model=model)

    def __post_init__(self, z=None, k=None, ells=None, tracers=None, pt=None, cosmo=None, fiducial='DESI', model='VDG_infty', prior_basis='EggScoSmi+Comet', nbar=1e-4, fsat=None, sigv=None, rvir=None, params=None,
                      redshift_smearing=None, conventions=None, clip=True, **kwargs):
        if self._direct:
            _comet_register_cosmo_requirements(self.cosmo)
        self._comet_conventions = _comet_conventions(conventions)
        self._s_ratio = 'sigma8'   # the pt=False path's amplitude ratio; the PT path uses its PT's
        self._nbar = float(nbar)
        settings = get_physical_stochastic_settings()
        self._fsat = float(fsat) if fsat is not None else settings['fsat']
        self._sigv = float(sigv) if sigv is not None else settings['sigv']
        self._rvir = float(rvir) if rvir is not None else settings['rvir']
        if self._direct:
            self._model = model
            self.z = float(1.0 if z is None else z)
            self.k = np.asarray(np.linspace(0.01, 0.2, 101) if k is None else k, dtype='f8')
            self.ells = tuple((0, 2, 4) if ells is None else ells)
            self._use_mpc = False
            self._de_model, self._md, self._fid_comet, self._cosmo_fid = _comet_setup_fiducial(
                self.cosmo, self.z, model, fiducial, use_mpc=self._use_mpc, backend=self._backend, clip=clip)
            _comet_warn_prior_ranges(self.cosmo, self._md.params_ranges)
            # Reference sigma8 for the physical-basis rescaling S = sigma8(z)/sigma8_ref(z), taken
            # from comet's own emulated linear P(k) so that S carries the full transfer-function
            # shape response.  Computed once here (concrete, never traced).
            self._sigma_ref_fid = _comet_sigma_ref_fid(self._md, self._s_ratio, self._fid_comet, self.z, self._de_model)
        else:
            self.k = self.pt.k
            self.ells = self.pt.ells

    def __call__(self):
        if self._direct:
            return self._call_direct()
        params = self._get_canonical_params()
        b1, b2, g2, g21, c0, c2, c4, cnlo, NP0, NP20, NP22, c6, NP4 = (params[name] for name in ('b1', 'b2', 'g2', 'g21', 'c0', 'c2', 'c4', 'cnlo',
                                                                                                    'NP0', 'NP20', 'NP22', 'c6', 'NP4'))
        coeff = jnp.array([
            b1**2, b1, 1.0, c0, c2, c4, b1**2 * cnlo, b1 * cnlo, cnlo,
            b1**2, b1*b2, b1*g2, b1*g21, b2**2, b2*g2, g2**2, b2, g2, g21,
            NP0, NP20, NP22, c6, NP4,
        ])
        self.poles = jnp.einsum('b,blk->lk', coeff, self.pt.table)
        return self.poles

    def _call_direct(self):
        """pt=False path: PTEmu.Pell() (monolithic, bias-combined -- no PX_ell()
        diagram decomposition) evaluated directly from this calculator's own
        cosmology dep, bypassing COMETPTSpectrum2Poles entirely."""
        _use_jax = (self._backend == 'jax')
        xp = jnp if _use_jax else np
        _wrap = jnp.asarray if _use_jax else np.asarray
        cosmo_params = {k: _wrap(v) for k, v in _cosmo_to_comet(self.cosmo).items()}
        cosmo_params['z'] = float(self.z)
        avir = self.avir.value if 'VDG' in self._model else None
        md = self._md
        cosmo_base = _comet_params_to_cosmology(cosmo_params, self.z, self._de_model, backend=self._backend)
        qpar, qper = _comet_ap_params(cosmo_base, self._cosmo_fid, self.z, use_mpc=self._use_mpc, xp=xp)
        f = _comet_growth_rate(cosmo_base, self.z, xp=xp)
        self.qpar, self.qper, self.f, self.h = qpar, qper, f, self.cosmo['h']

        # rescale_counterterms=False: PTEmu.Pell() applies h²/h⁴ rescaling to
        # c0/c2/c4/cnlo internally, so we must not pre-scale them; likewise its stochastic
        # term (P2d_stoch) is added outside the spline, already in (Mpc/h)^3 units, so
        # NP0/NP20/NP22 must be passed without the h³/h⁵ rescaling either.  Only the
        # 1/nbar normalization is applied here (PTEmu.nbar = 1.0 makes its own a no-op).
        # A must be known before _get_canonical_params(), which rescales the bias by it, so on the
        # direct paths the linear spectrum is evaluated first (sigmaR_fixed does that itself);
        # the pt paths can instead reuse the Pk_lin their table call has already produced.
        self.A = _comet_amplitude_fixed(self._md, self._s_ratio, cosmo_params, self.z, self._de_model,
                                        self._use_mpc, self._sigma_ref_fid)
        canonical = self._get_canonical_params(rescale_counterterms=False)
        pell_params = dict(cosmo_params.items())
        # c6 / NP4 are taken as is by our comet fork's Pell in any counterterm basis (zero outside DESIct).
        for name in ('b1', 'b2', 'g2', 'g21', 'c0', 'c2', 'c4', 'cnlo', 'NP0', 'NP20', 'NP22', 'c6', 'NP4'):
            pell_params[name] = _wrap(canonical[name])
        if avir is not None:
            pell_params['avir'] = avir
        poles = md.Pell(self.k, pell_params, list(self.ells),
                        de_model=self._de_model, q_tr_lo=(qper, qpar),
                        ell_for_recon=[0, 2, 4, 6],
                        **_comet_extra_damping_kwargs(_comet_spectrum2_extra_damping(self.redshift_smearing)))
        # Pell returns {'ell0': ndarray(nk,), 'ell2': ..., ...}; assemble (nell, nk).
        self.poles = xp.stack([xp.asarray(poles[f'ell{m}']) for m in self.ells], axis=0)
        # PTEmu clipped its GP inputs (clip=True, the default) or extrapolated (clip=False): the outputs are finite outside the training domain; the
        # distances outside are the `training_range` Constraints, hard or soft walls in the Posterior.
        # The numpy (external) path still masks to NaN.
        violation = _comet_range_violation(md, self.training_range, cosmo_params, xp=xp)
        if not _use_jax:
            self.poles, self.qpar, self.qper, self.A, self.f = [xp.where(violation == 0., value, xp.nan)
                                                                  for value in (self.poles, self.qpar, self.qper, self.A, self.f)]
        if _use_jax:
            md.clear_jax_state()
        return self.poles

    def _get_canonical_params(self, rescale_counterterms=True, only=None):
        pt = self.pt if self.pt is not None else self  # pt=False: read qpar/qper/f/etc. off self
        f = pt.f
        if 'physical' in self._prior_basis:
            bias_basis, counterterm_basis = 'DESI', 'DESIct'
        else:
            bias_basis, counterterm_basis = self._prior_basis.split('+')

        A_AP = 1. / (pt.qper**2 * pt.qpar) if 'aap' in self._prior_basis else 1.
        if 'physical' in self._prior_basis:
            A = pt.A

        _only = None if only is None else frozenset(only)

        def g(name):
            # `name` is comet's canonical name; the physical bases expose FOLPSD's.
            param = getattr(self, _comet_physical_name(name, self._prior_basis, self._PHYSICAL_NAME_OVERRIDES), None)
            if param is None:
                if _only is not None and name not in _only:
                    return 0.0
                raise AttributeError(
                    f'{type(self).__name__}._get_canonical_params: parameter {name!r} not found; '
                    f'pass only= with the names of params expected to be present')
            return param.value

        if bias_basis == 'EggScoSmi':
            b1, b2, g2, g21 = g('b1'), g('b2'), g('g2'), g('g21')
        elif bias_basis == 'AssBauGre':
            b1, b2 = g('b1'), g('b2')
            bG2, bGam3 = g('bG2'), g('bGam3')
            g2 = bG2
            g21 = -4.0 / 7.0 * (bG2 + bGam3)
        elif bias_basis == 'AmiGleKok':
            b1t, b2t, b3t, b4t = g('b1t'), g('b2t'), g('b3t'), g('b4t')
            b1 = b1t
            b2 = 2.0 * (-b1t + b2t + b4t)
            g2 = -2.0 / 7.0 * (b1t - b2t)
            g21 = -2.0 / 147.0 * (11 * b1t - 18 * b2t + 7 * b3t)
        elif bias_basis == 'DESI':
            b1, b2d, bk2, btd = g('b1'), g('b2d'), g('bk2'), g('btd')
            if 'physical' in self._prior_basis:
                b1, b2d, bk2, btd = b1 / (A * A_AP**0.5), b2d / (A**2 * A_AP**0.5), bk2 / (A**2 * A_AP**0.5), btd / (A**4 * A_AP)
                # Center on co-evolution, at the sampled b1: the prior on bk2/btd moves with it.
                bk2 = bk2 - 2. / 7. * (b1 - 1)
                btd = btd + 23. / 42. * (b1 - 1)
            b2 = b2d + 4.0 / 3.0 * bk2
            g2 = bk2
            g21 = -4.0 / 7.0 * (bk2 + btd)
        else:
            raise ValueError(f'Unknown bias_basis: {bias_basis!r}')

        c6, NP4 = 0.0, 0.0  # only DESIct has an L6 counterterm and a k^4 mu^4 noise term
        if counterterm_basis == 'Comet':
            c0, c2, c4, cnlo = g('c0'), g('c2'), g('c4'), g('cnlo')
            NP0, NP20, NP22 = g('NP0'), g('NP20'), g('NP22')
            NP0, NP20, NP22 = NP0 / self._nbar, NP20 / self._nbar, NP22 / self._nbar
        elif counterterm_basis == 'ClassPT':
            c0s, c2s, c4s, cnlos = g('c0s'), g('c2s'), g('c4s'), g('cnlos')
            c0 = c0s
            c2 = 2.0 / 3.0 * f * c2s
            c4 = 8.0 / 35.0 * f**2 * c4s
            cnlo = -cnlos
            NP0 = g('NP0')
            NP20 = g('NP20s') + 1.0 / 3.0 * g('NP22s')
            NP22 = 2.0 / 3.0 * g('NP22s')
            NP0, NP20, NP22 = NP0 / self._nbar, NP20 / self._nbar, NP22 / self._nbar
        elif counterterm_basis == 'PBJ':
            c0t, c2t, c4t = g('c0t'), g('c2t'), g('c4t')
            c0 = c0t + 1.0/3.0 * f * c2t + 1.0/5.0 * f**2 * c4t
            c2 = 2.0/3.0 * f * c2t + 4.0/7.0 * f**2 * c4t
            c4 = 8.0/35.0 * f**2 * c4t
            cnlo = g('cnlo')
            NP0 = g('NP0')
            NP20 = g('eps0') + 1.0/3.0 * g('eps2')
            NP22 = 2.0/3.0 * g('eps2')
            NP0, NP20, NP22 = NP0 / self._nbar, NP20 / self._nbar, NP22 / self._nbar
        elif counterterm_basis == 'DESIct':
            a0, a2, a4 = g('a0'), g('a2'), g('a4')
            if 'physical' in self._prior_basis:
                a0, a2, a4 = a0 / (A**2 * A_AP), a2 / (A**2 * A_AP), a4 / (A**2 * A_AP)
            if 'physical' in self._prior_basis and self._comet_conventions:
                # comet's own parametrisation, which is what the COMET team fits: NP20 (k^2) and
                # NP22 (k^2 L_2(mu)) are independent columns rather than the document's SN_1 and
                # SN_2, and both carry the same fsat sigma_v^2 rescaling (and so the same prior).
                # No k^4 mu^4 term: sn4 is fixed at 0 in this convention.
                NP0 = g('NP0') / A_AP / self._nbar
                NP20 = g('NP20') / A_AP / self._nbar * self._fsat * self._sigv**2
                NP22 = g('NP22') / A_AP / self._nbar * self._fsat * self._sigv**2
                NP4 = g('SN4') / A_AP / self._nbar * self._fsat * self._sigv**4
            else:
                # comet's DESIct stochastic terms, SN0 + SN20 k^2 + SN22 k^2 mu^2 + SN4 k^4 mu^4, in units of 1/nbar.
                SN0, SN20, SN22, SN4 = (g(name) / self._nbar for name in ('SN0', 'SN20', 'SN22', 'SN4'))
                if 'physical' in self._prior_basis:
                    # Prior-document convention (TG_2pt3pt_priors): SN_0 + SN_1 k^2 + SN_2 k^2 mu^2 + SN_4 k^4 mu^4 are
                    # sn0, sn1, sn2, sn4, normalized as FOLPSD's: SN_1 by the host's virial radius R_vir^2, SN_2 and
                    # SN_4 by the satellites' fsat sigma_v^2 and fsat sigma_v^4.
                    SN0, SN20, SN22, SN4 = (SN0 / A_AP, SN20 / A_AP * self._rvir**2,
                                            SN22 / A_AP * self._fsat * self._sigv**2, SN4 / A_AP * self._fsat * self._sigv**4)
                # comet's columns (as its DESIct conversion): 1, k^2, k^2 L_2(mu), k^4 mu^4, with mu^2 = L_0 / 3 + 2 L_2 / 3.
                NP0, NP20, NP22, NP4 = SN0, SN20 + SN22 / 3., 2. / 3. * SN22, SN4

            c0 = -0.5 * (a0 * (b1**2 + b1 * f / 3.0)
                            + a2 * (b1 * f / 3.0 + f**2 / 5.0)
                            + a4 * (b1 * f / 5.0 + f**2 / 7.0))
            c2 = -0.5 * (2.0 * a0 * b1 * f / 3.0
                            + a2 * (2.0 * b1 * f / 3.0 + 4.0 * f**2 / 7.0)
                            + a4 * (4.0 * b1 * f / 7.0 + 10.0 * f**2 / 21.0))
            c4 = -0.5 * (8.0 * a2 * f**2 / 35.0
                            + a4 * (8.0 * b1 * f / 35.0 + 24.0 * f**2 / 77.0))
            # L6 part of alpha4's f^2 mu^6 term: mu^6 = L0/7 + 10 L2/21 + 24 L4/77 + 16 L6/231 (as comet's DESIct).
            c6 = -0.5 * 16.0 / 231.0 * a4 * f**2
            cnlo = 0.0  # DESIct has no cnlo counterterm.
        else:
            raise ValueError(f'Unknown counterterm_basis: {counterterm_basis!r}')

        if not pt._use_mpc:
            h = pt.h
            if rescale_counterterms:
                # comet emulator evalutes in Mpc unit, and then spline interpolation converts (k, diagram) to (h/Mpc, Mpc^3/h^3) unit,
                # however, counterterm diagram evaluates ~k^2 P_L or ~k^4 P_L so we need additionally convert k from 1/Mpc to h/Mpc unit here.
                # Skipped when rescale_counterterms=False (pt=False/_call_direct()): eval_pell_from_raw_params()'s
                # get_bias_coeff(..., h=h_rescale) already applies this same h-rescaling internally -- applying it
                # here too would double-count it.
                c0, c2, c4, c6 = c0 / h**2, c2 / h**2, c4 / h**2, c6 / h**2
                cnlo = cnlo / h**4
                # Same story for the stochastic terms, which the PX_ell() splines emit as
                # k_Mpc^0, k_Mpc^2 and k_Mpc^4 columns converted to (Mpc/h)^3, i.e. carrying h^3, h^5 and h^7.
                NP0 = NP0 / h**3
                NP20, NP22 = NP20 / h**5, NP22 / h**5
                NP4 = NP4 / h**7
            # rescale_counterterms=False (pt=False/_call_direct()): PTEmu.Pell() adds its
            # stochastic term (P2d_stoch) *outside* the spline, i.e. already in (Mpc/h)^3 units,
            # so NP0/NP20/NP22 must be passed unscaled -- unlike the counterterms, whose h^2/h^4
            # comes from the Pctr_* spline columns.
        canonical_params = dict(b1=b1, b2=b2, g2=g2, g21=g21, c0=c0, c2=c2, c4=c4, cnlo=cnlo, NP0=NP0, NP20=NP20, NP22=NP22, c6=c6, NP4=NP4)
        return canonical_params

    def tree_flatten(self):
        return [self.poles], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.poles = children[0]
        return obj


def _comet_bispectrum_setup(md):
    """Select comet's EFT bispectrum counterterms: the IvaPhiNis ones, Z1 -> Z1 - cB1 k^2 mu^2 - cB2 k^2 mu^4
    (comet's default is EggLeeSco's single cnloB).  VDG_infty has no bispectrum counterterm."""
    if 'EFT' in md.model:
        md.change_cnloB_type('IvaPhiNis')


def _comet_bispectrum_diagrams(md):
    """The diagrams of ``BX_ell_Sugi`` for *md*'s model and counterterms, and the coefficient of each.

    Read off comet's ``BispectrumNum`` tables, so they follow its model and counterterm choice.  The
    coefficient of a diagram is a tuple of terms, each a tuple of comet's coefficient factors ('b1',
    'cB1', 'NP0', '1/nbar', ...) to be multiplied.  ``Bnoise_NP0b1*`` has the same kernel as its
    ``Bnoise_MB0b1*`` partner, so it is folded into it: one column, coefficient (MB0 + NP0) b1 ...
    For VDG_infty this is the 14 diagrams of the former hard-coded list, in the same order.
    """
    bispectrum = md.BispNum
    names = list(bispectrum.tree_diagrams + bispectrum.stoch_diagrams)
    terms = {name: [bispectrum._diagram_factors_of(name)] for name in names}
    for name in list(names):
        partner = name.replace('NP0b1', 'MB0b1')
        if partner != name and partner in terms:
            terms[partner] += terms.pop(name)
            names.remove(name)
    return tuple(names), tuple(tuple(terms[name]) for name in names)


def _comet_bispectrum_coeffs(diagram_terms, values):
    """Coefficients of the diagrams (see :func:`_comet_bispectrum_diagrams`), from the factor *values*."""
    coeffs = []
    for terms in diagram_terms:
        coeff = 0.
        for factors in terms:
            product = 1.
            for factor in factors:
                product = product * values[factor]
            coeff = coeff + product
        coeffs.append(jnp.asarray(coeff))
    return jnp.stack(coeffs)


class COMETPTSpectrum3Poles(Calculator):

    @classmethod
    def propose_params(cls, tracers=None, model='VDG_infty'):
        params = []
        if 'VDG' in model:
            avir = Parameter('avir', value=0.0, prior=dict(limits=[0.0, 20.0]),
                             ref=dict(dist='norm', loc=0.0, scale=1.0, limits=(0.0, 20.0)), latex=R'a^B_{\mathrm{vir}}')
            params += [avir]
        return propose_params_multitracer(params, tracers)

    @classmethod
    def training_ranges(cls, model='VDG_infty', basis='cosmo'):
        """Return the comet emulator's training ranges as ``{parameter name: (low, high)}``:
        ``basis='cosmo'`` for desilike cosmological parameter names, ``'emulator'`` for native
        comet names and units; see :func:`_comet_training_ranges`."""
        return _comet_training_ranges(model=model, basis=basis)

    @classmethod
    def truncate_priors(cls, params, model='VDG_infty'):
        """Intersect each parameter's prior in *params* (in place) with the comet training
        ranges, and return *params*; see :func:`_comet_truncate_priors`."""
        return _comet_truncate_priors(params, model=model)

    def __init__(self, z=1.0, k=None, ells=None, tracers=None, cosmo=None, fiducial='DESI', model='VDG_infty', params=None, quad_deg=(7, 20, 5), mu12_transform='k3', backend='jax',
                 redshift_smearing=None, s_ratio='sigma8', clip=True):
        vc = self.propose_params(tracers=tracers, model=model)
        if params is not None:
            vc = vc + VariableCollection(params)
        assign_params(self, vc, tracers)
        # out-of-training-range violation, read by the Posterior (hard or soft wall)
        self.training_range = _comet_training_constraints(tracers, 'spectrum3', model=model)
        self.z = float(z)
        if k is None:
            k = np.column_stack([np.linspace(0.01, 0.1, 11)] * 2)
        self.k = np.atleast_2d(np.asarray(k, dtype='f8'))
        if ells is None:
            ells = ((0, 0, 0), (2, 0, 2))
        self.ells = tuple(tuple(int(e) for e in ell) for ell in ells)
        self.cosmo = _comet_setup_cosmo(cosmo, fiducial)  # Calculator dep; _trace_graph discovers it from __dict__
        self._backend = backend
        if backend == 'numpy':
            self._is_external = True
        self.redshift_smearing = _comet_redshift_smearing(redshift_smearing, tracers=tracers, backend=backend)

    def __post_init__(self, z=1.0, k=None, ells=None, tracers=None, fiducial='DESI', model='VDG_infty', params=None, quad_deg=(7, 20, 5), mu12_transform='k3',
                      redshift_smearing=None, s_ratio='sigma8', clip=True, **kwargs):
        _comet_register_cosmo_requirements(self.cosmo)
        self._use_mpc = False
        self._model = model
        self._s_ratio = s_ratio   # checked by _comet_s_ratio_radius, below
        self._de_model, self._md, self._fid_comet, self._cosmo_fid = _comet_setup_fiducial(
            self.cosmo, self.z, model, fiducial, use_mpc=self._use_mpc, backend=self._backend, clip=clip)
        _comet_bispectrum_setup(self._md)
        # The table's diagrams and their coefficients, read by COMETTracerSpectrum3Poles.
        self._diagrams, self._diagram_terms = _comet_bispectrum_diagrams(self._md)
        _comet_warn_prior_ranges(self.cosmo, self._md.params_ranges)
        # Reference sigma8 for the physical-basis rescaling S = sigma8(z)/sigma8_ref(z), taken
        # from comet's own emulated linear P(k) so that S carries the full transfer-function
        # shape response.  Computed once here (concrete, never traced).
        self._sigma_ref_fid = _comet_sigma_ref_fid(self._md, self._s_ratio, self._fid_comet, self.z, self._de_model)
        self.quad_deg = tuple(quad_deg)
        self.mu12_transform = mu12_transform

    def __call__(self):
        _use_jax = (self._backend == 'jax')
        xp = jnp if _use_jax else np
        _wrap = jnp.asarray if _use_jax else float
        params = {k: _wrap(v) for k, v in _cosmo_to_comet(self.cosmo).items()}
        params['z'] = float(self.z)
        avir = self.avir.value if 'VDG' in self._model else None
        md = self._md
        cosmo_base = _comet_params_to_cosmology(params, self.z, self._de_model, backend=self._backend)

        qpar, qper = _comet_ap_params(cosmo_base, self._cosmo_fid, self.z, use_mpc=self._use_mpc, xp=xp)
        f = _comet_growth_rate(cosmo_base, self.z, xp=xp)
        self.qpar, self.qper, self.f, self.h = qpar, qper, f, self.cosmo['h']

        if avir is not None:
            params['avirB'] = _wrap(avir)
        # Dummy bias and counterterm values: the diagrams are bias-stripped, so they do not depend on them.
        params |= {k: _wrap(v) for k, v in
                   dict(b1=1.0, b2=0.0, g2=0.0, NP0=0.0, NB0=0.0, MB0=0.0, cB1=0.0, cB2=0.0).items()}
        diagrams = list(self._diagrams)
        parts = md.BX_ell_Sugi(self.k, params, ell=list(self.ells), X_list=diagrams,
                                de_model=self._de_model, q_tr_lo=(qper, qpar),
                                quad_deg=self.quad_deg, mu12_transform=self.mu12_transform,
                                **_comet_extra_damping_kwargs(_comet_spectrum3_extra_damping(self.redshift_smearing)))
        # With X_list provided, parts = {(l1,l2,L): ndarray(npair, ndiag)} (nparams=1 already squeezed).
        # Build table of shape (ndiag, nell, npair).
        self.table = xp.stack(
            [xp.stack([xp.asarray(parts[ll])[:, ix] for ll in self.ells], axis=0) for ix in range(len(diagrams))], axis=0)
        self.h = self.cosmo['h']
        # Physical-basis amplitude rescaling from the linear P(k) the emulator has just produced
        # -- no second evaluation.  Replaces sqrt(As/As_fid) * D/D_fid, which is the same quantity
        # only at fixed transfer function: that misses the shape response and is off by 6.6% at
        # 1 sigma in omega_cdm.
        self.A = _comet_amplitude(md, self._s_ratio, self.cosmo['h'], self._use_mpc, self._sigma_ref_fid)
        # PTEmu clipped its GP inputs (clip=True, the default) or extrapolated (clip=False): the outputs are finite outside the training domain; the
        # distances outside are the `training_range` Constraints, hard or soft walls in the Posterior.
        # The numpy (external) path still masks to NaN.
        violation = _comet_range_violation(md, self.training_range, params, xp=xp)
        if not _use_jax:
            self.table, self.qpar, self.qper, self.A, self.f = [xp.where(violation == 0., value, xp.nan)
                                                                  for value in (self.table, self.qpar, self.qper, self.A, self.f)]
        if _use_jax:
            md.clear_jax_state()

    def tree_flatten(self):
        children = [self.qpar, self.qper, self.table, self.f, self.A, self.h]
        auw = {'z': self.z, 'k': self.k, 'ells': self.ells}
        return children, auw

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.qpar, obj.qper, obj.table, obj.f, obj.A, obj.h = children
        obj.z = aux['z']
        obj.k = aux['k']
        obj.ells = aux['ells']
        return obj


class COMETTracerSpectrum3Poles(Calculator):

    # Parameters the 3Poles instance actually carries (the `relevant` subset selected by
    # propose_params).  Passed as only= to the 2Poles _get_canonical_params call so that
    # g() silently returns 0 for all other 2Poles-specific params (counterterms, g21, etc.)
    # that are intentionally absent from the 3Poles instance.
    _CANONICAL_PARAMS_2P_ONLY = frozenset({'b1', 'b2', 'g2', 'bG2', 'b1t', 'b2t', 'b4t', 'b2d', 'bk2', 'NP0', 'SN0'})
    # Physical bases: the pair noise N^P_0 is the power spectrum's sn0 (one parameter in a joint P + B fit), and the constant
    # N^B_0 is sn0b, the free A_shot (as FOLPSTracerSpectrum3Poles); the EFT counterterms cB1 / cB2 are FOLPSD's c1 / c2.
    _PHYSICAL_NAME_OVERRIDES = {'NB0': 'sn0b', 'cB1': 'c1', 'cB2': 'c2'}
    # FOLPSD's normalization of its physical c1 / c2: c / k_NL^2, k_NL in h/Mpc.
    _KNL = 0.3

    @classmethod
    def propose_params(cls, tracers=None, prior_basis='EggScoSmi+Comet', model='VDG_infty',
                       conventions=None):
        comet_conventions = _comet_conventions(conventions)
        # Both naming conventions: comet's native names and, in the physical bases, FOLPSD's
        # ('b2' doubles as comet's own b2 and the renamed b2d).  b3/btd is not needed at tree level.
        relevant = ['b1', 'b2', 'g2', 'bG2', 'b1t', 'b2t', 'b4t', 'b2d', 'bk2', 'bs',
                    'NP0', 'SN0', 'sn0', 'avir']
        params = COMETTracerSpectrum2Poles.propose_params(tracers=tracers, prior_basis=prior_basis, model=model, conventions=conventions).select(basename=relevant)
        extra = []
        if 'physical' in prior_basis:
            extra += [
                # The bispectrum constant N^B_0 is a free A_shot ~ N(0, 2), sn0b, not tied to SN_0^2 (as FOLPSD and the
                # VDG-paper choice of the COMET team); the pair noise N^P_0 is the power spectrum's sn0.
                Parameter('snb0', value=0.0, prior=dict(dist='norm', loc=0.0, scale=1.), ref=dict(dist='norm', loc=0.0, scale=1.), latex=R'M^B_{0}'),
                Parameter('sn0b', value=0.0, prior=dict(dist='norm', loc=0.0, scale=2.), ref=dict(dist='norm', loc=0.0, scale=1.), latex=R'A_{\mathrm{shot}}'),
            ]
        else:
            extra += [
                Parameter('NB0', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=0.1), latex=R'N^B_{0}'),
                Parameter('MB0', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=0.1), latex=R'M^B_{0}'),
            ]
        if 'EFT' in model:
            # comet's IvaPhiNis counterterms, Z1 -> Z1 - cB1 k^2 mu^2 - cB2 k^2 mu^4 (see _comet_bispectrum_setup).
            if 'physical' in prior_basis:
                # FOLPSD's c1 / c2, with its priors and normalization (c2 fixed, as there).
                extra += [
                    Parameter('c1', value=0.0, prior=dict(dist='norm', loc=0.0, scale=2.), ref=dict(dist='norm', loc=0.0, scale=1.), latex=R'c_1'),
                    Parameter('c2', value=0.0, fixed=True, prior=dict(dist='norm', loc=0.0, scale=20.), ref=dict(dist='norm', loc=0.0, scale=1.), latex=R'c_2'),
                ]
            else:
                extra += [
                    Parameter('cB1', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=1.), latex=R'c^B_1'),
                    Parameter('cB2', value=0.0, prior=None, ref=dict(dist='norm', loc=0.0, scale=1.), latex=R'c^B_2'),
                ]
        extra = propose_params_multitracer(extra, tracers)
        return params + extra

    @classmethod
    def training_ranges(cls, model='VDG_infty', basis='cosmo'):
        """Return the comet emulator's training ranges as ``{parameter name: (low, high)}``:
        ``basis='cosmo'`` for desilike cosmological parameter names, ``'emulator'`` for native
        comet names and units; see :func:`_comet_training_ranges`."""
        return _comet_training_ranges(model=model, basis=basis)

    @classmethod
    def truncate_priors(cls, params, model='VDG_infty'):
        """Intersect each parameter's prior in *params* (in place) with the comet training
        ranges, and return *params*; see :func:`_comet_truncate_priors`."""
        return _comet_truncate_priors(params, model=model)

    def __init__(self, z=None, k=None, pt=None, cosmo=None, fiducial='DESI', ells=None, tracers=None, model='VDG_infty', prior_basis='EggScoSmi+Comet', fsat=None, sigv=None, rvir=None, nbar=1e-4, params=None, quad_deg=(7, 20, 5), mu12_transform='k3', backend='jax',
                 redshift_smearing=None, conventions=None, clip=True):
        vc = type(self).propose_params(tracers=tracers, prior_basis=prior_basis, model=model,
                                       conventions=conventions)
        if params is not None:
            vc = vc + VariableCollection(params)
        # avir is owned by the PT (or, when pt=False below, by this calculator itself); the EFT counterterms are
        # always this calculator's, since the PT's diagrams are bias-stripped.
        avir_vc = vc.select(basename='avir')
        assign_params(self, vc - avir_vc, tracers)
        self._prior_basis = prior_basis
        self._direct = (pt is False)
        self._backend = backend
        if self._direct:
            # No separate PT calculator dependency: own the cosmology dep directly
            # and evaluate comet's Bell_Sugi() (monolithic, bias-combined) in
            # __call__, instead of sharing BX_ell_Sugi()'s decomposed table + a
            # coeff/einsum recombination -- see _call_direct(). avir is then
            # owned by *this* calculator (there is no PT to route it to).
            if len(avir_vc):
                assign_params(self, avir_vc, tracers)
            # out-of-training-range violation, read by the Posterior (hard or soft wall)
            self.training_range = _comet_training_constraints(tracers, 'spectrum3', model=model)
            self.cosmo = _comet_setup_cosmo(cosmo, fiducial)  # Calculator dep; _trace_graph discovers it from __dict__
            self.pt = None
            if backend == 'numpy':
                self._is_external = True
            self.redshift_smearing = _comet_redshift_smearing(redshift_smearing, tracers=tracers, backend=backend)
        else:
            if pt is None:
                pt = COMETPTSpectrum3Poles(tracers=tracers, model=model, params=avir_vc if len(avir_vc) else None, backend=backend, clip=clip)
            self.pt = pt
            # The damping rides comet's own angular quadrature, inside BX_ell_Sugi(), so the PT
            # is what applies it -- but the node is held here too, so that logvsmear sits at
            # the same depth as for the FOLPS classes; see COMETTracerSpectrum2Poles.
            self.redshift_smearing = _comet_redshift_smearing(redshift_smearing, tracers=tracers, backend=backend)
            pt_kwargs = {name: value for name, value in dict(z=z, cosmo=cosmo, redshift_smearing=self.redshift_smearing).items() if value is not None}
            self.pt.update(**pt_kwargs, k=k, ells=ells, tracers=tracers, fiducial=fiducial, model=model, quad_deg=quad_deg, mu12_transform=mu12_transform)

    def __post_init__(self, z=None, k=None, pt=None, cosmo=None, fiducial='DESI', ells=None, tracers=None, model='VDG_infty', prior_basis='EggScoSmi+Comet', fsat=None, sigv=None, rvir=None, nbar=1e-4, params=None, quad_deg=(7, 20, 5), mu12_transform='k3',
                      redshift_smearing=None, conventions=None, clip=True, **kwargs):
        if self._direct:
            _comet_register_cosmo_requirements(self.cosmo)
        self._comet_conventions = _comet_conventions(conventions)
        self._s_ratio = 'sigma8'   # the pt=False path's amplitude ratio; the PT path uses its PT's
        self._nbar = float(nbar)
        settings = get_physical_stochastic_settings()
        self._fsat = float(fsat) if fsat is not None else settings['fsat']
        self._sigv = float(sigv) if sigv is not None else settings['sigv']
        self._rvir = float(rvir) if rvir is not None else settings['rvir']
        self._model = model
        if self._direct:
            self.z = float(1.0 if z is None else z)
            self.k = np.atleast_2d(np.asarray(np.column_stack([np.linspace(0.01, 0.1, 11)] * 2) if k is None else k, dtype='f8'))
            self.ells = tuple(tuple(int(e) for e in ell) for ell in (((0, 0, 0), (2, 0, 2)) if ells is None else ells))
            self._use_mpc = False
            self._de_model, self._md, self._fid_comet, self._cosmo_fid = _comet_setup_fiducial(
                self.cosmo, self.z, model, fiducial, use_mpc=self._use_mpc, backend=self._backend, clip=clip)
            _comet_bispectrum_setup(self._md)
            _comet_warn_prior_ranges(self.cosmo, self._md.params_ranges)
            # Reference sigma8 for the physical-basis rescaling S = sigma8(z)/sigma8_ref(z), taken
            # from comet's own emulated linear P(k) so that S carries the full transfer-function
            # shape response.  Computed once here (concrete, never traced).
            self._sigma_ref_fid = _comet_sigma_ref_fid(self._md, self._s_ratio, self._fid_comet, self.z, self._de_model)
            self.quad_deg = tuple(quad_deg)
            self.mu12_transform = mu12_transform
        else:
            self.k = self.pt.k
            self.ells = self.pt.ells
            # Coefficients of the PT table's diagrams (static), see _comet_bispectrum_diagrams.
            self._diagram_terms = self.pt._diagram_terms

    def __call__(self):
        if self._direct:
            return self._call_direct()
        params = self._get_canonical_params()
        # NP0, NB0 and MB0 are already divided by nbar (resp. nbar^2).
        coeff = _comet_bispectrum_coeffs(self._diagram_terms, params | {'1/nbar': 1.0})
        self.poles = jnp.einsum('b,blk->lk', coeff, self.pt.table)
        return self.poles

    def _call_direct(self):
        """pt=False path: PTEmu.Bell_Sugi() (monolithic, bias-combined -- no
        BX_ell_Sugi() diagram decomposition) evaluated directly from this
        calculator's own cosmology dep -- see COMETTracerSpectrum2Poles._call_direct()."""
        _use_jax = (self._backend == 'jax')
        xp = jnp if _use_jax else np
        _wrap = jnp.asarray if _use_jax else np.asarray
        cosmo_params = {k: _wrap(v) for k, v in _cosmo_to_comet(self.cosmo).items()}
        avir = self.avir.value if 'VDG' in self._model else None
        md = self._md
        cosmo_base = _comet_params_to_cosmology(cosmo_params, self.z, self._de_model, backend=self._backend)
        qpar, qper = _comet_ap_params(cosmo_base, self._cosmo_fid, self.z, use_mpc=self._use_mpc, xp=xp)
        f = _comet_growth_rate(cosmo_base, self.z, xp=xp)
        self.qpar, self.qper, self.f, self.h = qpar, qper, f, self.cosmo['h']

        # rescale_counterterms=True (default): NP0/NB0/MB0 are nbar-normalised but NOT
        # h³-rescaled (no h-rescaling comment on these in _get_canonical_params applies
        # to bispectrum params), ready to pass directly to PTEmu.Bell_Sugi() which
        # uses them as-is (PTEmu.nbar = 1.0 so its internal 1/nbar division is a no-op).
        # A must be known before _get_canonical_params(), which rescales the bias by it, so on the
        # direct paths the linear spectrum is evaluated first (sigmaR_fixed does that itself);
        # the pt paths can instead reuse the Pk_lin their table call has already produced.
        self.A = _comet_amplitude_fixed(self._md, self._s_ratio, cosmo_params, self.z, self._de_model,
                                        self._use_mpc, self._sigma_ref_fid)
        canonical = self._get_canonical_params()
        bell_params = dict(cosmo_params.items())
        bell_params['z'] = float(self.z)
        for name in ('b1', 'b2', 'g2', 'NP0', 'NB0', 'MB0', 'cB1', 'cB2'):
            bell_params[name] = _wrap(canonical[name])
        if avir is not None:
            bell_params['avirB'] = _wrap(avir)

        parts = md.Bell_Sugi(self.k, bell_params, ell=list(self.ells),
                             de_model=self._de_model, q_tr_lo=(self.qper, self.qpar),
                             quad_deg=self.quad_deg, mu12_transform=self.mu12_transform,
                             **_comet_extra_damping_kwargs(_comet_spectrum3_extra_damping(self.redshift_smearing)))
        # JAX path returns {ll: jnp(npair,)} (squeezed); numpy path returns {ll: ndarray(npair,1)};
        # xp.squeeze handles both shapes uniformly.
        self.poles = xp.stack([xp.squeeze(xp.asarray(parts[ll])) for ll in self.ells], axis=0)
        # PTEmu clipped its GP inputs (clip=True, the default) or extrapolated (clip=False): the outputs are finite outside the training domain; the
        # distances outside are the `training_range` Constraints, hard or soft walls in the Posterior.
        # The numpy (external) path still masks to NaN.
        violation = _comet_range_violation(md, self.training_range, cosmo_params, xp=xp)
        if not _use_jax:
            self.poles, self.qpar, self.qper, self.A, self.f = [xp.where(violation == 0., value, xp.nan)
                                                                  for value in (self.poles, self.qpar, self.qper, self.A, self.f)]
        if _use_jax:
            md.clear_jax_state()
        return self.poles

    def _get_canonical_params(self, rescale_counterterms=True, only=None):
        pt = self.pt if self.pt is not None else self  # pt=False: read qper/qpar/A off self
        params = COMETTracerSpectrum2Poles._get_canonical_params(  # type: ignore
            self, rescale_counterterms=rescale_counterterms, only=self._CANONICAL_PARAMS_2P_ONLY)

        _only = None if only is None else frozenset(only)

        def g(name):
            # `name` is comet's canonical name; the physical bases expose FOLPSD's.
            param = getattr(self, _comet_physical_name(name, self._prior_basis, self._PHYSICAL_NAME_OVERRIDES), None)
            if param is None:
                if _only is not None and name not in _only:
                    return 0.0
                raise AttributeError(
                    f'{type(self).__name__}._get_canonical_params: parameter {name!r} not found; '
                    f'pass only= with the names of params expected to be present')
            return param.value

        # The pair noise is the power spectrum's constant shot noise: SN0 in the native DESIct basis (comet's DESIct sets
        # NP0 = SN0), NP0 otherwise (sn0 in the physical bases).  No h**3 normalization needed here (unlike 2Poles).
        native_desict = 'physical' not in self._prior_basis and self._prior_basis.split('+')[1] == 'DESIct'
        NP0 = g('SN0' if native_desict else 'NP0')
        NB0 = g('NB0')
        MB0 = g('MB0')
        A_AP = 1. / (pt.qper**2 * pt.qpar) if 'aap' in self._prior_basis else 1.
        if 'physical' in self._prior_basis:
            # Both conventions carry a single f mu^2 N^P_0 in the bispectrum pair noise, so
            # there is nothing left to switch on here. The prior document (TG_2pt3pt_priors),
            # following eq. 3.14 of 2110.10161, writes
            # B_shot/nbar (b1 + 2 SN_0 nbar / B_shot f mu^2) Z_1 P + cycl. + SN_0^2, with an
            # explicit factor 2 that this branch used to reproduce. The 2 fails the Poisson
            # limit: a coincident pair is a single object, whose redshift-space phase is
            # exp[-i(k2 + k3).s] with (k2 + k3).zhat = -k1 mu1, so it carries one power of the
            # velocity, not two, and the term has to reduce to Z_1^2 P / nbar at B_shot = 1,
            # SN_0 nbar = 1. comet never had the 2; FolpsD dropped it in b9e1ebf.
            # N^B_0 is a 1/nbar^2 quantity, so it carries the AP volume factor squared, unlike
            # the 1/nbar quantities NP0 and MB0. comet's own `_rescale_params` does the same
            # (`NB0 /= Aap**2`).
            NP0, NB0, MB0 = NP0 / A_AP, NB0 / A_AP**2, MB0 / A_AP
        # EFT counterterms (IvaPhiNis), in (Mpc/h)^2: comet evaluates them on the k it is given, so no h-rescaling.
        cB1, cB2 = 0.0, 0.0
        if 'EFT' in self._model:
            cB1, cB2 = g('cB1'), g('cB2')
            if 'physical' in self._prior_basis:
                # FOLPSD's c1 / c2, with its normalization (FOLPSTracerSpectrum3Poles): c / k_NL^2 / (A^2 A_AP).
                cB1, cB2 = (value / self._KNL**2 / (pt.A**2 * A_AP) for value in (cB1, cB2))
        # nbar normalization is needed for the BX_ell_Sugi()-decomposed path (its diagrams
        # are nbar-bare), but skipped for the direct/pt=False path (rescale_counterterms=False):
        # eval_bell_sugi_from_raw_params()'s bell_sugi()/project_sugi() apply 1/nbar/1/nbar**2
        # internally given the *raw* nbar, so applying it here too would double-count it.
        if rescale_counterterms:
            NP0, NB0, MB0 = NP0 / self._nbar, NB0 / self._nbar**2, MB0 / self._nbar
        return params | dict(NP0=NP0, NB0=NB0, MB0=MB0, cB1=cB1, cB2=cB2)

    def tree_flatten(self):
        return [self.poles], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.poles = children[0]
        return obj


# ── the exact-scaling emulators ───────────────────────────────────────────────
#
# Full-shape emulators that know what their theory knows.
#
# A plain Taylor expansion of a FOLPSD pt over ``(w0_fld, wa_fld, logA)`` fails badly -- measured
# raw dchi2 ~ 1e4 of the lrg mock covariance across the (w0, wa) plane -- and no amount of extra
# nodes fixes it cheaply, because the dependence is not polynomial. But it is not arbitrary
# either: those three parameters reach the one-loop tables only through four background scalars,
#
# - the amplitude, through :math:`\sigma_8(z)`: every loop column is homogeneous in the linear-pk
#   amplitude (loop terms as :math:`A^2`, ``pk_l`` and the :math:`\sigma^2`-type scalars as
#   :math:`A`, ``kTout`` and ``Fkoverf0`` not at all -- measured integer to 1e-13);
# - the growth rate :math:`f`, which the tables are invariant under at fixed :math:`f_k/f_0` shape;
# - Alcock-Paczynski, through :math:`(q_\parallel, q_\perp)`, closed-form in the AP grid.
#
# So they can be divided out at fit time and put back exactly at prediction, leaving the grid to
# expand only the shape parameters. That is :class:`FOLPSDEmulator`: three hooks, no new
# machinery. Validated in the previous framework to raw dchi2 ~ 1e-5 over the same plane.
#
#     from desilike.emulators import Emulator
#     FOLPSDEmulator
#
#     emu = Emulator(pt, space, cls=FOLPSDEmulator)
#     emu.train(budget=3, checkpoint='pt.npz', chunk='30min')
#     fast_pt = emu.to_calculator()
#
# ``h`` is handled by a fourth mechanism, since the dilation it induces is not a scalar factor: the
# tables are dilated back to a reference frame at fit time (:attr:`FOLPSDEmulator.precondition`),
# and the folps-convention nuisances are divided by their dilation powers at run time -- s^2 for
# alpha0/2/4, s^3 and s^5 for the shot terms -- through :meth:`~CalculatorEmulator.emulator_namespace`,
# which is the hook that lets a routing reach outside the state into
# ``combine_bias_terms_spectrum2_poles``.
#
# With that in place ``h`` can be FROZEN as well as preconditioned -- routed exactly, off the grid
# altogether, rather than expanded over.  Measured over h in [0.62, 0.76] at budget 1, that is free:
# median max|dP/P| 7.2e-05 frozen against 6.9e-05 expanded, for one fewer expansion dimension.
#
# None of this is specific to a direct template.  *Which* parameters reach the tables only through
# the scalars, and *how* the scalars are obtained once the emulated pipeline has pruned the template
# away, are both facts about the template, so both are asked of it --
# :meth:`~desilike.theories.galaxy_clustering.template.Spectrum2Template.get_scaling_params` and
# ``get_emulator_cls(quantities='scaling')``.  For a direct template the answers are
# ``(w0_fld, wa_fld, logA)`` and an emulated
# :class:`~desilike.theories.galaxy_clustering.template.ScalingScalars`, since the scalars there
# cost a Boltzmann call.  For a ShapeFit template they are ``(qpar, qper, df, dA)`` and the template
# itself, whose scalars are closed-form: ``df`` scales ``f``, ``f0`` and ``fk`` alike so the
# :math:`f_k/f_0` shape does not move with it, and ``dA`` cancels between ``pk_dd`` and
# :math:`(\sigma_8/\sigma_8^\mathrm{fid})^2`.  That leaves ``dm`` and ``dn`` as the only expanded
# parameters, and no Boltzmann call anywhere.  Measured (``claude_taylor_w0wa/check_shapefit_scaling.py``):
# at budget 0, rms(diff)/rms(ref) 4.1e-16 against the exact pipeline at the corners of the box and
# 3.8e-16 well OUTSIDE it -- the routing is not an interpolation, so it does not degrade with
# distance.


def _compile_scalars(provider):
    """The graph :meth:`_ScaledEmulator.compute_scalars` runs.

    ``(qpar, qper, f, sigma8, fsigma8, sigma_mpc)`` out of any provider that has them.
    ``sigma_mpc`` only exists on a :class:`~desilike.theories.galaxy_clustering.template.ScalingScalars`;
    every other provider is asked for ``sigma8`` in its place, which is what it equals at the
    fiducial ``h``.

    Module level: it takes nothing from the emulator, only the provider it compiles over.
    """
    import jax
    from desilike.base import build

    graph = build(provider, output=lambda provider=provider: (
        provider.qpar, provider.qper, provider.f, provider.sigma8, provider.fsigma8,
        # only a ScalingScalars has these two.  A template's scalars are closed-form, so it is
        # never preconditioned and never asked for either: `sigma_mpc` is `sigma8` at the
        # fiducial h, and its own fiducial h is the h that gives a dilation of exactly 1.
        getattr(provider, 'sigma_mpc', provider.sigma8),
        getattr(provider, 'h', provider._fiducial.h)))
    # `return_derived`, because the provider carries the derived cosmology parameters (sigma8_m,
    # Omega_m, rs_drag, ...) and the pt emulator cannot: they are functions of the whole parameter
    # set, including the ones the routing takes off the grid, so interpolating them over that grid
    # freezes them in exactly those directions. Computed here they are exact, at no extra cost --
    # the provider is evaluated for the scalars anyway.
    # jitted: the analytic core walks a cosmoprimo background, which is many small JAX ops --
    # ~0.5 s dispatched one by one against ~0.5 ms traced.  `set_grid_axes` alone calls this
    # 128 times.
    jitted = jax.jit(lambda params: graph(params, return_derived=True))
    jitted.params = graph.params
    return jitted


class _ScaledEmulator(CalculatorEmulator):
    r"""Emulate a FOLPSD pt with the background scalars routed exactly.

    Parameters
    ----------
    calculator : FOLPSPTSpectrum2Poles
        Emulated through its pytree state, as any calculator is.
    space : Space
        Where accuracy is required. It must still cover the frozen parameters -- they leave the
        grid, not the problem, and the scalar provider is queried at their actual values.
    frozen : tuple, default=None
        The parameters routed exactly, which therefore cost no nodes. Being exact, they are also
        unbounded: the routing is not an interpolation, so they may be varied outside the box.

        The template's own declaration by default
        (:meth:`~desilike.theories.galaxy_clustering.template.Spectrum2Template.get_scaling_params`),
        since which parameters reach the tables only through the scalars is a fact about the
        template and not about emulation: ``(w0_fld, wa_fld, logA)`` for a direct template,
        ``(qpar, qper, df, dA)`` for a ShapeFit one.
    scalars : Calculator, default=None
        Provides :math:`(q_\parallel, q_\perp, f, \sigma_8, f\sigma_8)` at run time. Taken
        from the template by default, in whichever of the two ways it asks for -- see
        ``get_emulator_cls(quantities='scaling')``:

        - closed-form scalars (ShapeFit, BAO, fixed): the template itself, run exactly. Nothing
          is fitted and nothing is approximated.
        - scalars needing the cosmology (direct): a
          :class:`~desilike.theories.galaxy_clustering.template.ScalingScalars`, read at deployment off the pipeline's own cosmology
          (``to_calculator(cosmology='pipeline')``: one cosmology, emulated, shared by every tracer), or off the cosmology emulator
          :meth:`train` embeds (``cosmology='embedded'``) -- left on an exact cosmology every prediction would pay for a Boltzmann
          call, which is the cost the pt emulator exists to remove.

    """
    #: Parameters kept on the grid but with an analytic baseline divided out first. Empty here:
    #: only the power-spectrum pt has one, and `compute` must stay usable by the others.
    precondition = ()
    #: Default budget of the cosmology emulator :meth:`train` embeds (``scalars_budget``).
    _scalars_budget = 2
    #: What the state of a routed emulator means, for a cache keyed on it: since 2026-12-05 the run-time scalars come from a cosmology
    #: (the pipeline's, or an embedded emulator of it), and no longer from a fitted ScalingScalarsEmulator, which a file may still carry.
    _emulator_cache_tag = 'scalars-from-cosmology-v1'
    def __init__(self, calculator, space, frozen=None, scalars=None, **options):
        template = calculator.template
        # The template is the only place that knows which parameters reach the tables through the
        # scalars alone: it is a statement about what its parameters do, not about emulation.
        self.frozen = tuple(frozen if frozen is not None else template.get_scaling_params())
        # How the run-time scalars are obtained, which only the template can say: a class is the calculator carrying them, on the
        # cosmology; None means the template computes them in closed form, and is simply run.
        self._scalars_cls = template.get_emulator_cls(quantities='scaling')
        # What the caller supplied, kept so `train` knows not to build one of its own; the embedded cosmology emulator `train` builds
        # (its state), with what rebuilds the provider on it; how the last deployment reads the scalars (see `to_calculator`).
        self.input_scalars, self._state_cosmology, self._scalars_anchors, self._deployed_cosmology = scalars, None, None, None
        CalculatorEmulator.__init__(self, calculator, space, **options)
        # A supplied provider is a calculator already, so its graph can be compiled now: `build`
        # has run the pipeline's `__post_init__`, which is what a provider needs to exist against.
        # Otherwise `train` builds it -- from the template, or from the provider it fits.
        self.graph_scalars = _compile_scalars(scalars) if scalars is not None else None
        # `build` ran the pipeline to trace it, so the calculator carries real state here and the
        # routing's constants can be read off it once -- rather than on the first `compute`,
        # which a training restored entirely from a checkpoint never reaches.
        import jax

        # `self.calculator`, not the argument: `CalculatorEmulator.__init__` emulates a *copy*
        # (so that tracing the tree does not supersede a graph the caller already built on it),
        # and it is that copy `build` ran.  The argument was never called, so its state is
        # whatever it held before -- for a FOLPS pt, no `table` at all.
        children = jax.tree_util.tree_leaves(self.calculator.tree_flatten()[0])
        self._set_fiducial(
            {name: np.asarray(leaf) for name, leaf in zip(self.children_leafnames, children)},
            {param.name: param.value for param in self.graph.params if not param.derived})
        # Resolve the preconditioning against the space, shadowing the class attribute.  A
        # template that does not vary `h` has none to precondition, and leaving the class value
        # standing is not merely wasteful: `emulator_namespace` reads the parameter, which is a
        # KeyError at the first prediction of an emulated ShapeFit or BAO pt.  Matched by
        # QUANTITY, not by name: a pipeline varying `H0` preconditions the same dilation, and
        # comparing names would silently switch it off.
        from desilike.theories.primordial_cosmology import find_conflicts

        self.precondition = tuple(name for name in type(self).precondition
                                  if find_conflicts(name, self.space.params))

    def to_calculator(self, calculator=None, center=True, cosmology=None):
        """As the base, plus the run-time scalar provider.

        Parameters
        ----------
        calculator : Calculator, default=None
            As the base. Its template carries the closed-form scalars, and its cosmology the pipeline's.
        center : bool or dict, default=True
            As the base.
        cosmology : str, default=None
            Where scalars needing the cosmology (a direct template) are read: ``'pipeline'``, off a
            :class:`~desilike.theories.galaxy_clustering.template.ScalingScalars` on the cosmology of *calculator*'s template, a node of
            the pipeline evaluated before the deployed object -- one cosmology for every tracer and every other likelihood, which the
            pipeline makes cheap (an emulator of it, or a jax-native engine); ``'embedded'``, off the cosmology emulator :meth:`train`
            embeds. By default the embedded one if there is one, else the pipeline's (:meth:`train` embeds none for a cosmology already
            emulated or jax-native). For closed-form scalars, the template itself is run either way.
        """
        # the deployed-from calculator when the caller named one, this emulator's own otherwise
        # (a live emulator has one; a saved emulator is why `calculator` exists)
        source = calculator if calculator is not None else getattr(self, 'calculator', None)
        template = getattr(source, 'template', None)
        if self.input_scalars is not None or (self._scalars_cls is None and self._scalars_anchors is None):
            # a provider supplied by the caller, already compiled; or closed form: the template, cloned, because that same object stays
            # wired into the caller's pipeline and compiling one calculator twice corrupts the pure_callback layout
            if template is not None and self.graph_scalars is None and self.input_scalars is None:
                self.graph_scalars = _compile_scalars(template.clone())
            self._deployed_cosmology = None
        else:
            if cosmology is None:
                cosmology = 'embedded' if self._state_cosmology is not None else 'pipeline'
            if cosmology not in ('embedded', 'pipeline'):
                raise ValueError(f"cosmology must be 'embedded' or 'pipeline', got {cosmology!r}")
            if cosmology == 'embedded' and self._state_cosmology is None:
                raise ValueError("no embedded cosmology emulator (the cosmology was emulated or jax-native at training): deploy with "
                                 "cosmology='pipeline'")
            if cosmology == 'pipeline' and getattr(template, 'cosmo', None) is None:
                raise ValueError("cosmology='pipeline' reads the scalars off the cosmology of the calculator deployed from: pass it")
            self._deployed_cosmology = cosmology
            self._scalars_template = template
            if self.graph_scalars is None and self._state_cosmology is None:
                # the deployment's own prediction (at the centre) runs outside the pipeline: on a clone of its cosmology, once
                self.graph_scalars = _compile_scalars(self._scalars_provider(template))
        return super().to_calculator(calculator=calculator, center=center)

    def deployment_dependencies(self, calculator=None):
        """``{'scalars': ScalingScalars}`` on the pipeline's cosmology when deployed with ``cosmology='pipeline'``, none otherwise."""
        if self._deployed_cosmology != 'pipeline':
            return {}
        template = self._scalars_template
        return {'scalars': self._scalars_provider(template, cosmo=template.cosmo)}

    def _scalars_provider(self, template, cosmo=None):
        """The calculator carrying the scalars of *template* (see ``get_emulator_cls(quantities='scaling')``), on *cosmo* (default: a
        clone of the template's). Once trained, at the redshift and fiducial it was trained with (the anchors): the template of a
        deployment is the pipeline's, not built yet, so that its redshift and fiducial (set at build) are not there to read."""
        from .template import ScalingScalars
        if self._scalars_anchors is None:
            return (self._scalars_cls or ScalingScalars).calculator_from_template(template, cosmo=cosmo)
        from cosmoprimo import Cosmology
        return ScalingScalars(z=self._scalars_anchors['z'], fiducial=Cosmology.from_state(self._scalars_anchors['fiducial']),
                              cosmo=template.cosmo.clone() if cosmo is None else cosmo,
                              growth_mode=self._scalars_anchors.get('growth_mode', 'ptt_pk'))  # IDE MOD: the template's f definition

    # ── the hooks ─────────────────────────────────────────────────────────────
    def select_params(self, names):
        frozen = [name for name in self.frozen if name in names]
        template = type(self.calculator.template).__name__
        expanded = [name for name in names if name not in frozen]
        if not expanded:
            # The opposite degenerate case, which a template with no shape parameters of its own
            # reaches: everything is routed, so there is nothing left to interpolate and the pt
            # is a single evaluation.  `Emulator.__init__` would raise `select_params left
            # nothing to expand`; say what it means here instead.
            raise ValueError(
                f'{template} routes every parameter of the space ({list(names)}) exactly, so '
                f'there is nothing left to expand: the pt is one evaluation, and caching it is '
                f'what you want rather than emulating it.')
        return expanded

    # ── the training nodes ────────────────────────────────────────────────────
    def training_values(self, outputs, derived, params):
        """The calculator's outputs at a training node, plus what the h preconditioning divides out there: the node's ``h`` and
        ``sigma_mpc`` (under :data:`ANCHOR`), from :meth:`compute_scalars` -- the function :meth:`inverse_transform` multiplies back
        with at prediction, so the two cancel node by node. Exact here: :meth:`train` compiles the un-emulated provider before
        the grid. Added per node rather than in :meth:`transform` so that they are evaluated with the nodes (in parallel) and
        kept in the checkpoint; the transforms consume them and never emit them, so they are not emulated.
        """
        values = super().training_values(outputs, derived, params)
        if self.precondition:
            self.set_graph_scalars()
            scalars = self.compute_scalars(params)
            values[f'{ANCHOR}h'] = np.asarray(scalars['h'], dtype='f8')
            values[f'{ANCHOR}sigma_mpc'] = np.asarray(scalars['sigma_mpc'], dtype='f8')
        return values

    def _preconditioning(self, values, params):
        """``(scale, amplitude)`` of the h preconditioning at a training node: ``s = h / h_fid`` and ``(sigma_mpc / sigma8_fid)^2``,
        from the anchors :meth:`compute` added (from :meth:`compute_scalars` directly for a node that has none, e.g. a checkpoint
        written before they existed). The fixed-Mpc amplitude, not sigma8: see :attr:`FOLPSDEmulator.precondition`."""
        if f'{ANCHOR}h' in values:
            h, sigma_mpc = values[f'{ANCHOR}h'], values[f'{ANCHOR}sigma_mpc']
        else:
            self.set_graph_scalars()
            scalars = self.compute_scalars(params)
            h, sigma_mpc = scalars['h'], scalars['sigma_mpc']
        return h / self._h_fid, (sigma_mpc / self._sigma8_fid)**2

    # ── the run-time scalars ──────────────────────────────────────────────────
    def compute_scalars(self, params):
        r"""``(qpar, qper, f, sigma8, fsigma8, sigma_mpc)`` at ``params``.

        ``sigma_mpc`` is the fixed-Mpc amplitude :math:`\sigma_R(R = 8 h_\mathrm{fid} / h)`, which
        the ``h`` routing needs: the :math:`\sigma_8` window itself moves with :math:`h` and would
        double-count the dilation. It equals ``sigma8`` at the fiducial :math:`h`.

        Only the names the provider knows are passed on: a compiled graph silently ignores the
        rest, and the pt's nuisance parameters are exactly that.
        """
        dependencies = getattr(self, '_dependencies', None) or {}
        if 'scalars' in dependencies:
            # deployed with cosmology='pipeline': computed by the pipeline, off its own cosmology, which also carries the derived
            # cosmology parameters
            provider = dependencies['scalars']
            return {'qpar': provider.qpar, 'qper': provider.qper, 'f': provider.f, 'sigma8': provider.sigma8,
                    'fsigma8': provider.fsigma8, 'sigma_mpc': provider.sigma_mpc, 'h': provider.h}
        graph_scalars = self.get_graph_scalars()
        names = graph_scalars.params.names(derived=False)
        known = {name: value for name, value in params.items() if name in names}
        (qpar, qper, growth, sigma8, fsigma8, sigma_mpc, h), derived = graph_scalars(known)
        scalars = {'qpar': qpar, 'qper': qper, 'f': growth, 'sigma8': sigma8,
                   'fsigma8': fsigma8, 'sigma_mpc': sigma_mpc, 'h': h}
        # under their emulator-side keys, so `inverse_transform` can put them straight over the
        # interpolated ones
        scalars.update({f'{DERIVED}{name}': value for name, value in derived.items()})
        return scalars

    def get_graph_scalars(self):
        """The compiled run-time scalar provider; for a saved emulator, compiled over the cosmology emulator its state carries."""
        if self.graph_scalars is None:
            if self._state_cosmology is None:
                raise ValueError(
                    'no run-time scalar provider: a saved emulator whose scalars are closed-form, or that embeds no cosmology emulator, '
                    'carries none, because a Calculator is not part of the state. Deploy it with `to_calculator(calculator=...)`, or set '
                    '`emulator.graph_scalars` yourself.')
            self.graph_scalars = _compile_scalars(self._embedded_provider())
        return self.graph_scalars

    def _embedded_provider(self):
        """The provider on the embedded cosmology emulator, deployed anew (one deployed cosmology per compiled graph)."""
        from cosmoprimo import Cosmology
        from cosmoprimo.emulators.tools import Emulator as _Emulator
        from .template import ScalingScalars

        cosmo = _Emulator.from_state(self._state_cosmology).to_calculator()
        return ScalingScalars(z=self._scalars_anchors['z'], fiducial=Cosmology.from_state(self._scalars_anchors['fiducial']), cosmo=cosmo,
                              growth_mode=self._scalars_anchors.get('growth_mode', 'ptt_pk'))  # IDE MOD: the template's f definition

    def supplied_derived_names(self):
        """The derived cosmology parameters the run-time provider computes over the full space.

        Not those interpolated over this emulator's grid: the routing takes parameters off it (``w0_fld``, ``wa_fld``, ``logA``), and a
        derived parameter depending on them (``sigma8_m``, ``age``) would be frozen along them. A closed-form provider computes them
        exactly, the embedded cosmology emulator emulates them over the full space; deployed with ``cosmology='pipeline'``, none: the
        pipeline's cosmology computes them.
        """
        if self._deployed_cosmology == 'pipeline':
            return []
        provider_derived = [param.name for param in self.get_graph_scalars().params if param.derived is True and not isinstance(param, Constraint)]
        return [name for name in self.derived_names if name in provider_derived]

    def train(self, *args, scalars_budget=None, **kwargs):
        r"""Train the emulator, and the embedded cosmology emulator the run-time scalars fall back on.

        The routing needs :math:`(q_\parallel, q_\perp, f, \sigma_8, \sigma_\mathrm{Mpc}, h)` at the parameters actually asked for,
        and on an exact cosmology every prediction would pay for a Boltzmann call -- exactly the cost the pt emulator exists to remove.
        Deployed with ``cosmology='pipeline'`` they are read off the pipeline's cosmology, which the pipeline makes cheap; the embedded
        emulator (the cosmology's own class, :meth:`~desilike.theories.primordial_cosmology.CosmoprimoCosmology.get_emulator_cls`, trained
        on the requirements of :class:`~desilike.theories.galaxy_clustering.template.ScalingScalars`, over the full space) is what a
        deployment uses otherwise, and it emulates the derived cosmology parameters with them. None is embedded for a cosmology already
        emulated or jax-native (``get_emulator_cls()`` None), which is cheap as it is. Pass ``scalars=`` to supply your own provider
        instead, and ``scalars_budget`` to set the embedded emulator's resolution.

        A no-op when the template computes its scalars in closed form: there is no Boltzmann
        call to remove, and running the template exactly beats any fit of it.

        On a list (a joint training, see :meth:`~cosmoprimo.emulators.tools.Emulator.train`), ONE cosmology emulator is embedded in all of
        them, trained on the requirements of every provider on one shared clone of the cosmology.
        """
        emulators = list(self) if isinstance(self, (list, tuple)) else [self]
        joint = isinstance(self, (list, tuple))
        for emulator in emulators:
            emulator.set_graph_scalars()
        trained = CalculatorEmulator.train(self, *args, **kwargs)
        providers = [emulator for emulator in emulators if emulator.input_scalars is None and emulator._scalars_cls is not None]
        if providers:
            from desilike.base import Calculator, build
            from ...emulators.api import Emulator as _build

            # each emulator's own calculator, built: the anchors (redshift, fiducial) are set at build, and a copy is not built
            calculators = [emulator.calculator for emulator in providers]
            for emulator, calculator in zip(providers, calculators):
                emulator._scalars_anchors = {'z': float(calculator.template.z), 'fiducial': calculator.template._fiducial.__getstate__(),
                                             'growth_mode': getattr(calculator.template, '_growth_mode', 'ptt_pk')}  # IDE MOD
                emulator._state_cosmology = None
            # one cosmology for all the providers of a joint training: a clone, shared below
            cosmo = calculators[0].template.cosmo.clone()
            if getattr(cosmo, '_emulator', None) is None and cosmo.get_emulator_cls() is not None:
                providers[0].logger.info('training the embedded cosmology emulator, over the full space'
                                         + (f', jointly for {len(providers)} emulators' if joint else ''))
                scalar_providers = [emulator._scalars_cls.calculator_from_template(calculator.template, cosmo=cosmo)
                                    for emulator, calculator in zip(providers, calculators)]

                class _Providers(Calculator):
                    # registers the requirements of every provider on the shared cosmology at build

                    def __init__(self, providers=()):
                        self.providers = list(providers)

                    def __call__(self):
                        return None

                    def tree_flatten(self):
                        return [], {}

                    @classmethod
                    def tree_unflatten(cls, aux, children):
                        return object.__new__(cls)

                build(_Providers(providers=scalar_providers))
                # pinned as the pipeline does (cosmo.desilike.emulators.emulate_cosmology): a build of the cosmology alone starts its
                # registry empty
                cosmo.update(requirements=cosmo.get_requirements())
                # As the tables' training: over the same MPI ranks (else each rank repeats every node), resumable next to its checkpoint
                checkpoint = kwargs.get('checkpoint')
                if checkpoint is not None:
                    checkpoint = f'{checkpoint[0] if joint else checkpoint}.cosmology.npz'
                budget = scalars_budget if scalars_budget is not None else providers[0]._scalars_budget
                cosmology_emulator = _build(cosmo, providers[0].space).train(budget=budget, mpicomm=kwargs.get('mpicomm'),
                                                                              checkpoint=checkpoint)
                state = cosmology_emulator.__getstate__()
                for emulator in providers:
                    emulator._state_cosmology = state
                    emulator.graph_scalars = _compile_scalars(emulator._embedded_provider())
            else:
                # cheap as it is: read off the pipeline's at deployment (see `to_calculator`)
                for emulator in providers:
                    emulator.graph_scalars = None
        return trained

    def set_graph_scalars(self):
        """Compile ``self.graph_scalars`` over the UNemulated provider, if it has none yet.

        Wanted before the training grid, not after: the routing reaches the scalars at
        every node it evaluates, so a provider that only appeared once training was done would be
        too late.  It costs a provider evaluation per node -- which is what the nodes cost anyway
        -- and :meth:`train` replaces it with the fitted one for prediction.
        """
        if self.graph_scalars is not None:
            return
        template = self.calculator.template
        self.graph_scalars = _compile_scalars(template.clone() if self._scalars_cls is None else self._scalars_provider(template))

    def _set_fiducial(self, values, params):
        """Latch what the routing needs, from the state `build` left on the calculator.

        The fiducial normalisation and the fiducial h are constants of the emulator -- the same
        at every node by construction -- so they are read once and kept.  Taking `sigma8_fid` from
        the run-time provider instead would pair two conventions that need not agree.
        """
        self._sigma8_fid = values['sigma8_fid']
        self._h_fid = float(self.calculator.template._fiducial.h)

    # ── state ─────────────────────────────────────────────────────────────────
    def __getstate__(self):
        state = super().__getstate__()
        state['frozen'] = list(self.frozen)
        # resolved against the space at construction, and a loaded emulator has no space to
        # re-derive it from -- while `transform` / `inverse_transform` key off it at every call
        state['precondition'] = list(self.precondition)
        state['sigma8_fid'] = self._sigma8_fid
        # captured at construction, and the h preconditioning needs it at every prediction
        state['h_fid'] = getattr(self, '_h_fid', None)
        # nested: without the provider a loaded emulator cannot predict on its own, since the routing needs the run-time scalars and a
        # Calculator is not part of any state; None when they are read off the pipeline's cosmology (or are closed-form)
        state['emulator_cosmology'] = self._state_cosmology
        state['scalars_anchors'] = self._scalars_anchors
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        self.frozen = tuple(state['frozen'])
        self.precondition = tuple(state['precondition'])
        self._sigma8_fid = state['sigma8_fid']
        self._h_fid = state['h_fid']
        self._layout_cache = self.graph_scalars = self.input_scalars = self._deployed_cosmology = None
        if state.get('emulator_scalars', None) is not None:
            raise ValueError('this emulator embeds a ScalingScalarsEmulator, which no longer exists (its scalars now come from a cosmology, '
                             'the pipeline\'s or an embedded emulator of it): re-train it')
        # No calculator in a saved emulator, so no template to ask: whether its scalars need the cosmology is whether it was given what
        # rebuilds their provider; the embedded cosmology emulator travels in the state, and `compute_scalars` compiles its graph on
        # first use.
        self._scalars_cls = None
        self._state_cosmology = state.get('emulator_cosmology', None)
        self._scalars_anchors = state.get('scalars_anchors', None)

    def _ap_kmu(self, qpar, qper):
        """``(jac, kap, muap)`` on the calculator's own (k, mu) grid.

        Identical for every pt that keeps a distorted grid, so it lives here rather than being
        repeated -- it was, verbatim, in the power-spectrum and fkpt emulators.
        """
        aux = self.aux
        return _ap_k_mu(np.asarray(aux['k'])[:, None], np.asarray(aux['mu']), qpar, qper)

    def transform(self, values, params):
        raise NotImplementedError

    def inverse_transform(self, values, params):
        """Put the true background scalars back, at the parameters actually asked for.

        Shared by the power-spectrum and fkpt routings.  fkpt declares no ``precondition``, so its
        dilation scale is 1 and the q's go in undistorted, and its layout has no ``f`` -- those
        two facts are what the branches below key off, rather than a per-class copy.
        """
        layout = self._layout()
        scalars = self.compute_scalars(params)
        scale = scalars['h'] / self._h_fid if self.precondition else 1.
        # The same function of the parameters as the fit-time divisor, both normalised by the
        # constant sigma8_fid, so the two cancel node by node.  With the h preconditioning that is
        # the fixed-Mpc amplitude, not sigma8: the sigma8 window itself moves with h, and pairing
        # the two conventions leaves exactly (sigma8 / sigma_mpc)^2d -- measured 1.1575 per
        # amplitude degree at h = 0.75, i.e. the whole error the routing had.
        anchor = scalars['sigma_mpc'] if self.precondition else scalars['sigma8']
        amplitude = (anchor / self._sigma8_fid)**2
        # the derived cosmology parameters come from the run-time provider (`compute_scalars`), not from this grid: see `supplied_derived_names`
        out = {}
        children = set(self.children_leafnames)
        for name, value in values.items():
            if name not in children:     # derived entries, and carried scalars (f0_over_f, ...)
                continue
            degree = layout['degrees'].get(name, 0)
            out[name] = value * amplitude**degree if degree else value
        for name in layout.get('f0_entries', ()):
            out[name] = out[name] * scalars['f']
        # The grid q's carry the dilation; the exposed qpar / qper stay at the engine values --
        # the physical_aap normalization reads those, and feeding it dilated q's injects a
        # spurious s^3.
        jac, kap, muap = self._ap_kmu(scalars['qpar'] / scale, scalars['qper'] / scale)
        placed = {'kap': kap, 'muap': muap, 'jac': jac,
                  'qpar': scalars['qpar'], 'qper': scalars['qper'],
                  'sigma8': scalars['sigma8'], 'fsigma8': scalars['fsigma8'],
                  'sigma8_fid': self._sigma8_fid}
        placed.update(f=scalars['f'], f0=values['f0_over_f'] * scalars['f'])
        # Derived cosmology parameters, computed rather than interpolated. The routing takes some
        # parameters off the grid entirely (`exact_params`), so a derived quantity that depends on
        # one of them -- sigma8_m on logA and w0, say -- cannot be fitted over that grid: it comes
        # out frozen in exactly those directions. The provider sees the whole parameter set.
        placed.update({name: value for name, value in scalars.items() if name.startswith(DERIVED)})
        # Emulators saved before 2026-11-16 list the anchors among the pt's children (they were children then, they are
        # `compute` outputs now): hand them over so such a state still deploys.
        if 'h_anchor' in children:
            placed.update(h_anchor=scalars['h'], sigma_mpc_anchor=scalars['sigma_mpc'])
        out.update(placed)
        return out

    def _layout(self):
        """What the leaf names cannot say: which leaves are table columns, and what folps'
        column ORDER implies about each -- its amplitude degree, its k row, whether it is a
        trailing ``f0``.  The children name themselves, so nothing else belongs here.
        """
        return {}


class FOLPSDEmulator(_ScaledEmulator):
    r"""The FOLPSD power-spectrum pt: one-loop tables plus a distorted AP grid.

    See :class:`_ScaledEmulator` for the arguments and the physics.
    """
    # Powers of the dilation scale dividing each folps-convention nuisance parameter, applied at
    # run time by `emulator_namespace`. Measured, not derived:
    # routed-vs-exact response ratios at h = 0.74 are pure scalars (shape correlation 1.000000)
    # matching s^2 (alpha0/2/4), s^3 (alphashot0), s^5 (alphashot2) to 5 digits. The channels
    # anticorrelate at typical bias values, so a partial rescaling is worse than none.
    #
    # `ctilde` is exactly invariant, and it is the only one that is: it multiplies
    # `(k mu f0)^4 sigma2w^2`, and sigma2w is a table column that already carries the dilation.
    # `X_FoG` looks like it belongs with it and does not -- in folps it is a LENGTH, always
    # multiplying k alone (`l2 = (f0 k mu X_FoG)^2` for 'exp'/'lor', `denom = 1 + (f0 k mu)^2
    # X_FoG^2` for 'vdg'), so it needs s^1. Measured 2026-09-04, LRG3 w0waCDM P+B, h over the full
    # ACE box with everything else at the chain best fit (X_FoG = 4.44): without this entry
    # `emu - exact` is a smooth V, zero at h_fid and 2.15 sigma_data rms at h = 0.90, with NO
    # structure at the chebyshev nodes -- the whole of it is this term (X_FoG = 0 gives 0.029,
    # X_FoG = 10 gives 6.32). s^1 reproduces the X_FoG = 0 baseline to 4 digits at every h; s^2 and
    # s^3 overcorrect. Max raw dchi2 over the box 81.4 -> 0.082, and 0.181 -> 0.081 after the
    # analytic marginalisation, which absorbs ~450x of it and is why this hid for so long.
    # The h = 0.74 measurement above missed it because s = 1.099 there: a 10% effect on one term.
    _nuisance_scale_powers = {'alpha0': 2, 'alpha2': 2, 'alpha4': 2,
                              'alphashot0': 3, 'alphashot2': 5, 'X_FoG': 1}
    # Keyed by name on purpose: a positional tuple applies silently wrong powers if folps ever
    # reorders or inserts a parameter, and exactly that cost real debugging time.
    _nuisance_names = ('b1', 'b2', 'bs2', 'b3nl', 'alpha0', 'alpha2', 'alpha4', 'ctilde',
                       'alphashot0', 'alphashot2', 'PshotP', 'X_FoG')

    #: ``h`` preconditioning: dilate the tables back to the reference frame and divide out the
    #: fixed-Mpc amplitude, so ``h``'s expansion carries only the residual. ``h`` stays expanded
    #: either way -- this changes what it expands, not whether it is expanded.
    #:
    #: Measured over h in [0.62, 0.76] at budget 1, everything else at the space centre, median
    #: max|dP/P|: 1.1e-03 with this on, 2.8e-03 with it off, 3.1e-03 for the plain emulator.
    #:
    #: The amplitude here must be the fixed-Mpc one (``sigma_mpc``), not ``sigma8``: the sigma8
    #: window itself moves with h, so pairing the fit-time anchor with a run-time sigma8 leaves
    #: exactly (sigma8 / sigma_mpc)^2d -- 1.1575 per amplitude degree at h = 0.75, a
    #: k-independent 17% that looks like a dilation failure and is not.
    precondition = ('h',)

    def transform(self, values, params):
        r"""Divide the shape-frame background scalars out of the tables.

        What is left is a function of the shape parameters alone, which is what makes a low-order
        expansion work. The scalars needed here -- :math:`\sigma_8` and :math:`f` at this node --
        are children of the calculator itself, so no cosmology is evaluated a second time.

        The AP arrays and the scalars are dropped entirely rather than fitted: they are
        recomputed exactly in :meth:`inverse_transform`, and ``kap``/``muap``/``jac`` are
        ``(n_k, n_mu)`` each, so fitting them would be the largest part of the emulator and all
        of it discarded.
        """
        layout = self._layout()
        growth = values['f']
        # derived quantities are outputs of the pipeline, not part of the state this routes:
        # carry them through untouched, or an emulated calculator loses them
        out = {name: value for name, value in values.items() if name.startswith(DERIVED)}
        if self.precondition:
            # the node's own h and sigma_mpc, added by `compute` (not read off the live template, which at transform time holds
            # the last-evaluated node's value)
            scale, amplitude = self._preconditioning(values, params)
        else:
            scale, amplitude = 1., (values['sigma8'] / values['sigma8_fid'])**2
        k_rows = layout['k']
        for name, degree in layout['degrees'].items():
            column = values[name]
            # a k row IS the k grid, and a child with no k row at all (fkpt's kernel constants)
            # is not on one: neither is dilated, and neither carries the amplitude
            if k_rows.get(name, name) == name:
                out[name] = column
                continue
            if self.precondition and np.ndim(column) > 0:
                # Dilate back to the reference frame in value space, on the fixed k grid:
                # c(k) = col_h(k / s) / (A^d s^3). The children are then smooth functions of h
                # -- reference tables plus the physics residual -- which is what makes their
                # low-order expansion work; a k-shift representation is exact but samples
                # the BAO wiggles at h-moving positions, defeating any polynomial. Cubic keeps
                # the resampling noise at ~1e-6 through the wiggles (linear costs ~0.2%).
                # Off the ends of folps' output grid the tail is first order in ln k, not the
                # continued cubic -- see :func:`_resample_dilated`.
                k_row = np.asarray(values[k_rows[name]])
                column = _resample_dilated(k_row, column, k_row / scale)
                out[name] = column / (amplitude**degree * scale**3) if degree else column
            elif degree:
                # sigma^2-type scalars: the dilated run-time grid supplies the s^2 back
                out[name] = column / (scale**2 * amplitude**degree if self.precondition
                                      else amplitude**degree)
            else:
                out[name] = column
        for name in layout['f0_entries']:
            out[name] = out[name] / growth
        # f0 itself, normalised the same way, is the only scalar worth keeping: the run-time
        # provider gives f at data scales, and f0 = Fkoverf0-consistent k -> 0 rate is fitted
        out['f0_over_f'] = values['f0'] / growth
        return out

    def emulator_namespace(self):
        """Divide the run-time nuisance parameters by their dilation s-powers.

        The dilation identity converts the terms descending from the linear spectrum exactly (the
        tables carry ``A^d s^3``), but counterterms and stochastic terms are built at run time
        from explicit powers of the dilated k and the AP jacobian: alpha0/2/4 pick up s^2, the
        constant shot s^3, the k^2 shot s^5. Dividing the corresponding folps-convention
        parameters cancels this exactly. The channels anticorrelate at typical bias values, so
        the powers only work as A set -- a partial rescaling is worse than none.
        """
        if not self.precondition:
            return {}
        emulator, h_fid = self, self._h_fid
        from desilike.theories.primordial_cosmology import find_conflicts

        # whatever this pipeline calls h: `emulator_params` is keyed by its names
        h_name = find_conflicts('h', self.space.params)[0]
        powers = [self._nuisance_scale_powers.get(name, 0)
                  for name in self._nuisance_names]
        order = self._nuisance_names
        sn1_power = self._nuisance_scale_powers['alphashot2']

        def combine_bias_terms_spectrum2_poles(self, pars, bias_scheme, damping, *, pars_b=None,
                                               cross_nuisance=None, **kwargs):
            folpsv2 = _import_folps()
            calculator = folpsv2.RSDMultipolesPowerSpectrumCalculator(model='FOLPSD')
            scale = self.emulator_params[h_name].value / h_fid
            vectors = [pars] if pars_b is None else [pars, pars_b]
            converted = []
            for vector in vectors:
                vector = list(calculator.set_bias_scheme(pars=vector, bias_scheme=bias_scheme))
                if len(vector) != len(order):
                    raise ValueError(f'folps returned {len(vector)} nuisance parameters, expected {len(order)} {order}')
                converted.append([par / scale**power if power else par for par, power in zip(vector, powers)])
            cross_options = {}
            if pars_b is not None:
                # Pair nuisance is already in Folps convention; its 8 entries omit the four biases.
                if len(cross_nuisance) != 8:
                    raise ValueError('cross_nuisance must contain 8 Folps parameters')
                pair = [par / scale**power if power else par for par, power in zip(cross_nuisance, powers[4:])]
                cross_options = dict(pars_b=converted[1], cross_nuisance=pair)
            if kwargs.get('sn1') is not None:
                # sn1 * jac * kap^2 is built at run time from the dilated kap and jac, as folps' k^2 shot term
                # (alphashot2) is: same powers, s^2 from kap^2 and s^3 from jac / nbar. Left undivided it carries a
                # spurious (h / h_fid)^5 -- 21% at h = 0.70 -- an h-dependence of the amplitude that is not in the model.
                kwargs['sn1'] = kwargs['sn1'] / scale**sn1_power
            if kwargs.get('sn4') is not None:
                # sn4 * jac * (kap muap)^4: s^4 from kap^4 (muap is dilation-invariant), s^3 from jac
                kwargs['sn4'] = kwargs['sn4'] / scale**(sn1_power + 2)
            return FOLPSPTSpectrum2Poles.combine_bias_terms_spectrum2_poles(
                self, converted[0], 'folps', damping, **cross_options, **kwargs)

        return {'combine_bias_terms_spectrum2_poles': combine_bias_terms_spectrum2_poles}

    def set_children_leafnames(self):
        """``kap, muap, jac``, the two tables column by column, then the scalars."""
        calculator = self.calculator
        self.children_leafnames = (
            ['kap', 'muap', 'jac']
            + [f'table.{index}' for index in range(len(calculator.table))]
            + [f'table_now.{index}' for index in range(len(calculator.table_now))]
            + ['f', 'f0', 'qpar', 'qper', 'sigma8', 'fsigma8', 'sigma8_fid'])

    # ── the child layout ──────────────────────────────────────────────────────
    def _layout(self):
        """Which child is which, and each table column's amplitude degree.

        The pt flattens to a dict, so the children name themselves and only the per-column
        degrees are left to work out -- those are positional because folps' column order is.
        """
        if getattr(self, '_layout_cache', None) is not None:
            return self._layout_cache
        names = self.children_leafnames
        # leaf ORDER within a list child is its own, so these come out in table order
        table = [name for name in names if name.startswith('table.')]
        table_now = [name for name in names if name.startswith('table_now.')]
        if not table or not table_now:
            raise RuntimeError(f'no table columns among the children {names[:8]}...; this pt does '
                               f'not flatten the way this emulator routes')

        def table_degrees(columns, n_trailing_sigma2):
            # folps table layout (see folps combine_loop_terms):
            #   [kTout, pk_l, Fkoverf0, <loop columns>, sigma2w, f0]
            # for the wiggle table, with [sigma2_NW, delta_sigma2_NW] inserted before f0 for the
            # no-wiggle one. The trailing f0 entry gets degree 0 and is rescaled by the growth
            # ratio instead.
            return ([0, 1, 0] + [2] * (len(columns) - 4 - n_trailing_sigma2)
                    + [1] * n_trailing_sigma2 + [0])

        degrees = dict(zip(table, table_degrees(table, 1)))
        degrees.update(zip(table_now, table_degrees(table_now, 3)))
        # the k row each column is sampled on: the kTout row of its own table
        k = dict.fromkeys(table, table[0])
        k.update(dict.fromkeys(table_now, table_now[0]))
        layout = {name: name for name in ('kap', 'muap', 'jac', 'f', 'f0', 'qpar', 'qper',
                                          'sigma8', 'fsigma8', 'sigma8_fid')}
        layout.update(k=k, degrees=degrees, f0_entries=(table[-1], table_now[-1]))
        self._layout_cache = layout
        return layout


class REPTEmulator(_ScaledEmulator):
    r"""The velocileptors REPT pt (:class:`REPTVelocileptorsPTSpectrum2Poles`): its stage-1 one-loop tables, emulated over the shape
    parameters, with the background scalars routed exactly, as :class:`FOLPSDEmulator` does for folps.

    The stage-1 tables (see :class:`REPTVelocileptorsPTSpectrum2Poles`) do not depend on f or AP at all -- those, and the IR damping, are applied at
    run time by :meth:`REPTVelocileptorsPTSpectrum2Poles.bias_table` -- and are homogeneous in the linear amplitude (plin and
    sigma^2_bao as :math:`A`, the loop tables as :math:`A^2`). So the template's scaling parameters (``logA``, and ``w0_fld, wa_fld``) are
    frozen off the grid: at fit time the tables are divided by :math:`(\sigma_8 / \sigma_{8,\mathrm{fid}})^{2d}`, and at prediction
    multiplied back with the :math:`\sigma_8` of the run-time scalar provider, which also gives f, qpar, qper. ``fk_over_f``, the shape of
    the scale-dependent growth rate, is emulated as is.

    ``h`` is preconditioned, as in :class:`FOLPSDEmulator`: at fixed physical densities the linear power obeys
    :math:`P_h(k) = s^3 P_\mathrm{ref}(k s)`, :math:`s = h / h_\mathrm{fid}`, up to the amplitude (taken as the fixed-Mpc
    :math:`\sigma`, ``sigma_mpc``), so a stage-1 table of dimension (power) :math:`\times k^{-n}` obeys
    :math:`T_h(k) = A^d s^{3 + n} T_\mathrm{ref}(k s)` and :math:`\Sigma^2_\mathrm{BAO}` scales as :math:`A s^2`. At fit time the tables are
    dilated back to the reference frame on the fixed k grid; at prediction the grid becomes :math:`k / s` and the tables are multiplied
    back, so the stage 2 then runs on the exact tables of that h, counterterms and stochastic terms included (built from the run-time k
    and linear power): unlike folps, no nuisance parameter needs rescaling. What is left to expand in h is the residual (the BAO
    smoothing scale, ``rbao`` = 110 Mpc/h, and the no-wiggle filter are not dilation-invariant; the neutrino growth).

    Before (2026-11-15) REPT was emulated by the generic Chebyshev expansion of its full (n_ells, n_k, 19) multipole table over
    (h, omega_b, omega_cdm, logA, n_s), budget 3: -2 log posterior off by up to ~10 at 1 sigma of a 2 Gpc/h box (c000 LRG z = 0.5).
    With this one (budget 3, h in [0.5, 1], omega_cdm in [0.08, 0.16], n_s in [0.8, 1.1]): -0.001 at the truth, |.| <= 0.15 at 1 sigma
    and <= 0.36 at 2 sigma in any one parameter (claude_baohod/emu_check.py). The scalars are exact to 1e-5; what is left is the
    expansion of the wiggle and kk tables, worst along omega_cdm (the BAO scale moves with r_d, which nothing here routes), and is not
    reduced by budget 4.
    """
    precondition = ('h',)
    # the run-time scalar provider at budget 3 (2 by default): measured on c000 LRG z = 0.5 (box P0 + P2, kmax 0.2), -2 log posterior
    # emulated - direct at the truth -0.035 with 2, -0.001 with 3, no change with 4 or 5
    _scalars_budget = 3

    @staticmethod
    def _table_scaling(name):
        """``(degree, n)`` of a stage-1 table entry: its amplitude degree, and the n of its dimension (power) x k^-n, by which it scales as
        s^(3 + n) under the dilation k -> k / s."""
        short = name.split('.')[-1]
        degree = 0 if short in ('kv', 'fk_over_f') else 1 if short in ('plin_nw', 'plin_w', 'sigma2_bao') else 2
        return degree, {'vk': 1, 's0': 2, 's2': 2, 'g1': 3, 'g3': 3, 'kk': 4}.get(short.split('_')[0], 0)

    def transform(self, values, params):
        """Divide the amplitude out of the stage-1 tables, dilated back to the reference frame in h; drop the scalars, put back exactly by
        :meth:`inverse_transform`."""
        out = {name: value for name, value in values.items() if name.startswith(DERIVED)}
        if self.precondition:  # the node's own (h, sigma_mpc), added by `_ScaledEmulator.compute`
            scale, amplitude = self._preconditioning(values, params)
        else:
            scale, amplitude = 1., (values['sigma8'] / values['sigma8_fid'])**2
        kv = np.asarray(values['table.kv'])
        for name, value in values.items():
            if not name.startswith('table.'): continue
            short, (degree, kpower) = name.split('.')[-1], self._table_scaling(name)
            if short == 'kv':
                out[name] = value
            elif short == 'sigma2_bao':
                out[name] = value / (amplitude * scale**2)
            elif self.precondition:
                # T_ref(k) = T_h(k / s) / (A^d s^(3 + n)), on the fixed grid; the (ncolumns, nk) tables row by row (`_resample_dilated`'s tail
                # is for 1D columns)
                value = np.asarray(value)
                resampled = np.stack([np.asarray(_resample_dilated(kv, row, kv / scale)) for row in value.reshape(-1, kv.size)]).reshape(value.shape)
                out[name] = resampled / (amplitude**degree * scale**(3 + kpower)) if degree else resampled
            else:
                out[name] = value / amplitude**degree if degree else value
        return out

    def inverse_transform(self, values, params):
        """Put the amplitude (and the dilation) back with the run-time scalars, and the scalars themselves (f, AP, sigma8)."""
        scalars = self.compute_scalars(params)
        if self.precondition:
            scale = scalars['h'] / self._h_fid
            amplitude = (scalars['sigma_mpc'] / self._sigma8_fid)**2
        else:
            scale, amplitude = 1., (scalars['sigma8'] / self._sigma8_fid)**2
        # the derived cosmology parameters come from the run-time provider (`compute_scalars`), not from this grid: see `supplied_derived_names`
        out = {}
        for name, value in values.items():
            if not name.startswith('table.'): continue
            short, (degree, kpower) = name.split('.')[-1], self._table_scaling(name)
            if short == 'kv':
                out[name] = value / scale  # the run-time grid: the tables below are the exact ones of this h on it
            elif short == 'sigma2_bao':
                out[name] = value * amplitude * scale**2
            elif degree:
                out[name] = value * amplitude**degree * scale**(3 + kpower)
            else:
                out[name] = value
        out.update(f=scalars['f'], qpar=scalars['qpar'], qper=scalars['qper'], sigma8=scalars['sigma8'], fsigma8=scalars['fsigma8'],
                   sigma8_fid=self._sigma8_fid)
        out.update({name: value for name, value in scalars.items() if name.startswith(DERIVED)})
        return out


class LPTEmulator(_ScaledEmulator):
    r"""The velocileptors LPT pt (:class:`LPTVelocileptorsPTSpectrum2Poles`): its q-space functions emulated over the shape parameters,
    everything else exact.

    The q-functions depend neither on f nor on AP (those enter the RSD integrals, stage 2, run in JAX at each call), and are homogeneous
    in the linear amplitude (degree 1 or 2, velocileptors' ``lpt_rsd_jax.QFUNC_DEGREES``). So ``logA`` (and ``w0_fld, wa_fld``) is frozen
    off the grid, f and AP come from the run-time scalar provider, and ``h`` is preconditioned by the dilation of the linear power: a
    q-function of length dimension d (:attr:`_qfunc_lengths`) obeys :math:`T_h(q) = A^\mathrm{deg} s^d T_\mathrm{ref}(q / s)`,
    :math:`s = h / h_\mathrm{fid}`; tables are dilated to the reference frame at fit time and back onto the fixed q grid at prediction.
    The residual h dependence (velocileptors' kIR split of the linear X, Y and the k cutoff, both in h/Mpc) is left to the expansion.
    """
    precondition = ('h',)
    _scalars_budget = 3  # as REPTEmulator
    #: Length dimension d of each q-function: :math:`T_h(q) = s^d T_\mathrm{ref}(q / s)` at fixed physical densities.
    _qfunc_lengths = {'XYlin': 2, 'Ylin': 2, 'Xlin_gt': 2, 'Ylin_gt': 2, 'Ulin': 1, 'corlin': 0, 'Xs2': 2, 'Ys2': 2, 'V': 1, 'zeta': 0,
                      'chi': 0, 'X13': 2, 'Y13': 2, 'X22': 2, 'Y22': 2, 'V1': 3, 'V3': 3, 'T': 3, 'X10': 2, 'Y10': 2, 'U3': 1, 'U11': 1,
                      'U20': 1, 'Us2': 1, 'Ub3': 1, 'theta': 0}

    def _qint(self):
        options = dict(self.aux['options'])
        return np.logspace(-options['extrap_max'], -options['extrap_min'], options['N'])

    def transform(self, values, params):
        """Dilate the q-functions to the reference frame and divide the amplitude out; drop the scalars."""
        from velocileptors.LPT.lpt_rsd_jax import QFUNC_DEGREES
        out = {name: value for name, value in values.items() if name.startswith(DERIVED)}
        if self.precondition:
            scale, amplitude = self._preconditioning(values, params)
        else:
            scale, amplitude = 1., (values['sigma8'] / values['sigma8_fid'])**2
        qint = self._qint()
        for name, value in values.items():
            if not name.startswith('table.'): continue
            short = name.split('.')[-1]
            value = np.asarray(value)
            if self.precondition:  # T_ref(q) = T_h(s q) / s^d
                value = np.asarray(_resample_dilated(qint, value, qint * scale)) / scale**self._qfunc_lengths[short]
            out[name] = value / amplitude**QFUNC_DEGREES[short]
        return out

    def inverse_transform(self, values, params):
        """Multiply the amplitude back, dilate back onto the fixed q grid (T_h(q) = s^d T_ref(q / s)), and put the scalars."""
        from velocileptors.LPT.lpt_rsd_jax import QFUNC_DEGREES
        scalars = self.compute_scalars(params)
        if self.precondition:
            scale = scalars['h'] / self._h_fid
            amplitude = (scalars['sigma_mpc'] / self._sigma8_fid)**2
        else:
            scale, amplitude = 1., (scalars['sigma8'] / self._sigma8_fid)**2
        qint = self._qint()
        # the derived cosmology parameters come from the run-time provider (`compute_scalars`), not from this grid: see `supplied_derived_names`
        out = {}
        for name, value in values.items():
            if not name.startswith('table.'): continue
            short = name.split('.')[-1]
            value = value * amplitude**QFUNC_DEGREES[short]
            if self.precondition:
                value = _resample_dilated(qint, value, qint / scale) * scale**self._qfunc_lengths[short]
            out[name] = value
        out.update(f=scalars['f'], qpar=scalars['qpar'], qper=scalars['qper'], sigma8=scalars['sigma8'], fsigma8=scalars['fsigma8'],
                   sigma8_fid=self._sigma8_fid)
        out.update({name: value for name, value in scalars.items() if name.startswith(DERIVED)})
        return out


class _LPTTableEmulator(_ScaledEmulator):
    r"""
    Base of the emulators of velocileptors' stage-2 tables (:class:`LPTRealSpaceEmulator`, :class:`LPTRSDTableEmulator`): the q-functions
    are exactly homogeneous in
    :math:`A^2 = (\sigma_8 / \sigma_{8,\mathrm{fid}})^2` (``lpt_rsd_jax.QFUNC_DEGREES``), so at each training node the table is computed at
    fixed Chebyshev-Gauss nodes in :math:`A^2` (``amplitude_nodes`` over ``amplitude_range``, by default
    :math:`\ln A \in [-1.2, 0.4]`) and interpolated (Lagrange) at the run-time :math:`A^2` of the scalar provider: ``logA`` (and
    ``w0_fld, wa_fld``) is frozen off the grid. The tables are emulated in a reference frame dilated by :math:`s = r_d / r_{d,\mathrm{fid}}`
    (closed form, :meth:`_drag_radius`), the BAO then fixed in k. Outside the amplitude range the table is NaN.

    Parameters
    ----------
    calculator : Calculator
        With a ``template`` (its fiducial sets :math:`r_{d,\mathrm{fid}}`, :math:`m_\nu`).
    space : Space
    amplitude_nodes : int
        Number of Chebyshev-Gauss nodes in :math:`A^2`.
    amplitude_range : tuple
        :math:`A^2` range covered.

    Other arguments are those of :class:`_ScaledEmulator`.
    """
    precondition = ()
    _scalars_budget = 3  # as LPTEmulator
    #: Default A^2 range: ln A in [-1.2, 0.4]
    _amplitude_range = (float(np.exp(-2.4)), float(np.exp(0.8)))

    def __init__(self, calculator, space, amplitude_nodes=21, amplitude_range=None, **options):
        low, high = self.amplitude_range = tuple(float(value) for value in (amplitude_range or self._amplitude_range))
        self.amplitude_nodes = 0.5 * (low + high) + 0.5 * (high - low) * np.cos(np.pi * (np.arange(amplitude_nodes) + 0.5) / amplitude_nodes)
        # the template's fiducial from its arguments: the template sets its _fiducial at build, which the base class does on a copy
        fiducial = _get_fiducial(calculator.template._init[1].get('fiducial', 'DESI'))
        self._m_ncdm, self._n_s_fid = float(fiducial['m_ncdm_tot']), float(fiducial['n_s'])
        self._r_drag_fid = float(self._drag_radius(fiducial['omega_b'], fiducial['omega_cdm'], fiducial['h'], m_ncdm=self._m_ncdm))
        self._graph_inputs = None
        _ScaledEmulator.__init__(self, calculator, space, **options)
        # the dilation's and the linear baseline's inputs when not varied: their graph values, else the fiducial's
        self._shape_defaults = {name: float(self.graph_params[name].value) if name in self.graph_params else float(fiducial[name])
                                for name in ['omega_b', 'omega_cdm', 'h', 'n_s']}

    def _shape(self, params, name):
        """Parameter ``name`` at ``params``, else its default (:attr:`_shape_defaults`)."""
        return params.get(name, self._shape_defaults[name])

    @staticmethod
    def _drag_radius(omega_b, omega_cdm, h, m_ncdm=0.06):
        """r_d [Mpc/h], Aubourg et al. (2015) eq. 16 (N_eff 3.04), in closed form."""
        omega_nu = m_ncdm / 93.14
        return 55.154 * jnp.exp(-72.3 * (omega_nu + 0.0006)**2) / ((omega_b + omega_cdm)**0.25351 * omega_b**0.12807) * h

    def _dilation(self, params):
        """s = r_d / r_d,fid (closed form) at ``params``."""
        omega_b, omega_cdm, h = (self._shape(params, name) for name in ['omega_b', 'omega_cdm', 'h'])
        return self._drag_radius(omega_b, omega_cdm, h, m_ncdm=self._m_ncdm) / self._r_drag_fid

    @staticmethod
    def _template_power(k_template, pk_template, k):
        """The template's linear power at ``k``: a not-a-knot cubic spline in log-log, held at the template's ends. Linear (``np.interp``)
        errs by up to 1.4e-3 across the BAO on the default template grid, and non-smoothly in the dilation (the k's sliding between the
        knots), an error floor no emulator fit removes; cubic, 1e-5."""
        from scipy.interpolate import CubicSpline
        log_k_template = np.log(k_template)
        return np.exp(CubicSpline(log_k_template, np.log(pk_template))(np.clip(np.log(k), log_k_template[0], log_k_template[-1])))

    def _linear_baseline(self, params, k_true, jacobian):
        r"""The power-law dependence of the A = 1 linear power on h and :math:`n_s`, divided out before it is emulated (in log):
        ``jacobian`` (the frame's :math:`s^3`, or one) times :math:`(h / h_\mathrm{fid})^3` (the :math:`(\mathrm{Mpc}/h)^3` units, the
        rest of the frame being in :math:`k\,r_d`) times :math:`(k / 0.05)^{n_s - n_{s,\mathrm{fid}}}` at the true ``k_true`` [h/Mpc].
        Fitted as is, the linear power misses its tilt at low k (held-out 1e-2, to 1.8 at k = 5e-4); so conditioned, 2.7e-4 (7.5e-4 at most,
        at k ~ 0.2, whatever the degree: a linear interpolation of the template, see :meth:`_template_power`; cubic, 3e-5, 1e-4 at most)."""
        h, n_s = self._shape(params, 'h'), self._shape(params, 'n_s')
        return jacobian * (h / self._h_fid)**3 * (k_true / 0.05)**(n_s - self._n_s_fid)

    def training_graph(self, calculator):
        """``(pt, output)``: the pt of *calculator* (a copy of the emulated one) and its outputs at a training node, the q-functions, the
        template's linear power (k, P), sigma8 and sigma8_fid."""
        pt = getattr(calculator, 'pt', None)  # LPTVelocileptorsRealSpaceSpectrum's
        if pt is None:  # the calculator is a pt not exposing its q-functions: a plain one, with its arguments, on its template
            options = {name: value for name, value in calculator._init[1].items() if name != 'nu_nodes'}
            pt = LPTVelocileptorsPTSpectrum2Poles(**(options | {'template': calculator.template}))

        def output(pt=pt):
            template = pt.template
            return pt.table, jnp.asarray(template.k), jnp.asarray(template.pk_dd), pt.sigma8, pt.sigma8_fid

        return pt, output

    def compute(self, params):
        """At a training node: :meth:`training_values` of the pt's graph (:meth:`training_graph`), given the parameters it exposes."""
        from desilike.base import build, copy

        if self._graph_inputs is None:
            import jax

            # on a copy: building self.calculator again would supersede the emulator's own graph; jitted, the pt being JAX-native
            training_graph = build(*self.training_graph(copy(self.calculator)))
            self._graph_inputs = (set(training_graph.params.names()), jax.jit(lambda values: training_graph(values, return_derived=True)))
        names, run_graph = self._graph_inputs
        outputs, derived = run_graph({name: value for name, value in params.items() if name in names})
        return self.training_values(outputs, derived, dict(params))

    def _training_inputs(self, outputs, derived, params):
        """From the training graph's outputs at a node (:meth:`training_graph`): the pt's q-functions, the template's linear power (k, P),
        sigma8, sigma8_fid, the dilation, the calculator's derived parameters, and whether a constraint is violated."""
        qfuncs, k_template, pk_template, sigma8, sigma8_fid = outputs
        violated = any(np.any(np.asarray(derived[name]) > 0.) for name in derived if name in self._constraint_names)
        # the dilation from the node's parameters (their graph values when fixed), as at prediction
        dilation = float(self._dilation(params))
        return qfuncs, np.asarray(k_template), np.asarray(pk_template), np.asarray(sigma8), np.asarray(sigma8_fid), dilation, derived, violated

    def _amplitude_and_dilation(self, params):
        """At prediction: :math:`A^2` from the provider's sigma8, the dilation from ``params`` (else the graph values), the scalars."""
        scalars = self.compute_scalars(params)
        amplitude = (scalars['sigma8'] / self._sigma8_fid)**2
        return amplitude, self._dilation(params), scalars

    def __getstate__(self):
        state = super().__getstate__()
        state.update(amplitude_nodes=self.amplitude_nodes, amplitude_range=self.amplitude_range, m_ncdm=self._m_ncdm, n_s_fid=self._n_s_fid,
                     r_drag_fid=self._r_drag_fid, shape_defaults=self._shape_defaults)
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        self.amplitude_nodes, self.amplitude_range = np.asarray(state['amplitude_nodes']), tuple(state['amplitude_range'])
        self._m_ncdm, self._n_s_fid, self._r_drag_fid = state['m_ncdm'], state['n_s_fid'], state['r_drag_fid']
        self._shape_defaults = dict(state['shape_defaults'])
        self._graph_inputs = None


class LPTRealSpaceEmulator(_LPTTableEmulator):
    r"""
    The real-space LPT table (:class:`LPTVelocileptorsRealSpaceSpectrum`), emulated over the shape parameters with the amplitude routed
    (:class:`_LPTTableEmulator`). The table is not homogeneous in the amplitude (the resummation), but the q-functions are: it is computed
    at the :math:`A^2` nodes from the rescaled q-functions. Up to ``k_switch`` the table is emulated in the reference frame dilated by
    :math:`s` (:math:`s^3 T(k / s)`), on the grid ``k_reference``, read at :math:`k s` by a not-a-knot cubic spline in log k; above, in the
    true k up to ``k_max`` and held constant beyond; at an amplitude node where stage 2 turns non-finite below ``k_max`` (high amplitudes,
    from k ~ 2.9 h/Mpc at ln A = 0.4), held constant beyond its last finite k, as the angular bases hold the exact table. The columns 1, :math:`b_1`, :math:`b_1^2` and Zel'dovich are divided by :math:`A^2 P_\mathrm{lin}` (in each
    part's frame), the linear power being emulated with them (in log over :meth:`_LPTTableEmulator._linear_baseline`).

    Parameters
    ----------
    calculator : LPTVelocileptorsRealSpaceSpectrum
    space : Space
    amplitude_nodes : int, default=21
        Number of Chebyshev-Gauss nodes in :math:`A^2` (the real-space resummation needs them).
    amplitude_range : tuple, default=None
        :math:`A^2` range covered; by default :math:`\ln A \in [-1.2, 0.4]`.
    k_switch : float, default=0.6
        Wavenumber [h/Mpc] up to which the table is emulated in the dilated frame.
    k_reference : array, default=None
        The dilated frame's grid [h/Mpc]; by default 36 log-spaced from 3e-4 to 0.02, then a step of 0.0075 to 0.95,
        which covers :math:`k \le` ``k_switch`` read at :math:`k s` for :math:`s` up to ~1.5.
    k_max : float, default=2.7
        Wavenumber [h/Mpc] up to which the true-k part is emulated, held constant beyond.

    Other arguments are those of :class:`_ScaledEmulator`.
    """
    #: Columns divided by A^2 P_lin: 1, b1, b1^2 and the Zel'dovich spectrum.
    _linear_columns = (0, 1, 2, 12)

    def __init__(self, calculator, space, amplitude_nodes=21, amplitude_range=None, k_switch=0.6, k_reference=None, k_max=2.7, **options):
        self.k_switch, self.k_max = float(k_switch), float(k_max)
        if k_reference is None:
            k_reference = np.concatenate([np.geomspace(3e-4, 0.02, 36, endpoint=False), np.arange(0.02, 0.95 + 1e-9, 0.0075)])
        self.k_reference = np.asarray(k_reference, dtype='f8')
        self._stage2 = None
        _LPTTableEmulator.__init__(self, calculator, space, amplitude_nodes=amplitude_nodes, amplitude_range=amplitude_range, **options)

    def training_values(self, outputs, derived, params):
        """At a training node: the table at each amplitude node, on ``k_reference`` in the dilated frame and on the true k in
        (``k_switch``, ``k_max``], and the linear power there (amplitude divided out), from the pt's q-functions and the template's linear
        power; the calculator's derived parameters."""
        from velocileptors.LPT.lpt_rsd_jax import QFUNC_DEGREES

        qfuncs, k_template, pk_template, sigma8, sigma8_fid, dilation, derived, violated = self._training_inputs(outputs, derived, params)
        amplitude = (sigma8 / sigma8_fid)**2
        k = np.asarray(self.aux['k'])
        k_high = k[(k > self.k_switch) & (k <= self.k_max)]
        if self._stage2 is None:
            cleft = _velocileptors_pt('CLEFT', self.aux['options'])

            # one compilation, as LPTRSDTableEmulator's: per amplitude node (lax.map), the table on the dilated frame's k and on the true k
            @jax.jit
            def stage2(qfuncs, amplitude_ratios, k_low, k_high):
                def at_node(amplitude_ratio):
                    # the q-functions are homogeneous in A^2, of degree QFUNC_DEGREES
                    scaled = {name: value * amplitude_ratio**QFUNC_DEGREES[name] if name in QFUNC_DEGREES else value for name, value in qfuncs.items()}
                    return cleft.make_ptable(scaled, k_low)[:, 1:], cleft.make_ptable(scaled, k_high)[:, 1:]
                return jax.lax.map(at_node, amplitude_ratios)

            self._stage2 = stage2
        tables_low, tables_high = self._stage2({name: jnp.asarray(value) for name, value in qfuncs.items()}, jnp.asarray(self.amplitude_nodes / amplitude),
                                               jnp.asarray(self.k_reference / dilation), jnp.asarray(k_high))
        # stage 2 turns non-finite at high k for high amplitudes: each amplitude node's table held constant beyond its last finite k, as the
        # exact angular bases hold the exact table (desilike.theories.angular.spectra._finite_lpt_table)
        tables_high = np.array(tables_high)  # (amplitude nodes, k, columns)
        finite = np.all(np.isfinite(tables_high), axis=2)
        for node_index in np.flatnonzero(~np.all(finite, axis=1)):
            last = max(int(np.argmin(finite[node_index])) - 1, 0)  # the last finite index of the leading finite run
            tables_high[node_index, last + 1:] = tables_high[node_index, last]
        values = {'nodes.low': dilation**3 * np.asarray(tables_low), 'nodes.high': tables_high, 'sigma8': sigma8, 'sigma8_fid': sigma8_fid}
        values.update(self._linear_power(k_template, pk_template, amplitude, dilation))
        values.update({f'{DERIVED}{name}': np.asarray(derived[name]) for name in self.derived_names})
        # outside a dependency's training box (a violated constraint): non-finite, so that the training refuses the node
        if violated:
            values = {name: np.full_like(np.asarray(value, dtype='f8'), np.nan) for name, value in values.items()}
        return values

    def _plin_baselines(self, params, dilation):
        """:meth:`_linear_baseline` of each part: the dilated frame's (true k = ``k_reference`` / s, Jacobian s^3) and the true-k one's."""
        k = np.asarray(self.aux['k'])
        return {'low': self._linear_baseline(params, self.k_reference / dilation, dilation**3),
                'high': self._linear_baseline(params, k[(k > self.k_switch) & (k <= self.k_max)], 1.)}

    def _linear_power(self, k_template, pk_template, amplitude, dilation):
        """The node outputs ``plin.low``, ``plin.high``: the template's linear power at A = 1, in the dilated frame on ``k_reference``
        and in the true k in (``k_switch``, ``k_max``]."""
        k = np.asarray(self.aux['k'])
        return {'plin.low': dilation**3 * self._template_power(k_template, pk_template, self.k_reference / dilation) / amplitude,
                'plin.high': self._template_power(k_template, pk_template, k[(k > self.k_switch) & (k <= self.k_max)]) / amplitude}

    def transform(self, values, params):
        """Divide the linear columns by A^2 P_lin at each amplitude node; the linear power itself is emulated, in log over
        :meth:`_linear_baseline`; drop the scalars."""
        out = {name: value for name, value in values.items() if name.startswith(DERIVED)}
        baselines = self._plin_baselines(params, float(self._dilation(params)))
        for part in ['low', 'high']:
            plin, tables = np.asarray(values[f'plin.{part}']), np.array(values[f'nodes.{part}'])
            tables[..., self._linear_columns] /= (self.amplitude_nodes[:, None] * plin[None, :])[..., None]
            out[f'nodes.{part}'], out[f'plin.{part}'] = tables, np.log(plin / baselines[part])
        return out

    def inverse_transform(self, values, params):
        """The table at the run-time amplitude and dilation: the linear power and the linear columns multiplied back, Lagrange in A^2,
        the dilated part read at k s (cubic in log k); the scalars from the provider."""
        amplitude, dilation, scalars = self._amplitude_and_dilation(params)
        weights = lagrange_weights(self.amplitude_nodes, amplitude)
        baselines = self._plin_baselines(params, dilation)
        parts = {}
        for part in ['low', 'high']:
            factor = jnp.ones(values[f'nodes.{part}'].shape[-1]).at[jnp.array(self._linear_columns)].set(0.)
            plin = (self.amplitude_nodes[:, None] * (jnp.exp(values[f'plin.{part}']) * baselines[part])[None, :])[..., None]
            tables = values[f'nodes.{part}'] * (factor + (1. - factor) * plin)
            parts[part] = jnp.tensordot(weights, tables, axes=1)  # (nk, 13)
        k = np.asarray(self.aux['k'])
        k_low = k[k <= self.k_switch]
        # not interpax.CubicSpline: its per-column tridiagonal solves are one cuSPARSE launch each on GPU (see cubic_spline)
        low = cubic_spline(jnp.log(k_low * dilation), np.log(self.k_reference), parts['low']) / dilation**3
        table = jnp.concatenate([low, parts['high']], axis=0)  # up to k_max
        table = jnp.concatenate([table, jnp.repeat(table[-1:], k.size - table.shape[0], axis=0)], axis=0)  # held beyond
        inside = (amplitude >= self.amplitude_range[0]) & (amplitude <= self.amplitude_range[1])
        out = {name: value for name, value in values.items() if name.startswith(DERIVED)}
        out.update(table=jnp.where(inside, table, jnp.nan), sigma8=scalars['sigma8'], sigma8_fid=self._sigma8_fid)
        out.update({name: value for name, value in scalars.items() if name.startswith(DERIVED)})
        return out

    def __getstate__(self):
        state = super().__getstate__()
        state.update(k_switch=self.k_switch, k_max=self.k_max, k_reference=self.k_reference)
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        self.k_switch, self.k_max, self.k_reference = state['k_switch'], state['k_max'], np.asarray(state['k_reference'])
        self._stage2 = None


class LPTRSDTableEmulator(_LPTTableEmulator):
    r"""
    The RSD stage-2 table of :class:`LPTVelocileptorsRSDTablePTSpectrum2Poles` (velocileptors' 13 ``p_integrals`` terms at the true
    :math:`(k, \nu)`, on fixed :math:`\nu^2` nodes, before AP), emulated over the shape parameters and the growth rate f, the amplitude
    routed. :math:`A^2` as in :class:`_LPTTableEmulator`. f enters stage 2 only (the RSD factors, not polynomially), not the q-functions:
    it is an expansion coordinate of its own (:meth:`training_space`, over ``growth_range`` at Chebyshev level ``growth_level``), a
    training node's table computed at the node's f whatever the cosmology, and at prediction f is the run-time scalar provider's
    (:meth:`to_training`). The whole table is emulated in the reference frame dilated by :math:`s` (:math:`s^3 T(k / s)`),
    :meth:`~LPTVelocileptorsRSDTablePTSpectrum2Poles.bias_table` reading it at :math:`k s` (``dilation``). The linear-dominated columns
    1, :math:`b_1`, :math:`b_1^2` and Zel'dovich are divided by their linear forms :math:`A^2 (1 + f \nu^2)^p P_\mathrm{lin}` (p = 2, 1,
    0, 0), the linear power being emulated with them (in log over :meth:`_LPTTableEmulator._linear_baseline`). w0, wa then enter only
    through :math:`A`, f and AP. Outside the amplitude range the
    table is NaN; outside the growth range, the trained box's constraint applies.

    Parameters
    ----------
    calculator : LPTVelocileptorsRSDTablePTSpectrum2Poles
    space : Space
    amplitude_nodes : int, default=7
        Number of Chebyshev-Gauss nodes in :math:`A^2`.
    amplitude_range : tuple, default=None
        :math:`A^2` range covered; by default :math:`\ln A \in [-1.2, 0.4]`.
    growth_range : tuple, default=(0.3, 1.0)
        f range covered.
    growth_level : int, default=3
        Chebyshev level of f (:math:`2^l + 1` nodes on its axis).

    Other arguments are those of :class:`_ScaledEmulator`.
    """
    #: Columns divided by A^2 (1 + f nu^2)^p P_lin, and their power p: 1, b1, b1^2, Zel'dovich.
    _linear_columns = {0: 2, 1: 1, 2: 0, 12: 0}

    def __init__(self, calculator, space, amplitude_nodes=7, amplitude_range=None, growth_range=(0.3, 1.0), growth_level=3, **options):
        # read by training_space, which the base constructor calls
        self._growth_range, self._growth_level = tuple(float(value) for value in growth_range), int(growth_level)
        self._stage2 = None
        _LPTTableEmulator.__init__(self, calculator, space, amplitude_nodes=amplitude_nodes, amplitude_range=amplitude_range, **options)

    # ── f, an expansion coordinate that is not a calculator input ─────────────
    def training_space(self):
        """The space's box (frozen parameters included: the provider reads them at prediction), plus f over ``growth_range``."""
        from cosmoprimo.emulators.tools import Space
        return Space(bounds={name: tuple(self.space.limits[name]) for name in self.space.params} | {'f': self._growth_range},
                     levels=dict(self.space.levels) | {'f': self._growth_level})

    def to_training(self, params):
        """The parameters, plus the run-time f of the scalar provider."""
        return dict(params) | {'f': self.compute_scalars(params)['f']}

    def from_training(self, params):
        """A training node as is: :meth:`compute` reads its f, and runs the calculator on the rest."""
        return dict(params)

    def _linear_forms(self, plin, growth):
        """(namplitude, nnu, nk, 13) factors A^2 (1 + f nu^2)^p P_lin of the linear columns at the amplitude nodes, one elsewhere."""
        kaiser = 1. + growth * np.asarray(self.aux['nu2_nodes'])  # (nnu,)
        linear = self.amplitude_nodes[:, None, None] * plin[None, None, :]  # (namplitude, 1, nk)
        factors = jnp.ones(self.amplitude_nodes.shape + kaiser.shape + plin.shape + (13,))
        for column, power in self._linear_columns.items():
            factors = factors.at[..., column].set(linear * kaiser[None, :, None]**power)
        return factors

    def training_values(self, outputs, derived, params):
        """At a training node: the reference-frame table at each amplitude node and the node's f, from the pt's rescaled q-functions,
        and the linear power there (amplitude divided out); the calculator's derived parameters."""
        from velocileptors.LPT.lpt_rsd_jax import QFUNC_DEGREES

        params = dict(params)
        growth = params.pop('f')
        qfuncs, k_template, pk_template, sigma8, sigma8_fid, dilation, derived, violated = self._training_inputs(outputs, derived, params)
        amplitude = (sigma8 / sigma8_fid)**2
        k_table, nus = np.asarray(self.aux['k_table']), np.sqrt(np.asarray(self.aux['nu2_nodes']))
        if self._stage2 is None:
            lpt = _velocileptors_pt('LPT_RSD', self.aux['options'])

            # one compilation: per amplitude node (lax.map), the table at the nu nodes (vmap) and true k. On CPU, run with a fixed
            # MALLOC_MMAP_THRESHOLD_ (e.g. 131072): with glibc's dynamic one, XLA's large temporaries fragment the heap, a process growing
            # from 1 to 7-9 GB over a few nodes (a 512 GB node OOM-killed at 64 ranks); fixed, it stays at 1.1 GB
            @jax.jit
            def stage2(qfuncs, amplitude_ratios, growth, k_true):
                def at_node(amplitude_ratio):
                    scaled = {name: value * amplitude_ratio**QFUNC_DEGREES[name] if name in QFUNC_DEGREES else value for name, value in qfuncs.items()}
                    return jax.vmap(lambda nu: lpt._map_k(scaled, lpt._rsd_facs(scaled, growth, nu), k_true))(jnp.asarray(nus))
                return jax.lax.map(at_node, amplitude_ratios)

            self._stage2 = stage2
        tables = np.asarray(self._stage2({name: jnp.asarray(value) for name, value in qfuncs.items()}, jnp.asarray(self.amplitude_nodes / amplitude),
                                         jnp.asarray(growth), jnp.asarray(k_table / dilation))) * dilation**3  # (namplitude, nnu, nk, 13)
        # not 'nodes': the training checkpoint stores its own 'nodes' next to the outputs
        values = {'tables': tables, 'sigma8': sigma8, 'sigma8_fid': sigma8_fid} | self._linear_power(k_template, pk_template, amplitude, dilation)
        values.update({f'{DERIVED}{name}': np.asarray(derived[name]) for name in self.derived_names})
        # outside a dependency's training box (a violated constraint): non-finite, so that the training refuses the node
        if violated:
            values = {name: np.full_like(np.asarray(value, dtype='f8'), np.nan) for name, value in values.items()}
        return values

    def _linear_power(self, k_template, pk_template, amplitude, dilation):
        """The node output ``plin``: the template's linear power at A = 1, in the reference frame (on ``k_table`` / s, times s^3)."""
        return {'plin': dilation**3 * self._template_power(k_template, pk_template, np.asarray(self.aux['k_table']) / dilation) / amplitude}

    def _plin_baseline(self, params, dilation):
        """:meth:`_linear_baseline` on the reference frame's grid (true k = ``k_table`` / s, Jacobian s^3)."""
        return self._linear_baseline(params, np.asarray(self.aux['k_table']) / dilation, dilation**3)

    def transform(self, values, params):
        """Divide the linear columns by their linear forms at each amplitude node and the node's f; the linear power itself is
        emulated, in log over :meth:`_linear_baseline`; drop the scalars."""
        out = {name: value for name, value in values.items() if name.startswith(DERIVED)}
        plin = np.asarray(values['plin'])
        out['tables'] = np.asarray(values['tables']) / np.asarray(self._linear_forms(plin, params['f']))
        out['plin'] = np.log(plin / self._plin_baseline(params, float(self._dilation(params))))
        return out

    def inverse_transform(self, values, params):
        """The reference-frame table at the run-time amplitude and f: the linear power and the linear forms multiplied back, Lagrange
        in A^2; the dilation and the scalars from the provider."""
        amplitude, dilation, scalars = self._amplitude_and_dilation(params)
        growth = params['f']
        plin = jnp.exp(values['plin']) * self._plin_baseline(params, dilation)
        tables = values['tables'] * self._linear_forms(plin, growth)
        table = jnp.tensordot(lagrange_weights(self.amplitude_nodes, amplitude), tables, axes=1)  # (nnu, nk, 13)
        inside = (amplitude >= self.amplitude_range[0]) & (amplitude <= self.amplitude_range[1])
        out = {name: value for name, value in values.items() if name.startswith(DERIVED)}
        out.update(table=jnp.where(inside, table, jnp.nan), dilation=dilation, f=growth, qpar=scalars['qpar'], qper=scalars['qper'],
                   sigma8=scalars['sigma8'], fsigma8=scalars['fsigma8'], sigma8_fid=self._sigma8_fid)
        out.update({name: value for name, value in scalars.items() if name.startswith(DERIVED)})
        return out

    def __getstate__(self):
        state = super().__getstate__()
        state.update(growth_range=self._growth_range, growth_level=self._growth_level)
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        self._growth_range, self._growth_level = tuple(state['growth_range']), int(state['growth_level'])
        self._stage2 = None


class FOLPSD3PolesEmulator(_ScaledEmulator):
    r"""The FOLPSD bispectrum pt: the linear inputs only.

    Simpler than the power-spectrum case, because the bispectrum applies AP per call from the
    ``(qpar, qper)`` scalars -- there is no distorted grid to rebuild. The state is one
    ``(4, n_k)`` array of ``(k, pk_l, pk_l_NW, f_k)`` rows plus the scalars, so the routing
    reduces to the ``h`` dilation below plus:

    - the two linear-pk rows carry the amplitude (the :math:`\sigma^2` damping integrals are
      computed per call from those rows, so they inherit it exactly);
    - the ``f_k`` row and the ``f0`` scalar carry the growth rate;
    - ``qpar``, ``qper``, ``sigma8``, ``fsigma8`` come from the run-time provider.

    See :class:`_ScaledEmulator` for the arguments.
    """
    #: ``h`` preconditioning, as on :class:`FOLPSDEmulator`: the rows are dilated back to a
    #: reference frame before fitting and dilated forward again at prediction time.
    #:
    #: Without it the linear rows are fitted on a grid fixed in h/Mpc while the BAO wiggles slide
    #: through it, and the Chebyshev expansion spends its orders tracking that. Measured z = 0.8,
    #: h over the ACE box, max |err| / max|row| over 0.01 < k < 0.25 against a 129-node reference:
    #: ``pk_l`` goes 2.8e-03 (5 nodes) -> 1.5e-04 (9) -> 6.7e-06 (17), i.e. it reaches its floor
    #: at level 4 and not before, while its no-wiggle twin is already there with 9 -- the wiggles,
    #: not the broadband. With the dilation: 6.2e-04 (5) -> 8.0e-06 (9), the floor at level 3.
    #: That is what was forcing ``levels={'h': 4}`` on the whole pipeline; the power-spectrum arm
    #: gains nothing from 5 nodes to 17 (median |dP/P| 5.3e-06 against 4.8e-06).
    #:
    #: Undone by resampling the rows FORWARD in :meth:`inverse_transform`, rather than by the
    #: power spectrum's trick of handing the assembly ``qpar / s, qper / s`` and letting the AP
    #: jacobian restore the :math:`s^3`. That trick is exact there because every dimensionful
    #: table entry is homogeneous; here it is not. ``folps.sigmas``, which the bispectrum calls
    #: per evaluation on these very rows, cuts at a fixed ``kT <= 0.4`` and uses a fixed
    #: ``k_BAO = 1/104``, so evaluated in the reference frame it would return
    #: :math:`\Sigma^2, \delta\Sigma^2` for the wrong physical scales -- the same non-homogeneity
    #: that leaves ``delta_sigma2_NW`` wanting :math:`s^{2.56}` in the power-spectrum table.
    #: Resampling forward keeps the assembly's inputs bit-comparable with the un-emulated pt, so
    #: no bispectrum nuisance parameter needs an ``s``-power either.
    precondition = ('h',)

    def set_children_leafnames(self):
        self.children_leafnames = ['k_pkl_pklnw_fk', 'f', 'f0', 'qpar', 'qper', 'sigma8',
                                   'fsigma8', 'sigma8_fid']

    def transform(self, values, params):
        out = {name: value for name, value in values.items() if name.startswith(DERIVED)}
        growth = values['f']
        rows = np.asarray(values['k_pkl_pklnw_fk'])
        k = rows[0]
        if self.precondition:
            # The fixed-Mpc amplitude, not sigma8, for the reason given on
            # `FOLPSDEmulator.precondition`: the 8 Mpc/h window moves with h itself.
            scale, amplitude = self._preconditioning(values, params)
            query = k / scale
            out['k_pkl_pklnw_fk'] = jnp.stack(
                [k,
                 _resample_dilated(k, rows[1], query) / (amplitude * scale**3),
                 _resample_dilated(k, rows[2], query) / (amplitude * scale**3),
                 _resample_dilated(k, rows[3], query) / growth])
        else:
            amplitude = (values['sigma8'] / values['sigma8_fid'])**2
            out['k_pkl_pklnw_fk'] = np.stack(
                [k, rows[1] / amplitude, rows[2] / amplitude, rows[3] / growth])
        out['f0'] = values['f0'] / growth
        # qpar, qper, sigma8, fsigma8 are supplied live; sigma8_fid is a constant
        return out

    def inverse_transform(self, values, params):
        # the derived cosmology parameters come from the run-time provider (`compute_scalars`), not from this grid: see `supplied_derived_names`
        out = {}
        scalars = self.compute_scalars(params)
        rows = jnp.asarray(values['k_pkl_pklnw_fk'])
        # The k row is the one `transform` left alone, so it is the same fixed grid at every
        # node -- which is what makes the `stop_gradient` in
        # `combine_bias_terms_spectrum3_poles` still correct, and what lets `folps.sigmas` see
        # exactly the grid the un-emulated pt would hand it.
        k = rows[0]
        if self.precondition:
            scale = scalars['h'] / self._h_fid
            amplitude = (scalars['sigma_mpc'] / self._sigma8_fid)**2
            query = k * scale
            factor = amplitude * scale**3
            out['k_pkl_pklnw_fk'] = jnp.stack(
                [k,
                 _resample_dilated(k, rows[1], query) * factor,
                 _resample_dilated(k, rows[2], query) * factor,
                 _resample_dilated(k, rows[3], query) * scalars['f']])
        else:
            amplitude = (scalars['sigma8'] / self._sigma8_fid)**2
            out['k_pkl_pklnw_fk'] = jnp.stack(
                [k, rows[1] * amplitude, rows[2] * amplitude, rows[3] * scalars['f']])
        out.update({'f0': values['f0'] * scalars['f'],
                    'f': scalars['f'],
                    'qpar': scalars['qpar'], 'qper': scalars['qper'],
                    'sigma8': scalars['sigma8'], 'fsigma8': scalars['fsigma8'],
                    'sigma8_fid': self._sigma8_fid})
        # computed, not interpolated: see the note in `_ScaledEmulator.inverse_transform`
        out.update({name: value for name, value in scalars.items() if name.startswith(DERIVED)})
        return out


class FKPTEmulator(FOLPSDEmulator):
    r"""The FKPT pt: :class:`FOLPSDEmulator` with the ``h`` preconditioning off.

    fkpt's tables are laid out like folps' -- a k row, a linear-pk row, loop columns, some
    :math:`\sigma^2` scalars, a trailing :math:`f_0` -- so the routing is the same one, and the
    theory side already says as much: ``FKPTJAXTracerSpectrum2Poles`` subclasses
    ``FOLPSTracerSpectrum2Poles`` and only swaps the pt.  What is fkpt's own is the column
    ordering (its own recipe below), the kernel constants it carries alongside the tables, and
    the absence of preconditioning.

    ``emulator_namespace`` comes with the inheritance and is inert: it returns ``{}`` when
    nothing is preconditioned, so the folps-convention nuisance s-powers never fire here.

    Two caveats with no FOLPS analogue.  With ``growth_source='ode'`` fkpt derives its growth
    from an internal ODE in :math:`(z, \Omega_m)`: cosmoprimo's solver accepts ``w0``/``wa`` but
    ``Kfuncs_to_tables*`` never passes them, so the exact model's growth is blind to w0 and wa
    while the routed one is not.  That difference is fkptjax's to fix, not this class's -- and it
    vanishes for LCDM, where the frozen parameters do not move the growth.  Second, with
    ``beyond_eds=True`` the kernels depend on the growth history through that same ODE; the
    residual is the (percent-of-loops) beyond-EdS kernel difference between the true and
    fiducial histories -- quantify it before relying on this far from the fiducial.
    """
    precondition = ()
    _SCALARS = ('jac', 'kap', 'muap', 'qpar', 'qper', 'sigma8', 'fsigma8', 'sigma8_fid',
                'f', 'f0')

    def set_children_leafnames(self):
        """The scalars, then the two tables, the kernel constants if there are any, then the
        bispectrum's own `_P` (MGConstants, flattened -- its leaf count varies by model, e.g.
        HDKI/EFT_DE's eftde_*_grid fields are None -- hence sized dynamically here rather than
        hardcoded) and `_xstop`. Both ride at degree 0 alongside kernel_constants (see
        `_layout`): this is what lets `combine_bias_terms_spectrum3_poles`'s `mg_kernel_fn`
        work on the emulated calculator too."""
        calculator = self.calculator
        self.children_leafnames = (
            list(self._SCALARS)
            + [f'table_w.{index}' for index in range(len(calculator._table_w))]
            + [f'table_now.{index}' for index in range(len(calculator._table_now))]
            + [f'kernel_constants.{index}'
               for index in range(len(calculator._kernel_constants or ()))]
            + [f'P.{index}' for index in range(len(jax.tree_util.tree_leaves(calculator._P)))]
            + ['xstop'])

    def _layout(self):
        """The children name themselves; only the per-column degrees are left to work out."""
        if getattr(self, '_layout_cache', None) is not None:
            return self._layout_cache
        names = self.children_leafnames
        table_w = [name for name in names if name.startswith('table_w.')]
        table_now = [name for name in names if name.startswith('table_now.')]

        def column_degrees(columns):
            # measured exact to machine precision for both beyond_eds settings:
            # [k, pk_l, fk_norm, 23 loop columns, 2 zero pads, sigma^2 scalars, f0]
            return [0, 1, 0] + [2] * 23 + [0, 0] + [1] * (len(columns) - 29) + [0]

        degrees = dict(zip(table_w, column_degrees(table_w)))
        degrees.update(zip(table_now, column_degrees(table_now)))
        # the kernel constants ride along at degree 0 and with no k row, which is how the base
        # transform carries them through untouched -- same treatment for `_P`'s own flattened
        # fields and `_xstop` (see set_children_leafnames): plain scalars, no k-dependence.
        degrees.update({name: 0 for name in names
                        if name.startswith(('kernel_constants.', 'P.')) or name == 'xstop'})
        k_rows = dict.fromkeys(table_w, table_w[0])
        k_rows.update(dict.fromkeys(table_now, table_now[0]))
        layout = {name: name for name in self._SCALARS}
        layout.update(degrees=degrees, k=k_rows,
                      # the trailing column of each table is f0, degree 0 and rescaled by the
                      # growth ratio instead -- as in the folps recipe
                      f0_entries=(table_w[-1], table_now[-1]))
        self._layout_cache = layout
        return layout


class _GridScalarsMixin:
    r"""Amplitude-only routing with the background scalars read off the grid, not from a run-time provider.

    For a routing that freezes the amplitude alone (``logA`` or ``A_s``), the run-time scalar provider of
    :class:`_ScaledEmulator` is not needed: every other parameter is on the grid, and the scalars depend on
    the amplitude in closed form -- ``qpar``, ``qper``, ``f`` and ``h`` not at all, ``sigma8``, ``fsigma8``
    and the fixed-Mpc ``sigma_mpc`` as :math:`A_s^{1/2}` (linear theory). So they are fitted on the grid
    with the tables, at the node amplitude (the space centre, where the frozen parameter is held), and
    rescaled by the exact amplitude ratio at prediction. The derived cosmology parameters likewise
    (``sigma8_m``, ``sigma8_cb`` as :math:`A_s^{1/2}`, the rest independent of it).

    This replaces the provider's analytic Eisenstein-Hu core, which ran on every prediction -- per tracer
    and per walker -- and whose cosmoprimo warning checks are host callbacks (``jax.debug.callback``)
    inside the compiled likelihood: measured ~45% of the sampling wall time on GPU. Without it the
    prediction is the polynomial evaluation alone, and no provider is trained.

    A state saved with a provider (no ``grid_scalars`` entry) still loads and predicts through it.
    """
    #: frozen parameter -> how the amplitude ratio A_s / A_s,node is formed from it
    _AMPLITUDE_PARAMS = {'logA': 'log', 'ln10^10A_s': 'log', 'ln10^{10}A_s': 'log', 'A_s': 'linear'}
    #: pt scalars kept on the grid (those the pt has), with their power of A_s / A_s,node
    _GRID_SCALARS = {'qpar': 0., 'qper': 0., 'f': 0., 'h_anchor': 0.,
                     'sigma8': 0.5, 'fsigma8': 0.5, 'sigma_mpc_anchor': 0.5}
    #: derived parameters: power of A_s / A_s,node; any derived parameter in neither list is refused
    _DERIVED_AMPLITUDE_POWERS = {'sigma8_m': 0.5, 'sigma8_cb': 0.5, 'sigma8': 0.5, 'fsigma8': 0.5, 'A_s': 1.}
    _DERIVED_AMPLITUDE_FREE = ('h', 'H0', 'Omega_m', 'Omega_b', 'Omega_cdm', 'Omega_k', 'Omega_de',
                               'Omega_ncdm', 'omega_m', 'omega_b', 'omega_cdm', 'omega_ncdm', 'rs_drag',
                               'z_drag', 'theta_star', 'theta_MC_100', 'N_eff', 'm_ncdm_tot', 'tau_reio')

    def __init__(self, calculator, space, **options):
        super().__init__(calculator, space, **options)
        amplitude = [name for name in self.frozen if name in self._AMPLITUDE_PARAMS]
        if len(self.frozen) != 1 or len(amplitude) != 1:
            raise ValueError(f'{type(self).__name__} routes the amplitude alone (one of '
                             f'{list(self._AMPLITUDE_PARAMS)}); got frozen={list(self.frozen)}')
        self._amplitude_param = amplitude[0]
        unknown = [name for name in self.derived_names if self._derived_power(name) is None]
        if unknown:
            raise ValueError(f'{type(self).__name__}: unknown amplitude dependence of derived parameter(s) '
                             f'{unknown}; add them to _DERIVED_AMPLITUDE_POWERS or _DERIVED_AMPLITUDE_FREE')
        self._amplitude_node, self._grid_values, self._provider_state = None, None, False

    def _derived_power(self, name):
        basename = name.split('.')[-1]
        if basename in self._DERIVED_AMPLITUDE_POWERS:
            return self._DERIVED_AMPLITUDE_POWERS[basename]
        return 0. if basename in self._DERIVED_AMPLITUDE_FREE else None

    def _amplitude_ratio(self, params):
        if self._amplitude_node is None:
            raise ValueError(f'{type(self).__name__}: no node amplitude; the emulator was not trained')
        value = params[self._amplitude_param]
        if self._AMPLITUDE_PARAMS[self._amplitude_param] == 'log':
            return jnp.exp(value - self._amplitude_node)
        return value / self._amplitude_node

    # ── no run-time provider ───────────────────────────────────────────────────
    def train(self, *args, scalars_budget=None, **kwargs):
        """The tables and scalars only: no provider to train (``scalars_budget`` is ignored)."""
        return CalculatorEmulator.train(self, *args, **kwargs)

    def to_calculator(self, calculator=None, center=True):
        if self._provider_state:
            return super().to_calculator(calculator=calculator, center=center)
        return CalculatorEmulator.to_calculator(self, calculator=calculator, center=center)

    def compute_scalars(self, params):
        """The grid scalars, rescaled to the asked amplitude by :meth:`inverse_transform`."""
        if self._grid_values is None:
            return super().compute_scalars(params)
        return self._grid_values

    # ── transforms ────────────────────────────────────────────────────────────
    def transform(self, values, params):
        out = super().transform(values, params)
        out.update({f'scalar.{name}': values[name] for name in self._GRID_SCALARS if name in values})
        # the h-preconditioning anchors, added per node by `_ScaledEmulator.compute` (under ANCHOR) since they left the pt's
        # children (2026-11-16); kept on the grid under their old names, which `inverse_transform` reads
        for name, anchor in (('h_anchor', f'{ANCHOR}h'), ('sigma_mpc_anchor', f'{ANCHOR}sigma_mpc')):
            if anchor in values:
                out[f'scalar.{name}'] = values[anchor]
        # the frozen amplitude is held at the space centre at every node: the reference of the ratio
        node = float(params[self._amplitude_param])
        if self._amplitude_node is None:
            self._amplitude_node = node
        elif not np.isclose(node, self._amplitude_node, rtol=0., atol=1e-12):
            raise ValueError(f'{type(self).__name__}: frozen {self._amplitude_param} differs between nodes '
                             f'({node} vs {self._amplitude_node})')
        return out

    def inverse_transform(self, values, params):
        if self._provider_state:
            return super().inverse_transform(values, params)
        ratio = self._amplitude_ratio(params)
        scalars = {name: values[f'scalar.{name}'] * ratio**power if power else values[f'scalar.{name}']
                   for name, power in self._GRID_SCALARS.items() if f'scalar.{name}' in values}
        # under the provider's names, which the base inverse reads (h only matters when h is preconditioned)
        scalars['h'] = scalars.pop('h_anchor', self._h_fid)
        scalars['sigma_mpc'] = scalars.pop('sigma_mpc_anchor', scalars['sigma8'])
        for name, value in values.items():
            if name.startswith(DERIVED):
                power = self._derived_power(name[len(DERIVED):])
                scalars[name] = value * ratio**power if power else value
        # handed to the base inverse through `compute_scalars`, the one place it reads them
        self._grid_values = scalars
        try:
            return super().inverse_transform({name: value for name, value in values.items()
                                              if not name.startswith('scalar.')}, params)
        finally:
            self._grid_values = None

    # ── state ─────────────────────────────────────────────────────────────────
    def __getstate__(self):
        state = super().__getstate__()
        state['grid_scalars'] = {'param': self._amplitude_param, 'node': self._amplitude_node}
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        self._grid_values = None
        grid = state.get('grid_scalars')
        # saved with a run-time provider (before the grid scalars): predict through it
        self._provider_state = grid is None
        if grid is not None:
            self._amplitude_param, self._amplitude_node = grid['param'], grid['node']


class IDEFOLPSDEmulator(_GridScalarsMixin, FOLPSDEmulator):
    r"""The FOLPS (EdS-kernel) power-spectrum pt for IDE / DS: :class:`FOLPSDEmulator` with only the amplitude
    routed, and the scalars read off the grid (see :class:`_GridScalarsMixin`). ``w0_fld`` / ``wa_fld``, the
    IDE coupling and DS parameters stay on the grid: they move the growth, not only the background."""


class IDEFOLPSD3PolesEmulator(_GridScalarsMixin, FOLPSD3PolesEmulator):
    r"""The FOLPS (EdS-kernel) bispectrum pt for IDE / DS: :class:`FOLPSD3PolesEmulator` with only the amplitude routed,
    and the scalars read off the grid (see :class:`_GridScalarsMixin`), as :class:`IDEFOLPSDEmulator` for the power spectrum.

    The amplitude is exact: the two linear-pk rows carry it as :math:`A_s` and the damping integrals are computed per
    call from those rows; the ``f_k`` row and ``f0`` are divided by the node's own f (the IDE f_Q of the template's
    'background' growth mode), read back off the grid. ``w0_fld`` / ``wa_fld``, the IDE coupling and DS parameters stay
    on the grid: they move the growth, not only the background."""


class IDEFKPTEmulator(_GridScalarsMixin, FKPTEmulator):
    r"""The IDE fkpt pt (:class:`FKPTJAXIDEPTSpectrum2Poles`) with the amplitude routed exactly.

    Only ``logA`` (or ``A_s``) leaves the grid. ``w0_fld`` / ``wa_fld`` are NOT background-only in
    IDE -- they move the coupling g, the growth and the kernels -- so unlike the template's default
    (``get_scaling_params``) they stay on the grid. The amplitude is exact: the IDE kernel
    coefficients and f_Q are fixed by the background and growth equations, independent of A_s, and
    each table column is a fixed power of sigma8 (the fkpt recipe, built by the same
    ``Kfuncs_to_tables``).

    The scalars (q's, f, sigma8) are read off the grid, the amplitude applied in closed form (see
    :class:`_GridScalarsMixin`): the f the transform divides out is the pt's own f at the node, and the
    same f is put back; f0 = f_Q travels as f0 / f.

    Children, in :meth:`FKPTJAXIDEPTSpectrum2Poles.tree_flatten` order: the scalars, the tables (if
    the pt builds loops), the bispectrum's linear P_cb (``linear.k`` degree 0 and its own k row,
    ``linear.pk`` / ``linear.pknow`` degree 1) and the IDE kernel coefficients (degree 0).
    """
    _IDE_EXCLUDED = ('w0_fld', 'wa_fld')

    def __init__(self, calculator, space, frozen=None, **options):
        if frozen is None:
            frozen = tuple(name for name in calculator.template.get_scaling_params()
                           if name not in self._IDE_EXCLUDED)
        bad = [name for name in frozen if name in self._IDE_EXCLUDED]
        if bad:
            raise ValueError(f'IDEFKPTEmulator: {bad} are not background-only in IDE; keep them on the grid')
        super().__init__(calculator, space, frozen=frozen, **options)

    def set_children_leafnames(self):
        from fkptjax.ide import IDEKernelCoeffs
        calculator = self.calculator
        loops = calculator._loops
        n_w = len(calculator._table_w) if loops else 0
        n_now = len(calculator._table_now) if loops else 0
        self.children_leafnames = (
            list(self._SCALARS)
            + [f'table_w.{index}' for index in range(n_w)]
            + [f'table_now.{index}' for index in range(n_now)]
            + ['linear.k', 'linear.pk', 'linear.pknow']
            + [f'ide.{field}' for field in IDEKernelCoeffs._fields])

    def _layout(self):
        if getattr(self, '_layout_cache', None) is not None:
            return self._layout_cache
        names = self.children_leafnames
        table_w = [name for name in names if name.startswith('table_w.')]
        table_now = [name for name in names if name.startswith('table_now.')]

        def column_degrees(columns):
            # as FKPTEmulator: [k, pk_l, fk_norm, 23 loop columns, 2 zero pads, sigma^2 scalars, f0]
            return [0, 1, 0] + [2] * 23 + [0, 0] + [1] * (len(columns) - 29) + [0]

        degrees, k_rows = {}, {}
        if table_w:
            degrees.update(zip(table_w, column_degrees(table_w)))
            degrees.update(zip(table_now, column_degrees(table_now)))
            k_rows.update(dict.fromkeys(table_w, table_w[0]))
            k_rows.update(dict.fromkeys(table_now, table_now[0]))
        degrees.update({'linear.k': 0, 'linear.pk': 1, 'linear.pknow': 1})
        k_rows.update(dict.fromkeys(('linear.k', 'linear.pk', 'linear.pknow'), 'linear.k'))
        degrees.update({name: 0 for name in names if name.startswith('ide.')})
        layout = {name: name for name in self._SCALARS}
        layout.update(degrees=degrees, k=k_rows,
                      f0_entries=(table_w[-1], table_now[-1]) if table_w else ())
        self._layout_cache = layout
        return layout


class GeoFPTAXPTSpectrum2Poles(Calculator):
    r"""
    GeoFPTAX 1-loop real-space matter power spectrum.
    
    Computes the 1-loop real-space matter power spectrum P_1loop(k) = P11 + P22 + P13
    to be used as input to the bispectrum integrals.
    
    Exposes ``pk_1loop``, ``f``, ``qpar``, ``qper``, ``sigma8``, ``fsigma8``, ``sigma8_fid``, ``h``.
    
    Parameters
    ----------
    k : array, default=None
        Output wavenumbers [h/Mpc] for the 1-loop power spectrum.
        Defaults to np.geomspace(1e-3, 1.0, 500).
    template : DirectSpectrum2Template, default=None
        Power spectrum template providing the linear power spectrum.
    """
    
    @classmethod
    def install(cls, installer):
        installer.pip('git+https://github.com/dforero0896/geofptax')
    
    @classmethod
    def propose_params(cls, tracers=None):
        """Return a proposed (empty) :class:`~desilike.parameter.VariableCollection`: this
        calculator owns no parameters; cosmological parameters come from the ``template`` dependency."""
        return propose_params_multitracer([], tracers)
    
    def __init__(self, k=None, template=None, tracers=None, params=None, **kwargs):
        # Nodes (Calculator deps) and their update() live in __init__.
        vc = type(self).propose_params(tracers=tracers)
        if params is not None:
            vc = vc + VariableCollection(params)
        assign_params(self, vc, tracers)
        
        if k is None:
            k = np.geomspace(1e-3, 1.0, 500)
        self.k = np.asarray(k, dtype='f8')
        
        if template is None:
            template = DirectSpectrum2Template()
        self.template = template
        self.template.update(with_now='peakaverage')
        
        # Ensure template has wide enough k-grid for 1-loop integrals
        k_min = min(1e-4, self.k[0] / 2.)
        k_max = max(1., self.k[-1] * 2.)
        self.template.update(k=np.geomspace(k_min, k_max, 500))
    
    def __post_init__(self, k=None, template=None, tracers=None, params=None, **kwargs):
        # Non-node setup only.
        from geofptax.kernels import pt_kernel, weights_trapz
        
        # Integration grid for 1-loop computation
        q_min = min(self.template.k[0] * 0.5, 1e-4)
        q_max = max(self.template.k[-1] * 2.0, 1.0)
        self._q = jnp.geomspace(q_min, q_max, 500)
        self._wq = weights_trapz(self._q)
        
        # Compute the static 1-loop kernel
        self._kernel13_d = pt_kernel(self.k, self._q, self._wq)
    
    def __call__(self):
        from geofptax.kernels import pt_pk_1loop
        
        # Get cosmological quantities from template
        self.f = self.template.f
        self.qpar = self.template.qpar
        self.qper = self.template.qper
        self.sigma8 = self.template.sigma8
        self.fsigma8 = self.template.fsigma8
        self.sigma8_fid = self.template.sigma8_fid
        self.z = float(self.template.z)
        #self.h = self.template.h if hasattr(self.template, 'h') else self.template.cosmo['h']
        
        # 1. Interpolate linear power spectrum to the integration grid
        pk_q = jnp.interp(self._q, self.template.k, self.template.pk_dd)
        
        # 2. Compute 1-loop real-space matter power spectrum
        pk11, pk22, pk13 = pt_pk_1loop(self.k, self._q, self._wq, pk_q, self._kernel13_d)
        self.pk_1loop = pk11 + pk22 + pk13
        
        return self.pk_1loop
    
    def tree_flatten(self):
        children = [self.pk_1loop, self.f, self.qpar, self.qper, 
                    self.sigma8, self.fsigma8, self.sigma8_fid,
                    self.z]
        aux = {'k': self.k}
        return children, aux
    
    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        (obj.pk_1loop, obj.f, obj.qpar, obj.qper, 
         obj.sigma8, obj.fsigma8, obj.sigma8_fid,
         obj.z) = children
        obj.k = aux['k']
        return obj


class GeoFPTAXTracerSpectrum3Poles(Calculator):
    r"""
    GeoFPTAX tracer bispectrum multipoles in the Sugiyama basis.
    
    Computes the redshift-space bispectrum multipoles ``B_{l1 l2 L}(k1, k2)`` using
    the GeoFPTAX kernels. It uses a :class:`GeoFPTAXPTSpectrum2Poles` dependency
    to provide the 1-loop real-space matter power spectrum.
    
    Parameters
    ----------
    k : array, shape (N, 2) or (N, 3), default=None
        Output wavenumber pairs/triangles [h/Mpc].
        For ``basis='sugiyama'``: shape ``(N, 2)`` of ``(k1, k2)`` pairs.
        For ``basis='scoccimarro'``: shape ``(N, 3)`` of ``(k1, k2, k3)`` triangles.
    pt : GeoFPTAXPTSpectrum2Poles, default=None
        PT calculator providing the 1-loop real-space matter power spectrum.
        Defaults to a new :class:`GeoFPTAXPTSpectrum2Poles`.
    template : template calculator, default=None
        Forwarded to ``pt`` if given. Defaults to :class:`DirectSpectrum2Template`.
    ells : tuple of (int, int, int), default=None
        Bispectrum multipole triplets ``(l1, l2, L)``.
        Defaults to ``((0, 0, 0), (2, 0, 2))`` for Sugiyama and 
        ``((0, 0, 0), (2, 0, 0))`` for Scoccimarro.
    basis : str, default='sugiyama'
        Bispectrum basis: ``'sugiyama'`` or ``'scoccimarro'``.
    geo_expansion : str, default='poly'
        Geometric expansion for the Sugiyama basis: ``'poly'`` or ``'pade'``.
        Ignored for the Scoccimarro basis.
    prior_basis : str, default='physical_aap'
        Bias / counterterm / stochastic parameterization.
    nbar : float, default=1e-4
        Number density [(Mpc/h)^-3]. Stochastic parameters are in units of ``1/nbar``.
    num_points : int, default=10
        Number of Gauss-Legendre points per angular dimension for the integration.
    """
    
    @classmethod
    def install(cls, installer):
        installer.pip('git+https://github.com/dforero0896/geofptax')
    
    @classmethod
    def propose_params(cls, tracers=None, prior_basis='physical_aap'):
        """Return a proposed :class:`~desilike.parameter.VariableCollection` for this theory."""
        physical = (prior_basis != 'standard')
        if physical:
            auto_params = [
                Parameter('b1', value=1.5, prior=dict(dist='uniform', limits=[0.1, 8.]), ref=dict(dist='norm', loc=1.5, scale=0.1), latex='b_1'),
                Parameter('b2', value=0., prior=dict(dist='norm', loc=0., scale=20.), ref=dict(dist='norm', loc=0., scale=1.), latex='b_2'),
                Parameter('bs', value=0., prior=dict(dist='norm', loc=0., scale=20.), ref=dict(dist='norm', loc=0., scale=1.), latex='b_s'),
                Parameter('sn0', value=0., prior=dict(dist='norm', loc=0., scale=2.), ref=dict(dist='norm', loc=0., scale=1.), latex='s_{n,0}'),
                Parameter('A_B', value=0., prior=dict(dist='norm', loc=0., scale=5.), ref=dict(dist='norm', loc=0., scale=1.), latex='A_B'),
                Parameter('sigma_B', value=5., prior=dict(dist='uniform', limits=[0., 10.]), ref=dict(dist='norm', loc=5., scale=1.), latex=r'\sigma_B'),
            ]
        else:
            auto_params = [
                Parameter('b1', value=2., prior=dict(limits=[0., 10.]), ref=dict(limits=[1.4, 1.6]), latex='b_1'),
                Parameter('b2', value=0., prior=dict(limits=[-50., 50.]), ref=dict(limits=[-1., 1.]), latex='b_2'),
                Parameter('bs', value=0., prior=None, ref=dict(limits=[-1., 1.]), latex='b_s'),
                Parameter('sn0', value=0., prior=None, ref=dict(dist='norm', loc=0., scale=1.), latex='s_{n,0}'),
                Parameter('A_B', value=0., prior=None, ref=dict(dist='norm', loc=0., scale=1.), latex='A_B'),
                Parameter('sigma_B', value=5., prior=None, ref=dict(dist='norm', loc=5., scale=1.), latex=r'\sigma_B'),
            ]
        return propose_params_multitracer(auto_params, tracers)
    
    def __init__(self, k=None, pt=None, ells=None, template=None, basis='sugiyama',
                 geo_expansion='poly', prior_basis='physical_aap',
                 tracers=None, params=None, **kwargs):
        # Validate basis
        if basis not in ('sugiyama', 'scoccimarro'):
            raise ValueError(f"basis must be 'sugiyama' or 'scoccimarro', got {basis!r}")
        
        # Nodes (Parameters + Calculator deps) and their update() live in __init__.
        vc = type(self).propose_params(tracers=tracers, prior_basis=prior_basis)
        if params is not None:
            vc = vc + VariableCollection(params)
        assign_params(self, vc, tracers)
        
        # Set default k based on basis
        if k is None:
            if basis == 'sugiyama':
                k = np.column_stack([np.linspace(0.01, 0.1, 11)] * 2)
            else:  # scoccimarro
                k_diag = np.linspace(0.01, 0.1, 11)
                k = np.column_stack([k_diag, k_diag, k_diag])  # equilateral triangles
        
        # Convert to array and validate shape
        k = np.atleast_2d(np.asarray(k, dtype='f8'))
        if basis == 'sugiyama':
            if k.shape[1] != 2:
                raise ValueError(
                    f"For basis='sugiyama', k must have shape (N, 2) representing (k1, k2) pairs, "
                    f"got shape {k.shape}"
                )
        else:  # scoccimarro
            if k.shape[1] != 3:
                raise ValueError(
                    f"For basis='scoccimarro', k must have shape (N, 3) representing (k1, k2, k3) triangles, "
                    f"got shape {k.shape}"
                )
            # Validate triangle inequality using the exact same threshold as geofptax
            k1, k2, k3 = k[:, 0], k[:, 1], k[:, 2]
            threshold = 1.1 * 2 * np.pi / 1000.0
            valid = (k1 + k2 - k3 >= threshold) & (k1 + k3 - k2 >= threshold) & (k2 + k3 - k1 >= threshold)
            if not np.all(valid):
                n_invalid = np.sum(~valid)
                raise ValueError(
                    f"{n_invalid} out of {len(k)} triangles violate the triangle inequality "
                    f"(threshold={threshold:.4f}). Each triangle must satisfy the condition."
                )
        
        self.k = k
        self.basis = basis
        
        # Set default ells based on basis
        if ells is None:
            if basis == 'sugiyama':
                ells = ((0, 0, 0), (2, 0, 2))
            else:  # scoccimarro
                ells = ((0, 0, 0), (2, 0, 0))
        self.ells = tuple(tuple(int(e) for e in ell) for ell in ells)
        
        # PT dependency
        if pt is None:
            pt = GeoFPTAXPTSpectrum2Poles(tracers=tracers)
        self.pt = pt
        
        # template is forwarded to pt if given
        if template is not None:
            self.pt.update(template=template)
    
    def __post_init__(self, k=None, pt=None, ells=None, template=None, basis='sugiyama',
                      geo_expansion='poly', prior_basis='physical_aap',
                      nbar=1e-4, num_points=10, tracers=None, **kwargs):
        # Non-node setup only.
        self._prior_basis = str(prior_basis)
        self._geo_expansion = str(geo_expansion)
        self._nbar = float(nbar)
        self._num_points = int(num_points)
        
        if basis == 'sugiyama' and self._geo_expansion not in ('poly', 'pade'):
            raise ValueError(f"geo_expansion must be 'poly' or 'pade', got {self._geo_expansion!r}")
    
    def __call__(self):
        from geofptax.kernels import bk_sugiyama_multip, bk_multip
        
        # Get cosmological quantities from PT
        f = self.pt.f
        qpar = self.pt.qpar
        qper = self.pt.qper
        z = self.pt.z
        sigma8 = self.pt.sigma8
        sigma8_fid = self.pt.sigma8_fid
        A_AP = 1. / (qper**2 * qpar)
        
        # Amplitude rescaling factor for prior renormalization
        A = sigma8 / sigma8_fid
        
        # Map parameters to the geofptax cosm_par array:
        # [f, q_par, q_perp, b1, b2, bs, sn0 (A_P), A_B, sigma_B]
        if self._prior_basis == 'standard':
            b1 = self.b1.value
            b2 = self.b2.value
            bs = self.bs.value
            sn0 = self.sn0.value / self._nbar
            A_B = self.A_B.value
            sigma_B = self.sigma_B.value
        elif self._prior_basis in ['physical', 'physical_aap']:
            if 'aap' not in self._prior_basis:
                A_AP = 1.
            # Apply sigma8 renormalization to the bias parameters
            b1 = self.b1.value / (A * A_AP**0.5)
            b2 = self.b2.value / (A**2 * A_AP**0.5)
            bs = self.bs.value / (A**2 * A_AP**0.5)
            # Stochastic parameters
            sn0 = self.sn0.value / A_AP / self._nbar
            A_B = self.A_B.value / A_AP
            sigma_B = self.sigma_B.value
        else:
            raise ValueError(f"Unknown prior_basis={self._prior_basis!r}")
        
        # Build the 9-element cosm_par array for geofptax kernels
        cosm_par = jnp.array([
            f,           # 0: growth rate
            qpar,        # 1: alpha_par (AP parameter)
            qper,        # 2: alpha_perp (AP parameter)
            b1,          # 3: b1 (already sigma8-renormalized)
            b2,          # 4: b2 (already sigma8-renormalized)
            bs,          # 5: bs (already sigma8-renormalized)
            sn0,         # 6: A_P
            A_B,         # 7: A_B
            sigma_B      # 8: sigma_fog
        ])
        
        # Get the 1-loop power spectrum from PT
        pk_1loop = self.pt.pk_1loop
        kp = self.pt.k
        
        # Compute bispectrum multipoles based on the chosen basis
        if self.basis == 'sugiyama':
            # Sugiyama basis: k has shape (N, 2) representing (k1, k2) pairs
            bk_dict = bk_sugiyama_multip(
                k1=self.k[:, 0], k2=self.k[:, 1], kp=kp, pk=pk_1loop,
                cosm_par=cosm_par, redshift=z,
                num_points=self._num_points, geo_expansion=self._geo_expansion
            )
            # Map the requested ells to the dict keys
            ells_to_key = {
                (0, 0, 0): '000', (1, 1, 0): '110', (2, 2, 0): '220',
                (0, 2, 2): '022', (2, 0, 2): '202', (1, 1, 2): '112',
                (2, 2, 2): '222'
            }
            poles = []
            for ell in self.ells:
                key = ells_to_key.get(ell)
                if key is None:
                    raise ValueError(
                        f"Multipole {ell} not supported in Sugiyama basis. "
                        f"Available: {list(ells_to_key.keys())}"
                    )
                poles.append(bk_dict[key])
            self.poles = jnp.stack(poles, axis=0)
        else:  # scoccimarro basis
            # Scoccimarro basis: k has shape (N, 3) representing (k1, k2, k3) triangles
            # Use the same triangle array for all 4 multipole configurations
            bk_dict = bk_multip(
                self.k, self.k, self.k, self.k, kp, pk_1loop,
                cosm_par=cosm_par, redshift=z,
                num_points=self._num_points
            )
            # Map the requested ells to the dict keys
            ells_to_key = {
                (0, 0, 0): '000', (2, 0, 0): '200', (0, 2, 0): '020', (0, 0, 2): '002'
            }
            poles = []
            for ell in self.ells:
                key = ells_to_key.get(ell)
                if key is None:
                    raise ValueError(
                        f"Multipole {ell} not supported in Scoccimarro basis. "
                        f"Available: {list(ells_to_key.keys())}"
                    )
                poles.append(bk_dict[key])
            self.poles = jnp.stack(poles, axis=0)
        
        return self.poles
    
    def tree_flatten(self):
        return [self.poles], {'k': self.k, 'ells': self.ells, 'basis': self.basis, 'geo_expansion': self._geo_expansion}
    
    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.poles = children[0]
        obj.k = aux['k']
        obj.ells = aux['ells']
        obj.basis = aux['basis']
        obj._geo_expansion = aux['geo_expansion']
        return obj
