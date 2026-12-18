"""
BAO power spectrum template for galaxy clustering.

Classes
-------
BAOSpectrum2Template
    Fiducial-cosmology BAO template: power spectra and AP distances computed once from
    cosmoprimo at build time; scaled at evaluation time by free AP and growth-rate params.
FixedSpectrum2Template
    Fixed template: power spectrum and growth rate pinned to a fiducial cosmology, with
    no free parameters at all (no AP distortion, no growth-rate rescaling).
ShapeFitSpectrum2Template
    BAO template with ShapeFit tilt parameterisation (dm, dn).
DirectSpectrum2Template
    Direct template: power spectrum computed at every evaluation from a
    :class:`CosmoprimoCosmology` dependency.
BAOPhaseShiftSpectrum2Template
    BAO template with Baumann et al. 2018 N_eff-induced phase shift parameterisation.
TurnOverSpectrum2Template
    Template based on the matter power-spectrum turn-over scale.
DirectWiggleSplitSpectrum2Template
    Direct template with explicit wiggle/no-wiggle split and BAO dilation.
BAOTheory
    Extracts BAO distance parameters (DH/rd, DM/rd, DV/rd, qpar, qper, qiso, qap) from a cosmology.
BAOPhaseShiftTheory
    BAO extractor extended with the neutrino-driven BAO phase shift (N_eff, baoshift).
TurnOverTheory
    Extracts turn-over observables (kTO, DV*kTO, DH/DM, qto, qap) from a cosmology.

Spectrum2Template contract
---------------------------
PT calculators (FOLPS, fkptjax, REPT Velocileptors, Kaiser, TNS, etc.) read template
outputs directly off ``self.template``, not through a shared base-class accessor, so
every concrete ``Spectrum2Template`` subclass must set the following attributes by the
time ``__call__`` returns (and include them in ``tree_flatten``/``tree_unflatten``):

    k, z            : output k-grid [h/Mpc] and effective redshift (set in __post_init__,
                      not __call__ -- they are fixed at build time). By existing
                      convention ``k`` (but not ``z``) is included in ``tree_flatten``'s
                      aux dict, so it survives a tree_flatten/tree_unflatten round trip.
    pk_dd, pknow_dd : full and no-wiggle linear power spectra on `k`.
    f, f0, fk       : growth rate (sigma8-based, scale-independent), its low-k limit, and
                      its k-dependent value (from the power-spectrum ratio P_theta/P_delta).
    qpar, qper      : Alcock-Paczynski distortion ratios (line-of-sight, transverse).
    sigma8, fsigma8, sigma8_fid :
                      sigma8(z) and fsigma8(z) for the current parameters, and the
                      *fiducial* sigma8(z). Some PT classes use sigma8_fid for amplitude
                      rescaling, e.g. A = sigma8 / sigma8_fid in FOLPSTracerSpectrum2Poles.
                      If a template has no amplitude-rescaling parameter, sigma8 simply
                      equals sigma8_fid and fsigma8 = f * sigma8.
    ap_k_mu(k, mu)  : method returning (jac, kap, muap) for AP-distorting a (k, mu) grid.

"""

import numpy as np
import jax
import jax.numpy as jnp

from ...base import Calculator
from ...parameter import Parameter, VariableCollection
from ..primordial_cosmology import CosmoprimoCosmology, _get_fiducial
# the analytic w0waCDM scalars; imported here as well because callers have always read them off this module
from cosmoprimo.emulators.analytic import fourier_analytic_scales  # noqa: F401
from ._multitracer import propose_params_multitracer, assign_params
from .wiggle import get_wiggle_estimator, default_fine_grid as _wiggle_fine_grid


_kw_pk = dict(extrap_kmin=1e-7, extrap_kmax=1e2)  # cosmoprimo pk_interpolator kwargs


# ── Base class ────────────────────────────────────────────────────────────────

class Spectrum2Template(Calculator):
    """Base class for all 2-point power-spectrum template calculators.

    Subclassed by :class:`BAOSpectrum2Template`, :class:`ShapeFitSpectrum2Template`,
    and :class:`DirectSpectrum2Template` so that code can use ``isinstance`` checks
    rather than duck-typing on constructor kwargs.

    It also carries the *scaling* protocol, which is what lets an exact-scaling emulator
    (:class:`_ScaledEmulator` and its subclasses) work over any
    template rather than only the direct one.  A pt reaches several of its template's parameters
    only through the background scalars ``(qpar, qper, f, f0, sigma8, fsigma8)``, so those
    parameters can be divided out at fit time and put back exactly at prediction -- costing no
    grid nodes, and unbounded, since nothing about them is interpolated.  Two questions decide
    that, and only the template can answer either:

    - **which parameters** those are -- :meth:`get_scaling_params`;
    - **how the scalars are obtained** at deploy time, once the template itself has been pruned
      out of the emulated pipeline -- ``get_emulator_cls(quantities='scaling')``.

    The defaults here say "all of my scalars are closed-form in my own parameters, so run me",
    which is true of every template but :class:`DirectSpectrum2Template`.
    """
    #: AP parameter names, whichever ``apmode`` produced them.  A template that has any of these
    #: reaches a pt through the AP grid alone, which an exact-scaling emulator rebuilds exactly.
    _ap_scaling_params = ('qpar', 'qper', 'qiso', 'qap')
    #: Parameters other than the AP ones that reach a pt only through the background scalars.
    _extra_scaling_params = ()

    @classmethod
    def get_emulator_cls(cls, quantities=None):
        """The emulator class for this template, or ``None`` for "nothing special to declare".

        ``quantities=None`` asks about the whole pytree state -- today's meaning, and the only
        one :func:`desilike.emulators.Emulator` asks about.

        ``quantities='scaling'`` asks instead how the background scalars are to be obtained at
        deploy time.  ``None`` then reads "my scalars are closed-form in my own parameters, so
        run me": an exact-scaling emulator compiles a graph over the template and evaluates it,
        which is exact and costs nothing.  A template whose scalars need the cosmology --
        :class:`DirectSpectrum2Template` -- names the calculator carrying them instead
        (:class:`ScalingScalars`), which must offer ``calculator_from_template(template, cosmo=None)``.
        """
        if quantities == 'scaling':
            return None
        return super().get_emulator_cls()

    def get_scaling_params(self):
        r"""The parameters that reach a pt ONLY through the background scalars.

        An exact-scaling emulator routes these rather than expanding them, so they cost no nodes
        and may be varied outside the trained box.  Returned in full: the emulator intersects
        them with the space it was given, so naming a parameter this template does not vary is
        harmless.
        """
        params = getattr(self, 'params', None)
        if params is None:
            return ()
        return tuple(name for name in self._ap_scaling_params + self._extra_scaling_params
                     if name in params)


# ── AP distortion ─────────────────────────────────────────────────────────────

def _ap_k_mu(k, mu, qpar, qper):
    """Alcock-Paczynski distortion of (k, mu) grid.

    k   : (...,) or broadcastable
    mu  : (...,) or broadcastable
    Returns (jac, kap, muap) of same broadcast shape.
    """
    qap = qpar / qper
    jac = 1. / (qpar * qper**2)
    factorap = jnp.sqrt(1. + mu**2 * (1. / qap**2 - 1.))
    kap = k / qper * factorap
    muap = mu / qap / factorap
    return jac, kap, muap


# ── shared helper ─────────────────────────────────────────────────────────────

def _ap_auto_params(apmode):
    """Return the AP Parameter list for the given *apmode*.  Raises on unknown mode."""
    _ap_prior = dict(limits=[0.8, 1.2])
    _ap_ref = dict(dist='norm', loc=1., scale=0.05)
    _ap_fd = 0.008
    if apmode == 'qparqper':
        return [Parameter('qpar', value=1., prior=_ap_prior, ref=_ap_ref, fd=dict(eps=_ap_fd), latex=r'q_{\parallel}'),
                Parameter('qper', value=1., prior=_ap_prior, ref=_ap_ref, fd=dict(eps=_ap_fd), latex=r'q_{\perp}')]
    if apmode == 'qisoqap':
        return [Parameter('qiso', value=1., prior=_ap_prior, ref=_ap_ref, fd=dict(eps=_ap_fd), latex=r'q_{\mathrm{iso}}'),
                Parameter('qap', value=1., prior=_ap_prior, ref=_ap_ref, fd=dict(eps=_ap_fd), latex=r'q_{\mathrm{ap}}')]
    if apmode == 'qiso':
        return [Parameter('qiso', value=1., prior=_ap_prior, ref=_ap_ref, fd=dict(eps=_ap_fd), latex=r'q_{\mathrm{iso}}')]
    if apmode == 'qap':
        return [Parameter('qap', value=1., prior=_ap_prior, ref=_ap_ref, fd=dict(eps=_ap_fd), latex=r'q_{\mathrm{ap}}')]
    raise ValueError(f"apmode must be one of 'qparqper', 'qisoqap', 'qiso', 'qap'; got {apmode!r}")


# ── BAO template ──────────────────────────────────────────────────────────────

class BAOSpectrum2Template(Spectrum2Template):
    r"""
    BAO power spectrum template based on a fixed fiducial cosmology.

    The fiducial power spectra, growth rates, and BAO distances are computed once from
    cosmoprimo at build time (``__post_init__``). At evaluation time (``__call__``),
    power spectra are copied from fiducial arrays and the growth rate and distances are
    scaled by the free parameters.

    Parameters
    ----------
    k : array, default=None
        Wavenumbers [h/Mpc]. Defaults to np.logspace(-3, 1, 400).
    z : float, default=1.
        Effective redshift.
    fiducial : str, tuple, dict, or cosmoprimo.Cosmology, default='DESI'
        Fiducial cosmology. A string is looked up as ``cosmoprimo.fiducial.<name>()``.
    with_now : str or False, default='peakaverage'
        Engine for the BAO-filtered smooth power spectrum ('peakaverage', 'wallish2018').
        Set to False to skip (pknow_dd is set equal to pk_dd).
    only_now : bool, default=False
        Replace pk_dd with pknow_dd so wiggles are absent from the model.
    apmode : str, default='qparqper'
        AP parameterization. One of:

        - 'qparqper': free parameters ``qpar`` (LOS scaling) and ``qper`` (transverse scaling).
        - 'qisoqap':  free parameters ``qiso`` and ``qap = qpar / qper``.
        - 'qiso':     single isotropic parameter ``qiso``.
        - 'qap':      single AP parameter ``qap``.
    eta : float, default=1./3.
        Exponent in  qiso = qpar**eta * qper**(1 - eta).

    Attributes set by ``__call__``
    --------------------------------
    pk_dd, pknow_dd : ndarray, shape (n_k,)
        Full and smooth (no-wiggle) power spectra at ``self.k``.
    f, f0, fk : float or ndarray
        Growth rate f = d ln D / d ln a;  f0 is the k->0 limit, fk is k-dependent.
    qpar, qper : float
        AP distortion ratios, derived from the sampled apmode parameters.
    sigma8, fsigma8, sigma8_fid : float
        Fixed at the fiducial value (no amplitude-rescaling parameter); fsigma8 tracks
        the df-scaled growth rate.
    DH_over_rd, DM_over_rd, DV_over_rd : float
        BAO distance ratios scaled by the AP parameters.
    """

    #: ``df`` scales f, f0 and fk alike; the spectra themselves are pinned to the fiducial, so
    #: an exact-scaling emulator has nothing left to expand -- see `get_scaling_params`.
    _extra_scaling_params = ('df',)

    @classmethod
    def install(cls, installer):
        installer.pip('git+https://github.com/cosmodesi/cosmoprimo')

    @classmethod
    def propose_params(cls, apmode='qparqper'):
        """Return a proposed :class:`~desilike.parameter.VariableCollection` for this template.

        Parameters
        ----------
        apmode : str, default='qparqper'
            AP parameterization: one of ``'qparqper'``, ``'qisoqap'``, ``'qiso'``, ``'qap'``.

        Returns
        -------
        VariableCollection
        """
        return propose_params_multitracer(
            _ap_auto_params(apmode) + [
                Parameter('df', value=1., fixed=True, prior=dict(limits=[0., 2.]),
                          ref=dict(dist='norm', loc=1., scale=0.05), fd=dict(eps=0.02), latex=r'\delta f'),
            ], tracers=None)

    def __init__(self, k=None, z=1., fiducial='DESI', with_now='peakaverage',
                 only_now=False, apmode='qparqper', eta=1. / 3., params=None):
        # AP parameters — created here so they appear in __dict__ for graph scan.
        vc = type(self).propose_params(apmode=str(apmode))
        if params is not None:
            vc = vc + VariableCollection(params)
        assign_params(self, vc, None)
        # self.params keeps the apmode Parameters reachable by name, independent of the
        # public self.qpar/self.qper attribute, which __call__ reassigns to the derived
        # plain output value (see the module docstring contract). _qpar_qper() reads from
        # self.params rather than self.qpar/self.qper so it survives that reassignment.
        self.params = vc

    def __post_init__(self, k=None, z=1., fiducial='DESI', with_now='peakaverage',
                      only_now=False, apmode='qparqper', eta=1. / 3., params=None):
        from cosmoprimo import PowerSpectrumBAOFilter, constants

        self._apmode = str(apmode)
        self._eta = float(eta)
        self._only_now = bool(only_now)

        if k is None:
            k = np.logspace(-3., 1., 400)
        self.k = np.asarray(k, dtype='f8')
        self.z = float(z)

        self._fiducial = _get_fiducial(fiducial)

        fo = self._fiducial.get_fourier()
        sigma8 = fo.sigma8_z(z, of='delta_cb')
        fsigma8 = fo.sigma8_z(z, of='theta_cb')
        self._sigma8_fid = float(sigma8)
        self._f_fid = float(fsigma8 / sigma8)

        pk_interp = fo.pk_interpolator(of='delta_cb', **_kw_pk).to_1d(z=z)
        ptt_interp = fo.pk_interpolator(of='theta_cb', **_kw_pk).to_1d(z=z)

        k0 = 1e-3  # low-k limit for f0
        self._f0_fid = float(np.sqrt(ptt_interp(k0) / pk_interp(k0)))
        self._fk_fid = np.sqrt(ptt_interp(self.k) / pk_interp(self.k))
        self._pk_dd_fid = pk_interp(self.k)

        if with_now:
            bao_filter = PowerSpectrumBAOFilter(pk_interp, engine=with_now, cosmo=self._fiducial, cosmo_fid=self._fiducial)
            self._pknow_dd_fid = bao_filter.smooth_pk_interpolator()(self.k)
        else:
            self._pknow_dd_fid = self._pk_dd_fid

        # Fiducial BAO distance ratios
        rd = self._fiducial.rs_drag
        self._rs_drag_fid = float(rd)
        DH_fid = constants.c / 1e3 / (100. * self._fiducial.efunc(z))
        DM_fid = self._fiducial.comoving_transverse_distance(z)
        DV_fid = DH_fid**eta * DM_fid**(1. - eta) * z**(1. / 3.)
        self._DH_over_rd_fid = float(DH_fid / rd)
        self._DM_over_rd_fid = float(DM_fid / rd)
        self._DV_over_rd_fid = float(DV_fid / rd)
        self.sigma8_fid = jnp.asarray(self._sigma8_fid)

    def _qpar_qper(self):
        """Convert current apmode parameter values to (qpar, qper)."""
        if self._apmode == 'qparqper':
            return self.params['qpar'].value, self.params['qper'].value
        if self._apmode == 'qiso':
            q = self.params['qiso'].value
            return q, q
        if self._apmode == 'qap':
            qap = self.params['qap'].value
            return qap ** (1. - self._eta), qap ** (-self._eta)
        # qisoqap
        qiso, qap = self.params['qiso'].value, self.params['qap'].value
        return qiso * qap ** (1. - self._eta), qiso * qap ** (-self._eta)

    def ap_k_mu(self, k, mu):
        """Apply AP distortion to a (k, mu) grid; returns (jac, kap, muap)."""
        qpar, qper = self._qpar_qper()
        return _ap_k_mu(k, mu, qpar, qper)

    def __call__(self):
        # Power spectra: fixed at fiducial (no cosmo call at eval time).
        self.pk_dd = self._pk_dd_fid
        self.pknow_dd = self._pknow_dd_fid
        if self._only_now:
            self.pk_dd = self._pknow_dd_fid

        # Growth rate scaled by df.
        df = self.df.value
        self.f = self._f_fid * df
        self.f0 = self._f0_fid * df
        self.fk = self._fk_fid * df

        # AP parameters and BAO distances, both derived from the sampled apmode params.
        qpar, qper = self._qpar_qper()
        self.qpar = qpar
        self.qper = qper
        self.DH_over_rd = qpar * self._DH_over_rd_fid
        self.DM_over_rd = qper * self._DM_over_rd_fid
        self.DV_over_rd = qpar ** self._eta * qper ** (1. - self._eta) * self._DV_over_rd_fid
        self.F_AP = self.DM_over_rd / self.DH_over_rd

        # No amplitude-rescaling parameter: sigma8 stays at its fiducial value;
        # fsigma8 tracks the df-scaled growth rate.
        self.sigma8 = jnp.asarray(self._sigma8_fid)
        self.fsigma8 = self.f * self.sigma8
        self.sigma8_fid = jnp.asarray(self._sigma8_fid)

        return self.pk_dd

    def tree_flatten(self):
        return ([self.pk_dd, self.pknow_dd, self.f, self.f0, self.fk, self.qpar, self.qper,
                 self.sigma8, self.fsigma8, self.sigma8_fid], {'k': self.k})

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        (obj.pk_dd, obj.pknow_dd, obj.f, obj.f0, obj.fk, obj.qpar, obj.qper,
         obj.sigma8, obj.fsigma8, obj.sigma8_fid) = children
        obj.k = aux['k']
        return obj


# ── Fixed template ────────────────────────────────────────────────────────────

class FixedSpectrum2Template(Spectrum2Template):
    r"""
    Fixed power spectrum template.

    Power spectrum and growth rate are pinned to a fixed fiducial cosmology, with
    no free parameters at all: no Alcock-Paczynski distortion (``qpar = qper = 1``)
    and no growth-rate rescaling. Useful e.g. for forecasts/validation against a
    fiducial cosmology, or as a placeholder template when AP/growth-rate freedom is
    not wanted.

    Parameters
    ----------
    k : array, default=None
        Wavenumbers [h/Mpc]. Defaults to np.logspace(-3, 1, 400).
    z : float, default=1.
        Effective redshift.
    fiducial : str, tuple, dict, or cosmoprimo.Cosmology, default='DESI'
        Fiducial cosmology. A string is looked up as ``cosmoprimo.fiducial.<name>()``.
    with_now : str or False, default='peakaverage'
        Engine for the BAO-filtered smooth power spectrum ('peakaverage', 'wallish2018').
        Set to False to skip (pknow_dd is set equal to pk_dd).
    only_now : bool, default=False
        Replace pk_dd with pknow_dd so wiggles are absent from the model.

    Attributes set by ``__call__``
    --------------------------------
    pk_dd, pknow_dd : ndarray, shape (n_k,)
        Full and smooth (no-wiggle) power spectra at ``self.k``, fixed to the fiducial cosmology.
    f, f0, fk : float or ndarray
        Growth rate, fixed to the fiducial cosmology.
    qpar, qper : float
        Always 1 (no AP distortion).
    sigma8, fsigma8, sigma8_fid : float
        Fixed at the fiducial value (no amplitude-rescaling parameter); fsigma8 = f * sigma8.
    """

    @classmethod
    def install(cls, installer):
        installer.pip('git+https://github.com/cosmodesi/cosmoprimo')

    @classmethod
    def propose_params(cls):
        """No free parameters at all."""
        return VariableCollection()

    def __init__(self, k=None, z=1., fiducial='DESI', engine='class', with_now='peakaverage', only_now=False):
        self._fiducial = CosmoprimoCosmology(engine=engine, fiducial=fiducial)
        _get_fiducial(fiducial, calculator=self._fiducial)  # runs _fiducial at fiducial params (sets _cosmo)

    @property
    def cosmo(self):
        return self._fiducial

    def __post_init__(self, k=None, z=1., fiducial='DESI', engine='class', with_now='peakaverage', only_now=False):
        from cosmoprimo import PowerSpectrumBAOFilter

        self._only_now = bool(only_now)

        if k is None:
            k = np.logspace(-3., 1., 400)
        self.k = np.asarray(k, dtype='f8')
        self.z = float(z)

        _cosmo = self._fiducial._cosmo
        self._rs_drag_fid = float(_cosmo.rs_drag)

        fo = _cosmo.get_fourier()
        sigma8 = fo.sigma8_z(z, of='delta_cb')
        fsigma8 = fo.sigma8_z(z, of='theta_cb')
        self._sigma8_fid = float(sigma8)
        self._f_fid = float(fsigma8 / sigma8)

        pk_interp = fo.pk_interpolator(of='delta_cb', **_kw_pk).to_1d(z=z)
        ptt_interp = fo.pk_interpolator(of='theta_cb', **_kw_pk).to_1d(z=z)

        k0 = 1e-3  # low-k limit for f0
        self._f0_fid = float(np.sqrt(ptt_interp(k0) / pk_interp(k0)))
        self._fk_fid = np.sqrt(ptt_interp(self.k) / pk_interp(self.k))
        self._pk_dd_fid = pk_interp(self.k)

        if with_now:
            bao_filter = PowerSpectrumBAOFilter(pk_interp, engine=with_now, cosmo=_cosmo, cosmo_fid=_cosmo)
            self._pknow_dd_fid = bao_filter.smooth_pk_interpolator()(self.k)
        else:
            self._pknow_dd_fid = self._pk_dd_fid

    def ap_k_mu(self, k, mu):
        """No AP distortion: identity transform (jac=1, k and mu unchanged)."""
        return _ap_k_mu(k, mu, self.qpar, self.qper)

    def __call__(self):
        self.pk_dd = self._pk_dd_fid
        self.pknow_dd = self._pknow_dd_fid
        if self._only_now:
            self.pk_dd = self._pknow_dd_fid

        self.f = self._f_fid
        self.f0 = self._f0_fid
        self.fk = self._fk_fid
        self.qpar = 1.
        self.qper = 1.
        # No amplitude-rescaling parameter: sigma8 stays at its fiducial value.
        self.sigma8 = jnp.asarray(self._sigma8_fid)
        self.fsigma8 = self.f * self.sigma8
        self.sigma8_fid = jnp.asarray(self._sigma8_fid)

        return self.pk_dd

    def tree_flatten(self):
        return ([self.pk_dd, self.pknow_dd, self.f, self.f0, self.fk, self.qpar, self.qper,
                 self.sigma8, self.fsigma8, self.sigma8_fid], {'k': self.k})

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        (obj.pk_dd, obj.pknow_dd, obj.f, obj.f0, obj.fk, obj.qpar, obj.qper,
         obj.sigma8, obj.fsigma8, obj.sigma8_fid) = children
        obj.k = aux['k']
        return obj

def _tophat_sq(x):
    """Squared spherical top-hat window [3 j1(x)/x]^2, safe at x -> 0."""
    x = jnp.asarray(x)
    small = x < 1e-3
    x_safe = jnp.where(small, 1.0, x)
    w = 3.0 * (jnp.sin(x_safe) - x_safe * jnp.cos(x_safe)) / x_safe ** 3
    w_small = 1.0 - x * x / 10.0 + x ** 4 / 280.0
    return jnp.where(small, w_small, w) ** 2

def sigma8_sq_weights(k, R=8.0):
    r"""Trapezoidal weights w such that ``sigma8**2 = sum(w * pk)`` on a log-spaced grid.

    Computes :math:`w_i = k_i^3 \, W_{\rm TH}^2(k_i R) \, \Delta(\ln k)_i`
    with ``\Delta(\ln k)_i`` the composite-trapezoid edge weights.
    """
    k = np.asarray(k, dtype='f8')
    logk = np.log(k)
    dw = np.empty_like(logk)
    dw[0]  = 0.5 * (logk[1]  - logk[0])
    dw[-1] = 0.5 * (logk[-1] - logk[-2])
    dw[1:-1] = 0.5 * (logk[2:] - logk[:-2])
    return k ** 3 * np.asarray(_tophat_sq(k * R)) * dw

class ShapeFitSpectrum2Template(Spectrum2Template):
    r"""
    ShapeFit power spectrum template.

    Multiplies the fiducial power spectrum by a k-dependent tilt factor controlled by ``dm``, ``dn``,
    ``dc``, ``deps``, ``dgam`` and ``dA``:

    .. math::

        P^{\rm now}(k) \longrightarrow P^{\rm now}\!\left(k e^{-\delta\epsilon}\right)\,
        \exp\!\left[\frac{\delta m}{a} \tanh(a \ln(k/k_p)) + \delta n \ln(k/k_p)
        + \frac{\delta c}{2} \ln^2(k/k_p)\right]

    and the wiggly spectrum is obtained by multiplying the (possibly dilated) no-wiggle one by the
    fiducial wiggle factor :math:`W(k) = P_{\rm fid}/P^{\rm now}_{\rm fid}` raised to
    :math:`1 + \delta\gamma`, so that ``dgam`` rescales the BAO wiggle / baryon-suppression depth
    (a :math:`\omega_b/\omega_m`-like ratio, blind to :math:`h` and :math:`n_s`) and ``deps`` shifts
    the broadband (equality) scale relative to the wiggle phase (a :math:`k_{\rm eq}/r_d`-like ratio,
    also blind to :math:`h` and :math:`n_s`).  ``dc`` is the curvature of :math:`\ln P` at the pivot.
    All three are fixed to their (null) default value, so the default behaviour is exactly the
    Brieden, Gil-Marin & Verde (2021) parameterization; see https://arxiv.org/abs/2106.07641.

    Parameters
    ----------
    k : array, default=None
        Wavenumbers [h/Mpc]. Defaults to np.logspace(-3, 1, 400).
    z : float, default=1.
        Effective redshift.
    fiducial : str, tuple, dict, or cosmoprimo.Cosmology, default='DESI'
        Fiducial cosmology.
    with_now : str or False, default='peakaverage'
        Engine for the no-wiggle power spectrum ('peakaverage', 'wallish2018').
        Set to False to skip (pknow_dd is set equal to pk_dd).
    only_now : bool, default=False
        Replace pk_dd with pknow_dd so wiggles are absent.
    apmode : str, default='qparqper'
        AP parameterization: 'qparqper', 'qisoqap', 'qiso', or 'qap'.
    eta : float, default=1./3.
        Exponent in qiso = qpar**eta * qper**(1 - eta).
    kp : float, default=0.03
        Pivot wavenumber [h/Mpc] for the ShapeFit parameterization.
    a : float, default=0.6
        Steepness parameter in the ShapeFit tilt function.

    Attributes set by ``__call__``
    --------------------------------
    pk_dd, pknow_dd : ndarray, shape (n_k,)
        Full and smooth (no-wiggle) power spectra.
    f, f0, fk : float or ndarray
        Growth rate.
    qpar, qper : float
        AP distortion ratios, derived from the sampled apmode parameters.
    sigma8, fsigma8, sigma8_fid : float
        sigma8 is scaled by sqrt(sigma8_sq_ratio) where sigma8_sq_ratio = dA * exp((dm+dn)/a * tanh(a*ln(r_d_fid/8)));
        fsigma8 = fsigma8_fid * df * sqrt(sigma8_sq_ratio / dA), ensuring fsigma8/sigma8 = f_fid * df / sqrt(dA).
    """

    #: ``df`` scales f, f0 and fk alike, so the fk / f0 shape the loop tables are invariant
    #: under does not move with it; ``dA`` multiplies pk_dd and (sigma8 / sigma8_fid)^2 by the
    #: same factor, so it cancels in the amplitude division.  ``dm``, ``dn`` and ``dc`` tilt the
    #: spectrum (slope, scale-free tilt, curvature at the pivot), ``deps`` dilates the broadband
    #: relative to the wiggle phase and ``dgam`` rescales the wiggle depth; they are the only
    #: parameters an exact-scaling emulator has to expand.
    _extra_scaling_params = ('df', 'dA')

    @classmethod
    def install(cls, installer):
        installer.pip('git+https://github.com/cosmodesi/cosmoprimo')

    @classmethod
    def propose_params(cls, apmode='qparqper'):
        """Return a proposed :class:`~desilike.parameter.VariableCollection` for this template.

        Parameters
        ----------
        apmode : str, default='qparqper'
            AP parameterization: one of ``'qparqper'``, ``'qisoqap'``, ``'qiso'``, ``'qap'``.

        Returns
        -------
        VariableCollection
        """
        return propose_params_multitracer(
            _ap_auto_params(apmode) + [
                Parameter('df', value=1., prior=dict(limits=[0., 10.]),
                          ref=dict(dist='norm', loc=1., scale=0.05), fd=dict(eps=0.02), latex=r'\delta f'),
                Parameter('dm', value=0., prior=dict(limits=[-0.5, 0.5]),
                          ref=dict(dist='norm', loc=0., scale=0.05), fd=dict(eps=0.01), latex=r'\delta m'),
                Parameter('dn', value=0., fixed=True, prior=dict(limits=[-0.5, 0.5]),
                          ref=dict(dist='norm', loc=0., scale=0.05), fd=dict(eps=0.01), latex=r'\delta n'),
                Parameter('dA', value=1., fixed=True, prior=dict(limits=[0., 2.]),
                          ref=dict(dist='norm', loc=1., scale=0.05), fd=dict(eps=0.02), latex=r'\delta A_{p}'),
                Parameter('dc', value=0., fixed=True, prior=dict(limits=[-1., 1.]),
                          ref=dict(dist='norm', loc=0., scale=0.05), fd=dict(eps=0.01), latex=r'\delta c'),
                Parameter('deps', value=0., fixed=True, prior=dict(limits=[-0.3, 0.3]),
                          ref=dict(dist='norm', loc=0., scale=0.02), fd=dict(eps=0.005), latex=r'\delta \epsilon'),
                Parameter('dgam', value=0., fixed=True, prior=dict(limits=[-1., 1.]),
                          ref=dict(dist='norm', loc=0., scale=0.05), fd=dict(eps=0.01), latex=r'\delta \gamma'),
            ], tracers=None)

    def __init__(self, k=None, z=1., fiducial='DESI', with_now='peakaverage',
                 only_now=False, apmode='qparqper', eta=1. / 3., kp=0.03, a=0.6, params=None):
        vc = type(self).propose_params(apmode=str(apmode))
        if params is not None:
            vc = vc + VariableCollection(params)
        assign_params(self, vc, None)
        # See BAOSpectrum2Template.__init__: _qpar_qper() reads from self.params rather
        # than self.qpar/self.qper, since __call__ reassigns those to the derived output.
        self.params = vc

    def __post_init__(self, k=None, z=1., fiducial='DESI', with_now='peakaverage',
                      only_now=False, apmode='qparqper', eta=1. / 3., kp=0.03, a=0.6, params=None):
        from cosmoprimo import PowerSpectrumBAOFilter

        self._apmode = str(apmode)
        self._eta = float(eta)
        self._only_now = bool(only_now)
        self._kp = float(kp)
        self._a = float(a)

        if k is None:
            k = np.logspace(-3., 1., 400)
        self.k = np.asarray(k, dtype='f8')
        self.z = float(z)

        self._fiducial = _get_fiducial(fiducial)
        self._rs_drag_fid = float(self._fiducial.rs_drag)

        fo = self._fiducial.get_fourier()
        sigma8 = fo.sigma8_z(z, of='delta_cb')
        fsigma8 = fo.sigma8_z(z, of='theta_cb')
        self._sigma8_fid = float(sigma8)
        self._fsigma8_fid = float(fsigma8)
        self._f_fid = float(fsigma8 / sigma8)

        pk_interp = fo.pk_interpolator(of='delta_cb', **_kw_pk).to_1d(z=z)
        ptt_interp = fo.pk_interpolator(of='theta_cb', **_kw_pk).to_1d(z=z)

        k0 = 1e-3
        self._f0_fid = float(np.sqrt(ptt_interp(k0) / pk_interp(k0)))
        self._fk_fid = np.sqrt(ptt_interp(self.k) / pk_interp(self.k))
        self._pk_dd_fid = pk_interp(self.k)

        if with_now:
            bao_filter = PowerSpectrumBAOFilter(pk_interp, engine=with_now, cosmo=self._fiducial, cosmo_fid=self._fiducial)
            self._pknow_dd_fid = bao_filter.smooth_pk_interpolator()(self.k)
        else:
            self._pknow_dd_fid = self._pk_dd_fid
        self.sigma8_fid = jnp.asarray(self._sigma8_fid)

        self._s8_weights = sigma8_sq_weights(self.k, R=8.0)
        self._s8_fid_sq  = float(jnp.sum(self._s8_weights * self._pk_dd_fid))
        # Fine grid of the fiducial no-wiggle spectrum, to evaluate the broadband-only dilation
        # ``deps`` (interpolation in ln k), and the fiducial wiggle factor for ``dgam``.  Both are
        # ratios to the same quantity evaluated at deps = 0, so the baseline is exactly recovered.
        k_fine = np.geomspace(self.k.min() / 3., self.k.max() * 3., 1500)
        if with_now:
            pknow_fine = bao_filter.smooth_pk_interpolator()(k_fine)
        else:
            pknow_fine = pk_interp(k_fine)
        self._log_k_fine = np.log(k_fine)
        self._log_pknow_fine = np.log(pknow_fine)
        self._log_pknow_at_k = np.interp(np.log(self.k), self._log_k_fine, self._log_pknow_fine)
        self._log_wiggle = np.log(self._pk_dd_fid / self._pknow_dd_fid)

    def _qpar_qper(self):
        if self._apmode == 'qparqper':
            return self.params['qpar'].value, self.params['qper'].value
        if self._apmode == 'qiso':
            q = self.params['qiso'].value
            return q, q
        if self._apmode == 'qap':
            qap = self.params['qap'].value
            return qap ** (1. - self._eta), qap ** (-self._eta)
        qiso, qap = self.params['qiso'].value, self.params['qap'].value
        return qiso * qap ** (1. - self._eta), qiso * qap ** (-self._eta)

    def ap_k_mu(self, k, mu):
        """Apply AP distortion to a (k, mu) grid; returns (jac, kap, muap)."""
        qpar, qper = self._qpar_qper()
        return _ap_k_mu(k, mu, qpar, qper)

    def __call__(self):
        dm = self.dm.value
        dn = self.dn.value
        dc = self.dc.value
        deps = self.deps.value
        dgam = self.dgam.value
        df = self.df.value
        dA = self.dA.value
        sqrt_dA = jnp.sqrt(dA)
        log_k_over_pivot = jnp.log(self.k / self._kp)
        tilt = jnp.exp(dm / self._a * jnp.tanh(self._a * log_k_over_pivot)
                       + dn * log_k_over_pivot
                       + 0.5 * dc / self._a**2 * jnp.tanh(self._a * log_k_over_pivot)**2)
        # broadband-only dilation: ratio to the same interpolation at deps = 0, so that the
        # baseline (deps = 0) reproduces the fiducial no-wiggle spectrum exactly
        log_pknow_shifted = jnp.interp(jnp.log(self.k) - deps, self._log_k_fine, self._log_pknow_fine)
        broadband_ratio = jnp.exp(log_pknow_shifted - self._log_pknow_at_k)
        self.pknow_dd = self._pknow_dd_fid * dA * tilt * broadband_ratio
        self.pk_dd = self.pknow_dd * jnp.exp((1. + dgam) * self._log_wiggle)
        if self._only_now:
            self.pk_dd = self.pknow_dd
        self.f = self._f_fid * df / sqrt_dA
        self.f0 = self._f0_fid * df / sqrt_dA
        self.fk = self._fk_fid * df / sqrt_dA
        qpar, qper = self._qpar_qper()
        self.qpar = qpar
        self.qper = qper
        s_tilted = jnp.sum(self._s8_weights * self.pk_dd)
        self.sigma8 = self._sigma8_fid * jnp.sqrt(s_tilted / self._s8_fid_sq)
        self.fsigma8 = self.f * self.sigma8
        self.sigma8_fid = jnp.asarray(self._sigma8_fid)
        return self.pk_dd

    def tree_flatten(self):
        return ([self.pk_dd, self.pknow_dd, self.f, self.f0, self.fk, self.qpar, self.qper,
                 self.sigma8, self.fsigma8, self.sigma8_fid], {'k': self.k})

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        (obj.pk_dd, obj.pknow_dd, obj.f, obj.f0, obj.fk, obj.qpar, obj.qper,
         obj.sigma8, obj.fsigma8, obj.sigma8_fid) = children
        obj.k = aux['k']
        return obj


class DirectSpectrum2Template(Spectrum2Template):
    r"""
    Direct power spectrum template: power spectrum evaluated at each pipeline call from a
    :class:`CosmoprimoCosmology` dependency.

    AP parameters (qpar, qper) are computed from the ratio of current to fiducial distances.
    By default a :class:`CosmoprimoCosmology` calculator is created internally; an existing
    instance may be passed via ``cosmo`` to share cosmological parameters across theories.

    Parameters
    ----------
    k : array, default=None
        Wavenumbers [h/Mpc]. Defaults to ``np.logspace(-3, 1, 400)``.
    z : float, default=1.
        Effective redshift.
    fiducial : str, tuple, dict, or cosmoprimo.Cosmology, default='DESI'
        Fiducial cosmology for AP ratio denominator and fiducial PK/no-wiggle PK.
    engine : str, default='camb'
        Boltzmann solver engine forwarded to the internal :class:`CosmoprimoCosmology`
        (ignored when ``cosmo`` is supplied).
    with_now : str or False, default=False
        No-wiggle filter engine ('peakaverage', 'wallish2018'); ``False`` to skip.
    only_now : bool, default=False
        Replace ``pk_dd`` with ``pknow_dd`` so wiggles are absent.
    cosmo : CosmoprimoCosmology or None, default=None
        External cosmology calculator to use as a dep.  When ``None`` a fresh
        :class:`CosmoprimoCosmology` is created with the given ``engine`` and
        ``fiducial`` defaults.

    Attributes set by ``__call__``
    --------------------------------
    pk_dd, pknow_dd : ndarray, shape (n_k,)
        Full and smooth (no-wiggle) power spectra.
    f, f0, fk : float or ndarray
        Growth rate.
    sigma8, fsigma8 : float
        Normalisation and growth-rate normalisation.
    qpar, qper : float
        AP distortion ratios (current / fiducial distances).
    """

    @classmethod
    def install(cls, installer):
        installer.pip('git+https://github.com/cosmodesi/cosmoprimo')

    @classmethod
    def propose_params(cls, engine='class', fiducial=None):
        """Return a proposed :class:`~desilike.parameter.VariableCollection` for the cosmological parameters.

        Delegates to :meth:`~desilike.theories.primordial_cosmology.CosmoprimoCosmology.propose_params`.

        Parameters
        ----------
        engine : str, default='camb'
        fiducial : str, tuple, dict, or cosmoprimo.Cosmology, default=None

        Returns
        -------
        VariableCollection
        """
        return CosmoprimoCosmology.propose_params(engine=engine, fiducial=fiducial)

    #: The cosmological parameters a pt reaches only through the background scalars: dark energy
    #: is smooth, so ``w0_fld`` and ``wa_fld`` move the background and the growth but not the
    #: transfer-function shape, and ``logA`` is a pure amplitude.  ``h`` is NOT here by default:
    #: the dilation it induces is not a scalar factor, so it is preconditioned rather than routed
    #: (see :attr:`FOLPSDEmulator.precondition`); it can be added
    #: explicitly through the emulator's ``frozen=`` argument, measured to cost nothing.
    _cosmo_scaling_params = ('w0_fld', 'wa_fld', 'logA')

    @classmethod
    def get_emulator_cls(cls, quantities=None):
        """The scalars here need the cosmology, so they are carried by :class:`ScalingScalars`, which adds the fixed-Mpc amplitude
        ``sigma_mpc`` and ``h`` the h preconditioning needs.

        Left on an exact cosmology every prediction would pay for a Boltzmann call -- the very cost the pt emulator exists to remove: a
        routed emulator reads them off the pipeline's emulated cosmology, or off the cosmology emulator it embeds (see
        :meth:`~desilike.theories.galaxy_clustering.full_shape._ScaledEmulator.train`).
        """
        if quantities == 'scaling':
            return ScalingScalars
        return super().get_emulator_cls()

    def get_scaling_params(self):
        """The cosmological parameters, not template parameters: this template has none of its
        own, and reads the cosmology node's instead."""
        from ..primordial_cosmology import find_conflicts

        # by QUANTITY: a pipeline sampling `A_s` routes the same amplitude that `logA` does,
        # and matching names would leave it on the grid for nothing
        return tuple(conflict for name in self._cosmo_scaling_params
                     for conflict in find_conflicts(name, self.cosmo.params.names()))

    def __init__(self, k=None, z=1., fiducial='DESI', engine='class', with_now=False, only_now=False, cosmo=None):
        if cosmo is None:
            cosmo = CosmoprimoCosmology(engine=engine, fiducial=fiducial)
        self.cosmo = cosmo

    def __post_init__(self, k=None, z=1., fiducial='DESI', engine='class', with_now=False, only_now=False, cosmo=None):
        # Non-node setup: fiducial distances and fiducial PK (fixed at build time).
        from cosmoprimo import PowerSpectrumBAOFilter, constants
        if k is None:
            k = np.logspace(-3., 1., 400)
        self.k = np.asarray(k, dtype='f8')
        self.z = float(z)
        self._with_now = with_now
        self._only_now = bool(only_now)
        # Prepend k0 = 1e-3 so get_result(...)[0] gives pk at k0 for f0 = sqrt(ptt/pk)|_{k→0}.
        self._k_with_k0 = np.concatenate([[1e-3], self.k])
        reqs = {
            'fourier.pk': [
                {'of': 'delta_cb', 'z': self.z, 'k': self._k_with_k0},
                {'of': 'theta_cb', 'z': self.z, 'k': self._k_with_k0},
            ],
            'fourier.sigma8_z': [
                {'of': 'delta_cb', 'z': self.z},
                {'of': 'theta_cb', 'z': self.z},
            ],
            'background.efunc':                        [{'z': self.z}],
            'background.comoving_transverse_distance': [{'z': self.z}],
        }
        if with_now:
            reqs['fourier.pk_now'] = [
                {'of': 'delta_cb', 'engine': str(with_now), 'z': self.z, 'k': self.k},
            ]
        self.cosmo.add_requirements(reqs)

        self._fiducial = _get_fiducial(fiducial)
        # As the BAO and ShapeFit templates do: `ResummedBAOWigglesPTSpectrum2Poles` reads it off
        # whichever template it is handed, to set the scale of the resummation's j0 kernel.
        self._rs_drag_fid = float(self._fiducial.rs_drag)
        self._DH_fid = float(constants.c / 1e3 / (100. * self._fiducial.efunc(self.z)))
        self._DM_fid = float(self._fiducial.comoving_transverse_distance(self.z))

        # Fiducial PK arrays (used by e.g. ResummedBAOWigglesPTSpectrum2Poles for damping scales).
        fo = self._fiducial.get_fourier()
        self._sigma8_fid = float(fo.sigma8_z(self.z, of='delta_cb'))
        pk_interp = fo.pk_interpolator(of='delta_cb', **_kw_pk).to_1d(z=self.z)
        self._pk_dd_fid = pk_interp(self.k)
        if with_now:
            bao_filter = PowerSpectrumBAOFilter(pk_interp, engine=with_now, cosmo=self._fiducial, cosmo_fid=self._fiducial)
            self._pknow_dd_fid = bao_filter.smooth_pk_interpolator()(self.k)
        else:
            self._pknow_dd_fid = self._pk_dd_fid
        self.sigma8_fid = jnp.asarray(self._sigma8_fid)

    def __call__(self):
        from cosmoprimo import constants
        # All cosmoprimo work happened in CosmoprimoCosmology.__call__; retrieve JAX arrays.
        pk_full  = self.cosmo.get_fourier().pk(of='delta_cb', z=self.z, k=self._k_with_k0)
        ptt_full = self.cosmo.get_fourier().pk(of='theta_cb', z=self.z, k=self._k_with_k0)
        self.pk_dd = pk_full[1:]
        self.pknow_dd = (self.cosmo.get_fourier().pk_now(of='delta_cb',
                              engine=self._with_now, z=self.z, k=self.k)
                         if self._with_now else self.pk_dd)
        if self._only_now:
            self.pk_dd = self.pknow_dd
        self.sigma8  = self.cosmo.get_fourier().sigma8_z(of='delta_cb', z=self.z)
        self.fsigma8 = self.cosmo.get_fourier().sigma8_z(of='theta_cb', z=self.z)
        self.f  = self.fsigma8 / self.sigma8
        self.f0 = jnp.sqrt(ptt_full[0] / pk_full[0])   # k0 = 1e-3 is index 0
        self.fk = jnp.sqrt(ptt_full[1:] / pk_full[1:])
        DH = constants.c / 1e3 / (100. * self.cosmo.get_background().efunc(z=self.z))
        DM = self.cosmo.get_background().comoving_transverse_distance(z=self.z)
        self.qpar = DH / self._DH_fid
        self.qper = DM / self._DM_fid
        self.sigma8_fid = jnp.asarray(self._sigma8_fid)
        return self.pk_dd

    def ap_k_mu(self, k, mu):
        """Apply AP distortion; works in JAX context after tree_unflatten."""
        return _ap_k_mu(k, mu, self.qpar, self.qper)

    def tree_flatten(self):
        return ([self.pk_dd, self.pknow_dd, self.f, self.f0, self.fk,
                 self.qpar, self.qper, self.sigma8, self.fsigma8, self.sigma8_fid],
                {'k': self.k})

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.pk_dd, obj.pknow_dd, obj.f, obj.f0, obj.fk, obj.qpar, obj.qper, obj.sigma8, obj.fsigma8, obj.sigma8_fid = children
        obj.k = aux['k']
        return obj


# ── BAO phase shift template ──────────────────────────────────────────────────

class BAOPhaseShiftSpectrum2Template(BAOSpectrum2Template):
    r"""
    BAO power spectrum template with an :math:`N_\mathrm{eff}`-induced phase shift.

    Extends :class:`BAOSpectrum2Template` by applying a scale-dependent phase shift to
    the BAO wiggles, following Baumann et al. 2018 (https://arxiv.org/pdf/1803.10741).
    The shift amplitude profile is

    .. math::
        k_\mathrm{shift}(k) = \frac{\phi_\infty}{1 + (k_*/k)^\epsilon} \, / \, r_\mathrm{drag}

    and the wiggles at each :math:`k` are evaluated at the shifted position
    :math:`k + (\texttt{baoshift} - 1) \cdot k_\mathrm{shift}(k)`.

    Parameters
    ----------
    phiinf : float, default=0.227
    kstar : float, default=0.0324
    epsilon : float, default=0.872
        Phase-shift profile parameters (best-fit from Baumann et al. 2018).
    (All other parameters as in :class:`BAOSpectrum2Template`.)

    Additional free parameter
    -------------------------
    baoshift : float, default=1.
        BAO phase-shift amplitude.  ``baoshift = 1`` is no shift.
    """

    @classmethod
    def propose_params(cls, apmode='qparqper'):
        """Return a proposed parameter collection including ``baoshift``."""
        return super().propose_params(apmode=apmode) + VariableCollection([
            Parameter('baoshift', value=1., prior=dict(limits=[0., 2.]),
                      ref=dict(dist='norm', loc=1., scale=0.1),
                      fd=dict(eps=0.01), latex=r'\phi_{\mathrm{BAO}}'),
        ])

    def __init__(self, k=None, z=1., fiducial='DESI', with_now='peakaverage',
                 only_now=False, apmode='qparqper', eta=1. / 3.,
                 phiinf=0.227, kstar=0.0324, epsilon=0.872, params=None):
        vc = type(self).propose_params(apmode=str(apmode))
        if params is not None:
            vc = vc + VariableCollection(params)
        assign_params(self, vc, None)
        # See BAOSpectrum2Template.__init__: _qpar_qper() reads from self.params rather
        # than self.qpar/self.qper, since __call__ reassigns those to the derived output.
        self.params = vc

    def __post_init__(self, k=None, z=1., fiducial='DESI', with_now='peakaverage',
                      only_now=False, apmode='qparqper', eta=1. / 3.,
                      phiinf=0.227, kstar=0.0324, epsilon=0.872, params=None):
        from cosmoprimo import PowerSpectrumBAOFilter
        super().__post_init__(k=k, z=z, fiducial=fiducial, with_now=with_now,
                              only_now=only_now, apmode=apmode, eta=eta, params=params)
        self._phiinf = float(phiinf)
        self._kstar = float(kstar)
        self._epsilon = float(epsilon)
        # Dense k grid for wiggle (pk - pknow) interpolation under the BAO shift.
        k_fine = np.geomspace(_kw_pk['extrap_kmin'], _kw_pk['extrap_kmax'], 2000)
        fo = self._fiducial.get_fourier()
        pk1d = fo.pk_interpolator(of='delta_cb', **_kw_pk).to_1d(z=float(z))
        bao_filter = PowerSpectrumBAOFilter(pk1d, engine=str(with_now), cosmo=self._fiducial, cosmo_fid=self._fiducial)
        self._k_fine = k_fine
        self._wiggles_fine = pk1d(k_fine) - bao_filter.smooth_pk_interpolator()(k_fine)

    def __call__(self):
        super().__call__()  # sets pk_dd, pknow_dd, f, f0, fk, DH_over_rd, etc.
        baoshift = self.baoshift.value
        kshift = self._phiinf / (1. + (self._kstar / self.k) ** self._epsilon) / self._rs_drag_fid
        k_shifted = jnp.clip(self.k + (baoshift - 1.) * kshift, self._k_fine[0], self._k_fine[-1])
        wiggles = jnp.interp(jnp.log10(k_shifted), jnp.log10(self._k_fine), self._wiggles_fine)
        self.pk_dd = self._pknow_dd_fid + wiggles
        if self._only_now:
            self.pk_dd = self.pknow_dd
        return self.pk_dd


# ── Turn-over template ────────────────────────────────────────────────────────

def _find_turn_over(k, pk):
    """Locate the turn-over of *pk* on grid *k* using parabolic interpolation."""
    imax = int(np.argmax(pk))
    logk = np.log10(k[imax - 1:imax + 2])
    logpk = np.log10(pk[imax - 1:imax + 2])
    c0 = logpk[0] / ((logk[0] - logk[1]) * (logk[0] - logk[2]))
    c1 = logpk[1] / ((logk[1] - logk[0]) * (logk[1] - logk[2]))
    c2 = logpk[2] / ((logk[2] - logk[0]) * (logk[2] - logk[1]))
    a = c0 + c1 + c2
    logk0 = (c0 * (logk[1] + logk[2]) + c1 * (logk[0] + logk[2]) + c2 * (logk[0] + logk[1])) / (2. * a)
    return float(10. ** logk0)


class TurnOverSpectrum2Template(Spectrum2Template):
    r"""
    Power spectrum template parameterized around the matter turn-over scale.

    The power spectrum shape is modelled as a scale-free parabola in log-log space
    centered on the turn-over wavenumber :math:`k_\mathrm{TO}` (Brieden et al. 2022,
    https://arxiv.org/pdf/2302.07484):

    .. math::
        P(k) = P(k_\mathrm{TO})^{1 - s(k) \cdot x^2}, \quad
        x = \frac{\log_{10}(k)}{\log_{10}(k_\mathrm{TO})} - 1

    where :math:`s = m` for :math:`x > 0` (high-:math:`k` side) and :math:`s = n`
    otherwise.

    AP distortion is parameterized by ``apmode`` (default ``'qap'``).  The
    observables :attr:`DV_times_kTO` and :attr:`DH_over_DM` are set at every call.

    Parameters
    ----------
    k : array, default=None
        Wavenumbers [h/Mpc]. Defaults to ``np.logspace(-3, 1, 400)``.
    z : float, default=1.
        Effective redshift.
    fiducial : str, tuple, dict, or cosmoprimo.Cosmology, default='DESI'
        Fiducial cosmology used to seed the turn-over scale and growth rate.
    apmode : str, default='qap'
        AP parameterization.  With ``'qap'`` only the anisotropy ratio is free;
        add ``'qisoqap'`` to also free the isotropic dilation.
    eta : float, default=1./3.
        Exponent in :math:`q_\mathrm{iso} = q_\parallel^\eta \, q_\perp^{1-\eta}`.

    Attributes set by ``__call__``
    --------------------------------
    pk_dd, pknow_dd : ndarray
    f, f0, fk : float or ndarray
    qpar, qper : float
        AP distortion ratios, derived from the sampled apmode parameters.
    sigma8, fsigma8, sigma8_fid : float
        sigma8 stays at its fiducial value (no amplitude-rescaling parameter); fsigma8
        tracks the df-scaled growth rate.
    DV_times_kTO, DH_over_DM : float
    """

    @classmethod
    def install(cls, installer):
        installer.pip('git+https://github.com/cosmodesi/cosmoprimo')

    @classmethod
    def propose_params(cls, apmode='qap'):
        """Return a proposed parameter collection for this template."""
        _prior_pos = dict(limits=[0.5, 1.5])
        _ref_tight = dict(dist='norm', loc=1., scale=0.01)
        return propose_params_multitracer(
            _ap_auto_params(apmode) + [
                Parameter('df', value=1., prior=dict(limits=[0., 2.]),
                          ref=dict(dist='norm', loc=1., scale=0.05), fd=dict(eps=0.02), latex=r'\delta f'),
                Parameter('m', value=0.6, prior=dict(limits=[0., 3.]),
                          ref=dict(dist='norm', loc=0.6, scale=0.1), fd=dict(eps=0.05), latex=r'm'),
                Parameter('n', value=0.9, prior=dict(limits=[0., 3.]),
                          ref=dict(dist='norm', loc=0.9, scale=0.1), fd=dict(eps=0.05), latex=r'n'),
                Parameter('qto', value=1., prior=_prior_pos, ref=_ref_tight, fd=dict(eps=0.005),
                          latex=r'q_{\mathrm{TO}}'),
                Parameter('dpto', value=1., prior=_prior_pos, ref=_ref_tight, fd=dict(eps=0.005),
                          latex=r'\delta P_{\mathrm{TO}}'),
            ], tracers=None)

    def __init__(self, k=None, z=1., fiducial='DESI', apmode='qap', eta=1. / 3., params=None):
        vc = type(self).propose_params(apmode=str(apmode))
        if params is not None:
            vc = vc + VariableCollection(params)
        assign_params(self, vc, None)
        # See BAOSpectrum2Template.__init__: _qpar_qper() reads from self.params rather
        # than self.qpar/self.qper, since __call__ reassigns those to the derived output.
        self.params = vc

    def __post_init__(self, k=None, z=1., fiducial='DESI', apmode='qap', eta=1. / 3., params=None):
        from cosmoprimo import constants
        self._apmode = str(apmode)
        self._eta = float(eta)

        if k is None:
            k = np.logspace(-3., 1., 400)
        self.k = np.asarray(k, dtype='f8')
        self.z = float(z)

        self._fiducial = _get_fiducial(fiducial)

        fo = self._fiducial.get_fourier()
        sigma8 = fo.sigma8_z(self.z, of='delta_cb')
        fsigma8 = fo.sigma8_z(self.z, of='theta_cb')
        self._sigma8_fid = float(sigma8)
        self._f_fid = float(fsigma8 / sigma8)

        pk_interp = fo.pk_interpolator(of='delta_cb', **_kw_pk)
        k0 = 1e-3
        pk1d = pk_interp.to_1d(z=self.z)
        self._f0_fid = float(np.sqrt(fo.pk_interpolator(of='theta_cb', **_kw_pk).to_1d(z=self.z)(k0) / pk1d(k0)))
        self._fk_fid = np.sqrt(fo.pk_interpolator(of='theta_cb', **_kw_pk).to_1d(z=self.z)(self.k) / pk1d(self.k))

        # Turn-over scale from fiducial PK.
        k_grid = pk_interp.k
        pk_grid = pk_interp(k_grid, z=self.z)
        self._kTO_fid = _find_turn_over(k_grid, pk_grid)
        self._pkTO_dd_fid = float(pk1d(self._kTO_fid))

        # Fiducial distance combinations used for observable outputs.
        DH_fid = float(constants.c / 1e3 / (100. * self._fiducial.efunc(self.z)))
        DM_fid = float(self._fiducial.comoving_transverse_distance(self.z))
        DV_fid = DH_fid ** eta * DM_fid ** (1. - eta) * self.z ** (1. / 3.)
        self._DV_times_kTO_fid = DV_fid * self._kTO_fid
        self._DH_over_DM_fid = DH_fid / DM_fid

    def _qpar_qper(self):
        if self._apmode == 'qparqper':
            return self.params['qpar'].value, self.params['qper'].value
        if self._apmode == 'qiso':
            q = self.params['qiso'].value
            return q, q
        if self._apmode == 'qap':
            qap = self.params['qap'].value
            return qap ** (1. - self._eta), qap ** (-self._eta)
        qiso, qap = self.params['qiso'].value, self.params['qap'].value
        return qiso * qap ** (1. - self._eta), qiso * qap ** (-self._eta)

    def ap_k_mu(self, k, mu):
        """Apply AP distortion to a (k, mu) grid; returns (jac, kap, muap)."""
        qpar, qper = self._qpar_qper()
        return _ap_k_mu(k, mu, qpar, qper)

    def __call__(self):
        qto = self.qto.value
        dpto = self.dpto.value
        df = self.df.value
        m = self.m.value
        n = self.n.value
        kTO = self._kTO_fid * qto
        pkTO = self._pkTO_dd_fid * dpto
        x = jnp.log10(self.k) / jnp.log10(kTO) - 1.
        self.pk_dd = jnp.where(x > 0., pkTO ** (1. - m * x ** 2.), pkTO ** (1. - n * x ** 2.))
        self.pknow_dd = self.pk_dd
        self.f = self._f_fid * df
        self.f0 = self._f0_fid * df
        self.fk = self._fk_fid * df
        qpar, qper = self._qpar_qper()
        self.qpar = qpar
        self.qper = qper
        qiso = qpar ** self._eta * qper ** (1. - self._eta)
        self.DV_times_kTO = qiso * self._DV_times_kTO_fid
        self.DH_over_DM = (qpar / qper) * self._DH_over_DM_fid
        # No amplitude-rescaling parameter: sigma8 stays at its fiducial value;
        # fsigma8 tracks the df-scaled growth rate.
        self.sigma8 = jnp.asarray(self._sigma8_fid)
        self.fsigma8 = self.f * self.sigma8
        self.sigma8_fid = jnp.asarray(self._sigma8_fid)
        return self.pk_dd

    def tree_flatten(self):
        return ([self.pk_dd, self.pknow_dd, self.f, self.f0, self.fk, self.qpar, self.qper,
                 self.sigma8, self.fsigma8, self.sigma8_fid], {'k': self.k})

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        (obj.pk_dd, obj.pknow_dd, obj.f, obj.f0, obj.fk, obj.qpar, obj.qper,
         obj.sigma8, obj.fsigma8, obj.sigma8_fid) = children
        obj.k = aux['k']
        return obj


# ── Direct wiggle-split template ──────────────────────────────────────────────

class DirectWiggleSplitSpectrum2Template(DirectSpectrum2Template):
    r"""
    Direct power spectrum template with independent BAO wiggle rescaling.

    Identical to :class:`DirectSpectrum2Template` but the BAO wiggles are shifted in
    k-space by ``qbao`` (marginalizing over the sound horizon scale) and optionally
    damped by a Gaussian envelope controlled by ``sigmabao`` (Brieden et al. 2021,
    https://arxiv.org/abs/2112.10749).

    The wiggles are computed from the current cosmology as
    ``pk(k / qbao) - pknow(k / qbao)`` using the cosmo requirements registered on
    a fine internal k grid, then damped by :math:`\exp(-(k\,\sigma_\mathrm{BAO})^2)`.

    Parameters
    ----------
    with_now : str, default='peakaverage'
        No-wiggle filter engine.  Unlike the base class, this defaults to
        ``'peakaverage'`` because the wiggle split is always needed.
    (All other parameters as in :class:`DirectSpectrum2Template`.)

    Additional free parameters
    --------------------------
    qbao : float, default=1.
        BAO scale dilation (shifts wiggles in k).  ``qbao = 1`` is no shift.
    sigmabao : float, default=0. (fixed)
        Gaussian damping scale [h/Mpc]\ :sup:`-1`.
    """

    @classmethod
    def install(cls, installer):
        installer.pip('git+https://github.com/cosmodesi/cosmoprimo')

    @classmethod
    def propose_params(cls, engine='class', fiducial=None):
        """Return ``qbao`` and ``sigmabao`` parameters (cosmo params live in the dep)."""
        return VariableCollection([
            Parameter('qbao', value=1., prior=dict(limits=[0.5, 1.5]),
                      ref=dict(dist='norm', loc=1., scale=0.01),
                      fd=dict(eps=0.005), latex=r'q_{\mathrm{BAO}}'),
            Parameter('sigmabao', value=0., fixed=True, prior=dict(limits=[0., 30.]),
                      ref=dict(dist='norm', loc=0., scale=10.),
                      fd=dict(eps=1.), latex=r'\Sigma_{\mathrm{BAO}}'),
        ])

    def __init__(self, k=None, z=1., fiducial='DESI', engine='class',
                 with_now='peakaverage', only_now=False, cosmo=None):
        super().__init__(k=k, z=z, fiducial=fiducial, engine=engine,
                         with_now=with_now, only_now=only_now, cosmo=cosmo)
        assign_params(self, type(self).propose_params(), None)

    def __post_init__(self, k=None, z=1., fiducial='DESI', engine='class',
                      with_now='peakaverage', only_now=False, cosmo=None):
        super().__post_init__(k=k, z=z, fiducial=fiducial, engine=engine,
                              with_now=with_now, only_now=only_now, cosmo=cosmo)
        self._k_fine = np.logspace(-3., 1., 2000)
        self.cosmo.add_requirements({
            'fourier.pk':     [{'of': 'delta_cb', 'z': self.z, 'k': self._k_fine}],
            'fourier.pk_now': [{'of': 'delta_cb', 'engine': str(with_now), 'z': self.z, 'k': self._k_fine}],
        })

    def __call__(self):
        super().__call__()  # sets pk_dd, pknow_dd, f, sigma8, qpar, qper, etc.
        qbao = self.qbao.value
        sigmabao = self.sigmabao.value
        # Evaluate pk and pknow on the fine grid for shifted-wiggle interpolation.
        pk_fine = self.cosmo.get_fourier().pk(of='delta_cb', z=self.z, k=self._k_fine)
        pknow_fine = self.cosmo.get_fourier().pk_now(of='delta_cb',
                                    engine=self._with_now, z=self.z, k=self._k_fine)
        k_query = jnp.clip(self.k / qbao, self._k_fine[0], self._k_fine[-1])
        wiggles = jnp.interp(jnp.log10(k_query), jnp.log10(self._k_fine), pk_fine - pknow_fine)
        wiggles = wiggles * jnp.exp(-(self.k * sigmabao) ** 2.)
        self.pk_dd = self.pknow_dd + wiggles
        if self._only_now:
            self.pk_dd = self.pknow_dd
        return self.pk_dd


# ── BAO extractors ─────────────────────────────────────────────────────────────

# read-only: BAOTheory copies it into its own _correction
_DEFAULT_RD_CORRECTION = {'N_eff': (-2.5e-3, 0.)}


class BAOTheory(Calculator):
    r"""Extract BAO distance parameters from a cosmology provider.

    At each call, retrieves :math:`E(z) = H(z)/H_0`, the comoving transverse distance
    :math:`D_M(z)`, and the sound horizon :math:`r_d` from the registered cosmology and
    computes the standard BAO observables, plus their ratios relative to a fixed fiducial:

    .. math::

        q_\parallel = \frac{D_H/r_d}{(D_H/r_d)_{\rm fid}}, \quad
        q_\perp    = \frac{D_M/r_d}{(D_M/r_d)_{\rm fid}}, \quad
        q_{\rm iso} = \frac{D_V/r_d}{(D_V/r_d)_{\rm fid}}, \quad
        q_{\rm ap}  = \frac{D_H/D_M}{(D_H/D_M)_{\rm fid}}

    where :math:`D_H = c/H(z)` and :math:`D_V = D_H^\eta D_M^{1-\eta} z^{1/3}`.

    Parameters
    ----------
    z : float, default=1.
        Effective redshift.
    eta : float, default=1./3.
        Exponent defining the DV combination.
    fiducial : str or cosmoprimo.Cosmology, default='DESI'
        Fiducial cosmology used to normalise the AP ratios.
    cosmo : PrimordialCosmology, optional
        Cosmology provider; a :class:`CosmoprimoCosmology` is created if not given.

    Attributes
    ----------
    DH_over_rd, DM_over_rd, DH_over_DM, DV_over_rd, F_AP : JAX scalar
        Measured distance combinations (:math:`F_{\rm AP} = D_M/D_H`).
    qpar, qper, qiso, qap : JAX scalar
        AP ratios relative to fiducial.

    Notes
    -----
    *rs_drag*, like all distances here, is in cosmoprimo's :math:`\mathrm{Mpc}/h` convention
    (:math:`D(z)`, :math:`r_d` computed with a fixed factor of 100 rather than :math:`H_0`, so
    that :math:`D(z)` is exactly :math:`h`-independent and :math:`r_d \equiv r_{d,\rm phys}\,h`).
    Passing ``rs_drag`` lets :math:`r_d` be sampled directly in this convention instead of
    computed by the cosmology's thermodynamics module. This is the standard trick for
    background-only (BAO-alone) fits: with no BBN/CMB/thetastar-rdrag likelihood to break the
    ``h``-``omega_b``-``r_d`` degeneracy, BAO distance ratios only constrain :math:`D(z)/r_d`,
    and since :math:`D(z)` here is already :math:`h`-independent, :math:`r_d` (in this same
    convention) *is* the one degenerate combination the data constrain — so ``h`` should be
    fixed and this ``r_d`` sampled directly over its plausible range, rather than wasting
    sampler effort on the unconstrained orthogonal direction. Pass a shared
    :class:`~desilike.parameter.Parameter` instance (rather than ``True``) when multiple
    :class:`BAOTheory` deps (e.g. one per DESI tracer bin) must share the same sampled ``r_d``.

    ``correction`` accounts for the BAO template fit not recovering the :math:`r_d` scaling above
    when a cosmological parameter differs from the fiducial's. The main case is :math:`N_{\rm eff}`:
    free-streaming radiation shifts the phase of the wiggles, which a template fixed at the
    fiducial reads as a dilation (Bashinsky & Seljak 2004; Baumann et al. 2019, arXiv:1803.10741;
    Asensio-Rivera et al. 2026, arXiv:2603.03443). Given, for each parameter :math:`p`, the
    derivatives :math:`c_{p,X} = \mathrm{d}(q_X^{\rm fit} / q_X - 1) / \mathrm{d}p` at the fiducial,
    the predicted dilations become

    .. math::

        q_{\rm iso} \to q_{\rm iso} \left[1 + \sum_p c_{p,{\rm iso}} (p - p_{\rm fid})\right], \quad
        q_{\rm ap} \to q_{\rm ap} \left[1 + \sum_p c_{p,{\rm ap}} (p - p_{\rm fid})\right],

    and :math:`q_\parallel, q_\perp` and the distance ratios follow from them, so that every
    output stays consistent.

    Parameters
    ----------
    correction : dict, default={'N_eff': (-2.5e-3, 0.)}
        ``{param: (c_iso, c_ap)}``; ``param`` is a cosmological parameter name, read from the
        cosmology as ``params.<param>``. ``None`` or ``{}`` applies no correction. The default is the
        DESI DR2 post-reconstruction correlation-function fit (BGS to QSO, fiducial DESI), averaged
        over tracers: c_iso scatters by 7% across them; c_ap, below 0.03 sigma per unit N_eff, is set
        to 0. Other parameters (omega_cdm, omega_b, n_s, h, m_ncdm_tot) give below 0.05 sigma at
        Planck-like prior widths and are left out.
    """

    def __init__(self, z=1., eta=1./3., fiducial='DESI', cosmo=None, rs_drag=False, correction=_DEFAULT_RD_CORRECTION):
        if cosmo is None:
            cosmo = CosmoprimoCosmology(fiducial=fiducial)
        self.cosmo = cosmo
        if rs_drag:
            self.rs_drag = rs_drag if isinstance(rs_drag, Parameter) else type(self).propose_params(rs_drag=rs_drag, fiducial=fiducial)['rs_drag']

    @classmethod
    def propose_params(cls, rs_drag=False, fiducial='DESI'):
        """Return a proposed :class:`~desilike.parameter.VariableCollection` for this theory.

        Parameters
        ----------
        rs_drag : bool, default=False
            If ``True``, propose a free ``rs_drag`` [Mpc/h] parameter (see the class notes).
            Ignored if ``rs_drag`` is already a :class:`~desilike.parameter.Parameter` instance.
        fiducial : str or cosmoprimo.Cosmology, default='DESI'
            Fiducial cosmology used to center the proposed prior/ref on the fiducial value.

        Returns
        -------
        VariableCollection
        """
        if not rs_drag or isinstance(rs_drag, Parameter):
            return VariableCollection()
        rd_fid = _get_fiducial(fiducial).rs_drag
        # Same non-informative range cobaya uses for its 'hrdrag' proxy parameter
        # (prior [10, 1000], ref scale 1): here rs_drag [Mpc/h] *is* that combination,
        # since D(z) [Mpc/h] is h-independent by construction (see class notes).
        return VariableCollection([Parameter(
            'rs_drag', value=rd_fid, prior=dict(limits=[10., 1000.]),
            ref=dict(dist='norm', loc=rd_fid, scale=1.), fd=dict(eps=1.), latex=r'r_{\mathrm{d}}')])

    def __post_init__(self, z=1., eta=1./3., fiducial='DESI', cosmo=None, rs_drag=False, correction=_DEFAULT_RD_CORRECTION):
        from cosmoprimo import constants
        self._override_rs_drag = bool(rs_drag)
        requirements = {
            'background.efunc':                        [{'z': float(z)}],
            'background.comoving_transverse_distance': [{'z': float(z)}],
        }
        if not self._override_rs_drag:
            requirements['thermodynamics.rs_drag'] = None
        self._correction = {}
        for name, coefficients in (correction or {}).items():
            if len(coefficients) != 2:
                raise ValueError(f'correction[{name!r}] must be (c_iso, c_ap), got {coefficients!r}')
            self._correction[name] = tuple(float(coefficient) for coefficient in coefficients)
            requirements[f'params.{name}'] = None
        self.cosmo.add_requirements(requirements)
        self.z = float(z)
        self._eta = float(eta)
        self._fiducial = _get_fiducial(fiducial)
        rd_fid = self._fiducial.rs_drag
        DH_fid = constants.c / 1e3 / (100. * self._fiducial.efunc(self.z))
        DM_fid = self._fiducial.comoving_transverse_distance(self.z)
        DV_fid = DH_fid ** self._eta * DM_fid ** (1. - self._eta) * self.z ** (1. / 3.)
        self._DH_over_rd_fid = DH_fid / rd_fid
        self._DM_over_rd_fid = DM_fid / rd_fid
        self._DH_over_DM_fid = DH_fid / DM_fid
        self._DV_over_rd_fid = DV_fid / rd_fid
        self._correction_fid = {name: float(self._fiducial[name]) for name in self._correction}

    def __call__(self):
        from cosmoprimo import constants
        efunc = self.cosmo.get_background().efunc(z=self.z)
        DM = self.cosmo.get_background().comoving_transverse_distance(z=self.z)
        rd = self.rs_drag.value if self._override_rs_drag else self.cosmo.get_thermodynamics().rs_drag
        DH = constants.c / 1e3 / (100. * efunc)
        if self._correction:
            # What the template fit returns: qiso (1 + sum c_iso dp) and qap (1 + sum c_ap dp), so
            # DV / rd scales as the former and DH / DM as the latter; DH = DV (DH/DM)^(1-eta) z^(-1/3)
            # and DM = DV (DH/DM)^(-eta) z^(-1/3) then carry both.
            factor_iso, factor_ap = 1., 1.
            for name, (coefficient_iso, coefficient_ap) in self._correction.items():
                delta = self.cosmo.get(f'params.{name}') - self._correction_fid[name]
                factor_iso = factor_iso + coefficient_iso * delta
                factor_ap = factor_ap + coefficient_ap * delta
            DH = DH * factor_iso * factor_ap ** (1. - self._eta)
            DM = DM * factor_iso * factor_ap ** (-self._eta)
        DV = DH ** self._eta * DM ** (1. - self._eta) * self.z ** (1. / 3.)
        self.DH_over_rd = DH / rd
        self.DM_over_rd = DM / rd
        self.DH_over_DM = DH / DM
        self.DV_over_rd = DV / rd
        self.F_AP = DM / DH
        self.qpar = self.DH_over_rd / self._DH_over_rd_fid
        self.qper = self.DM_over_rd / self._DM_over_rd_fid
        self.qiso = self.DV_over_rd / self._DV_over_rd_fid
        self.qap  = self.DH_over_DM / self._DH_over_DM_fid
        return self

    def tree_flatten(self):
        return ([self.DH_over_rd, self.DM_over_rd, self.DH_over_DM, self.DV_over_rd, self.F_AP,
                 self.qpar, self.qper, self.qiso, self.qap], {'z': self.z})

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        (obj.DH_over_rd, obj.DM_over_rd, obj.DH_over_DM, obj.DV_over_rd, obj.F_AP,
         obj.qpar, obj.qper, obj.qiso, obj.qap) = children
        obj.z = aux['z']
        return obj


class BAOPhaseShiftTheory(BAOTheory):
    r"""BAO extractor extended with the neutrino-induced BAO phase shift.

    Adds :attr:`N_eff` (effective number of relativistic species from the cosmology) and
    the derived :attr:`baoshift` parameter

    .. math::

        \phi_{\rm BAO} = \frac{N_{\rm eff} \,(N_{\rm eff,fid} + a_\nu)}{N_{\rm eff,fid}\,(N_{\rm eff} + a_\nu)},
        \quad a_\nu = \tfrac{8}{7}\!\left(\tfrac{11}{4}\right)^{4/3}

    following Baumann et al. 2018 (https://arxiv.org/abs/1803.10741).

    Parameters
    ----------
    Same as :class:`BAOTheory`.

    Attributes
    ----------
    N_eff : JAX scalar
        Effective number of relativistic species from the cosmology.
    baoshift : JAX scalar
        BAO phase-shift amplitude relative to fiducial.
    """

    def __init__(self, z=1., eta=1./3., fiducial='DESI', cosmo=None):
        super().__init__(z=z, eta=eta, fiducial=fiducial, cosmo=cosmo, correction=None)

    def __post_init__(self, z=1., eta=1./3., fiducial='DESI', cosmo=None):
        super().__post_init__(z=z, eta=eta, fiducial=fiducial, cosmo=cosmo, correction=None)
        self.cosmo.add_requirements({'params.N_eff': None})
        self._N_eff_fid = float(self._fiducial.N_eff)

    def __call__(self):
        super().__call__()
        a_nu = 8.0 / 7.0 * (11.0 / 4.0) ** (4.0 / 3.0)
        self.N_eff = self.cosmo.get('params.N_eff')
        self.baoshift = (self.N_eff * (self._N_eff_fid + a_nu)) / (self._N_eff_fid * (self.N_eff + a_nu))
        return self

    def tree_flatten(self):
        leaves, aux = super().tree_flatten()
        return leaves + [self.N_eff, self.baoshift], aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        (obj.DH_over_rd, obj.DM_over_rd, obj.DH_over_DM, obj.DV_over_rd, obj.F_AP,
         obj.qpar, obj.qper, obj.qiso, obj.qap,
         obj.N_eff, obj.baoshift) = children
        obj.z = aux['z']
        return obj


class TurnOverTheory(Calculator):
    r"""Extract turn-over observables from a cosmology provider.

    Evaluates the matter power spectrum on a fine internal k grid, locates the
    turn-over wavenumber :math:`k_{\rm TO}` with ``jnp.argmax``, and computes

    .. math::

        D_V \cdot k_{\rm TO}, \quad D_H / D_M

    together with the dimensionless ratios relative to a fixed fiducial:

    .. math::

        q_{\rm to} = \frac{D_V \cdot k_{\rm TO}}{(D_V \cdot k_{\rm TO})_{\rm fid}}, \quad
        q_{\rm ap} = \frac{D_H/D_M}{(D_H/D_M)_{\rm fid}}

    Gradient information is obtained via finite differences on the cosmology
    (``jnp.argmax`` has zero gradient), which is consistent with the external-code
    use-case these extractors are designed for.

    Parameters
    ----------
    z : float, default=1.
        Effective redshift.
    eta : float, default=1./3.
        Exponent defining the DV combination.
    fiducial : str or cosmoprimo.Cosmology, default='DESI'
        Fiducial cosmology used to compute fiducial distances and kTO.
    cosmo : PrimordialCosmology, optional
        Cosmology provider; a :class:`CosmoprimoCosmology` is created if not given.

    Attributes
    ----------
    kTO, pkTO_dd : JAX scalar
        Turn-over wavenumber and power at the turn-over.
    DH_over_DM, DV_times_kTO : JAX scalar
        Distance combinations.
    qap, qto : JAX scalar
        AP and turn-over ratios relative to fiducial.

    Reference
    ---------
    https://arxiv.org/abs/2302.07484
    """

    def __init__(self, z=1., eta=1./3., fiducial='DESI', cosmo=None):
        if cosmo is None:
            cosmo = CosmoprimoCosmology(fiducial=fiducial)
        self.cosmo = cosmo

    def __post_init__(self, z=1., eta=1./3., fiducial='DESI', cosmo=None):
        from cosmoprimo import constants
        self._k_fine = np.logspace(-3., 0., 2000)
        self.cosmo.add_requirements({
            'fourier.pk':                              [{'of': 'delta_cb', 'z': float(z), 'k': self._k_fine}],
            'background.efunc':                        [{'z': float(z)}],
            'background.comoving_transverse_distance': [{'z': float(z)}],
        })
        self.z = float(z)
        self._eta = float(eta)
        self._fiducial = _get_fiducial(fiducial)
        # Fiducial turn-over from the full interpolation grid.
        fo = self._fiducial.get_fourier()
        pk_interp = fo.pk_interpolator(of='delta_cb', **_kw_pk)
        self._kTO_fid = _find_turn_over(pk_interp.k, pk_interp(pk_interp.k, z=self.z))
        self._pkTO_dd_fid = float(pk_interp.to_1d(z=self.z)(self._kTO_fid))
        # Fiducial distance combinations.
        DH_fid = float(constants.c / 1e3 / (100. * self._fiducial.efunc(self.z)))
        DM_fid = float(self._fiducial.comoving_transverse_distance(self.z))
        DV_fid = DH_fid ** self._eta * DM_fid ** (1. - self._eta) * self.z ** (1. / 3.)
        self._DH_over_DM_fid = DH_fid / DM_fid
        self._DV_times_kTO_fid = DV_fid * self._kTO_fid

    def __call__(self):
        from cosmoprimo import constants
        pk_fine = self.cosmo.get_fourier().pk(of='delta_cb', z=self.z, k=self._k_fine)
        imax = jnp.argmax(pk_fine)
        k_jnp = jnp.asarray(self._k_fine)
        self.kTO = k_jnp[imax]
        self.pkTO_dd = pk_fine[imax]
        efunc = self.cosmo.get_background().efunc(z=self.z)
        DM = self.cosmo.get_background().comoving_transverse_distance(z=self.z)
        DH = constants.c / 1e3 / (100. * efunc)
        DV = DH ** self._eta * DM ** (1. - self._eta) * self.z ** (1. / 3.)
        self.DH_over_DM = DH / DM
        self.DV_times_kTO = DV * self.kTO
        self.qap = self.DH_over_DM / self._DH_over_DM_fid
        self.qto = self.DV_times_kTO / self._DV_times_kTO_fid
        return self

    def tree_flatten(self):
        return ([self.DH_over_DM, self.DV_times_kTO, self.kTO, self.pkTO_dd,
                 self.qap, self.qto], {'z': self.z})

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.DH_over_DM, obj.DV_times_kTO, obj.kTO, obj.pkTO_dd, obj.qap, obj.qto = children
        obj.z = aux['z']
        return obj


class ShapeFitTheory(BAOTheory):
    r"""Extract ShapeFit parameters from a cosmology provider, on top of the BAO distance ratios.

    Following https://arxiv.org/abs/2106.07641 (eq. 3.11), at each call, on top of the
    :class:`BAOTheory` observables, computes from the registered cosmology:

    .. math::

        m = \left.\frac{d \ln P^{\rm now}(k)}{d \ln k}\right|_{k = k_p s}, \quad
        A_p = \frac{1}{s^3} P^{\rm now}(k_p s), \quad
        s = \frac{r_d}{r_{d,\rm fid}}

    where :math:`P^{\rm now}` is the no-wiggle linear power spectrum (divided by the
    primordial power spectrum times :math:`k` when ``n_varied``, which changes the
    definition of :math:`m`), and the ratios to the fiducial:

    .. math::

        dm = m - m_{\rm fid}, \quad dn = n_s - n_{s,\rm fid}, \quad
        df = \frac{f \sqrt{A_p}}{(f \sqrt{A_p})_{\rm fid}}
        dA = \frac{A_p}{(A_p)_{\rm fid}}

    with :math:`f = \sigma_{8,\theta_{cb}} / \sigma_{8,\delta_{cb}}` the growth rate.

    Parameters
    ----------
    z : float, default=1.
        Effective redshift.
    eta : float, default=1./3.
        Exponent defining the DV combination.
    kp : float, default=0.03
        Pivot wavenumber [h/Mpc] of the ShapeFit parameterization.
    n_varied : bool, default=False
        Use the second-order ShapeFit parameter ``n``; this changes the definition of ``m``.
        Set to True whenever the template's ``dn`` is freed: in that mode ``dm`` is the
        shape-only slope and ``dn = n_s - n_s,fid`` carries the primordial tilt.  With
        ``n_varied=False``, ``dm`` already includes the ``n_s`` shift, so a free ``dn``
        would count it twice.
    with_now : str, default='peakaverage'
        Engine for the no-wiggle power spectrum.
    fiducial : str or cosmoprimo.Cosmology, default='DESI'
        Fiducial cosmology used to normalise the ratios.
    cosmo : PrimordialCosmology, optional
        Cosmology provider; a :class:`CosmoprimoCosmology` is created if not given.
    gam_estimator : str, default='rms_phase_detrend'
        How ``dgam`` is extracted from the cosmology; one of the three estimators in
        :mod:`desilike.theories.galaxy_clustering.wiggle`, all of them the RMS of ln W over a
        window fixed in phase x = k r_d (so a pure change of r_d gives dgam = 0):
        'rms_phase_detrend' (default) additionally removes a cubic polynomial in ln k, which
        makes it insensitive to smooth P / P_now mismatch (|dgam - dgam_ML| <= 0.04 sigma over
        the validation suite); 'rms_phase' is the bare phase-anchored RMS (<= 0.07 sigma for
        variations within current bounds); 'rms_legacy' reproduces the original
        shapefit-prime definition bit-for-bit (fixed k window, ln-ratio convention) for
        existing chains.  More elaborate definitions (matched-filter and linearised-ML
        projections, quadrature demodulation, single-peak amplitudes) are kept outside the
        package as diagnostics: they need configuration choices (a marginalisation set, a
        reference phase), which a ShapeFit compression parameter should not have.
    gam_opts : dict, optional
        Extra options forwarded to the estimator's ``prepare`` (e.g. ``kmin``, ``kmax``,
        ``n``, ``detrend``, ``weight``, ``x_peak``); unknown keys are ignored, so the same
        dict can be passed to every estimator.

    Attributes
    ----------
    m, n, f_sqrt_Ap, Ap : JAX scalar
        ShapeFit slope, primordial index and power-spectrum amplitude parameters.
    dm, dn, df, dA : JAX scalar
        Ratios / differences relative to the fiducial cosmology.
    dc, deps, dgam : JAX scalar
        Extra shape parameters, relative to the fiducial cosmology: ``dc`` is the curvature
        (second log-derivative) of the no-wiggle spectrum at the pivot; ``deps`` is the shift of
        the no-wiggle turn-over relative to the BAO dilation s (a k_eq/r_d-like ratio); ``dgam``
        is the change in the BAO wiggle / baryon-suppression depth (an omega_b/omega_m-like
        ratio, with a calibration of ~1.5, i.e. dgam ~ 1.5 dln(omega_b/omega_m) - 0.4 dln omega_m).
        Both ``deps`` and ``dgam`` are blind to h and n_s by construction.
    Plus all :class:`BAOTheory` attributes (``qpar``, ``qper``, ``qiso``, ``qap``, ...).

    Reference
    ---------
    https://arxiv.org/abs/2106.07641, https://arxiv.org/pdf/2212.04522.pdf
    """

    def __init__(self, z=1., eta=1./3., kp=0.03, n_varied=False, with_now='peakaverage', fiducial='DESI',
                 cosmo=None, gam_estimator='rms_phase_detrend', gam_opts=None):
        super().__init__(z=z, eta=eta, fiducial=fiducial, cosmo=cosmo, correction=None)
        # Set here, not only in __post_init__, so the mode is readable before build (the
        # compression observable validates a free dn against it at construction) and so it
        # survives tree reconstruction.  __post_init__ repeats the assignment for direct calls.
        self._n_varied = bool(n_varied)

    def __post_init__(self, z=1., eta=1./3., kp=0.03, n_varied=False, with_now='peakaverage', fiducial='DESI',
                      cosmo=None, gam_estimator='rms_phase_detrend', gam_opts=None):
        from cosmoprimo import PowerSpectrumBAOFilter
        super().__post_init__(z=z, eta=eta, fiducial=fiducial, cosmo=cosmo, correction=None)
        self._kp = float(kp)
        self._n_varied = bool(n_varied)
        # k grid on which the no-wiggle power spectrum is requested: wide enough to bracket
        # the shifted pivot kp * s for any plausible rd / rd_fid ratio.  600 points rather
        # than 100: ``dc`` takes a dlogk = 5e-2 second-difference stencil, which on the
        # 100-point grid spans 2.3 nodes of a *linear* interpolation and carries an O(0.025)
        # offset -- the size of, and sometimes opposite in sign to, the signal itself.
        self._k_pivot_grid = np.geomspace(self._kp / 3., self._kp * 3., 600)
        # k grid bracketing the no-wiggle turn-over (equality scale), to form the
        # broadband-vs-wiggle relative shift ``deps`` (a k_eq / r_d-like ratio)
        self._k_turn_grid = np.geomspace(0.004, 0.06, 48)
        # dense static grid from which every wiggle-depth estimator (see wiggle.py)
        # interpolates ln P and ln P_now onto its own window, fixed in k or in phase x = k r_d
        self._k_gam_fine = _wiggle_fine_grid()
        requirements = {
            'fourier.pk_now': [{'of': 'delta_cb', 'engine': str(with_now), 'z': self.z, 'k': self._k_pivot_grid},
                               {'of': 'delta_cb', 'engine': str(with_now), 'z': self.z, 'k': self._k_turn_grid},
                               {'of': 'delta_cb', 'engine': str(with_now), 'z': self.z, 'k': self._k_gam_fine}],
            'fourier.pk': [{'of': 'delta_cb', 'z': self.z, 'k': self._k_gam_fine}],
            'fourier.sigma8_z': [{'of': 'delta_cb', 'z': self.z}, {'of': 'theta_cb', 'z': self.z}],
            'params.n_s': None,
        }
        if self._n_varied:
            requirements['primordial.pk'] = [{'k': self._k_pivot_grid}]
        self.cosmo.add_requirements(requirements)
        self._with_now = str(with_now)
        # Fiducial quantities
        fo = self._fiducial.get_fourier()
        pk_interp = fo.pk_interpolator(of='delta_cb', **_kw_pk)
        bao_filter = PowerSpectrumBAOFilter(pk_interp, engine=self._with_now, cosmo=self._fiducial, cosmo_fid=self._fiducial)
        pknow_fid = bao_filter.smooth_pk_interpolator().to_1d(z=self.z)(self._k_pivot_grid)
        prim_fid = self._fiducial.get_primordial().pk_interpolator()(self._k_pivot_grid) * self._k_pivot_grid if self._n_varied else None
        self._m_fid = float(self._log_slope(pknow_fid, pk_prim=prim_fid, kp=self._kp))
        self._n_fid = float(self._fiducial.n_s)
        self._dc_fid = float(self._log_curvature(pknow_fid, pk_prim=prim_fid, kp=self._kp))
        pknow_turn_fid = bao_filter.smooth_pk_interpolator().to_1d(z=self.z)(self._k_turn_grid)
        self._log_k_turn_fid = float(self._log_k_turnover(pknow_turn_fid, self._n_fid))
        sigma8_fid = fo.sigma8_z(self.z, of='delta_cb')
        fsigma8_fid = fo.sigma8_z(self.z, of='theta_cb')
        Ap_fid = jnp.exp(jnp.interp(np.log(self._kp), np.log(self._k_pivot_grid), np.log(pknow_fid)))
        self._Ap_fid = float(Ap_fid)
        self._f_sqrt_Ap_fid = float(fsigma8_fid / sigma8_fid * Ap_fid ** 0.5)
        self._rd_fid = float(self._fiducial.rs_drag)
        # --- wiggle depth (gamma): swappable standalone estimator, see wiggle.py ---------
        # Each estimator is a (prepare, apply) pair of pure functions: prepare runs here
        # (numpy, once, may use linear algebra), apply runs in __call__ (pure jax: jnp.interp
        # plus at most one dot product).  Swap definitions with
        #   ShapeFitTheory(..., gam_estimator='rms' | 'rms_phase' | 'rms_phase_detrend' |
        #                        'proj' | 'proj_ml' | 'peak' | 'peak_trough' | 'quad',
        #                  gam_opts={...})
        # and compare them with desilike/theories/tests/test_wiggle_estimators.py, which
        # needs no Boltzmann engine.
        self._gam_est = get_wiggle_estimator(gam_estimator)
        log_pk_gam_fid = np.log(pk_interp.to_1d(z=self.z)(self._k_gam_fine))
        log_pknow_gam_fid = np.log(bao_filter.smooth_pk_interpolator().to_1d(z=self.z)(self._k_gam_fine))
        self._log_k_gam_fine = jnp.asarray(np.log(self._k_gam_fine))
        self._gam_state = self._gam_est.prepare(np.log(self._k_gam_fine), log_pk_gam_fid,
                                                log_pknow_gam_fid, self._rd_fid, kp=self._kp,
                                                **(gam_opts or {}))

    @property
    def n_varied(self):
        """Whether ``m`` has the primordial tilt divided out (constructor ``n_varied``)."""
        return getattr(self, '_n_varied', False)

    def _log_slope(self, pknow, pk_prim=None, kp=None):
        """Log-slope of *pknow* (divided by the primordial ``pk * k`` when ``n_varied``) at *kp*."""
        log_pknow = jnp.log(pknow)
        if pk_prim is not None:
            log_pknow = log_pknow - jnp.log(pk_prim)
        dk = 1e-2
        logk_pivots = jnp.log(kp) + jnp.array([np.log1p(-dk), np.log1p(dk)])
        log_pknow_pivots = jnp.interp(logk_pivots, np.log(self._k_pivot_grid), log_pknow)
        return (log_pknow_pivots[1] - log_pknow_pivots[0]) / (logk_pivots[1] - logk_pivots[0])

    def _log_curvature(self, pknow, pk_prim=None, kp=None):
        """Second log-derivative of *pknow* (divided by the primordial ``pk * k`` when
        ``n_varied``) at *kp*: the ShapeFit curvature parameter ``c``."""
        log_pknow = jnp.log(pknow)
        if pk_prim is not None:
            log_pknow = log_pknow - jnp.log(pk_prim)
        dlogk = 5e-2
        logk_pivots = jnp.log(kp) + dlogk * jnp.array([-1., 0., 1.])
        log_pknow_pivots = jnp.interp(logk_pivots, np.log(self._k_pivot_grid), log_pknow)
        return (log_pknow_pivots[0] + log_pknow_pivots[2] - 2. * log_pknow_pivots[1]) / dlogk ** 2

    def _log_k_turnover(self, pknow_turn, n_s):
        """ln k of the turn-over (zero of the log-slope) of the *tilt-free* no-wiggle spectrum,
        i.e. of P_now(k) (k/k_p)^(-(n_s-1)), by interpolation of the (monotonically decreasing)
        log-slope on ``_k_turn_grid``.  Removing the primordial tilt makes the result blind to
        n_s, so that ``deps`` is a pure early-universe (k_eq / r_d-like) ratio."""
        logk = jnp.log(self._k_turn_grid)
        log_pknow = jnp.log(pknow_turn)
        slope = (log_pknow[2:] - log_pknow[:-2]) / (logk[2:] - logk[:-2]) - (n_s - 1.)
        return jnp.interp(0., slope[::-1], logk[1:-1][::-1])

    def __call__(self):
        super().__call__()
        rd = self.cosmo.get_thermodynamics().rs_drag
        s = rd / self._rd_fid
        kp = self._kp / s
        pknow = self.cosmo.get('fourier.pk_now', of='delta_cb', engine=self._with_now, z=self.z, k=self._k_pivot_grid)
        pk_prim = self.cosmo.get('primordial.pk', k=self._k_pivot_grid) * self._k_pivot_grid if self._n_varied else None
        self.m = self._log_slope(pknow, pk_prim=pk_prim, kp=kp)
        self.n = self.cosmo.get('params.n_s')
        self.dm = self.m - self._m_fid
        self.dn = self.n - self._n_fid
        self.dc = self._log_curvature(pknow, pk_prim=pk_prim, kp=kp) - self._dc_fid
        pknow_turn = self.cosmo.get('fourier.pk_now', of='delta_cb', engine=self._with_now, z=self.z, k=self._k_turn_grid)
        # broadband (equality) scale relative to the wiggle phase, in the data frame: the
        # template dilates the no-wiggle part by e^deps on top of the classic AP dilation, so
        # deps tracks ln(k_eq * r_d) relative to fiducial -- blind to h and to n_s
        self.deps = (self._log_k_turnover(pknow_turn, self.n) - self._log_k_turn_fid) + jnp.log(s)
        # BAO wiggle / baryon-suppression depth relative to fiducial: an omega_b / omega_m-like
        # ratio, blind to h and n_s.  Pure standalone function pair from wiggle.py; the
        # estimator itself is chosen by the ``gam_estimator`` keyword (see __post_init__).
        log_pk_gam = jnp.log(self.cosmo.get('fourier.pk', of='delta_cb', z=self.z, k=self._k_gam_fine))
        log_pknow_gam = jnp.log(self.cosmo.get('fourier.pk_now', of='delta_cb', engine=self._with_now,
                                               z=self.z, k=self._k_gam_fine))
        self.dgam = self._gam_est.apply(self._gam_state, self._log_k_gam_fine, log_pk_gam,
                                        log_pknow_gam, rd)
        sigma8 = self.cosmo.get('fourier.sigma8_z', of='delta_cb', z=self.z)
        fsigma8 = self.cosmo.get('fourier.sigma8_z', of='theta_cb', z=self.z)
        # Eq. 3.11 of https://arxiv.org/abs/2106.07641
        Ap = jnp.exp(jnp.interp(jnp.log(kp), np.log(self._k_pivot_grid), jnp.log(pknow))) / s ** 3
        self.Ap = Ap
        self.f_sqrt_Ap = fsigma8 / sigma8 * Ap ** 0.5
        self.df = self.f_sqrt_Ap / self._f_sqrt_Ap_fid
        self.dA = self.Ap / self._Ap_fid

        return self

    def tree_flatten(self):
        leaves, aux = super().tree_flatten()
        aux = dict(aux)
        # The mode changes the definition of ``m``, so an emulated or rebuilt theory must
        # keep it: the compression observable validates a free ``dn`` against it.
        aux['n_varied'] = self.n_varied
        return leaves + [self.m, self.n, self.dm, self.dn, self.df, self.f_sqrt_Ap, self.Ap, self.dA,
                         self.dc, self.deps, self.dgam], aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        (obj.DH_over_rd, obj.DM_over_rd, obj.DH_over_DM, obj.DV_over_rd, obj.F_AP,
         obj.qpar, obj.qper, obj.qiso, obj.qap,
         obj.m, obj.n, obj.dm, obj.dn, obj.df, obj.f_sqrt_Ap, obj.Ap, obj.dA,
         obj.dc, obj.deps, obj.dgam) = children
        obj.z = aux['z']
        # Emulators written before this key existed carry no n_varied; they were all trained
        # in the default mode, so False is the correct fallback.
        obj._n_varied = bool(aux.get('n_varied', False))
        return obj





# ── run-time scalar provider ──────────────────────────────────────────────────

class ScalingScalars(Calculator):
    r"""
    Run-time scalar provider for the exact-scaling emulator protocol: cosmology in,
    (qpar, qper, f, sigma8, fsigma8, sigma_mpc, h) out -- the quantities the emulated classes in
    :mod:`~desilike.theories.galaxy_clustering.full_shape` consume.  Named by
    ``DirectSpectrum2Template.get_emulator_cls(quantities='scaling')``: only a direct template needs it, every other template computes
    its scalars in closed form and is simply run.

    Computed from its cosmology, nothing fitted: a deployed routed emulator reads it off the pipeline's own cosmology (an emulated one,
    shared by every tracer), or off the cosmology emulator it embeds (see :meth:`~desilike.theories.galaxy_clustering.full_shape._ScaledEmulator.train`).

    Parameters
    ----------
    z : float
        Effective redshift.
    fiducial : str, tuple, dict, or cosmoprimo.Cosmology, default='DESI'
        Fiducial cosmology anchoring the (qpar, qper) ratios and ``sigma8_fid``.
    cosmo : CosmoprimoCosmology, optional
        Cosmology dependency; a fresh one is created by default.
    engine : str, default='class'
        Engine for the internally-created cosmology (ignored when *cosmo* is given).
    """

    def __init__(self, z=1., fiducial='DESI', engine='class', cosmo=None):
        if cosmo is None:
            cosmo = CosmoprimoCosmology(engine=engine, fiducial=fiducial)
        self.cosmo = cosmo

    # R nodes [Mpc/h] for the fixed-Mpc amplitude sigma_mpc = sigma_R(R = 8 h_fid / h):
    # a static requirement set (requirements cannot depend on run-time h), interpolated by
    # global Lagrange in ln R.  Covers h / h_fid in ~[0.8, 1.25].
    _sigma_r_nodes = tuple(8. * np.linspace(0.8, 1.25, 5))

    @classmethod
    def calculator_from_template(cls, template, cosmo=None):
        """The provider of the scalars *template* implies, on *cosmo*: by default a CLONE of the template's own cosmology, not a fresh
        one, so that the provider is parameterised the way the pipeline is (a pipeline varying ``H0`` and ``A_s`` would otherwise hand it
        names its graph never exposed), and not the object itself, since one cosmology node shared by two separately compiled graphs is
        its own bug. The pipeline's cosmology itself (:meth:`~desilike.theories.galaxy_clustering.full_shape._ScaledEmulator.to_calculator`)
        is a node of the one graph."""
        return cls(z=template.z, fiducial=template._fiducial, cosmo=template.cosmo.clone() if cosmo is None else cosmo)

    def __post_init__(self, z=1., fiducial='DESI', engine='class', cosmo=None):
        from cosmoprimo import constants
        self.z = float(z)
        self.cosmo.add_requirements({
            'fourier.sigma8_z': [{'of': 'delta_cb', 'z': self.z}, {'of': 'theta_cb', 'z': self.z}],
            'fourier.sigma_rz': [{'of': 'delta_cb', 'z': self.z, 'r': np.array(self._sigma_r_nodes)}],
            'background.efunc': [{'z': self.z}],
            'background.comoving_transverse_distance': [{'z': self.z}],
        })
        self._fiducial = _get_fiducial(fiducial)
        self._DH_fid = float(constants.c / 1e3 / (100. * self._fiducial.efunc(self.z)))
        self._DM_fid = float(self._fiducial.comoving_transverse_distance(self.z))
        self._sigma8_fid = float(self._fiducial.get_fourier().sigma8_z(self.z, of='delta_cb'))
        self._h_fid = float(self._fiducial.h)

    def __call__(self):
        from cosmoprimo import constants
        from cosmoprimo.emulators.tools.utils import lagrange_weights
        fourier, background = self.cosmo.get_fourier(), self.cosmo.get_background()
        self.sigma8 = fourier.sigma8_z(of='delta_cb', z=self.z)
        self.fsigma8 = fourier.sigma8_z(of='theta_cb', z=self.z)
        self.f = self.f0 = self.fsigma8 / self.sigma8
        self.qpar = constants.c / 1e3 / (100. * background.efunc(z=self.z)) / self._DH_fid
        self.qper = background.comoving_transverse_distance(z=self.z) / self._DM_fid
        self.sigma8_fid = jnp.asarray(self._sigma8_fid)
        # `h` as an OUTPUT: the exact-scaling dilation is h / h_fid, and the emulator that needs it cannot read `h` out of the sampled
        # parameters -- a pipeline may vary H0. Here it is resolved whatever the basis.
        self.h = self.cosmo['h']
        # Fixed-Mpc amplitude sigma_mpc = sigma_R(R = 8 h / h_fid [Mpc/h]): the amplitude anchor the exact-scaling h-routing needs (the
        # sigma8 window moves with h and would double-count the dilation). sigma8 times the window-shift ratio, both from the same
        # sigma_R values at the static R nodes (Lagrange in ln R): scheme-independent, and exactly sigma8 at h = h_fid.
        sigma_r_values = jnp.ravel(fourier.sigma_rz(of='delta_cb', z=self.z, r=np.array(self._sigma_r_nodes)))
        log_nodes = jnp.log(jnp.asarray(self._sigma_r_nodes))
        weights_target = lagrange_weights(log_nodes, jnp.log(8. * self.h / self._h_fid))
        weights_eight = lagrange_weights(log_nodes, jnp.log(8.))
        self.sigma_mpc = self.sigma8 * jnp.sum(weights_target * sigma_r_values) / jnp.sum(weights_eight * sigma_r_values)

    def tree_flatten(self):
        children = [self.sigma_mpc, self.qpar, self.qper, self.f, self.f0, self.sigma8, self.fsigma8, self.sigma8_fid, self.h]
        return children, {'z': self.z}

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.sigma_mpc, obj.qpar, obj.qper, obj.f, obj.f0, obj.sigma8, obj.fsigma8, obj.sigma8_fid, obj.h = children
        obj.z = aux['z']
        return obj
