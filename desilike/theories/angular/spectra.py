r"""Angular spectra calculators in the Limber approximation.

:class:`KappaKappaSpectrum` is the CMB-lensing convergence auto-spectrum,

.. math::

    C_L^{\kappa\kappa} = \int_{\chi(z_\mathrm{min})}^{\chi_\ast} d\chi\, \frac{g_\kappa(\chi)^2}{f_K(\chi)^2}\, \frac{k^4}{4}\,
    P_{\Phi + \Psi}\left(k = \frac{L + 1/2}{f_K(\chi)}, z(\chi)\right),

with the cosmology's non-linear Weyl potential power up to ``z_nonlinear_max``, and above it the linear one at ``z_nonlinear_max``
evolved as :math:`[(1 + z) D(z)]^2` (GR in matter domination). Every lensing leg reads the Weyl potential :math:`\Phi + \Psi`
(``'fourier.pk'`` of ``'phi_plus_psi'``), so that a modified-gravity cosmology (e.g. :math:`\mu`, :math:`\Sigma`) acts through it; a galaxy
leg crossing a lensing one multiplies the galaxy--matter power by the ratio of the linear Weyl and matter amplitudes. Kernels and
conventions are those of :mod:`desilike.theories.angular.limber`.
"""


import numpy as np
import jax
import jax.numpy as jnp
from cosmoprimo import constants

from desilike.base import Calculator
from desilike.parameter import Variable
from desilike.emulators.api import CalculatorEmulator
from desilike.theories.primordial_cosmology import CosmoprimoCosmology
from . import limber
import itertools


#: Redshift nodes per unit :math:`\ln(1 + z)` at which the non-linear power (Weyl potential, matter) is evaluated, :math:`\ln P` being then
#: splined in :math:`\ln(1 + z)` onto the quadrature redshifts (the DESI Y3 C3-CMBx likelihood's density); at least NONLINEAR_NODE_MINIMUM.
NONLINEAR_NODE_DENSITY = 24.
NONLINEAR_NODE_MINIMUM = 8


def evaluation_ells(ell, ell_exact_max=100, ell_log_count=96):
    """
    Multipoles a spectrum is computed at before a cubic spline onto ``ell``: every integer up to ``ell_exact_max``, then
    ``ell_log_count`` geometrically spaced integers up to ``max(ell)``; ``ell`` itself when it is no longer than that.

    Parameters
    ----------
    ell : array
        Output multipoles.
    ell_exact_max : int, default=100
        Every integer multipole up to it.
    ell_log_count : int, default=96
        Number of geometrically spaced multipoles above ``ell_exact_max``.

    Returns
    -------
    nodes : array
        Sorted multipoles, including ``min(ell)`` and ``max(ell)``.
    """
    ell = np.asarray(ell, dtype='f8')
    ell_min, ell_max = ell.min(), ell.max()
    exact = np.arange(np.floor(ell_min), min(ell_exact_max, ell_max) + 1.)
    log = np.geomspace(max(ell_exact_max, ell_min), ell_max, ell_log_count) if ell_max > ell_exact_max else np.array([])
    nodes = np.unique(np.concatenate([exact, np.round(log), [ell_min, ell_max]]))
    if nodes.size >= ell.size:
        return np.unique(ell)
    return nodes


def _spline_ells(ell, nodes, values):
    """Cubic spline (not-a-knot) of ``values`` (last axis on ``nodes``) onto ``ell``."""
    if nodes.size == np.unique(ell).size and np.all(nodes == np.unique(ell)):
        return values[..., np.searchsorted(nodes, ell)]
    from scipy.interpolate import CubicSpline
    # ell and the nodes are fixed: the spline is a fixed (nell, nnodes) matrix (NaN rows outside the nodes), so that its tangents in the
    # analytic marginalization are one matrix product rather than a gather per solved parameter
    matrix = CubicSpline(np.asarray(nodes, dtype='f8'), np.eye(len(nodes)), bc_type='not-a-knot', extrapolate=False)(np.asarray(ell, dtype='f8'))
    return values @ jnp.asarray(matrix).T


class KappaKappaSpectrum(Calculator):
    r"""
    CMB-lensing convergence auto-spectrum :math:`C_L^{\kappa\kappa}` in the (extended) Limber approximation.

    Parameters
    ----------
    ell : array, default=None
        Multipoles :math:`L`. Defaults to ``2, ..., 3000``.
    cosmo : PrimordialCosmology, default=None
        Cosmology; ``None`` builds a :class:`~desilike.theories.primordial_cosmology.CosmoprimoCosmology` with ``engine`` and
        ``fiducial``. It must serve the non-linear ``'fourier.pk'`` up to ``z_nonlinear_max``: CAMB and ACE do to 5, CLASS
        stops at ~3.5.
    method : str, default='limber'
        Projection: 'limber' (extended Limber approximation), the only one implemented.
    z_min : float, default=1e-3
        Lower integration redshift; the upper limit is :math:`\chi_\ast`, at the cosmology's ``'thermodynamics.z_star'``.
    z_nonlinear_max : float, default=5.
        Above it, the linear spectrum at ``z_nonlinear_max`` evolved with :math:`[D(z) / D(z_\mathrm{nl})]^2` (as the DESI Y3 C3-CMBx
        likelihood's ``nonlinear_redshift_max``).
    order : int, default=128
        Gauss-Legendre order of the integral in comoving distance.
    k : array, default=None
        Wavenumbers [h/Mpc] the Weyl potential power is requested on, then interpolated log-log, with power-law tails beyond.
        Defaults to 400 points from 1e-5 to 100 h/Mpc.
    ell_exact_max, ell_log_count : int, default=100, 96
        Multipoles computed before the spline onto ``ell``; see :func:`evaluation_ells`.
    engine : str, default='camb'
        Engine of the default cosmology.
    fiducial : str, default='DESI'
        Fiducial of the default cosmology.

    Attributes set by ``__call__``
    ------------------------------
    spectrum : array
        :math:`C_L^{\kappa\kappa}` at ``ell``.
    """

    def __init__(self, ell=None, cosmo=None, method='limber', z_min=1e-3, z_nonlinear_max=5., order=128, k=None, ell_exact_max=100, ell_log_count=96,
                 engine='camb', fiducial='DESI'):
        if method != 'limber':
            raise ValueError(f"method must be 'limber' (the only projection implemented), got {method!r}")
        if cosmo is None:
            cosmo = CosmoprimoCosmology(engine=engine, fiducial=fiducial)
        self.cosmo = cosmo

    def __post_init__(self, ell=None, cosmo=None, method='limber', z_min=1e-3, z_nonlinear_max=5., order=128, k=None, ell_exact_max=100, ell_log_count=96,
                      engine='camb', fiducial='DESI'):
        self.ell = np.arange(2., 3001.) if ell is None else np.asarray(ell, dtype='f8')
        self._ell_nodes = evaluation_ells(self.ell, ell_exact_max=ell_exact_max, ell_log_count=ell_log_count)
        self._z_min, self._z_nonlinear_max, self._order = float(z_min), float(z_nonlinear_max), int(order)
        self._k = np.geomspace(1e-5, 1e2, 400) if k is None else np.asarray(k, dtype='f8')
        count = max(NONLINEAR_NODE_MINIMUM, int(np.ceil(NONLINEAR_NODE_DENSITY * (np.log1p(self._z_nonlinear_max) - np.log1p(self._z_min)))))
        self._z_nonlinear = np.expm1(np.linspace(np.log1p(self._z_min), np.log1p(self._z_nonlinear_max), count))
        # chi(z) lookup, also inverted for z(chi), up to beyond any z_star; and the growth of the linear tail, up to z = 400
        # (cosmoprimo integrates its growth from z ~ 400) and as 1 / (1 + z) beyond, where W_kappa -> 0 anyway
        self._z_lookup = np.expm1(np.linspace(0., np.log1p(1500.), 4096))
        self._z_growth = np.expm1(np.linspace(np.log1p(self._z_nonlinear_max), np.log1p(400.), 128))

    def snap_flatten(self):
        """Return no children, and the multipoles, the redshift bounds, the quadrature order and the grids (aux): the redshift bounds set
        the grids, so that spectra of one pipeline run as one vmapped call in traced graphs only with the same settings (see
        :meth:`Calculator.snap_flatten`)."""
        return (), (self.ell, self._ell_nodes, self._z_min, self._z_nonlinear_max, self._order, self._k, self._z_nonlinear, self._z_lookup, self._z_growth)

    @classmethod
    def get_emulator_cls(cls):
        """:class:`SpectraBasisEmulator`."""
        return SpectraBasisEmulator

    def __call__(self):
        cosmo = self.cosmo
        chi_lookup = cosmo.get('background.comoving_radial_distance', z=self._z_lookup)
        z_star = cosmo.get('thermodynamics.z_star')
        curvature = limber.curvature(cosmo.get('params.Omega_k'))
        chi_star = jnp.interp(jnp.log1p(z_star), jnp.log1p(self._z_lookup), chi_lookup)
        chi_min = jnp.interp(jnp.log1p(self._z_min), jnp.log1p(self._z_lookup), chi_lookup)
        chi, weights = limber.nodes_and_weights(chi_min, chi_star, order=self._order)
        z = limber.redshift_at_distance(chi, self._z_lookup, chi_lookup)
        f_k = limber.comoving_transverse_distance(chi, curvature)
        kernel = limber.cmb_lensing_kernel(chi, chi_star, curvature)
        k = limber.limber_wavenumbers(self._ell_nodes, f_k)
        # the Weyl potential's non-linear power up to z_nonlinear_max, splined in redshift from its nodes
        table = jnp.stack([cosmo.get('fourier.pk', of='phi_plus_psi', z=redshift, k=self._k, non_linear=True) for redshift in self._z_nonlinear])
        nonlinear = limber.power_law_interpolate(k, self._k, limber.spline_in_redshift(jnp.minimum(z, self._z_nonlinear_max), self._z_nonlinear, table))
        # linear beyond, from z_nonlinear_max: Phi + Psi grows as (1 + z) D(z) (GR, matter domination)
        linear = limber.power_law_interpolate(k, self._k, cosmo.get('fourier.pk', of='phi_plus_psi', z=self._z_nonlinear_max, k=self._k))
        log_growth = jnp.log(cosmo.get('background.growth_factor', z=self._z_growth))
        log1pz, log1pz_growth = jnp.log1p(z), jnp.log1p(self._z_growth)
        log_growth_at_z = jnp.where(log1pz <= log1pz_growth[-1], jnp.interp(log1pz, log1pz_growth, log_growth),
                                    log_growth[-1] - (log1pz - log1pz_growth[-1]))
        weyl_ratio = jnp.exp(log_growth_at_z - log_growth[0]) * (1. + z) / (1. + self._z_nonlinear_max)
        power = jnp.where((z <= self._z_nonlinear_max)[:, None], nonlinear, linear * weyl_ratio[:, None]**2)
        # two lensing legs
        values = limber.project(weights, kernel**2, f_k, limber.lensing_leg(k)**2 * power)
        self.spectrum = _spline_ells(self.ell, self._ell_nodes, values)
        return self.spectrum

    def tree_flatten(self):
        return [self.spectrum], {'ell': self.ell}

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.spectrum = children[0]
        obj.ell = aux['ell']
        return obj


class MagnificationSpectrum(Calculator):
    r"""
    Magnification spectra of a source sample, on the non-linear Weyl potential power, with no nuisance parameter: ``kind='kappa'``, CMB
    convergence x magnification (geometric kernel :math:`g_\kappa g_\mu`), the term :class:`KappaGalaxyBasis` multiplies by :math:`5 s_\mu - 2`;
    ``kind='magnification'``, magnification x magnification (:math:`g_\mu^2`), the one :class:`GalaxyGalaxyBasis` multiplies by
    :math:`(5 s_\mu - 2)^2`. Two lensing legs, from ``z_foreground_min`` to the back of the sources. It is the only part of those bases
    that needs the non-linear power, and a function of the cosmology alone: the bases create it apart (``magnification_spectrum``),
    so that it can be emulated while their perturbation-theory part stays exact.

    Parameters
    ----------
    ell : array
        Multipoles it is computed at (the bases' evaluation multipoles, :func:`evaluation_ells`).
    z, nz : array
        The source redshift distribution, piecewise linear through ``(z, nz)``, zero outside; not normalized.
    zeff : float, default=None
        A redshift added to the nodes of the non-linear power (the bases' effective redshift, so that their grids match).
    cosmo : PrimordialCosmology, default=None
        Cosmology, serving the non-linear ``'fourier.pk'`` of ``'phi_plus_psi'``; ``None`` builds a CosmoprimoCosmology with ``engine`` and
        ``fiducial``.
    method : str, default='limber'
        Projection: 'limber', the only one implemented.
    kind : str, default='kappa'
        'kappa' or 'magnification'.
    z_foreground_min : float, default=1e-3
        Lower redshift of the projection.
    order : int, default=128
        Gauss-Legendre order of the integrals in comoving distance (and of the lensing efficiency's).
    k : array, default=None
        Wavenumbers [h/Mpc] of the Weyl potential power, as the bases'.

    Attributes set by ``__call__``
    ------------------------------
    value : array (nell,)
        The projected spectrum at ``ell``.
    """

    def __init__(self, ell=None, z=None, nz=None, zeff=None, cosmo=None, method='limber', kind='kappa', z_foreground_min=1e-3, order=128, k=None, engine='camb',
                 fiducial='DESI'):
        if method != 'limber':
            raise ValueError(f"method must be 'limber' (the only projection implemented), got {method!r}")
        if kind not in ('kappa', 'magnification'):
            raise ValueError(f"kind must be 'kappa' or 'magnification', got {kind!r}")
        if cosmo is None:
            cosmo = CosmoprimoCosmology(engine=engine, fiducial=fiducial)
        self.cosmo = cosmo

    def __post_init__(self, ell=None, z=None, nz=None, zeff=None, cosmo=None, method='limber', kind='kappa', z_foreground_min=1e-3, order=128, k=None, engine='camb',
                      fiducial='DESI'):
        if ell is None or z is None or nz is None:
            raise ValueError('provide the multipoles ell and the source redshift distribution (z, nz)')
        self.ell, self.kind = np.asarray(ell, dtype='f8'), kind
        self._z_nodes, self._nz_nodes = np.asarray(z, dtype='f8'), np.asarray(nz, dtype='f8')
        self._z_source = (float(self._z_nodes[0]), float(self._z_nodes[-1]))
        self._z_foreground_min, self._order = float(z_foreground_min), int(order)
        z_norm, weights_norm = limber.nodes_and_weights(*self._z_source, order=4 * self._order)
        self._nz_normalization = float(np.sum(weights_norm * limber.piecewise_linear_density(z_norm, self._z_nodes, self._nz_nodes)))
        self._k = np.geomspace(1e-5, 1e2, 400) if k is None else np.asarray(k, dtype='f8')
        z_low = min(self._z_foreground_min, self._z_source[0])
        count = max(NONLINEAR_NODE_MINIMUM, int(np.ceil(NONLINEAR_NODE_DENSITY * (np.log1p(self._z_source[1]) - np.log1p(z_low)))))
        nodes = np.expm1(np.linspace(np.log1p(z_low), np.log1p(self._z_source[1]), count))
        self._z_nonlinear = nodes if zeff is None else np.unique(np.concatenate([nodes, [float(zeff)]]))
        # the spline in redshift on these nodes, a linear map of the data, computed here and batched with the nodes, as KappaGalaxyBasis's
        self._z_nonlinear_basis = limber.cubic_spline_basis(np.log1p(self._z_nonlinear))
        self._z_lookup = np.expm1(np.linspace(0., np.log1p(1500.), 4096))

    def snap_flatten(self):
        """Return the source redshift distribution, its bounds and normalization, the lower redshift of the projection and the redshift
        nodes of the non-linear power with their spline basis (children), and the multipoles, the kind, the quadrature order and the k and
        lookup grids (aux): the magnification spectra of a pipeline's bins run as one vmapped call in traced graphs when their redshift grids
        have the same sizes (see :meth:`Calculator.snap_flatten`)."""
        children = (self._z_nodes, self._nz_nodes, self._z_source, self._nz_normalization, self._z_foreground_min, self._z_nonlinear,
                    self._z_nonlinear_basis)
        return children, (self.ell, self.kind, self._order, self._k, self._z_lookup)

    def snap_unflatten(self, children):
        (self._z_nodes, self._nz_nodes, self._z_source, self._nz_normalization, self._z_foreground_min, self._z_nonlinear,
         self._z_nonlinear_basis) = children

    @classmethod
    def get_emulator_cls(cls):
        """:class:`SpectraBasisEmulator`."""
        return SpectraBasisEmulator

    def __call__(self):
        cosmo = self.cosmo
        chi_lookup = cosmo.get('background.comoving_radial_distance', z=self._z_lookup)
        log_efunc = jnp.log(cosmo.get('background.efunc', z=self._z_lookup))
        curvature = limber.curvature(cosmo.get('params.Omega_k'))
        chi_bounds = jnp.interp(jnp.log1p(jnp.asarray((self._z_foreground_min, self._z_source[1]))), jnp.log1p(self._z_lookup), chi_lookup)
        chi, weights = limber.nodes_and_weights(chi_bounds[0], chi_bounds[1], order=self._order)
        z = limber.redshift_at_distance(chi, self._z_lookup, chi_lookup)
        f_k = limber.comoving_transverse_distance(chi, curvature)
        # the lensing efficiency of the sources behind each node
        chi_source_bounds = jnp.interp(jnp.log1p(jnp.asarray(self._z_source)), jnp.log1p(self._z_lookup), chi_lookup)
        lower = jnp.minimum(jnp.maximum(chi, chi_source_bounds[0]), chi_source_bounds[1])
        source_chi, source_weights = limber.nodes_and_weights(lower, chi_source_bounds[1], order=self._order)
        source_z = limber.redshift_at_distance(source_chi, self._z_lookup, chi_lookup)
        source_efunc = jnp.exp(jnp.interp(jnp.log1p(source_z), jnp.log1p(self._z_lookup), log_efunc))
        source_kernel = limber.galaxy_kernel(source_z, source_efunc, limber.piecewise_linear_density(source_z, self._z_nodes, self._nz_nodes),
                                             self._nz_normalization)
        efficiency = limber.magnification_efficiency(chi, source_chi, source_weights, source_kernel, curvature)
        magnification = limber.magnification_kernel(chi, efficiency, curvature)
        if self.kind == 'kappa':
            chi_star = jnp.interp(jnp.log1p(cosmo.get('thermodynamics.z_star')), jnp.log1p(self._z_lookup), chi_lookup)
            kernel = limber.cmb_lensing_kernel(chi, chi_star, curvature) * magnification
        else:
            kernel = magnification**2
        k = limber.limber_wavenumbers(self.ell, f_k)
        table = jnp.stack([cosmo.get('fourier.pk', of='phi_plus_psi', z=redshift, k=self._k, non_linear=True) for redshift in self._z_nonlinear])
        power = limber.power_law_interpolate(k, self._k, limber.spline_in_redshift(z, self._z_nonlinear, table, basis=self._z_nonlinear_basis))
        # two lensing legs
        self.value = limber.project(weights, kernel, f_k, limber.lensing_leg(k)**2 * power)
        return self.value

    def tree_flatten(self):
        return [self.value], {'ell': self.ell, 'kind': self.kind}

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.value = children[0]
        obj.ell, obj.kind = aux['ell'], aux['kind']
        return obj


_KAPPA_GALAXY_MODELS = ('linear', 'heft', 'lpt')

#: Columns of velocileptors' real-space LPT table forming the matter--galaxy cross-spectrum, contracted with (1, b1/2, b2/2, bs/2, b3/2)
#: (Lagrangian biases); the galaxy auto-spectrum takes all twelve, (1, b1, b1^2, b2, b1 b2, b2^2, bs, b1 bs, b2 bs, bs^2, b3, b1 b3).
LPT_MATTER_GALAXY_COLUMNS = (0, 1, 3, 6, 10)
#: Wavenumbers [h/Mpc] the real-space LPT table is computed on, then interpolated (cubic in log k, held constant beyond); the pt's
#: template then tabulates the linear power to twice the last one, the one-loop integrals reading it that far.
LPT_K = np.geomspace(5e-4, 10., 160)
#: Wavenumbers [h/Mpc] at which the angular spectra compute the real-space LPT table (velocileptors' k integrals of the q-functions,
#: ``make_ptable``, one per k), then interpolated; kept up to the pt's cutoff. Apart from LPT_K (the pt's own grid, which keys its emulator).
LPT_TABLE_K = np.geomspace(5e-4, 10., 80)
#: velocileptors grid options of the real-space LPT pt, those of C3's CLEFT; CLEFT resums the linear displacement in full whatever
#: the pt's kIR (it reads the sum of the kIR parts), so only the q grid (cutoff, extrap, N) matters.
LPT_OPTIONS = dict(kIR=None, cutoff=5, extrap_min=-5, extrap_max=3, N=2000)
_KAPPA_GALAXY_PRIOR_BASES = ('physical', 'physical_aap')
_KAPPA_GALAXY_B3_BASES = ('lagrangian', 'folps')


def _lagrangian_cubic_bias(b3, b1L, bsL, A=1., A_AP=1., b3_basis='lagrangian'):
    r"""
    velocileptors' LPT cubic bias :math:`b_3^L` from the sampled ``b3``.

    With ``b3_basis='lagrangian'``, :math:`b_3^L = b_3 / (A^4 A_\mathrm{AP})`, as the LPT :math:`P_\ell`' physical basis and C3.
    With ``b3_basis='folps'``, ``b3`` is FOLPS' physical one, the offset of :math:`b_\mathrm{td}` from its co-evolution value
    :math:`23/42\,b_1^L`, the cubic bias following the tidal one, :math:`b_{3\mathrm{nl}} = -32/21\,(b_{\mathcal{G}_2} + 2/5\,b_\mathrm{td})` with
    :math:`b_{\mathcal{G}_2} = b_s^L - 2/7\,b_1^L`. velocileptors' EPT cubic bias is :math:`10\,b_{3\mathrm{nl}}` (its template 1/10 of FOLPS'
    :math:`\sigma_{23} P`, as the REPT branch of the full-shape theories), and :math:`3\,b_3^L + b_1^L` in terms of the LPT one: measured on the
    same k-expanded tables, :math:`3.0000 \pm 0.0002` and :math:`0.998\,b_1^L`, EPT then matching LPT's :math:`P_{gg}` to :math:`10^{-4}` over
    :math:`0.02 < k < 0.2\,h/\mathrm{Mpc}`. At co-evolution (``b3 = bs = 0``) :math:`b_3^L = (32/315 - 1/10)\,b_1^L / 3 \simeq 5 \times 10^{-4} b_1^L`.
    """
    b3 = b3 / (A**4 * A_AP)
    if b3_basis == 'lagrangian':
        return b3
    tidal_bias = bsL - 2. / 7. * b1L
    tidal_difference_bias = b3 + 23. / 42. * b1L
    cubic_bias_eulerian = 10. * (-32. / 21.) * (tidal_bias + 2. / 5. * tidal_difference_bias)
    return (cubic_bias_eulerian - b1L) / 3.

#: The 15 Aemulus HEFT basis spectra, in the emulator's order: the CMB-lensing leg traces total matter, galaxies cb.
HEFT_BASIS_NAMES = ('matter_matter', 'matter_cb', 'cb_cb', 'delta_matter', 'delta_cb', 'delta_delta', 'delta2_matter', 'delta2_cb',
                    'delta2_delta', 'delta2_delta2', 's2_matter', 's2_cb', 's2_delta', 's2_delta2', 's2_s2')
#: The matter--galaxy ones, contracted with (1, b1^L, b2^L / 2, bs^L).
HEFT_MATTER_GALAXY_NAMES = ('matter_cb', 'delta_matter', 'delta2_matter', 's2_matter')


def _finite_lpt_table(k, spectra):
    r"""
    The LPT real-space table held constant beyond its last finite wavenumber (its k integrals can turn non-finite at high k for
    high-amplitude cosmologies, where a projection still reads it, if with a negligible weight).

    Parameters
    ----------
    k : array (nk,)
        Wavenumbers of the table.
    spectra : array (ncolumns, nk)
        The table.

    Returns
    -------
    spectra : array (ncolumns, nk)
        The table, unchanged if finite.
    k_max : float
        The last finite wavenumber, ``k[-1]`` if the table is finite.
    """
    finite = jnp.all(jnp.isfinite(spectra), axis=0)
    last = jnp.where(jnp.all(finite), k.size - 1, jnp.argmin(finite) - 1)  # the last finite index of the leading finite run
    last = jnp.maximum(last, 0)
    held = jnp.where(jnp.arange(k.size)[None, :] <= last, spectra, spectra[:, last][:, None])
    return held, jnp.asarray(k)[last]


def _project_lpt_table(k, k_table, k_max, spectra, factors):
    """The LPT table ``spectra`` (ncolumns, nk, on ``k_table``; :func:`_finite_lpt_table`, finite to ``k_max``) projected: its columns but
    the last at the Limber wavenumbers ``k`` (nnodes, nell), and -k^2 / 2 its last (the Zel'dovich spectrum, the counterterm template),
    interpolated (cubic in log k, held constant beyond ``k_max``) and summed over the nodes with ``factors`` (nnodes, nell): one matrix
    per factor (:func:`limber.cubic_projection_matrix`) times the table. Returns the list of projected columns and the template."""
    matrices = limber.cubic_projection_matrix(jnp.clip(k, k_table[0], k_max), k_table, jnp.stack([factors, -0.5 * k**2 * factors]))
    return list(spectra[:-1] @ matrices[0].T), spectra[-1] @ matrices[1].T


class KappaGalaxyBasis(Calculator):
    r"""
    The cosmology-dependent part of :math:`C_\ell^{\kappa g}` (:class:`KappaGalaxySpectrum`), with no nuisance parameter: the
    projected matter--galaxy basis, counterterm template and :math:`\kappa`--magnification term at the evaluation multipoles, and the two
    amplitudes normalizing the biases. Being a function of the cosmology alone, it is what an emulator of :math:`C_\ell^{\kappa g}` replaces;
    the bias contraction, linear in the biases at fixed amplitudes, stays exact.

    Every bias column of the model is kept, whatever biases are free downstream, so that an emulated basis serves any of them.

    Parameters
    ----------
    ell : array, default=None
        Multipoles. Defaults to ``2, ..., 2000``.
    z, nz : array
        Nodes of the piecewise-linear redshift distribution of the galaxies (as weighted for this cross-correlation), zero
        outside; normalized here.
    zeff : float
        Effective redshift: where the real-space galaxy power and the bias normalization are evaluated.
    cosmo : PrimordialCosmology, default=None
        Cosmology; ``None`` builds a :class:`~desilike.theories.primordial_cosmology.CosmoprimoCosmology` with ``engine``,
        ``fiducial``. It must serve the non-linear ``'fourier.pk'`` up to ``max(z)``.
    method : str, default='limber'
        Projection: 'limber' (Limber approximation), the only one implemented.
    model : str, default='linear'
        Real-space matter--galaxy power:

        - ``'linear'``: :math:`b_1^E P_{cb,m}`, with galaxies tracing cb as in C3:
          :math:`P_{cb,m} = (P_{cb} / P_{mm})^{1/2}_\mathrm{lin} P_{mm}^\mathrm{HMCode}` (counterterm template :math:`-k^2 P_{cb,m} / 2`).
        - ``'heft'``: the Aemulus HEFT emulator (``aemulus_heft.heft_emu_jax.NNHEFTEmulator``, C3's production provider), its
          matter--galaxy basis contracted with :math:`(1, b_1^L, b_2^L / 2, b_s^L)`, :math:`b_2^L = b_2^E - 8 b_1^L / 21`
          (counterterm template :math:`-k^2 P_{m,cb} / 2`), zero beyond its k support (0.001 to 3.9 h/Mpc). Constant-w only:
          NaN for :math:`w_a \neq 0`; trained over the Aemulus-:math:`\nu` Tier 1 box.
        - ``'lpt'``: velocileptors' real-space one-loop LPT (CLEFT), as
          :meth:`~desilike.theories.galaxy_clustering.LPTVelocileptorsPTSpectrum2Poles.real_space_table` of ``pt``; columns
          :data:`LPT_MATTER_GALAXY_COLUMNS` contracted with :math:`(1, b_1^L, b_2^L, b_s^L, b_3^L) / 2` (and the first with one),
          :math:`b_3` fixed at zero by default as in C3; counterterm template :math:`-k^2 P_\mathrm{Zel} / 2`. The pt runs on :math:`P_{cb}`; the
          matter leg is made total matter with :math:`(P_{mm} / P_{cb})^{1/2}_\mathrm{lin}` (C3 runs the cross on :math:`P_{cb,m}`
          instead; the two agree at linear order). Effective-redshift mode only.
    magnification : bool, default=True
        Whether to compute the :math:`\kappa`--magnification term.
    redshift_mode : str, default='effective'
        ``'effective'``: real-space galaxy power at ``zeff`` across the projection, as C3 does; ``'full'``: at each redshift.
    z_foreground_min : float, default=1e-3
        Lower redshift of the magnification projection.
    order : int, default=128
        Gauss-Legendre order of the integrals in comoving distance.
    k, ell_exact_max, ell_log_count, engine, fiducial
        As for :class:`KappaKappaSpectrum`; ``fiducial`` also normalizes the biases.
    pt : LPTVelocileptorsPTSpectrum2Poles, default=None
        ``model='lpt'`` only: the pt to take the real-space table of, e.g. shared with this tracer's
        :class:`~desilike.theories.galaxy_clustering.LPTVelocileptorsTracerSpectrum2Poles` (same effective redshift); ``None`` builds one
        on a :class:`~desilike.theories.galaxy_clustering.DirectSpectrum2Template` at ``zeff`` on ``cosmo``, with ``lpt_options``.
    lpt_options : dict, default=None
        ``model='lpt'``, ``pt=None`` only: velocileptors options of that pt (``cutoff``, ``N``, ...), over :data:`LPT_OPTIONS` (C3's).
        A pt shared with a P_ell theory runs that theory's q grid (desilike's defaults: cutoff = 10, N = 800, extrap -4 to 2).
    real_space : LPTVelocileptorsRealSpaceSpectrum, default=None
        ``model='lpt'`` only: the real-space table, e.g. shared with this tracer's other angular spectra, or emulated; ``None`` builds one
        on ``pt`` at :data:`LPT_TABLE_K`.
    magnification_spectrum : MagnificationSpectrum, default=None
        The magnification term's spectrum, e.g. emulated; ``None`` builds one.

    Attributes set by ``__call__``
    ------------------------------
    columns : array (ncolumns, nnodes)
        Projected basis, contracted with :math:`(1, b_1^L, b_2^L, b_s^L, b_3^L)` (the first ``ncolumns``): two columns for ``model='linear'``,
        four for ``'heft'`` (no :math:`b_3` term in Aemulus HEFT), five for ``'lpt'``; the bias normalizations of each model are folded in.
    counterterm : array (nnodes,)
        Projected counterterm template, multiplied by :math:`b_1^E (\epsilon - \alpha_a)`.
    magnification : array (nnodes,)
        Projected :math:`\kappa`--magnification term, multiplied by :math:`5 s_\mu - 2`; zero without magnification. Computed by the
        attribute ``magnification_spectrum``, a :class:`MagnificationSpectrum` (the only part on the non-linear power, for
        ``model`` 'lpt' and 'heft'), which can be emulated apart.
    amplitude : float
        :math:`A = \sigma_{8,cb}(z_\mathrm{eff}) / \sigma_{8,cb}^\mathrm{fid}(z_\mathrm{eff})`.
    ap_amplitude : float
        :math:`1 / (q_\perp^2 q_\parallel)` at :math:`z_\mathrm{eff}`, with respect to ``fiducial``.
    """

    #: :class:`MagnificationSpectrum`'s kind of the magnification term
    _magnification_kind = 'kappa'

    def snap_flatten(self):
        # See `Calculator.snap_flatten`. `__call__` reads its cosmology (`get`, at its redshifts), its real-space table, its magnification
        # spectrum and its instance data: the bases of a pipeline's bins run as one vmapped call in traced graphs, each with its redshift
        # distribution, effective redshift and fiducial normalizations, when their redshift grids have the same sizes and their models and
        # grids are the same.
        children = (self._z_nodes, self._nz_nodes, self._zeff, self._z_source, self._nz_normalization, self._z_nonlinear, self._z_nonlinear_basis,
                    self._sigma8_fid, self._efunc_fid, self._dm_fid)
        aux = (self.model, self._magnification, self._redshift_mode, self._order, self._k, self._z_lookup, self.ell_nodes,
               getattr(self, '_heft_emulator', None))
        return children, aux

    def snap_unflatten(self, children):
        (self._z_nodes, self._nz_nodes, self._zeff, self._z_source, self._nz_normalization, self._z_nonlinear, self._z_nonlinear_basis,
         self._sigma8_fid, self._efunc_fid, self._dm_fid) = children

    def __init__(self, ell=None, z=None, nz=None, zeff=None, cosmo=None, method='limber', model='linear', magnification=True, redshift_mode='effective',
                 z_foreground_min=1e-3, order=128, k=None, ell_exact_max=100, ell_log_count=96, engine='camb', fiducial='DESI', pt=None, lpt_options=None, real_space=None,
                 magnification_spectrum=None):
        if method != 'limber':
            raise ValueError(f"method must be 'limber' (the only projection implemented), got {method!r}")
        if model not in _KAPPA_GALAXY_MODELS:
            raise ValueError(f'model must be one of {_KAPPA_GALAXY_MODELS}, got {model!r}')
        if cosmo is None:
            cosmo = CosmoprimoCosmology(engine=engine, fiducial=fiducial)
        self.cosmo = cosmo
        if model == 'lpt':
            if redshift_mode != 'effective':
                raise ValueError("model='lpt' is evaluated at zeff: redshift_mode='effective' only")
            if real_space is None:
                from desilike.theories.galaxy_clustering import DirectSpectrum2Template, LPTVelocileptorsPTSpectrum2Poles, LPTVelocileptorsRealSpaceSpectrum
                if pt is None:
                    pt = LPTVelocileptorsPTSpectrum2Poles(k=LPT_K, template=DirectSpectrum2Template(z=zeff, cosmo=cosmo, fiducial=fiducial), ells=(0,),
                                                          **(LPT_OPTIONS | dict(lpt_options or {})))
                real_space = LPTVelocileptorsRealSpaceSpectrum(pt=pt, k=LPT_TABLE_K)
            self.real_space = real_space
        if magnification:
            # A caller may pass its own (possibly empty) instance to keep track of it, e.g. to emulate it: it is updated in place, never re-created.
            # The update of an emulated instance is a no-op.
            if magnification_spectrum is None:
                magnification_spectrum = MagnificationSpectrum()
            ell_nodes = evaluation_ells(np.arange(2., 2001.) if ell is None else np.asarray(ell, dtype='f8'), ell_exact_max=ell_exact_max,
                                        ell_log_count=ell_log_count)
            magnification_spectrum.update(ell=ell_nodes, z=z, nz=nz, zeff=None if zeff is None else float(np.mean(zeff)), method=method, cosmo=cosmo,
                                          kind=self._magnification_kind, z_foreground_min=z_foreground_min, order=order, k=k)
            self.magnification_spectrum = magnification_spectrum

    def __post_init__(self, ell=None, z=None, nz=None, zeff=None, cosmo=None, method='limber', model='linear', magnification=True, redshift_mode='effective',
                      z_foreground_min=1e-3, order=128, k=None, ell_exact_max=100, ell_log_count=96, engine='camb', fiducial='DESI', pt=None, lpt_options=None, real_space=None,
                      magnification_spectrum=None):
        from desilike.theories.primordial_cosmology import _get_fiducial

        if z is None or nz is None or zeff is None:
            raise ValueError('provide the redshift distribution (z, nz) and the effective redshift zeff')
        self.ell = np.arange(2., 2001.) if ell is None else np.asarray(ell, dtype='f8')
        self.ell_nodes = evaluation_ells(self.ell, ell_exact_max=ell_exact_max, ell_log_count=ell_log_count)
        if redshift_mode not in ('effective', 'full'):
            raise ValueError(f"redshift_mode must be 'effective' or 'full', got {redshift_mode!r}")
        self.model, self._magnification, self._redshift_mode = model, bool(magnification), redshift_mode
        self._z_nodes, self._nz_nodes = np.asarray(z, dtype='f8'), np.asarray(nz, dtype='f8')
        self._zeff, self._order = float(zeff), int(order)
        self._z_source = np.array([self._z_nodes[0], self._z_nodes[-1]])  # an array, so that snap batches it
        self._z_foreground_min = float(z_foreground_min)
        z_norm, weights_norm = limber.nodes_and_weights(*self._z_source, order=4 * self._order)
        self._nz_normalization = float(np.sum(weights_norm * limber.piecewise_linear_density(z_norm, self._z_nodes, self._nz_nodes)))
        self._k = np.geomspace(1e-5, 1e2, 400) if k is None else np.asarray(k, dtype='f8')
        z_low = min(self._z_foreground_min, self._z_source[0])
        count = max(NONLINEAR_NODE_MINIMUM, int(np.ceil(NONLINEAR_NODE_DENSITY * (np.log1p(self._z_source[1]) - np.log1p(z_low)))))
        self._z_nonlinear = np.unique(np.concatenate([np.expm1(np.linspace(np.log1p(z_low), np.log1p(self._z_source[1]), count)), [self._zeff]]))
        # the spline in redshift on these nodes (limber.spline_in_redshift) is a linear map of the data, computed here and batched with the nodes
        self._z_nonlinear_basis = limber.cubic_spline_basis(np.log1p(self._z_nonlinear))
        self._z_lookup = np.expm1(np.linspace(0., np.log1p(1500.), 4096))
        if self.model == 'heft':
            import warnings
            from aemulus_heft.heft_emu_jax import NNHEFTEmulator
            with warnings.catch_warnings():  # its float32 buffers, filled from float64 weight files
                warnings.filterwarnings('ignore', message='scatter inputs have incompatible types', category=FutureWarning)
                self._heft_emulator = NNHEFTEmulator()
        if self.model == 'lpt':
            template = getattr(self.real_space, 'template', None)  # an emulated table has none: its redshift was checked when it was built
            if template is not None and abs(float(template.z) - self._zeff) > 1e-6:
                raise ValueError(f'the lpt real-space table is at z = {float(template.z)}, not zeff = {self._zeff}')
        # bias normalization at the fiducial, as DirectSpectrum2Template's (sigma8 of cb, distances in Mpc/h)
        fiducial = _get_fiducial(fiducial)
        self._sigma8_fid = float(fiducial.get_fourier().sigma8_z(self._zeff, of='delta_cb'))
        self._efunc_fid = float(fiducial.efunc(self._zeff))
        self._dm_fid = float(fiducial.comoving_transverse_distance(self._zeff))

    def _grid(self, z_bounds, chi_lookup, curvature):
        """Quadrature on [chi(z_bounds[0]), chi(z_bounds[1])]: nodes, weights, redshifts and f_K."""
        chi_bounds = jnp.interp(jnp.log1p(jnp.asarray(z_bounds)), jnp.log1p(self._z_lookup), chi_lookup)
        chi, weights = limber.nodes_and_weights(chi_bounds[0], chi_bounds[1], order=self._order)
        return chi, weights, limber.redshift_at_distance(chi, self._z_lookup, chi_lookup), limber.comoving_transverse_distance(chi, curvature)

    def _weyl_lensing_leg(self, cosmo, k, z):
        """The lensing leg on the galaxy--matter power at Limber wavenumbers ``k`` (nnodes, nell) and node redshifts ``z``:
        (k^2 / 2) times the linear Weyl to matter amplitude ratio, (P_{Phi + Psi} / P_mm)^(1/2)."""
        ratio = jnp.sqrt(jnp.stack([cosmo.get('fourier.pk', of='phi_plus_psi', z=redshift, k=self._k) / cosmo.get('fourier.pk', of='delta_m', z=redshift, k=self._k)
                                    for redshift in self._z_nonlinear]))
        return limber.lensing_leg(k) * limber.power_law_interpolate(k, self._k, limber.spline_in_redshift(z, self._z_nonlinear, ratio,
                                                                                                          basis=self._z_nonlinear_basis))

    def _galaxy_kernel(self, z, log_efunc):
        """The galaxy kernel W_g at ``z``, ``log_efunc`` the log of E(z) on the lookup grid."""
        efunc = jnp.exp(jnp.interp(jnp.log1p(z), jnp.log1p(self._z_lookup), log_efunc))
        return limber.galaxy_kernel(z, efunc, limber.piecewise_linear_density(z, self._z_nodes, self._nz_nodes), self._nz_normalization)

    def _lpt_matter_galaxy(self, cosmo, k, factors):
        """The projected LPT matter--galaxy basis (:data:`LPT_MATTER_GALAXY_COLUMNS`) and counterterm template
        (-k^2 P_Zel / 2), at zeff; the pt's cb matter leg made total matter with (P_mm / P_cb)^(1/2) of the linear spectra. ``factors``
        (nnodes, nell): what multiplies the power at each node and multipole in the sum over nodes (:func:`limber.cubic_projection_matrix`)."""
        # (nk, 13): the 12 bias columns, then the Zel'dovich spectrum, on k_table (up to the pt's cutoff), interpolated below (cubic in log k,
        # held constant beyond)
        real_space, k_table = self.real_space.table, np.asarray(self.real_space.k)
        ratio = jnp.sqrt(cosmo.get('fourier.pk', of='delta_m', z=self._zeff, k=self._k) / cosmo.get('fourier.pk', of='delta_cb', z=self._zeff, k=self._k))
        ratio = jnp.exp(jnp.interp(jnp.log(k_table), jnp.log(self._k), jnp.log(ratio)))
        spectra = jnp.stack([real_space[:, column] for column in LPT_MATTER_GALAXY_COLUMNS] + [real_space[:, 12]]) * ratio
        spectra, k_max = _finite_lpt_table(k_table, spectra)
        return _project_lpt_table(k, k_table, k_max, spectra, factors)

    @classmethod
    def get_emulator_cls(cls):
        """:class:`SpectraBasisEmulator`."""
        return SpectraBasisEmulator

    def __call__(self):
        cosmo = self.cosmo
        chi_lookup = cosmo.get('background.comoving_radial_distance', z=self._z_lookup)
        log_efunc = jnp.log(cosmo.get('background.efunc', z=self._z_lookup))
        curvature = limber.curvature(cosmo.get('params.Omega_k'))
        chi_star = jnp.interp(jnp.log1p(cosmo.get('thermodynamics.z_star')), jnp.log1p(self._z_lookup), chi_lookup)

        # bias normalizations, in FOLPS' physical bases
        self.amplitude = cosmo.get('fourier.sigma8_z', of='delta_cb', z=self._zeff) / self._sigma8_fid
        qpar = self._efunc_fid / cosmo.get('background.efunc', z=self._zeff)
        qper = cosmo.get('background.comoving_transverse_distance', z=self._zeff) / self._dm_fid
        self.ap_amplitude = 1. / (qper**2 * qpar)

        # kappa x galaxy, over the source distribution; one lensing leg. Each basis spectrum is projected, contracted by the theory.
        chi, weights, z, f_k = self._grid(self._z_source, chi_lookup, curvature)
        kernel = limber.cmb_lensing_kernel(chi, chi_star, curvature) * self._galaxy_kernel(z, log_efunc)
        k = limber.limber_wavenumbers(self.ell_nodes, f_k)
        lensing_leg = self._weyl_lensing_leg(cosmo, k, z)

        def project(power):
            return limber.project(weights, kernel, f_k, lensing_leg * power)

        # columns in the (1, b1^L, b2^L, bs^L) basis
        if self.model == 'linear':  # b1^E P = (1 + b1^L) P
            table = jnp.stack([cosmo.get('fourier.pk', of='delta_m', z=redshift, k=self._k, non_linear=True) for redshift in self._z_nonlinear])
            # galaxies trace cb: P_cb,m = (P_cb / P_mm)^(1/2) P_mm, the ratio from the linear spectra (C3: sqrt(P_cb P_mm))
            table_cb = table * jnp.stack([jnp.sqrt(cosmo.get('fourier.pk', of='delta_cb', z=redshift, k=self._k) / cosmo.get('fourier.pk', of='delta_m', z=redshift, k=self._k))
                                          for redshift in self._z_nonlinear])
            if self._redshift_mode == 'effective':
                pk = limber.power_law_interpolate(k, self._k, limber.spline_in_redshift(jnp.array([self._zeff]), self._z_nonlinear, table_cb,
                                                                                         basis=self._z_nonlinear_basis)[0])
            else:
                pk = limber.power_law_interpolate(k, self._k, limber.spline_in_redshift(z, self._z_nonlinear, table_cb, basis=self._z_nonlinear_basis))
            projected = project(pk)
            columns, self.counterterm = [projected, projected], project(-0.5 * k**2 * pk)
        elif self.model == 'heft':  # (1, b1^L, b2^L / 2, bs^L)
            from cosmoprimo.jax import interp1d
            # the spectra at zeff (effective mode) or at each quadrature node
            z_heft = jnp.array([self._zeff]) if self._redshift_mode == 'effective' else z
            # inputs (ombh2, omch2, w0, n_s, ln(10^10 A_s), H0, m_nu, z): ln(10^10 A_s), whatever the emulator's docstring says; k in h/Mpc,
            # P in (Mpc/h)^3
            inputs = jnp.stack([jnp.full(z_heft.shape, cosmo.get(f'params.{name}')) for name in ['omega_b', 'omega_cdm', 'w0_fld', 'n_s', 'logA']]
                               + [jnp.full(z_heft.shape, 100. * cosmo.get('params.h')), jnp.full(z_heft.shape, cosmo.get('params.m_ncdm')), z_heft], axis=-1)
            k_native, spectra = self._heft_emulator.predict(inputs)
            spectra = jnp.asarray(spectra)[:, [HEFT_BASIS_NAMES.index(name) for name in HEFT_MATTER_GALAXY_NAMES]]  # (nz, 4, nk)

            def cubic_zero_outside(spectrum, k_at):
                # not-a-knot cubic in k, zero outside the emulator's support (C3's continuation), evaluated at the clipped k so that the branch
                # not taken carries no NaN
                value = interp1d(jnp.clip(k_at, k_native[0], k_native[-1]), k_native, spectrum, method='cubic2')
                return jnp.where((k_at >= k_native[0]) & (k_at <= k_native[-1]), value, 0.)

            if z_heft.size == 1:  # one spectrum, at every quadrature node
                power = jnp.stack([cubic_zero_outside(spectrum, k) for spectrum in spectra[0]])
            else:  # each node's own spectrum
                power = jnp.stack([jax.vmap(cubic_zero_outside)(spectra[:, column], k) for column in range(spectra.shape[1])])
            self.counterterm = project(-0.5 * k**2 * power[0])
            columns = [project(power[0]), project(power[1]), 0.5 * project(power[2]), project(power[3])]
        else:  # 'lpt': (1, b1^L / 2, b2^L / 2, bs^L / 2, b3^L / 2)
            columns, self.counterterm = self._lpt_matter_galaxy(cosmo, k, (weights * kernel / f_k**2)[:, None] * lensing_leg)
            columns = [columns[0]] + [0.5 * column for column in columns[1:]]
        self.columns = jnp.stack(columns)
        if self.model == 'heft':  # Aemulus HEFT is constant-w: NaN rather than an answer for another dark energy
            self.columns = jnp.where(cosmo.get('params.wa_fld') == 0., self.columns, jnp.nan)

        # kappa x magnification (MagnificationSpectrum, kind 'kappa')
        self.magnification = self.magnification_spectrum.value if self._magnification else jnp.zeros_like(self.counterterm)
        return self

    def tree_flatten(self):
        return [self.columns, self.counterterm, self.magnification, self.amplitude, self.ap_amplitude], {'ell': self.ell, 'ell_nodes': self.ell_nodes, 'model': self.model}

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.columns, obj.counterterm, obj.magnification, obj.amplitude, obj.ap_amplitude = children
        obj.ell, obj.ell_nodes, obj.model = aux['ell'], aux['ell_nodes'], aux['model']
        return obj


class KappaGalaxySpectrum(Calculator):
    r"""
    CMB-lensing convergence -- galaxy cross-spectrum :math:`C_\ell^{\kappa g}` in the Limber approximation,

    .. math::

        C_\ell^{\kappa g} = \sum_j c_j(b)\, C_{\ell, j}^{\kappa g} + q_\mu C_\ell^{\kappa\mu}
        + \alpha_a (-b_1^E T_\ell^{\kappa g}) + \epsilon\, (b_1^E T_\ell^{\kappa g}),

    following the DESI Y3 C3-CMBx likelihood: :math:`C_{\ell, j}^{\kappa g}` projects (kernel :math:`g_\kappa W_g`, one lensing
    leg, the galaxy--matter power times the linear Weyl to matter amplitude ratio) the real-space matter--galaxy basis spectra at the
    tracer's effective redshift, :math:`C_\ell^{\kappa\mu}` the non-linear Weyl potential power with the magnification kernel (two
    lensing legs), :math:`q_\mu = 5 s_\mu - 2`, and :math:`T_\ell^{\kappa g}` the
    counterterm template :math:`-k^2 P / 2` projected as the basis. With :math:`C_\ell^{\kappa g}` alone the two counterterm
    columns are anti-parallel and only :math:`\alpha_\times = -b_1^E (\alpha_a - \epsilon)` is constrained; both are kept, as in C3,
    analytically marginalized by default.

    The projections are those of a :class:`KappaGalaxyBasis` (attribute ``basis``), a function of the cosmology alone, which an
    emulator can replace; this calculator contracts them with the biases.

    The sampled biases are those of :class:`~desilike.theories.galaxy_clustering.FOLPSTracerSpectrum2Poles` in its physical bases,
    so that a tracer's angular and three-dimensional spectra share them: with :math:`A = \sigma_{8,cb}(z) / \sigma_{8,cb}^\mathrm{fid}(z)`
    and, for ``prior_basis='physical_aap'``, :math:`A_\mathrm{AP} = 1 / (q_\perp^2 q_\parallel)` (else one),
    :math:`b_1^L = b_1 / (A A_\mathrm{AP}^{1/2}) - 1`, :math:`b_s^L = b_s / (A^2 A_\mathrm{AP}^{1/2})`, and for ``model='heft'`` and
    ``model='lpt'`` :math:`b_2^E = b_2 / (A^2 A_\mathrm{AP}^{1/2})` (Eulerian, as FOLPS and as
    :class:`~desilike.theories.galaxy_clustering.LPTVelocileptorsTracerSpectrum2Poles`' physical bases),
    :math:`b_2^L = b_2^E - 8 b_1^L / 21`; for ``model='lpt'`` :math:`b_3^L = b_3 / (A^4 A_\mathrm{AP})`, as the LPT
    :math:`P_\ell`' physical basis, fixed at zero by default (as there, and as C3), or, with ``b3_basis='folps'``, FOLPS' physical
    ``b3`` mapped to it (:func:`_lagrangian_cubic_bias`), to share it with a FOLPS :math:`P_\ell`.

    Parameters
    ----------
    ell : array, default=None
        Multipoles. Defaults to ``2, ..., 2000``.
    model : str, default='linear'
        Real-space matter--galaxy power, 'linear', 'heft' or 'lpt' (:class:`KappaGalaxyBasis`); it sets the biases.
    magnification : bool, default=True
        Whether to include the :math:`\kappa`--magnification term (and its slope ``s_mu``).
    prior_basis : str, default='physical_aap'
        ``'physical_aap'`` or ``'physical'``, as for FOLPS.
    b3_basis : str, default='lagrangian'
        Meaning of ``b3`` for ``model='lpt'``: ``'lagrangian'``, the LPT cubic bias (C3's), or ``'folps'``, FOLPS' physical one.
    tracers : str, default=None
        Tracer namespace of the parameters (shared with that tracer's other spectra).
    params : dict, default=None
        Updates of the proposed parameters (priors, values, ...).
    basis : KappaGalaxyBasis, default=None
        The projections to contract, e.g. one shared or emulated; ``None`` builds one from ``ell``, ``model``, ``magnification`` and
        ``kwargs``. A given basis is passed ``ell`` on (an emulated one ignores it).
    **kwargs
        With ``basis=None``, the other arguments of :class:`KappaGalaxyBasis`: ``z``, ``nz``, ``zeff``, ``cosmo``, ``pt``, ``real_space``, ...;
        ignored with a basis.
    """
    def snap_flatten(self):
        # See `Calculator.snap_flatten`. `__call__` reads its parameters, its basis's outputs and its instance data, which must be the same:
        # the bins of a pipeline run as one vmapped call in traced graphs.
        return (), (self.ell, self._prior_basis, self._b3_basis, self._magnification)

    @classmethod
    def propose_params(cls, tracers=None, model='linear', magnification=True):
        from desilike.parameter import Parameter
        from desilike.theories.galaxy_clustering._multitracer import propose_params_multitracer

        params = [Parameter('b1', value=1.5, prior=dict(dist='uniform', limits=[0.1, 8.]), ref=dict(dist='norm', loc=1.5, scale=0.1), latex='b_1')]
        if model in ('heft', 'lpt'):  # FOLPS' physical-basis priors, the parameters being shared
            params += [Parameter('b2', value=0., prior=dict(dist='norm', loc=0., scale=20.), ref=dict(dist='norm', loc=0., scale=1.), latex='b_2'),
                       Parameter('bs', value=0., prior=dict(dist='norm', loc=0., scale=20.), ref=dict(dist='norm', loc=0., scale=1.), latex='b_s')]
        if model == 'lpt':  # as LPTVelocileptorsTracerSpectrum2Poles' physical bases: fixed at zero by default
            params.append(Parameter('b3', value=0., fixed=True, latex='b_3'))
        if magnification:
            params.append(Parameter('s_mu', value=0.4, prior=dict(dist='norm', loc=0.4, scale=0.1), ref=dict(dist='norm', loc=0.4, scale=0.01), latex=r's_\mu'))
        # C3's default prior set (LRG1 for alphax_eps); analytically marginalized
        params.append(Parameter('alphaa', value=0., prior=dict(dist='norm', loc=0., scale=12.5), ref=dict(dist='norm', loc=0., scale=1.), derived='marg', latex=r'\alpha_a'))
        params.append(Parameter('alphax_eps', value=0., prior=dict(dist='norm', loc=0., scale=23.4271547429), ref=dict(dist='norm', loc=0., scale=1.), derived='marg', latex=r'\epsilon'))
        return propose_params_multitracer(params, tracers)

    def __init__(self, ell=None, model='linear', magnification=True, prior_basis='physical_aap', b3_basis='lagrangian', tracers=None, params=None, basis=None, **kwargs):
        from desilike.parameter import VariableCollection
        from desilike.theories.galaxy_clustering._multitracer import assign_params

        if model not in _KAPPA_GALAXY_MODELS:
            raise ValueError(f'model must be one of {_KAPPA_GALAXY_MODELS}, got {model!r}')
        if prior_basis not in _KAPPA_GALAXY_PRIOR_BASES:
            raise ValueError(f'prior_basis must be one of {_KAPPA_GALAXY_PRIOR_BASES}, got {prior_basis!r}')
        if b3_basis not in _KAPPA_GALAXY_B3_BASES:
            raise ValueError(f'b3_basis must be one of {_KAPPA_GALAXY_B3_BASES}, got {b3_basis!r}')
        if isinstance(tracers, (tuple, list)):
            raise ValueError('KappaGalaxySpectrum has one galaxy tracer')
        params_collection = type(self).propose_params(tracers=tracers, model=model, magnification=magnification)
        if params is not None:
            params_collection = params_collection + VariableCollection(params)
        assign_params(self, params_collection, tracers)
        if basis is None:
            basis = KappaGalaxyBasis(ell=ell, model=model, magnification=magnification, **kwargs)
        elif ell is not None:  # an emulated basis ignores it: its multipoles are those it was trained on
            basis.update(ell=ell)
        self.basis = basis

    def __post_init__(self, ell=None, model='linear', magnification=True, prior_basis='physical_aap', b3_basis='lagrangian', tracers=None, params=None, basis=None, **kwargs):
        if self.basis.model != model:
            raise ValueError(f'the basis is for model {self.basis.model!r}, not {model!r}')
        if ell is not None and not np.array_equal(np.asarray(ell, dtype='f8'), self.basis.ell):
            raise ValueError('the basis is not computed at the requested multipoles')
        self.ell, self._prior_basis, self._b3_basis, self._magnification = self.basis.ell, prior_basis, b3_basis, bool(magnification)

    def __call__(self):
        basis = self.basis
        # as full_shape.py's physical bases: A = sigma8 / sigma8_fid, A_AP = 1 / (qper^2 qpar)
        A = basis.amplitude
        A_AP = basis.ap_amplitude if self._prior_basis == 'physical_aap' else 1.
        b1L = self.b1.value / (A * A_AP**0.5) - 1.
        b1E = 1. + b1L
        coefficients = [1., b1L]
        if basis.model in ('heft', 'lpt'):
            b2L = self.b2.value / (A**2 * A_AP**0.5) - 8. / 21. * b1L  # b2 Eulerian, as FOLPS' physical bases
            bsL = self.bs.value / (A**2 * A_AP**0.5)
            coefficients += [b2L, bsL]
        if basis.model == 'lpt':
            coefficients.append(_lagrangian_cubic_bias(self.b3.value, b1L, bsL, A=A, A_AP=A_AP, b3_basis=self._b3_basis))
        if len(coefficients) != len(basis.columns):
            raise ValueError(f'{len(coefficients)} bias coefficients for {len(basis.columns)} basis columns (an emulated basis of another version?)')
        values = sum(coefficient * column for coefficient, column in zip(coefficients, basis.columns))
        values = values + b1E * (self.alphax_eps.value - self.alphaa.value) * basis.counterterm
        if self._magnification:
            values = values + (5. * self.s_mu.value - 2.) * basis.magnification
        self.spectrum = _spline_ells(self.ell, basis.ell_nodes, values)
        return self.spectrum

    def tree_flatten(self):
        return [self.spectrum], {'ell': self.ell}

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.spectrum = children[0]
        obj.ell = aux['ell']
        return obj


#: Real-space CLEFT columns of the galaxy auto power (``real_space_table``), contracted with the monomials
#: :math:`(1, b_1, b_1^2, b_2, b_1 b_2, b_2^2, b_s, b_1 b_s, b_2 b_s, b_s^2, b_3, b_1 b_3)` (Lagrangian): all twelve.
LPT_GALAXY_GALAXY_COLUMNS = tuple(range(12))


class GalaxyGalaxyBasis(KappaGalaxyBasis):
    r"""
    The cosmology-dependent part of :math:`C_\ell^{gg}` (:class:`GalaxyGalaxySpectrum`): the projected galaxy--galaxy basis and
    counterterm template, the galaxy--magnification basis and template, the magnification--magnification term, and the bias
    normalizations, as :class:`KappaGalaxyBasis` for :math:`C_\ell^{\kappa g}` (same arguments, ``model='lpt'`` only), following
    the DESI Y3 C3-CMBx likelihood's spectroscopic :math:`C_\ell^{gg}`: Limber, real space (no RSD), the galaxy power at ``zeff``.

    Attributes set by ``__call__``
    ------------------------------
    columns : array (12, nnodes)
        Projected (kernel :math:`W_g^2`) real-space galaxy auto basis, the CLEFT columns :data:`LPT_GALAXY_GALAXY_COLUMNS` on :math:`P_{cb}`.
    counterterm : array (nnodes,)
        :math:`T^{gg}`: :math:`-k^2 P_\mathrm{Zel} / 2` projected as the basis.
    magnification_columns : array (5, nnodes)
        Projected galaxy--magnification basis (kernel :math:`2 W_g g_\mu`, one lensing leg; both orderings), the matter--galaxy columns of
        :class:`KappaGalaxyBasis` (folded :math:`1/2`), contracted with :math:`(1, b_1^L, b_2^L, b_s^L, b_3^L)` and multiplied by :math:`5 s_\mu - 2`.
    magnification_counterterm : array (nnodes,)
        :math:`T^{g\mu}`: the matter--galaxy counterterm template projected as ``magnification_columns``.
    magnification : array (nnodes,)
        Magnification--magnification term (kernel :math:`g_\mu^2`, two lensing legs, non-linear :math:`P_{\Phi + \Psi}`), multiplied by
        :math:`(5 s_\mu - 2)^2`; all magnification terms zero without magnification.
    amplitude, ap_amplitude : float
        As :class:`KappaGalaxyBasis`.
    """

    _magnification_kind = 'magnification'

    def __post_init__(self, *args, **kwargs):
        super().__post_init__(*args, **kwargs)
        if self.model != 'lpt':
            raise ValueError(f"GalaxyGalaxyBasis has model 'lpt' only, got {self.model!r}")

    def __call__(self):
        cosmo = self.cosmo
        chi_lookup = cosmo.get('background.comoving_radial_distance', z=self._z_lookup)
        log_efunc = jnp.log(cosmo.get('background.efunc', z=self._z_lookup))
        curvature = limber.curvature(cosmo.get('params.Omega_k'))

        self.amplitude = cosmo.get('fourier.sigma8_z', of='delta_cb', z=self._zeff) / self._sigma8_fid
        qpar = self._efunc_fid / cosmo.get('background.efunc', z=self._zeff)
        qper = cosmo.get('background.comoving_transverse_distance', z=self._zeff) / self._dm_fid
        self.ap_amplitude = 1. / (qper**2 * qpar)

        # galaxy x galaxy, over the source distribution; no lensing leg
        chi, weights, z, f_k = self._grid(self._z_source, chi_lookup, curvature)
        galaxy = self._galaxy_kernel(z, log_efunc)
        k = limber.limber_wavenumbers(self.ell_nodes, f_k)

        # the LPT galaxy auto basis (LPT_GALAXY_GALAXY_COLUMNS, on P_cb) and counterterm template (-k^2 P_Zel / 2), at zeff
        real_space, k_table = self.real_space.table, np.asarray(self.real_space.k)  # (nk, 13): the 12 bias columns, then the Zel'dovich spectrum
        spectra = jnp.stack([real_space[:, column] for column in LPT_GALAXY_GALAXY_COLUMNS] + [real_space[:, 12]])
        spectra, k_max = _finite_lpt_table(k_table, spectra)
        factors = jnp.broadcast_to((weights * galaxy**2 / f_k**2)[:, None], k.shape)
        columns, self.counterterm = _project_lpt_table(k, k_table, k_max, spectra, factors)
        self.columns = jnp.stack(columns)

        self.magnification_columns = jnp.zeros((len(LPT_MATTER_GALAXY_COLUMNS),) + self.counterterm.shape)
        self.magnification_counterterm = jnp.zeros_like(self.counterterm)
        self.magnification = jnp.zeros_like(self.counterterm)
        if self._magnification:
            chi_source_bounds = jnp.interp(jnp.log1p(jnp.asarray(self._z_source)), jnp.log1p(self._z_lookup), chi_lookup)

            def magnification_kernel(chi):
                lower = jnp.minimum(jnp.maximum(chi, chi_source_bounds[0]), chi_source_bounds[1])
                source_chi, source_weights = limber.nodes_and_weights(lower, chi_source_bounds[1], order=self._order)
                source_kernel = self._galaxy_kernel(limber.redshift_at_distance(source_chi, self._z_lookup, chi_lookup), log_efunc)
                efficiency = limber.magnification_efficiency(chi, source_chi, source_weights, source_kernel, curvature)
                return limber.magnification_kernel(chi, efficiency, curvature)

            # galaxy x magnification, on the galaxies' grid (W_g vanishes outside it), both orderings; one lensing leg
            lensing_leg = self._weyl_lensing_leg(cosmo, k, z)

            factors = (weights * 2. * galaxy * magnification_kernel(chi) / f_k**2)[:, None] * lensing_leg
            columns, self.magnification_counterterm = self._lpt_matter_galaxy(cosmo, k, factors)
            self.magnification_columns = jnp.stack([columns[0]] + [0.5 * column for column in columns[1:]])

            # magnification x magnification (MagnificationSpectrum, kind 'magnification')
            self.magnification = self.magnification_spectrum.value
        return self

    def tree_flatten(self):
        children = [self.columns, self.counterterm, self.magnification_columns, self.magnification_counterterm, self.magnification,
                    self.amplitude, self.ap_amplitude]
        return children, {'ell': self.ell, 'ell_nodes': self.ell_nodes, 'model': self.model}

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        (obj.columns, obj.counterterm, obj.magnification_columns, obj.magnification_counterterm, obj.magnification,
         obj.amplitude, obj.ap_amplitude) = children
        obj.ell, obj.ell_nodes, obj.model = aux['ell'], aux['ell_nodes'], aux['model']
        return obj


class GalaxyGalaxySpectrum(Calculator):
    r"""
    Galaxy auto angular spectrum :math:`C_\ell^{gg}` in the Limber approximation, as the DESI Y3 C3-CMBx likelihood's spectroscopic one:

    .. math::

        C_\ell^{gg} = \sum_j m_j(b)\, C_{\ell, j}^{gg} + q_\mu \sum_j c_j(b)\, C_{\ell, j}^{g\mu} + q_\mu^2 C_\ell^{\mu\mu}
        + \alpha_a \left(-2 (b_1^E)^2 T_\ell^{gg} - b_1^E q_\mu T_\ell^{g\mu}\right) + \epsilon\, b_1^E q_\mu T_\ell^{g\mu},

    with :math:`m_j` the CLEFT auto monomials :math:`(1, b_1^L, (b_1^L)^2, b_2^L, b_1^L b_2^L, (b_2^L)^2, b_s^L, b_1^L b_s^L, b_2^L b_s^L, (b_s^L)^2, b_3^L,
    b_1^L b_3^L)`, :math:`c_j = (1, b_1^L, b_2^L, b_s^L, b_3^L)`, :math:`q_\mu = 5 s_\mu - 2`, the terms those of a :class:`GalaxyGalaxyBasis` (attribute
    ``basis``, which an emulator can replace). No shot noise: the data are shot-noise subtracted, a residual being an observed-space
    template of the observable. The biases, magnification slope and counterterms are :class:`KappaGalaxySpectrum`'s (same names and
    bases, ``model='lpt'``: :math:`b_2` Eulerian), so that a tracer's :math:`C_\ell^{gg}`, :math:`C_\ell^{\kappa g}` and :math:`P_\ell` share
    them.

    Parameters are those of :class:`KappaGalaxySpectrum` (``model='lpt'`` only), the basis a :class:`GalaxyGalaxyBasis`, whose ``z, nz``
    are the galaxies' own redshift distribution (the packages' ``dndz``).
    """
    def snap_flatten(self):
        # As KappaGalaxySpectrum's: the bins of a pipeline run as one vmapped call in traced graphs (see `Calculator.snap_flatten`).
        return (), (self.ell, self._prior_basis, self._b3_basis, self._magnification)

    @classmethod
    def propose_params(cls, tracers=None, model='lpt', magnification=True):
        return KappaGalaxySpectrum.propose_params(tracers=tracers, model=model, magnification=magnification)

    def __init__(self, ell=None, model='lpt', magnification=True, prior_basis='physical_aap', b3_basis='lagrangian', tracers=None, params=None, basis=None, **kwargs):
        from desilike.parameter import VariableCollection
        from desilike.theories.galaxy_clustering._multitracer import assign_params

        if model != 'lpt':
            raise ValueError(f"GalaxyGalaxySpectrum has model 'lpt' only, got {model!r}")
        if prior_basis not in _KAPPA_GALAXY_PRIOR_BASES:
            raise ValueError(f'prior_basis must be one of {_KAPPA_GALAXY_PRIOR_BASES}, got {prior_basis!r}')
        if b3_basis not in _KAPPA_GALAXY_B3_BASES:
            raise ValueError(f'b3_basis must be one of {_KAPPA_GALAXY_B3_BASES}, got {b3_basis!r}')
        if isinstance(tracers, (tuple, list)):
            raise ValueError('GalaxyGalaxySpectrum has one galaxy tracer')
        params_collection = type(self).propose_params(tracers=tracers, model=model, magnification=magnification)
        if params is not None:
            params_collection = params_collection + VariableCollection(params)
        assign_params(self, params_collection, tracers)
        if basis is None:
            basis = GalaxyGalaxyBasis(ell=ell, model=model, magnification=magnification, **kwargs)
        elif ell is not None:
            basis.update(ell=ell)
        self.basis = basis

    def __post_init__(self, ell=None, model='lpt', magnification=True, prior_basis='physical_aap', b3_basis='lagrangian', tracers=None, params=None, basis=None, **kwargs):
        if self.basis.model != model:
            raise ValueError(f'the basis is for model {self.basis.model!r}, not {model!r}')
        if ell is not None and not np.array_equal(np.asarray(ell, dtype='f8'), self.basis.ell):
            raise ValueError('the basis is not computed at the requested multipoles')
        self.ell, self._prior_basis, self._b3_basis, self._magnification = self.basis.ell, prior_basis, b3_basis, bool(magnification)

    def __call__(self):
        basis = self.basis
        # as full_shape.py's physical bases: A = sigma8 / sigma8_fid, A_AP = 1 / (qper^2 qpar); Lagrangian biases contracted
        A = basis.amplitude
        A_AP = basis.ap_amplitude if self._prior_basis == 'physical_aap' else 1.
        b1L = self.b1.value / (A * A_AP**0.5) - 1.
        b2L = self.b2.value / (A**2 * A_AP**0.5) - 8. / 21. * b1L  # b2 Eulerian, as FOLPS' physical bases
        bsL = self.bs.value / (A**2 * A_AP**0.5)
        b3L = _lagrangian_cubic_bias(self.b3.value, b1L, bsL, A=A, A_AP=A_AP, b3_basis=self._b3_basis)
        b1E = 1. + b1L
        monomials = [1., b1L, b1L**2, b2L, b1L * b2L, b2L**2, bsL, b1L * bsL, b2L * bsL, bsL**2, b3L, b1L * b3L]
        if len(monomials) != len(basis.columns) or (self._magnification and len(basis.magnification_columns) != 5):
            raise ValueError(f'{len(monomials)} bias monomials for {len(basis.columns)} basis columns (an emulated basis of another version?)')
        values = sum(monomial * column for monomial, column in zip(monomials, basis.columns))
        values = values - 2. * b1E**2 * self.alphaa.value * basis.counterterm
        if self._magnification:
            q_mu = 5. * self.s_mu.value - 2.
            values = values + q_mu * sum(coefficient * column for coefficient, column in zip([1., b1L, b2L, bsL, b3L], basis.magnification_columns))
            values = values + q_mu**2 * basis.magnification
            values = values + b1E * q_mu * (self.alphax_eps.value - self.alphaa.value) * basis.magnification_counterterm
        self.spectrum = _spline_ells(self.ell, basis.ell_nodes, values)
        return self.spectrum

    def tree_flatten(self):
        return [self.spectrum], {'ell': self.ell}

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.spectrum = children[0]
        obj.ell = aux['ell']
        return obj


#: Polarization legs of each primary-CMB spectrum, in (TT, EE, BB, TE) order: the power of the map's polarization efficiency its
#: map-level spectrum is divided by (C3 ``POLARIZATION_LEGS``).
PRIMARY_CMB_POLARIZATION_LEGS = (0, 2, 2, 1)


class LensingResponseCorrectedSpectrum(Calculator):
    r"""
    A CMB-lensing spectrum (:math:`C_\ell^{\kappa g}` or :math:`C_L^{\kappa\kappa}`) corrected for the lensing reconstruction's response to
    the primary CMB, and for an auto-spectrum its :math:`N^{(1)}` bias, as the DESI Y3 C3-CMBx likelihood's ``lensing_response``
    (``docs/implementation/lensing``):

    .. math::

        C_L = (1 + \delta_L)^{n_\mathrm{legs}}\, C_L^\mathrm{raw} + \Delta N^{(1)}_L
        + \sum_{L'} D_{L L'} \left(C_{L'}^{\kappa\kappa} - C_{L'}^{\kappa\kappa, \mathrm{fid}}\right),

    with :math:`\delta_L` the one-leg fractional response and :math:`\Delta N^{(1)}_L` the primary-CMB shift of :math:`N^{(1)}`, both
    linear in the departure of the primary CMB from the reconstruction fiducial, and :math:`D` the derivative of :math:`N^{(1)}` with
    respect to the lensing spectrum, evaluated at the current :math:`C^{\kappa\kappa}` (``lensing``).

    ``mode='marginalized'`` (C3's ``samplers.cobaya.cmb_marginalized_lensing``): the primary CMB is the mean inferred one plus
    fluctuations as linear columns,

    .. math::

        C_L = f_L\, C_L^\mathrm{raw} + \Delta \bar N^{(1)}_L + \sum_{L'} D_{L L'} \left(C_{L'}^{\kappa\kappa} - C_{L'}^{\kappa\kappa, \mathrm{fid}}\right)
        + \sum_m \left(g_L\, C_L^\mathrm{raw} F_{L m} + A_{L m}\right) z_m,

    with :math:`f_L = (1 + \bar\delta_L)^{n_\mathrm{legs}}` the response at the mean, :math:`\Delta \bar N^{(1)}_L` the :math:`N^{(1)}`
    shift there, :math:`g_L = (1 + \bar\delta_L)^{n_\mathrm{legs} - 1}`, :math:`F = n_\mathrm{legs} M L`, :math:`A = D^\mathrm{CMB} L`, with
    :math:`M`, :math:`D^\mathrm{CMB}` the response and :math:`N^{(1)}` derivatives projected onto the primary-CMB modes and :math:`L` the
    Cholesky factor of their prior covariance -- in whitened amplitudes :math:`z \sim \mathcal{N}(0, 1)`, a vector parameter (``modes``)
    analytically marginalized, which every corrected spectrum of the analysis shares (C3's correlated prior :math:`\mathcal{N}(0, S)`,
    :math:`S = L L^T`).

    ``mode='sampled'`` (C3's ``samplers.cobaya.lensing_corrections``): the primary CMB is the cosmology's lensed :math:`C_\ell`,
    at the map level,

    .. math::

        \delta_L = \sum_X s_X \sum_\ell M^X_{L\ell} C^X_\ell - o_L, \qquad
        \Delta N^{(1)}_L = \sum_X s_X \sum_\ell D^X_{L\ell} C^X_\ell - o^{N1}_L, \qquad
        s = \left(\frac{1}{A^2}, \frac{1}{A^2 P^2}, \frac{1}{A^2 P^2}, \frac{1}{A^2 P}\right),

    in (TT, EE, BB, TE) order, :math:`M`, :math:`D` the response and :math:`N^{(1)}` derivatives with respect to the dimensionless
    :math:`C_\ell`, :math:`o_L`, :math:`o^{N1}_L` their contractions with the reconstruction fiducial, :math:`A` the map's absolute
    calibration and :math:`P` its polarization efficiency (``calibration``, ``polarization_efficiency``; 1 when None).

    The arrays are computed once by the caller, from the response (and for the marginalized mode, mode-prior) assets; rows outside the
    window's support are zero.

    Parameters
    ----------
    theory : Calculator
        The uncorrected spectrum, attribute ``spectrum`` on the observable's theory multipoles (already set: ``ell`` is not forwarded).
    mode : str, default='marginalized'
        'marginalized' or 'sampled'.
    factor, column_factor : array (nell,)
        Marginalized: :math:`f_L` and :math:`g_L`.
    fractional : array (nell, nmodes)
        Marginalized: :math:`F`.
    offset : array (nell,), default=None
        Marginalized: :math:`\Delta \bar N^{(1)}_L`.
    additive : array (nell, nmodes), default=None
        Marginalized: :math:`A`.
    cosmo : PrimordialCosmology
        Sampled: the cosmology serving ``'harmonic.lensed_cl'`` (dimensionless, from multipole zero); its ``'bb'`` read only if a BB
        derivative block is non-zero (zero them, C3's ``primary_bb='none'``, for a cosmology serving no BB).
    legs : int
        Sampled: :math:`n_\mathrm{legs}`, 1 for :math:`C_\ell^{\kappa g}`, 2 for :math:`C_L^{\kappa\kappa}`.
    response_derivatives : array (4, nell, nprimary)
        Sampled: :math:`M`, on the primary-CMB multipoles ``primary_ells``.
    primary_ells : array (nprimary,)
        Sampled: integer multipoles of the last axis of ``response_derivatives``.
    response_offset : array (nell,)
        Sampled: :math:`o_L`.
    n1_primary_derivatives : array (4, nell, nn1), default=None
        Sampled: :math:`D`, on ``n1_primary_ells``.
    n1_primary_ells : array (nn1,), default=None
        Sampled: integer multipoles of the last axis of ``n1_primary_derivatives``.
    n1_primary_offset : array (nell,), default=None
        Sampled: :math:`o^{N1}_L`.
    calibration, polarization_efficiency : Parameter, float, default=None
        Sampled: the map's :math:`A`, :math:`P` -- the same Parameter for every spectrum of one experiment's maps, and for any
        primary-CMB likelihood of that experiment. None for 1.
    lensing : Calculator, default=None
        :math:`C_{L'}^{\kappa\kappa}` (attribute ``spectrum``) on the multipoles the :math:`N^{(1)}` derivative weights.
    n1_lensing : array (nell, nL'), default=None
        :math:`D_{LL'}`.
    n1_lensing_fiducial : array (nL',), default=None
        :math:`C_{L'}^{\kappa\kappa, \mathrm{fid}}`, the reconstruction fiducial.
    modes : str, default='primary_cmb_modes'
        Marginalized: name of the whitened amplitudes.
    ell : array, default=None
        Ignored (the observable's call to ``update(ell=...)``): the multipoles are the wrapped theory's.

    Attributes set by ``__call__``
    ------------------------------
    spectrum : array (nell,)
        The corrected spectrum.
    """

    def __init__(self, theory=None, mode='marginalized', factor=None, column_factor=None, fractional=None, offset=None, additive=None, cosmo=None,
                 legs=None, response_derivatives=None, primary_ells=None, response_offset=None, n1_primary_derivatives=None,
                 n1_primary_ells=None, n1_primary_offset=None, calibration=None, polarization_efficiency=None, lensing=None, n1_lensing=None,
                 n1_lensing_fiducial=None, modes='primary_cmb_modes', ell=None):
        from desilike.parameter import Parameter

        if mode not in ('marginalized', 'sampled'):
            raise ValueError(f"mode must be 'marginalized' or 'sampled', got {mode!r}")
        self.theory = theory
        if lensing is not None:
            self.lensing = lensing
        if mode == 'marginalized':
            self.modes = Parameter(modes, value=np.zeros(np.shape(fractional)[1]), derived='marg', prior=dict(dist='norm', loc=0., scale=1.),
                                   latex=r'z_\mathrm{CMB}')
        else:
            if cosmo is None:
                raise ValueError("mode='sampled' needs the cosmology serving the primary CMB, cosmo")
            self.cosmo = cosmo
            self.calibration, self.polarization_efficiency = calibration, polarization_efficiency

    def __post_init__(self, theory=None, mode='marginalized', factor=None, column_factor=None, fractional=None, offset=None, additive=None, cosmo=None,
                      legs=None, response_derivatives=None, primary_ells=None, response_offset=None, n1_primary_derivatives=None,
                      n1_primary_ells=None, n1_primary_offset=None, calibration=None, polarization_efficiency=None, lensing=None, n1_lensing=None,
                      n1_lensing_fiducial=None, modes='primary_cmb_modes', ell=None):
        self._mode = mode
        if (lensing is None) != (n1_lensing is None) or (n1_lensing is None) != (n1_lensing_fiducial is None):
            raise ValueError('lensing, n1_lensing and n1_lensing_fiducial go together')
        self._n1_lensing = None if n1_lensing is None else np.asarray(n1_lensing, dtype='f8')
        self._n1_lensing_fiducial = None if n1_lensing_fiducial is None else np.asarray(n1_lensing_fiducial, dtype='f8')
        if mode == 'marginalized':
            self._factor, self._column_factor = np.asarray(factor, dtype='f8'), np.asarray(column_factor, dtype='f8')
            self._fractional = np.asarray(fractional, dtype='f8')
            self._offset = None if offset is None else np.asarray(offset, dtype='f8')
            self._additive = None if additive is None else np.asarray(additive, dtype='f8')
            return
        if legs not in (1, 2):
            raise ValueError(f'legs must be 1 or 2, got {legs!r}')
        if any(value is None for value in [response_derivatives, primary_ells, response_offset]):
            raise ValueError("mode='sampled' needs response_derivatives, primary_multipoles and response_offset")
        if (n1_primary_derivatives is None) != (n1_primary_ells is None) or (n1_primary_ells is None) != (n1_primary_offset is None):
            raise ValueError('n1_primary_derivatives, n1_primary_multipoles and n1_primary_offset go together')
        self._legs = int(legs)
        self._response_derivatives = np.asarray(response_derivatives, dtype='f8')
        self._primary_ells = np.asarray(primary_ells, dtype='i8')
        self._response_offset = np.asarray(response_offset, dtype='f8')
        self._n1_primary_derivatives = None if n1_primary_derivatives is None else np.asarray(n1_primary_derivatives, dtype='f8')
        self._n1_primary_ells = None if n1_primary_ells is None else np.asarray(n1_primary_ells, dtype='i8')
        self._n1_primary_offset = None if n1_primary_offset is None else np.asarray(n1_primary_offset, dtype='f8')
        for derivatives, ells, name in [(self._response_derivatives, self._primary_ells, 'response'),
                                        (self._n1_primary_derivatives, self._n1_primary_ells, 'n1_primary')]:
            if derivatives is not None and (derivatives.ndim != 3 or derivatives.shape[0] != 4 or derivatives.shape[2] != ells.size):
                raise ValueError(f'{name}_derivatives must be (4, nell, {ells.size}), got {derivatives.shape}')
        self._ellmax = int(max(ells.max() for ells in [self._primary_ells, self._n1_primary_ells] if ells is not None))
        # BB read only when a block weights it: a cosmology without BB (e.g. an emulated Cl set with no BB network) serves no 'bb'
        self._uses_bb = any(np.any(derivatives[2] != 0.) for derivatives in [self._response_derivatives, self._n1_primary_derivatives]
                            if derivatives is not None)

    def snap_flatten(self):
        """Return the arrays of the correction, ``None`` where not given (children), and the mode, with in mode 'sampled' the legs, what
        selects the primary CMB spectra, and the calibration and polarization efficiency given as numbers rather than parameters (aux): the
        corrected spectra of a pipeline run as one vmapped call in traced graphs (see :meth:`Calculator.snap_flatten`)."""
        children = (self._n1_lensing, self._n1_lensing_fiducial)
        if self._mode == 'marginalized':
            return children + (self._factor, self._column_factor, self._fractional, self._offset, self._additive), (self._mode,)
        children += (self._response_derivatives, self._response_offset, self._n1_primary_derivatives, self._n1_primary_offset)
        fixed = tuple(None if isinstance(value, Variable) else value for value in (self.calibration, self.polarization_efficiency))
        return children, (self._mode, self._legs, self._primary_ells, self._n1_primary_ells, self._ellmax, self._uses_bb, fixed)

    def snap_unflatten(self, children):
        self._n1_lensing, self._n1_lensing_fiducial = children[:2]
        if self._mode == 'marginalized':
            self._factor, self._column_factor, self._fractional, self._offset, self._additive = children[2:]
        else:
            self._response_derivatives, self._response_offset, self._n1_primary_derivatives, self._n1_primary_offset = children[2:]

    def __call__(self):
        raw = jnp.ravel(self.theory.spectrum)
        if self._mode == 'marginalized':
            spectrum = self._factor * raw
            if self._offset is not None:
                spectrum = spectrum + self._offset
            # ((c raw)[:, None] * F) @ m written as c raw (F @ m): the same sum, but the analytic marginalization linearizes this node over
            # every solved parameter (168 tangents with the 144 modes), and the left form built an (nell, nmodes) matrix per tangent
            modes = jnp.ravel(self.modes.value)
            spectrum = spectrum + self._column_factor * raw * (self._fractional @ modes)
            if self._additive is not None:
                spectrum = spectrum + self._additive @ modes
        else:
            cls = self.cosmo.get('harmonic.lensed_cl', ellmax=self._ellmax)
            cls = jnp.stack([cls[name] if name != 'bb' or self._uses_bb else jnp.zeros_like(cls['tt']) for name in ['tt', 'ee', 'bb', 'te']])
            calibration = 1. if self.calibration is None else getattr(self.calibration, 'value', self.calibration)
            efficiency = 1. if self.polarization_efficiency is None else getattr(self.polarization_efficiency, 'value', self.polarization_efficiency)
            weights = 1. / (calibration**2 * efficiency**jnp.array(PRIMARY_CMB_POLARIZATION_LEGS, dtype='f8'))
            delta = jnp.einsum('sLi,si->L', self._response_derivatives, weights[:, None] * cls[:, self._primary_ells]) - self._response_offset
            spectrum = (1. + delta)**self._legs * raw
            if self._n1_primary_derivatives is not None:
                spectrum = spectrum + jnp.einsum('sLi,si->L', self._n1_primary_derivatives, weights[:, None] * cls[:, self._n1_primary_ells]) - self._n1_primary_offset
        if self._n1_lensing is not None:
            spectrum = spectrum + self._n1_lensing @ (jnp.ravel(self.lensing.spectrum) - self._n1_lensing_fiducial)
        self.spectrum = spectrum
        return self.spectrum

    def tree_flatten(self):
        return [self.spectrum], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.spectrum, = children
        return obj


# ── emulation ────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
# SpectraBasisEmulator, which KappaKappaSpectrum, MagnificationSpectrum, KappaGalaxyBasis and GalaxyGalaxyBasis declare
# (get_emulator_cls), and the functions of the smooth cosmology (a cosmoprimo cosmology with the Eisenstein & Hu no-wiggle transfer)
# its basis map and preconditioner are computed with


# The linear power spectrum of baryons + CDM [(Mpc/h)^3] the preconditioners read is the Eisenstein & Hu no-wiggle spectrum at
# GROWTH_ANCHOR_Z (:func:`_growth_anchor_power`), grown from there with cosmoprimo's ODE growth of cb (:func:`_growth_ratio`, with massive
# neutrinos and w0wa dark energy in the background, where the engine's approximation is off in w0waCDM), and as 1 / (1 + z) beyond. The
# ODE's own normalization (D = a at z = 500, where radiation is still ~15% of matter) put sigma8 ~6% below the engine's, and the ODE is
# not solved beyond z = 500.

#: Redshift where the growth of the linear power spectrum meets the Eisenstein & Hu engine's (matter domination)
GROWTH_ANCHOR_Z = 100.


def _growth_ratio(cosmo, z):
    """The growth of the linear power spectrum at redshifts ``z`` relative to that at :data:`GROWTH_ANCHOR_Z`, shape (nz,)."""
    from cosmoprimo.cosmology import DefaultBackground
    z = jnp.atleast_1d(z)
    # the growth is unnormalized (znorm=0.), at z and at the anchor at once, in one evaluation of the ODE's spline
    growth = DefaultBackground(cosmo).growth_factor(jnp.append(jnp.minimum(z, GROWTH_ANCHOR_Z), GROWTH_ANCHOR_Z), mass='cb', znorm=0.)
    return growth[:-1] / growth[-1] * jnp.minimum(1., (1. + GROWTH_ANCHOR_Z) / (1. + z))


def _growth_anchor_power(cosmo, k):
    """The Eisenstein & Hu no-wiggle power spectrum [(Mpc/h)^3] of ``cosmo`` at :data:`GROWTH_ANCHOR_Z` and wavenumbers ``k`` [h/Mpc],
    shape (nk,)."""
    # the interpolator's only redshift is the anchor, so that its numpy-or-jax probe evaluates the same growth as the call
    z = np.array([GROWTH_ANCHOR_Z])
    return cosmo.get_fourier().pk_interpolator(of='delta_m', z=z)(k, z=z)[:, 0]


#: Wavenumbers [h/Mpc] of the sigma8 integral of :func:`_lensing_amplitude`
AMPLITUDE_K = np.geomspace(1e-4, 50., 512)


def _lensing_amplitude(cosmo, linear_power=None):
    r""":math:`\log(\sigma_8 \Omega_m^{1/4})` of ``cosmo``, :math:`\sigma_8` of baryons + CDM today (the linear power spectrum; ``linear_power``
    when given, computed already on :data:`AMPLITUDE_K`)."""
    k = AMPLITUDE_K  # h/Mpc
    if linear_power is None:
        linear_power = _growth_ratio(cosmo, 0.)[0] ** 2 * _growth_anchor_power(cosmo, k)
    x = 8. * k
    window = 3. * (np.sin(x) - x * np.cos(x)) / x ** 3
    sigma8 = jnp.sqrt(jnp.trapezoid(linear_power * k ** 3 / (2. * np.pi ** 2) * window ** 2, np.log(k)))
    return jnp.log(sigma8) + 0.25 * jnp.log(cosmo['Omega_m'])


def _comoving_distances(cosmo, z):
    """The comoving distances [Mpc] of ``cosmo`` to the last scattering surface (Hu & Sugiyama's z_*) and to ``z``."""
    redshifts = jnp.stack([cosmo.get_thermodynamics().z_star, jnp.asarray(z, dtype='f8')])
    return cosmo.get_background().comoving_radial_distance(redshifts) / cosmo['h']


#: Wavenumbers [h/Mpc] of the HMcode boost of :func:`limber_preconditioner`, interpolated from there
PRECONDITIONER_BOOST_K = np.geomspace(1e-4, 30., 128)
#: Redshifts of the HMcode boost of :func:`limber_preconditioner`, interpolated from there, per grid: to 6 for C_L^kk ('kk'), 3 for the
#: magnification kernels ('magnification'); the grid of a kind is 'kk' for C_L^kk, 'magnification' else
PRECONDITIONER_BOOST_REDSHIFTS = {'kk': np.linspace(1e-3, 6., 12), 'magnification': np.linspace(1e-3, 3., 12)}


def _preconditioner_log_boost(cosmo, fiducial, z, linear=None):
    r"""The log of cosmoprimo's HMcode2020 boost (its integration grids reduced) of the linear power of ``cosmo`` (the growth ratio squared times the anchor power;
    ``linear`` when given, computed already on :data:`PRECONDITIONER_BOOST_K` x ``z``) at redshifts ``z`` (numpy), shape (nz, nk) on
    :data:`PRECONDITIONER_BOOST_K`. HMcode reads the neutrino mass and CMB temperature of ``fiducial``, a cosmology of no traced parameter
    (it converts them with numpy). HMcode treats each redshift on its own: the boost on several grids is that on their concatenation."""
    from cosmoprimo.hmcode import HMcode2020

    class FastHMcode2020(HMcode2020):  # a preconditioner needs a smooth boost to ~1%, not 1e-4 (139 ms a call with the full grids)
        _log_kr = np.linspace(np.log(1e-3), np.log(200.), 401)
        _log_k_velocity = np.linspace(np.log(1e-7), np.log(1e4), 513)
        _mass = np.geomspace(1., 1e18, 64)
        _k_wiggle = np.geomspace(5e-3, 5., 128)
        _a_growth = np.concatenate([np.geomspace(1e-4, 1e-2, 50, endpoint=False), np.linspace(1e-2, 1., 250)])
        _k_table = np.geomspace(1e-3, 1e2, 256)

    k_h, h = PRECONDITIONER_BOOST_K, cosmo['h']
    if linear is None:
        linear = _growth_ratio(cosmo, z)[:, None] ** 2 * _growth_anchor_power(cosmo, k_h)[None, :]  # (Mpc/h)^3
    hmcode = FastHMcode2020({'Omega_m': cosmo['Omega_m'], 'Omega_b': cosmo['Omega_b'], 'Omega_cdm': cosmo['Omega_cdm'], 'Omega_de': 1. - cosmo['Omega_m'],
                             'h': h, 'n_s': cosmo['n_s'], 'w0_fld': cosmo['w0_fld'], 'wa_fld': cosmo['wa_fld'], 'T_cmb': fiducial['T_cmb'],
                             'm_ncdm': fiducial['m_ncdm_tot']})
    return jnp.log(hmcode(k_h, z, linear.T).T / linear)


#: Wavenumbers [1/Mpc] of the power spectrum of :func:`limber_preconditioner`
LIMBER_K = np.geomspace(1e-5, 50., 600)


def _limber_redshifts(grid):
    """The 300 redshifts of the grid ``grid``, ``(spacing, z_max)``, from 1e-3: ('log1p', 900.) for C_L^kk, ('linear', the n(z)'s maximum)
    else (see :meth:`LimberPreconditionerCosmology.register`)."""
    spacing, z_max = grid
    if spacing == 'log1p':
        return np.expm1(np.linspace(np.log1p(1e-3), np.log1p(z_max), 300))
    return np.linspace(1e-3, z_max, 300)


def _limber_cosmology(cosmo, z):
    """What :func:`limber_preconditioner` reads of ``cosmo`` on the redshifts ``z``: 'chi_star' and 'chi' the comoving distances [Mpc] to
    last scattering and to ``z``, 'efunc' H(z) / H0, 'growth_ratio' (:func:`_growth_ratio`), 'growth_anchor_power' (:func:`_growth_anchor_power`)
    on :data:`LIMBER_K` / h."""
    background, h = cosmo.get_background(), cosmo['h']
    return {'chi_star': background.comoving_radial_distance(cosmo.get_thermodynamics().z_star) / h, 'chi': background.comoving_radial_distance(z) / h,
            'efunc': background.efunc(z), 'growth_ratio': _growth_ratio(cosmo, z), 'growth_anchor_power': _growth_anchor_power(cosmo, LIMBER_K / h)}


def limber_preconditioner(kind, cosmo, fiducial, ell, z, nz_z=None, nz_values=None, nell=64, log_boost=None, cosmology=None):
    r"""The Limber C_ell of ``kind`` 'kk' (C_L^kk), 'kmu' (kappa x magnification) or 'mumu' (magnification x magnification) of the n(z)
    (``nz_z``, ``nz_values``), integrated on the redshifts ``z``, on the linear power of ``cosmo`` with
    cosmoprimo's HMcode2020 boost (:func:`_preconditioner_log_boost`, of ``fiducial``'s neutrino mass and CMB temperature, at
    :data:`PRECONDITIONER_BOOST_REDSHIFTS`); on ``ell``, computed on ``nell`` log-spaced multipoles and interpolated in log-log.
    ``log_boost`` and ``cosmology`` (:func:`_limber_cosmology` on ``z``), when given, are computed already, e.g. by a
    :class:`LimberPreconditionerCosmology` for every emulator at once. Not a model of the data but a preconditioner: it carries the
    leading dependence of the C_ell on the cosmology, so that the emulated ratio is nearly flat in it (measured on the linear one, 256
    draws of C3's box x the w0waCDM prior, held-out dchi2 of a total-degree-3 fit: C_L^kk 13.5 -> 0.78 median)."""
    # ell >= 1: a theory grid may start at ell = 0 (the windows'), where the log-spaced nodes and the log interpolation are undefined;
    # the preconditioner only needs to be finite, positive and smooth there
    ell = jnp.maximum(jnp.asarray(ell, dtype='f8'), 1.)
    nodes = jnp.geomspace(jnp.min(ell), jnp.max(ell), nell)
    h = cosmo['h']
    z = jnp.asarray(z)
    if cosmology is None:
        cosmology = _limber_cosmology(cosmo, z)
    chi_star, chi = cosmology['chi_star'], cosmology['chi']  # Mpc
    hubble = cosmology['efunc'] * 100. * h / (constants.c / 1e3)  # H(z) / c [1/Mpc]
    lensing_prefactor = 1.5 * cosmo['Omega_m'] * h ** 2 * (100. / (constants.c / 1e3)) ** 2 * (1. + z) * chi
    kgrid = LIMBER_K  # 1/Mpc
    power = cosmology['growth_ratio'][:, None] ** 2 * cosmology['growth_anchor_power'][None, :] / h ** 3  # Mpc^3, the linear power at kgrid / h
    # the HMcode boost on a coarse grid (k in h/Mpc, numpy as hmcode wants), interpolated in z and read back on kgrid [1/Mpc] at k / h
    k_h, z_coarse = PRECONDITIONER_BOOST_K, PRECONDITIONER_BOOST_REDSHIFTS['kk' if kind == 'kk' else 'magnification']
    if log_boost is None:
        log_boost = _preconditioner_log_boost(cosmo, fiducial, z_coarse)  # (nz_coarse, nk_h)
    log_boost = jax.vmap(lambda row: jnp.interp(jnp.log(kgrid / h), jnp.log(k_h), row))(log_boost)  # on kgrid, 1 outside
    power = power * jnp.exp(jax.vmap(lambda row: jnp.interp(z, jnp.asarray(z_coarse), row), in_axes=1, out_axes=1)(log_boost))
    wavenumber = (nodes[None, :] + 0.5) / chi[:, None]
    power_at = jax.vmap(lambda row, at: jnp.exp(jnp.interp(jnp.log(at), jnp.log(kgrid), jnp.log(row))))(power, wavenumber)
    kappa = lensing_prefactor * (1. - chi / chi_star)
    if kind == 'kk':
        kernel = kappa ** 2
    else:  # the magnification kernel (per chi), with the efficiency int_z dz' p(z') (1 - chi / chi(z')) of the sources behind
        density = jnp.interp(z, jnp.asarray(nz_z), jnp.asarray(nz_values), left=0., right=0.)
        behind = (z[None, :] >= z[:, None]) * (density / jnp.trapezoid(density, z))[None, :] * (1. - chi[:, None] / chi[None, :])
        magnification = lensing_prefactor * jnp.trapezoid(behind, z, axis=1)
        kernel = kappa * magnification if kind == 'kmu' else magnification ** 2
    cl = jnp.trapezoid((kernel / chi ** 2 / hubble)[:, None] * power_at, z, axis=0)
    return jnp.exp(jnp.interp(jnp.log(ell), jnp.log(nodes), jnp.log(cl)))


def _same_state(first, second):
    """Whether two states (nested dicts of arrays, numbers, strings) are equal."""
    if isinstance(first, dict) or isinstance(second, dict):
        return (isinstance(first, dict) and isinstance(second, dict) and set(first) == set(second)
                and all(_same_state(first[key], second[key]) for key in first))
    return np.array_equal(np.asarray(first), np.asarray(second))


class LimberPreconditionerCosmology(Calculator):
    r"""
    What the :class:`SpectraBasisEmulator`\ s of a pipeline compute from the cosmology alone at each prediction, computed once for all of
    them: the 'lensing' basis's amplitude (:func:`_lensing_amplitude`) and distances (:func:`_comoving_distances`), and what
    :func:`limber_preconditioner` reads of the cosmology, its HMcode boost (one per boost redshift grid) and :func:`_limber_cosmology` (one
    per Limber redshift grid), on the emulators' smooth cosmology. Every emulator computed them on its own, the larger part of its prediction
    (measured, 14.0 of 15.2 ms for a magnification spectrum, batch of 16, the boost; then 3.05 of 3.1 ms, the growth, distances and Eisenstein
    & Hu power) and of its tracing. The growth ODE, the distances and the Eisenstein & Hu power are evaluated once, on the concatenation of
    every grid (cosmoprimo interpolates them from fixed internal grids), and HMcode once, on the concatenation of the boost grids.

    Give the one instance to every emulator at deployment, ``to_calculator(preconditioner=...)``: it registers each (they must share their
    cosmological parameters and smooth cosmology), and their deployed calculators depend on it and read it. The same functions on the same
    grids: the predictions are unchanged.

    Parameters
    ----------
    cosmo_params : dict, default=None
        The cosmological parameters (pipeline name: :class:`~desilike.parameter.Parameter`) the emulators are evaluated at.
    basenames : dict, default=None
        Their basenames (pipeline name: basename), the names the smooth cosmology takes.
    anchors : dict, default=None
        The emulators' smooth cosmology: 'fiducial', its state, and 'defaults', its parameter values (by basename) where not in
        ``cosmo_params``.
    z_bases : tuple, default=()
        Redshifts of the 'lensing' basis's second distance.
    boost_grids : tuple, default=()
        Redshift grids of the HMcode boost, 'kk' and / or 'magnification' (:data:`PRECONDITIONER_BOOST_REDSHIFTS`).
    limber_grids : tuple, default=()
        Redshift grids the Limber integrals are computed on (:func:`_limber_redshifts`).

    Attributes set by ``__call__``
    ------------------------------
    amplitude : array ()
        The 'lensing' basis's amplitude.
    distances : list of arrays (2,)
        The distances [Mpc] to last scattering and to each of ``z_bases``.
    log_boosts : list of arrays (nz, nk)
        The log of the HMcode boost on each of ``boost_grids``.
    limber : list of dicts
        :func:`_limber_cosmology` on each of ``limber_grids``: 'chi', 'efunc' and 'growth_ratio', arrays (300,).
    chi_star : array ()
        The distance [Mpc] to last scattering.
    limber_growth_anchor_power : array (nk,)
        The Eisenstein & Hu power at :data:`GROWTH_ANCHOR_Z` [(Mpc/h)^3] on :data:`LIMBER_K` / h.
    """

    def __init__(self, cosmo_params=None, basenames=None, anchors=None, z_bases=(), boost_grids=(), limber_grids=()):
        self.cosmo_params = dict(cosmo_params or {})

    def __post_init__(self, cosmo_params=None, basenames=None, anchors=None, z_bases=(), boost_grids=(), limber_grids=()):
        from cosmoprimo import Cosmology
        if anchors is None:
            raise ValueError('register an emulator first (SpectraBasisEmulator.to_calculator(preconditioner=...))')
        self._smooth_fiducial = Cosmology.from_state(anchors['fiducial'])
        self._defaults, self._basenames = dict(anchors['defaults']), dict(basenames)
        self._z_bases, self._boost_grids = tuple(float(z_basis) for z_basis in z_bases), tuple(boost_grids)
        self._limber_grids = tuple((spacing, float(z_max)) for spacing, z_max in limber_grids)

    def register(self, emulator, cosmo_params):
        """Add ``emulator`` (a :class:`SpectraBasisEmulator`, deployed on ``cosmo_params``: pipeline name: Parameter) to the emulators this
        object computes for: :meth:`update` with what it needs."""
        kwargs = dict(self._init[1])
        anchors = {'fiducial': emulator._anchors['fiducial'], 'defaults': dict(emulator._anchors['defaults'])}
        basenames = {name: emulator._basenames.get(name, name) for name in cosmo_params}
        if kwargs.get('anchors') is not None:
            if kwargs['basenames'] != basenames or not _same_state(kwargs['anchors'], anchors):
                raise ValueError('a LimberPreconditionerCosmology is shared by emulators of the same cosmological parameters and smooth cosmology; '
                                 f'got {basenames} against {kwargs["basenames"]}, or another smooth cosmology')
            cosmo_params = kwargs['cosmo_params']  # the first emulator's Parameter objects
        z_bases = set(kwargs.get('z_bases', ())) | ({emulator.z_basis} if emulator.basis == 'lensing' else set())
        boost_grids, limber_grids = set(kwargs.get('boost_grids', ())), set(kwargs.get('limber_grids', ()))
        if emulator.precondition_kind is not None:
            boost_grids.add('kk' if emulator.precondition_kind == 'kk' else 'magnification')
            # the Limber redshift grid, a key of `_limber_redshifts`: ('log1p', 900.) for C_L^kk, ('linear', the n(z)'s maximum) else; the
            # lensing kernel to near last scattering, uniform in log(1 + z): cut at z = 6 it missed the lenses beyond, a large share where dark
            # energy suppresses the late growth (w0 > 0: preconditioner / exact C_L^kk off by up to a factor 3.6, correlated with w0)
            limber_grids.add(('log1p', 900.) if emulator.precondition_kind == 'kk' else ('linear', float(np.max(emulator.nz_z))))
        self.update(cosmo_params=cosmo_params, basenames=basenames, anchors=anchors, z_bases=tuple(sorted(z_bases)),
                    boost_grids=tuple(sorted(boost_grids)), limber_grids=tuple(sorted(limber_grids)))

    def centre_values(self, emulator, params):
        """What :meth:`shared_values` gives ``emulator`` at ``params`` (pipeline name: value, concrete), computed for it alone: for the
        prediction at the centre that deploying an emulator makes. Each piece (amplitude, distances, boost and Limber cosmology of a grid)
        is jitted on its own and cached by grid and parameter values, so the emulators of a pipeline compute and compile each once rather
        than one HMcode and growth each (measured, 135 s of the deployment of the xcmblens LCDM emulators)."""
        user = emulator._rename(params)
        emulator._cosmo({})  # the smooth fiducial and anchors, set on first use
        names = [name for name in emulator._anchors['defaults'] if name in user]
        values = {name: jnp.asarray(user[name], dtype='f8') for name in names}
        point = tuple((name, float(user[name])) for name in names)
        cache = self.__dict__.setdefault('_centre_cache', {})

        def piece(key, function):
            if (key, point) not in cache:
                cache[key, point] = jax.jit(lambda values: function(emulator._cosmo(values)))(values)
            return cache[key, point]

        shared = {'distances': {}, 'log_boosts': {}, 'limber': {}}
        if emulator.basis == 'lensing':
            shared['amplitude'] = piece('amplitude', _lensing_amplitude)
            shared['distances'][emulator.z_basis] = piece(('distances', emulator.z_basis), lambda cosmo: _comoving_distances(cosmo, emulator.z_basis))
        if emulator.precondition_kind is not None:
            boost_grid = 'kk' if emulator.precondition_kind == 'kk' else 'magnification'
            shared['log_boosts'][boost_grid] = piece(('log_boost', boost_grid), lambda cosmo: _preconditioner_log_boost(
                cosmo, emulator._smooth_fiducial, PRECONDITIONER_BOOST_REDSHIFTS[boost_grid]))
            # the Limber redshift grid, as in `register`
            limber_grid = ('log1p', 900.) if emulator.precondition_kind == 'kk' else ('linear', float(np.max(emulator.nz_z)))
            shared['limber'][limber_grid] = piece(('limber', limber_grid), lambda cosmo: _limber_cosmology(cosmo, jnp.asarray(_limber_redshifts(limber_grid))))
        return shared

    def shared_values(self):
        """What :meth:`SpectraBasisEmulator._to_training` and :meth:`SpectraBasisEmulator._limber_preconditioner` take as ``shared``."""
        limber = {grid: {**values, 'chi_star': self.chi_star, 'growth_anchor_power': self.limber_growth_anchor_power}
                  for grid, values in zip(self._limber_grids, self.limber)}
        return {'amplitude': self.amplitude, 'distances': dict(zip(self._z_bases, self.distances)),
                'log_boosts': dict(zip(self._boost_grids, self.log_boosts)), 'limber': limber}

    def __call__(self):
        # the emulators' smooth cosmology (SpectraBasisEmulator._cosmo) at the parameters they are evaluated at
        user = {self._basenames[name]: param.value for name, param in self.cosmo_params.items()}
        cosmo = self._smooth_fiducial.clone(**{name: user.get(name, value) for name, value in self._defaults.items()})
        background, h = cosmo.get_background(), cosmo['h']
        boost_redshifts = [PRECONDITIONER_BOOST_REDSHIFTS[grid] for grid in self._boost_grids]
        limber_redshifts = [_limber_redshifts(grid) for grid in self._limber_grids]
        # one evaluation of each function on the concatenation of every grid, split after
        boost_sizes, limber_sizes = [z.size for z in boost_redshifts], [z.size for z in limber_redshifts]
        boost_z, limber_z = np.concatenate([np.zeros(0)] + boost_redshifts), np.concatenate([np.zeros(0)] + limber_redshifts)
        growth_ratio = _growth_ratio(cosmo, np.concatenate([[0.], boost_z, limber_z]))  # today: the amplitude's
        boost_growth_ratio, limber_growth_ratio = growth_ratio[1:1 + boost_z.size], growth_ratio[1 + boost_z.size:]
        anchor_power = _growth_anchor_power(cosmo, jnp.concatenate([AMPLITUDE_K, PRECONDITIONER_BOOST_K, LIMBER_K / h]))
        amplitude_power, boost_power = anchor_power[:AMPLITUDE_K.size], anchor_power[AMPLITUDE_K.size:AMPLITUDE_K.size + PRECONDITIONER_BOOST_K.size]
        self.limber_growth_anchor_power = anchor_power[AMPLITUDE_K.size + PRECONDITIONER_BOOST_K.size:]
        self.amplitude = _lensing_amplitude(cosmo, linear_power=growth_ratio[0] ** 2 * amplitude_power)
        z_star = cosmo.get_thermodynamics().z_star
        chi = background.comoving_radial_distance(jnp.concatenate([jnp.atleast_1d(z_star), jnp.asarray(self._z_bases, dtype='f8'), limber_z])) / h
        self.chi_star = chi[0]
        self.distances = [jnp.stack([chi[0], chi[1 + index]]) for index in range(len(self._z_bases))]
        chi, efunc = chi[1 + len(self._z_bases):], background.efunc(limber_z)
        offsets = np.cumsum([0] + limber_sizes)
        self.limber = [{'chi': chi[start:stop], 'efunc': efunc[start:stop], 'growth_ratio': limber_growth_ratio[start:stop]}
                       for start, stop in itertools.pairwise(offsets)]
        self.log_boosts = []
        if boost_z.size:
            log_boost = _preconditioner_log_boost(cosmo, self._smooth_fiducial, boost_z,
                                                  linear=boost_growth_ratio[:, None] ** 2 * boost_power[None, :])
            offsets = np.cumsum([0] + boost_sizes)
            self.log_boosts = [log_boost[start:stop] for start, stop in itertools.pairwise(offsets)]
        return self

    def tree_flatten(self):
        children = [self.amplitude, list(self.distances), list(self.log_boosts), list(self.limber), self.chi_star, self.limber_growth_anchor_power]
        return children, {'z_bases': self._z_bases, 'boost_grids': self._boost_grids, 'limber_grids': self._limber_grids}

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.amplitude, obj.distances, obj.log_boosts, obj.limber = children[0], list(children[1]), list(children[2]), list(children[3])
        obj.chi_star, obj.limber_growth_anchor_power = children[4], children[5]
        obj._z_bases, obj._boost_grids, obj._limber_grids = aux['z_bases'], aux['boost_grids'], aux['limber_grids']
        return obj


class SpectraBasisEmulator(CalculatorEmulator):
    r"""A C_ell emulator expanded in another basis than the pipeline's parameters, which the pipeline keeps sampling (``h``,
    ``w0_fld``, ``wa_fld``, ...):

    - ``wa`` is replaced by its fraction of the range the prior allows at that ``w0``, ``wa_frac = (wa - wa_min) / (-w0 - margin -
      wa_min)`` (``wa_min`` the box's, ``margin`` 1e-3), so that the box ``w0 x wa_frac in [0, 1]`` is exactly ``wa >= wa_min,
      w0 + wa < 0``: no node at :math:`w_0 + w_a \geq 0` (non-finite in CLASS) and none below ``wa_min``;
    - with ``basis='lensing'``, ``(logA, h, w0)`` are replaced by ``(amp, chi_star, dm2)``, the variables C_L^kk + C_ell^kg constrain
      (the kg + kk Fisher has three directions better than C3's prior, spanned with principal cosines >= 0.93-0.98 and 98-99% of its
      information by these): ``amp = log(sigma8 Omega_m^0.25)`` (:func:`_lensing_amplitude`), ``chi_star`` and ``dm2`` the distances
      to last scattering and to ``z_basis`` [Gpc] (:func:`_comoving_distances`: the CMB-lensing source plane, which with k_eq sets
      where C_L^kk peaks, and the lens distances), inverted for (h, w0) by Newton. The parameters varied are those of the training box:
      with ``w0_fld`` fixed, ``(logA, h)`` are replaced by ``(amp, chi_star)`` alone (``wa_fld``, if varied, kept); it needs ``logA`` and
      ``h`` varied, and ``sample_prior``. ``basis='h'`` keeps them.

    The maps are computed on the smooth cosmology (:meth:`_cosmo`: the emulated calculator's cosmology's fiducial with the Eisenstein
    & Hu no-wiggle transfer, cloned at the pipeline's parameters) and inverted on the same functions, so the round trip is the identity.

    ``sample_prior``: the training space is not the box mapped point by point but ``nsamples`` uniform draws of the user's box (w0 + wa,
    a fixed one at its value, kept in (``w0pwa_floor``, 0)) mapped into the basis, its limits widened by 2% of each range: for a regression engine with
    ``measure='samples'``, whose nodes are then drawn from the prior's own image (no unreachable corner, a failed node dropped).

    ``precondition``: for a :class:`KappaKappaSpectrum` or a :class:`MagnificationSpectrum`, the FOLPS-pt idea for C_ell -- the output
    divided at fit time, and multiplied back at prediction, by :func:`limber_preconditioner` at the point, which carries its leading
    dependence on (h, w0, wa, logA, n_s); the expansion then fits only the nearly flat ratio. At prediction the preconditioner is
    evaluated at the pipeline's parameters, so that the basis is not inverted there; at fit time at the nodes, inverted.
    """
    def __init__(self, calculator, space, basis='h', z_basis=2., sample_prior=False, nsamples=20000, w0pwa_floor=-5.9, precondition=False, **options):
        if basis not in ('h', 'lensing'):
            raise ValueError(f"basis must be 'h' or 'lensing', got {basis!r}")
        # the basename (what cosmoprimo takes) of each cosmology input's pipeline name, and back: the maps work on basenames
        cosmo_params = calculator.cosmo.params if hasattr(calculator, 'cosmo') else []
        self._basenames = {param.name: param.basename for param in cosmo_params if not param.derived}
        self._names = {basename: name for name, basename in self._basenames.items()}
        limits = self._rename({name: tuple(space.limits[name]) for name in getattr(space, 'params', [])})
        if basis == 'lensing' and not (sample_prior and {'logA', 'h'} <= set(limits)):
            raise ValueError("basis 'lensing' needs logA and h varied, and sample_prior=True")
        self.precondition_kind, self.nz_z, self.nz_values = None, None, None
        if precondition:
            if isinstance(calculator, KappaKappaSpectrum):
                self.precondition_kind = 'kk'
            elif isinstance(calculator, MagnificationSpectrum):
                init = calculator._init[1]
                self.precondition_kind = {'kappa': 'kmu', 'magnification': 'mumu'}[init.get('kind', 'kappa')]
                self.nz_z, self.nz_values = np.asarray(init['z'], dtype='f8'), np.asarray(init['nz'], dtype='f8')
            else:
                raise ValueError(f'no Limber preconditioner for a {type(calculator).__name__}')
        self.basis, self.z_basis = basis, float(z_basis)
        self.sample_prior, self.nsamples, self.w0pwa_floor = bool(sample_prior), int(nsamples), float(w0pwa_floor)
        self.wa_margin = 1e-3
        # the lower edge of wa_frac's map: the box's own (training_space, called by the base class constructor, needs it)
        self.wa_min = float(limits['wa_fld'][0]) if 'wa_fld' in limits else -3.
        self._prediction_params, self._shared_values, self._compiled_methods, self._anchors, self._smooth_fiducial = None, None, {}, None, None
        super().__init__(calculator, space, **options)

    def set_smooth_fiducial(self):
        """Rebuild ``self._smooth_fiducial`` from the anchors, once. Without anchors yet, take them first from the built calculator: the
        state of its cosmology's fiducial with the Eisenstein & Hu no-wiggle engine, and its input parameter values by basename. They are
        taken on first use rather than in ``__init__``, because the base class constructor asks for the training space, which needs the
        cosmology, before it returns (it builds the calculator first)."""
        from cosmoprimo import Cosmology

        if self._anchors is None:
            cosmo = self.calculator.cosmo
            self._anchors = {'fiducial': cosmo._fiducial.clone(engine='eisenstein_hu_nowiggle').__getstate__(),
                             'defaults': {param.basename: float(np.sum(np.atleast_1d(param.value))) for param in cosmo.params if not param.derived}}
        self._smooth_fiducial = Cosmology.from_state(self._anchors['fiducial'])

    def _rename(self, params, inverse=False):
        """``params`` with each cosmology input keyed by its basename instead of its pipeline name; the reverse if ``inverse``."""
        mapping = self._names if inverse else self._basenames
        return {mapping.get(name, name): value for name, value in params.items()}

    def _cosmo(self, params):
        """The smooth cosmology at ``params`` (by basename): the smooth fiducial cloned with ``params`` and, for the others, the calculator's
        parameter values -- as desilike's routed section emulators do."""
        if self._smooth_fiducial is None:
            self.set_smooth_fiducial()
        return self._smooth_fiducial.clone(**{name: params.get(name, value) for name, value in self._anchors['defaults'].items()})

    def _compiled(self, name):
        """The method ``name`` jitted, once per emulator. cosmoprimo's training calls the hooks node by node (``from_training`` for each
        node's evaluation, ``transform`` for the fit): eager, each call built a new cosmology, whose loops run on closures new each time,
        so it re-traced and re-compiled them at every node -- and with 64 ranks the CPU JIT failed to link ("Failed to materialize
        symbols"). Inside another jit (a likelihood's), the compiled method is inlined."""
        if name not in self._compiled_methods:
            self._compiled_methods[name] = jax.jit(getattr(self, name))
        return self._compiled_methods[name]

    def to_training(self, params):
        # the 'lensing' map goes through the smooth cosmology: compiled; the 'h' one is arithmetic, called point by point by Space.map.
        # In a prediction of a deployed emulator sharing a LimberPreconditionerCosmology, its values are passed (an argument, not read
        # from self in the compiled method, whose trace is cached)
        if self.basis == 'lensing':
            return self._rename(self._compiled('_to_training')(self._rename(params), self._shared_values), inverse=True)
        return self._rename(self._to_training(self._rename(params)), inverse=True)

    def from_training(self, params):
        return self._rename((self._compiled('_from_training') if self.basis == 'lensing' else self._from_training)(self._rename(params)), inverse=True)

    def _to_training(self, params, shared=None):
        """``params`` (by basename) in the training basis; ``shared``, a :class:`LimberPreconditionerCosmology`'s values at the same
        parameters, saves computing the 'lensing' basis's amplitude and distances."""
        params = dict(params)
        if self.basis == 'lensing' and 'h' in params:
            if shared is None:
                cosmo = self._cosmo(params)
                amplitude, distances = _lensing_amplitude(cosmo), _comoving_distances(cosmo, self.z_basis)
            else:
                amplitude, distances = shared['amplitude'], shared['distances'][self.z_basis]
            params['amp'] = amplitude
            params['chi_star'], dm2 = distances / 1e3
            if 'w0_fld' in params:  # w0 -> dm2 when varied
                params['dm2'] = dm2
            for name in ['logA', 'h']:
                params.pop(name)
        if 'wa_fld' in params and 'w0_fld' in params:
            params['wa_frac'] = (params.pop('wa_fld') - self.wa_min) / (-params['w0_fld'] - self.wa_margin - self.wa_min)
        if 'dm2' in params:
            params.pop('w0_fld')
        return params

    def _from_training(self, params):
        params = dict(params)
        if 'chi_star' in params:
            # h from chi_star, and w0 from dm2 when varied, wa following w0 at fixed wa_frac (when varied too): damped Newton from
            # (0.68, -1), steps capped, nan where it does not converge to 1e-9 relative
            distance_names = [name for name in ['chi_star', 'dm2'] if name in params]
            ndistances = len(distance_names)
            target = jnp.array([params.pop(name) for name in distance_names])

            def distances(x):
                values = {'h': x[0]}
                if ndistances > 1:
                    values['w0_fld'] = x[1]
                    if 'wa_frac' in params:
                        values['wa_fld'] = self.wa_min + params['wa_frac'] * (-x[1] - self.wa_margin - self.wa_min)
                return (_comoving_distances(self._cosmo(params | values), self.z_basis) / 1e3)[:ndistances]

            def step(index, x):
                delta = jnp.linalg.solve(jax.jacfwd(distances)(x), distances(x) - target)
                return x - delta * jnp.minimum(1., jnp.array([0.1, 0.5])[:ndistances] / jnp.maximum(jnp.abs(delta), 1e-30)).min()

            solution = jax.lax.fori_loop(0, 40, step, jnp.array([0.68, -1.])[:ndistances])
            solution = jnp.where(jnp.all(jnp.abs(distances(solution) / target - 1.) < 1e-9), solution, jnp.nan)
            params['h'] = solution[0]
            if ndistances > 1:
                params['w0_fld'] = solution[1]
        if 'wa_frac' in params:
            params['wa_fld'] = self.wa_min + params.pop('wa_frac') * (-params['w0_fld'] - self.wa_margin - self.wa_min)
        if 'amp' in params:  # sigma8 goes as exp(logA / 2): logA from the amplitude at the calculator's logA
            reference = self._cosmo(params)
            params['logA'] = self._anchors['defaults']['logA'] + 2. * (params.pop('amp') - _lensing_amplitude(reference))
        return params

    def predict(self, **params):
        # the preconditioner at the pipeline's parameters (see _preconditioners)
        self._prediction_params = params
        try:
            return super().predict(**params)
        finally:
            self._prediction_params = None

    __call__ = predict

    def predict_in_box(self, **params):
        self._prediction_params = params
        try:
            return super().predict_in_box(**params)
        finally:
            self._prediction_params = None

    def to_calculator(self, calculator=None, center=True, preconditioner=None):
        """The emulated calculator (:meth:`CalculatorEmulator.to_calculator`); with ``preconditioner``, a :class:`LimberPreconditionerCosmology`
        given to every emulator of the pipeline, it depends on it (computed once, before them all) and its prediction reads its values
        rather than computing them, also at the centre it is deployed at (:meth:`LimberPreconditionerCosmology.centre_values`)."""
        if preconditioner is None:
            return super().to_calculator(calculator=calculator, center=center)
        if self.basis != 'lensing' and self.precondition_kind is None:
            raise ValueError("an emulator with neither the 'lensing' basis nor a preconditioner computes nothing a LimberPreconditionerCosmology shares")
        # the deployed state is predicted at the space's centre, whatever ``center`` (which sets the parameter values)
        self._shared_values = preconditioner.centre_values(self, dict(self.space.center))
        try:
            deployed = super().to_calculator(calculator=calculator, center=center)
        finally:
            self._shared_values = None
        preconditioner.register(self, deployed.emulator_params)
        emulator, emulated_cls = self, type(deployed)
        base_init, base_call = emulated_cls.__init__, emulated_cls.__call__

        def __init__(node):
            base_init(node)
            node.preconditioner = preconditioner

        def __call__(node):
            # the graph's own copy of the shared object (an attribute of this node), already called
            emulator._shared_values = node.preconditioner.shared_values()
            try:
                return base_call(node)
            finally:
                emulator._shared_values = None

        emulated_cls.__init__, emulated_cls.__call__ = __init__, __call__
        deployed.preconditioner = preconditioner
        return deployed

    def _preconditioners(self, params):
        """``{leaf name: C_ell}`` of the Limber preconditioner, {} without one: at the pipeline's parameters during a prediction (set by
        :meth:`predict` and :meth:`predict_in_box`), so that the basis is not inverted there (a Newton solve for 'lensing'); else, at fit
        time, at ``params`` (training basis) inverted by :meth:`from_training`."""
        if self.precondition_kind is None:
            return {}
        if self._prediction_params is not None:
            return self._compiled('_limber_preconditioner')(self._rename(self._prediction_params), self._shared_values)
        return self._compiled('_limber_preconditioner')(self._rename(self.from_training(dict(params))))

    def _limber_preconditioner(self, user, shared=None):
        """``{leaf name: C_ell}`` of :func:`limber_preconditioner` at the pipeline's parameters ``user`` (by basename); ``shared``, a
        :class:`LimberPreconditionerCosmology`'s values at the same parameters, saves computing the HMcode boost, growth, distances and
        Eisenstein & Hu power."""
        # the Limber redshift grid and the boost grid, as in `LimberPreconditionerCosmology.register`
        grid = ('log1p', 900.) if self.precondition_kind == 'kk' else ('linear', float(np.max(self.nz_z)))
        log_boost, cosmology = None, None
        if shared is not None:
            log_boost, cosmology = shared['log_boosts']['kk' if self.precondition_kind == 'kk' else 'magnification'], shared['limber'][grid]
        cl = limber_preconditioner(self.precondition_kind, self._cosmo(user), self._smooth_fiducial, self.aux['ell'], _limber_redshifts(grid),
                                   nz_z=self.nz_z, nz_values=self.nz_values, log_boost=log_boost, cosmology=cosmology)
        return {self.children_leafnames[0]: cl}

    def transform(self, values, params):
        factors = self._preconditioners(params)
        return {name: (value / factors[name] if name in factors else value) for name, value in values.items()}

    def inverse_transform(self, values, params):
        factors = self._preconditioners(params)
        return {name: (value * factors[name] if name in factors else value) for name, value in values.items()}

    #: What the basis map and preconditioner are computed on, for an emulator cache key: bump when they change. 'cosmoprimo-eh-ode-2':
    #: the calculator's cosmology with the Eisenstein & Hu no-wiggle transfer and the ODE growth, the kernel to z = 900, HMcode2020.
    _emulator_cache_tag = 'cosmoprimo-eh-ode-2'

    def training_space(self):
        limits = self._rename({name: tuple(self.space.limits[name]) for name in self.space.params})
        names = list(limits)
        dark_energy = {'w0_fld', 'wa_fld'} <= set(names)
        user_levels = self._rename(getattr(self.space, 'levels', None) or {})
        if self.sample_prior:
            from desilike.emulators import Space
            low, high = np.array([limits[name] for name in names]).T
            draws = dict(zip(names, np.random.default_rng(42).uniform(low, high, size=(8 * self.nsamples, len(names))).T))
            if {'w0_fld', 'wa_fld'} & set(names):  # either varied: w0 + wa, the other at its fixed value
                fixed = self._cosmo({})
                total = sum(draws.get(name, fixed[name]) for name in ['w0_fld', 'wa_fld'])
                keep = (total < -self.wa_margin) & (total > self.w0pwa_floor)
                draws = {name: value[keep] for name, value in draws.items()}
            draws = {name: np.asarray(value[:self.nsamples]) for name, value in draws.items()}
            # in chunks: one vmap over all the draws of the 'lensing' basis failed to compile ("Failed to materialize symbols") with 64 MPI
            # ranks doing it at once on one node
            to_training, size = jax.jit(jax.vmap(self._to_training)), 500
            chunks = [to_training({name: jnp.asarray(value[start:start + size]) for name, value in draws.items()})
                      for start in range(0, len(next(iter(draws.values()))), size)]
            mapped = {name: np.concatenate([np.asarray(chunk[name]) for chunk in chunks]) for name in chunks[0]}
            finite = np.all([np.isfinite(value) for value in mapped.values()], axis=0)
            mapped = {name: value[finite] for name, value in mapped.items()}
            bounds = {}
            for name, value in mapped.items():  # the user's limits for the parameters passed through, wa_frac's [0, 1], else the image's + 2%
                if name in limits:
                    bounds[name] = limits[name]
                elif name == 'wa_frac':
                    bounds[name] = (0., 1.)
                else:
                    pad = 0.02 * (value.max() - value.min())
                    bounds[name] = (value.min() - pad, value.max() + pad)
            # a training parameter takes the level of the user's parameter it replaces
            sources = {'wa_frac': 'wa_fld', 'chi_star': 'h', 'amp': 'logA', 'dm2': 'w0_fld'}
            levels = {name: user_levels.get(sources.get(name, name), 2) for name in mapped}
            return Space(samples=self._rename(mapped, inverse=True), nsigma=1e3, bounds=self._rename(bounds, inverse=True),
                         levels=self._rename(levels, inverse=True)).uncorrelated()
        if not dark_energy:
            return self.space
        introduced = {'wa_frac': user_levels['wa_fld']} if 'wa_fld' in user_levels else {}
        # the image of the box's (w0, wa) rectangle reaches wa_frac > 1 (w0 + wa >= 0): cut to the allowed range
        return self.space.map(self.to_training, size=20000, levels=introduced).uncorrelated().bound(wa_frac=(0., 1.))

    def __getstate__(self):
        state = super().__getstate__()
        state['basis'], state['z_basis'] = self.basis, self.z_basis
        state['wa_min'], state['wa_margin'] = self.wa_min, self.wa_margin
        state['sample_prior'], state['nsamples'], state['w0pwa_floor'] = int(self.sample_prior), self.nsamples, self.w0pwa_floor
        state['precondition_kind'] = '' if self.precondition_kind is None else self.precondition_kind
        state['nz_z'] = np.zeros(0) if self.nz_z is None else self.nz_z
        state['nz_values'] = np.zeros(0) if self.nz_values is None else self.nz_values
        state['basenames'] = self._basenames
        if self.basis == 'lensing' or self.precondition_kind is not None:
            if self._anchors is None:
                self.set_smooth_fiducial()
            state['anchors'] = self._anchors
        return state

    def __setstate__(self, state):
        super().__setstate__(state)
        self.basis, self.z_basis = str(state['basis']), float(state['z_basis'])
        self.wa_min, self.wa_margin = float(state['wa_min']), float(state['wa_margin'])
        self.sample_prior, self.nsamples, self.w0pwa_floor = bool(state['sample_prior']), int(state['nsamples']), float(state['w0pwa_floor'])
        self.precondition_kind = str(state['precondition_kind']) or None
        self.nz_z = np.asarray(state['nz_z']) if np.size(state['nz_z']) else None
        self.nz_values = np.asarray(state['nz_values']) if np.size(state['nz_values']) else None
        self._basenames = {str(name): str(basename) for name, basename in state['basenames'].items()}
        self._names = {basename: name for name, basename in self._basenames.items()}
        self._prediction_params, self._shared_values, self._compiled_methods, self._anchors, self._smooth_fiducial = None, None, {}, None, None
        if 'anchors' in state:
            self._anchors = {'fiducial': state['anchors']['fiducial'],
                             'defaults': {name: float(value) for name, value in state['anchors']['defaults'].items()}}
            self.set_smooth_fiducial()
