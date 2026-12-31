"""Tests for angular (Limber) spectra."""

import numpy as np
import jax
import jax.numpy as jnp
import pytest


class TestLimber:
    """The pure Limber building blocks, against closed forms."""

    def test_quadrature(self):
        """Gauss-Legendre of order n integrates degree 2n - 1 exactly; batched bounds add leading axes."""
        from desilike.theories.angular.limber import nodes_and_weights

        nodes, weights = nodes_and_weights(1., 3., order=8)
        assert np.isclose(np.sum(weights * nodes**15), (3.**16 - 1.) / 16., rtol=1e-12)
        nodes, weights = nodes_and_weights(jnp.array([0., 1.]), jnp.array([1., 2.]), order=4)
        assert nodes.shape == weights.shape == (2, 4)
        np.testing.assert_allclose(np.sum(weights * nodes**2, axis=-1), [1. / 3., 7. / 3.], rtol=1e-12)

    def test_comoving_angular_diameter_distance(self):
        """Flat is chi exactly; closed and open are R sin, R sinh; continuous through K = 0, and differentiable there."""
        from desilike.theories.angular.limber import comoving_transverse_distance

        chi = np.linspace(0., 9000., 7)
        np.testing.assert_array_equal(comoving_transverse_distance(chi, 0.), chi)
        radius = 5e4
        np.testing.assert_allclose(comoving_transverse_distance(chi, radius**-2), radius * np.sin(chi / radius), rtol=1e-12)
        np.testing.assert_allclose(comoving_transverse_distance(chi, -radius**-2), radius * np.sinh(chi / radius), rtol=1e-12)
        for sign in [1., -1.]:
            np.testing.assert_allclose(comoving_transverse_distance(chi, sign * 1e-16), chi, rtol=1e-8)
            # either side of the series switch at |K chi^2| = 1e-3
            for x in [0.999e-3, 1.001e-3]:
                curvature = sign * x / 1000.**2
                closed = (np.sin if sign > 0 else np.sinh)(1000. * np.sqrt(abs(curvature))) / np.sqrt(abs(curvature))
                assert np.isclose(comoving_transverse_distance(1000., curvature), closed, rtol=1e-14)
        # df_K/dK = -chi^3 / 6 at K = 0
        assert np.isclose(jax.grad(lambda curvature: comoving_transverse_distance(1000., curvature))(0.), -1000.**3 / 6., rtol=1e-12)
        assert np.isfinite(jax.grad(lambda curvature: comoving_transverse_distance(1000., curvature))(1e-7))
        # df_K/dchi = 1 in flat space, also past chi ~ 710 Mpc/h, where the closed form at the placeholder curvature overflowed and the
        # branch not taken made the reverse-mode gradient NaN (it carries h and omega in every C_ell x CMB-lensing likelihood)
        for chi_value in [1000., 9000.]:
            assert jax.grad(lambda chi: comoving_transverse_distance(chi, 0.))(chi_value) == 1.

    def test_cmb_lensing_kernel(self):
        """The geometric kernel chi (chi_star - chi) / chi_star in flat space: zero at the observer and at last scattering, chi_star / 4 at
        chi_star / 2."""
        from desilike.theories.angular.limber import cmb_lensing_kernel

        chi_star = 9400.
        chi = np.linspace(0., chi_star, 101)
        kernel = np.asarray(cmb_lensing_kernel(chi, chi_star, 0.))
        assert kernel[0] == 0. and abs(kernel[-1]) < 1e-12 * kernel.max()
        np.testing.assert_allclose(kernel, chi * (chi_star - chi) / chi_star, rtol=1e-12, atol=1e-12 * chi_star)
        assert np.isclose(kernel.max(), chi_star / 4., rtol=1e-12)

    def test_galaxy_kernel_is_normalized(self):
        r"""In an Einstein-de Sitter background, \int W_g d\chi = 1 for a piecewise-linear n(z)."""
        from desilike.theories.angular.limber import (nodes_and_weights, galaxy_kernel, piecewise_linear_density,
                                                      redshift_at_distance, H0_OVER_C)

        def chi_of_z(z):  # EdS, Mpc/h
            return 2. / H0_OVER_C * (1. - 1. / np.sqrt(1. + z))

        z_nodes, density_nodes = np.array([0.4, 0.6, 0.8, 1.1]), np.array([0., 2., 1.5, 0.])
        z_norm, w_norm = nodes_and_weights(z_nodes[0], z_nodes[-1], order=256)
        normalization = np.sum(w_norm * piecewise_linear_density(z_norm, z_nodes, density_nodes))
        z_lookup = np.linspace(0., 2., 4096)
        chi, weights = nodes_and_weights(chi_of_z(z_nodes[0]), chi_of_z(z_nodes[-1]), order=256)
        z = redshift_at_distance(chi, z_lookup, chi_of_z(z_lookup))
        kernel = galaxy_kernel(z, (1. + z)**1.5, piecewise_linear_density(z, z_nodes, density_nodes), normalization)
        assert np.isclose(np.sum(weights * kernel), 1., rtol=1e-4)

    def test_magnification_efficiency_of_a_thin_source(self):
        """A narrow source plane at chi_s gives f_K(chi_s - chi) / f_K(chi_s) in front of it, and nothing behind."""
        from desilike.theories.angular.limber import nodes_and_weights, magnification_efficiency

        chi_source, width = 3000., 1.
        chi = np.array([0., 1000., 2500., 3100.])
        lower = np.minimum(np.maximum(chi, chi_source - width), chi_source + width)
        source_chi, source_weights = nodes_and_weights(lower, chi_source + width, order=64)
        source_kernel = np.full(source_chi.shape, 1. / (2. * width))
        efficiency = magnification_efficiency(chi, source_chi, source_weights, source_kernel, 0.)
        np.testing.assert_allclose(efficiency[:3], (chi_source - chi[:3]) / chi_source, rtol=1e-5)
        assert efficiency[3] == 0.

    def test_interpolation(self):
        """Exact for power laws in k (tails included) and for P proportional to a power of (1 + z)."""
        from desilike.theories.angular.limber import power_law_interpolate, spline_in_redshift

        k_table = np.geomspace(1e-3, 10., 50)
        pk_table = np.stack([2. * k_table**-1.5, 3. * k_table**0.7])
        k = np.array([[1e-5, 0.3, 50.], [2e-4, 1., 1e3]])
        np.testing.assert_allclose(power_law_interpolate(k, k_table, pk_table), np.stack([2. * k[0]**-1.5, 3. * k[1]**0.7]), rtol=1e-10)
        # one spectrum broadcast to every row of k
        np.testing.assert_allclose(power_law_interpolate(k, k_table, pk_table[0]), 2. * k**-1.5, rtol=1e-10)
        z_table = np.expm1(np.linspace(0., np.log(6.), 12))
        pk_z = (1. + z_table[:, None])**-2.1 * k_table**-1.5
        z = np.array([0.05, 0.7, 3.3, 4.9])
        np.testing.assert_allclose(spline_in_redshift(z, z_table, pk_z), (1. + z[:, None])**-2.1 * k_table**-1.5, rtol=1e-10)

    def test_spline_in_redshift_matches_interpax(self):
        """The precomputed not-a-knot spline (a fixed z_table) is interpax's, inside the table and beyond both ends, on curved data."""
        import interpax
        from desilike.theories.angular.limber import spline_in_redshift

        z_table = np.unique(np.concatenate([np.expm1(np.linspace(np.log1p(1e-3), np.log1p(0.6), 12)), [0.51]]))
        k_table = np.geomspace(1e-3, 10., 40)
        log_pk = np.sin(3. * np.log1p(z_table))[:, None] + np.cos(np.log(k_table))[None, :] + 0.3 * np.log1p(z_table)[:, None]**3
        z = np.array([[0., 0.02, 0.33], [0.51, 0.59, 0.75]])  # z = 0 and 0.75 outside the table
        expected = np.exp(interpax.CubicSpline(np.log1p(z_table), log_pk, axis=0, bc_type='not-a-knot', extrapolate=True, check=False)(np.log1p(z)))
        np.testing.assert_allclose(spline_in_redshift(z, z_table, np.exp(log_pk)), expected, rtol=1e-12)

    def test_projection(self):
        r"""Unit kernels and P = 1 in flat space: \int_a^b d\chi / \chi^2 = 1/a - 1/b, for every multipole."""
        from desilike.theories.angular.limber import nodes_and_weights, project, limber_wavenumbers

        chi, weights = nodes_and_weights(100., 2000., order=128)
        ell = np.array([10., 100., 1000.])
        k = limber_wavenumbers(ell, chi)
        assert k.shape == (128, 3)
        cl = project(weights, np.ones_like(chi), chi, np.ones_like(k))
        np.testing.assert_allclose(cl, 1. / 100. - 1. / 2000., rtol=1e-10)


ELL = np.arange(2., 3001.)


@pytest.fixture(scope='module')
def camb_clkk():
    """CAMB's Boltzmann C_L^kk, HMCode2020, with the lensing-reconstruction accuracy settings."""
    import cosmoprimo

    camb = cosmoprimo.fiducial.DESI(engine='camb', lensing=True, non_linear='mead2020', ellmax_cl=4000,
                                    extra_params=dict(lens_potential_accuracy=4, lens_output_margin=1250))
    clpp = camb.get_harmonic().lens_potential_cl(ellmax=int(ELL[-1]))['pp']
    return clpp[2:] * (ELL * (ELL + 1.))**2 / 4.


@pytest.fixture(scope='module')
def camb_limber_clkk():
    from desilike.base import build
    from desilike.theories.angular.spectra import KappaKappaSpectrum

    return np.asarray(build(KappaKappaSpectrum(ell=ELL, engine='camb'))())


class TestKappaKappa:

    def test_evaluation_ells(self):
        """Every integer to 100, 96 geometric ones above, the end points included; ell itself when that is no shorter."""
        from desilike.theories.angular.spectra import evaluation_ells

        nodes = evaluation_ells(ELL)
        assert nodes[0] == 2. and nodes[-1] == 3000. and np.all(np.diff(nodes) > 0)
        np.testing.assert_array_equal(nodes[:99], np.arange(2., 101.))
        assert nodes.size < 200
        short = np.array([30., 70., 300.])
        np.testing.assert_array_equal(evaluation_ells(short), short)

    def test_limber_matches_boltzmann(self, camb_clkk, camb_limber_clkk):
        """Extended Limber on CAMB's HMCode2020 against CAMB's Boltzmann C_L^kk (HMCode2020 at every redshift), with HMCode2020 to
        z = 10 alike; Limber fails below L ~ 10 (2.8% at L = 2). Then the default z_nonlinear_max = 5 (C3's nonlinear_redshift_max):
        its linear tail lowers C_L^kk by 1.15e-3 at L = 1500, 3.2e-3 at L = 3000 (claude_cmblens/phase7/kk_limber_diagnostic.py, where
        the reference is converged to 3.7e-4 and the quadrature and L spline to 1e-4)."""
        from desilike.base import build
        from desilike.theories.angular.spectra import KappaKappaSpectrum

        nonlinear_to_10 = np.asarray(build(KappaKappaSpectrum(ell=ELL, engine='camb', z_nonlinear_max=10.))())
        ratio = nonlinear_to_10 / camb_clkk - 1.
        assert np.all(np.isfinite(ratio))
        assert np.max(np.abs(ratio[(ELL >= 10) & (ELL <= 1500)])) < 2e-3
        assert np.max(np.abs(ratio[ELL > 1500])) < 4e-3
        tail = camb_limber_clkk / nonlinear_to_10 - 1.
        assert np.max(np.abs(tail[ELL <= 1500])) < 1.5e-3
        assert np.max(np.abs(tail)) < 4e-3

    def test_ace(self, camb_limber_clkk):
        """The ACE cosmology (jaxmapse HMCode2020) against the CAMB one, the same Limber code: measured 1.2e-3; and under jit."""
        pytest.importorskip('jaxace')
        from desilike.base import build
        from desilike.theories.primordial_cosmology import ACECosmology
        from desilike.theories.angular.spectra import KappaKappaSpectrum

        pipe = build(KappaKappaSpectrum(ell=ELL, cosmo=ACECosmology(engine='ace', fiducial='DESI')))
        spectrum = np.asarray(jax.jit(pipe)({}))
        np.testing.assert_allclose(spectrum, camb_limber_clkk, rtol=2e-3)


ELL_KG = np.arange(2., 2001.)
Z_NZ = np.linspace(0.4, 1.1, 36)
NZ = np.exp(-0.5 * ((Z_NZ - 0.75) / 0.12)**2)
NZ[[0, -1]] = 0.


def _camb_clkg(s_mu, bias=2.):
    """CAMB's galaxy-count window (density + magnification only, constant bias) cross the lensing potential, as C_ell^kg; HMCode2020,
    AccuracyBoost = lSampleBoost = 2, without which CAMB's own magnification term moves by 1% at ell = 1000 and 5% at 2000."""
    import camb
    import cosmoprimo

    fiducial = cosmoprimo.fiducial.DESI(engine='camb')
    params = camb.set_params(H0=100. * fiducial['h'], ombh2=fiducial['omega_b'], omch2=fiducial['omega_cdm'], mnu=fiducial['m_ncdm_tot'],
                             nnu=fiducial['N_eff'], num_massive_neutrinos=1, As=fiducial['A_s'], ns=fiducial['n_s'], tau=fiducial['tau_reio'],
                             lmax=int(ELL_KG[-1]) + 300, halofit_version='mead2020', NonLinear=camb.model.NonLinear_both, lens_potential_accuracy=2,
                             AccuracyBoost=2., lSampleBoost=2.)
    for name in ['counts_redshift', 'counts_velocity', 'counts_radial', 'counts_timedelay', 'counts_ISW', 'counts_potential']:
        setattr(params.SourceTerms, name, False)
    params.SourceTerms.counts_lensing = True
    params.SourceWindows = [camb.sources.SplinedSourceWindow(z=Z_NZ, W=NZ, bias=bias, dlog10Ndm=s_mu, source_type='counts')]
    cls = camb.get_results(params).get_source_cls_dict(raw_cl=True, lmax=int(ELL_KG[-1]))
    return cls['PxW1'][2:] * ELL_KG * (ELL_KG + 1.) / 2.


class TestKappaGalaxy:

    def _pipe(self, **kwargs):
        from desilike.base import build
        from desilike.theories.angular.spectra import KappaGalaxySpectrum

        kwargs = {'redshift_mode': 'full', 'engine': 'camb', **kwargs}
        return build(KappaGalaxySpectrum(ell=ELL_KG, z=Z_NZ, nz=NZ, zeff=0.75, tracers='LRG', **kwargs))

    def test_matches_camb_galaxy_counts(self):
        """Linear bias, galaxies tracing cb, against CAMB's galaxy-count windows: the density term (s_mu = 0.4, q_mu = 0) within
        measured 2.0e-3 for ell >= 30, the magnification term alone (s_mu = 1 minus s_mu = 0.4) 4.1e-3 at ell = 30 down to 1.1e-3 from
        ell ~ 300 to 1000 (0.8% at 2000, where CAMB's own magnification term is still converging)."""
        pipe = self._pipe()
        density = np.asarray(pipe({'LRG.b1': 2., 'LRG.s_mu': 0.4}))
        magnification = np.asarray(pipe({'LRG.b1': 2., 'LRG.s_mu': 1.})) - density
        density_camb = _camb_clkg(0.4)
        magnification_camb = _camb_clkg(1.) - density_camb
        mask = ELL_KG >= 30
        assert np.max(np.abs(density[mask] / density_camb[mask] - 1.)) < 4e-3
        mask = (ELL_KG >= 30) & (ELL_KG <= 1000)
        assert np.max(np.abs(magnification[mask] / magnification_camb[mask] - 1.)) < 6e-3
        mask = (ELL_KG >= 300) & (ELL_KG <= 1000)
        assert np.max(np.abs(magnification[mask] / magnification_camb[mask] - 1.)) < 2e-3

    def test_parameters(self):
        """FOLPS' physical-basis bias names in the tracer namespace; C3's two counterterm columns, analytically marginalized and
        anti-parallel; at the fiducial the sampled b1 is the Eulerian bias."""
        from desilike import get_params

        pipe = self._pipe(magnification=False)
        params = get_params(pipe)
        assert {'LRG.b1', 'LRG.alphaa', 'LRG.alphax_eps'} <= set(params.names())
        assert params['LRG.alphaa'].derived == 'marg' and params['LRG.alphax_eps'].derived == 'marg'
        # a built pipeline keeps the last value of an input left out of a call: pass them all
        def call(b1=2., alphaa=0., epsilon=0.):
            return np.asarray(pipe({'LRG.b1': b1, 'LRG.alphaa': alphaa, 'LRG.alphax_eps': epsilon}))

        reference = call()
        alphaa, epsilon = call(alphaa=1.) - reference, call(epsilon=1.) - reference
        np.testing.assert_allclose(alphaa, -epsilon, rtol=1e-8)
        assert np.all(alphaa[ELL_KG > 100] > 0.)  # -b1E x (-k^2 P / 2) projected
        # the spectrum is linear in b1E, which is the sampled b1 at the fiducial (A = A_AP = 1)
        np.testing.assert_allclose(call(b1=3.), 1.5 * reference, rtol=1e-10)

    def test_effective_redshift_mode(self):
        """C3's default: the real-space power at zeff across n(z), within a few percent of evaluating it at each redshift here."""
        full = np.asarray(self._pipe(magnification=False)({'LRG.b1': 2.}))
        effective = np.asarray(self._pipe(magnification=False, redshift_mode='effective')({'LRG.b1': 2.}))
        assert np.max(np.abs(effective[ELL_KG >= 30] / full[ELL_KG >= 30] - 1.)) < 3e-2


class TestKappaGalaxyHEFT:
    """The Aemulus HEFT model; parity with the C3 package itself (constant 1.5-1.8e-4 offset in C_ell^kg, 1.1-1.3e-4 in the counterterm
    template, 20 <= ell <= 1500) is checked outside desilike, by claude_cmblens/phase3b_heft_parity.py."""

    def _pipe(self, **kwargs):
        pytest.importorskip('aemulus_heft')
        pytest.importorskip('jaxace')
        from desilike.base import build
        from desilike.theories.primordial_cosmology import ACECosmology
        from desilike.theories.angular.spectra import KappaGalaxySpectrum

        kwargs = {'magnification': False, 'redshift_mode': 'effective', **kwargs}
        return build(KappaGalaxySpectrum(ell=ELL_KG, z=Z_NZ, nz=NZ, zeff=0.75, cosmo=ACECosmology(engine='ace', fiducial='DESI'),
                                               tracers='LRG', **kwargs))

    def test_heft(self):
        """The b2 and bs parameters of FOLPS' physical basis enter, linearly (b2^L = b2^E - 8/21 b1^L); at b2 = bs = 0 and large
        scales the spectrum is the linear-bias model's to the HEFT emulator's accuracy; and constant-w only."""
        from desilike import get_params

        heft = self._pipe(model='heft')
        assert {'LRG.b1', 'LRG.b2', 'LRG.bs'} <= set(get_params(heft).names())

        def call(b1=2., b2=0., bs=0., wa=None):
            inputs = {'LRG.b1': b1, 'LRG.b2': b2, 'LRG.bs': bs, 'LRG.alphaa': 0., 'LRG.alphax_eps': 0.}
            if wa is not None: inputs['wa_fld'] = wa
            return np.asarray(heft(inputs))

        reference = call()
        assert np.all(np.isfinite(reference))
        # linear in b2 and bs
        np.testing.assert_allclose(call(b2=2.) - reference, 2. * (call(b2=1.) - reference), rtol=1e-6, atol=1e-6 * np.abs(reference).max())
        np.testing.assert_allclose(call(bs=2.) - reference, 2. * (call(bs=1.) - reference), rtol=1e-6, atol=1e-6 * np.abs(reference).max())
        linear = np.asarray(self._pipe(model='linear')({'LRG.b1': 2., 'LRG.alphaa': 0., 'LRG.alphax_eps': 0.}))
        mask = (ELL_KG >= 30) & (ELL_KG <= 150)
        assert np.max(np.abs(reference[mask] / linear[mask] - 1.)) < 2e-2
        assert np.all(np.isnan(call(wa=-0.5)))


class TestKappaGalaxyLPT:
    """The real-space LPT model (velocileptors' JAX CLEFT on the pt's q-functions). Parity with the C3 package's numpy CLEFT is checked
    outside desilike, by claude_cmblens/phase3c_lpt_parity.py."""

    def test_lpt(self):
        pytest.importorskip('velocileptors.LPT.lpt_rsd_jax')
        from desilike import get_params
        from desilike.base import build
        from desilike.theories.angular.spectra import KappaGalaxySpectrum

        def pipe(model):
            return build(KappaGalaxySpectrum(ell=ELL_KG, z=Z_NZ, nz=NZ, zeff=0.75, engine='camb', model=model, magnification=False,
                                                   tracers='LRG'))

        lpt = pipe('lpt')
        assert {'LRG.b1', 'LRG.b2', 'LRG.bs'} <= set(get_params(lpt).names())

        def call(b1=2., b2=0., bs=0.):
            return np.asarray(lpt({'LRG.b1': b1, 'LRG.b2': b2, 'LRG.bs': bs, 'LRG.alphaa': 0., 'LRG.alphax_eps': 0.}))

        reference = call()
        assert np.all(np.isfinite(reference))
        np.testing.assert_allclose(call(b2=2.) - reference, 2. * (call(b2=1.) - reference), rtol=1e-6, atol=1e-6 * np.abs(reference).max())
        np.testing.assert_allclose(call(bs=2.) - reference, 2. * (call(bs=1.) - reference), rtol=1e-6, atol=1e-6 * np.abs(reference).max())
        linear = np.asarray(pipe('linear')({'LRG.b1': 2., 'LRG.alphaa': 0., 'LRG.alphax_eps': 0.}))
        mask = (ELL_KG >= 30) & (ELL_KG <= 150)
        assert np.max(np.abs(reference[mask] / linear[mask] - 1.)) < 2e-2

    def test_b3_columns(self):
        """Every LPT bias column is in the bases (C_ell^kg: 5, C_ell^gg: 12 and 5 galaxy--magnification), so that an emulated basis serves
        any free bias; b3 fixed at zero by default; freed, the spectra are linear in it and move."""
        pytest.importorskip('velocileptors.LPT.lpt_rsd_jax')
        from desilike import get_params
        from desilike.base import build
        from desilike.theories.angular.spectra import KappaGalaxySpectrum, GalaxyGalaxySpectrum

        free_b3 = {'LRG.b3': {'value': 0., 'prior': {'dist': 'norm', 'loc': 0., 'scale': 5.}, 'latex': 'b_3'}}
        nuisance = {'LRG.b1': 2., 'LRG.b2': 0.3, 'LRG.bs': -0.1, 'LRG.s_mu': 1., 'LRG.alphaa': 0., 'LRG.alphax_eps': 0.}
        for cls, ncolumns in [(KappaGalaxySpectrum, 5), (GalaxyGalaxySpectrum, 12)]:
            theory = cls(ell=ELL_KG[:400], z=Z_NZ, nz=NZ, zeff=0.75, engine='camb', model='lpt', tracers='LRG')
            assert get_params(theory)['LRG.b3'].fixed
            theory = cls(ell=ELL_KG[:400], z=Z_NZ, nz=NZ, zeff=0.75, engine='camb', model='lpt', tracers='LRG', params=free_b3)
            pipe = build(theory)
            reference = np.asarray(pipe(nuisance | {'LRG.b3': 0.}))
            assert len(theory.basis.columns) == ncolumns
            if cls is GalaxyGalaxySpectrum:
                assert len(theory.basis.magnification_columns) == 5
            shift = np.asarray(pipe(nuisance | {'LRG.b3': 1.})) - reference
            assert np.all(np.isfinite(shift)) and np.max(np.abs(shift)) > 1e-4 * np.max(np.abs(reference))
            np.testing.assert_allclose(np.asarray(pipe(nuisance | {'LRG.b3': 2.})) - reference, 2. * shift, rtol=1e-6, atol=1e-8 * np.max(np.abs(reference)))


# The classes that each snap test below asserts run snapped (desilike/tests/test_snap_coverage.py checks that every class that snaps is in one).
_SNAP_GROUPS = {'bases': ['KappaGalaxyBasis', 'KappaGalaxySpectrum'], 'magnification': ['MagnificationSpectrum', 'KappaGalaxyBasis', 'KappaGalaxySpectrum'],
                'galaxy_galaxy': ['GalaxyGalaxyBasis', 'GalaxyGalaxySpectrum'], 'kappa_kappa': ['KappaKappaSpectrum'],
                'lensing_response': ['LensingResponseCorrectedSpectrum']}


def test_bases_of_two_bins_run_snapped():
    """The C_ell^kg bases of two redshift bins (their n(z), effective redshifts and fiducial normalizations batched), on one cosmology
    read at their own redshifts, run as one vmapped call in traced graphs, as their spectra: the unsnapped graph's value and gradient."""
    from desilike.base import Likelihood, build
    from desilike.context import override
    from desilike.theories.angular.spectra import KappaGalaxySpectrum
    from desilike.theories.primordial_cosmology import CosmoprimoCosmology

    class SquaredSpectra(Likelihood):
        """Minus the sum of the squared spectra (in units of 1e-7): what reads the bins downstream, the roots not being snapped."""

        def __init__(self, spectra):
            self.spectra = list(spectra)

        def __call__(self):
            self.logpdf = -sum(jnp.sum((spectrum.spectrum / 1e-7)**2) for spectrum in self.spectra)
            return self.logpdf

    cosmo = CosmoprimoCosmology(engine='camb', fiducial='DESI')
    spectra = [KappaGalaxySpectrum(ell=ELL_KG[:400], z=Z_NZ, nz=np.exp(-0.5 * ((Z_NZ - zeff) / 0.1)**2) * (Z_NZ[0] < Z_NZ) * (Z_NZ[-1] > Z_NZ),
                                   zeff=zeff, cosmo=cosmo, model='linear', magnification=False, tracers=f'LRG{bin_idx + 1:d}')
               for bin_idx, zeff in enumerate([0.7, 0.8])]
    pipe = build(SquaredSpectra(spectra))
    assert sorted(type(plan['members'][0]).__name__ for plan in pipe._snap_plans) == sorted(_SNAP_GROUPS['bases'])
    biases = {'LRG1.b1': 2., 'LRG2.b1': 1.8, 'LRG1.alphaa': 1., 'LRG2.alphaa': -1., 'LRG1.alphax_eps': 0.5, 'LRG2.alphax_eps': 0.2}
    function = lambda values: pipe(values)
    with override(pipe, snap=False):
        reference_value = jax.jit(function)(biases)
        reference_gradient = jax.jit(jax.grad(function))(biases)
    assert np.allclose(jax.jit(function)(biases), reference_value, rtol=1e-12, atol=0.)
    gradient = jax.jit(jax.grad(function))(biases)
    for name in biases:
        assert np.allclose(gradient[name], reference_gradient[name], rtol=1e-10, atol=1e-12 * np.abs(reference_value)), name


def _assert_snap_matches_unsnapped(spectra, expected_groups, values, rtol=1e-12):
    """Minus the sum of the squared ``spectrum`` of *spectra* (in units of 1e-7: what reads them downstream, the roots not being snapped):
    the snap groups *expected_groups* form, and the value and gradient at *values* are those of the unsnapped graph, the value to relative
    *rtol*, the gradient to 100 times it."""
    from desilike.base import Likelihood, build
    from desilike.context import override

    class SquaredSpectra(Likelihood):

        def __init__(self, spectra):
            self.spectra = list(spectra)

        def __call__(self):
            self.logpdf = -sum(jnp.sum((spectrum.spectrum / 1e-7)**2) for spectrum in self.spectra)
            return self.logpdf

    pipe = build(SquaredSpectra(spectra))
    groups = {type(plan['members'][0]).__name__ for plan in pipe._snap_plans}
    assert set(expected_groups) <= groups, groups
    function = lambda values: pipe(values)
    with override(pipe, snap=False):
        reference_value = jax.jit(function)(values)
        reference_gradient = jax.jit(jax.grad(function))(values) if values else {}
    assert np.allclose(jax.jit(function)(values), reference_value, rtol=rtol, atol=0.)
    gradient = jax.jit(jax.grad(function))(values) if values else {}
    for name in values:
        assert np.allclose(gradient[name], reference_gradient[name], rtol=100 * rtol, atol=rtol * np.abs(reference_value)), name


def test_magnification_spectra_of_two_bins_run_snapped():
    """The magnification spectra of two redshift bins (their n(z), bounds, normalizations and redshift nodes with their spline basis
    batched) run as one vmapped call in traced graphs, as the bases and spectra reading them: the unsnapped graph's value and gradient."""
    from desilike.theories.angular.spectra import KappaGalaxySpectrum
    from desilike.theories.primordial_cosmology import CosmoprimoCosmology

    cosmo = CosmoprimoCosmology(engine='camb', fiducial='DESI')
    spectra = [KappaGalaxySpectrum(ell=ELL_KG[:400], z=Z_NZ, nz=np.exp(-0.5 * ((Z_NZ - zeff) / 0.1)**2) * (Z_NZ[0] < Z_NZ) * (Z_NZ[-1] > Z_NZ),
                                   zeff=zeff, cosmo=cosmo, model='linear', magnification=True, tracers=f'LRG{bin_idx + 1:d}')
               for bin_idx, zeff in enumerate([0.7, 0.8])]
    biases = {'LRG1.b1': 2., 'LRG2.b1': 1.8, 'LRG1.s_mu': 0.4, 'LRG2.s_mu': 0.6, 'LRG1.alphaa': 1., 'LRG2.alphaa': -1., 'LRG1.alphax_eps': 0.5,
              'LRG2.alphax_eps': 0.2}
    _assert_snap_matches_unsnapped(spectra, _SNAP_GROUPS['magnification'], biases)


def test_galaxy_galaxy_spectra_of_two_bins_run_snapped():
    """The C_ell^gg of two redshift bins (their n(z), effective redshifts and fiducial normalizations batched), on one cosmology, run as one
    vmapped call per class in traced graphs, the bases as the spectra: the unsnapped graph's value and gradient."""
    # C_ell^gg has the LPT model only, on velocileptors' JAX LPT
    pytest.importorskip('velocileptors.LPT.lpt_rsd_jax')
    from desilike.theories.angular.spectra import GalaxyGalaxySpectrum
    from desilike.theories.primordial_cosmology import CosmoprimoCosmology

    cosmo = CosmoprimoCosmology(engine='camb', fiducial='DESI')
    spectra = [GalaxyGalaxySpectrum(ell=ELL_KG[:400], z=Z_NZ, nz=np.exp(-0.5 * ((Z_NZ - zeff) / 0.1)**2) * (Z_NZ[0] < Z_NZ) * (Z_NZ[-1] > Z_NZ),
                                    zeff=zeff, cosmo=cosmo, model='lpt', magnification=False, tracers=f'LRG{bin_idx + 1:d}')
               for bin_idx, zeff in enumerate([0.7, 0.8])]
    biases = {'LRG1.b1': 2., 'LRG2.b1': 1.8, 'LRG1.b2': 0.3, 'LRG2.b2': -0.2, 'LRG1.bs': -0.1, 'LRG2.bs': 0.1}
    # the LPT tables round differently when batched: 4e-11 relative on the value
    _assert_snap_matches_unsnapped(spectra, _SNAP_GROUPS['galaxy_galaxy'], biases, rtol=1e-9)


def test_kappa_kappa_spectra_run_snapped():
    """Two C_L^kk of the same settings on one cosmology (as two CMB-lensing likelihoods) run as one vmapped call in traced graphs, of
    nothing batched: the unsnapped graph's value."""
    from desilike.theories.angular.spectra import KappaKappaSpectrum
    from desilike.theories.primordial_cosmology import CosmoprimoCosmology

    cosmo = CosmoprimoCosmology(engine='camb', fiducial='DESI')
    _assert_snap_matches_unsnapped([KappaKappaSpectrum(ell=ELL[:400], cosmo=cosmo) for _ in range(2)], _SNAP_GROUPS['kappa_kappa'], {})


RESPONSE_ELL = np.arange(2., 42.)
RESPONSE_SHAPE = 1e-7 / (RESPONSE_ELL + 10.)


def _scaled_spectrum():
    """A stand-in uncorrected spectrum on RESPONSE_ELL: RESPONSE_SHAPE times a parameter 'amplitude'."""
    from desilike.base import Calculator
    from desilike.parameter import Parameter

    class ScaledSpectrum(Calculator):
        def __init__(self, ell=None):
            self.amplitude = Parameter('amplitude', value=1., prior=dict(dist='uniform', limits=[0.5, 1.5]))

        def __post_init__(self, ell=None):
            pass

        def __call__(self):
            self.spectrum = self.amplitude.value * jnp.asarray(RESPONSE_SHAPE)

        def tree_flatten(self):
            return [self.spectrum], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.spectrum, = children
            return obj

    return ScaledSpectrum()


def test_lensing_response_corrected_spectrum_marginalizes_like_explicit_covariance():
    """LensingResponseCorrectedSpectrum: its spectrum is the stated contraction, and the Posterior's analytic marginalization over the
    whitened primary-CMB amplitudes equals the explicit Gaussian with covariance C + T T^T (T the windowed columns), up to a constant."""
    from desilike.base import Posterior, build
    from desilike.likelihoods import ObservablesGaussianLikelihood
    from desilike.observables.angular import Angular2SpectrumObservable
    from desilike.theories.angular.spectra import LensingResponseCorrectedSpectrum

    rng = np.random.default_rng(4)
    ell, shape = RESPONSE_ELL, RESPONSE_SHAPE
    nmodes, nobs = 5, 8
    arrays = dict(factor=1. + 1e-3 * rng.standard_normal(ell.size), column_factor=1. + 1e-3 * rng.standard_normal(ell.size),
                  fractional=1e-2 * rng.standard_normal((ell.size, nmodes)), offset=1e-10 * rng.standard_normal(ell.size),
                  additive=1e-10 * rng.standard_normal((ell.size, nmodes)))
    window = np.zeros((nobs, ell.size))
    for index in range(nobs):
        window[index, 5 * index:5 * index + 5] = 0.2
    covariance = np.diag((1e-2 * window @ shape)**2)
    data = window @ shape * (1. + 1e-2 * rng.standard_normal(nobs))
    theory = LensingResponseCorrectedSpectrum(theory=_scaled_spectrum(), **arrays)
    observable = Angular2SpectrumObservable(data=data, theory=theory, window=window, ell=np.arange(nobs), ellin=ell)
    posterior = build(Posterior(ObservablesGaussianLikelihood([observable], covariance=covariance)))


    def explicit(amplitude):
        raw = amplitude * shape
        mean = window @ (arrays['factor'] * raw + arrays['offset'])
        columns = window @ ((arrays['column_factor'] * raw)[:, None] * arrays['fractional'] + arrays['additive'])
        total = covariance + columns @ columns.T
        residual = data - mean
        return -0.5 * residual @ np.linalg.solve(total, residual) - 0.5 * np.linalg.slogdet(total)[1]

    amplitudes = [0.9, 1., 1.2]
    ours = np.array([float(posterior({'amplitude': amplitude})) for amplitude in amplitudes])
    theirs = np.array([explicit(amplitude) for amplitude in amplitudes])
    assert np.allclose(ours - ours[0], theirs - theirs[0], rtol=0., atol=1e-8)

    # the spectrum itself (a build of the theory alone supersedes the posterior's graph: last)
    graph = build(theory)
    modes = rng.standard_normal(nmodes)
    expected = arrays['factor'] * 1.1 * shape + arrays['offset'] + ((arrays['column_factor'] * 1.1 * shape)[:, None] * arrays['fractional'] + arrays['additive']) @ modes
    assert np.allclose(np.asarray(graph({'amplitude': 1.1, 'primary_cmb_modes': modes})), expected, rtol=1e-12, atol=0.)


def test_lensing_response_corrected_spectrum_sampled():
    """mode='sampled': the response and primary-CMB N1 derivatives contracted with the cosmology's lensed C_ell at the map level, as C3's
    lensing_corrections: the stated formula, with the calibration and polarization efficiency entering as 1 / (A^2 P^n) per spectrum,
    a derived calibration (A_act = A_planck * a_act_planck_cal) followed, and 'harmonic.lensed_cl' requested to the largest multipole."""
    from desilike import get_params
    from desilike.base import Calculator, build
    from desilike.parameter import Parameter
    from desilike.theories.angular.spectra import LensingResponseCorrectedSpectrum

    rng = np.random.default_rng(5)
    ell, shape = RESPONSE_ELL, RESPONSE_SHAPE
    ellmax = 60
    ells = np.arange(ellmax + 1.)
    lensed = {name: scale * 1e-10 / (ells + 20.)**2 for name, scale in zip(['tt', 'ee', 'bb', 'te'], [1., 0.03, 1e-4, 0.1])}

    class PrimaryCMB(Calculator):
        """Stands for the cosmology: lensed C_ell (TT, EE, BB, TE) scaled by a parameter."""

        def __init__(self, serves_bb=True):
            self.cmb_amplitude = Parameter('cmb_amplitude', value=1., prior=dict(dist='uniform', limits=[0.5, 1.5]))

        def __post_init__(self, serves_bb=True):
            self._serves_bb = serves_bb

        def __call__(self):
            self.lensed_cl = {name: self.cmb_amplitude.value * jnp.asarray(values) for name, values in lensed.items() if name != 'bb' or self._serves_bb}

        def get(self, name, ellmax=None):
            assert name == 'harmonic.lensed_cl'
            return {spectrum: values[:ellmax + 1] for spectrum, values in self.lensed_cl.items()}

        def tree_flatten(self):
            return [self.lensed_cl], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.lensed_cl, = children
            return obj

    primary_ells = np.arange(10, 51)
    n1_primary_ells = np.arange(5, 61, 5)
    stacked = np.stack([lensed[name] for name in ['tt', 'ee', 'bb', 'te']])
    fiducial = 1.01 * stacked
    # derivatives of order 1e-3 / C per multipole: delta_L of order 1e-3; zero rows outside a window's support
    response_derivatives = 1e-3 * rng.standard_normal((4, ell.size, primary_ells.size)) / (primary_ells.size * stacked[:, None, primary_ells])
    n1_primary_derivatives = 1e-12 * rng.standard_normal((4, ell.size, n1_primary_ells.size)) / stacked[:, None, n1_primary_ells]
    response_derivatives[:, -3:] = n1_primary_derivatives[:, -3:] = 0.
    arrays = dict(response_derivatives=response_derivatives, primary_ells=primary_ells,
                  response_offset=np.einsum('sLi,si->L', response_derivatives, fiducial[:, primary_ells]),
                  n1_primary_derivatives=n1_primary_derivatives, n1_primary_ells=n1_primary_ells,
                  n1_primary_offset=np.einsum('sLi,si->L', n1_primary_derivatives, fiducial[:, n1_primary_ells]))
    planck_calibration = Parameter('A_planck', value=1., prior=dict(dist='norm', loc=1., scale=0.0025))
    transfer = Parameter('a_act_planck_cal', value=1., prior=dict(dist='norm', loc=1., scale=0.002))
    calibration = Parameter('A_act', value=1., derived='A_planck * a_act_planck_cal', depends=[planck_calibration, transfer])
    efficiency = Parameter('P_act', value=1., prior=dict(dist='norm', loc=1., scale=0.005))
    cosmo = PrimaryCMB()
    theory = LensingResponseCorrectedSpectrum(theory=_scaled_spectrum(), mode='sampled', cosmo=cosmo, legs=2, calibration=calibration,
                                              polarization_efficiency=efficiency, **arrays)
    graph = build(theory)
    assert {'amplitude', 'cmb_amplitude', 'A_planck', 'a_act_planck_cal', 'A_act', 'P_act'} <= set(get_params(theory).names())

    def expected(amplitude, cmb_amplitude, A_planck, a_act_planck_cal, P_act):
        weights = 1. / ((A_planck * a_act_planck_cal)**2 * P_act**np.array([0., 2., 2., 1.]))
        cls = cmb_amplitude * stacked * weights[:, None]
        delta = np.einsum('sLi,si->L', response_derivatives, cls[:, primary_ells]) - arrays['response_offset']
        n1 = np.einsum('sLi,si->L', n1_primary_derivatives, cls[:, n1_primary_ells]) - arrays['n1_primary_offset']
        return (1. + delta)**2 * amplitude * shape + n1

    # at the reconstruction fiducial (cmb_amplitude 1.01, unit calibration and efficiency) no correction
    np.testing.assert_allclose(np.asarray(graph(dict(amplitude=1., cmb_amplitude=1.01, A_planck=1., a_act_planck_cal=1., P_act=1.))), shape,
                               rtol=1e-12, atol=0.)
    # away from it, in every parameter
    values = dict(amplitude=1.1, cmb_amplitude=0.97, A_planck=1.004, a_act_planck_cal=0.997, P_act=1.006)
    reference = expected(**values)
    assert np.max(np.abs(reference / (values['amplitude'] * shape) - 1.)) > 1e-4  # a correction there is to test
    np.testing.assert_allclose(np.asarray(graph(values)), reference, rtol=1e-12, atol=0.)
    # each map-level parameter moves it
    for name, value in [('A_planck', 1.), ('a_act_planck_cal', 1.), ('P_act', 1.)]:
        assert not np.allclose(np.asarray(graph(values | {name: value})), reference, rtol=1e-10, atol=0.)
    # one leg (C_ell^kg: no N1), no calibration nor efficiency (1)
    theory = LensingResponseCorrectedSpectrum(theory=_scaled_spectrum(), mode='sampled', cosmo=PrimaryCMB(), legs=1,
                                              **{name: arrays[name] for name in ['response_derivatives', 'primary_ells', 'response_offset']})
    graph = build(theory)
    delta = np.einsum('sLi,si->L', response_derivatives, 0.97 * stacked[:, primary_ells]) - arrays['response_offset']
    np.testing.assert_allclose(np.asarray(graph({'amplitude': 1.1, 'cmb_amplitude': 0.97})), (1. + delta) * 1.1 * shape, rtol=1e-12, atol=0.)
    # a cosmology serving no BB: fine with the BB blocks zeroed (C3's primary_bb='none'), an error when one weights BB
    no_bb = {name: np.array(value) for name, value in arrays.items()}
    for name in ['response_derivatives', 'n1_primary_derivatives']:
        no_bb[name][2] = 0.
    no_bb['response_offset'] = np.einsum('sLi,si->L', no_bb['response_derivatives'], fiducial[:, primary_ells])
    no_bb['n1_primary_offset'] = np.einsum('sLi,si->L', no_bb['n1_primary_derivatives'], fiducial[:, n1_primary_ells])
    graph = build(LensingResponseCorrectedSpectrum(theory=_scaled_spectrum(), mode='sampled', cosmo=PrimaryCMB(serves_bb=False), legs=2, **no_bb))
    delta = np.einsum('sLi,si->L', no_bb['response_derivatives'], 0.97 * stacked[:, primary_ells]) - no_bb['response_offset']
    n1 = np.einsum('sLi,si->L', no_bb['n1_primary_derivatives'], 0.97 * stacked[:, n1_primary_ells]) - no_bb['n1_primary_offset']
    np.testing.assert_allclose(np.asarray(graph({'amplitude': 1.1, 'cmb_amplitude': 0.97})), (1. + delta)**2 * 1.1 * shape + n1, rtol=1e-12, atol=0.)
    with pytest.raises(KeyError, match='bb'):
        build(LensingResponseCorrectedSpectrum(theory=_scaled_spectrum(), mode='sampled', cosmo=PrimaryCMB(serves_bb=False), legs=2, **arrays))()


def test_lensing_response_corrected_spectra_run_snapped():
    """Two corrected spectra (mode 'marginalized') of different correction arrays, over one uncorrected spectrum, run as one vmapped call
    in traced graphs, the arrays batched: the unsnapped graph's value and gradient."""
    from desilike.theories.angular.spectra import LensingResponseCorrectedSpectrum

    rng = np.random.default_rng(6)
    nmodes = 5
    # One uncorrected spectrum, read as is by both: `_scaled_spectrum` defines its class at each call, and dependencies of different
    # classes keep the members apart.
    theory = _scaled_spectrum()
    spectra = []
    for _ in range(2):
        arrays = dict(factor=1. + 1e-3 * rng.standard_normal(RESPONSE_ELL.size), column_factor=1. + 1e-3 * rng.standard_normal(RESPONSE_ELL.size),
                      fractional=1e-2 * rng.standard_normal((RESPONSE_ELL.size, nmodes)), offset=1e-10 * rng.standard_normal(RESPONSE_ELL.size),
                      additive=1e-10 * rng.standard_normal((RESPONSE_ELL.size, nmodes)))
        spectra.append(LensingResponseCorrectedSpectrum(theory=theory, **arrays))
    values = {'amplitude': 1.1, 'primary_cmb_modes': rng.standard_normal(nmodes)}
    _assert_snap_matches_unsnapped(spectra, _SNAP_GROUPS['lensing_response'], values)
