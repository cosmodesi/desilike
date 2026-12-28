"""Tests for primordial cosmology calculators."""

from pathlib import Path

import numpy as np
import jax
import pytest


class TestCosmoprimoCosmology:

    def test_derived_param(self):
        """A Parameter('Omega_m', derived=True) added to params is computed in __call__
        (matching a plain cosmoprimo clone with the same inputs), correctly reacts to a
        shift in omega_cdm, and stays correct under jax.jit."""
        from desilike.base import build, get_params
        from desilike.parameter import Parameter, VariableCollection
        from desilike.theories.primordial_cosmology import CosmoprimoCosmology

        cosmo0 = CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI')
        vc = get_params(cosmo0)
        vc.set(Parameter('Omega_m', value=0.0, derived=True))
        cosmo = CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI', params=vc)

        pipe = build(cosmo)
        defaults = {p.name: p._value for p in get_params(cosmo)}

        import cosmoprimo
        fiducial = cosmoprimo.fiducial.DESI(engine='eisenstein_hu')

        def expected_omega_m(params):
            kw = {name: value for name, value in params.items() if name != 'Omega_m'}
            return fiducial.clone(base='input', **kw)['Omega_m']

        # eager, at defaults
        _, deriveds = pipe(defaults, return_derived=True)
        assert np.isclose(float(deriveds['Omega_m']), expected_omega_m(defaults), rtol=1e-6)
        assert np.isclose(float(pipe.params['Omega_m'].value), expected_omega_m(defaults), rtol=1e-6)

        # eager, sensitivity to omega_cdm
        shifted = {**defaults, 'omega_cdm': defaults['omega_cdm'] * 1.1}
        _, deriveds_shifted = pipe(shifted, return_derived=True)
        assert not np.isclose(float(deriveds_shifted['Omega_m']), float(deriveds['Omega_m']))
        assert np.isclose(float(deriveds_shifted['Omega_m']), expected_omega_m(shifted), rtol=1e-6)

        # jit: wrap in a lambda so that return_derived=True is a Python constant.
        pipe_rd = lambda p: pipe(p, return_derived=True)
        _, deriveds_jit = jax.jit(pipe_rd)(shifted)
        assert np.isclose(float(deriveds_jit['Omega_m']), expected_omega_m(shifted), rtol=1e-6)

    def test_of_string_matches_add_requirements_tuple(self):
        """get() with a bare-string 'of' must hit the same spec_key as add_requirements()
        registered (regression test: add_requirements() normalizes 'of' to a 2-tuple but
        get() previously did not, so this used to raise KeyError)."""
        from desilike.base import build
        from desilike.theories.primordial_cosmology import CosmoprimoCosmology

        k = np.linspace(0.01, 0.2, 10)
        cosmo = CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI',
                                    requirements={'fourier.pk': [{'of': 'delta_cb', 'z': 1., 'k': k}]})
        build(cosmo)()
        result = cosmo.get('fourier.pk', of='delta_cb', z=1., k=k)
        assert result is not None

    def test_section_proxy(self):
        """cosmo.get_fourier().pk(...)/get_background().efunc(...)/etc. match the equivalent
        flat cosmo.get(...) calls exactly."""
        from desilike.base import build
        from desilike.theories.primordial_cosmology import CosmoprimoCosmology

        k = np.linspace(0.01, 0.2, 10)
        cosmo = CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI', requirements={
            'fourier.pk': [{'of': 'delta_cb', 'z': 1., 'k': k}],
            'fourier.sigma8_z': [{'of': 'delta_cb', 'z': 1.}],
            'background.efunc': [{'z': 1.}],
            'background.comoving_transverse_distance': [{'z': 1.}],
            'params.N_eff': None,
            'thermodynamics.rs_drag': None,
        })
        build(cosmo)()

        np.testing.assert_allclose(cosmo.get_fourier().pk(of='delta_cb', z=1., k=k),
                                    cosmo.get('fourier.pk', of='delta_cb', z=1., k=k))
        np.testing.assert_allclose(cosmo.get_fourier().sigma8_z(of='delta_cb', z=1.),
                                    cosmo.get('fourier.sigma8_z', of='delta_cb', z=1.))
        np.testing.assert_allclose(cosmo.get_background().efunc(z=1.),
                                    cosmo.get('background.efunc', z=1.))
        np.testing.assert_allclose(cosmo.get_background().comoving_transverse_distance(z=1.),
                                    cosmo.get('background.comoving_transverse_distance', z=1.))
        np.testing.assert_allclose(cosmo['N_eff'],
                                    cosmo.get('params.N_eff'))
        np.testing.assert_allclose(cosmo.get_thermodynamics().rs_drag,
                                    cosmo.get('thermodynamics.rs_drag'))

    def test_a_eq(self):
        """'background.a_eq' on a JAX-native engine: the closed form omega_r / (omega_b + omega_cdm), its derivative, and the root of
        rho_b + rho_cdm = rho_r where cold dark matter does not scale as a^-3."""
        import cosmoprimo
        from desilike.base import build
        from desilike.theories.primordial_cosmology import CosmoprimoCosmology, _compute_a_eq

        cosmo = CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI', requirements={'background.a_eq': None})
        pipe = build(cosmo, output=lambda: cosmo.get_background().a_eq)

        def a_eq(omega_cdm):
            return pipe({'omega_cdm': omega_cdm})

        fiducial = cosmoprimo.fiducial.DESI(engine='eisenstein_hu')
        radiation_over_photons = 1. + 7. / 8. * (4. / 11.)**(4. / 3.) * fiducial['N_eff']
        omega_bc = fiducial['omega_b'] + fiducial['omega_cdm']
        expected = fiducial['Omega_g'] * fiducial['h']**2 * radiation_over_photons / omega_bc
        assert np.isclose(float(a_eq(fiducial['omega_cdm'])), expected, rtol=1e-6)
        assert np.isclose(float(jax.grad(a_eq)(fiducial['omega_cdm'])), -expected / omega_bc, rtol=1e-6)

        class InteractingCosmology:
            """Comoving densities, with rho_cdm drifting as a^0.1 through equality: stronger than any viable coupling."""
            rho_g = staticmethod(lambda z: 2.5e-5 * (1. + z))
            rho_b = staticmethod(lambda z: 0.022)
            rho_cdm = staticmethod(lambda z: 0.24 * (1. + z)**(-0.1))

            def get_background(self):
                return self

            def __getitem__(self, name):
                return {'N_eff': 3.044}[name]

        interacting = InteractingCosmology()
        z_eq = 1. / _compute_a_eq(interacting) - 1.
        rho_r = (1. + 7. / 8. * (4. / 11.)**(4. / 3.) * 3.044) * interacting.rho_g(z_eq)
        assert np.isclose(interacting.rho_b(z_eq) + interacting.rho_cdm(z_eq), rho_r, rtol=1e-5)

    @pytest.mark.parametrize('engine', ['wallish2018', 'peakaverage', 'hinton2017'])
    def test_the_bao_filter_is_built_at_the_fiducial_and_held(self, engine):
        """A `fourier.pk_now` filter is built once, on the fiducial, and called at every point
        after, so the peak finding is paid once for a whole chain.

        What that buys, and what is tested here, is that the answer at a point does not depend on
        which points came before it -- true of `hinton2017`, whose preparation reads the input
        spectrum, only because the spectrum it is built on is the fiducial's rather than the
        first point's.
        """
        from desilike.base import build
        from desilike.theories.primordial_cosmology import CosmoprimoCosmology

        k = np.geomspace(1e-3, 0.5, 60)
        cosmo = CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI', requirements={
            'fourier.pk_now': [{'of': 'delta_cb', 'engine': engine, 'z': [0.5, 1.1], 'k': k}]})
        build(cosmo)
        spec_key = next(key for key in cosmo._requirements if key[0] == 'fourier.pk_now')

        def run(point, restart=False):
            for param in cosmo.params:
                if param.basename in point:
                    param.update(value=point[param.basename])
            if restart:
                cosmo._bao_filters = {}
            cosmo()
            return np.asarray(cosmo._results[spec_key]), cosmo._bao_filters[spec_key]

        low, high = {'h': 0.66, 'omega_cdm': 0.118}, {'h': 0.72, 'omega_cdm': 0.126}
        _, first = run(low, restart=True)
        after_low, second = run(high)
        # one filter for the requirement, whatever the engine and however many points it sees
        assert second is first
        _, third = run(high, restart=True)             # a run that starts at the other point
        after_restart, fourth = run(high)
        assert fourth is third and third is not first
        # and the answer is the same either way: what the filter holds is the fiducial, not a point
        np.testing.assert_allclose(after_low, after_restart, rtol=0., atol=0.)

    def test_external_engine_invalid_input_raises_eager_nans_under_jit(self):
        """External engines (camb, class) run through pure_callback with concrete values, so
        cosmoprimo's usual 'raise outside jax tracing, NaN inside' fallback (exception_or_nan)
        can never see a real Tracer there and always raises, even under jax.jit. __call__
        mirrors that same eager-raise / traced-NaN contract explicitly (via
        node_state['is_tracing'], threaded in by base.py's _run_graph/_run_or_cache): an
        unphysical point (e.g. omega_cdm < 0) still raises in plain eager use (matching the
        JAX-native engine's behavior, see test below -- though here the underlying
        CosmologyInputError comes back wrapped by pure_callback, e.g. as
        jax.errors.JaxRuntimeError or ValueError depending on the JAX/backend version; assert
        broadly on Exception rather than pin an exact wrapper type), but under jax.jit falls
        back to the (valid) fiducial cosmology for shapes and NaNs every result instead of
        crashing.

        Reads results via return_derived=True rather than cosmo.get(...) after the call:
        base.py's _run_graph resets a traced node's __dict__ back to its pre-call snapshot
        once the trace finishes (to avoid leaking JAX Tracers into later eager calls), and
        jax.pure_callback only actually *invokes* its Python callback at program execution
        time -- which happens after that reset. So a post-call attribute read would observe
        stale (pre-call) state, not the fresh computation; only the value threaded back
        through the compiled pipeline's own return path is reliable."""
        from desilike.base import build, get_params
        from desilike.parameter import Parameter
        from desilike.theories.primordial_cosmology import CosmoprimoCosmology

        cosmo0 = CosmoprimoCosmology(engine='camb', fiducial='DESI')
        vc = get_params(cosmo0)
        vc.set(Parameter('Omega_m', value=0.0, derived=True))
        cosmo = CosmoprimoCosmology(engine='camb', fiducial='DESI', params=vc)
        pipe = build(cosmo)
        defaults = {p.name: float(p._value) for p in get_params(cosmo)}

        # Sanity: a valid point gives a finite derived Omega_m.
        _, deriveds = pipe(defaults, return_derived=True)
        assert np.isfinite(float(deriveds['Omega_m']))

        # Unphysical point, eager: raises (loud, useful for direct/debugging use). pure_callback
        # wraps the original CosmologyInputError, even outside jax.jit.
        bad_eager = {**defaults, 'omega_cdm': -0.05}
        with pytest.raises(Exception):  # noqa: B017 -- the wrapping exception type is an implementation detail
            pipe(bad_eager, return_derived=True)

        # Same shape of unphysical point (distinct value: the failed eager call above already
        # marked bad_eager as this node's "last params" before raising, since that bookkeeping
        # happens before node() runs -- reusing the same dict here would hit that stale cache
        # and skip re-execution instead of actually exercising the jit path), under jax.jit:
        # the full graph is always built regardless of any prior gate, so this must degrade to
        # NaN instead of crashing.
        bad_jit = {**defaults, 'omega_cdm': -0.06}
        pipe_rd = lambda p: pipe(p, return_derived=True)
        _, deriveds_jit = jax.jit(pipe_rd)(bad_jit)
        assert np.isnan(float(deriveds_jit['Omega_m']))

    def test_external_engine_nan_fallback_keeps_non_linear_settings(self):
        """The traced-NaN fallback of an external engine computes its placeholder shapes on the
        fiducial; with a non-linear 'fourier.pk' requirement (and no lensing) the placeholder must
        carry the non-linear model too, or CLASS raises "did not require any non-linear P(k, z)"
        from inside the fallback and the jitted pipeline crashes instead of returning NaN."""
        from desilike.base import build, get_params
        from desilike.parameter import Parameter
        from desilike.theories.primordial_cosmology import CosmoprimoCosmology

        k = np.linspace(0.01, 0.5, 5)
        requirements = {'fourier.pk': [{'of': 'delta_m', 'z': 0.5, 'k': k, 'non_linear': True}]}
        cosmo0 = CosmoprimoCosmology(engine='class', fiducial='DESI', requirements=requirements)
        vc = get_params(cosmo0)
        vc.set(Parameter('Omega_m', value=0.0, derived=True))
        cosmo = CosmoprimoCosmology(engine='class', fiducial='DESI', params=vc, requirements=requirements)
        pipe = build(cosmo)
        defaults = {p.name: float(p._value) for p in get_params(cosmo)}
        _, deriveds = pipe(defaults, return_derived=True)
        assert np.isfinite(float(deriveds['Omega_m']))
        bad_jit = {**defaults, 'omega_cdm': -0.06}
        _, deriveds_jit = jax.jit(lambda p: pipe(p, return_derived=True))(bad_jit)
        assert np.isnan(float(deriveds_jit['Omega_m']))
        # a second failure reuses the placeholder rather than building another
        _, deriveds_jit = jax.jit(lambda p: pipe(p, return_derived=True))({**defaults, 'omega_cdm': -0.07})
        assert np.isnan(float(deriveds_jit['Omega_m']))

    def test_native_engine_invalid_input_raises_eager_nans_under_jit(self):
        """JAX-native engines (eisenstein_hu) need no special handling: tracers survive
        end-to-end (no pure_callback boundary), so cosmoprimo's own exception_or_nan already
        raises in eager and NaNs under jax.jit by itself. Regression guard that the
        base.py/_run_requirements refactor for external engines left this path unaffected."""
        from cosmoprimo import CosmologyInputError
        from desilike.base import build, get_params
        from desilike.theories.primordial_cosmology import CosmoprimoCosmology

        k = np.linspace(0.01, 0.2, 5)
        cosmo = CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI',
                                    requirements={'fourier.pk': [{'of': 'delta_cb', 'z': 0.5, 'k': k}]})
        pipe = build(cosmo)
        defaults = {p.name: float(p._value) for p in get_params(cosmo)}
        bad = {**defaults, 'omega_cdm': -0.05}

        with pytest.raises(CosmologyInputError):
            pipe(bad, return_derived=True)

        jit_out = jax.jit(pipe)(bad)
        assert jit_out is None  # __call__ returns None; no crash is the point of this test


@pytest.fixture
def jaxace():
    """The ACE emulators run on jaxace, which is not on PyPI (it ships with the Zenodo artifacts)."""
    return pytest.importorskip('jaxace')


@pytest.fixture
def ace_emulator_dir():
    """The trained ACE emulators, fetched next to the repository rather than packaged."""
    base = TestACECosmology.emulator_base_dir
    if not base.is_dir():
        pytest.skip(f'no ACE emulators at {base}')
    return base


class TestACECosmology:

    import desilike as _desilike
    emulator_base_dir = Path(_desilike.__file__).parent.parent.parent / 'ace-emulators'

    def test_ace(self, jaxace, ace_emulator_dir):
        from desilike.base import build, get_params
        from desilike.parameter import Parameter, VariableCollection
        from desilike.theories.primordial_cosmology import ACECosmology

        cosmo = ACECosmology(engine='isitgr', base_dir=self.emulator_base_dir, fiducial='DESI')
        params = get_params(cosmo)
        for name in ['mu1', 'mu2', 'mu3', 'mu4', 'Sigma1', 'Sigma2', 'Sigma3', 'Sigma4']:
            params.set(Parameter(name, value=1.0, ref={'dist': 'norm', 'loc': 1.0, 'scale': 0.1},
                                  fixed=True, prior={'dist': 'uniform', 'limits': [-3., 3.]}))
        k = np.linspace(0.001, 0.1, 20)
        cosmo.update(params=params, requirements={
            'background.comoving_transverse_distance': [{'z': 0.1}],
            'fourier.pk': [{'of': 'delta_cb', 'z': 0.1, 'k': k}],
            'fourier.pk_now': [{'of': 'delta_cb', 'z': 0.1, 'k': k}],
            'fourier.sigma8_z': [{'of': 'delta_cb', 'z': 0.1}]})
        build(cosmo)()

    def test_section_proxy(self, jaxace, ace_emulator_dir):
        """cosmo.get_fourier().pk(...)/get_background().comoving_transverse_distance(...) match
        the equivalent flat cosmo.get(...) calls exactly, for a second PrimordialCosmology subclass."""
        from desilike.base import build, get_params
        from desilike.parameter import Parameter
        from desilike.theories.primordial_cosmology import ACECosmology

        cosmo = ACECosmology(engine='isitgr', base_dir=self.emulator_base_dir, fiducial='DESI')
        params = get_params(cosmo)
        for name in ['mu1', 'mu2', 'mu3', 'mu4', 'Sigma1', 'Sigma2', 'Sigma3', 'Sigma4']:
            params.set(Parameter(name, value=1.0, ref={'dist': 'norm', 'loc': 1.0, 'scale': 0.1},
                                  fixed=True, prior={'dist': 'uniform', 'limits': [-3., 3.]}))
        k = np.linspace(0.001, 0.1, 20)
        cosmo.update(params=params, requirements={
            'fourier.pk': [{'of': 'delta_cb', 'z': 0.1, 'k': k}],
            'background.comoving_transverse_distance': [{'z': 0.1}]})
        build(cosmo)()

        np.testing.assert_allclose(cosmo.get_fourier().pk(of='delta_cb', z=0.1, k=k),
                                    cosmo.get('fourier.pk', of='delta_cb', z=0.1, k=k))
        np.testing.assert_allclose(cosmo.get_background().comoving_transverse_distance(z=0.1),
                                    cosmo.get('background.comoving_transverse_distance', z=0.1))

    def test_packaged(self, jaxace):
        """engine='ace' serves DirectSpectrum2Template's and the CMB likelihoods' requirements
        from the packaged jaxace / jaxmapse / jaxcapse trained emulators, matching cosmoprimo
        (class for pk / sigma8_z / rs_drag, camb for the Cl) at the DESI fiducial."""
        from desilike.base import build
        from desilike.theories.primordial_cosmology import ACECosmology

        ellmax = 2508
        z_test = 1.
        k = np.geomspace(1e-3, 1., 30)
        # engine='ace' includes the derived sigma8_m and rs_drag parameters by default.
        cosmo = ACECosmology(engine='ace', fiducial='DESI', requirements={
            'fourier.pk': [{'of': 'delta_cb', 'z': z_test, 'k': k}, {'of': 'theta_cb', 'z': z_test, 'k': k}],
            'fourier.sigma8_z': [{'of': 'delta_cb', 'z': z_test}, {'of': 'theta_cb', 'z': z_test}],
            'background.efunc': [{'z': z_test}],
            'background.comoving_transverse_distance': [{'z': z_test}],
            'harmonic.lensed_cl': [{'ellmax': ellmax}],
            'harmonic.lens_potential_cl': [{'ellmax': ellmax}],
        })
        build(cosmo)()

        import cosmoprimo
        fiducial = cosmoprimo.fiducial.DESI(engine='class')
        fo = fiducial.get_fourier()

        # derived params (default with engine='ace'): rs_drag in Mpc/h, sigma8_m at z = 0
        rs_drag = float(cosmo.derived_params['rs_drag'].value)
        assert np.isclose(rs_drag, fiducial.get_thermodynamics().rs_drag, rtol=2e-4)
        sigma8_m = float(cosmo.derived_params['sigma8_m'].value)
        assert np.isclose(sigma8_m, fo.sigma8_z(0., of='delta_m'), rtol=1e-3)

        # fourier: sigma8_z is the top-hat sigma8 of the emulated P_cb, so genuinely cb (the
        # network's own sigma8 output is total-matter, 0.4% away at this fiducial); fsigma8 =
        # f_z * sigma8_z.  These tolerances are the ones that catch a growth-normalisation
        # mistake: the emulated pk carries D^2 with whatever normalisation D was given, and the
        # conventions on offer differ by 3.3% (see _ace_background).  Measured: 1.3e-4 / 1.2e-4.
        sigma8 = cosmo.get_fourier().sigma8_z(of='delta_cb', z=z_test)
        fsigma8 = cosmo.get_fourier().sigma8_z(of='theta_cb', z=z_test)
        assert np.isclose(float(sigma8), fo.sigma8_z(z_test, of='delta_cb'), rtol=1e-3)
        assert np.isclose(float(fsigma8), fo.sigma8_z(z_test, of='theta_cb'), rtol=1e-3)

        # fourier: linear pk (delta_cb), and pk_tt = f_z^2 pk_dd with f_z = fsigma8 / sigma8
        pk_dd = np.asarray(cosmo.get_fourier().pk(of='delta_cb', z=z_test, k=k))
        pk_tt = np.asarray(cosmo.get_fourier().pk(of='theta_cb', z=z_test, k=k))
        np.testing.assert_allclose(pk_dd, fo.pk_interpolator(of='delta_cb')(k, z=z_test), rtol=2e-3)
        np.testing.assert_allclose(pk_tt / pk_dd, float(fsigma8 / sigma8)**2, rtol=1e-6)

        # background (analytic jaxace, unchanged by this feature; sanity only)
        assert np.isclose(float(cosmo.get_background().efunc(z=z_test)), fiducial.efunc(z_test), rtol=1e-3)
        assert np.isclose(float(cosmo.get_background().comoving_transverse_distance(z=z_test)),
                          fiducial.comoving_transverse_distance(z_test), rtol=1e-3)

        # harmonic: raw dimensionless Cl, matching CosmoprimoCosmology's convention (camb)
        cosmo_camb = fiducial.clone(engine='camb', lensing=True, ellmax_cl=ellmax + 500, non_linear='mead')
        cl_ref = cosmo_camb.get_harmonic().lensed_cl(ellmax=ellmax)
        clpp_ref = cosmo_camb.get_harmonic().lens_potential_cl(ellmax=ellmax)
        cl = cosmo.get_harmonic().lensed_cl(ellmax=ellmax)
        clpp = cosmo.get_harmonic().lens_potential_cl(ellmax=ellmax)
        ells = np.arange(ellmax + 1)
        for name in ['tt', 'ee']:
            np.testing.assert_allclose(np.asarray(cl[name])[30:], cl_ref[name][30:], rtol=6e-3)
        # te crosses zero: compare at the Dl level with an absolute tolerance
        scale = ells * (ells + 1) * (fiducial['T_cmb'] * 1e6)**2 / (2 * np.pi)
        np.testing.assert_allclose(np.asarray(cl['te'])[30:] * scale[30:], cl_ref['te'][30:] * scale[30:],
                                   atol=2e-3 * np.max(np.abs(cl_ref['te'][30:] * scale[30:])))
        assert 'bb' not in cl  # camb_lcdm has no BB network: no BB served, rather than zeros
        np.testing.assert_allclose(np.asarray(clpp['pp'])[30:1000], clpp_ref['pp'][30:1000], rtol=2e-2)

        # requesting more than the emulator's training range must raise
        with pytest.raises(ValueError, match='ellmax'):
            cosmo.add_requirements({'harmonic.lensed_cl': [{'ellmax': 6000}]})

    def test_capse_local_dir(self, tmp_path):
        """A Capse-style Cl emulator directory under base_dir (per-spectrum TT/TE/EE/PP network
        subdirs, free-text metadata) is auto-introspected and gives results identical to the
        packaged jaxcapse path, here using the very same cached camb_lcdm networks."""
        import shutil
        from desilike.base import build
        from desilike.theories.primordial_cosmology import ACECosmology

        cached_dir = Path.home() / '.jaxcapse_data' / 'emulators'
        if not (cached_dir / 'TT' / 'nn_setup.json').is_file():
            pytest.skip('cached camb_lcdm networks not available')
        local_dir = tmp_path / 'capse_local'
        for name in ['TT', 'TE', 'EE', 'PP']:
            shutil.copytree(cached_dir / name, local_dir / name, ignore=shutil.ignore_patterns('__pycache__'))

        ellmax = 500
        results = {}
        for label, engine, base_dir in [('packaged', 'ace', None),
                                        ('local', {'harmonic': 'capse_local', 'background': 'ACE_mnuw0wacdm_ln10As_basis'}, tmp_path)]:
            cosmo = ACECosmology(engine=engine, base_dir=base_dir, fiducial='DESI',
                                 requirements={'harmonic.lensed_cl': [{'ellmax': ellmax}],
                                               'harmonic.lens_potential_cl': [{'ellmax': ellmax}]})
            build(cosmo)()
            results[label] = (cosmo.get_harmonic().lensed_cl(ellmax=ellmax), cosmo.get_harmonic().lens_potential_cl(ellmax=ellmax), cosmo)

        assert set(results['local'][0]) == set(results['packaged'][0]) == {'tt', 'ee', 'te'}  # no BB network, no BB
        for name in ['tt', 'ee', 'te']:
            np.testing.assert_array_equal(np.asarray(results['local'][0][name]), np.asarray(results['packaged'][0][name]))
        np.testing.assert_array_equal(np.asarray(results['local'][1]['pp']), np.asarray(results['packaged'][1]['pp']))

        # introspected metadata: parsed inputs, training ranges (drive the NaN guard) and ellmax
        local_cosmo = results['local'][2]
        metadata = local_cosmo._emulator_metadata[str(local_dir)]
        assert metadata['inputs'] == ['logA', 'n_s', 'H0', 'omega_b', 'omega_cdm', 'tau_reio']
        assert metadata['ellmax'] == 5000
        assert np.isclose(local_cosmo._param_clip_ranges['tau_reio'][0], 0.02, atol=1e-3)
        with pytest.raises(ValueError, match='ellmax'):
            local_cosmo.add_requirements({'harmonic.lensed_cl': [{'ellmax': 6000}]})

    def test_capse_w0wa_dir(self):
        """The local capse_mnuw0wacdm_250001 w0waCDM Cl emulator (Dl muK^2 / phiphi conventions
        assumed identical to camb_lcdm, verified against CAMB): matches a camb w0waCDM run at
        a shifted (w0, wa, mnu-in-range) point, and responds to w0."""
        from desilike.base import build, get_params
        from desilike.theories.primordial_cosmology import ACECosmology

        # The artifact sits next to the desilike checkout (on NERSC it lives under the
        # default base_dir, Installer().install_dir / 'ace-emulators').
        base_dir = self.emulator_base_dir.parent
        emulator_dir = base_dir / 'capse_mnuw0wacdm_250001'
        if not (emulator_dir / 'TT' / 'nn_setup.json').is_file():
            pytest.skip('capse_mnuw0wacdm_250001 not available')

        ellmax = 2500
        cosmo = ACECosmology(engine={'harmonic': 'capse_mnuw0wacdm_250001', 'background': 'ACE_mnuw0wacdm_ln10As_basis'},
                             base_dir=base_dir, fiducial='DESI',
                             requirements={'harmonic.lensed_cl': [{'ellmax': ellmax}]})
        pipe = build(cosmo)
        metadata = cosmo._emulator_metadata[str(emulator_dir)]
        assert metadata['inputs'] == ['logA', 'n_s', 'H0', 'omega_b', 'omega_cdm', 'tau_reio', 'm_ncdm', 'w0_fld', 'wa_fld']
        assert metadata['ellmax'] == 2999

        defaults = {param.name: param._value for param in get_params(cosmo)}
        point = {**defaults, 'w0_fld': -0.9, 'wa_fld': -0.3}
        pipe(point)
        cl_tt = np.asarray(cosmo.get_harmonic().lensed_cl(ellmax=ellmax)['tt'])

        import cosmoprimo.fiducial
        fiducial = cosmoprimo.fiducial.DESI(engine='camb')
        cosmo_camb = fiducial.clone(lensing=True, ellmax_cl=ellmax + 500, non_linear='mead', w0_fld=-0.9, wa_fld=-0.3)
        cl_ref = cosmo_camb.get_harmonic().lensed_cl(ellmax=ellmax)
        np.testing.assert_allclose(cl_tt[30:], cl_ref['tt'][30:], rtol=1e-2)

        # w0 sensitivity: shifting w0 changes the emulated Cl (atol=0: raw Cl are ~1e-10)
        pipe(defaults)
        cl_tt_fiducial = np.asarray(cosmo.get_harmonic().lensed_cl(ellmax=ellmax)['tt'])
        assert not np.allclose(cl_tt[2:], cl_tt_fiducial[2:], rtol=1e-4, atol=0.)

    def test_packaged_out_of_range(self, jaxace):
        """Parameters outside the packaged emulators' training ranges are reported by the
        ``ace_range`` Constraint (eager and jit), the results staying finite (evaluated at clipped
        inputs, no crash in downstream spline solves), and a warning flags priors wider than the
        training range at build time."""
        import warnings as _warnings
        import jax
        from desilike.base import build, get_params
        from desilike.theories.primordial_cosmology import ACECosmology

        k = np.geomspace(1e-3, 1., 20)
        z_test = 1.
        with _warnings.catch_warnings(record=True) as caught:
            _warnings.simplefilter('always')
            cosmo = ACECosmology(engine='ace', fiducial='DESI', requirements={
                'fourier.pk': [{'of': 'delta_cb', 'z': z_test, 'k': k}],
                'fourier.pk_now': [{'of': 'delta_cb', 'engine': 'peakaverage', 'z': z_test, 'k': k}],
                'harmonic.lensed_cl': [{'ellmax': 100}],
            })
            pipe = build(cosmo)
        # h prior [0.1, 10] etc. extend beyond the training ranges: warned at build.
        assert any('training range' in str(warning.message) for warning in caught)

        defaults = {param.name: param._value for param in get_params(cosmo)}

        def run(params):
            pipe(params)
            return (cosmo.get('fourier.pk', of='delta_cb', z=z_test, k=k),
                    cosmo.get('fourier.pk_now', of='delta_cb', engine='peakaverage', z=z_test, k=k),
                    cosmo.get('harmonic.lensed_cl', ellmax=100)['tt'])

        from desilike.base import get_params
        results = run(defaults)
        assert all(np.all(np.isfinite(np.asarray(result))) for result in results)
        assert float(np.asarray(cosmo.training_range.value)) == 0.
        results = run({**defaults, 'h': 3.})  # far outside the ACE training range: finite, flagged
        assert all(np.all(np.isfinite(np.asarray(result))) for result in results)
        assert float(np.asarray(cosmo.training_range.value)) > 0.
        assert get_params(cosmo, filter='constraint').names() == ['ace_range']
        # n_s far outside: the BAO filter of pk_now takes the clipped cosmology, whose Eisenstein-Hu
        # reference matches the emulated pk; with the raw n_s it returned NaN from n_s ~ 2.4
        for n_s in [3., -1.]:
            results = run({**defaults, 'n_s': n_s})
            assert all(np.all(np.isfinite(np.asarray(result))) for result in results)
            assert float(np.asarray(cosmo.training_range.value)) > 0.

        # jit path, through a downstream consumer (results must be read off a pipeline output,
        # not off cosmo._results, which lives inside the compiled pipe's own trace)
        from desilike.theories.galaxy_clustering.template import DirectSpectrum2Template
        template = DirectSpectrum2Template(z=z_test, fiducial='DESI', cosmo=ACECosmology(engine='ace', fiducial='DESI'))
        graph_template = build(template)
        pipe_template = jax.jit(lambda params: graph_template(params, return_derived=True))
        defaults = {param.name: param._value for param in get_params(template)}
        value, derived = pipe_template(defaults)
        assert np.all(np.isfinite(np.asarray(value))) and float(derived['ace_range']) == 0.
        value, derived = pipe_template({**defaults, 'h': 3.})
        assert np.all(np.isfinite(np.asarray(value))) and float(derived['ace_range']) > 0.

    def test_linear_constraint_parsing(self):
        """Declared linear training-domain cuts of Capse-style emulators are parsed for the guard."""
        from desilike.theories.primordial_cosmology import _parse_linear_constraint
        assert _parse_linear_constraint('w0 + wa < -0.5') == (['w0_fld', 'wa_fld'], -0.5)
        assert _parse_linear_constraint('w0+wa<=0') == (['w0_fld', 'wa_fld'], 0.)
        assert _parse_linear_constraint('w0 * wa < 1') is None
        assert _parse_linear_constraint('w0 + unknown < 1') is None

    def test_w0wa_linear_cut(self, jaxace):
        """The 'w0 + wa < -0.5' cut of the 20k Capse set enters ``ace_range``: zero inside, the
        excess over -0.5 outside, while every per-parameter range is satisfied."""
        from desilike.base import build, get_params
        from desilike.theories.primordial_cosmology import ACECosmology
        # the w0waCDM, mnu engine set with the 20k Capse Cl networks
        engine = {'background': 'ACE_mnuw0wacdm_ln10As_basis', 'fourier': 'mnuw0wacdm_class',
                  'harmonic': 'capse_mnuw0wacdm_20k_hybrid_ee_20260831'}
        try:
            cosmo = ACECosmology(engine=engine, fiducial='DESI', requirements={'harmonic.lensed_cl': [{'ellmax': 100}]})
            pipe = build(cosmo)
        except (FileNotFoundError, ValueError, KeyError) as exc:
            pytest.skip(f'20k Capse set not available: {exc}')
        assert cosmo._linear_constraints == [(['w0_fld', 'wa_fld'], -0.5, (1., 1.))]
        defaults = {param.name: param._value for param in get_params(cosmo)}
        pipe({**defaults, 'w0_fld': -1., 'wa_fld': 0.3})        # w0 + wa = -0.7: inside
        assert float(np.asarray(cosmo.training_range.value)) == 0.
        # the set has a BB network: the lensing B modes are served, positive
        lensed = cosmo.get_harmonic().lensed_cl(ellmax=100)
        assert set(lensed) == {'tt', 'ee', 'bb', 'te'} and np.all(np.asarray(lensed['bb'])[10:] > 0.)
        pipe({**defaults, 'w0_fld': -0.6, 'wa_fld': 0.})        # w0 + wa = -0.6: inside
        assert float(np.asarray(cosmo.training_range.value)) == 0.
        pipe({**defaults, 'w0_fld': -0.4, 'wa_fld': 0.})        # w0 + wa = -0.4: 0.1 over the cut
        assert np.allclose(float(np.asarray(cosmo.training_range.value)), 0.1)

    def test_training_ranges_accepts_a_cosmology(self, jaxace):
        """A cosmology can be handed over directly, so no caller has to branch on how far it got.

        Before a build nothing is loaded, so the answer comes from the engine spec the instance
        was constructed with; after build it is what the instance actually enforces. The two
        agree here because the same engine is loaded either way -- what matters is that the
        caller does not have to know which case it is in.
        """
        from desilike.theories.primordial_cosmology import ACECosmology, CosmoprimoCosmology

        declared = ACECosmology.training_ranges(engine='ace')
        cosmology = ACECosmology(engine='ace', requirements={'fourier.sigma8_z': [{'of': 'delta_cb', 'z': 0.}]})
        # Uncompiled: falls back to the declared spec, and reads `base_dir`/`engine` off `_init`.
        assert ACECosmology.training_ranges(engine=cosmology) == declared

        # Compiled: the ranges the out-of-range guard enforces. The 'cosmo' basis drops the
        # networks' native `H0`, which the guard itself keeps alongside `h`.
        from desilike.base import build
        build(cosmology)()
        enforced = ACECosmology.training_ranges(engine=cosmology)
        assert enforced and 'H0' not in enforced
        assert 'H0' in cosmology._param_clip_ranges and 'h' in cosmology._param_clip_ranges

        # Any cosmology may be passed: one without packaged emulators declares no ranges.
        assert ACECosmology.training_ranges(engine=CosmoprimoCosmology()) == {}

    def test_truncate_priors(self):
        """truncate_priors intersects the priors with the packaged emulators' training ranges
        (H0 ranges applied to h, scaled by 1/100), leaves non-matching priors and distribution
        attrs untouched, and returns the collection for chaining."""
        from desilike import Parameter, VariableCollection
        from desilike.theories.primordial_cosmology import ACECosmology

        params = VariableCollection()
        params.set(Parameter('h', value=0.6736, prior=dict(limits=[0.1, 10.])))
        params.set(Parameter('omega_cdm', value=0.12, prior=dict(limits=[0.01, 0.99])))
        params.set(Parameter('n_s', value=0.9649, prior=dict(dist='norm', loc=0.9649, scale=0.042)))
        params.set(Parameter('m_ncdm', value=0.06, prior=dict(limits=[0., 0.3])))  # already narrower than the training range
        params.set(Parameter('Omega_m', value=0.31, prior=dict(limits=[0.01, 0.99])))  # not an emulator input

        # training_ranges: intersected across the packaged set; the 'cosmo' basis (default)
        # reports H0 as h (/100), the 'emulator' basis keeps the networks' native names.
        ranges = ACECosmology.training_ranges(engine='ace')
        assert ranges['h'] == (0.5, 0.9) and 'H0' not in ranges
        assert ranges['omega_cdm'] == (0.08, 0.18)
        ranges_emulator = ACECosmology.training_ranges(engine='ace', basis='emulator')
        assert ranges_emulator['H0'] == (50., 90.) and 'h' not in ranges_emulator
        assert ACECosmology.training_ranges(engine='does_not_exist') == {}
        with pytest.raises(ValueError, match='basis'):
            ACECosmology.training_ranges(engine='ace', basis='unknown')

        returned = ACECosmology.truncate_priors(params, engine='ace')
        assert returned is params
        # jaxace/jaxmapse training box: H0 in (50, 90) -> h in (0.5, 0.9); omega_cdm in (0.08, 0.18).
        assert params['h'].prior.limits == (0.5, 0.9)
        assert params['omega_cdm'].prior.limits == (0.08, 0.18)
        # Gaussian prior keeps its distribution and attrs, gains the training-range limits
        # (n_s in (0.8, 1.1) from jaxace, tightened by the camb_lcdm Cl emulator).
        assert params['n_s'].prior.dist == 'norm' and params['n_s'].prior.attrs['loc'] == 0.9649
        assert params['n_s'].prior.limits[0] >= 0.8 and params['n_s'].prior.limits[1] <= 1.1
        # Narrower existing limits and non-emulator-input parameters are untouched.
        assert params['m_ncdm'].prior.limits == (0., 0.3)
        assert params['Omega_m'].prior.limits == (0.01, 0.99)

        # Non-packaged engine names (no training ranges known) leave everything untouched.
        params = VariableCollection()
        params.set(Parameter('h', value=0.6736, prior=dict(limits=[0.1, 10.])))
        ACECosmology.truncate_priors(params, engine='does_not_exist')
        assert params['h'].prior.limits == (0.1, 10.)

    def test_packaged_direct_template(self, jaxace):
        """DirectSpectrum2Template(cosmo=ACECosmology(engine='ace')) compiles and runs as pure
        JAX: qpar = qper = 1 and f consistent between fk, f0 and fsigma8 / sigma8 at the
        fiducial, with finite gradients with respect to cosmological parameters."""
        import jax
        from desilike.base import build, get_params
        from desilike.theories.primordial_cosmology import ACECosmology
        from desilike.theories.galaxy_clustering.template import DirectSpectrum2Template

        cosmo = ACECosmology(engine='ace', fiducial='DESI')
        template = DirectSpectrum2Template(z=0.8, fiducial='DESI', cosmo=cosmo)
        pipe = build(template)
        defaults = {param.name: param._value for param in get_params(template)}
        pipe(defaults)
        assert np.isclose(float(template.qpar), 1., atol=5e-3)
        assert np.isclose(float(template.qper), 1., atol=5e-3)
        f = float(template.fsigma8 / template.sigma8)
        np.testing.assert_allclose(np.asarray(template.fk), f, rtol=1e-6)
        assert np.isclose(float(template.f0), f, rtol=1e-6)
        assert np.all(np.isfinite(np.asarray(template.pk_dd)))

        # differentiability: d(sum pk_dd)/d(logA) is finite and positive
        grad = jax.grad(lambda p: jax.numpy.sum(pipe(p)))(defaults)
        assert np.isfinite(float(grad['logA'])) and float(grad['logA']) > 0.

    def test_fiducial_from_calculator(self, jaxace, ace_emulator_dir):
        """_get_fiducial(name, calculator=cosmo) re-runs cosmo's own pipeline at the named
        fiducial's parameter values (cosmoprimo-recognized ones only, e.g. h, omega_cdm, ...),
        keeps cosmo's own extra/nuisance params (mu1, Sigma1, ...) unchanged, and returns an
        ACECosmology reflecting the fiducial point (note: not necessarily cosmo itself, since
        the value travels back through the compiled graph's JAX pytree tree_flatten/unflatten
        machinery, which reconstructs a fresh-but-value-equal instance)."""
        import cosmoprimo
        from desilike.base import build, get_params
        from desilike.parameter import Parameter
        from desilike.theories.primordial_cosmology import ACECosmology, _get_fiducial

        cosmo = ACECosmology(engine='isitgr', base_dir=self.emulator_base_dir, fiducial='DESI')
        params = get_params(cosmo)
        for name in ['mu1', 'mu2', 'mu3', 'mu4', 'Sigma1', 'Sigma2', 'Sigma3', 'Sigma4']:
            params.set(Parameter(name, value=1.0, ref={'dist': 'norm', 'loc': 1.0, 'scale': 0.1},
                                  fixed=True, prior={'dist': 'uniform', 'limits': [-3., 3.]}))
        cosmo.update(params=params, requirements={'background.comoving_transverse_distance': [{'z': 0.1}]})
        build(cosmo)()

        cosmo2 = _get_fiducial('DESI', calculator=cosmo)
        assert isinstance(cosmo2, ACECosmology)

        desi = cosmoprimo.fiducial.DESI()
        assert np.isclose(cosmo2._param_values['h'], desi['h'])
        assert np.isclose(cosmo2._param_values['mu1'], 1.0)  # extra param kept unchanged

        result = cosmo2.get_background().comoving_transverse_distance(z=0.1)
        np.testing.assert_allclose(result, cosmo.get('background.comoving_transverse_distance', z=0.1))


# Custom emulator leaves on tiny networks with zero weights, whose postprocessing returns a known function of the
# inputs: what is tested is the plumbing (input order, reshaping, interpolation, derived rows, ranges), exactly.
_Z_GRID = np.expm1(np.linspace(0., np.log1p(55.), 200))
_K_GRID = np.geomspace(1e-4, 10., 200)
_RANGES = {'z': (0., 3.), 'logA': (2.9, 3.2), 'n_s': (0.94, 1.), 'H0': (60., 78.), 'omega_b': (0.0215, 0.0235),
           'omega_cdm': (0.03, 0.18), 'beta': (-0.5, 0.5), 'omega_cdm_early': (0.10, 0.14), 'w0_fld': (-1., 0.), 'wp': (0., 3.)}
_BACKGROUND = ['background.efunc', 'background.comoving_transverse_distance', 'background.Omega_cdm', 'background.Omega_de', 'background.growth_rate']
_TABLE_SOURCE = '''
import jax.numpy as jnp


def rows(input_params, z):
    H0, omega_b, omega_cdm, beta = input_params
    Omega_m = (omega_b + omega_cdm) / (H0 / 100.)**2
    efunc = jnp.sqrt(Omega_m * (1. + z)**3 + 1. - Omega_m) * (1. + 0.01 * beta)
    return jnp.stack([efunc, 3000. * z / (1. + 0.3 * z) * (1. - 0.1 * beta), Omega_m * (1. + z)**3 / efunc**2,
                      (1. - Omega_m) / efunc**2, 0.5 + 0.1 * beta + 0. * z])


def postprocessing(input_params, output, emu):
    return jnp.ravel(rows(input_params, jnp.expm1(jnp.linspace(0., jnp.log1p(55.), 200))))
'''
_PK_SOURCE = '''
import jax.numpy as jnp


def postprocessing(input_params, output, D, emu):
    assert D is None  # the leaf declares 'growth': false
    logA, n_s, H0, omega_b, omega_cdm, beta = input_params
    k = emu.k_grid
    return jnp.exp(logA) * 1e3 * k**n_s / (1. + (k / 0.02)**2)**1.5 * (1. + beta)
'''


def _write_leaf(leaf_dir, inputs, outputs, n_output, postprocessing, z_grid=None, k_grid=None, **description):
    import json
    leaf_dir.mkdir(parents=True)
    nn_setup = {'n_input_features': len(inputs), 'n_output_features': n_output, 'n_hidden_layers': 1,
                'layers': {'layer_1': {'n_neurons': 2, 'activation_function': 'tanh'}},
                'emulator_description': {'input': inputs, 'output': outputs, **description}}
    (leaf_dir / 'nn_setup.json').write_text(json.dumps(nn_setup))
    np.save(leaf_dir / 'weights.npy', np.zeros(len(inputs) * 2 + 2 + 2 * n_output + n_output))
    np.save(leaf_dir / 'inminmax.npy', np.array([_RANGES[name] for name in inputs]))
    np.save(leaf_dir / 'outminmax.npy', np.tile([0., 1.], (n_output, 1)))
    (leaf_dir / 'postprocessing.py').write_text(postprocessing)
    if z_grid is not None:
        np.save(leaf_dir / 'z.npy', z_grid)
    if k_grid is not None:
        np.save(leaf_dir / 'k.npy', k_grid)
        (leaf_dir / 'preprocessing.py').write_text('def preprocessing(input_params):\n    return input_params\n')


@pytest.fixture
def ide_emulator_dir(tmp_path):
    """An IDE-like custom set: a background table, rs_drag, the linear pk; and, apart, a scalar leaf with z as input."""
    background = ['H0', 'omega_b', 'omega_cdm', 'beta']
    _write_leaf(tmp_path / 'ide' / 'background', background, _BACKGROUND, len(_BACKGROUND) * len(_Z_GRID), _TABLE_SOURCE, z_grid=_Z_GRID)
    _write_leaf(tmp_path / 'ide' / 'rdrag', background, ['thermodynamics.rs_drag'], 1,
                'import jax.numpy as jnp\n\ndef postprocessing(input_params, output, emu):\n    return jnp.array([1000. * input_params[1] + input_params[3]])\n')
    for name, output in [('pk_cb', 'fourier.pk.delta_cb.delta_cb'), ('pk_now', 'fourier.pk_now.delta_cb.delta_cb')]:
        _write_leaf(tmp_path / 'ide' / name, ['z', 'logA', 'n_s', 'H0', 'omega_b', 'omega_cdm', 'beta'], [output],
                    len(_K_GRID), _PK_SOURCE, k_grid=_K_GRID, growth=False)
    # per-sample postprocessing (as the isitgr 'scalars' leaf): a batched call would mix samples up
    _write_leaf(tmp_path / 'scalars' / 'sigma8', ['z', 'H0', 'beta'], ['fourier.sigma8_z.delta_cb.delta_cb'], 3,
                'import jax.numpy as jnp\n\ndef postprocessing(input_params, output, emu):\n    return jnp.array([input_params[0] + 10. * input_params[2], 0., 0.])[:1]\n')
    return tmp_path


class TestACECosmologyCustomLeaves:

    def _cosmology(self, base_dir, engine='ide', beta=0.1, **kwargs):
        from desilike.base import get_params
        from desilike.parameter import Parameter
        from desilike.theories.primordial_cosmology import ACECosmology

        cosmo = ACECosmology(engine={'fourier': engine, 'background': engine}, base_dir=base_dir, fiducial='DESI')
        params = get_params(cosmo)
        params.set(Parameter('beta', value=beta, prior={'dist': 'uniform', 'limits': [-1., 1.]}))
        cosmo.update(params=params, **kwargs)
        return cosmo

    def _run(self, base_dir, requirements, engine='ide', beta=0.1):
        from desilike.base import build, get_params

        cosmo = self._cosmology(base_dir, engine=engine, beta=beta, requirements=requirements)
        pipe = build(cosmo)
        values = {param.name: float(param._value) for param in get_params(cosmo)}
        pipe(values)
        return cosmo, values

    def test_table(self, jaxace, ide_emulator_dir):
        """Each background row at the requested z (cubic in ln(1 + z) on the leaf's grid), Omega_b from E, and z beyond the grid refused."""
        z = np.array([0.3, 1.2, 51.03])
        requirements = {name: [{'z': z}] for name in _BACKGROUND + ['background.Omega_b']}
        cosmo, values = self._run(ide_emulator_dir, requirements)
        namespace = {}
        exec(_TABLE_SOURCE, namespace)
        h = values['h']
        expected = np.asarray(namespace['rows'](np.array([100. * h, values['omega_b'], values['omega_cdm'], values['beta']]), z))
        for name, row in zip(_BACKGROUND, expected):  # interpolation error: 3e-6 for Omega_de ~ (1 + z)^-3 at z = 51
            np.testing.assert_allclose(cosmo.get(name, z=z), row, rtol=1e-5, err_msg=name)
        np.testing.assert_allclose(cosmo.get('background.Omega_b', z=z), values['omega_b'] * (1. + z)**3 / (h * expected[0])**2, rtol=1e-5)
        with pytest.raises(ValueError, match='beyond the emulator training range'):
            self._run(ide_emulator_dir, {'background.efunc': [{'z': 60.}]})

    def test_table_distances(self, jaxace, ide_emulator_dir):
        """At a coupled point, D_L = (1 + z) D_M and D_C = D_M (flat) come from the background table, not from the uncoupled analytic
        background (cosmoprimo / jaxace); what the table cannot serve (the growth factor) raises, and so does D_C unless Omega_k is
        fixed at 0."""
        from desilike.base import build, get_params

        z = np.array([0.3, 1.2, 2.3])
        names = ['background.comoving_transverse_distance', 'background.luminosity_distance', 'background.comoving_radial_distance']
        cosmo, values = self._run(ide_emulator_dir, {name: [{'z': z}] for name in names}, beta=0.3)
        namespace = {}
        exec(_TABLE_SOURCE, namespace)
        distance = np.asarray(namespace['rows'](np.array([100. * values['h'], values['omega_b'], values['omega_cdm'], 0.3]), z))[1]
        np.testing.assert_allclose(cosmo.get('background.comoving_transverse_distance', z=z), distance, rtol=1e-5)
        np.testing.assert_allclose(cosmo.get('background.luminosity_distance', z=z), (1. + z) * distance, rtol=1e-5)
        np.testing.assert_allclose(cosmo.get('background.comoving_radial_distance', z=z), distance, rtol=1e-5)
        with pytest.raises(NotImplementedError, match=r'background\.growth_factor is not served by the custom background table'):
            self._run(ide_emulator_dir, {'background.growth_factor': [{'z': z}]})
        for update in ({'fixed': False}, {'value': 0.01}):
            cosmo = self._cosmology(ide_emulator_dir, requirements={'background.comoving_radial_distance': [{'z': z}]})
            params = get_params(cosmo)
            params['Omega_k'].update(**update)
            cosmo.update(params=params)
            with pytest.raises(ValueError, match=r'comoving_radial_distance.*flat'):
                build(cosmo)

    def test_table_low_z(self, jaxace, ide_emulator_dir):
        """In the table's first z interval (0 to 0.0204 on the isitide grid), D_M and D_L = (1 + z) D_M follow the row to 1e-5: a
        local ('cubic') spline erred there by 1e-3 at z = 0.01 (B-072)."""
        z = np.array([0.003, 0.005, 0.0075, 0.01, 0.015, 0.02])
        names = ['background.comoving_transverse_distance', 'background.luminosity_distance']
        cosmo, values = self._run(ide_emulator_dir, {name: [{'z': z}] for name in names}, beta=0.3)
        namespace = {}
        exec(_TABLE_SOURCE, namespace)
        distance = np.asarray(namespace['rows'](np.array([100. * values['h'], values['omega_b'], values['omega_cdm'], 0.3]), z))[1]
        np.testing.assert_allclose(cosmo.get('background.comoving_transverse_distance', z=z), distance, rtol=1e-5)
        np.testing.assert_allclose(cosmo.get('background.luminosity_distance', z=z), (1. + z) * distance, rtol=1e-5)

    def test_table_comoving_radial_distance_curvature(self, jaxace, ide_emulator_dir):
        """D_C = D_M of the table needs a flat cosmology whatever carries Omega_k: a namespaced parameter (found by basename) or, with no
        Omega_k parameter, the cosmology's own, its fiducial's."""
        from cosmoprimo.fiducial import DESI
        from desilike.base import build, get_params
        from desilike.parameter import Parameter, VariableCollection
        from desilike.theories.primordial_cosmology import ACECosmology

        def cosmology(fiducial='DESI', omega_k=None):
            cosmo = ACECosmology(engine={'fourier': 'ide', 'background': 'ide'}, base_dir=ide_emulator_dir, fiducial=fiducial)
            params = VariableCollection([param for param in get_params(cosmo) if param.basename != 'Omega_k'])
            params.set(Parameter('beta', value=0.1, prior={'dist': 'uniform', 'limits': [-0.5, 0.5]}))
            if omega_k is not None:
                params.set(Parameter('Omega_k', namespace='cosmo', value=omega_k, fixed=True))
            cosmo.update(params=params, requirements={'background.comoving_radial_distance': [{'z': np.array([0.3, 1.2])}]})
            return cosmo

        for cosmo in (cosmology(omega_k=0.01), cosmology(fiducial=DESI(Omega_k=0.01))):
            with pytest.raises(ValueError, match=r'comoving_radial_distance.*flat'):
                build(cosmo)
        for cosmo in (cosmology(omega_k=0.), cosmology()):
            pipe = build(cosmo)
            pipe({param.name: float(param._value) for param in get_params(cosmo)})
            assert np.all(np.isfinite(cosmo.get('background.comoving_radial_distance', z=np.array([0.3, 1.2]))))

    def test_rs_drag(self, jaxace, ide_emulator_dir):
        """A scalar leaf without z: the requested output, with or without z."""
        cosmo, values = self._run(ide_emulator_dir, {'thermodynamics.rs_drag': None})
        assert np.isclose(cosmo.get('thermodynamics.rs_drag'), 1000. * values['omega_b'] + values['beta'])

    def test_scalar_with_z(self, jaxace, ide_emulator_dir):
        """One sample per network call, in the right input order, whatever the shape of z."""
        z = np.array([0.5, 1., 2.])
        cosmo, values = self._run(ide_emulator_dir, {'fourier.sigma8_z': [{'of': 'delta_cb', 'z': z}, {'of': 'delta_cb', 'z': 0.7}]}, engine='scalars')
        np.testing.assert_allclose(cosmo.get('fourier.sigma8_z', of='delta_cb', z=z), z + 10. * values['beta'])
        assert np.isclose(cosmo.get('fourier.sigma8_z', of='delta_cb', z=0.7), 0.7 + 10. * values['beta'])

    def test_pk(self, jaxace, ide_emulator_dir):
        """The pk leaf without the growth factor; sigma8_z as the top-hat integral of its pk."""
        from desilike.theories.primordial_cosmology import _sigma_tophat
        k = np.geomspace(1e-3, 1., 50)
        cosmo, values = self._run(ide_emulator_dir, {'fourier.pk': [{'of': 'delta_cb', 'z': 1., 'k': k}],
                                                     'fourier.sigma8_z': [{'of': 'delta_cb', 'z': 1.}]})
        amplitude = np.exp(values['logA']) * 1e3 * (1. + values['beta'])
        pk = lambda k: amplitude * k**values['n_s'] / (1. + (k / 0.02)**2)**1.5
        np.testing.assert_allclose(cosmo.get('fourier.pk', of='delta_cb', z=1., k=k), pk(k), rtol=1e-4)  # 3e-5: interpolation in log k at the turnover
        assert np.isclose(cosmo.get('fourier.sigma8_z', of='delta_cb', z=1.), _sigma_tophat(_K_GRID, pk(_K_GRID), 8.), rtol=1e-10)

    def test_ranges(self, jaxace, ide_emulator_dir):
        """Custom leaves' training ranges: reported, and enforced -- an out-of-range beta is clipped and violates ace_range."""
        from desilike.theories.primordial_cosmology import ACECosmology
        ranges = ACECosmology.training_ranges(engine={'fourier': 'ide', 'background': 'ide'}, base_dir=ide_emulator_dir)
        assert ranges['beta'] == _RANGES['beta'] and np.allclose(ranges['h'], (0.6, 0.78))
        with pytest.warns(UserWarning, match="'beta' prior range"):
            cosmo, values = self._run(ide_emulator_dir, {'background.growth_rate': [{'z': 1.}]}, beta=0.8)
        assert np.isclose(cosmo.get('background.growth_rate', z=1.), 0.5 + 0.1 * 0.5)
        assert float(cosmo.training_range.value) > 0.

    def test_blind_fallback_warns(self, jaxace, ide_emulator_dir):
        """Without a background table, a requirement no emulator serves falls back on cosmoprimo, which ignores beta -- and says so."""
        with pytest.warns(UserWarning, match=r"background.luminosity_distance is not served by any emulator.*\['beta'\]"):
            self._run(ide_emulator_dir, {'background.luminosity_distance': [{'z': 1.}], 'background.efunc': [{'z': 1.}]}, engine='scalars')

    def test_missing_engine_raises(self, jaxace, ide_emulator_dir):
        """An engine that is neither a directory under base_dir nor a packaged emulator raises, rather than falling back on cosmoprimo."""
        with pytest.raises(ValueError, match="'missing' is neither a directory"):
            self._run(ide_emulator_dir, {'background.efunc': [{'z': 1.}]}, engine='missing')

    def test_template_growth_mode(self, jaxace, ide_emulator_dir):
        """growth_mode='auto' is 'background' for a cosmology with beta, whatever its engine, so f is the emulated growth rate."""
        from desilike.base import build, get_params
        from desilike.theories.galaxy_clustering import DirectSpectrum2Template
        from desilike.theories.galaxy_clustering.template import _resolve_growth_mode
        from desilike.theories.primordial_cosmology import ACECosmology

        assert _resolve_growth_mode('auto', 'ide', cosmo=ACECosmology(engine={'background': 'ide'}, base_dir=ide_emulator_dir)) == 'ptt_pk'
        template = DirectSpectrum2Template(z=1., cosmo=self._cosmology(ide_emulator_dir))
        assert template._growth_mode == 'background'
        pipe = build(template, output=lambda: template)
        result = pipe({param.name: float(param._value) for param in get_params(template)})
        assert np.isclose(result.f, 0.5 + 0.1 * 0.1)

    @pytest.mark.parametrize('growth_mode', ['background', 'auto'])
    def test_scaling_scalars_growth_mode(self, jaxace, ide_emulator_dir, growth_mode):
        """ScalingScalars in growth_mode 'background' ('auto' with beta) asks no theta_cb, which an IDE cosmology on custom networks does
        not serve: it builds, with f the table's growth rate and fsigma8 = f sigma8."""
        from desilike.base import build, get_params
        from desilike.theories.galaxy_clustering.template import ScalingScalars

        scalars = ScalingScalars(z=1., cosmo=self._cosmology(ide_emulator_dir), growth_mode=growth_mode)
        assert scalars._growth_mode == 'background'
        pipe = build(scalars, output=lambda: scalars)
        result = pipe({param.name: float(param._value) for param in get_params(scalars)})
        assert np.isclose(result.f, 0.5 + 0.1 * 0.1)
        assert np.isclose(result.fsigma8, result.f * result.sigma8, rtol=1e-12)

    @pytest.mark.parametrize('growth_mode', ['background', 'auto'])
    def test_shapefit_theory_growth_mode(self, jaxace, ide_emulator_dir, growth_mode):
        """ShapeFitTheory in growth_mode 'background' ('auto' with beta) asks no theta_cb: it builds on an IDE cosmology on custom networks,
        with f the table's growth rate in f sqrt(A_p)."""
        from desilike.base import build, get_params
        from desilike.theories.galaxy_clustering.template import ShapeFitTheory

        theory = ShapeFitTheory(z=1., cosmo=self._cosmology(ide_emulator_dir), growth_mode=growth_mode)
        assert theory._growth_mode == 'background'
        pipe = build(theory, output=lambda: theory)
        result = pipe({param.name: float(param._value) for param in get_params(theory)})
        assert np.isclose(result.f_sqrt_Ap, (0.5 + 0.1 * 0.1) * result.Ap**0.5, rtol=1e-12)
        assert np.isfinite(result.dm) and np.isfinite(result.df)

    def test_thaw_beyond_cpl(self, jaxace, ide_emulator_dir):
        """A thawing model's w0_fld (wa_fld = 0, w(a) built from w0, wp: not CPL) up to 1 is in the training box: the networks get it and
        are served, outside jit and inside, rather than the analytic cosmology refusing w0 + wa > 1/3 (B-080); what that analytic,
        uncoupled CPL cosmology would compute in the model's stead (age, z_star) raises at build."""
        import jax
        from desilike.base import build, get_params
        from desilike.parameter import Parameter
        from desilike.theories.primordial_cosmology import ACECosmology

        inputs = ['H0', 'omega_b', 'omega_cdm', 'beta', 'w0_fld', 'wp']
        source = ('import jax.numpy as jnp\n\ndef postprocessing(input_params, output, emu):\n'
                  '    return jnp.array([1000. * input_params[1] + input_params[3] + 0.1 * input_params[4] + 0.01 * input_params[5]])\n')
        _write_leaf(ide_emulator_dir / 'thaw' / 'rdrag', inputs, ['thermodynamics.rs_drag'], 1, source)
        _write_leaf(ide_emulator_dir / 'thaw' / 'background', ['H0', 'omega_b', 'omega_cdm', 'beta'], _BACKGROUND, len(_BACKGROUND) * len(_Z_GRID),
                    _TABLE_SOURCE, z_grid=_Z_GRID)
        in_minmax = np.load(ide_emulator_dir / 'thaw' / 'rdrag' / 'inminmax.npy')
        in_minmax[inputs.index('w0_fld')] = (-1., 1.)  # the thaw box (camb/isitide_config.sh)
        np.save(ide_emulator_dir / 'thaw' / 'rdrag' / 'inminmax.npy', in_minmax)

        def cosmology(requirements):
            cosmo = ACECosmology(engine={'background': 'thaw'}, base_dir=ide_emulator_dir, fiducial='DESI')
            params = get_params(cosmo)
            params.set(Parameter('beta', value=0.1, prior={'dist': 'uniform', 'limits': [-0.5, 0.5]}))
            params.set(Parameter('wp', value=1., prior={'dist': 'uniform', 'limits': [0., 3.]}))
            params['w0_fld'].update(fixed=False, prior={'dist': 'uniform', 'limits': [-1., 1.]})
            cosmo.update(params=params, requirements=requirements)
            return cosmo

        cosmo = cosmology({'thermodynamics.rs_drag': None, 'background.efunc': [{'z': 1.}]})
        pipe = build(cosmo, output=lambda: (cosmo.get('thermodynamics.rs_drag'), cosmo.get('background.efunc', z=1.), cosmo.training_range.value))
        values = {param.name: float(param._value) for param in get_params(cosmo)} | {'w0_fld': 0.6, 'wp': 2.}
        expected = 1000. * values['omega_b'] + 0.1 + 0.06 + 0.02
        for evaluate in (pipe, jax.jit(pipe)):
            rs_drag, efunc, violation = map(float, evaluate(values))
            assert np.isclose(rs_drag, expected, rtol=1e-12) and np.isfinite(efunc) and violation == 0.
        for method_key in ['background.age', 'thermodynamics.z_star']:
            with pytest.raises(NotImplementedError, match=f"{method_key}.*not the model's"):
                build(cosmology({method_key: None}))

    def test_ide_table_input_conversions(self, jaxace, ide_emulator_dir):
        """Under a custom IDE table (B-080), params.* that do not depend on the dark-energy history (Omega_k, N_eff, m_ncdm_tot, ..., e.g.
        for the angular spectra's curvature) are the analytic conversion's, at the cosmology's values, even when they are not parameters;
        theta_MC_100, which integrates the background, raises."""
        from cosmoprimo.fiducial import DESI
        from desilike.base import build, get_params
        from desilike.parameter import Parameter, VariableCollection
        from desilike.theories.primordial_cosmology import ACECosmology

        def cosmology(requirements):
            cosmo = ACECosmology(engine={'fourier': 'ide', 'background': 'ide'}, base_dir=ide_emulator_dir, fiducial='DESI')
            params = VariableCollection([param for param in get_params(cosmo) if param.basename not in ('Omega_k', 'N_eff')])
            params.set(Parameter('beta', value=0.1, prior={'dist': 'uniform', 'limits': [-0.5, 0.5]}))
            cosmo.update(params=params, requirements=requirements)
            return cosmo

        names = ['Omega_k', 'N_eff', 'm_ncdm_tot', 'T_cmb', 'omega_ncdm_tot', 'omega_m']
        cosmo = cosmology({f'params.{name}': None for name in names})
        pipe = build(cosmo)
        pipe({param.name: float(param._value) for param in get_params(cosmo)})
        fiducial = DESI(engine='eisenstein_hu')
        for name in names:
            assert np.isclose(float(cosmo.get(f'params.{name}')), fiducial[name], rtol=1e-6), name
        with pytest.raises(NotImplementedError, match=r"params\.theta_MC_100.*not the model's"):
            build(cosmology({'params.theta_MC_100': None}))

    @pytest.mark.parametrize('engine', ['ide', 'scalars'])
    def test_theta_mc_100_not_ignored(self, jaxace, ide_emulator_dir, engine):
        """ACECosmology does not convert theta_MC_100 to h: sampled in place of h (or varied beside a fixed one) the networks got the
        fiducial's H0 whatever its value (B-084). It raises at build rather than being ignored; with h sampled it is not a parameter."""
        from desilike.base import build, get_params
        from desilike.parameter import Parameter, VariableCollection
        from desilike.theories.primordial_cosmology import ACECosmology

        def cosmology(swap):
            cosmo = ACECosmology(engine={'fourier': engine, 'background': engine}, base_dir=ide_emulator_dir, fiducial='DESI')
            params = VariableCollection([param for param in get_params(cosmo) if not (swap == 'replace' and param.basename == 'h')])
            params.set(Parameter('beta', value=0.1, prior={'dist': 'uniform', 'limits': [-0.5, 0.5]}))
            if swap is not None:
                if swap == 'beside':
                    params['h'].update(fixed=True)
                params.set(Parameter('theta_MC_100', value=1.0411, prior={'dist': 'uniform', 'limits': [1.03, 1.05]}))
            cosmo.update(params=params, requirements={'background.efunc': [{'z': 1.}]} if engine == 'ide' else {'fourier.sigma8_z': [{'of': 'delta_cb', 'z': 0.5}]})
            return cosmo

        for swap in ['replace', 'beside']:
            with pytest.raises(NotImplementedError, match='theta_MC_100'):
                build(cosmology(swap))
        build(cosmology(None))

    def test_ide_kernel_coefficients_gradient(self, jaxace, ide_emulator_dir):
        """IDEKernelCoefficients is a JAX node on an ACECosmology, so its gradients are autodiff (gradient-based samplers)."""
        pytest.importorskip('fkptjax')
        import jax
        from desilike.base import build, get_params
        from desilike.theories.galaxy_clustering.full_shape import IDEKernelCoefficients

        node = IDEKernelCoefficients(cosmo=self._cosmology(ide_emulator_dir), z=1.)
        pipe = build(node, output=lambda: node.ide.fQ)
        assert not node._is_external
        values = {param.name: float(param._value) for param in get_params(node)}
        fQ_of = lambda beta: pipe({**values, 'beta': beta})
        step = 1e-5
        np.testing.assert_allclose(jax.jit(jax.grad(fQ_of))(values['beta']), (fQ_of(values['beta'] + step) - fQ_of(values['beta'] - step)) / (2 * step), rtol=1e-5)

    def test_ide_kernel_coefficients_clipped_beta(self, jaxace, ide_emulator_dir):
        """IDEKernelCoefficients takes the clipped beta, as every leaf does: beyond the box the coefficients stop moving."""
        pytest.importorskip('fkptjax')
        from desilike.base import build, get_params
        from desilike.theories.galaxy_clustering.full_shape import IDEKernelCoefficients

        node = IDEKernelCoefficients(cosmo=self._cosmology(ide_emulator_dir), z=1.)
        pipe = build(node, output=lambda: node.ide.fQ)
        values = {param.name: float(param._value) for param in get_params(node)}
        assert np.isclose(pipe({**values, 'beta': 0.8}), pipe({**values, 'beta': 0.5}), rtol=1e-12)

    def test_derived_rs_drag(self, jaxace, ide_emulator_dir):
        """The derived rs_drag (asked of delta_cb) is served by a leaf declaring thermodynamics.rs_drag."""
        from desilike.base import build, get_params
        from desilike.parameter import Parameter
        from desilike.theories.primordial_cosmology import ACECosmology

        cosmo = ACECosmology(engine={'fourier': 'ide', 'background': 'ide'}, base_dir=ide_emulator_dir, fiducial='DESI')
        params = get_params(cosmo)
        params.set(Parameter('beta', value=0.1, prior={'dist': 'uniform', 'limits': [-0.5, 0.5]}))
        params.set(Parameter('rs_drag', value=0., derived=True))
        cosmo.update(params=params)
        pipe = build(cosmo)
        values = {param.name: float(param._value) for param in get_params(cosmo)}
        _, deriveds = pipe(values, return_derived=True)
        assert np.isclose(float(deriveds['rs_drag']), 1000. * values['omega_b'] + values['beta'])

    def test_derived_sigma8_m(self, jaxace, ide_emulator_dir):
        """The derived sigma8_m (total matter, z = 0) is served by a 'params.sigma8' leaf (CAMB's sigma8); other redshifts raise."""
        from desilike.base import build, get_params
        from desilike.parameter import Parameter
        from desilike.theories.primordial_cosmology import ACECosmology

        _write_leaf(ide_emulator_dir / 'ide' / 'sigma8', ['logA', 'n_s', 'H0', 'omega_b', 'omega_cdm', 'beta'], ['params.sigma8'], 1,
                    'import jax.numpy as jnp\n\ndef postprocessing(input_params, output, emu):\n    return jnp.array([0.8 + input_params[5]])\n')
        cosmo = ACECosmology(engine={'fourier': 'ide', 'background': 'ide'}, base_dir=ide_emulator_dir, fiducial='DESI')
        params = get_params(cosmo)
        params.set(Parameter('beta', value=0.1, prior={'dist': 'uniform', 'limits': [-0.5, 0.5]}))
        params.set(Parameter('sigma8_m', value=0., derived=True))
        cosmo.update(params=params)
        pipe = build(cosmo)
        values = {param.name: float(param._value) for param in get_params(cosmo)}
        _, deriveds = pipe(values, return_derived=True)
        assert np.isclose(float(deriveds['sigma8_m']), 0.8 + values['beta'], rtol=1e-12)
        with pytest.raises(ValueError, match='z = 0 only'):
            self._run(ide_emulator_dir, {'fourier.sigma8_z': [{'of': 'delta_m', 'z': 0.5}]})

    @pytest.mark.parametrize('inputs', [['z', 'H0', 'beta'], ['H0', 'beta']])
    def test_scalar_serving_delta_m(self, jaxace, ide_emulator_dir, inputs):
        """A scalar leaf serving sigma8_z of delta_m itself is not the sigma8_m route (params.sigma8, z = 0 only): served at z = 0.5, with
        z as an input or without (z-independent, as for any scalar leaf), as before that route."""
        postprocessing = ('import jax.numpy as jnp\n\ndef postprocessing(input_params, output, emu):\n'
                          f'    return jnp.array([{"input_params[0] + " if "z" in inputs else ""}10. * input_params[-1], 0., 0.])[:1]\n')
        _write_leaf(ide_emulator_dir / 'delta_m' / 'sigma8', inputs, ['fourier.sigma8_z.delta_m.delta_m'], 3, postprocessing)
        cosmo, values = self._run(ide_emulator_dir, {'fourier.sigma8_z': [{'of': 'delta_m', 'z': 0.5}]}, engine='delta_m')
        expected = (0.5 if 'z' in inputs else 0.) + 10. * values['beta']
        assert np.isclose(float(cosmo.get('fourier.sigma8_z', of='delta_m', z=0.5)), expected, rtol=1e-12)

    def test_pk_z_beyond_range(self, jaxace, ide_emulator_dir):
        """A pk leaf asked beyond the redshifts it was trained on raises, rather than extrapolating."""
        with pytest.raises(ValueError, match='beyond the emulator training range'):
            self._run(ide_emulator_dir, {'fourier.pk': [{'of': 'delta_cb', 'z': 3.5, 'k': np.geomspace(1e-3, 1., 5)}]})

    def test_weighted_linear_constraint(self, jaxace, ide_emulator_dir):
        """A custom leaf's weighted cut (sum of c * name < bound) is enforced: its excess is the ace_range violation."""
        background = ['H0', 'omega_b', 'omega_cdm', 'beta']
        cut = {'coefficients': {'beta': 1., 'omega_cdm': -2.}, 'bound': 0.}
        _write_leaf(ide_emulator_dir / 'cut' / 'rdrag', background, ['thermodynamics.rs_drag'], 1,
                    'def postprocessing(input_params, output, emu):\n    return output\n', linear_constraints=[cut])
        for beta in (0.1, 0.4):
            cosmo, values = self._run(ide_emulator_dir, {'thermodynamics.rs_drag': None}, engine='cut', beta=beta)
            assert np.isclose(float(cosmo.training_range.value), max(beta - 2. * values['omega_cdm'], 0.))

    # as generation writes it for IDEModel1 + w0 + wa: the fixed settings (m_ncdm, not desilike's 0.0599999), w0 / wa left to the parameters
    _EARLY_CDM = {'dark_energy_model': 'IDEModel1', 'z_e': 1100., 'T_cmb': 2.7255, 'N_eff': 3.044, 'num_massive_neutrinos': 1, 'm_ncdm': 0.06}
    _EARLY_SOURCE = 'import jax.numpy as jnp\n\ndef postprocessing(input_params, output, emu):\n    return jnp.array([input_params[2]])\n'

    def test_omega_cdm_early(self, jaxace, ide_emulator_dir):
        """Option B: a network taking omega_cdm_early gets it computed from the sampled omega_cdm (also as a derived parameter), clipped
        to its training range, whose excess is the ace_range violation; omega_cdm is not reported as an ignored parameter."""
        import warnings
        from desilike.base import build, get_params
        from desilike.parameter import Parameter
        from desilike.theories.ide_early_cdm import omega_cdm_early
        from desilike.theories.primordial_cosmology import ACECosmology

        _write_leaf(ide_emulator_dir / 'early' / 'rdrag', ['H0', 'omega_b', 'omega_cdm_early', 'beta'], ['thermodynamics.rs_drag'], 1,
                    self._EARLY_SOURCE, early_cdm=self._EARLY_CDM)
        cosmo = ACECosmology(engine={'background': 'early'}, base_dir=ide_emulator_dir, fiducial='DESI')
        params = get_params(cosmo)
        params.set(Parameter('beta', value=0.1, prior={'dist': 'uniform', 'limits': [-0.5, 0.5]}))
        params.set(Parameter('omega_cdm_early', value=0., derived=True))
        cosmo.update(params=params, requirements={'thermodynamics.rs_drag': None})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            pipe = build(cosmo)
        assert not [str(warning.message) for warning in caught if 'omega_cdm' in str(warning.message)]
        values = {param.name: float(param._value) for param in get_params(cosmo)}
        for omega_cdm in (0.12, 0.17):
            _, deriveds = pipe({**values, 'omega_cdm': omega_cdm}, return_derived=True)
            expected = float(omega_cdm_early(omega_cdm, values['omega_b'], values['h'], 0.1, w0=values['w0_fld'], wa=values['wa_fld'], **self._EARLY_CDM))
            clipped = min(expected, _RANGES['omega_cdm_early'][1])
            assert np.isclose(float(cosmo.get('thermodynamics.rs_drag')), clipped, rtol=1e-12)
            assert np.isclose(float(deriveds['omega_cdm_early']), clipped, rtol=1e-12)
            violation = max(expected - _RANGES['omega_cdm_early'][1], 0.) / np.diff(_RANGES['omega_cdm_early'])[0]
            assert np.isclose(float(cosmo.training_range.value), violation, rtol=1e-10, atol=1e-14)
        assert violation > 0.

    def test_omega_cdm_early_thaw_wp(self, jaxace, ide_emulator_dir):
        """Option B, thawing model with w_p free: omega_cdm_early takes the sampled wp, absent from the early_cdm settings."""
        from desilike.base import build, get_params
        from desilike.parameter import Parameter
        from desilike.theories.ide_early_cdm import omega_cdm_early
        from desilike.theories.primordial_cosmology import ACECosmology

        early_cdm = self._EARLY_CDM | {'dark_energy_model': 'IDEModel1thaw', 'wb': 0.5}
        _write_leaf(ide_emulator_dir / 'thaw' / 'rdrag', ['H0', 'omega_b', 'omega_cdm_early', 'beta', 'w0_fld', 'wp'], ['thermodynamics.rs_drag'], 1,
                    self._EARLY_SOURCE, early_cdm=early_cdm)
        cosmo = ACECosmology(engine={'background': 'thaw'}, base_dir=ide_emulator_dir, fiducial='DESI')
        params = get_params(cosmo)
        params.set(Parameter('beta', value=0.1, prior={'dist': 'uniform', 'limits': [-0.5, 0.5]}))
        params.set(Parameter('w0_fld', value=-0.5, prior={'dist': 'uniform', 'limits': [-1., 0.]}))
        params.set(Parameter('wp', value=1., prior={'dist': 'uniform', 'limits': [0., 3.]}))
        cosmo.update(params=params, requirements={'thermodynamics.rs_drag': None})
        pipe = build(cosmo)
        values = {param.name: float(param._value) for param in get_params(cosmo)}
        results = []
        for wp in (0.5, 2.):
            pipe({**values, 'wp': wp})
            expected = float(omega_cdm_early(values['omega_cdm'], values['omega_b'], values['h'], 0.1, w0=-0.5, wp=wp, **early_cdm))
            assert np.isclose(float(cosmo.get('thermodynamics.rs_drag')), expected, rtol=1e-12)
            results.append(expected)
        assert abs(results[1] / results[0] - 1.) > 1e-4

    def test_cmb_acoustic_priors(self, jaxace, ide_emulator_dir):
        """Option B: the CMB acoustic priors read theta_* from a 'params.theta_star' leaf, and omega_bc = omega_b + omega_cdm_early."""
        from desilike.base import build, get_params
        from desilike.likelihoods.cmb import CMBAcousticPriorsLikelihood
        from desilike.theories.ide_early_cdm import omega_cdm_early

        _write_leaf(ide_emulator_dir / 'early' / 'thetastar', ['H0', 'omega_b', 'omega_cdm_early', 'beta'], ['params.theta_star'], 1,
                    'import jax.numpy as jnp\n\ndef postprocessing(input_params, output, emu):\n    return jnp.array([0.01 + 0.001 * input_params[3]])\n',
                    early_cdm=self._EARLY_CDM)
        like = CMBAcousticPriorsLikelihood(cosmo=self._cosmology(ide_emulator_dir, engine='early', beta=0.1))
        pipe = build(like)
        pipe({param.name: param._value for param in get_params(like)})
        values = {param.name: float(param._value) for param in get_params(like.cosmo)}
        early = float(omega_cdm_early(values['omega_cdm'], values['omega_b'], values['h'], 0.1, w0=values['w0_fld'], wa=values['wa_fld'], **self._EARLY_CDM))
        assert abs(early / values['omega_cdm'] - 1.) > 0.01
        np.testing.assert_allclose(np.asarray(like.flattheory), [0.0101, values['omega_b'], values['omega_b'] + early], rtol=1e-12)

    def test_cmb_acoustic_priors_without_early_cdm(self, jaxace, ide_emulator_dir):
        """A set without an omega_cdm_early input: the CMB acoustic priors take omega_bc = omega_b + omega_cdm."""
        from desilike.base import build, get_params
        from desilike.likelihoods.cmb import CMBAcousticPriorsLikelihood
        from desilike.theories.primordial_cosmology import ACECosmology

        _write_leaf(ide_emulator_dir / 'lcdm' / 'thetastar', ['H0', 'omega_b', 'omega_cdm'], ['params.theta_star'], 1,
                    'import jax.numpy as jnp\n\ndef postprocessing(input_params, output, emu):\n    return jnp.array([0.0104])\n')
        like = CMBAcousticPriorsLikelihood(cosmo=ACECosmology(engine={'background': 'lcdm'}, base_dir=ide_emulator_dir, fiducial='DESI'))
        pipe = build(like)
        pipe({param.name: param._value for param in get_params(like)})
        values = {param.name: float(param._value) for param in get_params(like.cosmo)}
        np.testing.assert_allclose(np.asarray(like.flattheory), [0.0104, values['omega_b'], values['omega_b'] + values['omega_cdm']], rtol=1e-12)

    def test_omega_cdm_early_metadata(self, jaxace, ide_emulator_dir):
        """Option B: networks taking omega_cdm_early must all declare the same 'early_cdm' settings."""
        inputs = ['H0', 'omega_b', 'omega_cdm_early', 'beta']
        _write_leaf(ide_emulator_dir / 'early' / 'rdrag', inputs, ['thermodynamics.rs_drag'], 1, self._EARLY_SOURCE, early_cdm=self._EARLY_CDM)
        _write_leaf(ide_emulator_dir / 'early' / 'sigma8', inputs, ['params.sigma8'], 1, self._EARLY_SOURCE,
                    early_cdm=self._EARLY_CDM | {'dark_energy_model': 'IDEModel2'})
        _write_leaf(ide_emulator_dir / 'missing' / 'rdrag', inputs, ['thermodynamics.rs_drag'], 1, self._EARLY_SOURCE)
        with pytest.raises(ValueError, match="must declare the same 'early_cdm'"):
            self._run(ide_emulator_dir, {'thermodynamics.rs_drag': None, 'params.sigma8': None}, engine='early')
        with pytest.raises(ValueError, match="must declare the same 'early_cdm'"):
            self._run(ide_emulator_dir, {'thermodynamics.rs_drag': None}, engine='missing')

    # as finalize writes it: the band 100 theta_* was drawn in, in radians
    _THETA_STAR_RANGE = [0.01035, 0.01045]
    _THETA_STAR_SOURCE = 'import jax.numpy as jnp\n\ndef postprocessing(input_params, output, emu):\n    return jnp.array([0.0104 + 0.001 * input_params[3]])\n'

    def test_theta_star_band(self, jaxace, ide_emulator_dir):
        """theta_* band: the theta_* network runs even when nothing asks for theta_*, and its distance outside the band the training was
        drawn in, in units of the band width, is the ace_range violation."""
        background = ['H0', 'omega_b', 'omega_cdm', 'beta']
        _write_leaf(ide_emulator_dir / 'band' / 'rdrag', background, ['thermodynamics.rs_drag'], 1,
                    'def postprocessing(input_params, output, emu):\n    return output\n', theta_star_range=self._THETA_STAR_RANGE)
        _write_leaf(ide_emulator_dir / 'band' / 'thetastar', background, ['params.theta_star'], 1, self._THETA_STAR_SOURCE,
                    theta_star_range=self._THETA_STAR_RANGE)
        for beta, violation in [(0.02, 0.), (-0.04, 0.), (0.2, 1.5), (-0.1, 0.5)]:
            cosmo, values = self._run(ide_emulator_dir, {'thermodynamics.rs_drag': None}, engine='band', beta=beta)
            assert np.isclose(float(cosmo.training_range.value), violation, rtol=1e-8, atol=1e-12), beta


def test_lensing_settings_camb_fork(monkeypatch):
    """A CAMB fork (isitide) gets CAMB's lensing settings, rather than none (linear lensing)."""
    from desilike.base import build
    from desilike.theories import primordial_cosmology

    captured = {}

    def capture(fiducial, params, lensing=False, calc_params=None, extra_params=None):
        captured.update(lensing=lensing, calc_params=calc_params, extra_params=extra_params)
        raise RuntimeError('captured')

    monkeypatch.setattr(primordial_cosmology, '_build_cosmoprimo', capture)
    cosmo = primordial_cosmology.CosmoprimoCosmology(engine='isitide', requirements={'harmonic.lens_potential_cl': [{'ellmax': 3000}]})
    with pytest.raises(Exception, match='captured'):
        build(cosmo)()
    assert captured['lensing'] and captured['calc_params']['non_linear'] == primordial_cosmology._LENSING_CALC_PARAMS['camb']['non_linear']
    assert captured['calc_params']['ellmax_cl'] >= 4000
    assert captured['extra_params'] == primordial_cosmology._LENS_POTENTIAL_CL_EXTRA_PARAMS['camb']


if __name__ == '__main__':

    test = TestACECosmology()
    test.test_ace()


# ── emulating a cosmology ─────────────────────────────────────────────────────
#
# What is exact is asserted as exact (the ratio emulated / exact does not move with the
# parameter, to machine precision), and what is a preconditioner is asserted against a
# measured number. The growth routing is checked against CLASS: cosmoprimo's eisenstein_hu
# engine grows with the Carroll-Press-Turner approximation, whose response to w0/wa is not the
# physical one, so it can validate the amplitude, tilt and dilation but not the growth.

K = np.geomspace(1e-3, 0.5, 300)
Z = 0.8
BOUNDS = {'h': (0.63, 0.72), 'omega_cdm': (0.11, 0.13), 'omega_b': (0.021, 0.024),
          'logA': (2.9, 3.2), 'n_s': (0.94, 0.99), 'w0_fld': (-1.2, -0.8), 'wa_fld': (-0.6, 0.4)}


def _fourier_cosmology(engine='eisenstein_hu', free=('w0_fld', 'wa_fld'), harmonic=False, derived=False,
                       background=False, age=False, extra=None):
    from desilike.parameter import Parameter
    from desilike.theories.primordial_cosmology import CosmoprimoCosmology

    params = CosmoprimoCosmology.propose_params(fiducial='DESI')
    for param in params:
        if param.basename in free:
            param.update(fixed=False)
    if derived:
        params.set(Parameter('sigma8_cb', value=0., derived=True))
    requirements = {
        'fourier.pk': [{'of': 'delta_cb', 'z': Z, 'k': K}, {'of': 'theta_cb', 'z': Z, 'k': K}],
        'primordial.pk': [{'k': K}]}
    if background:
        requirements.update({'background.efunc': [{'z': Z}],
                             'background.comoving_transverse_distance': [{'z': Z}],
                             'thermodynamics.rs_drag': None})
    if age:
        requirements['background.age'] = None
    if harmonic:
        requirements['harmonic.unlensed_cl'] = [{'ellmax': 60}]
    requirements.update(extra or {})
    return CosmoprimoCosmology(engine=engine, fiducial='DESI', params=params, requirements=requirements)


def _space(*names):
    from desilike.emulators import Space

    return Space(bounds={name: BOUNDS[name] for name in names})


def _relative(emulator, point, leaf='fourier.pk|of=delta_cb,delta_cb', kmin=0., kmax=np.inf):
    predicted, exact = emulator.predict(**point)[leaf], emulator.compute(point)[leaf]
    ratio = np.asarray(predicted) / np.asarray(exact)
    return ratio[..., (kmin <= K) & (kmax >= K)] if 'pk' in leaf else ratio


class TestFourierEmulator:

    def test_leaves_are_named_by_requirement(self):
        """A leaf is named by what it is, and the name does not move when a requirement is
        appended -- which is what lets two calculators serving one requirement be stitched."""
        from desilike.emulators import Emulator
        from desilike.theories.primordial_cosmology import FourierEmulator

        cosmo = _fourier_cosmology()
        assert cosmo.get_emulator_cls() is FourierEmulator
        emulator = Emulator(cosmo, _space('omega_cdm', 'omega_b'))
        names = emulator.children_leafnames
        assert 'fourier.pk|of=delta_cb,delta_cb' in names and 'fourier.pk|of=theta_cb,theta_cb' in names
        assert 'primordial.pk' in names and 'input.h' in names and 'input.logA' in names
        more = _fourier_cosmology(extra={'fourier.sigma8_z': [{'of': 'delta_cb', 'z': Z}]})
        wider = Emulator(more, _space('omega_cdm', 'omega_b')).children_leafnames
        assert set(names) < set(wider) and 'fourier.sigma8_z|of=delta_cb,delta_cb' in wider

    def test_what_the_leaves_allow_leaves_the_grid(self):
        """Every candidate is granted on spectra; a sigma8_z leaf keeps h and n_s, whose
        dependence it carries through a window and an integral nothing divides out; a derived
        sigma8 is a sigma8_z leaf like any other."""
        from desilike.emulators import Emulator

        emulator = Emulator(_fourier_cosmology(), _space(*BOUNDS))
        assert emulator.params == ['omega_cdm', 'omega_b']
        assert set(emulator.exact_params) == {'h', 'logA', 'n_s', 'w0_fld', 'wa_fld'}
        cosmo = _fourier_cosmology(extra={'fourier.sigma8_z': [{'of': 'delta_cb', 'z': Z}]})
        emulator = Emulator(cosmo, _space(*BOUNDS))
        assert emulator.params == ['h', 'omega_cdm', 'omega_b', 'n_s']
        # a derived sigma8 is a sigma8_z leaf like any other: routed in the amplitude and the
        # growth, and keeping h and n_s on the grid for the same reason
        emulator = Emulator(_fourier_cosmology(derived=True), _space(*BOUNDS))
        assert emulator.params == ['h', 'omega_cdm', 'omega_b', 'n_s']
        assert emulator._leaf_info()['derived.sigma8_cb']['kind'] == 'sigma'
        emulator = Emulator(_fourier_cosmology(), _space(*BOUNDS), exact=('A_s', 'n_s'))
        assert emulator.params == ['h', 'omega_cdm', 'omega_b', 'w0_fld', 'wa_fld']

    def test_amplitude_and_tilt_are_exact(self):
        """The ratio emulated / exact is the same number at three amplitudes and three tilts:
        not small, identical -- the parameter is not interpolated at all. And the input leaves
        of the parameters that left the grid come back at the sampled value, not the centre."""
        from desilike.emulators import Emulator

        space = _space('omega_cdm', 'omega_b', 'logA', 'n_s')
        emulator = Emulator(_fourier_cosmology(free=()), space).train(budget=1)
        assert emulator.params == ['omega_cdm', 'omega_b']
        centre = dict(space.center)
        for name, deltas in [('logA', (-0.12, 0., 0.12)), ('n_s', (-0.02, 0., 0.02))]:
            ratios = []
            for delta in deltas:
                point = {**centre, name: centre[name] + delta}
                ratios.append(_relative(emulator, point))
            for ratio in ratios[1:]:
                np.testing.assert_allclose(ratio, ratios[0], rtol=0., atol=1e-11)
        point = {**centre, 'logA': 3.15, 'n_s': 0.95}
        predicted = emulator.predict(**point)
        assert np.isclose(float(predicted['input.logA']), 3.15) and np.isclose(float(predicted['input.n_s']), 0.95)
        assert np.allclose(_relative(emulator, point, leaf='primordial.pk'), 1., rtol=1e-10)

    def test_one_emulator_per_sector(self):
        """Spectra, background and sound horizon are three sectors of a `CosmologyEmulator`,
        each expanding only what its own leaves keep: with `rs_drag` in one node set, `h` would
        stay on the power spectrum's grid. The deployed calculator reproduces every requirement
        of the joint cosmology, and the exact parameters reach it at their sampled values."""
        from desilike.base import build
        from desilike.emulators import Emulator
        from desilike.theories.primordial_cosmology import (CosmologyEmulator, FourierEmulator,
                                                             BackgroundEmulator, ThermodynamicsEmulator)

        cosmo = _fourier_cosmology(background=True)
        assert cosmo.get_emulator_cls() is CosmologyEmulator
        emulator = Emulator(cosmo, _space(*BOUNDS))
        sectors = emulator._sectors
        assert [type(sub) for sub in sectors.values()] == [FourierEmulator, BackgroundEmulator, ThermodynamicsEmulator]
        assert sectors['fourier'].params == sectors['thermodynamics'].params == ['omega_cdm', 'omega_b']
        # the background expands in the density fractions, with h a training parameter that
        # nothing depends on.  The dark-energy pair leaves the grid: every leaf routes it exactly
        # (the distances through the analytic w0waCDM core), so there is no `w0 + wa` to expand in
        # (see `BackgroundEmulator._remaps_dark_energy`).
        background = sectors['background']
        assert background.params == ['Omega_cdm', 'Omega_b'] and {'h', 'w0_fld', 'wa_fld'} <= set(background.exact_params)
        assert set(background.training.params) - set(background.space.params) == {'Omega_cdm', 'Omega_b'}
        assert 'thermodynamics.rs_drag' in sectors['thermodynamics'].children_leafnames
        assert 'background.efunc' in sectors['background'].children_leafnames
        # the age is routed in h and in the dark energy too, through the analytic age, so it keeps
        # w0 and wa off the grid as well
        with_age = Emulator(_fourier_cosmology(background=True, age=True), _space(*BOUNDS))._sectors
        assert with_age['background'].params == ['Omega_cdm', 'Omega_b']
        assert with_age['fourier'].params == ['omega_cdm', 'omega_b']

        space = _space('omega_cdm', 'omega_b', 'logA', 'n_s')
        emulator = Emulator(_fourier_cosmology(free=(), background=True, age=True), space).train(budget=1)
        deployed = emulator.to_calculator()
        exact = _fourier_cosmology(free=(), background=True, age=True)
        point = {'omega_cdm': 0.118, 'omega_b': 0.0222, 'logA': 3.1, 'n_s': 0.96}
        fast, slow = build(deployed), build(exact)
        fast(point), slow(point)
        for key in [('fourier.pk', dict(of='delta_cb', z=Z, k=K)), ('fourier.pk', dict(of='theta_cb', z=Z, k=K)),
                    ('background.efunc', dict(z=Z)), ('background.comoving_transverse_distance', dict(z=Z)),
                    ('thermodynamics.rs_drag', {}), ('background.age', {}), ('primordial.pk', dict(k=K))]:
            np.testing.assert_allclose(deployed.get(key[0], **key[1]), exact.get(key[0], **key[1]), rtol=2e-3)
        assert np.isclose(float(deployed._param_values['logA']), 3.1)


class TestFourierEmulatorAgainstClass:

    @pytest.fixture(scope='class')
    def emulator(self):
        from desilike.emulators import Emulator

        space = _space(*BOUNDS)
        emulator = Emulator(_fourier_cosmology(engine='class', background=True), space)
        assert emulator._sectors['fourier'].params == ['omega_cdm', 'omega_b']
        # (w0, wa) off the background grid: see `TestFourierEmulator.test_one_emulator_per_sector`.
        assert emulator._sectors['background'].params == ['Omega_cdm', 'Omega_b']
        return emulator.train(budget=1)

    def test_dilation_and_growth_route_h_w0_wa(self, emulator):
        """h through the dilation and the analytic growth, w0 / wa through the growth alone:
        none is on the grid, so the residual is the routing's own, measured 2026-09-04 against
        CLASS at 1e-4 for h moved 10% and, for w0 / wa, below 1e-5 above k = 0.01 but rising
        towards large scales (5e-4 at k = 3e-3 for w0 moved 0.18, 7e-3 at 1e-3 for wa moved
        0.5): the analytic growth is scale-free, and CLASS's delta_cb is not quite, there.

        Inside the grid: the dilation reads the reference-frame leaf at k s, and above
        kmax / s that is the power-law tail, 1.3e-3 on the last points here. A template's grid
        ends at k = 10, so its tail sits far from any data; this test's ends at 0.5."""
        centre = dict(emulator.space.center)
        for name, delta, tolerance in [('h', 0.04, 3e-4), ('h', -0.04, 3e-4), ('w0_fld', -0.18, 3e-4),
                                       ('wa_fld', 0.45, 5e-4), ('wa_fld', -0.5, 5e-4)]:
            point = {**centre, name: centre[name] + delta}
            for leaf in ('fourier.pk|of=delta_cb,delta_cb', 'fourier.pk|of=theta_cb,theta_cb'):
                ratio = _relative(emulator, point, leaf=leaf, kmin=1e-2, kmax=0.4)
                assert np.max(np.abs(ratio - 1.)) < tolerance, (name, delta, leaf, np.max(np.abs(ratio - 1.)))
            for leaf in ('background.efunc', 'background.comoving_transverse_distance', 'thermodynamics.rs_drag'):
                assert np.max(np.abs(_relative(emulator, point, leaf=leaf) - 1.)) < 1e-3, (name, leaf)

    def test_round_trip_through_hdf5(self, emulator, tmp_path):
        from desilike.emulators import Emulator

        point = {**emulator.space.center, 'h': 0.7, 'wa_fld': 0.2}
        path = emulator.write(str(tmp_path / 'fourier.h5'))
        reloaded = Emulator.read(path)
        before, after = emulator.predict(**point), reloaded.predict(**point)
        for key in before:
            np.testing.assert_allclose(np.asarray(after[key]), np.asarray(before[key]), rtol=1e-12, atol=0.)


class TestCosmologyEmulator:

    def test_one_emulator_per_sector(self, tmp_path):
        """A cosmology serving a CMB likelihood and a full-shape theory dispatches to the
        composite: the harmonic sector keeps tau on the grid in the theta basis, the Fourier
        sector has no tau axis and its amplitude off the grid, and the merged prediction
        matches the joint calculator on both, through a file and through `to_calculator`."""
        from desilike.base import build
        from desilike.emulators import Emulator
        from desilike.theories.primordial_cosmology import (CosmologyEmulator, HarmonicEmulator,
                                                             FourierEmulator)

        cosmo = _fourier_cosmology(engine='class', free=('tau_reio',), harmonic=True, background=True)
        assert cosmo.get_emulator_cls() is CosmologyEmulator
        from desilike.emulators import Space
        space = Space(bounds={'omega_cdm': BOUNDS['omega_cdm'], 'logA': BOUNDS['logA'], 'tau_reio': (0.04, 0.07)})
        emulator = Emulator(cosmo, space)
        harmonic, fourier = emulator._sectors['harmonic'], emulator._sectors['fourier']
        assert isinstance(harmonic, HarmonicEmulator) and isinstance(fourier, FourierEmulator)
        assert set(emulator._sectors) == {'harmonic', 'fourier', 'background', 'thermodynamics'}
        assert 'tau_reio' in harmonic.params and 'logA' in harmonic.params
        for name in ('fourier', 'background', 'thermodynamics'):
            sub = emulator._sectors[name]
            assert sub.params == ['omega_cdm'] and set(sub.exact_params) == {'logA', 'tau_reio'}, name
        nodes = emulator.nodes(budget=1)
        assert len(nodes['fourier']) < len(nodes['harmonic'])
        emulator.train(budget=1)

        point = {'omega_cdm': 0.118, 'logA': 3.1, 'tau_reio': 0.06}
        predicted, exact = emulator.predict(**point), emulator.compute(point)
        assert set(emulator.children_leafnames) <= set(predicted)
        np.testing.assert_allclose(predicted['fourier.pk|of=delta_cb,delta_cb'],
                                   exact['fourier.pk|of=delta_cb,delta_cb'], rtol=2e-3)
        cl = 'harmonic.unlensed_cl|ellmax=60.tt'
        np.testing.assert_allclose(predicted[cl][2:], exact[cl][2:], rtol=5e-3)
        assert np.isclose(float(predicted['input.tau_reio']), 0.06)

        reloaded = Emulator.read(emulator.write(str(tmp_path / 'joint.h5')))
        assert isinstance(reloaded, CosmologyEmulator)
        again = reloaded.predict(**point)
        for key in predicted:
            np.testing.assert_allclose(np.asarray(again[key]), np.asarray(predicted[key]), rtol=1e-12, atol=0.)

        deployed = reloaded.to_calculator(calculator=cosmo)
        build(deployed)(point)
        np.testing.assert_allclose(deployed.get('thermodynamics.rs_drag'), exact['thermodynamics.rs_drag'], rtol=1e-3)
        np.testing.assert_allclose(deployed.get('fourier.pk', of='delta_cb', z=Z, k=K),
                                   np.squeeze(exact['fourier.pk|of=delta_cb,delta_cb']), rtol=2e-3)
        np.testing.assert_allclose(deployed.get('harmonic.unlensed_cl', ellmax=60)['tt'][2:], exact[cl][2:], rtol=5e-3)

        # the composite forwards each sector's constraints, keyed `<sector>_<constraint>`
        from cosmoprimo.emulators.tools import Emulator as CosmoprimoEmulator
        if hasattr(CosmoprimoEmulator, 'constraints'):
            from desilike.base import get_params
            listed = get_params(deployed, filter='constraint')
            assert {param.basename for param in listed} >= {'harmonic_box', 'fourier_box', 'background_box'}
            assert all(float(np.asarray(node.value)) == 0. for node in deployed.emulator_constraints.values())
            build(deployed)({**point, 'omega_cdm': 0.14})            # above (0.11, 0.13), for every sector
            assert all(float(np.asarray(deployed.emulator_constraints[f'{sector}_box'].value)) > 0.
                       for sector in ('harmonic', 'fourier', 'background', 'thermodynamics'))
            assert np.all(np.isfinite(np.asarray(deployed.get('fourier.pk', of='delta_cb', z=Z, k=K))))
            assert np.all(np.isfinite(np.asarray(deployed.get('harmonic.unlensed_cl', ellmax=60)['tt'][2:])))


    def test_a_reloaded_emulator_deploys_in_the_theta_basis(self, tmp_path):
        """`h` in the space routes through `theta_MC_100`, and that is the case a deploy broke.

        The base runs no constructor, so it gives the deployed object its state by predicting at
        the space centre. That prediction goes through each sector's `to_training`, which for a
        space containing `h` calls `_theta_args` -- and that reads the fiducial's neutrino
        content off the sector's OWN calculator. A sector read back from a file carries none, and
        handing them one after the deploy is too late: `TypeError: 'NoneType' object is not
        subscriptable`. Measured in `run_desilike`'s emulated CMB path, which is exactly this.

        The sibling test above deploys a reloaded emulator too, but its space is
        (omega_cdm, logA, tau_reio): no `h`, so `to_training` never reaches `_theta_args`.
        """
        from desilike.base import build
        from desilike.emulators import Emulator, Space
        from desilike.theories.primordial_cosmology import CosmologyEmulator

        cosmo = _fourier_cosmology(engine='class', free=('h',), harmonic=True, background=True)
        # omega_b as well as h: `to_training` forms theta_MC_100 from (h, omega_b, omega_cdm)
        space = Space(bounds={'h': BOUNDS['h'], 'omega_b': BOUNDS['omega_b'],
                              'omega_cdm': BOUNDS['omega_cdm']})
        emulator = Emulator(cosmo, space)
        assert isinstance(emulator, CosmologyEmulator)
        emulator.train(budget=1)

        reloaded = Emulator.read(emulator.write(str(tmp_path / 'theta.h5')))
        assert all(getattr(sub, 'calculator', None) is None for sub in reloaded._sectors.values()), \
            'a saved emulator carries no Calculator, in any sector -- that is what makes this the case'
        deployed = reloaded.to_calculator(calculator=cosmo)

        point = {'h': 0.68, 'omega_b': 0.0224, 'omega_cdm': 0.118}
        build(deployed)(point)
        pk = np.asarray(deployed.get('fourier.pk', of='delta_cb', z=Z, k=K))
        assert np.all(np.isfinite(pk)) and pk.shape == (len(K),)


# IDE MOD: routing of IDE cosmologies
class TestIDERouting:
    """The analytic core is uncoupled w0waCDM, so an IDE cosmology keeps h, w0_fld and wa_fld on the grid, and the core
    does not move with the dark energy (measured on isitide: r_d off by 5% with h routed, P(k) by orders of magnitude with w0)."""

    @pytest.fixture
    def as_ide(self, monkeypatch):
        """eisenstein_hu stands in for isitide: a JAX engine, so no Boltzmann run, and the routing decisions are the same."""
        from desilike.theories.galaxy_clustering import template

        monkeypatch.setattr(template, '_IDE_ENGINES', frozenset({'eisenstein_hu'}))

    def test_h_and_the_dark_energy_stay_on_the_grid(self, as_ide):
        from desilike.emulators import Emulator

        sectors = Emulator(_fourier_cosmology(background=True, age=True), _space(*BOUNDS))._sectors
        assert sectors['fourier'].params == sectors['thermodynamics'].params == ['h', 'omega_cdm', 'omega_b', 'w0_fld', 'wa_fld']
        assert sectors['background'].params == ['h', 'Omega_cdm', 'Omega_b', 'w0_fld', 'w0pwa']
        for sub in sectors.values():
            assert set(sub.exact_params) == {'logA', 'n_s'} and sub._anchors['frozen'] == ('w0_fld', 'wa_fld')
        # an explicit `exact` still overrides, and what it routes is not frozen
        emulator = Emulator(_fourier_cosmology(), _space(*BOUNDS), exact=('A_s', 'n_s', 'h', 'tau_reio', 'w0_fld', 'wa_fld'))
        assert emulator.params == ['omega_cdm', 'omega_b'] and emulator._anchors['frozen'] == ()

    def test_the_core_moves_with_h_and_not_with_the_dark_energy(self, as_ide):
        from desilike.emulators import Emulator

        emulator = Emulator(_fourier_cosmology(background=True, age=True), _space(*BOUNDS))
        centre = dict(emulator.space.center)
        for name, sub in emulator._sectors.items():
            reference, dark, hubble = (sub.routing(dict(sub.to_training({**centre, **moved})))[0]
                                       for moved in ({}, {'w0_fld': -0.9, 'wa_fld': 0.3}, {'h': 0.7}))
            for leaf in reference:
                np.testing.assert_array_equal(dark[leaf], reference[leaf])
            assert any(not np.allclose(hubble[leaf], reference[leaf]) for leaf in reference), name

    def test_a_saved_emulator_keeps_the_frozen_names(self, as_ide, tmp_path):
        """A file rebuilds the same core; one written before the anchor existed moves it with (w0, wa), as it was trained."""
        from desilike.emulators import Emulator
        from desilike.theories.primordial_cosmology import FourierEmulator

        space = _space('omega_cdm', 'h', 'w0_fld', 'logA')
        emulator = Emulator(_fourier_cosmology(free=('w0_fld',)), space).train(budget=1)
        reloaded = Emulator.read(emulator.write(str(tmp_path / 'ide.h5')))
        assert reloaded._anchors['frozen'] == ('w0_fld', 'wa_fld')
        point = {**space.center, 'w0_fld': -0.9, 'h': 0.7}
        before, after = emulator.predict(**point), reloaded.predict(**point)
        for key in before:
            np.testing.assert_allclose(np.asarray(after[key]), np.asarray(before[key]), rtol=1e-12, atol=0.)
        state = emulator.__getstate__()
        state['anchors'] = {key: value for key, value in state['anchors'].items() if key != 'frozen'}
        old, leaf, training = FourierEmulator.from_state(state), 'fourier.pk|of=delta_cb,delta_cb', dict(emulator.to_training(point))
        assert not np.allclose(old.routing(training)[0][leaf], reloaded.routing(training)[0][leaf])

    def test_a_non_ide_cosmology_is_unchanged(self):
        from desilike.emulators import Emulator

        emulator = Emulator(_fourier_cosmology(), _space(*BOUNDS))
        assert 'frozen' not in emulator._anchors and set(emulator.exact_params) == {'h', 'logA', 'n_s', 'w0_fld', 'wa_fld'}
        centre, leaf = dict(emulator.space.center), 'fourier.pk|of=delta_cb,delta_cb'
        reference, dark = (emulator.routing(dict(emulator.to_training({**centre, **moved})))[0][leaf] for moved in ({}, {'w0_fld': -0.9}))
        assert not np.allclose(dark, reference)

    def test_an_isitide_cosmology_is_ide(self):
        """The engine itself, not the stand-in: one background run at construction, no training."""
        pytest.importorskip('isitide')
        from desilike.emulators import Emulator
        from desilike.theories.primordial_cosmology import CosmoprimoCosmology

        params = CosmoprimoCosmology.propose_params(fiducial='DESI')
        for param in params:
            if param.basename in ('w0_fld', 'wa_fld'):
                param.update(fixed=False)
        cosmo = CosmoprimoCosmology(engine='isitide', fiducial='DESI', params=params,
                                    requirements={'background.efunc': [{'z': Z}], 'thermodynamics.rs_drag': None})
        sectors = Emulator(cosmo, _space('h', 'omega_cdm', 'w0_fld', 'wa_fld', 'logA'))._sectors
        assert sectors['thermodynamics'].params == ['h', 'omega_cdm', 'w0_fld', 'wa_fld']
        assert sectors['background'].params == ['h', 'Omega_cdm', 'w0_fld', 'w0pwa']
        assert all(sub._anchors['frozen'] == ('w0_fld', 'wa_fld') for sub in sectors.values())


def test_a_derived_leaf_keeps_its_own_redshift():
    """A derived sigma8 is one number at one redshift, and the requirement it reads may serve
    several: a template asks `fourier.sigma8_z` at z = 0.8 and the derived parameter at z = 0, so
    the merged grid is two long.

    The routing factor has to follow the getter, not the merged grid, or it broadcasts the scalar
    it divides into a vector. That is not caught by anything local -- the emulator trains, writes
    and predicts -- and surfaces hundreds of steps into a chain as emcee refusing a blob array
    whose width moved under it (measured: a 12-wide derived row against a 14-wide one).
    """
    from desilike.base import build
    from desilike.emulators import Emulator
    from desilike.parameter import Parameter
    from desilike.theories.primordial_cosmology import CosmoprimoCosmology

    params = CosmoprimoCosmology.propose_params(fiducial='DESI')
    for name in ('sigma8_m', 'sigma8_cb'):
        params.set(Parameter(name, value=0., derived=True))
    cosmo = CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI', params=params,
                                requirements={'fourier.pk': [{'of': 'delta_cb', 'z': Z, 'k': K}],
                                              'fourier.sigma8_z': [{'of': 'delta_cb', 'z': Z}]})
    build(cosmo)
    emulator = Emulator(cosmo, _space('omega_cdm', 'logA')).train(budget=1)
    point = {'omega_cdm': 0.121, 'logA': 3.05}
    predicted, exact = emulator.predict(**point), emulator.compute(point)
    for name in ('sigma8_m', 'sigma8_cb'):
        for leaf in (f'derived.{name}', f'derived_params.{name}'):
            assert np.ndim(predicted[leaf]) == 0, (leaf, np.shape(predicted[leaf]))
            np.testing.assert_allclose(predicted[leaf], exact[leaf], rtol=1e-3)
    # the requirement itself keeps the merged grid it was registered on
    assert np.shape(predicted['fourier.sigma8_z|of=delta_cb,delta_cb']) == (2,)


class TestEmulatedEngine:
    """A cosmology driven by a trained cosmoprimo emulator, rather than by a Boltzmann code.

    The other direction from the emulators above: there, desilike emulates its own calculator and
    the grids come from whatever the consumers registered; here the emulation happened in
    cosmoprimo, on grids fixed when it was trained, and desilike is only asked to read the
    sections back. Both paths are kept -- this one is checked against the engine it was trained
    on, and against the calculator-level emulators, rather than replacing them.
    """

    #: What a full-shape, BAO or supernova likelihood asks a cosmology for.
    REQUIREMENTS = {
        'fourier.pk': [{'of': 'delta_cb', 'z': [0.5, 1.1], 'k': np.geomspace(1e-3, 0.5, 40)},
                       {'of': 'theta_cb', 'z': [0.5, 1.1], 'k': np.geomspace(1e-3, 0.5, 40)}],
        'fourier.sigma8_z': [{'of': 'delta_cb', 'z': [0.5, 1.1]}],
        'background.efunc': [{'z': [0.5, 1.1]}],
        'background.comoving_transverse_distance': [{'z': [0.5, 1.1]}],
        'thermodynamics.rs_drag': None,
        'params.Omega_m': None,
    }

    @pytest.fixture(scope='class')
    def emulator_path(self, tmp_path_factory):
        from cosmoprimo.emulators import Space as CosmoprimoSpace, emulate
        from cosmoprimo.fiducial import DESI

        path = str(tmp_path_factory.mktemp('emulated_engine') / 'cosmology.h5')
        # the pipeline's own fiducial: everything the emulator does not vary is pinned to the
        # cosmology it was trained on, so training from another one is a silent offset
        emulate(DESI(engine='eisenstein_hu'),
                CosmoprimoSpace(bounds={'h': (0.64, 0.72), 'omega_cdm': (0.11, 0.13)}),
                budget=1, section={'fourier': dict(k=np.geomspace(1e-3, 0.5, 40),
                                                   z=np.array([0., 0.5, 1.1, 2.]),
                                                   of=('delta_cb', 'theta_cb')),
                                   'background': dict(z=np.array([0., 0.5, 1.1, 2.]),
                                                      of=('efunc', 'comoving_radial_distance',
                                                          'comoving_transverse_distance')),
                                   'thermodynamics': dict(of=('rs_drag',))}).write(path)
        return path

    def _cosmology(self, engine, fiducial='DESI', requirements=None):
        from desilike.theories.primordial_cosmology import CosmoprimoCosmology

        cosmo = CosmoprimoCosmology(engine=engine, fiducial=fiducial,
                                    requirements=requirements or self.REQUIREMENTS)
        for param in cosmo.params:
            param.update(fixed=param.basename not in ('h', 'omega_cdm'))
        return cosmo

    def _run(self, cosmo, **params):
        from desilike.base import build

        return build(cosmo, output=lambda: cosmo)(params)

    def test_outside_the_box_is_a_constraint(self, emulator_path):
        """The emulated engine runs in its clipping mode: outside the trained box the results stay
        finite (the prediction at the clipped point) and the distance is the cosmology's
        ``cosmoprimo_emulator_range`` Constraint -- eagerly and under jit."""
        import jax
        from cosmoprimo.emulators.tools import Emulator as CosmoprimoEmulator
        from desilike.base import build, get_params
        if not hasattr(CosmoprimoEmulator, 'constraints'):
            pytest.skip('this cosmoprimo has no emulator constraints')
        cosmo = self._cosmology(emulator_path)
        assert get_params(cosmo, filter='constraint').names() == ['cosmoprimo_emulator.box']   # a bounds-only space
        self._run(cosmo, h=0.673, omega_cdm=0.1201)
        assert all(float(np.asarray(node.value)) == 0. for node in cosmo.emulator_constraints.values())
        self._run(cosmo, h=0.76, omega_cdm=0.1201)                          # h above (0.64, 0.72)
        assert float(np.asarray(cosmo.emulator_constraints['box'].value)) > 0.
        assert all(np.all(np.isfinite(np.asarray(leaf))) for result in cosmo._results.values()
                   for leaf in jax.tree_util.tree_leaves(result))
        graph = build(self._cosmology(emulator_path))
        jitted = jax.jit(lambda params: graph(params, return_derived=True)[1])
        assert float(jitted({'h': 0.673, 'omega_cdm': 0.1201})['cosmoprimo_emulator.box']) == 0.
        assert float(jitted({'h': 0.76, 'omega_cdm': 0.1201})['cosmoprimo_emulator.box']) > 0.

    def test_a_saved_emulator_is_a_jax_native_engine(self, emulator_path):
        """Not an external one: a path that `cosmoprimo.cosmology.get_engine` resolves to an
        emulator is traceable, and classing it as external would wrap it in a pure_callback with
        finite-difference derivatives -- slower than the emulator it wraps, and no longer
        differentiable through."""
        assert not self._cosmology(emulator_path)._is_external

    def test_every_requirement_matches_the_engine_it_was_trained_on(self, emulator_path):
        emulated = self._run(self._cosmology(emulator_path), h=0.673, omega_cdm=0.1201)
        exact = self._run(self._cosmology('eisenstein_hu'), h=0.673, omega_cdm=0.1201)
        for method_key, kwargs_list in self.REQUIREMENTS.items():
            for kwargs in (kwargs_list or [{}]):
                got = np.asarray(emulated.get(method_key, **kwargs), dtype='f8')
                want = np.asarray(exact.get(method_key, **kwargs), dtype='f8')
                assert np.allclose(got, want, rtol=2e-2), method_key

    def test_pk_now_is_filtered_from_the_emulated_spectrum(self, emulator_path):
        """The one requirement that is not a plain section read. Building the filter here instead
        would hand it a fiducial that can only answer for what was emulated (measured:
        `'delta_m' was not emulated`, out of the filter's own reference spectrum)."""
        k, z = np.geomspace(1e-3, 0.5, 40), [0.5, 1.1]
        requirements = dict(self.REQUIREMENTS)
        requirements['fourier.pk_now'] = [{'of': 'delta_cb', 'engine': 'peakaverage', 'z': z, 'k': k}]
        state = self._run(self._cosmology(emulator_path, requirements=requirements),
                          h=0.673, omega_cdm=0.1201)
        pk_now = state.get('fourier.pk_now', of='delta_cb', engine='peakaverage', z=z, k=k)
        pk = state.get('fourier.pk', of='delta_cb', z=z, k=k)
        assert np.all(np.isfinite(pk_now))
        assert np.allclose(pk_now, pk, rtol=0.2)      # the same spectrum, wiggles removed
        assert np.max(np.abs(pk_now / pk - 1.)) > 1e-4

    def test_it_runs_under_jit_and_grad(self, emulator_path):
        cosmo = self._cosmology(emulator_path)

        def summary(h):
            state = self._run(cosmo, h=h, omega_cdm=0.1201)
            return (state.get('fourier.pk', of='delta_cb', z=0.5, k=1e-3)
                    + state.get('thermodynamics.rs_drag'))

        assert np.allclose(jax.jit(summary)(0.673), summary(0.673), rtol=1e-10)
        assert np.isfinite(jax.grad(summary)(0.673))

    def test_a_fiducial_the_emulator_cannot_answer_for_is_refused(self, emulator_path):
        """Everything outside the emulator's space was held at its training fiducial, so a
        different value there is not interpolated, not extrapolated and not reported -- it is
        ignored. Measured before the guard: 3% in every spectrum, with nothing saying why."""
        from cosmoprimo.emulators import CoverageError
        from cosmoprimo.fiducial import DESI

        with pytest.raises(CoverageError, match='n_s'):
            self._run(self._cosmology(emulator_path, fiducial=DESI(n_s=0.94)),
                      h=0.673, omega_cdm=0.1201)


# ── CMB-lensing inputs: non-linear matter power, radial distance, last scattering ─────────────
#
# HMCode2020 (dark-matter only) on every engine: CAMB's 'mead2020', CLASS's HMcode with version 2020,
# and jaxmapse's JAX HMCode2020 on the ACE linear networks. Tolerances are measured at the DESI fiducial.

Z_NL = np.array([0., 0.5, 1., 2., 4.])
K_NL = np.geomspace(1e-3, 5., 60)
Z_CHI = np.array([0.5, 1., 3., 10., 100., 1000., 1100.])


def _lensing_requirements(z=Z_NL):
    return {'fourier.pk': [{'of': 'delta_m', 'z': z, 'k': K_NL, 'non_linear': True}, {'of': 'delta_m', 'z': z, 'k': K_NL}],
            'background.comoving_radial_distance': [{'z': Z_CHI}],
            'thermodynamics.z_star': None}


def _lensing_results(cosmo):
    from desilike.base import build

    build(cosmo)()
    z = np.asarray(cosmo._requirements[('fourier.pk', (('non_linear', True), ('of', ('delta_m', 'delta_m'))))]['z'])
    # `get` selects one z at a time
    return dict(pk_nl=np.array([cosmo.get('fourier.pk', of='delta_m', z=zz, k=K_NL, non_linear=True) for zz in z]),
                pk=np.array([cosmo.get('fourier.pk', of='delta_m', z=zz, k=K_NL) for zz in z]),
                chi=np.asarray(cosmo.get('background.comoving_radial_distance', z=Z_CHI)),
                z_star=float(cosmo.get('thermodynamics.z_star')))


@pytest.fixture(scope='module')
def camb_lensing():
    from desilike.theories.primordial_cosmology import CosmoprimoCosmology

    return _lensing_results(CosmoprimoCosmology(engine='camb', fiducial='DESI', requirements=_lensing_requirements()))


class TestLensingRequirements:

    def test_non_linear_false_is_the_linear_requirement(self):
        """non_linear=False names the linear spectrum; non_linear=True is a requirement of its own."""
        from desilike.theories.primordial_cosmology import CosmoprimoCosmology

        cosmo = CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI', requirements={
            'fourier.pk': [{'of': 'delta_m', 'z': 1., 'k': K_NL}, {'of': 'delta_m', 'z': 1., 'k': K_NL, 'non_linear': False},
                           {'of': 'delta_m', 'z': 1., 'k': K_NL, 'non_linear': True}]})
        assert sorted(dict(spec_key[1]).get('non_linear', False) for spec_key in cosmo._requirements) == [False, True]

    def test_non_linear_is_refused_where_not_served(self, jaxace):
        """No HMCode on eisenstein_hu; on ACE, total matter only (the HMCode inputs are P_mm and P_cb)."""
        from desilike.base import build
        from desilike.theories.primordial_cosmology import ACECosmology, CosmoprimoCosmology

        cosmo = CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI', requirements={
            'fourier.pk': [{'of': 'delta_m', 'z': 1., 'k': K_NL, 'non_linear': True}]})
        with pytest.raises(NotImplementedError, match='HMCode2020'):
            build(cosmo)()
        with pytest.raises(NotImplementedError, match='HMCode2020'):
            build(ACECosmology(engine='ace', fiducial='DESI', requirements={
                'fourier.pk': [{'of': 'delta_cb', 'z': 1., 'k': K_NL, 'non_linear': True}]}))

    def test_z_star_is_the_engines(self, camb_lensing, jaxace):
        """The engine's own z_star: CAMB's (optical depth), CLASS's; on ACE (no recombination) the Hu & Sugiyama (1996) fit of the
        Eisenstein-Hu engine, differentiable, 0.6% above CAMB's at the DESI fiducial (chi_star ~1e-4)."""
        import cosmoprimo
        from desilike.base import build
        from desilike.theories.primordial_cosmology import ACECosmology, CosmoprimoCosmology

        camb = cosmoprimo.fiducial.DESI(engine='camb')
        assert np.isclose(camb_lensing['z_star'], camb.get_thermodynamics().z_star, rtol=1e-10)
        cosmo = CosmoprimoCosmology(engine='class', fiducial='DESI', requirements={'thermodynamics.z_star': None})
        build(cosmo)()
        assert np.isclose(float(cosmo.get('thermodynamics.z_star')), cosmoprimo.fiducial.DESI(engine='class').get_thermodynamics().z_star, rtol=1e-10)
        cosmo = ACECosmology(engine='ace', fiducial='DESI', requirements={'thermodynamics.z_star': None})
        pipe = build(cosmo)
        pipe({})
        fit = cosmoprimo.fiducial.DESI(engine='eisenstein_hu').get_thermodynamics().z_star
        assert np.isclose(float(cosmo.get('thermodynamics.z_star')), fit, rtol=1e-12)
        assert abs(fit / camb_lensing['z_star'] - 1.) < 1e-2
        assert np.isfinite(float(jax.grad(lambda omega_b: cosmoprimo.fiducial.DESI(engine='eisenstein_hu').clone(omega_b=omega_b).get_thermodynamics().z_star)(0.0224)))

    def test_class(self, camb_lensing):
        """CLASS through pyclass, any CLASS version: the non-linear spectrum is cosmoprimo's HMcode2020 (cosmoprimo.hmcode) on CLASS's
        linear spectra, the same model cosmoprimo serves on CAMB's, so the boost agrees with CAMB's to the linear spectra's difference."""
        import warnings
        from desilike.theories.primordial_cosmology import CosmoprimoCosmology

        cosmo = CosmoprimoCosmology(engine='class', fiducial='DESI', requirements=_lensing_requirements())
        with warnings.catch_warnings():  # on CLASS < 3.3, the lensed C_ell's own HMcode is 2016 (warned): not what is tested here
            warnings.filterwarnings('ignore', message='lensing with engine')
            results = _lensing_results(cosmo)
        np.testing.assert_allclose(results['pk'], camb_lensing['pk'], rtol=2e-3)
        np.testing.assert_allclose(results['pk_nl'], camb_lensing['pk_nl'], rtol=3e-3)
        np.testing.assert_allclose(results['pk_nl'] / results['pk'], camb_lensing['pk_nl'] / camb_lensing['pk'], rtol=1e-3)
        np.testing.assert_allclose(results['chi'], camb_lensing['chi'], rtol=1e-5)

    def test_class_lensing_preset(self):
        """The CMB-lensing preset is HMCode2020 on CLASS too: on CLASS < 3.3 (which ignores `hmcode_version`) cosmoprimo's warning; on CLASS >= 3.3,
        C_L^pp against CAMB's, measured -0.13% to -0.01% for L 100-763 (-0.38% to -0.16% with HMcode2016 on CLASS)."""
        from desilike.base import build
        from cosmoprimo.classy import get_class_version
        from desilike.theories.primordial_cosmology import CosmoprimoCosmology

        def lens_potential(engine):
            cosmo = CosmoprimoCosmology(engine=engine, fiducial='DESI', requirements={'harmonic.lens_potential_cl': [{'ellmax': 800}]})
            build(cosmo)()
            return np.asarray(cosmo.get_harmonic().lens_potential_cl(ellmax=800)['pp'])

        if get_class_version() < (3, 3):
            with pytest.warns(UserWarning, match='HMcode2016, not HMcode2020'):
                lens_potential('class')
            return
        np.testing.assert_allclose(lens_potential('class')[100:764], lens_potential('camb')[100:764], rtol=2e-3)

    def test_ace_hmcode2020(self, jaxace, camb_lensing):
        """jaxmapse's HMCode2020 on the ACE networks against CAMB's mead2020 (at kmax_pk = 200 h/Mpc): measured 1.8e-3 through z = 2
        up to k = 5 h/Mpc (the linear networks' own level), 3.1e-3 at z = 4 (2.2e-2 with CAMB at its default kmax_pk = 10); and under jit."""
        from desilike.base import build
        from desilike.theories.primordial_cosmology import ACECosmology

        cosmo = ACECosmology(engine='ace', fiducial='DESI', requirements=_lensing_requirements())
        pipe = build(cosmo)
        jax.jit(pipe)({})
        results = _lensing_results(cosmo)
        np.testing.assert_allclose(results['pk_nl'][:-1], camb_lensing['pk_nl'][:-1], rtol=3e-3)
        np.testing.assert_allclose(results['pk_nl'][-1], camb_lensing['pk_nl'][-1], rtol=5e-3)
        np.testing.assert_allclose(results['pk'], camb_lensing['pk'], rtol=3e-3)
        np.testing.assert_allclose(results['chi'], camb_lensing['chi'], rtol=1e-5)
        assert abs(results['z_star'] / camb_lensing['z_star'] - 1.) < 1e-2  # ACE: the Hu & Sugiyama fit; CAMB: its own

    def test_a_non_linear_leaf_is_not_routed(self):
        """Emulating a cosmology: no analytic scaling survives HMCode, so the non-linear spectrum keeps every
        parameter on the grid, and the linear one beside it is routed as before."""
        from desilike.emulators import Emulator

        cosmo = _fourier_cosmology(engine='camb', extra={'fourier.pk': [{'of': 'delta_cb', 'z': Z, 'k': K}, {'of': 'theta_cb', 'z': Z, 'k': K},
                                                                         {'of': 'delta_m', 'z': Z, 'k': K, 'non_linear': True}]})
        emulator = Emulator(cosmo, _space(*BOUNDS))
        info = emulator._leaf_info()
        assert info['fourier.pk|non_linear=True|of=delta_m,delta_m']['kind'] == 'pk_nl'
        assert info['fourier.pk|of=delta_cb,delta_cb']['kind'] == 'pk'
        assert set(emulator.params) == set(BOUNDS)
