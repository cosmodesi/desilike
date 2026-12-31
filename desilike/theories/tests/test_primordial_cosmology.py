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
        cosmo = CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI')
        cosmo.add_requirements({'fourier.pk': [{'of': 'delta_cb', 'z': 1., 'k': k}]})
        build(cosmo)()
        result = cosmo.get('fourier.pk', of='delta_cb', z=1., k=k)
        assert result is not None

    def test_section_proxy(self):
        """cosmo.get_fourier().pk(...)/get_background().efunc(...)/etc. match the equivalent
        flat cosmo.get(...) calls exactly."""
        from desilike.base import build
        from desilike.theories.primordial_cosmology import CosmoprimoCosmology

        k = np.linspace(0.01, 0.2, 10)
        cosmo = CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI')
        cosmo.add_requirements({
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

    @pytest.mark.parametrize('engine', ['eisenstein_hu', 'camb'])
    def test_a_build_registers_what_is_read(self, engine):
        """A consumer reading the cosmology at a fixed redshift without add_requirements gets what one registering it gets: the build
        registers the read (at an unregistered key, or off the registered grid), with a JAX-native engine and an external one."""
        from desilike.base import build, get_params, Calculator
        from desilike.theories.primordial_cosmology import CosmoprimoCosmology

        class DistanceRatio(Calculator):

            def __init__(self, cosmo, z=0.51, registered_z=None):
                self.cosmo = cosmo

            def __post_init__(self, cosmo, z=0.51, registered_z=None):
                self._z = z
                if registered_z is not None:
                    self.cosmo.add_requirements({'background.comoving_transverse_distance': [{'z': registered_z}], 'thermodynamics.rs_drag': None})

            def __call__(self):
                self.ratio = self.cosmo.get('background.comoving_transverse_distance', z=self._z) / self.cosmo.get_thermodynamics().rs_drag
                return self.ratio

            def tree_flatten(self):
                return [self.ratio], None

            @classmethod
            def tree_unflatten(cls, aux, children):
                obj = object.__new__(cls)
                obj.ratio = children[0]
                return obj

        ratios = {}
        for registered_z in [0.51, None, 0.5]:
            cosmo = CosmoprimoCosmology(engine=engine, fiducial='DESI')
            pipe = build(DistanceRatio(cosmo, registered_z=registered_z))
            point = {param.name: float(param.value) for param in get_params(cosmo) if param.varied}
            shifted = {**point, 'h': point['h'] * 1.02}
            ratios[registered_z] = (pipe(point), jax.jit(pipe)(shifted))
            assert ('background.comoving_transverse_distance', ()) in cosmo._requirements
            assert 0.51 in cosmo._requirements[('background.comoving_transverse_distance', ())]['z']
        for registered_z in [None, 0.5]:
            np.testing.assert_allclose(ratios[registered_z], ratios[0.51], rtol=1e-12)
        assert not np.allclose(ratios[0.51][0], ratios[0.51][1])

    def test_a_build_registers_the_redshifts_snap_batches(self):
        """Calculators of one class at three redshifts, which the build snaps (one ``jax.vmap``, the redshift batched): none registers its
        redshift, the build registers all three in one pass, and the snapped jitted graph gives what they give one by one."""
        import jax.numpy as jnp
        from desilike.base import build, get_params, Calculator
        from desilike.context import override
        from desilike.theories.primordial_cosmology import CosmoprimoCosmology

        class Distance(Calculator):

            def snap_flatten(self):
                return (self._z,), ()

            def snap_unflatten(self, children):
                self._z, = children

            def __init__(self, cosmo, z=0.5):
                self.cosmo = cosmo

            def __post_init__(self, cosmo, z=0.5):
                self._z = float(z)

            def __call__(self):
                self.distance = self.cosmo.get('background.comoving_transverse_distance', z=self._z)

            def tree_flatten(self):
                return [self.distance], None

            @classmethod
            def tree_unflatten(cls, aux, children):
                obj = object.__new__(cls)
                obj.distance = children[0]
                return obj

        class Distances(Calculator):

            def __init__(self, distances):
                self.distances = distances

            def __call__(self):
                self.value = jnp.stack([distance.distance for distance in self.distances])
                return self.value

            def tree_flatten(self):
                return [self.value], None

            @classmethod
            def tree_unflatten(cls, aux, children):
                obj = object.__new__(cls)
                obj.value = children[0]
                return obj

        cosmo = CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI')
        redshifts = [0.51, 0.71, 0.93]
        pipe = build(Distances([Distance(cosmo, z=z) for z in redshifts]))
        assert pipe._records   # the abstract pass ran (an eager build, its fallback, records nothing)
        assert [len(plan['members']) for plan in pipe._snap_plans] == [3]
        np.testing.assert_array_equal(cosmo._requirements[('background.comoving_transverse_distance', ())]['z'], redshifts)
        point = {param.name: float(param.value) for param in get_params(cosmo) if param.varied}
        point['h'] *= 1.02
        snapped = jax.jit(pipe)(point)
        with override(pipe, snap=False):
            unsnapped = jax.jit(pipe)(point)
        np.testing.assert_allclose(snapped, unsnapped, rtol=1e-12)
        np.testing.assert_allclose(pipe(point), snapped, rtol=1e-12)
        np.testing.assert_allclose(snapped, cosmo._cosmo.comoving_transverse_distance(redshifts), rtol=1e-12)

    def test_a_read_outside_any_trace_is_computed_on_demand(self):
        """After a call, a read of what nothing registered registers it and computes the cosmology again at the parameters of that call;
        a cosmology takes no ``requirements=``."""
        from desilike.base import build, get_params
        from desilike.theories.primordial_cosmology import CosmoprimoCosmology

        with pytest.raises(TypeError, match='requirements='):
            CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI', requirements={'background.efunc': [{'z': 1.}]})
        cosmo = CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI')
        with pytest.raises(KeyError, match='build it first'):
            cosmo.get('background.efunc', z=0.3)
        pipe = build(cosmo)
        point = {param.name: float(param.value) for param in get_params(cosmo) if param.varied}
        point['h'] *= 1.02
        pipe(point)
        efunc = cosmo.get('background.efunc', z=[0.3, 1.2])
        np.testing.assert_allclose(efunc, cosmo._cosmo.efunc([0.3, 1.2]), rtol=1e-12)
        assert ('background.efunc', ()) in cosmo._requirements
        np.testing.assert_allclose(cosmo.get('background.efunc', z=1.2), efunc[1], rtol=1e-12)

    def test_a_value_given_to_the_build_registers_what_it_reads(self):
        """A value given to the build (``build(cosmo, derived=...)``) reading the cosmology: what it asks for is registered by the build's
        trace, as a calculator's reads are, and under jit it is the cosmology's at the point evaluated."""
        from desilike.base import build, get_params
        from desilike.theories.primordial_cosmology import CosmoprimoCosmology

        cosmo = CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI')
        graph = build(cosmo, derived={'efunc_07': lambda: cosmo.get('background.efunc', z=0.7)})
        assert ('background.efunc', ()) in cosmo._requirements
        point = {param.name: float(param.value) for param in get_params(cosmo) if param.varied}
        jitted = jax.jit(lambda point: graph(point, return_derived=True)[1])
        for factor in [1.02, 0.98]:
            shifted = {**point, 'h': point['h'] * factor}
            derived = jitted(shifted)
            graph(shifted)
            np.testing.assert_allclose(derived['efunc_07'], cosmo._cosmo.efunc(0.7), rtol=1e-12)
        assert not np.allclose(jitted({**point, 'h': point['h'] * 1.02})['efunc_07'], jitted(point)['efunc_07'])

    def test_a_cosmology_no_graph_computes_is_read_as_a_constant(self):
        """A calculator reading a cosmology it holds privately (the fiducial of a fixed template), which no graph computes: what it reads
        is registered by the build and computed at that cosmology's parameters, a constant of the traced graph."""
        from desilike.base import build, get_params, Calculator
        from desilike.theories.primordial_cosmology import CosmoprimoCosmology

        class DistanceRatio(Calculator):

            def __init__(self, cosmo, z=0.51):
                self.cosmo = cosmo
                self._fiducial = CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI')
                build(self._fiducial)()

            def __post_init__(self, cosmo, z=0.51):
                self._z = z

            def __call__(self):
                self.ratio = (self.cosmo.get('background.comoving_transverse_distance', z=self._z)
                              / self._fiducial.get('background.comoving_transverse_distance', z=self._z))
                return self.ratio

            def tree_flatten(self):
                return [self.ratio], None

            @classmethod
            def tree_unflatten(cls, aux, children):
                obj = object.__new__(cls)
                obj.ratio = children[0]
                return obj

        cosmo = CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI')
        calculator = DistanceRatio(cosmo)
        pipe = build(calculator)
        point = {param.name: float(param.value) for param in get_params(cosmo) if param.varied}
        np.testing.assert_allclose(jax.jit(pipe)(point), 1., rtol=1e-12)
        shifted = {**point, 'h': point['h'] * 1.02}
        ratio = jax.jit(pipe)(shifted)
        np.testing.assert_allclose(pipe(shifted), ratio, rtol=1e-12)
        expected = cosmo._cosmo.comoving_transverse_distance(0.51) / calculator._fiducial._cosmo.comoving_transverse_distance(0.51)
        np.testing.assert_allclose(ratio, expected, rtol=1e-12)
        assert not np.allclose(ratio, 1.)

    def test_gravity(self):
        """'background.gravity' has four coefficients at each redshift; those of general relativity unless the cosmology has another theory, and an
        error for the engines and parameters of other theories, which do not give it."""
        from desilike.base import build
        from desilike.parameter import Parameter
        from desilike.theories import CosmoprimoCosmology
        z = np.linspace(0., 2., 5)
        cosmo = CosmoprimoCosmology(engine='eisenstein_hu')
        several, single = build(cosmo, output=lambda: (cosmo.get_background().gravity(z=z), cosmo.get_background().gravity(z=0.5)))()
        assert np.array_equal(several, np.tile([1., 1., 0., 0.], (5, 1))) and np.array_equal(single, [1., 1., 0., 0.])

        with pytest.raises(ValueError, match='ebax'):
            CosmoprimoCosmology(engine='class', model='hu_sawicki')
        params = CosmoprimoCosmology.propose_params()
        params.set(Parameter('mu1', value=1.))
        from desilike.theories.primordial_cosmology import _get_gravity_in_general_relativity
        for engine, names in [('isitgr', ['h']), ('ace', [param.name for param in params])]:
            with pytest.raises(NotImplementedError, match='strength of gravity'):
                _get_gravity_in_general_relativity(engine, names, z)
        with pytest.raises(NotImplementedError, match='interacting'):
            build(cosmo, output=lambda: cosmo.get_background().exchange(z=z))()

    def test_exchange(self):
        """The cosmology declares the parameters of the dark sector, and 'background.exchange' has the friction, attraction and dilution of the growth."""
        pytest.importorskip('ebax')
        from cosmoprimo.ebax import MODELS
        from desilike.base import build
        from desilike.theories import CosmoprimoCosmology
        for model, values in MODELS.items():
            names = CosmoprimoCosmology(engine='ebax', model=model).params.names()
            assert set(values) < set(names) and 'Omega_k' not in names and ('wa_fld' in names) != ('wp' in values)
        assert 'Omega_k' in CosmoprimoCosmology(engine='eisenstein_hu').params and 'Omega_k' not in CosmoprimoCosmology(engine='ebax').params

        cosmo, z = CosmoprimoCosmology(engine='ebax', model='interacting'), np.linspace(0., 3., 4)
        cosmo.add_requirements({f'background.{name}': [{'z': z}] for name in ['exchange', 'Omega_cdm', 'Omega_b', 'Omega_ncdm_tot']})

        def output():
            background = cosmo.get_background()
            matter = background.Omega_cdm(z=z) + background.Omega_b(z=z)
            return background.exchange(z=z), matter, 1. - matter - background.Omega_ncdm_tot(z=z)

        exchange, matter, dark_energy = jax.jit(build(cosmo, output=output))({'dark_exchange': -0.3})
        assert exchange.shape == (4, 3)
        assert np.allclose(exchange[:, 1], 1.5 * matter, rtol=1e-4) and np.allclose(exchange[:, 2], -0.3 * dark_energy / matter, rtol=0., atol=1e-3)  # up to radiation

    def test_several_redshifts_and_wavenumbers(self):
        """A spectrum read at several redshifts and wavenumbers has one axis for each, and redshifts may be larger than those that engines tabulate by default."""
        from desilike.base import build
        from desilike.theories import CosmoprimoCosmology
        cosmo, z, k = CosmoprimoCosmology(engine='class'), np.array([20., 0., 0.5]), np.geomspace(1e-3, 1., 5)

        def output():
            fourier = cosmo.get_fourier()
            return fourier.pk(of='delta_cb', z=z, k=k), [fourier.pk(of='delta_cb', z=redshift, k=k) for redshift in z], fourier.pk(of='delta_cb', z=z, k=k[2])

        several, separate, single = build(cosmo, output=output)()
        assert several.shape == (3, 5) and np.array_equal(several, separate) and np.array_equal(single, several[:, 2]) and np.all(several > 0.)

    def test_gravity_models(self):
        """The cosmology declares the parameters of the theory of gravity, and gives its strength, also in compiled functions."""
        pytest.importorskip('ebax')
        from desilike.base import build
        from desilike.theories import CosmoprimoCosmology
        z, k2 = np.linspace(0., 2., 5), 0.1**2

        def get_strength(model, **values):
            cosmo = CosmoprimoCosmology(engine='ebax', model=model)
            assert set(values) < set(cosmo.params.names()) and 'Omega_k' not in cosmo.params
            cosmo.add_requirements({'background.gravity': [{'z': z}], 'background.efunc': [{'z': z}]})

            def output():
                h1, d0, n3, n5 = cosmo.get_background().gravity(z=z).T
                return h1 * (d0 + n5 * k2) / (d0 + n3 * k2), cosmo.get_background().efunc(z=z)

            return jax.jit(build(cosmo, output=output))(values)

        strength, efunc = get_strength('mu_sigma', mu0=0.3)
        assert np.allclose(strength[0], 1.3) and np.allclose(strength[1:], 1. + 0.3 / efunc[1:]**2, rtol=1e-3)
        strength, efunc = get_strength('hu_sawicki', fR0=1e-5)
        # square of the comoving Compton wavelength, with (c / H_0)^2 in (Mpc / h)^2 and n_fR = 1
        Omega_m, Omega_de = 0.3151, 0.6849
        wavelength2 = 2. * 1e-5 * 2997.92458**2 * (1. + z)**2 * (Omega_m + 4. * Omega_de)**2 / (Omega_m * (1. + z)**3 + 4. * Omega_de)**3
        assert np.allclose(strength, 1. + k2 * wavelength2 / (1. + k2 * wavelength2) / 3., rtol=1e-3)
        # beta = 1 + 2 r_c H (1 + H' / (3 H^2)), with r_c = c / H_0 and Omega_m(z) = (1 + z)^3 Omega_m / E^2
        strength, efunc = get_strength('ndgp', omega_rc=0.6736**2 / 4.)
        assert np.allclose(strength, 1. + 1. / (3. * (1. + 2. * efunc * (1. - 0.5 * 0.3151 * (1. + z)**3 / efunc**2))), rtol=1e-3)

    def test_theories_without_solution(self):
        """Where the perturbations have no solution, spectra are finite and the cosmology's constraint is positive: a hard wall in the posterior by default, or a finite penalty."""
        pytest.importorskip('ebax')
        from desilike.base import GaussianLikelihood, Posterior, Prior, build, get_params
        from desilike.context import override
        from desilike.theories import CosmoprimoCosmology
        assert not get_params(CosmoprimoCosmology(engine='ebax'), filter='constraint')
        z, k = 0.5, np.linspace(0.01, 0.1, 10)
        for model, name, inside, outside in [('mu_sigma', 'mu0', 0.9, 1.5), ('growth_index', 'gamma_0', 0.5, 0.1), ('propto_omega', 'c_B', 0.5, -1.), ('interacting', 'dark_exchange', 0.5, 0.95)]:
            cosmo = CosmoprimoCosmology(engine='ebax', model=model)
            assert get_params(cosmo, filter='constraint').names() == ['ebax_domain']
            for param in cosmo.params: param.update(fixed=param.name != name)
            graph = build(cosmo, output=lambda cosmo=cosmo: cosmo.get_fourier().pk(of='delta_cb', z=z, k=k))
            for run in [graph, jax.jit(graph)]:
                assert all(np.all(np.isfinite(run({name: value}))) and np.all(run({name: value}) > 0.) for value in [inside, outside]), model
            violations = [float(graph({name: value}, return_derived=True)[1]['ebax_domain']) for value in [inside, outside]]
            assert violations[0] == 0. and violations[1] > 0., (model, violations)

        class Likelihood(GaussianLikelihood):

            def __init__(self, cosmo):
                self.cosmo = cosmo
                self.flatdata, self.precision = np.full(10, 1e4), np.eye(10) * 1e-8

            def __call__(self):
                self.flattheory = self.cosmo.get_fourier().pk(of='delta_cb', z=z, k=k)
                return super().__call__()

        cosmo = CosmoprimoCosmology(engine='ebax', model='mu_sigma')
        for param in cosmo.params: param.update(fixed=param.name != 'mu0')
        posterior = build(Posterior(Likelihood(cosmo), Prior(cosmo.params['mu0'])))
        assert np.isfinite(posterior({'mu0': 0.9})) and posterior({'mu0': 1.05}) == -np.inf
        with override(posterior, constraints=None): reference = posterior({'mu0': 1.05})
        with override(posterior, constraints='soft'):
            assert np.isclose(posterior({'mu0': 1.05}), reference - 0.5 * (0.06 / 0.01)**2)  # the limit is 0.99
            assert jax.grad(lambda mu0: posterior({'mu0': mu0}))(1.05) < -500.

    def test_a_eq(self):
        """'background.a_eq' on a JAX-native engine: the closed form omega_r / (omega_b + omega_cdm), its derivative, and the root of
        rho_b + rho_cdm = rho_r where cold dark matter does not scale as a^-3."""
        import cosmoprimo
        from desilike.base import build
        from desilike.theories.primordial_cosmology import CosmoprimoCosmology, _compute_a_eq

        cosmo = CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI')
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

        `wallish2018` and `hinton2017` run numpy at every point: the build of a traced cosmology using them raises
        and says what to take instead, one evaluated outside JAX (CLASS here) holds them as the others.
        """
        from desilike.base import build
        from desilike.theories.primordial_cosmology import CosmoprimoCosmology

        k = np.geomspace(1e-3, 0.5, 60)
        requirements = {'fourier.pk_now': [{'of': 'delta_cb', 'engine': engine, 'z': [0.5, 1.1], 'k': k}]}
        traceable = engine == 'peakaverage'
        if not traceable:
            cosmo = CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI')
            cosmo.add_requirements(requirements)
            with pytest.raises(Exception) as excinfo:
                build(cosmo)
            assert any(f"filter engine '{engine}' runs numpy at every point" in note for note in excinfo.value.__notes__)
        cosmo = CosmoprimoCosmology(engine='eisenstein_hu' if traceable else 'class', fiducial='DESI')
        cosmo.add_requirements(requirements)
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
        node_state['is_tracing'], threaded in by graph.py's _run_graph and run_or_cache): an
        unphysical point (e.g. omega_cdm < 0) still raises in plain eager use (matching the
        JAX-native engine's behavior, see test below -- though here the underlying
        CosmologyInputError comes back wrapped by pure_callback, e.g. as
        jax.errors.JaxRuntimeError or ValueError depending on the JAX/backend version; assert
        broadly on Exception rather than pin an exact wrapper type), but under jax.jit falls
        back to the (valid) fiducial cosmology for shapes and NaNs every result instead of
        crashing.

        Reads results via return_derived=True rather than cosmo.get(...) after the call:
        graph.py's _run_graph resets a traced node's __dict__ back to its pre-call snapshot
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
        cosmo0 = CosmoprimoCosmology(engine='class', fiducial='DESI')
        cosmo0.add_requirements(requirements)
        vc = get_params(cosmo0)
        vc.set(Parameter('Omega_m', value=0.0, derived=True))
        cosmo = CosmoprimoCosmology(engine='class', fiducial='DESI', params=vc)
        cosmo.add_requirements(requirements)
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
        cosmo = CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI')
        cosmo.add_requirements({'fourier.pk': [{'of': 'delta_cb', 'z': 0.5, 'k': k}]})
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
        cosmo.update(params=params)
        cosmo.add_requirements({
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
        cosmo.update(params=params)
        cosmo.add_requirements({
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
        cosmo = ACECosmology(engine='ace', fiducial='DESI')
        cosmo.add_requirements({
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
        # conventions on offer differ by 3.3% (see the background branch of ACECosmology.__call__).  Measured: 1.3e-4 / 1.2e-4.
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
            cosmo = ACECosmology(engine=engine, base_dir=base_dir, fiducial='DESI')
            cosmo.add_requirements({'harmonic.lensed_cl': [{'ellmax': ellmax}],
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
                             base_dir=base_dir, fiducial='DESI')
        cosmo.add_requirements({'harmonic.lensed_cl': [{'ellmax': ellmax}]})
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
            cosmo = ACECosmology(engine='ace', fiducial='DESI')
            cosmo.add_requirements({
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
            cosmo = ACECosmology(engine=engine, fiducial='DESI')
            cosmo.add_requirements({'harmonic.lensed_cl': [{'ellmax': 100}]})
            pipe = build(cosmo)
        except (FileNotFoundError, ValueError, KeyError) as exc:
            pytest.skip(f'20k Capse set not available: {exc}')
        assert cosmo._linear_constraints == [(['w0_fld', 'wa_fld'], -0.5)]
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
        cosmology = ACECosmology(engine='ace')
        cosmology.add_requirements({'fourier.sigma8_z': [{'of': 'delta_cb', 'z': 0.}]})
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
        keeps cosmo's own extra/nuisance params (mu1, Sigma1, ...) unchanged, and returns cosmo
        itself, at the fiducial point: what it was not asked is computed there on demand."""
        import cosmoprimo
        from desilike.base import build, get_params
        from desilike.parameter import Parameter
        from desilike.theories.primordial_cosmology import ACECosmology, _get_fiducial

        cosmo = ACECosmology(engine='isitgr', base_dir=self.emulator_base_dir, fiducial='DESI')
        params = get_params(cosmo)
        for name in ['mu1', 'mu2', 'mu3', 'mu4', 'Sigma1', 'Sigma2', 'Sigma3', 'Sigma4']:
            params.set(Parameter(name, value=1.0, ref={'dist': 'norm', 'loc': 1.0, 'scale': 0.1},
                                  fixed=True, prior={'dist': 'uniform', 'limits': [-3., 3.]}))
        cosmo.update(params=params)
        cosmo.add_requirements({'background.comoving_transverse_distance': [{'z': 0.1}]})
        build(cosmo)()

        cosmo2 = _get_fiducial('DESI', calculator=cosmo)
        assert cosmo2 is cosmo

        desi = cosmoprimo.fiducial.DESI()
        assert np.isclose(cosmo2._param_values['h'], desi['h'])
        assert np.isclose(cosmo2._param_values['mu1'], 1.0)  # extra param kept unchanged

        result = cosmo2.get_background().comoving_transverse_distance(z=0.1)
        # a read of what nothing registered (z = 0.3), computed on demand at the fiducial point
        distances = cosmo2.get_background().comoving_transverse_distance(z=[0.1, 0.3])
        np.testing.assert_allclose(distances[0], result, rtol=1e-12)
        assert np.isclose(cosmo2._param_values['h'], desi['h'])
        assert distances[1] > distances[0]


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
    cosmo = CosmoprimoCosmology(engine=engine, fiducial='DESI', params=params)
    cosmo.add_requirements(requirements)
    return cosmo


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
    cosmo = CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI', params=params)
    cosmo.add_requirements({'fourier.pk': [{'of': 'delta_cb', 'z': Z, 'k': K}],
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

        cosmo = CosmoprimoCosmology(engine=engine, fiducial=fiducial)
        cosmo.add_requirements(requirements or self.REQUIREMENTS)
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
        assert all(float(np.asarray(node.value)) == 0. for node in cosmo.engine_constraints.values())
        self._run(cosmo, h=0.76, omega_cdm=0.1201)                          # h above (0.64, 0.72)
        assert float(np.asarray(cosmo.engine_constraints['box'].value)) > 0.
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

    cosmo = CosmoprimoCosmology(engine='camb', fiducial='DESI')
    cosmo.add_requirements(_lensing_requirements())
    return _lensing_results(cosmo)


class TestLensingRequirements:

    def test_non_linear_false_is_the_linear_requirement(self):
        """non_linear=False names the linear spectrum; non_linear=True is a requirement of its own."""
        from desilike.theories.primordial_cosmology import CosmoprimoCosmology

        cosmo = CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI')
        cosmo.add_requirements({
            'fourier.pk': [{'of': 'delta_m', 'z': 1., 'k': K_NL}, {'of': 'delta_m', 'z': 1., 'k': K_NL, 'non_linear': False},
                           {'of': 'delta_m', 'z': 1., 'k': K_NL, 'non_linear': True}]})
        assert sorted(dict(spec_key[1]).get('non_linear', False) for spec_key in cosmo._requirements) == [False, True]

    def test_non_linear_is_refused_where_not_served(self, jaxace):
        """No HMCode on eisenstein_hu; on ACE, total matter only (the HMCode inputs are P_mm and P_cb)."""
        from desilike.base import build
        from desilike.theories.primordial_cosmology import ACECosmology, CosmoprimoCosmology

        cosmo = CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI')
        cosmo.add_requirements({
            'fourier.pk': [{'of': 'delta_m', 'z': 1., 'k': K_NL, 'non_linear': True}]})
        with pytest.raises(NotImplementedError, match='HMCode2020'):
            build(cosmo)()
        cosmo = ACECosmology(engine='ace', fiducial='DESI')
        cosmo.add_requirements({'fourier.pk': [{'of': 'delta_cb', 'z': 1., 'k': K_NL, 'non_linear': True}]})
        with pytest.raises(NotImplementedError, match='HMCode2020'):
            build(cosmo)

    def test_z_star_is_the_engines(self, camb_lensing, jaxace):
        """The engine's own z_star: CAMB's (optical depth), CLASS's; on ACE (no recombination) the Hu & Sugiyama (1996) fit of the
        Eisenstein-Hu engine, differentiable, 0.6% above CAMB's at the DESI fiducial (chi_star ~1e-4)."""
        import cosmoprimo
        from desilike.base import build
        from desilike.theories.primordial_cosmology import ACECosmology, CosmoprimoCosmology

        camb = cosmoprimo.fiducial.DESI(engine='camb')
        assert np.isclose(camb_lensing['z_star'], camb.get_thermodynamics().z_star, rtol=1e-10)
        cosmo = CosmoprimoCosmology(engine='class', fiducial='DESI')
        cosmo.add_requirements({'thermodynamics.z_star': None})
        build(cosmo)()
        assert np.isclose(float(cosmo.get('thermodynamics.z_star')), cosmoprimo.fiducial.DESI(engine='class').get_thermodynamics().z_star, rtol=1e-10)
        cosmo = ACECosmology(engine='ace', fiducial='DESI')
        cosmo.add_requirements({'thermodynamics.z_star': None})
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

        cosmo = CosmoprimoCosmology(engine='class', fiducial='DESI')
        cosmo.add_requirements(_lensing_requirements())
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
            cosmo = CosmoprimoCosmology(engine=engine, fiducial='DESI')
            cosmo.add_requirements({'harmonic.lens_potential_cl': [{'ellmax': 800}]})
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

        cosmo = ACECosmology(engine='ace', fiducial='DESI')
        cosmo.add_requirements(_lensing_requirements())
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
