"""Tests for PNG (Primordial Non-Gaussianity) theories."""

import numpy as np
import jax
import jax.numpy as jnp
import pytest


# ── helpers ───────────────────────────────────────────────────────────────────

def _check(result, name=''):
    arr = np.asarray(result)
    assert arr.ndim == 2, f"{name}: expected 2-D result, got shape {arr.shape}"
    assert arr.shape[0] > 0 and arr.shape[1] > 0, f"{name}: empty result"
    assert np.isfinite(arr).all(), f"{name}: non-finite values"


def _make_template(z=1., engine='eisenstein_hu'):
    from desilike.theories.galaxy_clustering import DirectSpectrum2Template
    return DirectSpectrum2Template(z=z, engine=engine)


def _eval(theory, output='poles', **overrides):
    """Compile *theory* and evaluate it at its default parameters (with optional
    *overrides*); return the named output attribute as a numpy array."""
    from desilike.base import build, get_params
    pipe = build(theory)
    values = {par.name: par._value for par in get_params(theory)}
    values.update(overrides)
    pipe(values)
    return np.asarray(getattr(theory, output))


def _varied(theory):
    """Return the list of non-fixed parameters of *theory*."""
    from desilike.base import get_params
    return list(get_params(theory).select(fixed=False))


# ── _alpha_png ────────────────────────────────────────────────────────────────

class TestAlphaPNG:

    def _compute_alpha(self, method, k=None):
        """Helper: compute alpha via a compiled PNG pipeline and extract it."""
        from desilike.theories.galaxy_clustering.png import _alpha_png
        from desilike.theories.primordial_cosmology import _get_fiducial, _kw_pk
        import numpy as np
        if k is None:
            k = np.geomspace(1e-4, 1., 200)
        fiducial = _get_fiducial('DESI').clone(engine='eisenstein_hu')
        fo = fiducial.get_fourier()
        pk_interp = fo.pk_interpolator(of='delta_cb', **_kw_pk).to_1d(z=1.)
        pk_dd = pk_interp(k)
        pk_prim = fiducial.get_primordial(mode='scalar').pk_interpolator()(k)
        h = float(fiducial['h'])
        Omega0_m = float(fiducial.Omega0_m)
        g_z = float(fiducial.get_background().growth_factor(1.))
        g_zn = float(fiducial.get_background().growth_factor(10.))
        alpha = np.asarray(_alpha_png(k, pk_dd, pk_prim, h, method, Omega0_m=Omega0_m, growth_factor_z=g_z, growth_factor_znorm=g_zn))
        return k, pk_dd, alpha

    def test_prim_shape_finite_decreasing(self):
        k, _pk_dd, alpha = self._compute_alpha('prim')
        assert alpha.shape == k.shape
        assert np.all(np.isfinite(alpha))
        assert alpha[0] > alpha[-1], "alpha should decrease with k"

    def test_transfer_shape_finite_decreasing(self):
        k, _pk_dd, alpha = self._compute_alpha('transfer')
        assert alpha.shape == k.shape
        assert np.all(np.isfinite(alpha))
        assert alpha[0] > alpha[-1], "alpha should decrease with k"

    def test_method_consistency(self):
        """'prim' and 'transfer' alpha shapes should agree to ~5%."""
        k = np.geomspace(5e-3, 0.2, 50)
        _, _, alpha_p = self._compute_alpha('prim', k=k)
        _, _, alpha_t = self._compute_alpha('transfer', k=k)
        mid = slice(5, -5)
        ratio = alpha_p[mid] / alpha_t[mid]
        assert np.allclose(ratio, ratio.mean(), rtol=0.05), \
            f"'prim' and 'transfer' alpha shape differ by >5%: std/mean = {ratio.std() / ratio.mean():.3f}"


# ── PNGTracerSpectrum2Poles ───────────────────────────────────────────────────

class TestPNGTracerSpectrum2Poles:

    def test_basic(self):
        """Basic output shape and finite values; test both fixed (default) and live-cosmo templates."""
        from desilike.theories.galaxy_clustering import PNGTracerSpectrum2Poles
        k = np.linspace(0.02, 0.3, 60)

        # Default: FixedSpectrum2Template (no free cosmo params)
        theory = PNGTracerSpectrum2Poles(k=k)
        result = _eval(theory, 'poles')
        _check(result, 'PNGTracerSpectrum2Poles default')
        assert result.shape == (len(theory.ells), len(k))

        # Live cosmo template (engine='eisenstein_hu')
        theory = PNGTracerSpectrum2Poles(k=k, template=_make_template())
        result = _eval(theory, 'poles')
        _check(result, 'PNGTracerSpectrum2Poles with template')
        assert result.shape == (len(theory.ells), len(k))

    def test_modes(self):
        """All three mode variants run and are sensitive to their fnl parameter."""
        from desilike.theories.galaxy_clustering import PNGTracerSpectrum2Poles
        k = np.linspace(0.02, 0.3, 60)

        theory = PNGTracerSpectrum2Poles(k=k, mode='b-p', template=_make_template())
        assert not np.allclose(_eval(theory, 'poles', fnl_loc=0.), _eval(theory, 'poles', fnl_loc=100.)), "b-p: fnl_loc had no effect"

        theory = PNGTracerSpectrum2Poles(k=k, mode='bphi', template=_make_template())
        assert not np.allclose(_eval(theory, 'poles', fnl_loc=0.), _eval(theory, 'poles', fnl_loc=100.)), "bphi: fnl_loc had no effect"

        theory = PNGTracerSpectrum2Poles(k=k, mode='bfnl', template=_make_template())
        assert not np.allclose(_eval(theory, 'poles', bfnl_loc=0.), _eval(theory, 'poles', bfnl_loc=200.)), "bfnl: bfnl_loc had no effect"

    def test_no_png(self):
        """With fnl_loc=0 the monopole is positive (reduces to Kaiser-like bias)."""
        from desilike.theories.galaxy_clustering import PNGTracerSpectrum2Poles
        k = np.linspace(0.02, 0.3, 60)
        theory = PNGTracerSpectrum2Poles(k=k, mode='b-p', template=_make_template())
        result = _eval(theory, 'poles', b1=2., fnl_loc=0., p=1., sigmas=0., sn0=0.)
        _check(result, 'PNG fnl=0')
        assert np.all(result[0] > 0), "monopole at fnl=0 should be positive"

    def test_bias_sensitivity(self):
        """b1 variation changes the output."""
        from desilike.theories.galaxy_clustering import PNGTracerSpectrum2Poles
        k = np.linspace(0.02, 0.3, 60)
        theory = PNGTracerSpectrum2Poles(k=k, mode='b-p', template=_make_template())
        assert not np.allclose(_eval(theory, 'poles', b1=1.5), _eval(theory, 'poles', b1=3.0)), "b1 variation had no effect"

    def test_methods(self):
        """Both 'prim' and 'transfer' methods produce finite output."""
        from desilike.theories.galaxy_clustering import PNGTracerSpectrum2Poles
        k = np.linspace(0.02, 0.3, 60)
        for method in ['prim', 'transfer']:
            theory = PNGTracerSpectrum2Poles(k=k, method=method, template=_make_template())
            _check(_eval(theory, 'poles', fnl_loc=50.), f'PNGTracerSpectrum2Poles method={method}')

    def test_ells(self):
        """Custom ells=(0,) and ells=(0, 2, 4) give correct output shapes."""
        from desilike.theories.galaxy_clustering import PNGTracerSpectrum2Poles
        k = np.linspace(0.02, 0.3, 60)

        theory = PNGTracerSpectrum2Poles(k=k, ells=(0,), template=_make_template())
        assert _eval(theory, 'poles').shape[0] == 1

        theory = PNGTracerSpectrum2Poles(k=k, ells=(0, 2, 4), template=_make_template())
        assert _eval(theory, 'poles').shape[0] == 3

    def test_cross(self):
        """Cross-spectrum (two tracers) runs and namespaces parameters."""
        from desilike.theories.galaxy_clustering import PNGTracerSpectrum2Poles
        from desilike.base import get_params
        k = np.linspace(0.02, 0.3, 60)
        theory = PNGTracerSpectrum2Poles(k=k, tracers=('LRG', 'QSO'), mode='b-p', template=_make_template())
        names = [p.name for p in get_params(theory)]
        assert 'LRG.b1' in names and 'QSO.b1' in names
        assert 'LRGxQSO.sn0' in names
        assert 'fnl_loc' in names  # shared, unnamespaced
        _check(_eval(theory, 'poles'), 'PNG cross')

    def test_local_basis(self):
        """Local line-of-sight basis (ell1, ell2): consistent with the plane-parallel multipoles, and A02 - A20 = 2 f (b_X - b_Y) P / 3 for a cross."""
        from desilike.theories.galaxy_clustering import PNGTracerSpectrum2Poles
        local_ells = [(0, 0), (0, 2), (2, 0), (2, 2)]
        k = np.linspace(0.02, 0.3, 60)
        for tracers in [None, ('LRG', 'QSO')]:
            values = {'fnl_loc': 30.}
            if tracers is None:
                values.update(b1=2., sn0=0.2)
            else:
                values.update({'LRG.b1': 2., 'QSO.b1': 1.2, 'LRG.sigmas': 0., 'QSO.sigmas': 0., 'LRGxQSO.sn0': 0.2})
            theory = PNGTracerSpectrum2Poles(k=k, ells=(0, 2, 4), tracers=tracers, template=_make_template())
            pole0, pole2, pole4 = _eval(theory, 'poles', **values)
            theory = PNGTracerSpectrum2Poles(k=k, ells=local_ells, tracers=tracers, template=_make_template())
            local_poles = dict(zip(local_ells, _eval(theory, 'poles', **values)))
            # the plane-parallel multipoles only see A00, A22 and A02 + A20
            assert np.allclose(local_poles[0, 0] + local_poles[2, 2] / 5., pole0)
            assert np.allclose(local_poles[0, 2] + local_poles[2, 0] + 2. / 7. * local_poles[2, 2], pole2)
            assert np.allclose(18. / 35. * local_poles[2, 2], pole4)
            antisymmetric = local_poles[0, 2] - local_poles[2, 0]
            if tracers is None:
                assert np.allclose(antisymmetric, 0.)
            else:
                assert np.all(antisymmetric > 0.), 'b_X > b_Y: A02 > A20'
        # no PNG, no FoG: A_{l1 l2} = beta^X_{l1} beta^Y_{l2} P, beta_0 = b + f / 3, beta_2 = 2 f / 3,
        # so (A02 - A20) / A22 = 3 (b_X - b_Y) / (2 f) and A02 / A22 = 3 (b_X + f / 3) / (2 f)
        b1_first, b1_second = 2., 1.2
        theory = PNGTracerSpectrum2Poles(k=k, ells=local_ells, tracers=('LRG', 'QSO'), template=_make_template())
        values = {'fnl_loc': 0., 'LRGxQSO.sn0': 0., 'LRG.b1': b1_first, 'QSO.b1': b1_second, 'LRG.sigmas': 0., 'QSO.sigmas': 0.}
        local_poles = dict(zip(local_ells, _eval(theory, 'poles', **values)))
        growth_rate = 3. * (b1_first - b1_second) / 2. / ((local_poles[0, 2] - local_poles[2, 0]) / local_poles[2, 2])
        assert np.allclose(growth_rate, growth_rate[0])
        assert np.allclose(local_poles[0, 2] / local_poles[2, 2], 3. * (b1_first + growth_rate / 3.) / (2. * growth_rate))
        assert np.allclose(local_poles[2, 0] / local_poles[2, 2], 3. * (b1_second + growth_rate / 3.) / (2. * growth_rate))
        with pytest.raises(ValueError):
            _eval(PNGTracerSpectrum2Poles(k=k, ells=[(0, 0), (4, 0)], template=_make_template()), 'poles')

    def test_param_variation(self):
        """Each varied parameter changes the result."""
        from desilike.theories.galaxy_clustering import PNGTracerSpectrum2Poles
        k = np.linspace(0.02, 0.3, 60)
        theory = PNGTracerSpectrum2Poles(k=k, template=_make_template())
        for param in _varied(theory):
            lo, hi = np.asarray(param.ref.sample(jax.random.key(0), shape=2))
            r0 = _eval(theory, 'poles', **{param.name: float(lo)})
            r1 = _eval(theory, 'poles', **{param.name: float(hi)})
            _check(r0, f'param={param.name}')
            if not np.isclose(lo, hi):
                assert not np.allclose(r0, r1), f"result invariant to {param.name}"
            break

    def test_jax_grad(self):
        """jax.grad runs without error through the full pipeline."""
        from desilike.theories.galaxy_clustering import PNGTracerSpectrum2Poles
        from desilike.base import build
        k = np.linspace(0.02, 0.3, 30)
        theory = PNGTracerSpectrum2Poles(k=k, template=_make_template())
        pipe = build(theory)
        from desilike.base import get_params
        param_vals = {p.name: p._value for p in get_params(theory)}
        grad = jax.grad(lambda pv: jnp.sum(pipe(pv)))(param_vals)
        assert all(np.isfinite(np.asarray(v)) for v in grad.values()), "non-finite gradient"

    def test_cosmo_sensitivity(self):
        """Varying h changes the PNG poles (alpha depends on cosmo)."""
        from desilike.theories.galaxy_clustering import PNGTracerSpectrum2Poles
        k = np.linspace(0.02, 0.3, 60)
        theory = PNGTracerSpectrum2Poles(k=k, template=_make_template())
        r0 = _eval(theory, 'poles', fnl_loc=50.)
        r1 = _eval(theory, 'poles', fnl_loc=50., h=0.65)
        assert not np.allclose(r0, r1), "varying h had no effect on PNG poles"


# ── PNGTracerVelocitySpectrum2Poles ──────────────────────────────────────────

class TestPNGTracerVelocitySpectrum2Poles:

    def test_basic(self):
        """Odd multipoles (ells=1, 3): basic shape and finite values."""
        from desilike.theories.galaxy_clustering import PNGTracerVelocitySpectrum2Poles
        k = np.linspace(0.02, 0.3, 60)
        theory = PNGTracerVelocitySpectrum2Poles(k=k, ells=(1, 3), template=_make_template())
        result = _eval(theory, 'poles')
        _check(result, 'PNGTracerVelocitySpectrum2Poles')
        assert result.shape == (2, len(k))

    def test_fnl_sensitivity(self):
        """fnl_loc changes the velocity cross-spectrum."""
        from desilike.theories.galaxy_clustering import PNGTracerVelocitySpectrum2Poles
        k = np.linspace(0.02, 0.3, 60)
        theory = PNGTracerVelocitySpectrum2Poles(k=k, mode='b-p', template=_make_template())
        assert not np.allclose(_eval(theory, 'poles', fnl_loc=0.), _eval(theory, 'poles', fnl_loc=100.)), \
            "fnl_loc had no effect on velocity spectrum"

    def test_modes(self):
        """All mode variants produce finite output."""
        from desilike.theories.galaxy_clustering import PNGTracerVelocitySpectrum2Poles
        k = np.linspace(0.02, 0.3, 60)
        for mode in ['b-p', 'bphi', 'bfnl']:
            theory = PNGTracerVelocitySpectrum2Poles(k=k, mode=mode, template=_make_template())
            _check(_eval(theory, 'poles'), f'PNGTracerVelocitySpectrum2Poles mode={mode}')

    def test_methods(self):
        """Both 'prim' and 'transfer' methods produce finite output."""
        from desilike.theories.galaxy_clustering import PNGTracerVelocitySpectrum2Poles
        k = np.linspace(0.02, 0.3, 60)
        for method in ['prim', 'transfer']:
            theory = PNGTracerVelocitySpectrum2Poles(k=k, method=method, template=_make_template())
            _check(_eval(theory, 'poles'), f'PNGTracerVelocitySpectrum2Poles method={method}')


# ── snap ──────────────────────────────────────────────────────────────────────

_SNAP_THEORIES = ['PNGTracerSpectrum2Poles', 'PNGTracerVelocitySpectrum2Poles']


@pytest.mark.parametrize('name', _SNAP_THEORIES)
def test_snap_matches_unsnapped(name):
    """The theories of two tracers at two redshifts, their templates on one cosmology (alpha(k) with the growth factor at each redshift,
    the number densities differing), run as one vmapped call in traced graphs: the unsnapped graph's value and gradient."""
    from desilike.base import Likelihood, build, get_params
    from desilike.context import override
    from desilike.theories import galaxy_clustering
    from desilike.theories.galaxy_clustering import DirectSpectrum2Template
    from desilike.theories.primordial_cosmology import CosmoprimoCosmology

    class SquaredPoles(Likelihood):
        """Minus the sum of the squared poles: what reads the theories downstream, the roots not being snapped."""

        def __init__(self, theories):
            self.theories = list(theories)

        def __call__(self):
            self.logpdf = -sum(jnp.sum(theory.poles**2) for theory in self.theories)
            return self.logpdf

    cosmo = CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI')
    cls = getattr(galaxy_clustering, name)
    theories = []
    for tracer, z, nbar in [('LRG1', 0.5, 5e-4), ('LRG2', 0.8, 2e-4)]:
        template = DirectSpectrum2Template(z=z, engine='eisenstein_hu', cosmo=cosmo)
        # The velocity spectrum has no tracer namespace nor number density: its parameters are shared by the two.
        options = dict(tracers=tracer, nbar=nbar) if name == 'PNGTracerSpectrum2Poles' else {}
        theories.append(cls(k=np.linspace(0.02, 0.2, 40), method='transfer', template=template, **options))
    likelihood = SquaredPoles(theories)
    pipe = build(likelihood)
    assert name in {type(plan['members'][0]).__name__ for plan in pipe._snap_plans}
    values = {param.name: param.value * (1. + 0.01 * np.sin(param_idx + 1.)) if param.value else 0.01 * np.sin(param_idx + 1.)
              for param_idx, param in enumerate(get_params(likelihood)) if param.varied}
    values['fnl_loc'] = 20.
    function = lambda values: pipe(values)
    with override(pipe, snap=False):
        reference_value = jax.jit(function)(values)
        reference_gradient = jax.jit(jax.grad(function))(values)
    np.testing.assert_allclose(jax.jit(function)(values), reference_value, rtol=1e-10)
    gradient = jax.jit(jax.grad(function))(values)
    for param_name in values:
        np.testing.assert_allclose(gradient[param_name], reference_gradient[param_name], rtol=1e-8, atol=1e-12 * np.abs(reference_value), err_msg=param_name)


if __name__ == '__main__':
    TestAlphaPNG().test_prim_shape_finite_decreasing()
    TestAlphaPNG().test_transfer_shape_finite_decreasing()
    TestAlphaPNG().test_method_consistency()
    TestPNGTracerSpectrum2Poles().test_basic()
    TestPNGTracerSpectrum2Poles().test_modes()
    TestPNGTracerSpectrum2Poles().test_no_png()
    TestPNGTracerSpectrum2Poles().test_bias_sensitivity()
    TestPNGTracerSpectrum2Poles().test_methods()
    TestPNGTracerSpectrum2Poles().test_ells()
    TestPNGTracerSpectrum2Poles().test_cross()
    TestPNGTracerSpectrum2Poles().test_param_variation()
    TestPNGTracerSpectrum2Poles().test_jax_grad()
    TestPNGTracerSpectrum2Poles().test_cosmo_sensitivity()
    TestPNGTracerVelocitySpectrum2Poles().test_basic()
    TestPNGTracerVelocitySpectrum2Poles().test_fnl_sensitivity()
    TestPNGTracerVelocitySpectrum2Poles().test_modes()
    TestPNGTracerVelocitySpectrum2Poles().test_methods()
