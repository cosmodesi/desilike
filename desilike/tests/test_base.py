"""Tests for desilike/base.py — cosmology-inspired pipeline (Cosmology → PowerSpectrum → GaussianChi2)."""

import numpy as np
import pytest
import jax
import jax.numpy as jnp

jax.config.update('jax_enable_x64', True)

from desilike.base import Calculator, Likelihood, GaussianLikelihood, SumLikelihood, Prior, Posterior, CompiledGraph, build, copy, pmap, differentiate, jacfwd, hessian, get_params
from desilike.parameter import Variable, Parameter


# ── shared static data ────────────────────────────────────────────────────────

K = jnp.linspace(0.01, 0.3, 30)
DATA = jnp.array(np.random.default_rng(0).normal(1.0, 0.1, len(K)))


# ── toy calculators ───────────────────────────────────────────────────────────

class Cosmology(Calculator):
    """Non-JAX: growth_factor = omega_m^0.55 / (1 + z), growth_rate = omega_m^0.55."""
    _is_external = True
    _call_count = 0

    def __init__(self, omega_m, z):
        self.omega_m = omega_m
        self.z = z

    def __call__(self):
        Cosmology._call_count += 1
        self.growth_factor = np.array(self.omega_m ** 0.55 / (1.0 + self.z))
        self.growth_rate = np.array(self.omega_m ** 0.55)
        return self

    def tree_flatten(self):
        return [self.growth_factor, self.growth_rate], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.growth_factor = children[0]
        obj.growth_rate = children[1]
        return obj


class PowerSpectrum(Calculator):
    """JAX-native: P(k) = A * k^ns * D^2."""

    def __init__(self, cosmo, A, ns):
        self.cosmo = cosmo
        self.A = A
        self.ns = ns

    def __call__(self):
        self.pk = self.A * K ** self.ns * self.cosmo.growth_factor ** 2
        return self.pk

    def tree_flatten(self):
        return [self.pk], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.pk = children[0]
        return obj


class GaussianChi2(Calculator):
    """JAX-native: logL = -0.5 * sum((theory - data)^2 / sigma^2)."""

    def __init__(self, spectrum, data, sigma=0.1):
        self.spectrum = spectrum
        self._data = data
        self._sigma = sigma

    def __call__(self):
        self.loglikelihood = -0.5 * jnp.sum(((self.spectrum.pk - self._data) / self._sigma) ** 2)
        return self.loglikelihood

    def tree_flatten(self):
        return [self.loglikelihood], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.loglikelihood = children[0]
        return obj


# ── shared GaussianLikelihood subclass for marginalisation tests ──────────────

class _LinearTheory(GaussianLikelihood):
    """theory = (A + alpha) * K, linear in alpha."""

    def __init__(self, A, alpha, data, covariance):
        self.A = A
        self.alpha = alpha
        self.flatdata = jnp.asarray(data)
        self.precision = jnp.linalg.inv(jnp.asarray(covariance))

    def __call__(self):
        self.flattheory = (self.A + self.alpha) * K
        return super().__call__()


# ── analytic reference and node factory ───────────────────────────────────────

def analytic_logL(omega_m, z, A, ns, data=DATA, sigma=0.1):
    D = omega_m ** 0.55 / (1.0 + z)
    theory = A * np.array(K) ** ns * D ** 2
    return -0.5 * np.sum(((theory - np.array(data)) / sigma) ** 2)


def _make_nodes():
    """Return (omega_m, z, A, ns, cosmo, spectrum, likelihood) with default parameter values."""
    omega_m = Parameter('omega_m', value=0.3)
    z = Parameter('z', value=0.5)
    A = Parameter('A', value=1.0)
    ns = Parameter('ns', value=0.96)
    cosmo = Cosmology(omega_m=omega_m, z=z)
    spectrum = PowerSpectrum(cosmo=cosmo, A=A, ns=ns)
    likelihood = GaussianChi2(spectrum=spectrum, data=DATA)
    return omega_m, z, A, ns, cosmo, spectrum, likelihood


# ── fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def pipeline():
    return build(_make_nodes()[-1])


# ── basic correctness ─────────────────────────────────────────────────────────

def test_param_names(pipeline):
    assert set(pipeline.params.names()) == {'omega_m', 'z', 'A', 'ns'}


def test_correctness(pipeline):
    got = float(pipeline(omega_m=0.3, z=0.5, A=1.0, ns=0.96))
    expected = analytic_logL(0.3, 0.5, 1.0, 0.96)
    assert abs(got - expected) < 1e-8, f"got {got}, expected {expected}"


def test_unknown_param_name_raises(pipeline):
    """A name the graph does not have is an error, not a silent drop: the pipeline would
    otherwise run with the parameter left at its default and return a plausible number."""
    with pytest.raises(ValueError, match='H0'):
        pipeline({'H0': 70., 'A': 1.2})
    with pytest.raises(ValueError, match='H0'):
        pipeline(H0=70., A=1.2)


def test_unknown_param_name_suggests_a_close_one(pipeline):
    with pytest.raises(ValueError, match=r'did you mean.*omega_m'):
        pipeline({'omega_n': 0.3})


def test_unknown_param_name_raises_with_an_input_callable():
    """Both the dict and the kwargs form of the ``input=`` convention are checked."""
    likelihood = _make_nodes()[-1]
    received = []
    pipe = build(likelihood, input=received.append)
    with pytest.raises(ValueError, match='typo'):
        pipe(None, {'typo': 1.})
    with pytest.raises(ValueError, match='typo'):
        pipe(None, typo=1.)


def test_derived_param_name_is_accepted(pipeline):
    """A derived parameter is a Variable of the graph; passing its name is legal (the
    marginalization machinery writes solved values back into the dict it passes on)."""
    lik = _make_nodes()[-1]
    lik.derived_A = Parameter('derived_A', value=0., derived=True)
    pipe = build(lik)
    pipe({'A': 1.1, 'derived_A': 0.})


def test_differentiate_rejects_unknown_param_name(pipeline):
    jac = jacfwd(pipeline, params=['A'])
    with pytest.raises(ValueError, match='H0'):
        jac({'H0': 70.})


def test_eager_attrs_updated(pipeline):
    """After an eager call, all node attributes reflect the computed values."""
    omega_m, z, A, ns = 0.28, 0.6, 1.1, 0.97
    pipeline(omega_m=omega_m, z=z, A=A, ns=ns)
    cosmo, spectrum, likelihood = pipeline.nodes

    expected_gf = omega_m ** 0.55 / (1.0 + z)
    expected_pk = A * np.array(K) ** ns * expected_gf ** 2

    assert abs(float(cosmo.growth_factor) - expected_gf) < 1e-8
    assert abs(float(cosmo.growth_rate) - omega_m ** 0.55) < 1e-8
    assert jnp.allclose(jnp.array(spectrum.pk), jnp.array(expected_pk), atol=1e-8)
    assert abs(float(likelihood.loglikelihood) - analytic_logL(omega_m, z, A, ns)) < 1e-8


# ── JAX transforms ────────────────────────────────────────────────────────────

def test_jit(pipeline):
    params = {'omega_m': 0.3, 'z': 0.5, 'A': 1.2, 'ns': 0.98}
    assert abs(float(jax.jit(pipeline)(params)) - analytic_logL(0.3, 0.5, 1.2, 0.98)) < 1e-8


def test_grad(pipeline):
    params = {'omega_m': 0.3, 'z': 0.5, 'A': 1.0, 'ns': 0.96}
    grad = jax.grad(pipeline)(params)
    eps = 1e-5
    for name in pipeline.params.names():
        fd = (float(pipeline({**params, name: params[name] + eps})) - float(pipeline({**params, name: params[name] - eps}))) / (2 * eps)
        assert abs(float(grad[name]) - fd) < 1e-4, f"grad[{name}]: got {float(grad[name]):.6f}, fd {fd:.6f}"


def test_vmap(pipeline):
    omega_m_vals = jnp.linspace(0.25, 0.35, 5)
    params_batch = {'omega_m': omega_m_vals, 'z': jnp.full(5, 0.5), 'A': jnp.ones(5), 'ns': jnp.full(5, 0.96)}
    batched = jax.vmap(pipeline)(params_batch)
    looped = jnp.stack([pipeline({'omega_m': float(omega_m_vals[i]), 'z': 0.5, 'A': 1.0, 'ns': 0.96}) for i in range(5)])
    assert jnp.allclose(batched, looped, atol=1e-8)


def test_jit_grad(pipeline):
    params = {'omega_m': 0.28, 'z': 0.6, 'A': 1.1, 'ns': 0.97}
    grad_eager = jax.grad(pipeline)(params)
    grad_jit = jax.jit(jax.grad(pipeline))(params)
    assert all(jnp.allclose(grad_eager[k], grad_jit[k], atol=1e-8) for k in grad_eager)


def test_jacrev_external():
    """jax.jacobian (jacrev) gives correct Jacobian for external (_is_external=True) pipelines."""
    _, _, _, _, _, spectrum, likelihood = _make_nodes()
    pipe_pk = build(likelihood, output=lambda: spectrum.pk)
    params = {'omega_m': 0.3, 'z': 0.5, 'A': 1.0, 'ns': 0.96}
    jac_rev = jax.jacobian(pipe_pk)(params)

    for name in params:
        assert jac_rev[name].shape == (len(K),), f"jacrev[{name}].shape = {jac_rev[name].shape}"
    eps = 1e-5
    for name, value in params.items():
        fd = (np.asarray(pipe_pk({**params, name: value + eps})) -
              np.asarray(pipe_pk({**params, name: value - eps}))) / (2 * eps)
        assert np.allclose(np.asarray(jac_rev[name]), fd, atol=1e-4), \
            f"jacrev vs FD mismatch for {name}: max err = {np.abs(np.asarray(jac_rev[name]) - fd).max():.2e}"


def test_jacfwd_grad_external():
    """jax.jacfwd(jax.grad(pipe)) works for external (_is_external=True) pipelines via custom_jvp FD rule."""
    pipe = build(_make_nodes()[-1])
    params = {'omega_m': 0.3, 'z': 0.5, 'A': 1.0, 'ns': 0.96}
    grad_fn = jax.grad(pipe)
    hess_jacfwd = jax.jacfwd(grad_fn)(params)

    eps = 1e-5
    for p in pipe.params:
        ref = (float(grad_fn({**params, p.name: params[p.name] + eps})[p.name]) - float(grad_fn({**params, p.name: params[p.name] - eps})[p.name])) / (2 * eps)
        assert abs(float(hess_jacfwd[p.name][p.name]) - ref) < 1e-3, f"H[{p.name},{p.name}]: jacfwd={float(hess_jacfwd[p.name][p.name]):.6f}, FD={ref:.6f}"

    hess_jax = jax.hessian(pipe)(params)
    for p in pipe.params:
        assert abs(float(hess_jax[p.name][p.name]) - float(hess_jacfwd[p.name][p.name])) < 1e-10


def test_differentiate_without_forward_mode():
    """The parameters feeding a calculator without forward-mode derivatives (_has_forward_mode=False) are differentiated by finite differences."""

    def forward(tangent):
        if np.any(tangent):  # as a solver with the reverse mode only
            raise NotImplementedError('no forward mode')
        return np.zeros_like(tangent)

    @jax.custom_jvp
    def solver(omega_m):
        return omega_m**2

    @solver.defjvp
    def solver_jvp(primals, tangents):
        return solver(*primals), jax.pure_callback(forward, tangents[0], tangents[0], vmap_method='sequential')

    class Solver(Calculator):
        _has_forward_mode = False

        def __init__(self, omega_m):
            self.omega_m = omega_m

        def __call__(self):
            self.growth = solver(self.omega_m.value)
            return self.growth

        def tree_flatten(self):
            return [self.growth], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.growth, = children
            return obj

    class Power(Calculator):

        def __init__(self, solver, amplitude):
            self.solver, self.amplitude = solver, amplitude

        def __call__(self):
            self.power = self.amplitude.value**3 * self.solver.growth * jnp.ones(2)
            return self.power

        def tree_flatten(self):
            return [self.power], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.power, = children
            return obj

    graph = build(Power(Solver(Parameter('omega_m', value=0.3, fd=dict(eps=1e-3))), Parameter('amplitude', value=2.)))
    assert graph._fd_names == [] and graph._reverse_names == {'omega_m'}
    names = ['omega_m', 'amplitude']
    derivatives = jacfwd(graph, params=names)()
    assert np.allclose(derivatives['omega_m'], 8. * 0.6, rtol=1e-9)
    assert np.allclose(derivatives['amplitude'], 12. * 0.09, rtol=1e-12)
    second = hessian(graph, params=names)()
    assert np.allclose(second['omega_m']['omega_m'], 16., rtol=1e-6)
    assert np.allclose(second['omega_m']['amplitude'], 12. * 0.6, rtol=1e-9)


# ── caching ───────────────────────────────────────────────────────────────────

def test_external_cache():
    """external (_is_external=True)() skipped when params and deps unchanged."""
    _call_count = [0]

    class CountedCosmology(Calculator):
        _is_external = True

        def __init__(self, omega_m, z):
            self.omega_m = omega_m
            self.z = z

        def __call__(self):
            _call_count[0] += 1
            self.growth_factor = np.array(self.omega_m ** 0.55 / (1.0 + self.z))
            self.growth_rate = np.array(self.omega_m ** 0.55)
            return self

        def tree_flatten(self):
            return [self.growth_factor, self.growth_rate], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.growth_factor = children[0]
            obj.growth_rate = children[1]
            return obj

    omega_m = Parameter('omega_m', value=0.3)
    z = Parameter('z', value=0.5)
    A = Parameter('A', value=1.0)
    ns = Parameter('ns', value=0.96)
    cosmo = CountedCosmology(omega_m=omega_m, z=z)
    spectrum = PowerSpectrum(cosmo=cosmo, A=A, ns=ns)
    pipe = build(GaussianChi2(spectrum=spectrum, data=DATA))
    _call_count[0] = 0

    params = {'omega_m': 0.3, 'z': 0.5, 'A': 1.0, 'ns': 0.96}
    pipe(params)
    pipe(params)
    assert _call_count[0] == 1, f"Expected 1 (cache hit on repeat), got {_call_count[0]}"
    pipe({'omega_m': 0.35, 'z': 0.5, 'A': 1.0, 'ns': 0.96})
    assert _call_count[0] == 2, f"Expected 2 (new params trigger rerun), got {_call_count[0]}"


def test_jax_cache():
    """Calculator() skipped in eager mode when params and deps unchanged."""
    _call_count = [0]

    class CountedSpectrum(Calculator):
        def __init__(self, cosmo, A, ns):
            self.cosmo = cosmo
            self.A = A
            self.ns = ns

        def __call__(self):
            _call_count[0] += 1
            self.pk = self.A * K ** self.ns * self.cosmo.growth_factor ** 2
            return self.pk

        def tree_flatten(self):
            return [self.pk], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.pk = children[0]
            return obj

    omega_m = Parameter('omega_m', value=0.3)
    z = Parameter('z', value=0.5)
    A = Parameter('A', value=1.0)
    ns = Parameter('ns', value=0.96)
    cosmo = Cosmology(omega_m=omega_m, z=z)
    spectrum = CountedSpectrum(cosmo=cosmo, A=A, ns=ns)
    pipe = build(GaussianChi2(spectrum=spectrum, data=DATA))
    _call_count[0] = 0

    params = {'omega_m': 0.3, 'z': 0.5, 'A': 1.0, 'ns': 0.96}
    pipe(params)
    pipe(params)
    assert _call_count[0] == 1, f"Expected 1 (cache hit on repeat), got {_call_count[0]}"
    pipe({'omega_m': 0.3, 'z': 0.5, 'A': 1.2, 'ns': 0.96})
    assert _call_count[0] == 2, f"Expected 2 (own param changed), got {_call_count[0]}"
    pipe({'omega_m': 0.35, 'z': 0.5, 'A': 1.2, 'ns': 0.96})
    assert _call_count[0] == 3, f"Expected 3 (dep rerun), got {_call_count[0]}"


# ── output / pytree ───────────────────────────────────────────────────────────

def test_custom_output():
    """output= lambda reads any pytree of calculator attrs; grad flows through it."""
    _, _, _, _, _, spectrum, likelihood = _make_nodes()
    pipe_pk = build(likelihood, output=lambda: spectrum.pk)
    params = {'omega_m': 0.3, 'z': 0.5, 'A': 1.0, 'ns': 0.96}
    D = 0.3 ** 0.55 / 1.5
    expected_pk = 1.0 * np.array(K) ** 0.96 * D ** 2
    assert jnp.allclose(pipe_pk(params), jnp.array(expected_pk), atol=1e-8)

    _, _, _, _, _, spectrum2, likelihood2 = _make_nodes()
    pipe_tuple = build(likelihood2, output=lambda: (likelihood2.loglikelihood, spectrum2.pk))
    logL, pk = pipe_tuple(params)
    assert abs(float(logL) - analytic_logL(0.3, 0.5, 1.0, 0.96)) < 1e-8
    assert jnp.allclose(pk, jnp.array(expected_pk), atol=1e-8)
    grad = jax.grad(lambda p: jnp.sum(pipe_pk(p)))(params)
    assert set(grad.keys()) == {'omega_m', 'z', 'A', 'ns'}


def test_pytree_registration():
    """Calculators are registered JAX pytrees: tree_leaves, tree_map, and jit work natively."""
    _, _, _, _, _, spectrum, _ = _make_nodes()
    pipe = build(spectrum)
    pipe(omega_m=0.3, z=0.5, A=1.0, ns=0.96)

    leaves = jax.tree_util.tree_leaves(spectrum)
    assert any(isinstance(l, (np.ndarray, jnp.ndarray)) for l in leaves)

    doubled = jax.tree_util.tree_map(lambda x: x * 2, spectrum)
    assert jnp.allclose(doubled.pk, spectrum.pk * 2)

    children, aux = spectrum.tree_flatten()
    reconstructed = PowerSpectrum.tree_unflatten(aux, children)
    assert jnp.allclose(reconstructed.pk, spectrum.pk)


# ── array-valued parameters ───────────────────────────────────────────────────

def test_array_param_jax():
    """Calculator: array-valued weight parameter flows correctly through pipeline."""

    class WeightedLikelihood(Calculator):
        def __init__(self, spectrum, data, w):
            self.spectrum = spectrum
            self._data = data
            self.w = w

        def __call__(self):
            self.loglikelihood = -0.5 * jnp.sum(self.w * (self.spectrum.pk - self._data) ** 2)
            return self.loglikelihood

        def tree_flatten(self):
            return [self.loglikelihood], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.loglikelihood = children[0]
            return obj

    omega_m = Parameter('omega_m', value=0.3)
    z = Parameter('z', value=0.5)
    A = Parameter('A', value=1.0)
    ns = Parameter('ns', value=0.96)
    w_param = Parameter('w', value=np.ones(len(K)))
    cosmo = Cosmology(omega_m=omega_m, z=z)
    spectrum = PowerSpectrum(cosmo=cosmo, A=A, ns=ns)
    pipe = build(WeightedLikelihood(spectrum=spectrum, data=DATA, w=w_param))

    w = np.ones(len(K))
    params = {'omega_m': 0.3, 'z': 0.5, 'A': 1.0, 'ns': 0.96, 'w': jnp.array(w)}
    got = float(pipe(params))
    D = 0.3 ** 0.55 / 1.5
    expected = -0.5 * np.sum(w * (1.0 * np.array(K) ** 0.96 * D ** 2 - np.array(DATA)) ** 2)
    assert abs(got - expected) < 1e-8

    grad = jax.grad(pipe)(params)
    assert grad['w'].shape == (len(K),)
    assert 'omega_m' in grad


def test_array_param_external():
    """external (_is_external=True): array-valued parameter (k-weights) FD grad is correct."""

    class WeightedCosmology(Calculator):
        _is_external = True

        def __init__(self, omega_m, k_weights):
            self.omega_m = omega_m
            self.k_weights = k_weights

        def __call__(self):
            self.weighted_D = np.asarray(self.k_weights) * np.array(self.omega_m ** 0.55)
            return self

        def tree_flatten(self):
            return [self.weighted_D], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.weighted_D = children[0]
            return obj

    class WeightedChi2(Calculator):
        def __init__(self, wcos):
            self.wcos = wcos

        def __call__(self):
            self.loglikelihood = -0.5 * jnp.sum(self.wcos.weighted_D ** 2)
            return self.loglikelihood

        def tree_flatten(self):
            return [self.loglikelihood], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.loglikelihood = children[0]
            return obj

    omega_m = Parameter('omega_m', value=0.3)
    k_weights_param = Parameter('k_weights', value=np.ones(len(K)))
    wcos = WeightedCosmology(omega_m=omega_m, k_weights=k_weights_param)
    pipe = build(WeightedChi2(wcos=wcos))

    k_weights = np.ones(len(K))
    params = {'omega_m': 0.3, 'k_weights': jnp.array(k_weights)}
    got = float(pipe(params))
    D = 0.3 ** 0.55
    assert abs(got - (-0.5 * np.sum((k_weights * D) ** 2))) < 1e-8

    grad = jax.grad(pipe)(params)
    assert grad['k_weights'].shape == (len(K),)
    assert jnp.allclose(grad['k_weights'], jnp.array(-D ** 2 * k_weights), atol=1e-4)
    fd_om = (float(pipe({**params, 'omega_m': jnp.array(0.3 + 1e-5)})) - float(pipe({**params, 'omega_m': jnp.array(0.3 - 1e-5)}))) / 2e-5
    assert abs(float(grad['omega_m']) - fd_om) < 1e-4


# ── compilation edge cases ────────────────────────────────────────────────────

def test_internal_init():
    """Calculator and Parameter objects created inside init() are auto-discovered."""

    class InternalCosmology(Calculator):
        _is_external = True

        def __init__(self):
            self.omega_m = Parameter('omega_m', value=0.3)
            self.z = Parameter('z', value=0.5)

        def __call__(self):
            self.growth_factor = np.array(self.omega_m ** 0.55 / (1.0 + self.z))
            self.growth_rate = np.array(self.omega_m ** 0.55)
            return self

        def tree_flatten(self):
            return [self.growth_factor, self.growth_rate], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.growth_factor = children[0]
            obj.growth_rate = children[1]
            return obj

    class InternalSpectrum(Calculator):
        def __init__(self):
            self.cosmo = InternalCosmology()
            self.A = Parameter('A', value=1.0)
            self.ns = Parameter('ns', value=0.96)

        def __call__(self):
            self.pk = self.A * K ** self.ns * self.cosmo.growth_factor ** 2
            return self.pk

        def tree_flatten(self):
            return [self.pk], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.pk = children[0]
            return obj

    pipe = build(InternalSpectrum())
    assert set(pipe.params.names()) == {'omega_m', 'z', 'A', 'ns'}
    D = 0.3 ** 0.55 / 1.5
    assert jnp.allclose(pipe(omega_m=0.3, z=0.5, A=1.0, ns=0.96), jnp.array(1.0 * np.array(K) ** 0.96 * D ** 2), atol=1e-8)


def test_duplicate_param_name_auto_shared():
    """Two distinct Parameter objects with the same name are auto-unified by _trace_graph.

    _trace_graph (and build) no longer raise — same-named Parameters are merged
    automatically (first-seen wins), equivalent to an implicit share_params() call.
    """

    class DupCosmology(Calculator):
        _is_external = True

        def __init__(self):
            self.omega_m = Parameter('omega_m', value=0.3)

        def __call__(self):
            self.growth_factor = np.array(self.omega_m ** 0.55)
            return self

        def tree_flatten(self):
            return [self.growth_factor], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.growth_factor = children[0]
            return obj

    class DupSpectrum(Calculator):
        def __init__(self, cosmo):
            self.cosmo = cosmo
            self.omega_m = Parameter('omega_m', value=0.3)  # different object, same name

        def __call__(self):
            self.pk = self.omega_m * self.cosmo.growth_factor
            return self.pk

        def tree_flatten(self):
            return [self.pk], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.pk = children[0]
            return obj

    # Should NOT raise — auto-shared instead
    pipe = build(DupSpectrum(cosmo=DupCosmology()))
    # Only one 'omega_m' in the compiled graph
    assert pipe.params.names() == ['omega_m']
    result = float(pipe({'omega_m': 0.3}))
    expected = 0.3 * 0.3 ** 0.55
    assert abs(result - expected) < 1e-8


def test_fd_acc():
    """param.fd_acc=4 gives smaller gradient error than fd_acc=2 at the same large step size."""

    class SinCosmology(Calculator):
        _is_external = True

        def __init__(self, omega_m):
            self.omega_m = omega_m

        def __call__(self):
            x = float(self.omega_m)
            self.val = np.array(np.sin(x) + x ** 3)
            return self

        def tree_flatten(self):
            return [self.val], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.val = children[0]
            return obj

    class TrivialLikelihood(Calculator):
        def __init__(self, cosmo):
            self.cosmo = cosmo

        def __call__(self):
            self.out = jnp.sum(self.cosmo.val)
            return self.out

        def tree_flatten(self):
            return [self.out], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.out = children[0]
            return obj

    x0 = 0.3
    analytic_grad = float(np.cos(x0) + 3 * x0 ** 2)
    large_eps = 1e-2

    for acc, tol in [(2, 2e-4), (4, 1e-8)]:
        om = Parameter('omega_m', value=x0, fd=dict(eps=large_eps, acc=acc))
        pipe = build(TrivialLikelihood(cosmo=SinCosmology(omega_m=om)))
        g = float(jax.grad(pipe)({'omega_m': jnp.array(x0)})['omega_m'])
        assert abs(g - analytic_grad) < tol, f'fd_acc={acc}: grad error {abs(g - analytic_grad):.2e} >= tol {tol:.2e}'

    om2 = Parameter('omega_m', value=x0, fd=dict(eps=large_eps, acc=2))
    om4 = Parameter('omega_m', value=x0, fd=dict(eps=large_eps, acc=4))
    pipe2 = build(TrivialLikelihood(cosmo=SinCosmology(omega_m=om2)))
    pipe4 = build(TrivialLikelihood(cosmo=SinCosmology(omega_m=om4)))
    err2 = abs(float(jax.grad(pipe2)({'omega_m': jnp.array(x0)})['omega_m']) - analytic_grad)
    err4 = abs(float(jax.grad(pipe4)({'omega_m': jnp.array(x0)})['omega_m']) - analytic_grad)
    assert err4 < err2, f'fd_acc=4 error {err4:.2e} should be smaller than fd_acc=2 error {err2:.2e}'


# ── tracer safety / parameter mutation ────────────────────────────────────────

def test_no_tracer_leakage_after_jit(pipeline):
    """After jax.jit(pipe)(params), node attrs and param values are concrete, not stale tracers."""
    params = {'omega_m': 0.3, 'z': 0.5, 'A': 1.0, 'ns': 0.96}
    jax.jit(pipeline)(params)
    cosmo, spectrum, likelihood = pipeline.nodes

    for p in pipeline.params:
        assert not isinstance(p._value, jax.core.Tracer), f'{p.name}.value is a stale tracer'
        assert isinstance(np.asarray(p.value), np.ndarray)
    # a build traces the graph abstractly: the outputs exist once an eager call has run, never as tracers
    assert not isinstance(getattr(cosmo, 'growth_factor', None), jax.core.Tracer)
    assert not isinstance(getattr(spectrum, 'pk', None), jax.core.Tracer)
    assert not isinstance(getattr(likelihood, 'loglikelihood', None), jax.core.Tracer)
    assert np.isfinite(float(pipeline()))
    assert not isinstance(spectrum.pk, jax.core.Tracer)


def test_a_call_needing_concrete_values():
    """A ``__call__`` that cannot run on abstract values (here, ``float`` of a parameter) is an error of the build, which says that such a
    calculator declares ``_is_external = True``. Declared so (evaluated outside JAX, its derivatives by finite differences), it is run at
    concrete values before the trace: the build stays abstract, and the graph runs under ``jax.jit`` too."""

    class ConcreteSpectrum(PowerSpectrum):

        def __call__(self):
            self.pk = float(self.A) * K ** self.ns * self.cosmo.growth_factor ** 2
            return self.pk

    class ExternalConcreteSpectrum(ConcreteSpectrum):
        _is_external = True

    params = {'omega_m': 0.3, 'z': 0.5, 'A': 1.2, 'ns': 0.96}
    _omega_m, _z, A, ns, cosmo, _, _ = _make_nodes()
    with pytest.raises(jax.errors.ConcretizationTypeError) as info:
        build(GaussianChi2(spectrum=ConcreteSpectrum(cosmo=cosmo, A=A, ns=ns), data=DATA))
    assert any('ConcreteSpectrum cannot run on abstract values' in note and '_is_external = True' in note for note in info.value.__notes__)
    _omega_m, _z, A, ns, cosmo, _, _ = _make_nodes()
    pipe = build(GaussianChi2(spectrum=ExternalConcreteSpectrum(cosmo=cosmo, A=A, ns=ns), data=DATA))
    assert pipe._records   # the abstract pass ran
    reference = analytic_logL(**params)
    assert abs(float(pipe(params)) - reference) < 1e-8
    assert abs(float(jax.jit(pipe)(params)) - reference) < 1e-8


def test_an_error_of_the_abstract_pass_itself_is_raised(monkeypatch):
    """An error of the abstract pass's own code is raised, not taken for a graph to run eagerly: the eager pass would not meet it, and
    every build would run eagerly, silently (measured: a missing helper of the pass made every build eager, the whole suite passing)."""
    def broken_struct(*args, **kwargs):
        raise NameError('broken bookkeeping')

    # The abstract pass records the shape and dtype of every output leaf as a jax.ShapeDtypeStruct, which JAX's own code does not reach
    # through the jax namespace.
    monkeypatch.setattr(jax, 'ShapeDtypeStruct', broken_struct)
    with pytest.raises(NameError, match='broken bookkeeping'):
        build(_make_nodes()[-1])


# ── values given to the build (derived=) ──────────────────────────────────────

POINTS = [{'omega_m': 0.3, 'z': 0.5, 'A': 1.0, 'ns': 0.96}, {'omega_m': 0.32, 'z': 0.7, 'A': 1.1, 'ns': 0.98}]


def _expected_values(omega_m, z, A, ns):
    growth_factor = omega_m ** 0.55 / (1. + z)
    return {'pk_mean': np.mean(A * np.array(K) ** ns * growth_factor ** 2), 'growth_squared': growth_factor ** 2}


def test_values_given_to_the_build():
    """`build(root, derived={name: function})`: each function runs after the root, in the same run, at the point evaluated (eager or
    under jit), and its value is a derived parameter of the graph; the graph still returns the root's value."""
    _omega_m, _z, _A, _ns, cosmo, spectrum, likelihood = _make_nodes()
    graph = build(likelihood, derived={'pk_mean': lambda: jnp.mean(spectrum.pk), 'growth_squared': lambda: cosmo.growth_factor ** 2})
    assert {'pk_mean', 'growth_squared'} <= set(get_params(graph).names())
    jitted = jax.jit(lambda point: graph(point, return_derived=True))
    for point in POINTS:
        for call in [lambda point: graph(point, return_derived=True), jitted]:
            logpdf, derived = call(point)
            assert abs(float(logpdf) - analytic_logL(**point)) < 1e-8
            for name, expected in _expected_values(**point).items():
                np.testing.assert_allclose(derived[name], expected, rtol=1e-12, atol=0.)
    assert abs(float(jax.grad(graph)(POINTS[0])['A']) - float(jax.grad(build(_make_nodes()[-1]))(POINTS[0])['A'])) < 1e-8
    with pytest.raises(ValueError, match=r"\['A'\] name parameters of the tree already"):
        build(likelihood, derived={'A': lambda: 0.})


def test_values_given_to_the_build_over_a_posterior():
    """Over a Posterior, which runs its likelihood through graphs of its own, the functions run in its likelihood's graph: under jit
    they still read the calculators at the point evaluated, not at the one before; a prior given to a value in an override is
    evaluated at it, in the log-prior."""
    from desilike.context import override
    _omega_m, _z, _A, _ns, _cosmo, spectrum, likelihood = _make_nodes()
    graph = build(Posterior(likelihood), derived={'pk_mean': lambda: jnp.mean(spectrum.pk)})
    assert 'pk_mean' in get_params(graph).names()
    jitted = jax.jit(lambda point: graph(point, return_derived=True))
    for point in POINTS + POINTS[::-1]:
        for call in [lambda point: graph(point, return_derived=True), jitted]:
            logpdf, derived = call(point)
            assert abs(float(logpdf) - analytic_logL(**point)) < 1e-8
            np.testing.assert_allclose(derived['pk_mean'], _expected_values(**point)['pk_mean'], rtol=1e-12, atol=0.)

    def expected(point):
        return analytic_logL(**point) - 0.5 * ((_expected_values(**point)['pk_mean'] - 1.) / 0.1) ** 2

    with override(graph, prior={'pk_mean': dict(dist='norm', loc=1., scale=0.1)}):
        for transform in [lambda function: function, jax.jit]:
            first, second = (transform(graph)(point) for point in POINTS)
            assert np.allclose(second - first, expected(POINTS[1]) - expected(POINTS[0]), rtol=1e-10, atol=0.)


def test_values_given_to_the_build_at_the_solved_values():
    """Over a Posterior solving a parameter analytically, the functions read the calculators at the solved values."""
    sigma_d, sigma_alpha = 0.1, 2.0
    A = Parameter('A', value=1.0)
    alpha = Parameter('alpha', value=0., derived='marg', prior=dict(dist='norm', loc=0., scale=sigma_alpha))
    theory = _LinearTheory(A=A, alpha=alpha, data=DATA, covariance=np.eye(len(K)) * sigma_d ** 2)
    graph = build(Posterior(theory, Prior()), derived={'theory_mean': lambda: jnp.mean(theory.flattheory)})
    jitted = jax.jit(lambda point: graph(point, return_derived=True))
    for point in [{'A': 1.0}, {'A': 1.1}]:
        for call in [lambda point: graph(point, return_derived=True), jitted]:
            _, derived = call(point)
            np.testing.assert_allclose(derived['theory_mean'], np.mean((point['A'] + derived['alpha']) * np.array(K)), rtol=1e-12, atol=0.)


def test_inplace_mutation_after_compile():
    """param.value changed in place after build: pipeline uses the new value as default."""
    _, _, A, _, _, _, likelihood = _make_nodes()
    pipe = build(likelihood)

    assert abs(float(pipe()) - analytic_logL(0.3, 0.5, 1.0, 0.96)) < 1e-8
    A.value = 1.5
    assert abs(float(pipe()) - analytic_logL(0.3, 0.5, 1.5, 0.96)) < 1e-8
    jax.jit(pipe)({'omega_m': 0.3, 'z': 0.5, 'A': 1.5, 'ns': 0.96})
    assert abs(float(pipe()) - analytic_logL(0.3, 0.5, 1.5, 0.96)) < 1e-8


# ── prior / posterior ─────────────────────────────────────────────────────────

def test_prior_standalone():
    """Prior alone: sums logpdf over non-fixed params, skips fixed ones."""
    omega_m = Parameter('omega_m', value=0.3, prior=dict(dist='norm', loc=0.3, scale=0.01))
    A = Parameter('A', value=1.0, prior=dict(dist='uniform', limits=(0.5, 2.0)))
    ns = Parameter('ns', value=0.96, fixed=True)
    pipe = build(Prior(omega_m=omega_m, A=A, ns=ns))

    # ParameterPrior.logpdf is zero-lag: it subtracts the logpdf at the
    # distribution centre, so each term is 0 at the centre and < 0 elsewhere.
    # omega_m is evaluated off-centre (0.32) to exercise a non-trivial value;
    # A sits in the interior of its uniform prior, contributing 0.
    params = {'omega_m': 0.32, 'A': 1.0}
    got = float(pipe(params))
    norm_lp = lambda x: float(jax.scipy.stats.norm.logpdf(x, loc=0.3, scale=0.01))
    expected = norm_lp(0.32) - norm_lp(0.3)
    assert abs(got - expected) < 1e-8
    assert float(pipe({'omega_m': 0.3, 'A': 0.3})) == float(-jnp.inf)

    grad = jax.grad(pipe)(params)
    assert 'omega_m' in grad and 'A' in grad
    fd_om = (float(pipe({'omega_m': 0.32 + 1e-5, 'A': 1.0})) - float(pipe({'omega_m': 0.32 - 1e-5, 'A': 1.0}))) / 2e-5
    assert abs(float(grad['omega_m']) - fd_om) < 1e-6


def test_prior_in_posterior():
    """Prior combined with likelihood via a hand-rolled posterior node."""

    class LogPosterior(Calculator):
        def __init__(self, likelihood, prior):
            self.likelihood = likelihood
            self.prior = prior

        def __call__(self):
            self.logposterior = self.likelihood.loglikelihood + self.prior.logpdf
            return self.logposterior

        def tree_flatten(self):
            return [self.logposterior], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.logposterior = children[0]
            return obj

    omega_m = Parameter('omega_m', value=0.3, prior=dict(dist='norm', loc=0.3, scale=0.01))
    z = Parameter('z', value=0.5)
    A = Parameter('A', value=1.0)
    ns = Parameter('ns', value=0.96)

    prior = Prior(omega_m=omega_m, z=z, A=A, ns=ns)
    cosmo = Cosmology(omega_m=omega_m, z=z)
    spectrum = PowerSpectrum(cosmo=cosmo, A=A, ns=ns)
    likelihood = GaussianChi2(spectrum=spectrum, data=DATA)
    pipe = build(LogPosterior(likelihood=likelihood, prior=prior))

    params = {'omega_m': 0.3, 'z': 0.5, 'A': 1.0, 'ns': 0.96}
    got = float(pipe(params))
    # Zero-lag prior: omega_m is evaluated at its centre (loc=0.3), so the prior
    # contributes 0; z/A/ns have no (proper) prior and also contribute 0.
    logP = 0.
    assert abs(got - (analytic_logL(0.3, 0.5, 1.0, 0.96) + logP)) < 1e-8
    assert set(jax.grad(pipe)(params).keys()) == {'omega_m', 'z', 'A', 'ns'}
    assert abs(float(jax.jit(pipe)(params)) - got) < 1e-8


def test_custom_prior_extra_condition():
    """CustomPrior adds a hard constraint (A + ns < 2.) on top of standard parameter priors."""

    class CustomPrior(Prior):
        """Standard logpdf, but returns -inf when A + ns >= 2."""

        def __init__(self, *args, A=None, ns=None, **kwargs):
            # *args forwarded to Prior so prior.update(vc) from Posterior.__init__ works.
            super().__init__(*args, A=A, ns=ns, **kwargs)

        def __call__(self):
            logpdf = super().__call__()
            A, ns = self.params['A'], self.params['ns']
            self.logpdf = jnp.where(A.value + ns.value < 2., logpdf, -jnp.inf)
            return self.logpdf

    A = Parameter('A', value=1.0, prior=dict(dist='norm', loc=1.0, scale=0.5))
    ns = Parameter('ns', value=0.96, prior=dict(dist='norm', loc=0.96, scale=0.05))
    # CustomPrior also works inside a full posterior pipeline.
    omega_m = Parameter('omega_m', value=0.3)
    z = Parameter('z', value=0.5)
    cosmo = Cosmology(omega_m=omega_m, z=z)
    spectrum = PowerSpectrum(cosmo=cosmo, A=A, ns=ns)
    likelihood = GaussianChi2(spectrum=spectrum, data=DATA)
    custom_prior = CustomPrior(A=A, ns=ns)
    pipe2 = build(Posterior(likelihood, custom_prior))
    params2 = {'omega_m': 0.3, 'z': 0.5, 'A': 1.0, 'ns': 0.96}
    got2 = float(pipe2(params2))
    assert abs(got2 - analytic_logL(0.3, 0.5, 1.0, 0.96)) < 1e-8
    # Condition violated in the posterior → -inf.
    assert float(pipe2({'omega_m': 0.3, 'z': 0.5, 'A': 1.5, 'ns': 0.96})) == float(-jnp.inf)


def test_custom_prior_reparametrized():
    """CustomPrior sets omega_m = A inside __call__; Posterior propagates this to the likelihood."""

    class CustomPrior(Prior):
        """Reparametrizes omega_m := A before the likelihood runs."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.params['omega_m'].update(derived=True)  # note as derived parameter

        def __call__(self):
            logpdf = super().__call__()
            self.params['omega_m'].value = self.params['A'].value
            return logpdf

    omega_m = Parameter('omega_m', value=0.3)
    z = Parameter('z', value=0.5)
    A = Parameter('A', value=0.3)
    ns = Parameter('ns', value=0.96)
    cosmo = Cosmology(omega_m=omega_m, z=z)
    spectrum = PowerSpectrum(cosmo=cosmo, A=A, ns=ns)
    likelihood = GaussianChi2(spectrum=spectrum, data=DATA)

    pipe = build(Posterior(likelihood, CustomPrior(omega_m=omega_m, A=A)))

    # omega_m provided as 0.99 but prior reparametrizes it to A=0.3 → likelihood sees omega_m=0.3.
    params = {'z': 0.5, 'A': 0.3, 'ns': 0.96}
    got = float(pipe(params))
    expected = analytic_logL(0.3, 0.5, 0.3, 0.96)
    assert abs(got - expected) < 1e-8, f'got {got}, expected {expected}'
    # Confirm this differs from the naive (non-reparametrized) result.
    assert abs(got - analytic_logL(0.99, 0.5, 0.3, 0.96)) > 1e-3


def test_posterior_value_and_grad():
    """Posterior = logL + logPrior; grad flows through both."""
    omega_m = Parameter('omega_m', value=0.3, prior=dict(dist='norm', loc=0.3, scale=0.01))
    z = Parameter('z', value=0.5)
    A = Parameter('A', value=1.0)
    ns = Parameter('ns', value=0.96)

    prior = Prior(omega_m=omega_m, z=z, A=A, ns=ns)
    cosmo = Cosmology(omega_m=omega_m, z=z)
    spectrum = PowerSpectrum(cosmo=cosmo, A=A, ns=ns)
    likelihood = GaussianChi2(spectrum=spectrum, data=DATA)
    pipe = build(Posterior(likelihood, prior))

    params = {'omega_m': 0.3, 'z': 0.5, 'A': 1.0, 'ns': 0.96}
    got = float(pipe(params))
    # Zero-lag prior: omega_m evaluated at its centre (loc=0.3) → prior contributes 0.
    logP = 0.
    assert abs(got - (analytic_logL(0.3, 0.5, 1.0, 0.96) + logP)) < 1e-8
    assert set(jax.grad(pipe)(params).keys()) == {'omega_m', 'z', 'A', 'ns'}
    assert abs(float(jax.jit(pipe)(params)) - got) < 1e-8


def test_posterior_early_exit():
    """Likelihood is not called when logprior == -inf (eager mode)."""
    _call_count = [0]

    class CountedLikelihood(Calculator):
        def __init__(self, spectrum, data, sigma=0.1):
            self.spectrum = spectrum
            self._data = data
            self._sigma = sigma

        def __call__(self):
            _call_count[0] += 1
            self.loglikelihood = -0.5 * jnp.sum(((self.spectrum.pk - self._data) / self._sigma) ** 2)
            return self.loglikelihood

        def tree_flatten(self):
            return [self.loglikelihood], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.loglikelihood = children[0]
            return obj

    omega_m = Parameter('omega_m', value=0.3, prior=dict(dist='uniform', limits=(0.2, 0.5)))
    z = Parameter('z', value=0.5)
    A = Parameter('A', value=1.0)
    ns = Parameter('ns', value=0.96)

    prior = Prior(omega_m=omega_m, z=z, A=A, ns=ns)
    cosmo = Cosmology(omega_m=omega_m, z=z)
    spectrum = PowerSpectrum(cosmo=cosmo, A=A, ns=ns)
    likelihood = CountedLikelihood(spectrum=spectrum, data=DATA)
    pipe = build(Posterior(likelihood, prior))
    _call_count[0] = 0

    pipe({'omega_m': 0.35, 'z': 0.5, 'A': 1.0, 'ns': 0.96})
    assert _call_count[0] == 1, f"Expected 1 call, got {_call_count[0]}"
    assert float(pipe({'omega_m': 0.1, 'z': 0.5, 'A': 1.0, 'ns': 0.96})) == float(-jnp.inf)
    assert _call_count[0] == 1, f"Expected still 1 call (no likelihood), got {_call_count[0]}"
    jax.jit(pipe)({'omega_m': 0.1, 'z': 0.5, 'A': 1.0, 'ns': 0.96})
    assert _call_count[0] == 2, f"Expected 2 calls (jit always traces), got {_call_count[0]}"


# ── GaussianLikelihood / analytic marginalisation ─────────────────────────────

def test_gaussian_likelihood_base():
    """GaussianLikelihood: logpdf, tree_flatten, and grad flow through theory."""

    class SpectrumLikelihood(GaussianLikelihood):
        def __init__(self, spectrum, data, covariance):
            self.spectrum = spectrum
            self.flatdata = jnp.asarray(data)
            self.precision = jnp.linalg.inv(jnp.asarray(covariance))

        def __call__(self):
            self.flattheory = self.spectrum.pk
            return super().__call__()

    sigma = 0.1
    _, _, _, _, _, spectrum, _ = _make_nodes()
    lik = SpectrumLikelihood(spectrum=spectrum, data=DATA, covariance=np.eye(len(K)) * sigma ** 2)
    pipe = build(lik)

    params = {'omega_m': 0.3, 'z': 0.5, 'A': 1.0, 'ns': 0.96}
    assert abs(float(pipe(params)) - analytic_logL(0.3, 0.5, 1.0, 0.96)) < 1e-8

    lik()
    children, aux = lik.tree_flatten()
    assert len(children) == 3
    recon = SpectrumLikelihood.tree_unflatten(aux, children)
    assert jnp.allclose(recon.flattheory, lik.flattheory)
    assert jnp.allclose(recon.precision, lik.precision)
    assert set(jax.grad(pipe)(params).keys()) == {'omega_m', 'z', 'A', 'ns'}


def test_analytic_marginalization():
    """AnalyticMarginalization: logpdf matches analytical formula; grad flows through theta."""
    sigma_d, sigma_alpha = 0.1, 2.0
    A_val, alpha_0 = 1.0, 0.0

    A = Parameter('A', value=A_val)
    alpha = Parameter('alpha', value=alpha_0, derived='marg', prior=dict(dist='norm', loc=0., scale=sigma_alpha))
    pipe = build(Posterior(_LinearTheory(A=A, alpha=alpha, data=DATA, covariance=np.eye(len(K)) * sigma_d ** 2), Prior()))

    params = {'A': A_val, 'alpha': alpha_0}
    got = float(pipe(params))

    K_np = np.array(K)
    r = np.array(DATA) - A_val * K_np
    B = K_np[:, None]
    P = np.eye(len(K)) / sigma_d ** 2
    P_alpha = np.array([[1.0 / sigma_alpha ** 2]])
    F = B.T @ P @ B + P_alpha
    b = B.T @ (P @ r)
    expected = float(-0.5 * r @ P @ r + 0.5 * float(b @ np.linalg.solve(F, b)) - 0.5 * np.log(float(F.flat[0])))
    assert abs(got - expected) < 1e-6, f'marg logpdf: got {got:.8f}, expected {expected:.8f}'

    grad = jax.grad(pipe)(params)
    eps = 1e-5
    fd = (float(pipe({'A': A_val + eps, 'alpha': alpha_0})) - float(pipe({'A': A_val - eps, 'alpha': alpha_0}))) / (2 * eps)
    assert abs(float(grad['A']) - fd) < 1e-4
    assert abs(float(jax.jit(pipe)(params)) - got) < 1e-8


def test_fixed_solved_param_stays_fixed():
    """A fixed parameter tagged derived='marg' / 'best' is not solved: it stays at its fixed value.

    Regression test: tagging nuisance parameters for analytic marginalization by name (e.g. 'sn4',
    fixed by default in comet's physical bases) silently freed the fixed ones.
    """
    sigma_d, sigma_alpha = 0.1, 2.0
    params = {'A': 1.1}

    def logpost(**kwargs):
        A = Parameter('A', value=1.0)
        alpha = Parameter('alpha', prior=dict(dist='norm', loc=0., scale=sigma_alpha), **kwargs)
        posterior = Posterior(_LinearTheory(A=A, alpha=alpha, data=DATA, covariance=np.eye(len(K)) * sigma_d ** 2), Prior())
        return float(build(posterior)(params)), posterior

    fixed, _ = logpost(value=0.5, fixed=True)
    free, _ = logpost(value=0.5, derived='marg')
    assert abs(free - fixed) > 1., 'the test needs the fixed and the marginalized alpha to differ'
    for derived in ['marg', 'best']:
        got, posterior = logpost(value=0.5, fixed=True, derived=derived)
        assert abs(got - fixed) < 1e-8, f'fixed alpha with derived={derived!r} was solved: {got} vs {fixed}'
        assert not posterior._solved_params, derived


def test_copy_does_not_share_parameters():
    """A Parameter updated on a copy leaves the original, and later copies, alone.

    Regression test: a pipeline profiling a copy of the likelihood with its solved parameters set
    to derived='best', then sampling another copy.  With shared Parameters the
    sampler's copy inherited 'best' and sampled the profile likelihood instead of the
    marginalised one.
    """
    from desilike.base import get_params
    sigma_d, sigma_alpha = 0.1, 2.0
    A = Parameter('A', value=1.0)
    alpha = Parameter('alpha', value=0.0, derived='marg', prior=dict(dist='norm', loc=0., scale=sigma_alpha))
    likelihood = _LinearTheory(A=A, alpha=alpha, data=DATA, covariance=np.eye(len(K)) * sigma_d ** 2)
    params = {'A': 1.1}
    marg = float(build(Posterior(copy(likelihood), Prior()))(params))

    profiler_likelihood = copy(likelihood)
    for param in get_params(profiler_likelihood).select(solved=True):
        param.update(derived='best')
    best = float(build(Posterior(profiler_likelihood, Prior()))(params))
    assert abs(best - marg) > 1e-3, 'the test needs the two solved modes to differ'

    assert get_params(likelihood)['alpha'].derived == 'marg'
    sampler_likelihood = copy(likelihood)
    sampler_alpha = get_params(sampler_likelihood)['alpha']
    assert sampler_alpha.derived == 'marg' and sampler_alpha.prior.std() == sigma_alpha
    assert abs(float(build(Posterior(sampler_likelihood, Prior()))(params)) - marg) < 1e-10

    # a derived expression reads the copy's own inputs
    b1 = Parameter('b1', value=1.5)
    b2 = Parameter('b2', value=3., derived='b1 * 2', depends=[b1])
    theory = _LinearTheory(A=b1, alpha=b2, data=DATA, covariance=np.eye(len(K)))
    twin = get_params(copy(theory))
    assert twin['b2'].depends['b1'] is twin['b1'] and twin['b1'] is not b1


def test_best_fit_solved():
    """derived='best': profile likelihood — parameter at MLE, no volume factor."""
    sigma_d = 0.1
    A_val, alpha_0 = 1.0, 0.0

    A = Parameter('A', value=A_val)
    alpha = Parameter('alpha', value=alpha_0, derived='best')
    pipe = build(Posterior(_LinearTheory(A=A, alpha=alpha, data=DATA, covariance=np.eye(len(K)) * sigma_d ** 2), Prior()))

    params = {'A': A_val, 'alpha': alpha_0}
    got = float(pipe(params))

    K_np = np.array(K)
    r = np.array(DATA) - A_val * K_np
    B = K_np[:, None]
    P = np.eye(len(K)) / sigma_d ** 2
    F = B.T @ P @ B
    b = B.T @ (P @ r)
    expected = float(-0.5 * r @ P @ r + 0.5 * float(b @ np.linalg.solve(F, b)))
    assert abs(got - expected) < 1e-6

    eps = 1e-5
    fd = (float(pipe({'A': A_val + eps, 'alpha': alpha_0})) - float(pipe({'A': A_val - eps, 'alpha': alpha_0}))) / (2 * eps)
    assert abs(float(jax.grad(pipe)(params)['A']) - fd) < 1e-4
    assert abs(float(jax.jit(pipe)(params)) - got) < 1e-8


def test_mixed_marg_best():
    """Mixed derived='marg' and derived='best': volume factor only for 'marg' param."""

    class TwoParamTheory(GaussianLikelihood):
        def __init__(self, A, alpha_m, alpha_b, data, covariance):
            self.A = A
            self.alpha_m = alpha_m
            self.alpha_b = alpha_b
            self.flatdata = jnp.asarray(data)
            self.precision = jnp.linalg.inv(jnp.asarray(covariance))

        def __call__(self):
            self.flattheory = (self.A + self.alpha_m + self.alpha_b) * K
            return super().__call__()

    sigma_d, sigma_m = 0.1, 2.0
    A_val = 1.0

    A = Parameter('A', value=A_val)
    alpha_m = Parameter('alpha_m', value=0.0, derived='marg', prior=dict(dist='norm', loc=0., scale=sigma_m))
    alpha_b = Parameter('alpha_b', value=0.0, derived='best')
    lik = TwoParamTheory(A=A, alpha_m=alpha_m, alpha_b=alpha_b, data=DATA, covariance=np.eye(len(K)) * sigma_d ** 2)
    pipe = build(Posterior(lik, Prior()))

    params = {'A': A_val, 'alpha_m': 0.0, 'alpha_b': 0.0}
    got = float(pipe(params))

    K_np = np.array(K)
    r = np.array(DATA) - A_val * K_np
    P = np.eye(len(K)) / sigma_d ** 2
    Bmat = np.column_stack([K_np, K_np])
    # Prior precision is added for every solved param (here only alpha_m=index 0 has one).
    F_full = Bmat.T @ P @ Bmat + np.diag([1.0 / sigma_m ** 2, 0.0])
    b_vec = Bmat.T @ (P @ r)
    quad = float(b_vec @ np.linalg.solve(F_full, b_vec))
    # Volume factor (Schur complement over 'best'): + ½ log|P_marg| − ½ log|F| + ½ log|F[best, best]|.
    _, logdet_F = np.linalg.slogdet(F_full)
    expected = float(-0.5 * r @ P @ r + 0.5 * quad - 0.5 * float(logdet_F) + 0.5 * np.log(float(F_full[1, 1])))
    assert abs(got - expected) < 1e-6, f'mixed logpdf: got {got:.8f}, expected {expected:.8f}'

    assert 'A' in jax.grad(pipe)(params)
    assert abs(float(jax.jit(pipe)(params)) - got) < 1e-8


def test_custom_jvp_linear_theory():
    """custom_jvp on the linear-alpha term: jacfwd uses the analytic rule; grad(posterior) works correctly."""

    @jax.custom_jvp
    def linear_term(alpha, template):
        return alpha * template

    @linear_term.defjvp
    def _(primals, tangents):
        alpha, template = primals
        dalpha, _ = tangents
        return alpha * template, dalpha * template

    class MixedTheory(GaussianLikelihood):
        def __init__(self, A, ns, alpha, data, cov):
            self.A = A
            self.ns = ns
            self.alpha = alpha
            self.flatdata = jnp.asarray(data)
            self.precision = jnp.linalg.inv(jnp.asarray(cov))

        def __call__(self):
            self.flattheory = self.A * K ** self.ns + linear_term(self.alpha.value, K)
            return super().__call__()

    sigma_d, sigma_alpha = 0.1, 2.0
    A_val, ns_val, alpha_0 = 1.0, 0.96, 0.0

    A = Parameter('A', value=A_val)
    ns = Parameter('ns', value=ns_val)
    alpha = Parameter('alpha', value=alpha_0, derived='marg', prior=dict(dist='norm', loc=0., scale=sigma_alpha))
    lik = MixedTheory(A=A, ns=ns, alpha=alpha, data=DATA, cov=np.eye(len(K)) * sigma_d ** 2)
    pipe = build(Posterior(lik, Prior()))

    params = {'A': A_val, 'ns': ns_val, 'alpha': alpha_0}
    got = float(pipe(params))

    K_np = np.array(K)
    r = np.array(DATA) - A_val * K_np ** ns_val
    B = K_np[:, None]
    P = np.eye(len(K)) / sigma_d ** 2
    P_alpha = np.array([[1.0 / sigma_alpha ** 2]])
    F = B.T @ P @ B + P_alpha
    b = B.T @ (P @ r)
    expected = float(-0.5 * r @ P @ r + 0.5 * float(b @ np.linalg.solve(F, b)) - 0.5 * np.log(float(F.flat[0])))
    assert abs(got - expected) < 1e-6

    grad = jax.grad(pipe)(params)
    eps = 1e-5
    for name in ('A', 'ns'):
        fd = (float(pipe({**params, name: params[name] + eps})) - float(pipe({**params, name: params[name] - eps}))) / (2 * eps)
        assert abs(float(grad[name]) - fd) < 1e-4
    assert abs(float(jax.jit(pipe)(params)) - got) < 1e-8


def test_two_stage_marginalization():
    """Two-stage analytic marginalization: stage_i (PT, no alpha deps) runs once; stage_ii (Tracer) linearized.

    Validates:
    1. logpdf_marg == logpdf_full evaluated at the analytically derived argmin alpha.
    2. derived (optimal alpha) from eager call == derived from JIT call.
    3. Gradient of logpdf_full w.r.t. alpha at optimal alpha is ~0 (true argmin).
    4. Perturbing alpha away from optimal decreases logpdf_full.
    """

    class PTTable(Calculator):
        """Simulates a PT emulator: computes a 2-component table from non-alpha params."""
        def __init__(self, cosmo, A, ns):
            self.cosmo = cosmo
            self.A = A
            self.ns = ns

        def __call__(self):
            self.table = jnp.stack([
                self.A * K ** self.ns * self.cosmo.growth_factor ** 2,
                self.A * K ** (self.ns + 0.5) * self.cosmo.growth_factor ** 2,
            ])
            return self.table

        def tree_flatten(self):
            return [self.table], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.table = children[0]
            return obj

    class PTTracer(GaussianLikelihood):
        """Simulates a Tracer: theory = alpha_0 * pt.table[0] + alpha_1 * pt.table[1]."""
        def __init__(self, pt, alpha_0, alpha_1, data, covariance):
            self.pt = pt
            self.alpha_0 = alpha_0
            self.alpha_1 = alpha_1
            self.flatdata = jnp.asarray(data)
            self.precision = jnp.linalg.inv(jnp.asarray(covariance))

        def __call__(self):
            self.flattheory = self.alpha_0 * self.pt.table[0] + self.alpha_1 * self.pt.table[1]
            return super().__call__()

    sigma_d = 0.1
    omega_m_val, z_val = 0.3, 0.5
    A_val, ns_val = 1.0, 0.96
    alpha_0_val, alpha_1_val = 0.0, 0.0

    omega_m = Parameter('omega_m', value=omega_m_val)
    z       = Parameter('z',       value=z_val)
    A       = Parameter('A',       value=A_val)
    ns      = Parameter('ns',      value=ns_val)
    alpha_0 = Parameter('alpha_0', value=alpha_0_val, derived='best')
    alpha_1 = Parameter('alpha_1', value=alpha_1_val, derived='best')

    cosmo = Cosmology(omega_m=omega_m, z=z)
    pt    = PTTable(cosmo=cosmo, A=A, ns=ns)
    lik   = PTTracer(pt=pt, alpha_0=alpha_0, alpha_1=alpha_1,
                     data=DATA, covariance=np.eye(len(K)) * sigma_d ** 2)

    pipe_marg = build(Posterior(lik))
    # Full pipeline with alpha_0, alpha_1 as free params for reference logpdf_full.
    omega_m2 = Parameter('omega_m', value=omega_m_val)
    z2       = Parameter('z',       value=z_val)
    A2       = Parameter('A',       value=A_val)
    ns2      = Parameter('ns',      value=ns_val)
    alpha_02 = Parameter('alpha_0', value=alpha_0_val)
    alpha_12 = Parameter('alpha_1', value=alpha_1_val)
    cosmo2   = Cosmology(omega_m=omega_m2, z=z2)
    pt2      = PTTable(cosmo=cosmo2, A=A2, ns=ns2)
    lik2     = PTTracer(pt=pt2, alpha_0=alpha_02, alpha_1=alpha_12,
                        data=DATA, covariance=np.eye(len(K)) * sigma_d ** 2)
    pipe_full = build(Posterior(lik2))

    # Perturb cosmo/bias params to get a non-trivial optimal alpha.
    params_marg = {'omega_m': omega_m_val + 0.05, 'z': z_val, 'A': A_val + 0.1, 'ns': ns_val}

    # ----- 1. Eager: value correctness -----
    logpdf_marg = float(pipe_marg(params_marg))
    derived_eager = {p.name: float(p.value) for p in pipe_marg.params.select(derived='best')}
    alpha_names = list(derived_eager.keys())

    params_full_at_opt = {**params_marg, **derived_eager}
    logpdf_full_at_opt = float(pipe_full(params_full_at_opt))

    assert abs(logpdf_marg - logpdf_full_at_opt) < 1e-10, (
        f'marg logpdf {logpdf_marg:.12f} != full@argmin {logpdf_full_at_opt:.12f}, diff={logpdf_marg - logpdf_full_at_opt:.3e}'
    )

    # ----- 2. JIT: derived values match eager -----
    jit_fn = jax.jit(lambda p: pipe_marg(p, return_derived=True))
    logpdf_jit, dd_jit = jit_fn(params_marg)
    jax.block_until_ready(logpdf_jit)
    derived_jit = {name: float(dd_jit[name]) for name in alpha_names}

    assert abs(float(logpdf_jit) - logpdf_marg) < 1e-10, (
        f'JIT logpdf {float(logpdf_jit):.12f} != eager {logpdf_marg:.12f}'
    )
    for name in alpha_names:
        assert abs(derived_eager[name] - derived_jit[name]) < 1e-10, (
            f'JIT derived[{name}] {derived_jit[name]:.10f} != eager {derived_eager[name]:.10f}'
        )

    # ----- 3. Gradient at argmin is ~0 -----
    grad_full = jax.grad(pipe_full)(params_full_at_opt)
    for name in alpha_names:
        assert abs(float(grad_full[name])) < 1e-8, (
            f'grad wrt {name} = {float(grad_full[name]):.3e} at claimed argmin; expected ~0'
        )

    # ----- 4. Perturbation test: both sides decrease logpdf_full -----
    eps = 1e-3
    for name in alpha_names:
        p_up   = {**params_full_at_opt, name: params_full_at_opt[name] + eps}
        p_down = {**params_full_at_opt, name: params_full_at_opt[name] - eps}
        assert float(pipe_full(p_up))   < logpdf_full_at_opt + 1e-10, f'{name}+eps improves logpdf_full'
        assert float(pipe_full(p_down)) < logpdf_full_at_opt + 1e-10, f'{name}-eps improves logpdf_full'


def test_two_stage_marginalization_multi_tracer():
    """Two-stage analytic marginalization with two independent Gaussian likelihoods sharing one cosmo.

    Regression test for the bug where build(stage_i_root, ...) only ran the sub-graph reachable
    from the last Stage-i node in topo order.  In a 2-tracer setup the PT for the first tracer
    (pt1) came earlier in topo order than the second tracer's full chain, so pt1 had stale
    build-time values in stage_i_flat — giving wrong Jacobians and wrong optimal alphas for
    tracer 1.

    Validates (for each tracer independently):
    1. logpdf_marg == logpdf_full evaluated at the analytically derived argmin alpha.
    2. Derived (optimal alpha) from eager call == derived from JIT call.
    3. Gradient of logpdf_full w.r.t. alpha at its argmin is ~0.
    4. Perturbing alpha away from its argmin decreases logpdf_full.
    """

    class PTTable(Calculator):
        def __init__(self, cosmo, A, ns):
            self.cosmo = cosmo
            self.A = A
            self.ns = ns

        def __call__(self):
            self.table = jnp.stack([
                self.A * K ** self.ns * self.cosmo.growth_factor ** 2,
                self.A * K ** (self.ns + 0.5) * self.cosmo.growth_factor ** 2,
            ])
            return self.table

        def tree_flatten(self):
            return [self.table], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.table = children[0]
            return obj

    class PTTracer(GaussianLikelihood):
        def __init__(self, pt, alpha_0, alpha_1, data, covariance):
            self.pt = pt
            self.alpha_0 = alpha_0
            self.alpha_1 = alpha_1
            self.flatdata = jnp.asarray(data)
            self.precision = jnp.linalg.inv(jnp.asarray(covariance))

        def __call__(self):
            self.flattheory = self.alpha_0 * self.pt.table[0] + self.alpha_1 * self.pt.table[1]
            return super().__call__()

    sigma_d = 0.1
    rng = np.random.default_rng(7)
    data1 = jnp.array(rng.normal(1.2, sigma_d, len(K)))
    data2 = jnp.array(rng.normal(0.8, sigma_d, len(K)))

    omega_m_val, z_val = 0.3, 0.5
    A1_val, ns1_val = 1.0, 0.96
    A2_val, ns2_val = 0.8, 1.02

    # ── marginalizing pipeline ──────────────────────────────────────────────────
    omega_m  = Parameter('omega_m',  value=omega_m_val)
    z        = Parameter('z',        value=z_val)
    A1       = Parameter('A1',       value=A1_val)
    ns1      = Parameter('ns1',      value=ns1_val)
    A2       = Parameter('A2',       value=A2_val)
    ns2      = Parameter('ns2',      value=ns2_val)
    alpha_01 = Parameter('alpha_01', value=0., derived='best')
    alpha_11 = Parameter('alpha_11', value=0., derived='best')
    alpha_02 = Parameter('alpha_02', value=0., derived='best')
    alpha_12 = Parameter('alpha_12', value=0., derived='best')

    cosmo = Cosmology(omega_m=omega_m, z=z)
    pt1   = PTTable(cosmo=cosmo, A=A1, ns=ns1)
    pt2   = PTTable(cosmo=cosmo, A=A2, ns=ns2)
    lik1  = PTTracer(pt=pt1, alpha_0=alpha_01, alpha_1=alpha_11,
                     data=data1, covariance=np.eye(len(K)) * sigma_d ** 2)
    lik2  = PTTracer(pt=pt2, alpha_0=alpha_02, alpha_1=alpha_12,
                     data=data2, covariance=np.eye(len(K)) * sigma_d ** 2)
    pipe_marg = build(Posterior(SumLikelihood([lik1, lik2])))

    # ── full pipeline (alphas free) for reference ───────────────────────────────
    om2 = Parameter('omega_m',  value=omega_m_val)
    z2  = Parameter('z',        value=z_val)
    b1  = Parameter('A1',       value=A1_val)
    c1  = Parameter('ns1',      value=ns1_val)
    b2  = Parameter('A2',       value=A2_val)
    c2  = Parameter('ns2',      value=ns2_val)
    a01 = Parameter('alpha_01', value=0.)
    a11 = Parameter('alpha_11', value=0.)
    a02 = Parameter('alpha_02', value=0.)
    a12 = Parameter('alpha_12', value=0.)
    cosmo2 = Cosmology(omega_m=om2, z=z2)
    pt1f   = PTTable(cosmo=cosmo2, A=b1, ns=c1)
    pt2f   = PTTable(cosmo=cosmo2, A=b2, ns=c2)
    lik1f  = PTTracer(pt=pt1f, alpha_0=a01, alpha_1=a11,
                      data=data1, covariance=np.eye(len(K)) * sigma_d ** 2)
    lik2f  = PTTracer(pt=pt2f, alpha_0=a02, alpha_1=a12,
                      data=data2, covariance=np.eye(len(K)) * sigma_d ** 2)
    pipe_full = build(Posterior(SumLikelihood([lik1f, lik2f])))

    # Perturb cosmo/shape params so optimal alpha != 0 for both tracers.
    params_marg = {'omega_m': omega_m_val + 0.05, 'z': z_val,
                   'A1': A1_val + 0.15, 'ns1': ns1_val,
                   'A2': A2_val - 0.10, 'ns2': ns2_val + 0.02}

    # ----- 1. Eager: value correctness -----
    logpdf_marg = float(pipe_marg(params_marg))
    derived_eager = {p.name: float(p.value)
                     for p in pipe_marg.params.select(derived='best')}
    alpha_names = list(derived_eager.keys())

    params_full_at_opt = {**params_marg, **derived_eager}
    logpdf_full_at_opt = float(pipe_full(params_full_at_opt))

    assert abs(logpdf_marg - logpdf_full_at_opt) < 1e-8, (
        f'marg logpdf {logpdf_marg:.12f} != full@argmin {logpdf_full_at_opt:.12f}, '
        f'diff={logpdf_marg - logpdf_full_at_opt:.3e}'
    )

    # ----- 2. JIT: derived values match eager -----
    jit_fn = jax.jit(lambda p: pipe_marg(p, return_derived=True))
    logpdf_jit, dd_jit = jit_fn(params_marg)
    jax.block_until_ready(logpdf_jit)
    derived_jit = {name: float(dd_jit[name]) for name in alpha_names}

    assert abs(float(logpdf_jit) - logpdf_marg) < 1e-8, (
        f'JIT logpdf {float(logpdf_jit):.12f} != eager {logpdf_marg:.12f}'
    )
    for name in alpha_names:
        assert abs(derived_eager[name] - derived_jit[name]) < 1e-10, (
            f'JIT derived[{name}] {derived_jit[name]:.10f} != eager {derived_eager[name]:.10f}'
        )

    # ----- 3. Gradient at argmin is ~0 -----
    grad_full = jax.grad(pipe_full)(params_full_at_opt)
    for name in alpha_names:
        assert abs(float(grad_full[name])) < 1e-7, (
            f'grad wrt {name} = {float(grad_full[name]):.3e} at claimed argmin; expected ~0'
        )

    # ----- 4. Perturbation test -----
    eps = 1e-3
    for name in alpha_names:
        p_up   = {**params_full_at_opt, name: params_full_at_opt[name] + eps}
        p_down = {**params_full_at_opt, name: params_full_at_opt[name] - eps}
        assert float(pipe_full(p_up))   < logpdf_full_at_opt + 1e-10, f'{name}+eps improves logpdf_full'
        assert float(pipe_full(p_down)) < logpdf_full_at_opt + 1e-10, f'{name}-eps improves logpdf_full'


# ── several tracers: merged linearisation and snap ────────────────────────────

class _Growth(Calculator):
    """JAX-native: growth_factor = omega_m^0.55 / (1 + z), shared by the tracers."""

    def __init__(self, omega_m, z):
        self.omega_m = omega_m
        self.z = z

    def __call__(self):
        self.growth_factor = self.omega_m ** 0.55 / (1.0 + self.z)
        return self.growth_factor

    def tree_flatten(self):
        return [self.growth_factor], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.growth_factor = children[0]
        return obj


class _SnapPT(Calculator):
    """One per tracer: table = A * D^2 * [k^ns, k^(ns + 0.5)]."""
    _call_count = 0

    def snap_flatten(self):
        return (), ()

    def __init__(self, growth, A, ns):
        self.growth = growth
        self.A = A
        self.ns = ns

    def __call__(self):
        _SnapPT._call_count += 1
        self.table = self.A * self.growth.growth_factor ** 2 * jnp.stack([K ** self.ns, K ** (self.ns + 0.5)])
        return self.table

    def tree_flatten(self):
        return [self.table], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.table = children[0]
        return obj


class _SnapTracer(Calculator):
    """power = alpha_0 * table[0] + alpha_1 * table[1] + shot (+ sn * k^2), linear in the alphas; the shot noise differs across tracers,
    and the sn term is left out when sn is fixed."""
    _call_count = 0

    def snap_flatten(self):
        return (self._shot,), ()

    def snap_unflatten(self, children):
        self._shot, = children

    def __init__(self, pt, alpha_0, alpha_1, sn, shot=0.):
        self.pt = pt
        self.alpha_0 = alpha_0
        self.alpha_1 = alpha_1
        self.sn = sn

    def __post_init__(self, pt, alpha_0, alpha_1, sn, shot=0.):
        self._shot = float(shot)

    def __call__(self):
        _SnapTracer._call_count += 1
        self.power = self.alpha_0 * self.pt.table[0] + self.alpha_1 * self.pt.table[1] + self._shot
        if not self.sn.fixed:
            self.power = self.power + self.sn * K**2
        return self.power

    def tree_flatten(self):
        return [self.power], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.power = children[0]
        return obj


class _SnapObservable(GaussianLikelihood):
    """Gaussian likelihood of one tracer's power."""

    def __init__(self, theory, data, covariance):
        self.theory = theory
        self.flatdata = jnp.asarray(data)
        self.precision = jnp.linalg.inv(jnp.asarray(covariance))

    def __call__(self):
        self.flattheory = self.theory.power
        return super().__call__()


_TRACER_DATA = [jnp.array(np.random.default_rng(seed).normal(mean, 0.1, len(K))) for seed, mean in [(11, 1.2), (12, 0.8)]]
_TRACER_SHOTS = [0.05, 0.1]


def _tracer_observables(growth, tracer_indices, alpha_kwargs, sn_kwargs=(dict(value=0.), dict(value=0.))):
    """Return the pts, tracers and observables of the given tracers (indices 0, 1), all on one *growth*; sn fixed (off) by default."""
    pts, tracers, observables = [], [], []
    for tracer_idx in tracer_indices:
        suffix = f'{tracer_idx + 1:d}'
        pt = _SnapPT(growth=growth, A=Parameter(f'A{suffix}', value=1.0), ns=Parameter(f'ns{suffix}', value=0.96))
        alphas = {f'alpha_{alpha_idx:d}': Parameter(f'alpha_{alpha_idx:d}{suffix}', **alpha_kwargs[tracer_idx][alpha_idx]) for alpha_idx in range(2)}
        tracer = _SnapTracer(pt=pt, sn=Parameter(f'sn{suffix}', **sn_kwargs[tracer_idx]), shot=_TRACER_SHOTS[tracer_idx], **alphas)
        pts.append(pt)
        tracers.append(tracer)
        observables.append(_SnapObservable(theory=tracer, data=_TRACER_DATA[tracer_idx], covariance=np.eye(len(K)) * 0.1 ** 2))
    return pts, tracers, observables


def _tracer_params(tracer_indices):
    params = {'omega_m': 0.33, 'z': 0.5}
    tracer_values = [(1.15, 0.96), (0.9, 0.98)]
    for tracer_idx in tracer_indices:
        A_value, ns_value = tracer_values[tracer_idx]
        params.update({f'A{tracer_idx + 1:d}': A_value, f'ns{tracer_idx + 1:d}': ns_value})
    return params


def test_merged_linearisation_matches_separate_posteriors():
    """Two tracers on one cosmology, solved parameters of different counts (2 and 1): the joint posterior, whose groups are linearised
    in one pass, equals the sum of the two single-tracer posteriors -- value, derived (solved) values and gradient, eager and jitted."""
    alpha_kwargs = [[dict(value=0., derived='marg', prior=dict(dist='norm', loc=0., scale=2.)),
                     dict(value=0., derived='marg', prior=dict(dist='norm', loc=0.5, scale=1.))],
                    [dict(value=0., derived='best', prior=dict(dist='norm', loc=0., scale=2.)),
                     dict(value=0.3, derived='marg', fixed=True, prior=dict(dist='norm', loc=0., scale=1.))]]

    def make_posterior(tracer_indices):
        growth = _Growth(omega_m=Parameter('omega_m', value=0.3), z=Parameter('z', value=0.5))
        observables = _tracer_observables(growth, tracer_indices, alpha_kwargs)[-1]
        return build(Posterior(SumLikelihood(observables)))

    joint = make_posterior([0, 1])
    separate = [make_posterior([tracer_idx]) for tracer_idx in range(2)]
    # the joint posterior linearises its two groups in one pass, over one view of both tracers' components
    assert len(joint.root._groups) == 2 and len(joint.root._merged[0].root) == 2
    assert all(len(posterior.root._groups) == 1 for posterior in separate)

    params = _tracer_params([0, 1])
    separate_params = [_tracer_params([tracer_idx]) for tracer_idx in range(2)]

    for transform in [lambda function: function, jax.jit]:
        joint_value, joint_derived = transform(lambda values: joint(values, return_derived=True))(params)
        expected_value, expected_derived = 0., {}
        for posterior, values in zip(separate, separate_params):
            value, derived = transform(lambda values, posterior=posterior: posterior(values, return_derived=True))(values)
            expected_value += value
            expected_derived.update(derived)
        assert np.allclose(joint_value, expected_value, rtol=1e-12, atol=1e-10)
        for name in ['alpha_01', 'alpha_11', 'alpha_02']:
            assert np.allclose(joint_derived[name], expected_derived[name], rtol=1e-10, atol=1e-12), name
        assert np.allclose(joint_derived['alpha_12'], 0.3)

    joint_gradient = jax.jit(jax.grad(joint))(params)
    expected_gradient = dict.fromkeys(params, 0.)
    for posterior, values in zip(separate, separate_params):
        for name, value in jax.jit(jax.grad(posterior))(values).items():
            expected_gradient[name] += value
    for name in params:
        assert np.allclose(joint_gradient[name], expected_gradient[name], rtol=1e-10, atol=1e-10), name


def test_derived_values_at_the_solved_values_come_from_the_solve():
    """With solved parameters, a traced call takes the derived values from the runs of the solve: an output of a calculator depending
    on no solved parameter from the pre-pass (sigma, which has a prior) or from the view of its component (shift), and one written
    downstream of a solved parameter (each tracer's norm) from a view over its writers alone, run at the solved values with the pre-pass
    outputs injected. They equal those of an eager call, which runs the whole likelihood at the solved values and leaves its calculators
    there; so do the value and the gradient (against finite differences)."""

    class _GrowthSigma(_Growth):

        def __init__(self, omega_m, z):
            super().__init__(omega_m, z)
            self.sigma = Parameter('sigma', value=0.8, derived=True)

        def __call__(self):
            super().__call__()
            self.sigma.value = 0.8 * self.growth_factor

    class _NormTracer(_SnapTracer):

        def __init__(self, pt, alpha_0, alpha_1, sn, shot=0., norm=None):
            super().__init__(pt, alpha_0, alpha_1, sn, shot=shot)
            self.norm = norm

        def __post_init__(self, pt, alpha_0, alpha_1, sn, shot=0., norm=None):
            super().__post_init__(pt, alpha_0, alpha_1, sn, shot=shot)

        def __call__(self):
            super().__call__()
            self.norm.value = jnp.sum(self.power)

    class _ShiftTheory(Calculator):

        def __init__(self, growth, amplitude):
            self.growth = growth
            self.amplitude = amplitude
            self.shift = Parameter('shift', value=0., derived=True)

        def __call__(self):
            self.shift.value = self.amplitude * self.growth.growth_factor
            self.power = self.shift.value * jnp.ones_like(K)

        def tree_flatten(self):
            return [self.power], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.power = children[0]
            return obj

    growth = _GrowthSigma(omega_m=Parameter('omega_m', value=0.3), z=Parameter('z', value=0.5))
    growth.sigma.update(prior=dict(dist='norm', loc=0.3, scale=0.1))
    alpha_kwargs = dict(value=0., derived='marg', prior=dict(dist='norm', loc=0., scale=2.))
    tracers, observables = [], []
    for tracer_idx in range(2):
        suffix = f'{tracer_idx + 1:d}'
        pt = _SnapPT(growth=growth, A=Parameter(f'A{suffix}', value=1.0), ns=Parameter(f'ns{suffix}', value=0.96))
        tracer = _NormTracer(pt=pt, alpha_0=Parameter(f'alpha_0{suffix}', **alpha_kwargs), alpha_1=Parameter(f'alpha_1{suffix}', **alpha_kwargs),
                             sn=Parameter(f'sn{suffix}', value=0., fixed=True), shot=_TRACER_SHOTS[tracer_idx],
                             norm=Parameter(f'norm{suffix}', value=0., derived=True))
        tracers.append(tracer)
        observables.append(_SnapObservable(theory=tracer, data=_TRACER_DATA[tracer_idx], covariance=np.eye(len(K)) * 0.1 ** 2))
    shift_theory = _ShiftTheory(growth, Parameter('amplitude', value=1., prior=dict(dist='norm', loc=1., scale=1.)))
    observables.append(_SnapObservable(theory=shift_theory, data=_TRACER_DATA[0], covariance=np.eye(len(K)) * 0.1 ** 2))
    posterior = build(Posterior(SumLikelihood(observables)))

    root = posterior.root
    assert root._derived_from_global == ['sigma'] and root._derived_from_views == [['shift']]
    _rest_pipe, rest_global, rest_names = root._derived_rest
    assert sorted(rest_names) == ['norm1', 'norm2']
    assert sorted(type(node).__name__ for node in rest_global) == ['_GrowthSigma', '_SnapPT', '_SnapPT']

    params = _tracer_params([0, 1]) | {'amplitude': 1.3}
    names = ['sigma', 'shift', 'norm1', 'norm2', 'alpha_01', 'alpha_11', 'alpha_02', 'alpha_12']
    eager_value, eager_derived = posterior(params, return_derived=True)
    for tracer_idx, tracer in enumerate(tracers):
        assert np.allclose(eager_derived[f'norm{tracer_idx + 1:d}'], np.sum(tracer.power), rtol=1e-12)
    growth_factor = 0.33 ** 0.55 / 1.5
    assert np.allclose(eager_derived['sigma'], 0.8 * growth_factor, rtol=1e-12)
    assert np.allclose(eager_derived['shift'], 1.3 * growth_factor, rtol=1e-12)
    jitted_value, jitted_derived = jax.jit(lambda values: posterior(values, return_derived=True))(params)
    assert np.allclose(jitted_value, eager_value, rtol=1e-12, atol=1e-10)
    for name in names:
        assert np.allclose(jitted_derived[name], eager_derived[name], rtol=1e-10, atol=1e-12), name

    gradient = jax.jit(jax.grad(posterior))(params)
    step = 1e-6
    for name in ['omega_m', 'amplitude', 'A1']:
        finite_difference = (posterior(params | {name: params[name] + step}) - posterior(params | {name: params[name] - step})) / (2 * step)
        assert np.allclose(gradient[name], finite_difference, rtol=1e-6, atol=1e-6), name


def test_snap_is_automatic_and_matches_unsnapped():
    """The build snaps the pts and the tracers of two tracers (classes whose ``snap_flatten()`` gives what may differ and what must be the
    same): one ``__call__`` each in traced graphs, the same value, derived values and gradient as with ``override(snap=False)``, fewer
    traced calls, and the same on a copy. The tracers differ in their shot noise (batched) and in the value of sn. The observables, whose
    class does not give it, are not snapped."""
    from desilike.context import override
    alpha_kwargs = [[dict(value=0., derived='marg', prior=dict(dist='norm', loc=0., scale=2.)),
                     dict(value=0., derived='marg', prior=dict(dist='norm', loc=0.5, scale=1.))]] * 2
    sn_kwargs = [dict(value=0.7, prior=dict(dist='norm', loc=0., scale=1.)), dict(value=0.1, prior=dict(dist='norm', loc=0., scale=1.))]
    growth = _Growth(omega_m=Parameter('omega_m', value=0.3), z=Parameter('z', value=0.5))
    posterior = Posterior(SumLikelihood(_tracer_observables(growth, [0, 1], alpha_kwargs, sn_kwargs=sn_kwargs)[-1]))
    params = _tracer_params([0, 1]) | {'sn1': 0.3, 'sn2': 0.2}
    alpha_names = ['alpha_01', 'alpha_11', 'alpha_02', 'alpha_12']

    def traced(pipe, snapped):
        """Value, derived values and gradient from jitted calls, and the number of pt and tracer calls their tracing made."""
        with override(pipe, snap=snapped):
            _SnapPT._call_count = _SnapTracer._call_count = 0
            value, derived = jax.jit(lambda values: pipe(values, return_derived=True))(params)
            gradient = jax.jit(jax.grad(pipe))(params)
        return value, {name: derived[name] for name in alpha_names}, gradient, (_SnapPT._call_count, _SnapTracer._call_count)

    pipe = build(posterior)
    assert sorted(type(plan['members'][0]).__name__ for plan in pipe.root._likelihood._snap_plans) == ['_SnapPT', '_SnapTracer']
    reference_value, reference_derived, reference_gradient, reference_counts = traced(pipe, snapped=False)
    for snapped_pipe in [pipe, build(copy(posterior))]:
        value, derived, gradient, counts = traced(snapped_pipe, snapped=True)
        assert np.allclose(value, reference_value, rtol=1e-12, atol=1e-10)
        for name in alpha_names:
            assert np.allclose(derived[name], reference_derived[name], rtol=1e-10, atol=1e-12), name
        for name in params:
            assert np.allclose(gradient[name], reference_gradient[name], rtol=1e-10, atol=1e-10), name
        assert all(count < reference_count for count, reference_count in zip(counts, reference_counts)), (counts, reference_counts)
    assert np.allclose(pipe(params), reference_value, rtol=1e-12, atol=1e-10)  # eager


def test_snap_follows_override_of_fixed():
    """``fixed`` changed by override() after the build is what a snapped graph traces, with the unsnapped graph's value and gradient
    under the same override: members fixing different parameters run apart, those fixing the same run together. sn, free on both tracers
    at the build and fixed on one of them, runs the tracers apart, and fixed on both runs them together; ns, fixed on both pts (without a
    prior) and freed on one, runs the pts apart."""
    from desilike.context import override
    alpha_kwargs = [[dict(value=0., derived='marg', prior=dict(dist='norm', loc=0., scale=2.)),
                     dict(value=0., derived='marg', prior=dict(dist='norm', loc=0.5, scale=1.))]] * 2
    sn_kwargs = [dict(value=0.7, prior=dict(dist='norm', loc=0., scale=1.)), dict(value=0.1, prior=dict(dist='norm', loc=0., scale=1.))]
    growth = _Growth(omega_m=Parameter('omega_m', value=0.3), z=Parameter('z', value=0.5))
    pipe = build(Posterior(SumLikelihood(_tracer_observables(growth, [0, 1], alpha_kwargs, sn_kwargs=sn_kwargs)[-1])))
    base_params = _tracer_params([0, 1])

    def traced(transform=lambda function: function):
        """The value (or its *transform*) traced again, with the number of pt and tracer calls the trace made: jax keys its trace
        cache on the function, while override() changes what a trace reads."""
        _SnapPT._call_count = _SnapTracer._call_count = 0
        function = jax.jit(transform(lambda values: pipe(values)))
        return lambda values: (function(values), (_SnapPT._call_count, _SnapTracer._call_count))

    for fixed, params in [({'sn1': True}, base_params | {'sn2': 0.2}), ({'sn1': True, 'sn2': True}, base_params),
                          ({'ns1': False}, base_params)]:
        with override(pipe, fixed=fixed):
            with override(pipe, snap=False):
                reference_value, reference_counts = traced()(params)
                reference_gradient = traced(jax.grad)(params)[0]
            value, counts = traced()(params)
            gradient = traced(jax.grad)(params)[0]
        assert np.allclose(value, reference_value, rtol=1e-12, atol=1e-10), fixed
        for name in params:
            assert np.allclose(gradient[name], reference_gradient[name], rtol=1e-10, atol=1e-10), (fixed, name)
        # the tracers run together unless one fixes sn and not the other, and so do the pts with ns
        assert (counts[1] == reference_counts[1]) if len(fixed) == 1 and 'sn1' in fixed else (counts[1] < reference_counts[1]), (fixed, counts, reference_counts)
        assert (counts[0] == reference_counts[0]) if 'ns1' in fixed else (counts[0] < reference_counts[0]), (fixed, counts, reference_counts)
    params = base_params | {'sn1': 0.3, 'sn2': 0.2}
    with override(pipe, snap=False):
        reference_value = traced()(params)[0]
    assert np.allclose(traced()(params)[0], reference_value, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize('snapped', [False, True])
def test_checkpoint_matches_plain(snapped):
    """Calculators tagged ``_checkpoint`` (rematerialised in the backward pass) give the same value and gradient, alone or snapped."""
    from desilike.context import override
    alpha_kwargs = [[dict(value=0., derived='marg', prior=dict(dist='norm', loc=0., scale=2.)),
                     dict(value=0., derived='marg', prior=dict(dist='norm', loc=0.5, scale=1.))]] * 2

    def make_pipe(checkpointed):
        growth = _Growth(omega_m=Parameter('omega_m', value=0.3), z=Parameter('z', value=0.5))
        pts, tracers, observables = _tracer_observables(growth, [0, 1], alpha_kwargs)
        for calculator in pts + tracers:
            calculator._checkpoint = checkpointed
        return build(Posterior(SumLikelihood(observables)))

    params = _tracer_params([0, 1])
    reference, checkpointed = make_pipe(False), make_pipe(True)
    with override(reference, snap=snapped), override(checkpointed, snap=snapped):
        assert np.allclose(jax.jit(checkpointed)(params), jax.jit(reference)(params), rtol=1e-12, atol=1e-10)
        reference_gradient, gradient = jax.jit(jax.grad(reference))(params), jax.jit(jax.grad(checkpointed))(params)
        for name in params:
            assert np.allclose(gradient[name], reference_gradient[name], rtol=1e-10, atol=1e-10), name
        # the remat is in the gradient's program
        jaxpr = str(jax.make_jaxpr(jax.grad(checkpointed))(params))
        assert 'remat' in jaxpr or 'checkpoint' in jaxpr


def test_snap_groups_the_readers_of_emulated_calculators():
    """Two pts deployed from two emulators (two deployed classes): their tracers, which read them through their outputs, run as one snap
    group, with the unsnapped graph's value and gradient. The emulated pts run one by one."""
    from desilike.context import override
    from desilike.base import replace
    from desilike.emulators import Emulator, Space
    alpha_kwargs = [[dict(value=0., derived='marg', prior=dict(dist='norm', loc=0., scale=2.)),
                     dict(value=0., derived='marg', prior=dict(dist='norm', loc=0.5, scale=1.))]] * 2
    growth = _Growth(omega_m=Parameter('omega_m', value=0.3), z=Parameter('z', value=0.5))
    pts, _tracers, observables = _tracer_observables(growth, [0, 1], alpha_kwargs)
    posterior = Posterior(SumLikelihood(observables))
    for tracer_idx, pt in enumerate(pts):
        emulator = Emulator(pt, Space(bounds={f'A{tracer_idx + 1:d}': (0.8, 1.4), f'ns{tracer_idx + 1:d}': (0.9, 1.)}))
        emulator.train(budget=3)
        replace(posterior, pt, emulator.to_calculator())
    pipe = build(posterior)
    assert sorted(type(plan['members'][0]).__name__ for plan in pipe.root._likelihood._snap_plans) == ['_SnapTracer']
    params = {'A1': 1.15, 'ns1': 0.96, 'A2': 0.9, 'ns2': 0.98}
    with override(pipe, snap=False):
        reference_value = jax.jit(pipe)(params)
        reference_gradient = jax.jit(jax.grad(pipe))(params)
    assert np.allclose(jax.jit(pipe)(params), reference_value, rtol=1e-12, atol=1e-10)
    gradient = jax.jit(jax.grad(pipe))(params)
    for name in params:
        assert np.allclose(gradient[name], reference_gradient[name], rtol=1e-10, atol=1e-10), name


class _FactorPT(_SnapPT):
    """A pt whose tracer reads a factor of its instance data through a method, besides its outputs, which it declares in its tree_flatten
    aux."""

    def tree_flatten(self):
        return [self.table], (self._factor,)

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.table = children[0]
        obj._factor, = aux
        return obj

    def __init__(self, growth, A, ns, factor=1.):
        super().__init__(growth, A, ns)

    def __post_init__(self, growth, A, ns, factor=1.):
        self._factor = float(factor)

    def scaled_table(self):
        return self._factor * self.table


class _FactorTracer(_SnapTracer):
    """A tracer reading its pt's table through the pt's method."""

    def __call__(self):
        self.power = self.alpha_0 * self.pt.scaled_table()[0] + self.alpha_1 * self.pt.scaled_table()[1] + self._shot
        return self.power


def test_snap_refuses_dependencies_of_different_instance_data():
    """Tracers whose pts differ in their tree_flatten aux (a factor the tracers read through a pt method) do not run as one snap group,
    which would read the first pt's factor for both: the graph gives the unsnapped value."""
    from desilike.context import override
    growth = _Growth(omega_m=Parameter('omega_m', value=0.3), z=Parameter('z', value=0.5))
    observables = []
    for tracer_idx, factor in enumerate([1., 2.]):
        suffix = f'{tracer_idx + 1:d}'
        pt = _FactorPT(growth=growth, A=Parameter(f'A{suffix}', value=1.), ns=Parameter(f'ns{suffix}', value=0.96), factor=factor)
        alphas = {f'alpha_{alpha_idx:d}': Parameter(f'alpha_{alpha_idx:d}{suffix}', value=0.5, prior=dict(dist='norm', loc=0., scale=2.))
                  for alpha_idx in range(2)}
        tracer = _FactorTracer(pt=pt, sn=Parameter(f'sn{suffix}', value=0.), shot=_TRACER_SHOTS[tracer_idx], **alphas)
        observables.append(_SnapObservable(theory=tracer, data=_TRACER_DATA[tracer_idx], covariance=np.eye(len(K)) * 0.1 ** 2))
    pipe = build(Posterior(SumLikelihood(observables)))
    assert not any(type(plan['members'][0]) is _FactorTracer for plan in pipe.root._likelihood._snap_plans)
    params = _tracer_params([0, 1]) | {'alpha_01': 0.4, 'alpha_11': 0.6, 'alpha_02': 0.3, 'alpha_12': 0.7}
    with override(pipe, snap=False):
        reference_value = jax.jit(pipe)(params)
    assert np.allclose(jax.jit(pipe)(params), reference_value, rtol=1e-12, atol=1e-10)


def _tilted_emulated_posterior(bounds_per_tracer):
    """A posterior of two tracers whose pts (tilts 0.5 and 0.7) on the same parameters (A, ns) are emulated over *bounds_per_tracer*, their
    emulators differing in their trained coefficients (their snap children); the solved alphas analytically marginalized."""
    from desilike.base import replace
    from desilike.emulators import Emulator, Space

    class _TiltPT(_SnapPT):
        """table = A * D^2 * [k^ns, k^(ns + tilt)]: two pts of different tilts, trained apart, differ in their emulators' coefficients."""

        def __init__(self, growth, A, ns, tilt=0.5):
            super().__init__(growth, A, ns)

        def __post_init__(self, growth, A, ns, tilt=0.5):
            self._tilt = float(tilt)

        def __call__(self):
            self.table = self.A * self.growth.growth_factor ** 2 * jnp.stack([K ** self.ns, K ** (self.ns + self._tilt)])
            return self.table

    growth = _Growth(omega_m=Parameter('omega_m', value=0.3), z=Parameter('z', value=0.5))
    A, ns = Parameter('A', value=1.), Parameter('ns', value=0.96)
    pts, observables = [], []
    for tracer_idx, tilt in enumerate([0.5, 0.7]):
        suffix = f'{tracer_idx + 1:d}'
        pt = _TiltPT(growth=growth, A=A, ns=ns, tilt=tilt)
        alphas = {f'alpha_{alpha_idx:d}': Parameter(f'alpha_{alpha_idx:d}{suffix}', value=0., derived='marg', prior=dict(dist='norm', loc=0., scale=2.))
                  for alpha_idx in range(2)}
        tracer = _SnapTracer(pt=pt, sn=Parameter(f'sn{suffix}', value=0.), shot=_TRACER_SHOTS[tracer_idx], **alphas)
        pts.append(pt)
        observables.append(_SnapObservable(theory=tracer, data=_TRACER_DATA[tracer_idx], covariance=np.eye(len(K)) * 0.1 ** 2))
    posterior = Posterior(SumLikelihood(observables))
    for pt, bounds in zip(pts, bounds_per_tracer):
        emulator = Emulator(pt, Space(bounds=bounds))
        emulator.train(budget=3)
        replace(posterior, pt, emulator.to_calculator())
    return build(posterior)


def test_snap_runs_calculators_deployed_from_emulators_of_one_class():
    """Two pts deployed from two emulators of their class, trained over one box: they run as one snap group (the coefficients set to each
    member's in one vmapped prediction), and so do their tracers, with the unsnapped graph's value, gradient and derived values (the
    emulators' constraints, written by the members)."""
    from desilike.context import override
    bounds = {'A': (0.8, 1.4), 'ns': (0.9, 1.)}
    pipe = _tilted_emulated_posterior([bounds, bounds])
    groups = sorted((type(plan['members'][0]).__name__, len(plan['members'])) for plan in pipe.root._likelihood._snap_plans)
    assert groups == [('Emulated_TiltPT', 2), ('_SnapTracer', 2)], groups
    emulator_plan = next(plan for plan in pipe.root._likelihood._snap_plans if type(plan['members'][0]).__name__ == 'Emulated_TiltPT')
    assert any(stacked is not None for stacked in emulator_plan['children_stacked']), 'the coefficients differ'
    assert emulator_plan['outputs'], 'the emulators write their constraints'
    params = {'A': 1.15, 'ns': 0.96}
    with override(pipe, snap=False):
        reference_value, reference_derived = jax.jit(lambda values: pipe(values, return_derived=True))(params)
        reference_gradient = jax.jit(jax.grad(pipe))(params)
    value, derived = jax.jit(lambda values: pipe(values, return_derived=True))(params)
    assert np.allclose(value, reference_value, rtol=1e-12, atol=1e-10)
    for name in reference_derived:
        assert np.allclose(derived[name], reference_derived[name], rtol=1e-10, atol=1e-12), name
    gradient = jax.jit(jax.grad(pipe))(params)
    for name in params:
        assert np.allclose(gradient[name], reference_gradient[name], rtol=1e-10, atol=1e-10), name


def test_snap_keeps_apart_emulators_differing_out_of_their_declared_leaves():
    """Two emulators of their class, trained over two boxes: their pts do not run as one snap group (the box, in their snap aux, differs),
    their tracers do, as they read the pts through their outputs only. The graph gives the unsnapped value."""
    from desilike.context import override
    pipe = _tilted_emulated_posterior([{'A': (0.8, 1.4), 'ns': (0.9, 1.)}, {'A': (0.7, 1.5), 'ns': (0.9, 1.)}])
    groups = sorted(type(plan['members'][0]).__name__ for plan in pipe.root._likelihood._snap_plans)
    assert groups == ['_SnapTracer'], groups
    params = {'A': 1.15, 'ns': 0.96}
    with override(pipe, snap=False):
        reference_value = jax.jit(pipe)(params)
    assert np.allclose(jax.jit(pipe)(params), reference_value, rtol=1e-12, atol=1e-10)


def test_marginalization_nonzero_prior_center():
    """Analytic marginalization with a non-zero prior center (mu != 0).

    When the Gaussian prior on an alpha param has loc=mu != 0, the linear solve RHS
    gains a P*mu term and the log-posterior at alpha=0 gains -1/2 mu^T P mu.

    For derived='best': logpdf_marg equals the full posterior (likelihood + prior) at alpha_opt.
    For derived='marg': logpdf_marg differs by a log-determinant term (the Gaussian integration
      volume), so we only verify that alpha_opt is pulled toward the prior center.
    """

    class PTTracer(GaussianLikelihood):
        def __init__(self, B_col, alpha, data, covariance):
            self.B_col = B_col
            self.alpha = alpha
            self.flatdata = jnp.asarray(data)
            self.precision = jnp.linalg.inv(jnp.asarray(covariance))

        def __call__(self):
            self.flattheory = self.alpha * self.B_col
            return super().__call__()

    rng = np.random.default_rng(99)
    sigma_d = 0.1
    mu_prior = 2.5   # non-zero prior center
    sigma_prior = 0.8

    B = jnp.array(rng.normal(0., 1., len(K)))
    data = jnp.array(rng.normal(1.5, sigma_d, len(K)))
    cov = np.eye(len(K)) * sigma_d ** 2

    # Reference: free param with the same prior — pipe_full evaluates (loglik + logprior) at alpha_opt.
    alpha_ref = Parameter('alpha', value=0., prior=dict(dist='norm', loc=mu_prior, scale=sigma_prior))
    lik_ref = PTTracer(B_col=B, alpha=alpha_ref, data=data, covariance=cov)
    pipe_full = build(Posterior(lik_ref))

    for derived_mode in ('best', 'marg'):
        alpha_val = Parameter('alpha', value=0., derived=derived_mode,
                              prior=dict(dist='norm', loc=mu_prior, scale=sigma_prior))
        lik = PTTracer(B_col=B, alpha=alpha_val, data=data, covariance=cov)
        pipe_marg = build(Posterior(lik))

        logpdf_marg = float(pipe_marg({}))
        alpha_opt = float(pipe_marg.params.select(derived=derived_mode)[0].value)

        # For 'best' mode: logpdf_marg == max_alpha [loglik + logprior] == full_posterior(alpha_opt).
        if derived_mode == 'best':
            logpdf_full_at_opt = float(pipe_full({'alpha': alpha_opt}))
            assert abs(logpdf_marg - logpdf_full_at_opt) < 1e-9, (
                f'[{derived_mode}] marg logpdf {logpdf_marg:.12f} != full@argmin {logpdf_full_at_opt:.12f}, '
                f'alpha_opt={alpha_opt:.6f}, diff={logpdf_marg - logpdf_full_at_opt:.3e}'
            )

        # The optimal alpha should be pulled toward the prior center (regardless of derived mode).
        # With a proper prior, the regularised MLE satisfies |alpha_opt - mu| < |alpha_mle - mu|.
        alpha_mle = float(jnp.dot(B, jnp.asarray(data)) / jnp.dot(B, B))
        assert abs(alpha_opt - mu_prior) <= abs(alpha_mle - mu_prior) + 1e-10, (
            f'[{derived_mode}] alpha_opt={alpha_opt:.4f} is not pulled toward prior center mu={mu_prior}'
        )


def test_marginalization_shaped_param():
    """Analytic marginalization with a non-scalar (shaped) solved parameter.

    A parameter alpha with shape=(2,) represents two bias coefficients.
    The theory is linear in alpha[0] and alpha[1] independently.

    For derived='best': logpdf_marg equals the pure log-likelihood at alpha_opt (no prior).
    For derived='marg': logpdf_marg includes a log-determinant volume term so does not match
      the raw likelihood; we verify instead that the gradient of the reference pipeline is ~0
      at alpha_opt (true minimum of the log-likelihood).

    Note: shape is inferred from value when not provided (value=np.zeros(2) gives shape=(2,)).
    """

    class PTTracer(GaussianLikelihood):
        def __init__(self, B_mat, alpha, data, covariance):
            self.B_mat = B_mat   # shape (n_data, 2)
            self.alpha = alpha   # shape (2,) — must use shape=(2,) in Parameter
            self.flatdata = jnp.asarray(data)
            self.precision = jnp.linalg.inv(jnp.asarray(covariance))

        def __call__(self):
            self.flattheory = self.B_mat @ self.alpha
            return super().__call__()

    rng = np.random.default_rng(77)
    sigma_d = 0.1
    B_mat = jnp.array(rng.normal(0., 1., (len(K), 2)))
    alpha_true = np.array([1.3, -0.7])
    data = jnp.array(B_mat @ alpha_true + rng.normal(0., sigma_d, len(K)))
    cov = np.eye(len(K)) * sigma_d ** 2

    # Reference pipeline: two free scalar params (no prior), used for logpdf and gradient checks.
    alpha_ref0 = Parameter('alpha0', value=0.)
    alpha_ref1 = Parameter('alpha1', value=0.)

    class PTTracerScalar(GaussianLikelihood):
        def __init__(self, B_mat, alpha0, alpha1, data, covariance):
            self.B_mat = B_mat
            self.alpha0 = alpha0
            self.alpha1 = alpha1
            self.flatdata = jnp.asarray(data)
            self.precision = jnp.linalg.inv(jnp.asarray(covariance))

        def __call__(self):
            self.flattheory = self.B_mat @ jnp.array([self.alpha0, self.alpha1])
            return super().__call__()

    lik_ref = PTTracerScalar(B_mat=B_mat, alpha0=alpha_ref0, alpha1=alpha_ref1,
                             data=data, covariance=cov)
    pipe_full = build(Posterior(lik_ref))

    for derived_mode in ('best', 'marg'):
        # shape is inferred from value (np.zeros(2) → shape=(2,)) when not explicit.
        alpha = Parameter('alpha', value=np.zeros(2), derived=derived_mode)

        lik = PTTracer(B_mat=B_mat, alpha=alpha, data=data, covariance=cov)
        pipe_marg = build(Posterior(lik))

        logpdf_marg = float(pipe_marg({}))
        alpha_opt = np.array(pipe_marg.params.select(derived=derived_mode)[0].value)

        # For 'best' mode: logpdf_marg == pure log-likelihood at alpha_opt (no prior, no logdet term).
        if derived_mode == 'best':
            logpdf_full_at_opt = float(pipe_full({'alpha0': float(alpha_opt[0]), 'alpha1': float(alpha_opt[1])}))
            assert abs(logpdf_marg - logpdf_full_at_opt) < 1e-8, (
                f'[{derived_mode}] marg logpdf {logpdf_marg:.12f} != full@argmin {logpdf_full_at_opt:.12f}, '
                f'alpha_opt={alpha_opt}, diff={logpdf_marg - logpdf_full_at_opt:.3e}'
            )

        # Gradient of the reference pipeline w.r.t. alpha at argmin should be ~0.
        grad_full = jax.grad(pipe_full)({'alpha0': float(alpha_opt[0]), 'alpha1': float(alpha_opt[1])})
        for gname in ('alpha0', 'alpha1'):
            assert abs(float(grad_full[gname])) < 1e-7, (
                f'[{derived_mode}] grad[{gname}] = {float(grad_full[gname]):.3e} at argmin; expected ~0'
            )


def test_sum_likelihood():
    """SumLikelihood: logpdf is the sum of components; Posterior marginalizes only components that depend on solved params."""

    K1 = jnp.linspace(0.01, 0.2, 20)
    K2 = jnp.linspace(0.1, 0.3, 15)
    rng = np.random.default_rng(42)
    data1 = jnp.array(rng.normal(1.0, 0.1, len(K1)))
    data2 = jnp.array(rng.normal(0.5, 0.2, len(K2)))
    sigma1, sigma2, sigma_alpha = 0.1, 0.2, 1.5

    class Theory1(GaussianLikelihood):
        def __init__(self, A, alpha, data, cov):
            self.A = A
            self.alpha = alpha
            self.flatdata = jnp.asarray(data)
            self.precision = jnp.linalg.inv(jnp.asarray(cov))

        def __call__(self):
            self.flattheory = (self.A + self.alpha) * K1
            return super().__call__()

    class Theory2(GaussianLikelihood):
        def __init__(self, B, data, cov):
            self.B = B
            self.flatdata = jnp.asarray(data)
            self.precision = jnp.linalg.inv(jnp.asarray(cov))

        def __call__(self):
            self.flattheory = self.B * K2
            return super().__call__()

    A = Parameter('A', value=1.0)
    B = Parameter('B', value=0.5)
    alpha = Parameter('alpha', value=0.0, derived='marg', prior=dict(dist='norm', loc=0., scale=sigma_alpha))

    lik1 = Theory1(A=A, alpha=alpha, data=data1, cov=np.eye(len(K1)) * sigma1 ** 2)
    lik2 = Theory2(B=B, data=data2, cov=np.eye(len(K2)) * sigma2 ** 2)
    pipe = build(Posterior(SumLikelihood(lik1, lik2), Prior()))

    A_val, B_val, alpha_val = 1.0, 0.5, 0.0
    params = {'A': A_val, 'B': B_val, 'alpha': alpha_val}
    got = float(pipe(params))

    K1_np, K2_np = np.array(K1), np.array(K2)
    r1 = np.array(data1) - A_val * K1_np
    P1 = np.eye(len(K1)) / sigma1 ** 2
    B_mat = K1_np[:, None]
    P_alpha = np.array([[1.0 / sigma_alpha ** 2]])
    F = B_mat.T @ P1 @ B_mat + P_alpha
    b_vec = B_mat.T @ (P1 @ r1)
    logL1_marg = float(-0.5 * r1 @ P1 @ r1 + 0.5 * float(b_vec @ np.linalg.solve(F, b_vec)) - 0.5 * np.log(float(F.flat[0])))
    r2 = np.array(data2) - B_val * K2_np
    logL2 = float(-0.5 * r2 @ np.eye(len(K2)) / sigma2 ** 2 @ r2)
    assert abs(got - (logL1_marg + logL2)) < 1e-6

    grad = jax.grad(pipe)(params)
    assert 'A' in grad and 'B' in grad
    assert abs(float(jax.jit(pipe)(params)) - got) < 1e-8


@pytest.mark.parametrize('n_non_gaussian', [1, 2, 3])
def test_marginalization_with_non_gaussian_components(n_non_gaussian):
    """A non-Gaussian arm must contribute itself, not the whole likelihood.

    Two conditions together, and only together: a solved parameter, which is what routes a fit
    through the analytic marginalisation of ``Posterior.__call__`` at all, and an arm that is not a ``GaussianLikelihood``.
    ``Posterior.__post_init__`` builds one pipe per non-Gaussian component as a view over the shared context,
    and a view spans that context in its RETURN VALUE too -- so without an explicit ``output`` each
    such pipe returned the whole likelihood and the total came out
    ``n_non_gaussian * logL + (the Gaussian parts, correctly)``.

    No test of Gaussian components alone can see it, which is how it survived: it was found on a
    real fit, where a full shape (six solved bias parameters) joined to CMB-SPA (three non-Gaussian
    arms -- plik-lite, ACT DR6, SPT-3G) made every posterior width sqrt(3) too small. Parametrized
    over the count because the error scales with it, so a single non-Gaussian arm would let a
    two-fold version through.
    """
    sigma_d, sigma_alpha, sigma_B = 0.1, 2.0, 1.5
    A_val, alpha_0 = 1.0, 0.0
    B_vals = [0.3 * (i + 1) for i in range(n_non_gaussian)]

    class _Quadratic(Likelihood):
        """Not a GaussianLikelihood: no flatdata and no precision, just a log-density in B."""

        def __init__(self, B, scale):
            self.B = B
            self._scale = float(scale)

        def __call__(self):
            self.logpdf = -0.5 * (self.B.value / self._scale) ** 2
            return self.logpdf

    def make(n):
        """A fresh tree per build: a build reconfigures the nodes it is given."""
        A = Parameter('A', value=A_val)
        alpha = Parameter('alpha', value=alpha_0, derived='marg',
                          prior=dict(dist='norm', loc=0., scale=sigma_alpha))
        arms = [_LinearTheory(A=A, alpha=alpha, data=DATA,
                              covariance=np.eye(len(K)) * sigma_d ** 2)]
        arms += [_Quadratic(B=Parameter(f'B{i}', value=B_vals[i]), scale=sigma_B)
                 for i in range(n)]
        likelihood = arms[0] if len(arms) == 1 else SumLikelihood(*arms)
        return build(Posterior(likelihood, Prior()))

    params = {'A': A_val, 'alpha': alpha_0}
    marginalised = float(make(0)(params))
    got = float(make(n_non_gaussian)({**params, **{f'B{i}': B_vals[i] for i in range(n_non_gaussian)}}))

    # Each non-Gaussian arm contributes its own log-density, once.
    expected = marginalised + sum(-0.5 * (B / sigma_B) ** 2 for B in B_vals)
    assert abs(got - expected) < 1e-6, (
        f'{n_non_gaussian} non-Gaussian component(s): got {got:.8f}, expected {expected:.8f}; '
        f'ratio to the marginalised Gaussian part alone {got / marginalised:.4f}')


@pytest.mark.parametrize('external', [False, True])
def test_marginalization_evaluates_the_shared_theory_once(external):
    """The cosmology is evaluated once in a marginalized posterior, however many components share it.

    One pass per component leaves it to XLA to merge the copies, which it does not for a loop or a
    foreign call: with a Boltzmann solver in JAX, ten passes took eight times as long as one.
    """
    ncalls = [0]

    class SharedTheory(Calculator):
        _is_external = external

        def __init__(self, omega):
            self.omega = omega
            self.double = Parameter('double', value=0., derived=True)

        def __call__(self):
            ncalls[0] += 1
            self.distance = (np if external else jnp).asarray(self.omega.value ** 0.55 * K)
            self.double.value = 2. * self.omega.value
            return self

        def tree_flatten(self):
            return [self.distance], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.distance = children[0]
            return obj

    class Linear(GaussianLikelihood):
        def __init__(self, theory, alpha=None):
            self.theory, self.alpha = theory, alpha
            self.flatdata = jnp.asarray(DATA)
            self.precision = jnp.eye(len(K)) / 0.1 ** 2
            if alpha is not None:
                self.amplitude = Parameter(f'amplitude_{alpha.name}', value=0., derived=True)

        def __call__(self):
            self.flattheory = self.theory.distance
            if self.alpha is not None:
                self.flattheory = self.flattheory + self.alpha.value * K ** 2
                self.amplitude.value = 3. * self.alpha.value + self.theory.distance[0]
            return super().__call__()

    class NonGaussian(Likelihood):
        def __init__(self, theory):
            self.theory = theory

        def __call__(self):
            self.logpdf = -jnp.sum(self.theory.distance ** 2) ** 2
            return self.logpdf

    theory = SharedTheory(Parameter('omega', value=0.3))
    alphas = [Parameter(f'alpha{i}', value=0., derived='marg', prior=dict(dist='norm', loc=0.1, scale=0.7)) for i in range(2)]
    pipe = build(Posterior(SumLikelihood([Linear(theory, alpha) for alpha in alphas] + [Linear(theory), NonGaussian(theory)]), Prior()))

    def logposterior(omega):
        return pipe({'omega': omega})

    if not external:  # whose calls are at execution, and cached
        ncalls[0] = 0
        jax.make_jaxpr(logposterior)(0.35)
        assert ncalls[0] == 1

    value, derived = jax.jit(lambda omega: pipe({'omega': omega}, return_derived=True))(0.35)
    distance = 0.35 ** 0.55 * np.asarray(K)
    residual = np.asarray(DATA) - distance
    expected = -np.sum(distance ** 2) ** 2 - 0.5 * residual @ residual / 0.1 ** 2
    design = np.asarray(K) ** 2
    fisher = design @ design / 0.1 ** 2 + 1. / 0.7 ** 2
    shift = design @ residual / 0.1 ** 2 + 0.1 / 0.7 ** 2
    expected += 2. * (-0.5 * residual @ residual / 0.1 ** 2 - 0.5 * (0.1 / 0.7) ** 2 + 0.5 * shift ** 2 / fisher - 0.5 * np.log(fisher))
    assert float(value) == pytest.approx(expected, rel=1e-10)
    # derived parameters: of the shared theory, the solved ones, and those which follow them
    if not external:  # whose derived parameters are not traced
        assert float(derived['double']) == pytest.approx(0.7)
    assert float(derived['alpha0']) == pytest.approx(shift / fisher)
    assert float(derived['amplitude_alpha0']) == pytest.approx(3. * shift / fisher + distance[0])

    step = 1e-5
    differences = (logposterior(0.35 + step) - logposterior(0.35 - step)) / (2. * step)
    assert float(jax.grad(logposterior)(0.35)) == pytest.approx(float(differences), rel=1e-3)


# ── derived params ────────────────────────────────────────────────────────────

def test_derived_param_export():
    """Derived params (param.derived is True) set by a node's __call__ are readable after eager and JIT pipeline calls."""
    K_loc = jnp.linspace(0.01, 0.3, 20)
    sigma = 0.1
    rng = np.random.default_rng(17)
    data = jnp.array(rng.normal(1.0, sigma, 20))

    class TheoryWithDerived(GaussianLikelihood):
        def __init__(self, A, ns, data, sigma=0.1):
            self.A = A
            self.ns = ns
            self._sigma = sigma
            self.flatdata = jnp.asarray(data)
            self.precision = jnp.eye(len(data)) / sigma ** 2
            self.chi2 = Parameter('chi2', value=0.0, derived=True)

        def __call__(self):
            self.flattheory = self.A * K_loc ** self.ns
            result = GaussianLikelihood.__call__(self)
            r = self.flatdata - self.flattheory
            self.chi2.value = jnp.sum(r ** 2) / self._sigma ** 2
            return result

    A = Parameter('A', value=1.0)
    ns = Parameter('ns', value=0.96)
    lik = TheoryWithDerived(A=A, ns=ns, data=data, sigma=sigma)
    pipe = build(lik)

    def expected_chi2(A_val, ns_val):
        r = np.array(data) - A_val * np.array(K_loc) ** ns_val
        return float(np.sum(r ** 2) / sigma ** 2)

    params1 = {'A': 1.2, 'ns': 0.95}
    params2 = {'A': 0.9, 'ns': 0.98}

    _, deriveds = pipe(params1, return_derived=True)
    assert abs(float(pipe.params['chi2'].value) - expected_chi2(1.2, 0.95)) < 1e-6
    assert abs(float(deriveds['chi2']) - expected_chi2(1.2, 0.95)) < 1e-6

    # jit: wrap in a lambda so that return_derived=True is a Python constant
    # (jit cannot trace through a Python bool kwarg directly).
    pipe_rd = lambda p: pipe(p, return_derived=True)
    _, deriveds = jax.jit(pipe_rd)(params2)
    for p in pipe._derived_params:
        p._value = np.asarray(deriveds[p.name])
    assert abs(float(pipe.params['chi2'].value) - expected_chi2(0.9, 0.98)) < 1e-6

    n = 4
    A_batch = jnp.linspace(0.8, 1.2, n)
    ns_batch = jnp.full(n, 0.96)
    expected_batch = jnp.array([expected_chi2(float(A_batch[i]), 0.96) for i in range(n)])
    _, deriveds = jax.jit(jax.vmap(pipe_rd))({'A': A_batch, 'ns': ns_batch})
    for p in pipe._derived_params:
        p._value = np.asarray(deriveds[p.name])
    assert jnp.allclose(pipe.params['chi2'].value, expected_batch, atol=1e-6)


def test_init_params_immediate():
    """Parameters declared in __init__ are available before build(), and the pipeline still works."""
    K_loc = jnp.linspace(0.01, 0.3, 20)
    data = jnp.array(np.random.default_rng(7).normal(0., 0.1, len(K_loc)))

    class QuickLikelihood(GaussianLikelihood):
        def __init__(self, A, ns, data, sigma=0.1):
            self.A = A
            self.ns = ns
            self.flatdata = jnp.asarray(data)
            self.precision = jnp.eye(len(data)) / sigma ** 2

        def __call__(self):
            self.flattheory = self.A * K_loc ** self.ns
            return super().__call__()

    A = Parameter('A', value=1.2, prior=dict(dist='norm', loc=1.0, scale=0.5))
    ns = Parameter('ns', value=0.95)
    lik = QuickLikelihood(A=A, ns=ns, data=data)

    assert lik.A is A
    assert lik.ns is ns

    pipe = build(lik)
    got = float(pipe({'A': 1.2, 'ns': 0.95}))
    r = np.array(data) - 1.2 * np.array(K_loc) ** 0.95
    assert abs(got - float(-0.5 * r @ r / 0.1 ** 2)) < 1e-6


# ── Calculator.clone() ────────────────────────────────────────────────────────

def test_clone_same_result():
    """copy() produces a second graph that returns the same value as the original.

    `copy`, not `clone`: a clone shares its dependencies, so building it reconfigures the
    original's nodes and the original's graph refuses to run as stale. Two live graphs over one
    tree is what `copy` is for.
    """
    _, _, _, _, _, spectrum, _ = _make_nodes()
    spec2 = copy(spectrum)
    pipe1 = build(spectrum)
    pipe2 = build(spec2)
    params = {'omega_m': 0.3, 'z': 0.5, 'A': 1.0, 'ns': 0.96}
    assert jnp.allclose(pipe1(params), pipe2(params), atol=1e-8)


def test_clone_shares_init_params():
    """clone() reuses the original's constructor-arg objects (shallow): params are shared.

    Independence is obtained by passing freshly constructed nodes via clone(**kwargs),
    not automatically — see test_clone_override_kwarg.
    """
    _, _, _, _, _, spectrum, likelihood = _make_nodes()
    spec2 = spectrum.clone()
    pipe1 = build(likelihood)
    pipe2 = build(spec2)
    for name in pipe2.params.names():
        assert pipe1.params[name] is pipe2.params[name], \
            f"param {name!r} should be shared between original and shallow clone"


def test_clone_mutation_independence():
    """Mutating a param value in the copy does not affect the original pipeline."""
    _, _, _A, _, _, spectrum, likelihood = _make_nodes()
    spec2 = copy(spectrum)
    pipe1 = build(likelihood)
    pipe2 = build(spec2)
    params = {'omega_m': 0.3, 'z': 0.5, 'A': 1.0, 'ns': 0.96}
    val1_before = float(pipe1(params))

    # Mutate the clone's A param (find it from pipe2.params)
    pipe2.params['A'].value = 3.0
    val1_after = float(pipe1(params))
    assert abs(val1_before - val1_after) < 1e-8, \
        "Mutating the clone's param changed the original pipeline"


def test_clone_override_kwarg():
    """clone(A=...) overrides the init argument and produces the expected result."""
    _, _, _, _, _, spectrum, _ = _make_nodes()
    new_A = Parameter('A', value=2.0)
    spec2 = spectrum.clone(A=new_A)
    pipe2 = build(spec2)
    params = {'omega_m': 0.3, 'z': 0.5, 'A': 2.0, 'ns': 0.96}
    D = 0.3 ** 0.55 / 1.5
    expected_pk = 2.0 * np.array(K) ** 0.96 * D ** 2
    assert jnp.allclose(pipe2(params), jnp.array(expected_pk), atol=1e-8)


def test_clone_with_external_dep():
    """clone() shares dependency objects (shallow), so two graphs cannot both be built on a
    clone and its original: the second build reconfigures the shared dependency and the first
    graph refuses to run. copy() is the way to keep two; a Parameter passed in through the
    constructor stays shared by it, and pipelines called with explicit params are unaffected
    by mutations to the shared defaults' stored values."""
    omega_m = Parameter('omega_m', value=0.3)
    z = Parameter('z', value=0.5)
    A = Parameter('A', value=1.0)
    ns = Parameter('ns', value=0.96)
    cosmo = Cosmology(omega_m=omega_m, z=z)
    spectrum = PowerSpectrum(cosmo=cosmo, A=A, ns=ns)

    shallow = spectrum.clone()
    assert shallow.cosmo is spectrum.cosmo
    stale = build(spectrum)
    build(shallow)
    with pytest.raises(RuntimeError, match='no longer valid'):
        stale({'omega_m': 0.28, 'z': 0.6, 'A': 1.1, 'ns': 0.97})

    spec2 = copy(spectrum)
    assert spec2.cosmo is not spectrum.cosmo
    pipe1 = build(spectrum)
    pipe2 = build(spec2)

    params = {'omega_m': 0.28, 'z': 0.6, 'A': 1.1, 'ns': 0.97}
    assert jnp.allclose(pipe1(params), pipe2(params), atol=1e-8)

    ref = jnp.array(pipe1(params))
    assert jnp.allclose(ref, pipe1(params), atol=1e-8)  # explicit-param call is reproducible

    # An eager call leaves the tree at the values it used, so those two calls left z, A and ns
    # at `params`'. Mutating the shared omega_m *after* them is therefore what a default-argument
    # call reads -- had it been mutated before, the explicit calls would have overwritten it.
    pipe2.params['omega_m'].value = 0.5
    D2 = 0.5 ** 0.55 / (1.0 + params['z'])
    expected_pk2 = params['A'] * np.array(K) ** params['ns'] * D2 ** 2
    assert jnp.allclose(pipe2(), jnp.array(expected_pk2), atol=1e-8)


def test_derived_expression_param():
    """Parameter(derived='a * b**2') evaluates and sets value via __call__."""
    omega_m = Parameter('omega_m', value=0.3)
    h = Parameter('h', value=0.67)

    # depends stores actual Parameter refs → __call__() reads their .value
    omega_cdm = Parameter('omega_cdm', derived='omega_m * h**2', depends={'omega_m': omega_m, 'h': h})
    assert omega_cdm._derived == 'omega_m * h**2'

    result = omega_cdm()
    assert abs(result - 0.3 * 0.67 ** 2) < 1e-12

    # updating a dep param propagates to the next __call__
    omega_m.value = 0.4
    result2 = omega_cdm()
    assert abs(result2 - 0.4 * 0.67 ** 2) < 1e-12
    assert abs(omega_cdm.value - 0.4 * 0.67 ** 2) < 1e-12

    # non-expression derived (e.g. derived=True) falls through to return value unchanged
    chi2 = Parameter('chi2', value=3.0, derived=True)
    assert chi2() == 3.0

    # dotted parameter name (e.g. namespace separator) must not be mis-parsed as attribute access
    lrg_b1 = Parameter('LRG_ell0.b1', value=1.5)
    lrg_b2 = Parameter('LRG_ell0.b2', value=1.5 * 0.9984876216336505,
                        derived='LRG_ell0.b1 * 0.9984876216336505',
                        depends={'LRG_ell0.b1': lrg_b1})
    assert abs(lrg_b2() - 1.5 * 0.9984876216336505) < 1e-12
    lrg_b1.value = 2.0
    assert abs(lrg_b2() - 2.0 * 0.9984876216336505) < 1e-12

    # list-form depends: keys are inferred from dep.name
    p_a = Parameter('a', value=3.0)
    p_b = Parameter('b', value=4.0, derived='a * 2', depends=[p_a])
    assert abs(p_b() - 6.0) < 1e-12
    p_a.value = 5.0
    assert abs(p_b() - 10.0) < 1e-12


def test_graph_derived_expression_param():
    """Derived-expression params work inside a Posterior pipeline, including dotted names.

    Regression tests:
    - AttributeError when _run_graph set value on a param whose _call_fn was not None.
    - NameError when a dotted param name (e.g. 'LRG_ell0.b1') appears in a derived expression.
    """
    SCALE = 0.9984876216336505
    sigma_lik = 0.5
    sigma_b2 = 0.1  # non-trivial Gaussian prior width on the derived b2

    class BiasTheory(GaussianLikelihood):
        def __init__(self, b1, b2, data, sigma):
            self.b1 = b1
            self.b2 = b2
            self.flatdata = jnp.asarray(data)
            self.precision = jnp.eye(2) / sigma ** 2

        def __call__(self):
            self.flattheory = jnp.array([self.b1, self.b2])
            return super().__call__()

    data_b = jnp.array([1.5, 1.5 * SCALE])

    # ── plain names ──────────────────────────────────────────────────────────
    b1 = Parameter('b1', value=1.5, prior={'dist': 'uniform', 'limits': [0., 3.]})
    b2 = Parameter('b2', value=1.5 * SCALE, derived=f'b1 * {SCALE!r}', depends=[b1],
                   prior={'dist': 'norm', 'loc': 1.5 * SCALE, 'scale': sigma_b2})
    pipe = build(Posterior(BiasTheory(b1, b2, data_b, sigma_lik), Prior(b1=b1, b2=b2)))

    # at default params: logL = 0, b2 prior at centre (zero-lag) = 0 → total = 0
    assert abs(float(pipe())) < 1e-8
    # shifting b1 recomputes b2 = b1*SCALE, which is penalised by the b2 prior
    assert float(pipe({'b1': 2.0})) < 0.

    # ── dotted names ('LRG_ell0.b1') ─────────────────────────────────────────
    lrg_b1 = Parameter('LRG_ell0.b1', value=1.5, prior={'dist': 'uniform', 'limits': [0., 3.]})
    lrg_b2 = Parameter('LRG_ell0.b2', value=1.5 * SCALE,
                        derived=f'LRG_ell0.b1 * {SCALE!r}', depends=[lrg_b1],
                        prior={'dist': 'norm', 'loc': 1.5 * SCALE, 'scale': sigma_b2})
    pipe_dot = build(Posterior(BiasTheory(lrg_b1, lrg_b2, data_b, sigma_lik),
                                 Prior(lrg_b1=lrg_b1, lrg_b2=lrg_b2)))

    assert abs(float(pipe_dot())) < 1e-8
    result_shifted = float(pipe_dot({'LRG_ell0.b1': 2.0}))
    assert result_shifted < 0.

    # gradient w.r.t. lrg_b1 must flow through both logL and the b2 prior chain;
    # evaluate off-centre (b1=1.8) so the gradient is non-zero
    grad = jax.grad(pipe_dot)({'LRG_ell0.b1': 1.8})
    assert jnp.isfinite(grad['LRG_ell0.b1']) and float(grad['LRG_ell0.b1']) != 0.


def test_derived_expression_depends_in_posterior_prior():
    """A calculator holding only a derived-expression parameter: get_params lists its depends (before it), and the Posterior includes
    their priors. Regression test: get_params collected the node's own Variables only, so the Posterior (whose prior is built from
    get_params) silently dropped the depends' priors, while the compiled graph still took them as inputs."""
    class Half(GaussianLikelihood):
        def __init__(self, bias):
            self.bias = bias
            self.flatdata = jnp.asarray([1.])
            self.precision = jnp.eye(1)

        def __call__(self):
            self.flattheory = jnp.array([self.bias.value])
            return super().__call__()

    anchor = Parameter('A_planck', value=1., prior={'dist': 'norm', 'loc': 1., 'scale': 0.0025})
    transfer = Parameter('a_act_planck_cal', value=1., prior={'dist': 'norm', 'loc': 1., 'scale': 0.002})
    from desilike.base import get_params

    product = Parameter('A_act', value=1., derived='A_planck * a_act_planck_cal', depends=[anchor, transfer])
    likelihood = Half(product)
    assert get_params(likelihood).names() == ['A_planck', 'a_act_planck_cal', 'A_act']
    posterior = build(Posterior(likelihood))
    reference = float(posterior())
    for name, scale, other in [('A_planck', 0.0025, 'a_act_planck_cal'), ('a_act_planck_cal', 0.002, 'A_planck')]:
        value = 1. + scale
        expected = -0.5 * (value - 1.)**2 - 0.5  # the likelihood, and the depend's prior one sigma away
        assert np.allclose(float(posterior({name: value, other: 1.})) - reference, expected, rtol=1e-10, atol=0.)


def test_graph_derived_expression_param_other_node():
    """A derived expression depending on a parameter of another node follows its current value.

    Regression test: depends were followed within a node only, so a node evaluated before the one
    owning the depend read its stale value (baked in as a constant under jit), and was not rerun
    when only the depend changed.
    """
    class Half(GaussianLikelihood):
        def __init__(self, bias, data):
            self.bias = bias
            self.flatdata = jnp.asarray(data)
            self.precision = jnp.eye(1)

        def __call__(self):
            self.flattheory = jnp.array([self.bias])
            return super().__call__()

    bias1 = Parameter('h1.bias', value=0.)
    bias0 = Parameter('h0.bias', value=0., derived='-value1', depends={'value1': bias1})
    data0, data1 = 0.3, 0.1
    # the node of h0 first, evaluated before the node owning h1.bias
    pipe = build(SumLikelihood([Half(bias0, [data0]), Half(bias1, [data1])]))
    expected = lambda value: -0.5 * ((-value - data0)**2 + (value - data1)**2)
    for value in [0.5, -0.2, -0.2, 0.7]:
        assert np.allclose(float(pipe({'h1.bias': value})), expected(value))
    jitted = jax.jit(pipe)
    for value in [0.5, -0.2, 0.7]:
        assert np.allclose(float(jitted({'h1.bias': value})), expected(value))
    values = jnp.array([0.5, -0.2, 0.7])
    assert np.allclose(np.asarray(jax.vmap(pipe)({'h1.bias': values})), expected(np.asarray(values)))


def test_eager_after_trace_no_stale_state():
    """Eager calls after jax.grad must not see stale trace-escaped state.

    Regression test for the shallow-copy save/restore bug: in-place mutations of
    nested mutable objects (e.g. a cache dict updated inside __call__) are not
    undone by dict(n.__dict__). Without last_params invalidation the next eager
    call with unchanged params skips re-running nodes and exposes stale Tracers.
    """
    # External node with a nested mutable cache dict — simulates cosmoprimo
    # _cosmo/_results that get modified in-place by downstream JAX __call__.
    class CachingCosmology(Calculator):
        _is_external = True

        def __init__(self, omega_m):
            self.omega_m = omega_m
            self._cache = {}  # mutable nested object — not captured by shallow copy

        def __call__(self):
            self._cache['growth'] = np.array(float(self.omega_m) ** 0.55)
            self.growth_factor = self._cache['growth']
            return self

        def tree_flatten(self):
            return [self.growth_factor], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.growth_factor = children[0]
            return obj

    # JAX node that reads from the cosmo node and stores a result in its own
    # mutable dict — simulating a theory calculator with an internal cache.
    class TheoryWithCache(Calculator):
        def __init__(self, cosmo, scale):
            self.cosmo = cosmo
            self.scale = scale
            self._theory_cache = {}

        def __call__(self):
            gf = self.cosmo.growth_factor
            pk = self.scale * gf ** 2
            self._theory_cache['pk'] = pk  # mutates nested mutable in-place
            self.pk = pk
            return self.pk

        def tree_flatten(self):
            return [self.pk], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.pk = children[0]
            return obj

    omega_m = Parameter('omega_m', value=0.3, prior={'dist': 'uniform', 'limits': [0.1, 0.9]})
    scale = Parameter('scale', value=2.0, prior={'dist': 'uniform', 'limits': [0.5, 5.0]})
    cosmo = CachingCosmology(omega_m=omega_m)
    theory = TheoryWithCache(cosmo=cosmo, scale=scale)

    pipe = build(theory)

    params_P1 = {'omega_m': 0.3, 'scale': 2.0}
    params_P2 = {'omega_m': 0.3, 'scale': 3.0}

    # First eager call establishes baseline
    result_P1 = float(pipe(**params_P1))
    expected_P1 = 2.0 * (0.3 ** 0.55) ** 2
    assert abs(result_P1 - expected_P1) < 1e-8

    # Differentiate w.r.t. scale (JAX param — triggers jax.jvp trace through theory,
    # causing its _theory_cache dict to be mutated with a Tracer during the trace)
    jax.grad(pipe)(params_P1)

    # Eager call with P2 (scale changed) — must compute fresh, not serve stale P1
    result_P2 = float(pipe(**params_P2))
    expected_P2 = 3.0 * (0.3 ** 0.55) ** 2
    assert abs(result_P2 - expected_P2) < 1e-8

    # Eager call back to P1 — must also be correct
    result_P1_again = float(pipe(**params_P1))
    assert abs(result_P1_again - expected_P1) < 1e-8

    # _theory_cache['pk'] must be a plain concrete value, not a stale Tracer
    assert not isinstance(theory._theory_cache.get('pk'), jax.core.Tracer)


@pytest.mark.parametrize('backend', ['jax', 'mpi', 'mpi_and_jax'])
def test_pmap_generic(backend):
    """pmap(fn) batches an arbitrary function over pytree args/outputs like jax.vmap."""
    # scalar-leaf input, pytree (dict) output
    fn = lambda x: {'sq': x ** 2, 'neg': -x}
    x = jnp.linspace(0., 1., 13)            # odd size -> exercises device padding
    out = pmap(fn, backend=backend)(x)
    ref = jax.vmap(fn)(x)
    assert set(out) == set(ref)
    for key in ref:
        assert out[key].shape == ref[key].shape
        assert np.allclose(out[key], ref[key])

    # multiple positional args
    g = lambda a, b: a * b + 1.
    a, b = jnp.arange(7.), jnp.arange(7.) * 2.
    assert np.allclose(pmap(g, backend=backend)(a, b), jax.vmap(g)(a, b))

    # vector-leaf input, scalar output; and tuple output
    h = lambda v: (jnp.sum(v ** 2), v[0] - v[1])
    vb = jnp.arange(12.).reshape(6, 2)
    o0, o1 = pmap(h, backend=backend)(vb)
    r0, r1 = jax.vmap(h)(vb)
    assert np.allclose(o0, r0) and np.allclose(o1, r1)
    assert o0.shape == (6,) and o1.shape == (6,)

    # nested pytree input (dict of arrays)
    k = lambda d: d['a'] + 2. * d['b']
    d = {'a': jnp.arange(5.), 'b': jnp.arange(5.) + 10.}
    assert np.allclose(pmap(k, backend=backend)(d), jax.vmap(k)(d))


def test_pmap_mismatched_batch_raises():
    """pmap requires all batched leaves to share the leading axis size."""
    fn = lambda a, b: a + b
    with pytest.raises(ValueError):
        pmap(fn)(jnp.arange(4.), jnp.arange(5.))


def test_pmap_compiled_graph(pipeline):
    """pmap over a compiled pipeline matches jax.vmap of the same graph."""
    n = 9
    batch = {'omega_m': jnp.linspace(0.25, 0.35, n), 'z': jnp.full(n, 0.5),
             'A': jnp.ones(n), 'ns': jnp.full(n, 0.96)}
    out = pmap(pipeline, backend='mpi_and_jax')(batch)
    ref = jax.vmap(pipeline)(batch)
    assert out.shape == (n,)
    assert np.allclose(out, ref)


def test_build_graph_auto_share_params():
    """_trace_graph unifies same-named Parameters that are distinct objects across nodes.

    Two calculators constructed independently with a Parameter('omega_m', ...) should be
    compiled together without requiring an explicit share_params() call.
    """
    from desilike.graph import _trace_graph, build

    omega_m_1 = Parameter('omega_m', value=0.3)
    z_1 = Parameter('z', value=0.5)
    omega_m_2 = Parameter('omega_m', value=0.3)  # distinct object, same name
    z_2 = Parameter('z', value=0.5)              # distinct object, same name
    A = Parameter('A', value=1.0)
    ns = Parameter('ns', value=0.96)

    cosmo1 = Cosmology(omega_m=omega_m_1, z=z_1)
    cosmo2 = Cosmology(omega_m=omega_m_2, z=z_2)
    spec1 = PowerSpectrum(cosmo=cosmo1, A=A, ns=ns)
    spec2 = PowerSpectrum(cosmo=cosmo2, A=A, ns=ns)

    class SumSpectrum(Calculator):
        def __init__(self, s1, s2):
            self.s1 = s1
            self.s2 = s2
        def __call__(self):
            self.pk = self.s1.pk + self.s2.pk
            return self.pk
        def tree_flatten(self):
            return [self.pk], None
        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.pk = children[0]
            return obj

    root = SumSpectrum(spec1, spec2)

    # _trace_graph should auto-share omega_m_1/omega_m_2 and z_1/z_2, not raise
    ctx = _trace_graph(root)

    # build should succeed and produce a graph with only 4 unique params
    pipe = build(root)
    assert set(pipe.params.names()) == {'omega_m', 'z', 'A', 'ns'}
    assert len(pipe.params) == 4

    # Both branches should see the same canonical omega_m after sharing
    params = {'omega_m': 0.3, 'z': 0.5, 'A': 1.0, 'ns': 0.96}
    result = pipe(params)
    D = 0.3 ** 0.55 / 1.5
    expected = 2.0 * np.array(K) ** 0.96 * D ** 2
    assert jnp.allclose(result, jnp.array(expected), atol=1e-8)


# ── differentiate / jacfwd / hessian ──────────────────────────────────────────

DIFF_PARAMS0 = {'omega_m': 0.3, 'z': 0.5, 'A': 1.0, 'ns': 0.96}
DIFF_NAMES = ['omega_m', 'z', 'A', 'ns']  # omega_m, z are FD (feed external Cosmology); A, ns are JAX


def _analytic_logL_dict(params):
    """jax-differentiable analytic reference of the toy pipeline's logL."""
    growth_factor = params['omega_m'] ** 0.55 / (1.0 + params['z'])
    theory = params['A'] * K ** params['ns'] * growth_factor ** 2
    return -0.5 * jnp.sum(((theory - DATA) / 0.1) ** 2)


def test_differentiate_jacobian_tree(pipeline):
    """differentiate(graph, 1, params=...) returns {name: d/dname} like jax.jacfwd on a dict input."""
    p0 = {name: jnp.asarray(value) for name, value in DIFF_PARAMS0.items()}
    ref = jax.jacfwd(_analytic_logL_dict)(p0)
    jac = jacfwd(pipeline, params=DIFF_NAMES)(DIFF_PARAMS0)
    assert set(jac) == set(DIFF_NAMES)
    for name in DIFF_NAMES:
        got, want = float(jac[name]), float(ref[name])
        assert abs(got - want) < 1e-3 * max(1.0, abs(want)), f"J[{name}]: got {got:.6f}, want {want:.6f}"
    # consistency with the legacy single-partial dict form
    for name in DIFF_NAMES:
        single = differentiate(pipeline, {name: 1})(DIFF_PARAMS0)
        assert abs(float(jac[name]) - float(single)) < 1e-8


def test_differentiate_hessian_tree(pipeline):
    """hessian(graph, params=...) returns the nested dict {n1: {n2: d²/dn1 dn2}} like jax.hessian on a dict input."""
    p0 = {name: jnp.asarray(value) for name, value in DIFF_PARAMS0.items()}
    ref = jax.hessian(_analytic_logL_dict)(p0)
    hess = hessian(pipeline, params=DIFF_NAMES, fd=dict(eps=1e-3))(DIFF_PARAMS0)
    for name_1 in DIFF_NAMES:
        for name_2 in DIFF_NAMES:
            got, want = float(hess[name_1][name_2]), float(ref[name_1][name_2])
            assert abs(got - want) < 1e-3 * max(1.0, abs(want)), f"H[{name_1},{name_2}]: got {got:.6f}, want {want:.6f}"
    # symmetric entries are computed once (FD-involved pairs are aliased; JAX-JAX pairs agree to float precision)
    for name_1 in DIFF_NAMES:
        for name_2 in DIFF_NAMES:
            assert abs(float(hess[name_1][name_2]) - float(hess[name_2][name_1])) < 1e-8
    # scalar FD diagonal uses the same direct order-2 stencil as the legacy dict form
    single = differentiate(pipeline, {'omega_m': 2}, fd=dict(eps=1e-3))(DIFF_PARAMS0)
    assert abs(float(hess['omega_m']['omega_m']) - float(single)) < 1e-8


def test_differentiate_sequence(pipeline):
    """A sequence of multi-index dicts yields a tuple of partials matching individual calls."""
    orders = [{'A': 1}, {'omega_m': 1, 'A': 1}, {'omega_m': 2}, {'A': 1}, {}]
    batch = differentiate(pipeline, orders)(DIFF_PARAMS0)
    assert isinstance(batch, tuple) and len(batch) == len(orders)
    for order_dict, entry in zip(orders[:-1], batch[:-1]):
        single = differentiate(pipeline, order_dict)(DIFF_PARAMS0)
        assert abs(float(entry) - float(single)) < 1e-8
    # empty multi-index is the plain value
    assert abs(float(batch[-1]) - float(pipeline(DIFF_PARAMS0))) < 1e-8
    # duplicated multi-indices are computed once and aliased
    assert batch[0] is batch[3]


def test_differentiate_hessian_array_param():
    """Full cross-element Hessian blocks for an array-valued FD parameter, mixed with a JAX parameter."""

    class ExtCubic(Calculator):
        """Non-JAX: val = x[0]² · x[1]."""
        _is_external = True

        def __init__(self, x):
            self.x = x

        def __call__(self):
            x = np.asarray(self.x)
            self.val = np.array(x[0] ** 2 * x[1])
            return self.val

        def tree_flatten(self):
            return [self.val], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.val = children[0]
            return obj

    class JaxScale(Calculator):
        """JAX-native: val = a · ext.val."""

        def __init__(self, ext, a):
            self.ext = ext
            self.a = a

        def __call__(self):
            self.val = self.a * self.ext.val
            return self.val

        def tree_flatten(self):
            return [self.val], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.val = children[0]
            return obj

    x = Parameter('x', value=np.array([1.5, 2.5]))
    a = Parameter('a', value=2.0)
    pipe = build(JaxScale(ExtCubic(x), a))
    x0, x1, a0 = 1.5, 2.5, 2.0  # f(a, x) = a x0² x1

    jac = jacfwd(pipe, params=['a', 'x'], fd=dict(eps=1e-4))()
    assert abs(float(jac['a']) - x0 ** 2 * x1) < 1e-6
    assert np.allclose(np.asarray(jac['x']), a0 * np.array([2 * x0 * x1, x0 ** 2]), atol=1e-6)

    hess = hessian(pipe, params=['a', 'x'], fd=dict(eps=1e-4))()
    assert np.asarray(hess['x']['x']).shape == (2, 2)
    expected_xx = a0 * np.array([[2 * x1, 2 * x0], [2 * x0, 0.0]])
    assert np.allclose(np.asarray(hess['x']['x']), expected_xx, atol=1e-4), f"H[x,x] = {np.asarray(hess['x']['x'])}"
    expected_ax = np.array([2 * x0 * x1, x0 ** 2])
    assert np.allclose(np.asarray(hess['a']['x']), expected_ax, atol=1e-4)
    assert np.allclose(np.asarray(hess['x']['a']), expected_ax, atol=1e-4)
    assert abs(float(hess['a']['a'])) < 1e-6


def test_differentiate_tree_return_derived():
    """return_derived=True on the jacobian/hessian forms carries the same nested structure per derived param."""
    K_loc = jnp.linspace(0.01, 0.3, 20)
    sigma = 0.1
    data = jnp.array(np.random.default_rng(17).normal(1.0, sigma, 20))

    class TheoryWithDerived(GaussianLikelihood):
        def __init__(self, A, ns, data, sigma=0.1):
            self.A = A
            self.ns = ns
            self._sigma = sigma
            self.flatdata = jnp.asarray(data)
            self.precision = jnp.eye(len(data)) / sigma ** 2
            self.chi2 = Parameter('chi2', value=0.0, derived=True)

        def __call__(self):
            self.flattheory = self.A * K_loc ** self.ns
            result = GaussianLikelihood.__call__(self)
            residual = self.flatdata - self.flattheory
            self.chi2.value = jnp.sum(residual ** 2) / self._sigma ** 2
            return result

    pipe = build(TheoryWithDerived(A=Parameter('A', value=1.0), ns=Parameter('ns', value=0.96), data=data, sigma=sigma))

    def chi2_fn(params):
        residual = data - params['A'] * K_loc ** params['ns']
        return jnp.sum(residual ** 2) / sigma ** 2

    p0 = {'A': jnp.asarray(1.0), 'ns': jnp.asarray(0.96)}
    d_val, d_derived = hessian(pipe, params=['A', 'ns'])(return_derived=True)
    ref = jax.hessian(chi2_fn)(p0)
    for name_1 in ('A', 'ns'):
        for name_2 in ('A', 'ns'):
            assert abs(float(d_derived['chi2'][name_1][name_2]) - float(ref[name_1][name_2])) < 1e-6
            assert np.isfinite(float(d_val[name_1][name_2]))


def test_differentiate_bad_arguments(pipeline):
    with pytest.raises(ValueError):
        differentiate(pipeline, 3, params=['A'])
    with pytest.raises(ValueError):
        differentiate(pipeline, {'A': 1}, params=['A'])
    with pytest.raises(ValueError):
        differentiate(pipeline, 1, params=['A', 'A'])
    with pytest.raises(ValueError):
        differentiate(pipeline, 1, params=['not_a_param'])
    with pytest.raises(TypeError):
        differentiate(pipeline, 'A')
    # toy Parameters carry no prior, hence are fixed: the params=None default has nothing to select
    with pytest.raises(ValueError):
        differentiate(pipeline, 1)


if __name__ == '__main__':
    _, _, _, _, _, _, likelihood = _make_nodes()
    pipe = build(likelihood)
    params = {'omega_m': 0.3, 'z': 0.5, 'A': 1.0, 'ns': 0.96}
    print('logL =', float(pipe(params)))
    print('grad =', jax.grad(pipe)(params))
    batch = {'omega_m': jnp.linspace(0.25, 0.35, 4), 'z': jnp.full(4, 0.5), 'A': jnp.ones(4), 'ns': jnp.full(4, 0.96)}
    print('vmap logL =', jax.vmap(pipe)(batch))


# ── build: the main entry point ──────────────────────────────────────────────

def test_build_returns_a_compiled_graph():
    graph = build(_make_nodes()[-1])
    assert isinstance(graph, CompiledGraph)
    assert 'omega_m' in [param.name for param in graph.params]


def test_the_derivative_helpers_accept_an_uncompiled_calculator():
    """`jacfwd`/`hessian` route through `differentiate`, so one coercion serves all three."""
    from_calculator = jacfwd(_make_nodes()[-1], params=['A'])()['A']
    from_graph = jacfwd(build(_make_nodes()[-1]), params=['A'])()['A']
    assert np.allclose(np.asarray(from_calculator), np.asarray(from_graph), rtol=1e-12)


def test_fd_spec_is_accepted_as_a_dict(pipeline):
    """`fd=dict(eps=...)` is the same spelling as `Parameter(fd=...)`; the flat `fd_eps=` is the
    older one and wins where both are given."""
    spelled_as_dict = hessian(pipeline, params=DIFF_NAMES, fd=dict(eps=1e-3))(DIFF_PARAMS0)
    spelled_flat = hessian(pipeline, params=DIFF_NAMES, fd_eps=1e-3)(DIFF_PARAMS0)
    for name in DIFF_NAMES:
        assert abs(float(spelled_as_dict[name][name]) - float(spelled_flat[name][name])) < 1e-8


def test_an_unknown_fd_field_raises_rather_than_being_dropped(pipeline):
    with pytest.raises(ValueError, match='unknown fd field'):
        jacfwd(pipeline, params=['A'], fd=dict(epsilon=1e-3))


def test_per_parameter_steps_go_through_the_flat_kwarg(pipeline):
    """`fd=` is a single spec; per-parameter values are what `fd_eps=` already took."""
    per_param = jacfwd(pipeline, params=DIFF_NAMES,
                       fd_eps={'omega_m': 1e-3, 'z': 1e-3})(DIFF_PARAMS0)
    broadcast = jacfwd(pipeline, params=DIFF_NAMES, fd=dict(eps=1e-3))(DIFF_PARAMS0)
    assert abs(float(per_param['omega_m']) - float(broadcast['omega_m'])) < 1e-8


@pytest.mark.parametrize('kind', ['plain', 'custom', 'reparametrized'])
def test_jit_then_eager_does_not_leak_tracers(kind):
    """A jitted call must not leave a Tracer where the next EAGER call can read it.

    This is the shape of a bug that recurred three times and was never covered: a profiler
    maximises the posterior under `jax.jit`, then calls it EAGERLY with `return_derived=True` to
    fill in the derived parameters (`BaseProfiler.maximize`, in `profilers/base.py`). If anything the traced
    call touched retains a Tracer -- a shared `Parameter._value`, a nested graph's memo, a node
    attribute -- the eager call picks it up and raises `UnexpectedTracerError`, from wherever the
    stale value is first USED rather than from where it came.

    A Calculator prior is included because it makes `Posterior.__call__` re-enter a NESTED
    CompiledGraph inside the trace, and the reparametrized variant because its `reparam_vals`
    then flow onward into the likelihood's parameters.
    """
    A = Parameter('A', value=1.0, prior=dict(dist='norm', loc=1.0, scale=0.5))
    ns = Parameter('ns', value=0.96, prior=dict(dist='norm', loc=0.96, scale=0.05))
    omega_m = Parameter('omega_m', value=0.3)
    z = Parameter('z', value=0.5)
    likelihood = GaussianChi2(spectrum=PowerSpectrum(cosmo=Cosmology(omega_m=omega_m, z=z),
                                                     A=A, ns=ns), data=DATA)

    if kind == 'plain':
        posterior = Posterior(likelihood)
    elif kind == 'custom':

        class CustomPrior(Prior):

            def __call__(self):
                logpdf = super().__call__()
                self.logpdf = jnp.where(self.params['A'].value + self.params['ns'].value < 2.,
                                        logpdf, -jnp.inf)
                return self.logpdf

        posterior = Posterior(likelihood, CustomPrior(A=A, ns=ns))
    else:

        class CustomPrior(Prior):

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.params['omega_m'].update(derived=True)

            def __call__(self):
                self.logpdf = super().__call__()
                self.params['omega_m'].value = self.params['A'].value
                return self.logpdf

        posterior = Posterior(likelihood, CustomPrior(A=A, ns=ns, omega_m=omega_m))

    pipe = build(posterior)
    point = {name: value for name, value in [('omega_m', 0.3), ('z', 0.5), ('A', 1.0), ('ns', 0.96)]
             if name in pipe.params}
    jitted = float(jax.jit(lambda params: pipe(params))(point))
    # the eager call is the one that used to raise
    eager, _derived = pipe(point, return_derived=True)
    assert np.isfinite(jitted) and np.isfinite(float(eager))
    assert abs(float(eager) - jitted) < 1e-8
    # and again, to catch state that only goes wrong on a second pass
    assert abs(float(pipe(point)) - jitted) < 1e-8


def test_disagreeing_duplicate_params_raise():
    """Same-named Variables are unified when they agree, and refused when they do not.

    Two calculators built independently and combined routinely declare the same parameter -- two
    cosmologies in one likelihood, each with its own `h` -- and unifying those is what makes one
    sampled value feed both.  Merging duplicates that *differ* would instead drop one prior in
    favour of the other, chosen by traversal order.
    """
    from desilike.base import Calculator, build
    from desilike.parameter import Parameter

    class Leaf(Calculator):

        def __init__(self, omega_m=None):
            self.omega_m = omega_m

        def __call__(self):
            self.value = self.omega_m * 1.
            return self.value

        def tree_flatten(self):
            return {'value': self.value}, None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.value = children['value']
            return obj

    class Pair(Calculator):

        def __init__(self, first=None, second=None):
            self.first, self.second = first, second

        def __call__(self):
            self.total = self.first.value + self.second.value
            return self.total

        def tree_flatten(self):
            return {'total': self.total}, None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.total = children['total']
            return obj

    # Agreeing duplicates: unified, as before.
    agreeing = Pair(first=Leaf(omega_m=Parameter('omega_m', value=0.3, prior={'limits': [0.1, 0.5]})),
                    second=Leaf(omega_m=Parameter('omega_m', value=0.3, prior={'limits': [0.1, 0.5]})))
    graph = build(agreeing)
    assert graph.params.names() == ['omega_m']

    # Disagreeing duplicates: refused, naming the parameter.
    disagreeing = Pair(first=Leaf(omega_m=Parameter('omega_m', value=0.3, prior={'limits': [0.1, 0.5]})),
                       second=Leaf(omega_m=Parameter('omega_m', value=0.3, prior={'limits': [0.2, 0.4]})))
    with pytest.raises(ValueError, match='omega_m'):
        build(disagreeing)

    # The value is not part of the agreement: it is what a sample sets, not what the Variable
    # declares, and two trees that met at different points still declare the same parameter.
    limits = {'limits': [0.1, 0.5]}
    moved = Pair(first=Leaf(omega_m=Parameter('omega_m', value=0.3, prior=limits)),
                 second=Leaf(omega_m=Parameter('omega_m', value=0.31, prior=limits)))
    assert build(moved).params.names() == ['omega_m']


def test_copy_copies_arguments_before_the_calculator_that_receives_them():
    """A constructor may reconfigure the calculators it is handed -- `self.template.update(k=...)`
    is how every theory sizes its template -- so a copy must hand it copies, not originals.

    Copying in reversed traversal order handed it the originals whenever a node was reachable by
    two paths (a template through the theory's own arguments and through its `pt`). The original
    template's `__init__` then re-ran under the graph built on it: it created a fresh cosmology,
    the graph kept evaluating the old one, and the template read the new, empty one -- a
    `KeyError` two steps later, at the first point the cache did not cover.
    """
    from desilike.base import Calculator, copy
    from desilike.parameter import Parameter

    class Template(Calculator):

        def __init__(self, k=1., amplitude=None):
            # created afresh at every __init__, the way a template creates its cosmology
            self.amplitude = amplitude or Parameter('amplitude', value=1.)
            self.k = k

    class PT(Calculator):

        def __init__(self, template=None):
            self.template = template
            self.template.update(k=2.)     # a theory sizes the template it is handed

    class Theory(Calculator):

        def __init__(self, template=None):
            self.pt = PT(template=template)

    template = Template()
    theory = Theory(template=template)
    amplitude = template.amplitude
    twin = copy(theory)
    assert template.amplitude is amplitude, 'copy() reconfigured the original template'
    assert twin.pt.template is not template and twin.pt.template.k == 2.


def test_a_build_runs_no_constructor_and_keeps_its_parameters():
    """A build takes the tree as it stands: no constructor runs, so the parameters a build reads are the objects held before it,
    with the settings made on them, and what was set on a node by hand stays. What a `__post_init__` registers on another node
    is per build: the node it registers on starts again from its own declaration in its `__post_init__`, which runs first (as
    `PrimordialCosmology` does with requirements), so two builds configure the tree identically instead of accumulating."""
    from desilike.base import Calculator, build, copy, get_params
    from desilike.parameter import Parameter

    class Cosmo(Calculator):

        def __init__(self, requirements=()):
            self.h = Parameter('h', value=0.7)
            self._declared_requirements = list(requirements)

        def __post_init__(self, requirements=()):
            self.requirements = list(self._declared_requirements)

        def __call__(self):
            self.value = self.h * 1.
            return self.value

        def tree_flatten(self):
            return {'value': self.value}, None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.value = children['value']
            return obj

    class Template(Calculator):

        def __init__(self, cosmo=None):
            self.cosmo = cosmo or Cosmo()

        def __post_init__(self, cosmo=None):
            self.cosmo.requirements.append('pk')      # registered at every build

        def __call__(self):
            self.value = self.cosmo.value
            return self.value

        def tree_flatten(self):
            return {'value': self.value}, None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.value = children['value']
            return obj

    cosmo = Cosmo(requirements=['age'])
    cosmo.note = 'by hand'
    template = Template(cosmo=cosmo)
    h = get_params(template)['h']
    h.update(prior={'limits': [0.6, 0.8]})
    for _ in range(2):
        graph = build(template)
        # the constructor's own requirement, plus exactly one registration from this build
        assert cosmo.requirements == ['age', 'pk']
        assert graph.params['h'] is h and graph.params['h'].prior.limits == (0.6, 0.8)
        assert template.cosmo is cosmo and cosmo.note == 'by hand'
    # copy() binds to a clone of the original's `h`: same prior, distinct object
    h_copy = get_params(copy(template))['h']
    assert h_copy is not h and h_copy.prior.limits == (0.6, 0.8)


@pytest.mark.parametrize('update_theory', [False, True])
def test_a_posterior_build_keeps_parameters_customised_after_an_update(update_theory):
    """After an ``update()`` of a theory under a built Posterior, the parameters it re-creates and the ones it creates anew are the
    ones to customise; the next build keeps those settings, also when the observable updates its theory in its ``__init__``, as
    desilike observables do. The build used to bind to the Posterior's list of its likelihood's parameters as of its last build,
    which handed the updated theory its old ``b`` back and left its new ``extra`` at its class defaults."""
    from desilike.base import get_params

    class Theory(Calculator):

        def __init__(self, with_extra=False, k=None):
            self.b = Parameter('b', value=1., prior=dict(limits=[0., 2.]))
            self.extra = Parameter('extra', value=0.5, prior=dict(limits=[0., 1.])) if with_extra else None
            self.k = k

        def __call__(self):
            self.power = self.b * K + (self.extra * K**2 if self.extra is not None else 0.)
            return self.power

        def tree_flatten(self):
            return [self.power], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.power = children[0]
            return obj

    class Observable(GaussianLikelihood):

        def __init__(self, theory):
            self.theory = theory
            if update_theory:
                self.theory.update(k=K)
            self.flatdata = DATA
            self.precision = jnp.eye(len(K)) / 0.1**2

        def __call__(self):
            self.flattheory = self.theory.power
            return super().__call__()

    theory = Theory()
    posterior = build(Posterior(Observable(theory)))
    assert 'extra' not in get_params(posterior)
    theory.update(with_extra=True)
    get_params(theory)['extra'].update(value=0.25, fixed=True)
    get_params(theory)['b'].update(prior=dict(limits=[0.5, 1.5]))
    posterior = build(posterior.root)
    params = get_params(posterior)
    assert params['extra'].fixed and params['extra'].value == 0.25
    assert params['b'].prior.limits == (0.5, 1.5)
    assert params['b'] is get_params(theory)['b']
    expected = -0.5 * np.sum(((1.2 * K + 0.25 * K**2 - DATA) / 0.1)**2)
    assert np.allclose(posterior({'b': 1.2}), expected + params['b'].prior.logpdf(1.2), rtol=1e-12)


def test_update_invalidates_the_graphs_built_over_the_node():
    """`update()` re-runs `__init__` in place, so a graph built over the node would go on holding
    dependencies that have just been replaced.  Reconfiguring is allowed -- it is how a theory
    sizes the template it was handed, and how an emulator is swapped in -- and what it costs is
    those graphs: each is invalidated, and says what invalidated it when next called."""
    from desilike.base import Calculator, build, copy
    from desilike.parameter import Parameter

    class Scaled(Calculator):

        def __init__(self, scale=2.):
            self.amplitude = Parameter('amplitude', value=1.)
            self.scale = scale

        def __call__(self):
            self.value = self.scale * self.amplitude
            return self.value

        def tree_flatten(self):
            return {'value': self.value}, None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.value = children['value']
            return obj

    theory = Scaled()
    theory.update(scale=3.)                      # nothing holds it yet
    graph = build(theory)
    assert float(graph(amplitude=1.)) == 3.

    theory.update(scale=4.)                      # allowed, and it costs `graph`
    with pytest.raises(RuntimeError, match='reconfigured') as excinfo:
        graph(amplitude=1.)
    # the message names what was reconfigured and where, not merely that something was
    assert 'Scaled' in str(excinfo.value) and 'test_base.py' in str(excinfo.value)
    assert float(build(theory)(amplitude=1.)) == 4.

    # a copy is nobody's: reconfiguring it invalidates nothing
    twin = copy(theory)
    twin_graph = build(twin)
    theory.update(scale=5.)
    assert float(twin_graph(amplitude=1.)) == 4.


def test_a_later_build_makes_the_earlier_graph_stale_and_copy_keeps_both():
    """A build claims its nodes; a graph whose nodes a later build reconfigured refuses to run.

    `__post_init__` writes setup onto the shared node objects, so a second build over the same
    tree reconfigures them under the first graph. Measured before this check: deploying an
    emulator beside the theory it came from left the theory's own graph answering every
    cosmological parameter with a zero response, silently. Rebuilding supersedes; `copy()` is
    how to keep two graphs alive, and it shares the Parameters so one sampled value feeds both.
    """
    from desilike.base import Calculator, build, copy, get_params
    from desilike.parameter import Parameter

    class Scaled(Calculator):

        def __init__(self, amplitude=None, scale=2.):
            self.amplitude = amplitude or Parameter('amplitude', value=1.)
            self.scale = scale

        def __post_init__(self, amplitude=None, scale=2.):
            self._scale = float(scale)     # setup written onto the shared object

        def __call__(self):
            self.value = self._scale * self.amplitude
            return self.value

        def tree_flatten(self):
            return {'value': self.value}, None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.value = children['value']
            return obj

    theory = Scaled()
    first = build(theory)
    assert float(first(amplitude=1.)) == 2.

    # Rebuilding the same tree supersedes: the newer graph runs, the older refuses.
    second = build(theory)
    assert float(second(amplitude=1.)) == 2.
    with pytest.raises(RuntimeError, match='no longer valid'):
        first(amplitude=1.)

    # A copy is an independent tree: both graphs stay alive, each with its own Parameter.
    twin = copy(theory)
    third = build(twin)
    assert float(second(amplitude=1.)) == 2. and float(third(amplitude=1.)) == 2.
    # `amplitude` was created inside __init__, and the copy's __init__ created another; the copy
    # binds it by name to a clone of the original's, so it keeps its state but not its identity.
    assert third.params.names() == ['amplitude'] and twin.amplitude is not theory.amplitude
    shared = Parameter('amplitude', value=1.)
    assert copy(Scaled(amplitude=shared)).amplitude is not shared

    # The case that matters most: the node becomes a dependency of a DIFFERENT root. Building
    # that root reconfigures it (its __init__ and __post_init__ run again), so the graph built
    # on it alone is stale -- even though nothing about it visibly changed, since a build cannot
    # know that cheaply.
    class Doubled(Calculator):

        def __init__(self, inner=None):
            self.inner = inner

        def __call__(self):
            self.value = 2. * self.inner.value
            return self.value

        def tree_flatten(self):
            return {'value': self.value}, None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.value = children['value']
            return obj

    wrapped = build(Doubled(inner=twin))
    assert float(wrapped(amplitude=1.)) == 4.
    with pytest.raises(RuntimeError, match='no longer valid'):
        third(amplitude=1.)
    # ... and the remedy: wrap a copy, and the graph on the original keeps working.
    fourth = build(twin)
    build(Doubled(inner=copy(twin)))
    assert float(fourth(amplitude=1.)) == 2.


def test_update_keeps_each_parameter_and_its_settings():
    """``update()`` runs the constructor again, and each parameter it declares again under a name it held is the same object
    afterwards (a reference kept, a ``share_params`` tie stay valid), with the settings made on it outside the constructor; the
    fields nobody set follow the new declaration, and a name the constructor no longer declares is gone."""
    from desilike.base import get_params

    class Theory(Calculator):

        def __init__(self, with_extra=False, center=1.):
            self.b = Parameter('b', value=center, prior=dict(limits=[0., 2.]), latex=f'b_{{{center}}}')
            self.c = Parameter('c', value=0.1, prior=dict(limits=[-1., 1.]))
            self.extra = Parameter('extra', value=0.5, prior=dict(limits=[0., 1.])) if with_extra else None

        def __call__(self):
            self.power = self.b * K + self.c * K**2 + (self.extra * K**3 if self.extra is not None else 0.)
            return self.power

    theory = Theory()
    b, c = get_params(theory)['b'], get_params(theory)['c']
    b.update(prior=dict(limits=[0.5, 1.5]))
    c.update(fixed=True, value=0.2)
    theory.update(with_extra=True, center=1.2)
    params = get_params(theory)
    assert params['b'] is b and params['c'] is c and 'extra' in params
    assert b.prior.limits == (0.5, 1.5) and b.value == 1.2 and b.latex() == 'b_{1.2}'
    assert c.fixed and c.value == 0.2
    theory.update(with_extra=False)
    assert 'extra' not in get_params(theory) and get_params(theory)['b'] is b
    # the parameters a constructor is handed are the caller's: they are taken as given
    handed = Parameter('b', value=0.7, prior=dict(limits=[0., 1.]))

    class Wrapper(Calculator):

        def __init__(self, b):
            self.b = b

        def __call__(self):
            return self.b

    wrapper = Wrapper(b=b)
    wrapper.update(b=handed)
    assert get_params(wrapper)['b'] is handed and b.prior.limits == (0.5, 1.5)


def test_update_and_copy_keep_a_namespace_set_outside_the_constructor():
    """A namespace set with ``param.update(namespace=...)`` outside the constructor is the user's setting, as a prior is: the
    calculator's ``update()`` and :func:`copy` recognise the parameter by the name its constructor declared, and keep the namespace with
    the other settings. A namespace given replaces the current one, and the basename (so the name) cannot be updated."""

    class Theory(Calculator):

        def __init__(self, scale=1.):
            self.scale = scale
            self.b1 = Parameter('b1', value=1., prior=dict(limits=[0., 3.]))

        def __call__(self):
            return self.b1 * self.scale * K

    theory = Theory()
    b1 = get_params(theory)['b1']
    b1.update(namespace='LRG1', prior=dict(limits=[0.5, 2.]))
    b1.update(namespace='LRG2')
    assert b1.name == 'LRG2.b1'
    theory_copy = copy(theory)
    theory.update(scale=2.)
    assert get_params(theory)['LRG2.b1'] is b1 and get_params(theory_copy)['LRG2.b1'] is not b1
    for calculator in [theory, theory_copy]:
        params = get_params(calculator)
        assert list(params.names()) == ['LRG2.b1'] and params['LRG2.b1'].prior.limits == (0.5, 2.)

    # Two calculators of one class, renamed apart in a tree, stay apart in its copy.
    class Pair(Calculator):

        def __init__(self, first, second):
            self.first, self.second = first, second

        def __call__(self):
            return self.first() + self.second()

    first, second = Theory(), Theory()
    get_params(first)['b1'].update(namespace='LRG')
    get_params(second)['b1'].update(namespace='ELG')
    assert sorted(get_params(copy(Pair(first, second))).names()) == ['ELG.b1', 'LRG.b1']

    for field in ['basename', 'name']:
        with pytest.raises(ValueError, match='fixed by the declaration'):
            b1.update(**{field: 'b2'})


def test_calculator_linked_after_construction_raises():
    """A node's links to other calculators are declared in ``__init__``: one that ``__post_init__`` adds would run outside the
    graph, which neither orders nor recomputes it, so a build refuses it."""

    class Leaf(Calculator):

        def __init__(self):
            self.a = Parameter('a', value=1., prior=dict(limits=[0., 2.]))

        def __call__(self):
            self.result = self.a * 2.
            return self.result

    class Root(Calculator):

        def __init__(self, leaf):
            self.leaf = leaf

        def __post_init__(self, leaf):
            self.late = Leaf()

        def __call__(self):
            return self.leaf.result

    with pytest.raises(RuntimeError, match='after its construction'):
        build(Root(Leaf()))


def test_a_traced_call_leaves_no_tracer_on_the_calculators():
    """A traced call restores what it wrote onto the calculators (their outputs), not only the parameters: an eager call after it
    reads concrete outputs, also when it finds its inputs unchanged and reuses what the last eager call left."""
    graph = build(_make_nodes()[-1])
    graph(omega_m=0.3, z=0.5, A=1.0, ns=0.96)
    spectrum = next(node for node in graph.nodes if type(node).__name__ == 'PowerSpectrum')
    eager_power = spectrum.pk
    jax.jit(lambda amplitude: graph(omega_m=0.3, z=0.5, A=amplitude, ns=0.96))(1.1)
    jax.grad(lambda amplitude: graph(omega_m=0.3, z=0.5, A=amplitude, ns=0.96))(1.1)
    assert spectrum.pk is eager_power and not isinstance(spectrum.pk, jax.core.Tracer)
    assert abs(float(graph(omega_m=0.3, z=0.5, A=1.0, ns=0.96)) - analytic_logL(0.3, 0.5, 1.0, 0.96)) < 1e-8


# ── Parameters computed by calculators (reparameterization) ─────────────────────────────────────────────────────────────────────

class _PhysicalAlphas(Calculator):
    """Computes a tracer's alpha_0 and alpha_1 from alpha_0p = alpha_0 D and alpha_1p = alpha_1 D^2 (D the growth factor), writing them
    in its ``__call__``: a calculator that computes parameters (``derived=self``)."""

    def __init__(self, growth, alpha_0, alpha_1, suffix):
        self.growth = growth
        self.alpha_0p = Parameter(f'alpha_0p{suffix}', value=0., derived='marg', prior=dict(dist='norm', loc=0., scale=2.))
        self.alpha_1p = Parameter(f'alpha_1p{suffix}', value=0., derived='marg', prior=dict(dist='norm', loc=0.5, scale=1.))
        self.alpha_0, self.alpha_1 = alpha_0.update(derived=self), alpha_1.update(derived=self)

    def __call__(self):
        growth_factor = self.growth.growth_factor
        self.alpha_0.value = self.alpha_0p / growth_factor
        self.alpha_1.value = self.alpha_1p / growth_factor ** 2

    def tree_flatten(self):
        return [], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return object.__new__(cls)


class _PhysicalTracer(_SnapTracer):
    """The same model as a _SnapTracer reparameterized with _PhysicalAlphas and sn = snp D, computed in the tracer itself."""

    def snap_flatten(self):
        return None

    def __init__(self, pt, growth, alpha_0p, alpha_1p, snp, shot=0.):
        self.pt = pt
        self.growth = growth
        self.alpha_0p, self.alpha_1p, self.snp = alpha_0p, alpha_1p, snp

    def __post_init__(self, pt, growth, alpha_0p, alpha_1p, snp, shot=0.):
        self._shot = float(shot)

    def __call__(self):
        growth_factor = self.growth.growth_factor
        self.power = (self.alpha_0p / growth_factor * self.pt.table[0] + self.alpha_1p / growth_factor ** 2 * self.pt.table[1] + self._shot
                      + self.snp * growth_factor * K**2)
        return self.power


def _snp(suffix):
    return Parameter(f'snp{suffix}', value=0.1, prior=dict(dist='norm', loc=0., scale=1.))


def _reparameterized_posterior(form):
    """Two tracers whose alphas (solved) and sn are computed from alpha_0p, alpha_1p (solved) and snp (sampled): the alphas by a
    calculator writing them (form 'writer') or by expressions reading the growth calculator (form 'expression'), sn with
    :func:`reparameterize`."""
    from desilike import reparameterize
    growth = _Growth(omega_m=Parameter('omega_m', value=0.3), z=Parameter('z', value=0.5))
    alpha_kwargs = [[dict(value=0., derived='marg', prior=dict(dist='norm', loc=0., scale=2.)),
                     dict(value=0., derived='marg', prior=dict(dist='norm', loc=0.5, scale=1.))]] * 2
    sn_kwargs = [dict(value=0., prior=dict(dist='norm', loc=0., scale=1.))] * 2
    _pts, tracers, observables = _tracer_observables(growth, [0, 1], alpha_kwargs, sn_kwargs=sn_kwargs)
    for tracer_idx, tracer in enumerate(tracers):
        suffix = f'{tracer_idx + 1:d}'
        if form == 'writer':
            _PhysicalAlphas(growth, tracer.alpha_0, tracer.alpha_1, suffix)
        else:
            alpha_0p = Parameter(f'alpha_0p{suffix}', value=0., derived='marg', prior=dict(dist='norm', loc=0., scale=2.))
            alpha_1p = Parameter(f'alpha_1p{suffix}', value=0., derived='marg', prior=dict(dist='norm', loc=0.5, scale=1.))
            tracer.alpha_0.update(derived='alpha_0p / growth.growth_factor', depends={'alpha_0p': alpha_0p, 'growth': growth})
            tracer.alpha_1.update(derived='alpha_1p / growth.growth_factor**2', depends={'alpha_1p': alpha_1p, 'growth': growth})
        reparameterize(tracer.sn, _snp(suffix), lambda snp, growth: snp * growth.growth_factor, depends={'growth': growth})
    return Posterior(SumLikelihood(observables))


def _physical_posterior():
    growth = _Growth(omega_m=Parameter('omega_m', value=0.3), z=Parameter('z', value=0.5))
    observables = []
    for tracer_idx in range(2):
        suffix = f'{tracer_idx + 1:d}'
        pt = _SnapPT(growth=growth, A=Parameter(f'A{suffix}', value=1.0), ns=Parameter(f'ns{suffix}', value=0.96))
        tracer = _PhysicalTracer(pt, growth, Parameter(f'alpha_0p{suffix}', value=0., derived='marg', prior=dict(dist='norm', loc=0., scale=2.)),
                                 Parameter(f'alpha_1p{suffix}', value=0., derived='marg', prior=dict(dist='norm', loc=0.5, scale=1.)),
                                 _snp(suffix), shot=_TRACER_SHOTS[tracer_idx])
        observables.append(_SnapObservable(theory=tracer, data=_TRACER_DATA[tracer_idx], covariance=np.eye(len(K)) * 0.1 ** 2))
    return Posterior(SumLikelihood(observables))


@pytest.mark.parametrize('form', ['writer', 'expression'])
def test_parameters_computed_by_a_calculator(form):
    """Parameters computed by a calculator (one writing them, or expressions reading one) enter the graph through the calculators
    holding them, with no argument to build(): the posterior, its gradient and its solved values are those of a theory computing the
    same quantities itself -- eager and jitted, through the solve's injected stage i (sn's calculator depends on sampled parameters
    only) and after copy(). The computed parameters are not sampled and have no prior; they are returned as derived values."""
    reference = build(_physical_posterior())
    original = _reparameterized_posterior(form)
    params = _tracer_params([0, 1]) | {'snp1': 0.3, 'snp2': -0.2}
    reference_value, reference_derived = jax.jit(lambda values: reference(values, return_derived=True))(params)
    reference_gradient = jax.jit(jax.grad(reference))(params)
    solved_names = ['alpha_0p1', 'alpha_1p1', 'alpha_0p2', 'alpha_1p2']
    for posterior in [build(original), build(copy(original))]:
        assert {param.name for param in posterior.params.select(varied=True, derived=False)} >= {'snp1', 'snp2'}
        assert not {'sn1', 'sn2', 'alpha_01', 'alpha_02'} & set(posterior.root._prior_param_names)
        for transform in [lambda function: function, jax.jit]:
            value, derived = transform(lambda values: posterior(values, return_derived=True))(params)
            assert np.allclose(value, reference_value, rtol=1e-12, atol=1e-10), form
            for name in solved_names:
                assert np.allclose(derived[name], reference_derived[name], rtol=1e-10, atol=1e-12), name
            growth_factor = 0.33 ** 0.55 / 1.5
            assert np.allclose(derived['alpha_01'], reference_derived['alpha_0p1'] / growth_factor, rtol=1e-10)
            assert np.allclose(derived['sn2'], -0.2 * growth_factor, rtol=1e-10)
        gradient = jax.jit(jax.grad(posterior))(params)
        for name in params:
            assert np.allclose(gradient[name], reference_gradient[name], rtol=1e-10, atol=1e-10), name
    # the copy computes its own parameters: the original's are still computed by the original's calculators
    copied = copy(original)
    original_sn, copied_sn = get_params(original)['sn1'], get_params(copied)['sn1']
    assert copied_sn is not original_sn and copied_sn.writer is not original_sn.writer
    assert get_params(original_sn.writer)['snp1'] is get_params(original)['snp1']
    # a record (pickled, deep-copied, in samples) does not carry the calculators: a computed parameter is a derived output there
    import pickle
    import copy as copy_module
    for record in [pickle.loads(pickle.dumps(original_sn)), copy_module.deepcopy(get_params(original))['sn1']]:
        assert record.writer is None and record.derived is True and record.name == 'sn1'


class _Biased(Calculator):
    """power = b1 * D * K, declaring b1 itself (with a prior of width *scale*)."""

    def __init__(self, growth, scale=1.):
        self.growth = growth
        self.b1 = Parameter('b1', value=1., prior=dict(dist='norm', loc=1., scale=scale))

    def __call__(self):
        self.power = self.b1 * self.growth.growth_factor * K
        return self.power

    def tree_flatten(self):
        return [self.power], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.power = children[0]
        return obj


def test_update_keeps_a_computed_parameter():
    """update() of the calculator declaring a parameter keeps it computed, without its prior: the link was made outside its
    constructor, a setting of the user's."""
    from desilike import reparameterize
    growth = _Growth(omega_m=Parameter('omega_m', value=0.3), z=Parameter('z', value=0.5))
    theory = _Biased(growth)
    b1 = theory.b1
    writer = reparameterize(b1, Parameter('b1p', value=1., prior=dict(dist='norm', loc=1., scale=0.5)),
                            lambda b1p, growth: b1p / growth.growth_factor, depends={'growth': growth})
    posterior = Posterior(_SnapObservable(theory=theory, data=_TRACER_DATA[0], covariance=np.eye(len(K)) * 0.1 ** 2))
    params = {'omega_m': 0.33, 'z': 0.5, 'b1p': 1.2}
    expected = float(build(posterior)(params))
    theory.update(scale=2.)
    assert theory.b1 is b1 and b1.writer is writer and not b1.prior.is_proper()
    assert np.allclose(float(build(posterior)(params)), expected, rtol=1e-12)


def test_derived_drops_the_prior():
    """A computed ``derived`` drops the prior the parameter was declared with (flat, adding nothing; fixed left alone), unless one is
    given with it: the posterior then evaluates it at the computed value, on top of the prior of what it is computed from."""
    from desilike import reparameterize
    source = Parameter('source', value=1., prior=dict(dist='norm', loc=1., scale=1.))
    target = Parameter('target', value=1., prior=dict(dist='norm', loc=0., scale=1.))
    target.update(derived='2 * source', depends=[source])
    assert not target.prior.is_proper() and not target.prior.is_limited() and not target.fixed
    target.update(derived='3 * source', prior=dict(dist='norm', loc=0., scale=1.))
    assert target.prior.is_proper()

    def make_posterior(computed):
        growth = _Growth(omega_m=Parameter('omega_m', value=0.3, prior=dict(limits=[0.1, 0.5])), z=Parameter('z', value=0.5))
        alpha_kwargs = [[dict(value=0., prior=dict(dist='norm', loc=0., scale=2.)), dict(value=0., prior=dict(dist='norm', loc=0., scale=1.))]]
        observables = _tracer_observables(growth, [0], alpha_kwargs)[-1]
        if computed:
            alpha_0 = observables[0].theory.alpha_0
            reparameterize(alpha_0, Parameter('alpha_0p1', value=0., prior=dict(dist='norm', loc=0., scale=1.)),
                           lambda alpha_0p, growth: alpha_0p / growth.growth_factor, depends={'growth': growth})
            alpha_0.update(prior=dict(dist='norm', loc=0., scale=2.))
        return build(Posterior(SumLikelihood(observables)))

    reference, posterior = make_posterior(False), make_posterior(True)
    alpha_0p, alpha_1, growth_factor = 0.4, 0.2, 0.33 ** 0.55 / 1.5
    expected = float(reference({'omega_m': 0.33, 'alpha_01': alpha_0p / growth_factor, 'alpha_11': alpha_1})) - 0.5 * alpha_0p ** 2
    assert np.allclose(float(posterior({'omega_m': 0.33, 'alpha_0p1': alpha_0p, 'alpha_11': alpha_1})), expected, rtol=1e-12)


def test_an_expression_of_parameters_keeps_its_prior_once():
    """An expression reading parameters only (no calculator) is computed too: a prior given with it is evaluated once, at the computed
    value, on top of the prior of what it reads."""
    class Half(GaussianLikelihood):
        def __init__(self, bias):
            self.bias = bias
            self.flatdata = jnp.asarray([1.])
            self.precision = jnp.eye(1)

        def __call__(self):
            self.flattheory = jnp.array([self.bias.value])
            return super().__call__()

    source = Parameter('source', value=1., prior=dict(dist='norm', loc=1., scale=1.))
    target = Parameter('target', value=2.)
    target.update(derived='2 * source', depends=[source], prior=dict(dist='norm', loc=2., scale=0.5))
    posterior = build(Posterior(Half(target)))
    value = 1.3
    # the likelihood, the prior on source, the prior kept on target; at source = 1 they are -0.5, 0 and 0
    expected = -0.5 * (2. * value - 1.)**2 - 0.5 * (value - 1.)**2 - 0.5 * ((2. * value - 2.) / 0.5)**2 + 0.5
    assert 'target' not in posterior.root._prior_param_names
    value_at_one = float(posterior({'source': 1.}))
    for transform in [lambda function: function, jax.jit]:
        logpdf, derived = transform(lambda values: posterior(values, return_derived=True))({'source': value})
        assert np.allclose(float(logpdf) - value_at_one, expected, rtol=1e-12)
        assert np.allclose(derived['target'], 2. * value, rtol=1e-12, atol=0.)


def test_a_cycle_through_a_computed_parameter_raises():
    """A calculator computing a parameter from the output of a calculator that reads it is a cycle."""
    from desilike import reparameterize
    growth = _Growth(omega_m=Parameter('omega_m', value=0.3), z=Parameter('z', value=0.5))
    alpha_kwargs = [[dict(value=0., prior=dict(dist='norm', loc=0., scale=2.)), dict(value=0., prior=dict(dist='norm', loc=0., scale=1.))]]
    _pts, tracers, observables = _tracer_observables(growth, [0], alpha_kwargs)
    reparameterize(tracers[0].alpha_0, Parameter('alpha_0p1', value=0., prior=dict(dist='norm', loc=0., scale=1.)),
                   lambda alpha_0p, tracer: alpha_0p * tracer.power[0], depends={'tracer': tracers[0]})
    with pytest.raises(ValueError, match='a cycle'):
        build(SumLikelihood(observables))


def test_update_in_another_constructor_is_a_setting():
    """An update made in the constructor of the calculator that created a parameter is its declaration; one made in another
    calculator's constructor is a setting, which an update() of the declaring calculator keeps."""

    class Holder(Calculator):

        def __init__(self, scale=1.):
            self.b = Parameter('b', value=1., prior=dict(dist='norm', loc=0., scale=scale))
            self.b.update(latex='b_{\\rm own}')

        def __call__(self):
            self.out = self.b * 2.

    class Tweaker(Calculator):

        def __init__(self, param):
            self.param = param.update(latex='b_{\\rm tweaked}')

    holder = Holder()
    assert 'latex' not in holder.b._user_fields
    Tweaker(holder.b)
    assert 'latex' in holder.b._user_fields
    param = holder.b
    holder.update(scale=2.)
    assert holder.b is param and holder.b.latex() == 'b_{\\rm tweaked}' and holder.b.prior.attrs['scale'] == 2.


# ── Priors kept on computed parameters ───────────────────────────────────────────────────────────────────────────────────────────

def test_a_prior_kept_on_a_parameter_computed_from_a_solved_one_is_refused():
    """A computed parameter keeping a prior is not computed from an analytically solved one: the solve reads the solved parameters'
    own priors only, and would miss that prior."""
    growth = _Growth(omega_m=Parameter('omega_m', value=0.3, prior=dict(limits=[0.1, 0.5])), z=Parameter('z', value=0.5))
    alpha_kwargs = [[dict(value=0., prior=dict(dist='norm', loc=0., scale=2.)), dict(value=0., prior=dict(dist='norm', loc=0., scale=1.))]]
    tracer, observable = (items[0] for items in _tracer_observables(growth, [0], alpha_kwargs)[1:])
    solved = Parameter('s', value=0., derived='marg', prior=dict(dist='norm', loc=0., scale=1.))
    tracer.alpha_0.update(derived='s / growth.growth_factor', depends={'s': solved, 'growth': growth}, prior=dict(dist='norm', loc=0., scale=2.))
    with pytest.raises(ValueError, match='keeps a prior and is computed from'):
        build(Posterior(observable))


class _Amplitude(Calculator):
    """sigma8 = 0.8 (omega_m / 0.3)^0.5 (+ offset): an output of the calculator, a parameter it sets (``derived=True``)."""

    def __init__(self, omega_m, offset=None):
        self.omega_m = omega_m
        self.offset = offset
        self.sigma8 = Parameter('sigma8', value=0.8, derived=True)

    def __call__(self):
        self.sigma8.value = 0.8 * (self.omega_m.value / 0.3) ** 0.5 + (0. if self.offset is None else self.offset.value)

    def tree_flatten(self):
        return [], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return object.__new__(cls)


class _Sigma8Likelihood(GaussianLikelihood):
    """A measurement of sigma8: 0.78 +/- 0.05."""

    def __init__(self, amplitude):
        self.amplitude = amplitude
        self.flatdata = jnp.asarray([0.78])
        self.precision = jnp.eye(1) / 0.05 ** 2

    def __call__(self):
        self.flattheory = jnp.asarray([self.amplitude.sigma8.value])
        return super().__call__()


@pytest.mark.parametrize('form', ['update', 'override'])
def test_a_prior_on_a_calculator_output(form):
    """A prior on a parameter a calculator computes (``derived=True``, as sigma8), given with ``update(prior=...)`` or in an override,
    is evaluated at the value of the point evaluated, in the log-prior: eager after another point, jitted, and its gradient."""
    import contextlib
    from desilike.context import override
    prior = dict(dist='norm', loc=0.8, scale=0.02)
    amplitude = _Amplitude(Parameter('omega_m', value=0.3, prior=dict(limits=[0.1, 0.5])))
    if form == 'update':
        amplitude.sigma8.update(prior=prior)
    posterior = build(Posterior(_Sigma8Likelihood(amplitude)))

    def sigma8(values):
        return 0.8 * (values['omega_m'] / 0.3) ** 0.5

    def expected_logprior(values):
        return -0.5 * ((sigma8(values) - 0.8) / 0.02) ** 2

    def expected(values):
        return -0.5 * ((sigma8(values) - 0.78) / 0.05) ** 2 + expected_logprior(values)

    first, second = {'omega_m': 0.3}, {'omega_m': 0.36}
    with (override(posterior, prior={'sigma8': prior}) if form == 'override' else contextlib.nullcontext()):
        reference_value, reference_derived = posterior(first, return_derived=True)
        for transform in [lambda function: function, jax.jit]:
            value, derived = transform(lambda values: posterior(values, return_derived=True))(second)
            assert np.allclose(value - reference_value, expected(second) - expected(first), rtol=1e-10, atol=0.)
            assert np.allclose(derived['logprior'] - reference_derived['logprior'], expected_logprior(second) - expected_logprior(first),
                               rtol=1e-10, atol=0.)
            assert np.allclose(derived['sigma8'], sigma8(second), rtol=1e-12, atol=0.)
        gradient = jax.jit(jax.grad(lambda values: posterior(values)))(second)
        assert np.allclose(gradient['omega_m'], jax.grad(expected)(second)['omega_m'], rtol=1e-10, atol=0.)


def test_a_prior_on_a_calculator_output_of_a_solved_parameter_raises():
    """A prior on a calculator output computed from a parameter solved analytically is refused: the solve reads the solved parameters'
    own priors only."""
    offset = Parameter('offset', value=0., derived='marg', prior=dict(dist='norm', loc=0., scale=1.))
    amplitude = _Amplitude(Parameter('omega_m', value=0.3, prior=dict(limits=[0.1, 0.5])), offset=offset)
    amplitude.sigma8.update(prior=dict(dist='norm', loc=0.8, scale=0.02))
    with pytest.raises(ValueError, match=r"sigma8 keeps a prior and is computed from \['offset'\]"):
        build(Posterior(_Sigma8Likelihood(amplitude)))


class _BiasLikelihood(GaussianLikelihood):
    """A measurement of b1 (+ offset): 2 +/- 0.1, the likelihood holding *first* and *second* in this order (the order of the trace)."""

    def __init__(self, first, second=None, offset=None):
        self.first = first
        self.second = second
        self.offset = offset
        self.flatdata = jnp.asarray([2.])
        self.precision = jnp.eye(1) / 0.1 ** 2

    def __call__(self):
        b1 = self.first if isinstance(self.first, Parameter) else self.second
        self.flattheory = jnp.asarray([b1.value + (0. if self.offset is None else self.offset.value)])
        return super().__call__()


@pytest.mark.parametrize('layout', ['calculator first', 'parameter first', 'solved'])
def test_an_expression_reads_a_calculator_output(layout):
    """An expression reading a calculator's output (``depends={'sigma8': amplitude.sigma8}``) is evaluated after that calculator, at the
    point evaluated: eager after another point, jitted, its gradient; also with a parameter solved analytically, the calculator then
    computed before the solve."""
    amplitude = _Amplitude(Parameter('omega_m', value=0.3, prior=dict(limits=[0.1, 0.5])))
    b1s8 = Parameter('b1s8', value=1.6, prior=dict(limits=[0., 3.]))
    b1 = Parameter('b1', derived='b1s8 / sigma8', depends={'b1s8': b1s8, 'sigma8': amplitude.sigma8})
    if layout == 'calculator first':
        likelihood = _BiasLikelihood(amplitude, b1)
    elif layout == 'parameter first':
        likelihood = _BiasLikelihood(b1, amplitude)
    else:
        likelihood = _BiasLikelihood(b1, amplitude, offset=Parameter('offset', value=0., derived='marg', prior=dict(dist='norm', loc=0., scale=0.2)))
    posterior = build(Posterior(likelihood))
    # with offset marginalised: N(2; b1 + offset, 0.1^2) integrated over N(offset; 0, 0.2^2) is N(2; b1, 0.1^2 + 0.2^2)
    variance = 0.1 ** 2 + (0.2 ** 2 if layout == 'solved' else 0.)

    def expected_b1(values):
        return values['b1s8'] / (0.8 * (values['omega_m'] / 0.3) ** 0.5)

    def expected(values):
        return -0.5 * (2. - expected_b1(values)) ** 2 / variance

    first, second = {'omega_m': 0.3, 'b1s8': 1.6}, {'omega_m': 0.36, 'b1s8': 1.7}
    reference = posterior(first)
    for transform in [lambda function: function, jax.jit]:
        value, derived = transform(lambda values: posterior(values, return_derived=True))(second)
        assert np.allclose(value - reference, expected(second) - expected(first), rtol=1e-10, atol=0.)
        assert np.allclose(derived['b1'], expected_b1(second), rtol=1e-12, atol=0.)
    gradient = jax.jit(jax.grad(lambda values: posterior(values)))(second)
    expected_gradient = jax.grad(expected)(second)
    for name in second:
        assert np.allclose(gradient[name], expected_gradient[name], rtol=1e-8, atol=0.), name


def test_an_expression_reading_an_output_nothing_computes_raises():
    """An expression reading a calculator's output, that calculator out of the graph: the output would never move, so the build raises."""
    amplitude = _Amplitude(Parameter('omega_m', value=0.3, prior=dict(limits=[0.1, 0.5])))
    b1 = Parameter('b1', derived='b1s8 / sigma8', depends={'b1s8': Parameter('b1s8', value=1.6, prior=dict(limits=[0., 3.])), 'sigma8': amplitude.sigma8})
    with pytest.raises(ValueError, match="b1's expression reads sigma8, which no calculator of the graph computes"):
        build(Posterior(_BiasLikelihood(b1)))


@pytest.mark.parametrize('transform', ['eager', 'jit'])
def test_a_parameter_updated_after_the_build_invalidates_the_graph(transform):
    """A prior changed by ``param.update(prior=...)`` on a built posterior: the posterior refuses to run, eager and through a ``jax.jit``
    traced before the change, rather than return the log-posterior of the old prior; built again, it reads the new prior."""
    def make(prior):
        omega_m = Parameter('omega_m', value=0.3, prior=prior)
        return omega_m, build(Posterior(_Sigma8Likelihood(_Amplitude(omega_m))))

    new_prior = dict(dist='norm', loc=0.3, scale=0.01)
    omega_m, posterior = make(dict(limits=[0.1, 0.5]))
    reference = make(new_prior)[1]
    point = {'omega_m': 0.32}
    function = posterior if transform == 'eager' else jax.jit(lambda values: posterior(values))
    function(point)
    omega_m.update(prior=new_prior)
    with pytest.raises(RuntimeError, match=r'no longer valid: omega_m was updated at test_base\.py'):
        function(point)
    assert np.allclose(build(posterior.root)(point), reference(point), rtol=1e-12, atol=0.)


class _Square(Calculator):
    """Non-JAX: x^2, differentiated by finite differences."""
    _is_external = True

    def __init__(self, x):
        self.x = x

    def __call__(self):
        self.square = np.array(self.x ** 2)
        return self.square

    def tree_flatten(self):
        return [self.square], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.square, = children
        return obj


class _ExternalReadsThrough(Calculator):
    """Non-JAX: power = D^2 * table[0], D read through the pt, or held as a dependency of its own with *hold_growth*, or read off a
    calculator held privately (*aside*, not a dependency)."""
    _is_external = True

    def __init__(self, pt, hold_growth=False, aside=None):
        self.pt = pt
        if hold_growth:
            self.growth = pt.growth
        self._aside = aside

    def __call__(self):
        growth = self._aside if self._aside is not None else getattr(self, 'growth', self.pt.growth)
        self.power = np.asarray(growth.growth_factor) ** 2 * np.asarray(self.pt.table[0])
        return self.power

    def tree_flatten(self):
        return [self.power], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.power, = children
        return obj


def test_an_external_calculator_reads_through_its_dependencies():
    """A calculator evaluated outside JAX reads the outputs of the calculators upstream of it, through its dependencies: the build records
    them, and the jitted graph hands it their values, which are the eager ones away from the point of the build, as when it holds them as
    dependencies of its own. Reading a calculator that is not upstream of it (it may run after it) is refused at build, naming both."""
    def make(**kwargs):
        growth = _Growth(omega_m=Parameter('omega_m', value=0.3), z=Parameter('z', value=0.5))
        pt = _SnapPT(growth=growth, A=Parameter('A', value=1.0), ns=Parameter('ns', value=0.96))
        return _ExternalReadsThrough(pt=pt, **kwargs)

    point = {'omega_m': 0.35, 'z': 0.5, 'A': 1.1, 'ns': 0.97}
    graphs = [build(make(hold_growth=hold_growth)) for hold_growth in [False, True]]
    for graph in graphs:
        assert np.allclose(jax.jit(graph)(point), graph(point), rtol=1e-12, atol=0.)
        assert np.allclose(jax.jit(graph)(point), graphs[1](point), rtol=1e-12, atol=0.)
    assert not np.allclose(graphs[0](point), graphs[0]({'omega_m': 0.3, 'z': 0.5, 'A': 1.0, 'ns': 0.96}))

    aside = _Growth(omega_m=Parameter('omega_m2', value=0.3), z=Parameter('z2', value=0.5))
    with pytest.raises(ValueError, match=r"_ExternalReadsThrough\.__call__ read 'growth_factor' of _Growth, which is not upstream of "
                                         "_ExternalReadsThrough"):
        build([aside, make(aside=aside)])


class _Leaky(Calculator):
    """JAX: value = 2 x, and a scratch attribute its outputs do not carry."""

    def __init__(self, x):
        self.x = x

    def __call__(self):
        self.value = 2. * self.x
        self._scratch = 3. * self.x
        return self.value

    def tree_flatten(self):
        return [self.value], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.value, = children
        return obj


class _ReadsLeaky(Calculator):
    """JAX: the value of its dependency, or its scratch attribute with *scratch*."""

    def __init__(self, leaky, scratch=False):
        self.leaky = leaky
        self._read_scratch = scratch

    def __call__(self):
        self.total = self.leaky._scratch if self._read_scratch else self.leaky.value
        return self.total

    def tree_flatten(self):
        return [self.total], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.total, = children
        return obj


def test_what_a_calculator_sets_beyond_its_outputs_is_not_read():
    """What a calculator's __call__ sets beyond its outputs (tree_flatten / tree_unflatten) is dropped after it in the build's pass, as
    the calculators reading it outside JAX or in a snap group would not find it: reading it fails at build, naming it; unread, it is
    harmless."""
    assert np.allclose(build(_ReadsLeaky(_Leaky(Parameter('x', value=1.))))({'x': 2.}), 4.)
    with pytest.raises(AttributeError) as error:
        build(_ReadsLeaky(_Leaky(Parameter('x', value=1.)), scratch=True))
    assert "'_scratch' was set by _Leaky.__call__ but is not among its outputs" in '\n'.join(error.value.__notes__)


class _ExternalLeaky(_Leaky):
    """Non-JAX: value = 2 x, and a scratch attribute its outputs do not carry, left on it by its runs when the graph is called."""
    _is_external = True


class _Rescaled(Calculator):
    """JAX: value = scale x, *scale* set in __post_init__ and assigned again by __call__, exported with *export*."""

    def __init__(self, x, export=False):
        self.x = x
        self._export = export

    def __post_init__(self, x, export=False):
        self.scale = 2.

    def __call__(self):
        self.scale = 3.
        self.value = self.scale * self.x
        return self.value

    def tree_flatten(self):
        return ([self.value, self.scale] if self._export else [self.value]), self._export

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        if aux:
            obj.value, obj.scale = children
        else:
            obj.value, = children
        return obj


def test_a_calculator_assigning_its_setup_raises():
    """__call__ assigning an attribute set before it (in __init__ or __post_init__) that its outputs do not carry raises at build, as the
    calculators reading it outside JAX or in a snap group would find the value from before the call; exported, it is an output. What
    an external calculator's runs left on it beyond its outputs is not taken for setup by the next build."""
    with pytest.raises(ValueError, match=r"_Rescaled\.__call__ assigns 'scale', set before it"):
        build(_Rescaled(Parameter('x', value=1.)))
    assert np.allclose(build(_Rescaled(Parameter('x', value=1.), export=True))({'x': 2.}), 6.)
    leaky = _ExternalLeaky(Parameter('x', value=1.))
    assert np.allclose(build(leaky)({'x': 2.}), 4.)
    assert '_scratch' in vars(leaky)
    assert np.allclose(build(leaky)({'x': 3.}), 6.)


class _LabelledOutput(Calculator):
    """JAX: value = 2 x, with a label put in its children, which are the outputs."""

    def __init__(self, x):
        self.x = x

    def __call__(self):
        self.value = 2. * self.x
        self.label = 'doubled'
        return self.value

    def tree_flatten(self):
        return [self.value, self.label], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.value, obj.label = children
        return obj


def test_tree_flatten_children_are_numbers_and_arrays():
    """The tree_flatten children are the outputs, numbers and arrays: a build raises on any other leaf, which is static data, of the aux."""
    with pytest.raises(TypeError, match=r'_LabelledOutput.tree_flatten children hold a str \(leaf 1\), not a number or an array'):
        build(_LabelledOutput(Parameter('x', value=1.)))


class _NumpyPeak(Calculator):
    """Non-JAX: a numpy curve of K peaking at k = 0.1 x."""
    _is_external = True

    def __init__(self, x):
        self.x = x

    def __call__(self):
        self.curve = np.exp(-np.log(np.asarray(K) / (0.1 * float(self.x.value))) ** 2)

    def tree_flatten(self):
        return [self.curve], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.curve, = children
        return obj


class _PeakValue(Calculator):
    """JAX: the maximum of a curve, indexed by its argmax."""

    def __init__(self, peak):
        self.peak = peak

    def __call__(self):
        curve = self.peak.curve
        self.value = curve[jnp.argmax(curve)]
        return self.value

    def tree_flatten(self):
        return [self.value], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.value, = children
        return obj


class _NumpyPeakTree(_NumpyPeak):
    """_NumpyPeak whose outputs are a dict holding a tuple: the children may be any pytree of arrays."""

    def __call__(self):
        super().__call__()
        self.position = np.asarray(K)[np.argmax(self.curve)]

    def tree_flatten(self):
        return {'curve': self.curve, 'extra': (self.position,)}, None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.curve, (obj.position,) = children['curve'], children['extra']
        return obj


@pytest.mark.parametrize('peak_cls', [_NumpyPeak, _NumpyPeakTree])
def test_a_build_hands_external_outputs_as_jax_arrays(peak_cls):
    """A traced call hands the calculators reading an external one its outputs as JAX arrays (from jax.pure_callback), and so does the
    build's abstract pass, whatever the structure of the outputs: a JAX calculator may index them with a traced value, rather than a numpy
    array with a tracer."""
    graph = build(_PeakValue(peak_cls(Parameter('x', value=1.))))
    expected = np.max(np.exp(-np.log(np.asarray(K) / 0.12) ** 2))
    assert np.allclose(graph({'x': 1.2}), expected)
    assert np.allclose(jax.jit(graph)({'x': 1.2}), expected)


class _NumpyChi2(Calculator):
    """Non-JAX: GaussianChi2 of a spectrum, in numpy."""
    _is_external = True

    def __init__(self, spectrum):
        self.spectrum = spectrum

    def __call__(self):
        self.loglikelihood = np.array(-0.5 * np.sum(((np.asarray(self.spectrum.pk) - np.asarray(DATA)) / 0.1) ** 2))
        return self.loglikelihood

    def tree_flatten(self):
        return [self.loglikelihood], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.loglikelihood, = children
        return obj


def test_an_external_calculator_reading_a_jax_one():
    """An external calculator reading a JAX one (the build then runs the graph eagerly) gives the value of the same pipeline in JAX,
    eagerly, jitted and vmapped. The parameters upstream of it are differentiated by finite differences, to the JAX pipeline's gradient."""
    def spectrum():
        growth = _Growth(omega_m=Parameter('omega_m', value=0.3), z=Parameter('z', value=0.5))
        return PowerSpectrum(cosmo=growth, A=Parameter('A', value=1.), ns=Parameter('ns', value=0.96))

    graph, reference = build(_NumpyChi2(spectrum())), build(GaussianChi2(spectrum=spectrum(), data=DATA))
    point = {'omega_m': 0.32, 'z': 0.5, 'A': 1.1, 'ns': 0.95}
    assert sorted(graph._fd_names) == sorted(point) and not reference._fd_names
    expected = reference(point)
    assert np.allclose(graph(point), expected, rtol=1e-12)
    assert np.allclose(jax.jit(graph)(point), expected, rtol=1e-12)
    batch = {name: jnp.array([value, 1.01 * value]) for name, value in point.items()}
    assert np.allclose(jax.vmap(graph)(batch), jax.vmap(reference)(batch), rtol=1e-12)
    gradient, expected_gradient = jax.grad(graph)(point), jax.grad(reference)(point)
    for name in point:
        assert np.allclose(gradient[name], expected_gradient[name], rtol=1e-4), name


class _NumpyMoments(Calculator):
    """Non-JAX: the mean and the variance of x K, which __call__ returns as a tuple, or not at all (None)."""
    _is_external = True

    def __init__(self, x, returns='tuple'):
        self.x = x

    def __post_init__(self, x, returns='tuple'):
        self._returns = returns

    def __call__(self):
        values = float(self.x.value) * np.asarray(K)
        self.mean, self.variance = np.array(values.mean()), np.array(values.var())
        if self._returns == 'tuple':
            return self.mean, self.variance
        return None

    def tree_flatten(self):
        return [self.mean, self.variance], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.mean, obj.variance = children
        return obj


@pytest.mark.parametrize('returns', ['tuple', 'none'])
def test_an_external_root_returns_a_tuple_or_none(returns):
    """The graph of an external root returns what its __call__ returns, eagerly and jitted: a tuple of arrays, or, when it returns None,
    what the output function reads off its outputs."""
    moments = _NumpyMoments(Parameter('x', value=1.), returns=returns)
    graph = build(moments, output=(lambda: moments.mean + moments.variance) if returns == 'none' else None)
    values = 2. * np.asarray(K)
    expected = (values.mean(), values.var()) if returns == 'tuple' else values.mean() + values.var()
    for function in [graph, jax.jit(graph)]:
        assert np.allclose(function({'x': 2.}), expected, rtol=1e-12)


_MARGINALISED_ALPHAS = [[dict(value=0., derived='marg', prior=dict(dist='norm', loc=0., scale=2.)),
                         dict(value=0., derived='marg', prior=dict(dist='norm', loc=0.5, scale=1.))]] * 2


def _marginalised_tracers_posterior(growth_cls):
    """The posterior of two tracers on one cosmology of *growth_cls* (an external Cosmology, or the JAX _Growth), their alphas solved."""
    growth = growth_cls(omega_m=Parameter('omega_m', value=0.3), z=Parameter('z', value=0.5))
    return build(Posterior(SumLikelihood(_tracer_observables(growth, [0, 1], _MARGINALISED_ALPHAS)[-1])))


def test_a_snap_group_on_an_external_calculator():
    """Two tracers on one external cosmology snap (pts and tracers), their alphas solved: the same value and solved values as with
    override(snap=False) and as on a JAX cosmology, jitted, and the same value eagerly."""
    from desilike.context import override
    alpha_names = ['alpha_01', 'alpha_11', 'alpha_02', 'alpha_12']
    params = _tracer_params([0, 1])

    def traced(pipe, snapped=True):
        with override(pipe, snap=snapped):
            value, derived = jax.jit(lambda values: pipe(values, return_derived=True))(params)
        return value, {name: derived[name] for name in alpha_names}

    pipe, reference = _marginalised_tracers_posterior(Cosmology), _marginalised_tracers_posterior(_Growth)
    assert sorted(type(plan['members'][0]).__name__ for plan in pipe.root._likelihood._snap_plans) == ['_SnapPT', '_SnapTracer']
    value, derived = traced(pipe)
    for other in [traced(pipe, snapped=False), traced(reference)]:
        assert np.allclose(value, other[0], rtol=1e-12)
        for name in alpha_names:
            assert np.allclose(derived[name], other[1][name], rtol=1e-10, atol=1e-12), name
    assert np.allclose(pipe(params), value, rtol=1e-12)


def test_the_gradient_of_a_marginalised_posterior_on_an_external_calculator():
    """The gradient of a posterior with solved parameters over an external cosmology is that over a JAX cosmology, to the precision of the
    finite differences of omega_m and z, which feed the external one: the posterior runs the stage-i pre-pass of its likelihood graph
    outside that graph's custom JVP, and its own graph differentiates them by finite differences."""
    params = _tracer_params([0, 1])
    gradient = jax.grad(_marginalised_tracers_posterior(Cosmology))(params)
    expected = jax.grad(_marginalised_tracers_posterior(_Growth))(params)
    for name in params:
        assert np.allclose(gradient[name], expected[name], rtol=1e-4), name


def test_an_external_calculator_reads_a_parameter_computed_by_an_expression():
    """An external calculator reading a parameter computed by its expression (derived='2 * a') is handed its value, eagerly and jitted,
    and the derivative through the expression is taken by finite differences."""
    a = Parameter('a', value=1.)
    graph = build(_Square(Parameter('x', derived='2 * a', depends={'a': a})))
    assert np.allclose(graph({'a': 1.5}), 9.)
    assert np.allclose(jax.jit(graph)({'a': 1.5}), 9.)
    assert np.allclose(jax.grad(graph)({'a': 1.5})['a'], 12., rtol=1e-6)


class _ExternalSquareWriter(_Square):
    """_Square computing a parameter (derived=self), which a calculator evaluated outside JAX cannot write back."""

    def __init__(self, x):
        super().__init__(x)
        self.square_param = Parameter('square_param', value=0., derived=self)


def test_an_external_calculator_computing_a_parameter_raises():
    with pytest.raises(ValueError, match='evaluated outside JAX, which cannot write'):
        build(_ExternalSquareWriter(Parameter('x', value=1.)))


def test_two_calculators_computing_one_output_raise():
    """Two calculators holding one output (derived=True, as sigma8) would leave the value of whichever ran last: the build raises."""
    omega_m = Parameter('omega_m', value=0.3)
    with pytest.raises(ValueError, match='computed by several calculators'):
        build(SumLikelihood([_Sigma8Likelihood(_Amplitude(omega_m)), _Sigma8Likelihood(_Amplitude(omega_m))]))


def test_a_graph_nobody_refers_to_is_collected_at_once():
    """A graph holds no reference cycle: once nobody refers to it, it is freed at once (without the garbage collector), after eager, jitted
    and differentiated calls. It so leaves the sets owning its nodes, where the next build over them would supersede it and advance the
    settings version for nothing."""
    import gc
    import weakref
    gc.disable()
    try:
        for make in [lambda: _make_nodes()[-1], lambda: _PeakValue(_NumpyPeak(Parameter('x', value=1.)))]:
            graph = build(make())
            point = {param.name: param.value for param in graph.params}
            graph(point)
            jax.jit(graph)(point)
            jax.grad(graph)(point)
            reference = weakref.ref(graph)
            del graph
            assert reference() is None
    finally:
        gc.enable()


@pytest.mark.parametrize('point', [0.005, 0.995])
def test_finite_differences_near_a_prior_bound(point):
    """An external calculator is differentiated by finite differences. Within a step of a hard prior bound the stencil is moved inside
    the limits; the derivative is still the one at the point evaluated (exact for a quadratic), not at the moved stencil's centre."""
    x = Parameter('x', value=0.5, prior=dict(limits=[0., 1.]), fd=dict(eps=1e-2))
    graph = build(_Square(x))
    gradient = jax.grad(lambda values: graph(values))({'x': point})
    assert np.allclose(gradient['x'], 2. * point, rtol=1e-8, atol=0.)


class _CountedCosmology(Calculator):
    """Non-JAX, as CAMB: h^2, counting its runs."""
    _is_external = True
    runs = 0

    def __init__(self, h):
        self.h = h

    def __call__(self):
        _CountedCosmology.runs += 1
        self.square = np.array(self.h ** 2)

    def tree_flatten(self):
        return [self.square], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.square, = children
        return obj


class _NativeCosmology(_CountedCosmology):
    """The same in JAX: the reference."""
    _is_external = False

    def __call__(self):
        self.square = self.h ** 2


class _SolvedOffset(GaussianLikelihood):
    """h^2 plus an offset solved analytically, against five points."""

    def __init__(self, cosmology):
        self.cosmology = cosmology
        self.offset = Parameter('offset', value=0., derived='marg', prior=dict(dist='norm', loc=0., scale=1.))
        self.flatdata = jnp.linspace(0.4, 0.6, 5)
        self.precision = jnp.eye(5) / 0.01

    def __call__(self):
        self.flattheory = self.cosmology.square + self.offset * jnp.ones(5)
        return super().__call__()


class _UnsolvedSquare(GaussianLikelihood):
    """h^2 against one point, with no solved parameter."""

    def __init__(self, cosmology):
        self.cosmology = cosmology
        self.flatdata = jnp.asarray([0.5])
        self.precision = jnp.eye(1) / 0.01

    def __call__(self):
        self.flattheory = jnp.atleast_1d(self.cosmology.square)
        return super().__call__()


class _NonGaussianSquare(Likelihood):
    """A Laplace log-density in h^2, and a derived parameter computed from it."""

    def __init__(self, cosmology):
        self.cosmology = cosmology
        self.twice = Parameter('twice', derived=True)

    def __call__(self):
        self.twice.value = 2. * self.cosmology.square
        self.logpdf = -jnp.abs(self.cosmology.square - 0.5) / 0.1
        return self.logpdf


@pytest.mark.parametrize('transform', ['eager', 'jit'])
def test_an_external_provider_runs_once_per_marginalised_evaluation(transform):
    """A non-JAX calculator (CAMB) read by a component with a parameter solved analytically and by components without: it runs once per
    evaluation of the posterior, not once more per component without one; the posterior and the derived parameters are those of the
    same calculator in JAX."""
    def make(cosmology_cls):
        cosmology = cosmology_cls(Parameter('h', value=0.7, prior=dict(limits=[0.5, 0.9])))
        return build(Posterior(SumLikelihood(_SolvedOffset(cosmology), _UnsolvedSquare(cosmology), _NonGaussianSquare(cosmology))))

    posterior, reference = make(_CountedCosmology), make(_NativeCosmology)
    function = lambda values: posterior(values, return_derived=True)
    if transform == 'jit':
        function = jax.jit(function)
    function({'h': 0.7})
    for h in [0.71, 0.72]:
        _CountedCosmology.runs = 0
        value, derived = function({'h': h})
        expected, expected_derived = reference({'h': h}, return_derived=True)
        assert np.allclose(value, expected, rtol=1e-12, atol=0.)
        assert np.allclose(derived['twice'], expected_derived['twice'], rtol=1e-12, atol=0.)
        assert _CountedCosmology.runs == 1


class _Exponential(Calculator):
    """A cosmology: a spectrum, and a derived quantity computed with it, as sigma8."""

    def __init__(self, h):
        self.h = h
        self.scale = Parameter('scale', derived=True)

    def __call__(self):
        self.pk = jnp.exp(10. * self.h) * jnp.ones(5)
        self.scale.value = jnp.exp(10. * self.h)

    def tree_flatten(self):
        return [self.pk], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.pk, = children
        return obj


class _Doubled(Calculator):
    """A pt reading the cosmology: emulated, it carries the cosmology's derived quantity."""

    def __init__(self, cosmology):
        self.cosmology = cosmology

    def __call__(self):
        self.pk = 2. * self.cosmology.pk

    def tree_flatten(self):
        return [self.pk], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.pk, = children
        return obj


class _OffsetOnDoubled(GaussianLikelihood):
    """The pt's spectrum plus an offset solved analytically, against five points."""

    def __init__(self, pt):
        self.pt = pt
        self.offset = Parameter('offset', value=0., derived='marg', prior=dict(dist='norm', loc=0., scale=1.))
        self.flatdata = jnp.full(5, 2. * np.exp(7.))
        self.precision = jnp.eye(5)

    def __call__(self):
        self.flattheory = self.pt.pk + self.offset * jnp.ones(5)
        return super().__call__()


class _ReadsExponential(Likelihood):
    """Another probe of the cosmology, evaluated exactly (the CMB beside an emulated pt)."""

    def __init__(self, cosmology):
        self.cosmology = cosmology

    def __call__(self):
        self.logpdf = -1e-6 * jnp.sum(self.cosmology.pk)
        return self.logpdf


@pytest.mark.parametrize('transform', ['eager', 'jit'])
def test_an_emulator_leaves_a_derived_quantity_to_its_calculator_in_every_view(transform):
    """An emulated pt carries its cosmology's derived quantity (sigma8), and writes it only when the cosmology is not evaluated in the
    graph. Beside the exact cosmology (a CMB likelihood), the posterior reports the cosmology's value, also with a parameter solved
    analytically: the views the posterior builds over a part of the graph, without the cosmology, do not decide it for the whole."""
    from desilike.emulators import Emulator, Space

    h = Parameter('h', value=0.7, prior=dict(limits=[0.6, 0.8]))
    emulator = Emulator(_Doubled(_Exponential(h)), Space(bounds={'h': (0.6, 0.8)}))
    emulator.train(budget=3)
    # the emulated quantity is not the cosmology's, which tells them apart
    assert not np.allclose(emulator.predict(h=0.73)['derived.scale'], np.exp(7.3), rtol=1e-6, atol=0.)
    pt = emulator.to_calculator()
    posterior = build(Posterior(SumLikelihood(_ReadsExponential(_Exponential(h)), _OffsetOnDoubled(pt))))
    function = lambda values: posterior(values, return_derived=True)
    if transform == 'jit':
        function = jax.jit(function)
    for value in [0.73, 0.66]:
        _, derived = function({'h': value})
        assert np.allclose(derived['scale'], np.exp(10. * value), rtol=1e-10, atol=0.)


class _CountedTheory(GaussianLikelihood):
    """b h^2 against three points, counting its evaluations."""
    calls = 0

    def __init__(self, cosmology):
        self.cosmology = cosmology
        self.b = Parameter('b', value=1., prior=dict(limits=[0., 2.]))
        self.flatdata = jnp.asarray([0.4, 0.5, 0.6])
        self.precision = jnp.eye(3) / 0.01

    def __call__(self):
        _CountedTheory.calls += 1
        self.flattheory = self.b * self.cosmology.square * jnp.ones(3)
        return super().__call__()


@pytest.mark.parametrize('cosmology_cls', [_NativeCosmology, _CountedCosmology], ids=['jax', 'external'])
def test_a_gradient_traces_the_graph_once(cosmology_cls):
    """The value and gradient of a built graph in JAX (what a sampler asks for) trace its calculators once: the value and the derivative
    come out of one trace, not one each. With a parameter read by a non-JAX calculator (CAMB), the value comes from a trace of its own, which
    a second derivative differentiates by finite differences."""
    graph = build(_CountedTheory(cosmology_cls(Parameter('h', value=0.7, prior=dict(limits=[0.5, 0.9])))))
    _CountedTheory.calls = 0
    value, gradient = jax.value_and_grad(lambda b: graph({'h': 0.7, 'b': b}))(1.1)
    assert _CountedTheory.calls == (2 if cosmology_cls._is_external else 1)
    residual = np.array([0.4, 0.5, 0.6]) - 1.1 * 0.49
    assert np.allclose(value, graph({'h': 0.7, 'b': 1.1}), rtol=1e-12, atol=0.)
    assert np.allclose(gradient, np.sum(residual) * 0.49 / 0.01, rtol=1e-10, atol=0.)


def test_explain_says_what_the_build_decided():
    """explain() lists the sampled, fixed, solved and computed parameters, who computes each, and the calculators in the order they run,
    the snapped ones as one call; inside override, the overridden state; and that a graph invalidated since its build is stale."""
    from desilike import explain
    from desilike.context import override

    def sections(text):
        """{first word of a heading line: the indented lines under it, joined}"""
        blocks, heading = {}, None
        for line in text.splitlines():
            if line.startswith('    '):
                blocks[heading] += line.strip() + '\n'
            elif not line.startswith(' '):
                heading = line.split(' ')[0].rstrip(':,')
                blocks[heading] = ''
        return blocks

    posterior = _reparameterized_posterior('expression')
    with pytest.raises(TypeError, match='build'):
        explain(posterior)
    pipe = build(posterior)
    text = explain(pipe)
    print(text)
    blocks = sections(text)
    assert text.splitlines()[0].endswith('snap on')
    assert blocks['sampled'].split() == ['snp1,', 'snp2']
    for name in ['alpha_0p1', 'alpha_1p1', 'alpha_0p2', 'alpha_1p2']:
        assert f'{name} (marg)' in blocks['solved']
    assert 'omega_m = 0.3' in blocks['fixed'] and 'snp1' not in blocks['fixed']
    assert "alpha_01: expression 'alpha_0p / growth.growth_factor'" in blocks['computed']
    assert 'sn1: by reparameterize' in blocks['computed'] and 'loglikelihood' in blocks['computed']
    assert '2 x _SnapPT, as one vmapped call (snap)' in blocks['calculators']

    with override(pipe, fixed={'snp1': True}, solved={'alpha_0p1': 'best'}, snap=False):
        text = explain(pipe)
    print(text)
    blocks = sections(text)
    assert text.splitlines()[0].endswith('snap off') and 'vmapped' not in text
    assert blocks['sampled'].split() == ['snp2'] and 'snp1 = ' in blocks['fixed'] and 'alpha_0p1 (best)' in blocks['solved']

    get_params(posterior)['snp2'].update(prior=dict(dist='norm', loc=0., scale=2.))
    assert 'snp2 was updated' in explain(pipe).splitlines()[1]


class _SnapAtRedshift(Calculator):
    """power = A * k / (1 + z)^2, with the redshift in its tree_flatten aux, so that only those at one redshift run together."""

    def snap_flatten(self):
        return (), ()

    def __init__(self, A, z):
        self.A = A
        self.z = z

    def __call__(self):
        self.power = self.A * K / (1. + self.z) ** 2
        return self.power

    def tree_flatten(self):
        return [self.power], {'z': self.z}

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.power, obj.z = children[0], aux['z']
        return obj


class _SnapTotal(Calculator):
    """total = sum of the powers of the terms."""

    def __init__(self, terms):
        self.terms = terms

    def __call__(self):
        self.total = sum(jnp.sum(term.power) for term in self.terms)
        return self.total

    def tree_flatten(self):
        return [self.total], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.total = children[0]
        return obj


def test_explain_says_why_calculators_of_one_kind_run_apart():
    """explain() lists the calculators of one kind that snap but run in several calls, with where the aux data of each call first differs
    from the first call's; and the snap errors name that place. Aux data compare as JAX compares them (``==``), arrays by their values:
    a function or an object defining no ``==`` is equal to itself only."""
    from desilike import explain
    from desilike.context import override
    from desilike.graph import _snap_difference

    terms = [_SnapAtRedshift(A=Parameter(f'A{term_idx:d}', value=1.), z=z) for term_idx, z in enumerate([0.5, 0.5, 1.1])]
    graph = build(_SnapTotal(terms=terms))
    text = explain(graph)
    print(text)
    assert '2 x _SnapAtRedshift, as one vmapped call (snap)' in text
    assert '_SnapAtRedshift: 3 in 2 calls (2 + 1)' in text
    assert "_SnapAtRedshift members have different tree_flatten aux data (output grids, options), at aux['z']: 0.5 != 1.1" in text
    with override(graph, snap=False):
        assert 'snap apart' not in explain(graph)
    assert 'snap apart' not in explain(build(_SnapTotal(terms=terms[:2])))

    assert _snap_difference({'k': np.ones(3), 'ells': (0, 2)}, {'k': np.ones(3), 'ells': (0, 2)}) is None
    assert _snap_difference({'k': np.ones(3)}, {'k': np.ones(4)}) == "['k']: shapes (3,) != (4,)"
    assert _snap_difference({'k': np.ones(3)}, {'k': 2. * np.ones(3)}) == "['k']: arrays of shape (3,) with different values"
    assert _snap_difference({'ells': (0, 2)}, {'ells': (0, 4)}) == "['ells'][1]: 2 != 4"
    assert _snap_difference({'ells': (0, 2)}, {'mode': 'x'}) == ": keys ['ells'] != ['mode']"
    assert _snap_difference(np.float64(0.5), 0.5) is None
    assert _snap_difference((np.ones(3), 'x'), (np.ones(3), 'x')) is None
    assert _snap_difference([object()], [object()]).startswith('[0]: <object objec')
    assert _snap_difference(lambda: 1., lambda: 1.).startswith(': <function')


def test_replace_and_share_params_make_the_graphs_built_before_stale():
    """replace and share_params edit the tree under the graphs built over it: those refuse to run, as after an update, and say what
    edited it and where. An edit that changes nothing, and a copy (the framework's own rebinding), leave them running."""
    from desilike.base import replace, share_params
    growth = _Growth(omega_m=Parameter('omega_m', value=0.3), z=Parameter('z', value=0.5))
    alpha_kwargs = [[dict(value=0.5, prior=dict(limits=[-2., 2.])), dict(value=0.1, prior=dict(limits=[-2., 2.]))]] * 2
    pts, _tracers, observables = _tracer_observables(growth, [0, 1], alpha_kwargs)
    observable = observables[0]
    params = {'alpha_01': 0.5, 'alpha_11': 0.1}
    graph = build(observable)
    reference = graph(params)

    replace(observable, lambda node: False, growth)     # matches nothing
    share_params([observable])                          # every name is held by one object already
    copy(observable)
    assert np.allclose(graph(params), reference, rtol=1e-12, atol=0.)

    other_pt = _SnapPT(growth=growth, A=Parameter('A1', value=2.), ns=Parameter('ns1', value=0.96))
    share_params([other_pt, observable], names=['A1'])  # the pt of observable now reads other_pt's A1
    with pytest.raises(RuntimeError, match=r'no longer valid: _SnapPT was edited by share_params at test_base\.py'):
        graph(params)
    graph = build(observable)
    assert not np.allclose(graph(params), reference)

    replace(observable, observable.theory.pt, pts[1])   # the tracer now reads the pt of the other tracer
    with pytest.raises(RuntimeError, match=r'no longer valid: _SnapTracer was edited by replace at test_base\.py'):
        graph(params)
    assert np.isfinite(build(observable)(params))


def test_numpy_arrays_combine_with_parameters_under_jit():
    """numpy meeting a Variable (``k ** tilt``, k a numpy array, ``np.exp(tilt)``) applies the operation to its value, with jax.numpy
    when traced, rather than converting the traced value to numpy: the same value eagerly, under jit, and its gradient; on numpy values
    (a chain's columns), numpy results."""

    class PowerLaw(Calculator):

        def __init__(self, tilt):
            self.tilt = tilt

        def __post_init__(self, tilt):
            self.k = np.linspace(1., 2., 3)

        def __call__(self):
            self.power = (self.k ** self.tilt + self.k * self.tilt - self.k / self.tilt + (self.k - self.tilt) + (self.k + self.tilt)
                          + np.exp(self.tilt) + jnp.where(self.k < self.tilt, 0., 1.))
            return jnp.sum(self.power)

        def tree_flatten(self):
            return [self.power], None

        @classmethod
        def tree_unflatten(cls, aux, children):
            obj = object.__new__(cls)
            obj.power = children[0]
            return obj

    k, tilt = np.linspace(1., 2., 3), 0.5
    graph = build(PowerLaw(Parameter('tilt', value=1., prior=dict(limits=[0., 2.]))))
    expected = np.sum(k ** tilt + k * tilt - k / tilt + 2. * k + np.exp(tilt) + 1.)
    assert np.allclose(graph({'tilt': tilt}), expected, rtol=1e-12, atol=0.)
    assert np.allclose(jax.jit(graph)({'tilt': tilt}), expected, rtol=1e-12, atol=0.)
    expected_gradient = np.sum(np.log(k) * k ** tilt + k + k / tilt**2 + np.exp(tilt))
    assert np.allclose(jax.grad(graph)({'tilt': tilt})['tilt'], expected_gradient, rtol=1e-12, atol=0.)
    for variable in [Parameter('tilt', value=1.), Variable('logposterior', value=np.array([0., -1.]))]:
        assert np.allclose(np.ones(2) * variable, variable._value) and np.allclose(np.asarray(variable), variable._value)
        assert np.allclose(np.exp(variable), np.exp(np.asarray(variable._value)))
    column = Variable('logposterior', value=np.array([0., -np.inf]))   # a chain's column: numpy values, numpy results
    assert isinstance(np.exp(column), np.ndarray) and np.isfinite(column).tolist() == [True, False]


def test_a_posterior_graph_refuses_under_its_own_name_after_an_update_under_its_likelihood():
    """An update of a calculator under the likelihood invalidates the likelihood's graph, which the Posterior runs: the Posterior's graph
    refuses, under its own name, and explain() says it is stale."""
    from desilike import explain
    growth = _Growth(omega_m=Parameter('omega_m', value=0.3), z=Parameter('z', value=0.5))
    alpha_kwargs = [[dict(value=0.5, prior=dict(limits=[-2., 2.])), dict(value=0.1, prior=dict(limits=[-2., 2.]))]] * 2
    _pts, tracers, observables = _tracer_observables(growth, [0, 1], alpha_kwargs)
    graph = build(Posterior(SumLikelihood(observables)))
    params = {'alpha_01': 0.5, 'alpha_11': 0.1, 'alpha_02': 0.5, 'alpha_12': 0.1}
    assert np.isfinite(graph(params))
    tracers[0].update(shot=0.2)
    with pytest.raises(RuntimeError, match=r'Posterior graph is no longer valid: _SnapTracer was reconfigured at test_base\.py'):
        graph(params)
    assert 'stale, refuses to run: _SnapTracer was reconfigured' in explain(graph)
