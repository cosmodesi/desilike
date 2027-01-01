"""Tests for full-shape theories."""

import numpy as np
import jax
import pytest



# ── helpers ───────────────────────────────────────────────────────────────────

def _check(result, name=''):
    arr = np.asarray(result)
    assert arr.ndim == 2, f"{name}: expected 2-D result, got shape {arr.shape}"
    assert arr.shape[0] > 0 and arr.shape[1] > 0, f"{name}: empty result"
    assert np.isfinite(arr).all(), f"{name}: non-finite values"


def _time(fn):
    """Return the wall-clock time (seconds) to call *fn* once."""
    import time
    start = time.perf_counter()
    fn()
    return time.perf_counter() - start


def _direct_template(**kw):
    from desilike.theories.galaxy_clustering import DirectSpectrum2Template
    return DirectSpectrum2Template(engine='eisenstein_hu', **kw)


def _training_violation(theory, name=None):
    """Value of a training-range Constraint of *theory*'s graph at the last call: the single one, or
    the one whose basename is *name* (the cosmology may declare its own, e.g. ``ace_range``)."""
    from desilike.base import get_params
    constraints = list(get_params(theory, filter='constraint'))
    if name is not None:
        constraints = [constraint for constraint in constraints if constraint.basename == name]
    assert len(constraints) == 1, constraints
    return float(np.asarray(constraints[0].value))


def _compile(theory):
    """Compile *theory* **once** and return a reusable runner.

    Calling ``run(**overrides)`` evaluates the pipeline at the theory's default
    parameter values updated with *overrides*, reusing the same compiled
    pipeline -- so a given theory instance is compiled a single time, and
    several features (shape, finiteness, parameter sensitivity) can be checked
    from a minimal number of evaluations. The return value is the pipeline
    output; side-effect attributes (e.g. ``theory.table``) are populated too.

    Passing ``_jit=True`` runs the same call through a ``jax.jit``-compiled
    version of the pipeline instead (built lazily, once, on first use) -- this
    catches tracer-incompatible code (e.g. stray ``np.*`` calls on traced
    values) that only surfaces under tracing.
    """
    from desilike.base import build, get_params
    pipe = build(theory)
    defaults = {par.name: par._value for par in get_params(theory)}
    pipe_jit = {}  # lazy cache, built on first _jit=True call

    def run(_jit=False, **overrides):
        if _jit:
            if 'pipe' not in pipe_jit:
                pipe_jit['pipe'] = jax.jit(pipe)
            return np.asarray(pipe_jit['pipe']({**defaults, **overrides}))
        return np.asarray(pipe({**defaults, **overrides}))

    return run


# Training costs one full PT evaluation per finite-difference node, ~(2 * ndim + 1) of them, so
# the box dimension sets what the `test_emulated` methods cost -- a third of this suite's runtime.
# `_check_emulator` only ever shifts a BIAS parameter, which is downstream of the emulator, so no
# assertion here evaluates it off-centre along a box axis.  Two axes keep the multi-parameter
# plumbing under test at a bit under half the cost; `max_axes=None` asks for the full box, which
# the Kaiser case still does.  A COUNT, not a list of names: which parameters are varied depends
# on the template, so naming them fits one case and raises on the next.
# NOTE: test_full_shape_emulated.py carries its own copy of this helper; keep the two in step.
_EMU_MAX_AXES = 2


def _fd_box(calculator, width=3., max_axes=_EMU_MAX_AXES):
    """A box `value +- width * fd.eps` per varied parameter.

    The legacy TaylorEmulator expanded about the centre with those same FD steps, so this keeps
    the emulated region comparable.  NOT the `ref` box: these parameters have none, and the
    prior is far too wide to evaluate.

    *max_axes* caps how many varied parameters the box spans, taking them in name order so the
    choice is reproducible (``None`` keeps every one).  A parameter left out is frozen at its
    trained value, which `_check_emulator` accounts for.
    """
    from desilike.base import build
    limits = {}
    for param in build(calculator).params:
        # VARIED only.  A fixed parameter does not move, so emulating over it buys nothing and
        # costs an axis -- 11 axes instead of 5 for a FOLPS pt -- and it is how the box came to
        # ask for a negative neutrino mass: m_ncdm is fixed, with a leftover fd step.
        if param.derived or not getattr(param, 'varied', True):
            continue
        value = float(np.sum(np.atleast_1d(param.value)))
        eps = getattr(getattr(param, 'fd', None), 'eps', None) or max(abs(value), 1.) * 0.02
        low, high = value - width * eps, value + width * eps
        # A varied parameter sitting AT a prior edge is still possible; skip it rather than clip.
        # `differentiate` handles the same situation by shifting its stencil inside the prior and
        # keeping the expansion centre put, which a Taylor expansion can do and a collocation grid
        # cannot: shifting the box moves its midpoint off the parameter value, and the midpoint is
        # the node `_check` asserts the emulator is exact at.
        bounds = getattr(getattr(param, 'prior', None), 'limits', None)
        if bounds is not None and np.isfinite(bounds).all() and (low < float(bounds[0]) or high > float(bounds[1])):
            continue
        limits[param.name] = (low, high)
    if max_axes is not None:
        if not limits:
            raise ValueError(f'{calculator} has no varied parameter to emulate over')
        limits = {name: limits[name] for name in sorted(limits)[:max_axes]}
    return limits


def _emulate(theory, inner_pt=None, max_axes=_EMU_MAX_AXES):
    """Emulate ``inner_pt`` (default: ``theory.pt``), replace it in-place, return compiled pipeline."""
    from desilike import build
    from desilike.base import replace
    from desilike.emulators import Emulator, Space
    if inner_pt is None:
        inner_pt = theory.pt
    emu = Emulator(inner_pt, Space(bounds=_fd_box(inner_pt, max_axes=max_axes)))
    emu.train(budget=1, verbose=False)
    replace(theory, inner_pt, emu.to_calculator(inner_pt))
    return build(theory)


def _check_emulator(pipe_exact, pipe_emu, shift_param, reldiff_tol=0.10):
    """Center: exact match (atol=1e-8). Shifted by 5 %: relative error < tol."""
    center = {p.name: p.value for p in pipe_exact.params}

    def _call(pipe, values):
        # The emulated pipeline may expose fewer parameters than the exact one: `_fd_box` skips
        # any parameter sitting at a prior edge, and one so skipped is frozen inside the
        # emulator.  A pipeline rejects a name it does not have, so each is given its own subset.
        return np.asarray(pipe({name: value for name, value in values.items() if name in pipe.params}))

    # rtol as well as atol: "exact at the centre" means to MACHINE precision, and an
    # absolute-only tolerance says something different at every scale.
    np.testing.assert_allclose(_call(pipe_emu, center), _call(pipe_exact, center),
                               atol=1e-8, rtol=1e-10,
                               err_msg='emulator mismatch at expansion center')
    if shift_param in center:
        shifted = {**center, shift_param: center[shift_param] * 1.05}
        exact_s = _call(pipe_exact, shifted)
        emu_s = _call(pipe_emu, shifted)
        reldiff = float(np.max(np.abs(emu_s - exact_s) / (np.abs(exact_s) + 1e-30)))
        assert reldiff < reldiff_tol, f'[{shift_param}+5%] max reldiff={reldiff:.3f} > {reldiff_tol}'


def _check_sensitivity(run, baseline, name, rtol=1e-6, atol=1e-8, **params_overrides):
    """Assert each param in *params_overrides* individually moves the output away from *baseline*.

    Each param is tested independently: the pipeline is called with only that param shifted,
    so a single failing param is reported cleanly. Also re-evaluates under ``jax.jit`` for each
    and checks agreement with eager, catching tracer-incompatible code paths. *rtol*/*atol*
    default to a tight bit-for-bit-ish bound; loosen for genuinely-compiled (non pure_callback)
    pipelines chaining many GP/spline ops, where jit's XLA fusion can legitimately reorder
    floating-point operations relative to eager dispatch (e.g. COMET, ~1e-6 ULP-level noise).
    """
    for param_name, value in params_overrides.items():
        result = run(**{param_name: value})
        assert not np.allclose(baseline, result), f"{name}: result invariant to {param_name}"
        jit_result = run(_jit=True, **{param_name: value})
        np.testing.assert_allclose(jit_result, result, rtol=rtol, atol=atol,
                                   err_msg=f"{name}: jit result differs from eager for {param_name}")


# ── snap ──────────────────────────────────────────────────────────────────────

_SNAP_K = np.linspace(0.02, 0.2, 10)
_SNAP_S = np.linspace(30., 150., 13)
# The two tracers of the snap tests and their redshifts.
_SNAP_REDSHIFTS = {'LRG1': 0.5, 'ELG1': 1.1}


def _snap_smearing_kernel(kmu, vsmear):
    """A redshift smearing kernel of one parameter, declared on it (``params``) on first use by `_snap_smearing`."""
    return jax.numpy.exp(-jax.numpy.abs(kmu) * vsmear)


def _snap_smearing(tracer):
    """A redshift smearing of one parameter, with the same kernel function for every tracer: the snap aux data compare as JAX compares
    aux data, a function equal to itself only. Each tracer has a parameter of its own, cloned from the kernel's declaration."""
    from desilike.parameter import Parameter
    from desilike.theories.galaxy_clustering.full_shape import RedshiftSmearing

    if not hasattr(_snap_smearing_kernel, 'params'):
        _snap_smearing_kernel.params = Parameter('vsmear', value=1., prior=dict(limits=[0., 20.]))
    return RedshiftSmearing(fun=_snap_smearing_kernel, tracers=tracer)


# The theory of each tracer from (module, tracer, template, stochastic settings), and the classes expected to run as snap groups.
_SNAP_CASES = {
    'kaiser': (lambda module, tracer, template, settings: module.KaiserTracerSpectrum2Poles(k=_SNAP_K, template=template, nbar=settings['nbar'],
                                                                                            tracers=tracer),
               ['KaiserTracerSpectrum2Poles', 'KaiserPTSpectrum2Poles']),
    'kaiser_correlation': (lambda module, tracer, template, settings: module.KaiserTracerCorrelation2Poles(s=_SNAP_S, template=template, nbar=settings['nbar'],
                                                                                                          tracers=tracer),
                           ['KaiserTracerCorrelation2Poles', 'KaiserTracerSpectrum2Poles', 'KaiserPTSpectrum2Poles']),
    'tns': (lambda module, tracer, template, settings: module.TNSTracerSpectrum2Poles(k=_SNAP_K, template=template, nbar=settings['nbar'], tracers=tracer),
            ['TNSTracerSpectrum2Poles', 'TNSPTSpectrum2Poles']),
    'tns_correlation': (lambda module, tracer, template, settings: module.TNSTracerCorrelation2Poles(s=_SNAP_S, template=template, nbar=settings['nbar'],
                                                                                                    tracers=tracer),
                        ['TNSTracerCorrelation2Poles', 'TNSTracerSpectrum2Poles', 'TNSPTSpectrum2Poles']),
    'lpt': (lambda module, tracer, template, settings: module.LPTVelocileptorsTracerSpectrum2Poles(k=_SNAP_K, template=template, tracers=tracer, **settings),
            ['LPTVelocileptorsTracerSpectrum2Poles', 'LPTVelocileptorsPTSpectrum2Poles']),
    'lpt_rsd_table': (lambda module, tracer, template, settings: module.LPTVelocileptorsTracerSpectrum2Poles(
                          k=_SNAP_K, pt=module.LPTVelocileptorsRSDTablePTSpectrum2Poles(template=template), tracers=tracer, **settings),
                      ['LPTVelocileptorsTracerSpectrum2Poles', 'LPTVelocileptorsRSDTablePTSpectrum2Poles']),
    'lpt_correlation': (lambda module, tracer, template, settings: module.LPTVelocileptorsTracerCorrelation2Poles(s=_SNAP_S, template=template,
                                                                                                                  tracers=tracer, **settings),
                        ['LPTVelocileptorsTracerCorrelation2Poles', 'LPTVelocileptorsTracerSpectrum2Poles', 'LPTVelocileptorsPTSpectrum2Poles']),
    'lpt_real_space': (lambda module, tracer, template, settings: module.LPTVelocileptorsRealSpaceSpectrum(
                           pt=module.LPTVelocileptorsPTSpectrum2Poles(template=template, ells=(0,)), k=np.geomspace(0.01, 0.3, 10)),
                       ['LPTVelocileptorsRealSpaceSpectrum', 'LPTVelocileptorsPTSpectrum2Poles']),
    'rept': (lambda module, tracer, template, settings: module.REPTVelocileptorsTracerSpectrum2Poles(k=_SNAP_K, template=template, tracers=tracer, **settings),
             ['REPTVelocileptorsTracerSpectrum2Poles']),
    'rept_correlation': (lambda module, tracer, template, settings: module.REPTVelocileptorsTracerCorrelation2Poles(s=_SNAP_S, template=template,
                                                                                                                    tracers=tracer, **settings),
                         ['REPTVelocileptorsTracerCorrelation2Poles', 'REPTVelocileptorsTracerSpectrum2Poles']),
    'pybird': (lambda module, tracer, template, settings: module.PyBirdTracerSpectrum2Poles(k=_SNAP_K, template=template, tracers=tracer, **settings),
               ['PyBirdTracerSpectrum2Poles']),
    'pybird_correlation': (lambda module, tracer, template, settings: module.PyBirdTracerCorrelation2Poles(s=_SNAP_S, template=template, tracers=tracer,
                                                                                                          **settings),
                           ['PyBirdTracerCorrelation2Poles']),
    'redshift_smearing': (lambda module, tracer, template, settings: _snap_smearing(tracer), ['RedshiftSmearing']),
    'folps': (lambda module, tracer, template, settings: module.FOLPSTracerSpectrum2Poles(k=_SNAP_K, template=template, tracers=tracer, **settings),
              ['FOLPSTracerSpectrum2Poles', 'FOLPSPTSpectrum2Poles']),
    'folps_correlation': (lambda module, tracer, template, settings: module.FOLPSTracerCorrelation2Poles(s=_SNAP_S, template=template, tracers=tracer,
                                                                                                        **settings),
                          ['FOLPSTracerCorrelation2Poles', 'FOLPSTracerSpectrum2Poles', 'FOLPSPTSpectrum2Poles']),
    'folps_bispectrum': (lambda module, tracer, template, settings: module.FOLPSTracerSpectrum3Poles(k=np.column_stack([_SNAP_K] * 2), template=template,
                                                                                                    tracers=tracer, **settings),
                         ['FOLPSTracerSpectrum3Poles', 'FOLPSPTSpectrum3Poles']),
    'fkptjax': (lambda module, tracer, template, settings: module.FKPTJAXTracerSpectrum2Poles(k=_SNAP_K, template=template, tracers=tracer, **settings),
                ['FKPTJAXTracerSpectrum2Poles']),
    'fkptjax_bispectrum': (lambda module, tracer, template, settings: module.FKPTJAXTracerSpectrum3Poles(k=np.column_stack([_SNAP_K] * 2), template=template,
                                                                                                        tracers=tracer, **settings),
                           ['FKPTJAXTracerSpectrum3Poles']),
    # The standard basis: no amplitude ratio, no sigma8(z) of the cosmology.
    'jaxeffort': (lambda module, tracer, template, settings: module.JAXEffortTracerSpectrum2Poles(k=_SNAP_K, z=_SNAP_REDSHIFTS[tracer], cosmo=template.cosmo,
                                                                                                  tracers=tracer, **settings),
                  ['JAXEffortTracerSpectrum2Poles', 'JAXEffortPTSpectrum2Poles']),
    'geofptax': (lambda module, tracer, template, settings: module.GeoFPTAXTracerSpectrum3Poles(k=np.column_stack([_SNAP_K] * 2), template=template,
                                                                                               tracers=tracer, nbar=settings['nbar']),
                 ['GeoFPTAXTracerSpectrum3Poles', 'GeoFPTAXPTSpectrum2Poles']),
}


@pytest.mark.parametrize('case', list(_SNAP_CASES))
def test_snap_tracers_match_unsnapped(case):
    """Two tracers at two redshifts, with their own number densities and stochastic settings (and pts, templates), on one cosmology, run
    as one vmapped call per class in traced graphs: the snap groups form, and the value and gradient are those of the unsnapped graph."""
    from desilike.base import Likelihood, build
    from desilike.context import override
    from desilike.theories import CosmoprimoCosmology
    from desilike.theories.galaxy_clustering import DirectSpectrum2Template, full_shape
    if case.startswith('lpt'):
        # the JAX LPT lives on velocileptors' refactor-jax, not in its released versions
        pytest.importorskip('velocileptors.LPT.lpt_rsd_jax')
    if case.startswith('rept'):
        pytest.importorskip('velocileptors')
    if case.startswith('pybird'):
        # the installed pybird imports `numpy.trapz`, removed in numpy 2: its import then fails, as in TestPyBird
        pytest.importorskip('pybird.module')
    if case.startswith(('folps', 'fkptjax')):
        pytest.importorskip('folps')
    package = case.split('_')[0]
    if package in ('fkptjax', 'jaxeffort', 'geofptax'):
        pytest.importorskip(package)

    class SquaredOutputs(Likelihood):
        """Minus the sum of the squared outputs of the calculators: what reads them downstream, the roots not being snapped."""

        def __init__(self, calculators):
            self.calculators = list(calculators)

        def __call__(self):
            self.logpdf = -sum(jax.numpy.sum(leaf**2) for calculator in self.calculators for leaf in jax.tree_util.tree_leaves(calculator.tree_flatten()[0]))
            return self.logpdf

    make_theory, expected_groups = _SNAP_CASES[case]
    cosmo = CosmoprimoCosmology(engine='eisenstein_hu')
    theories = []
    for tracer, nbar in [('LRG1', 5e-4), ('ELG1', 2e-4)]:
        z = _SNAP_REDSHIFTS[tracer]
        settings = full_shape.get_physical_stochastic_settings(tracer[:3])
        settings = {'nbar': nbar, 'fsat': settings['fsat'], 'sigv': settings['sigv']}
        theories.append(make_theory(full_shape, tracer, DirectSpectrum2Template(cosmo=cosmo, z=z), settings))
    pipe = build(SquaredOutputs(theories))
    groups = {type(plan['members'][0]).__name__ for plan in pipe._snap_plans}
    assert set(expected_groups) <= groups, groups
    # The tracers' parameters (the cosmology's if they have none), different for the two tracers.
    varied = pipe.params.select(varied=True)
    names = [param.name for param in varied if param.namespace in ('LRG1', 'ELG1')] or [param.name for param in varied]
    values = {name: pipe.params[name].value + (0.1 if name.startswith('ELG1.') else 0.) for name in names}
    function = lambda values: pipe(values)
    with override(pipe, snap=False):
        reference_value = jax.jit(function)(values)
        reference_gradient = jax.jit(jax.grad(function))(values)
    assert np.allclose(jax.jit(function)(values), reference_value, rtol=1e-10, atol=0.)
    gradient = jax.jit(jax.grad(function))(values)
    for name in values:
        assert np.allclose(gradient[name], reference_gradient[name], rtol=1e-8, atol=1e-10 * np.abs(reference_value)), name


def test_fkptjax_tables_built_in_jax_match_the_eager_builder():
    """FKPTJAX builds its loop tables in JAX by default (traced, differentiated by JAX): its multipoles are those of fkptjax's eager
    builder (evaluated outside JAX) to the latter's adaptive-step truncation, at a cosmology away from the fiducial one."""
    pytest.importorskip('folps')
    pytest.importorskip('fkptjax')
    from desilike.base import build
    from desilike.theories import CosmoprimoCosmology
    from desilike.theories.galaxy_clustering import DirectSpectrum2Template, full_shape

    values = {}
    for use_jax_tables in [True, False]:
        template = DirectSpectrum2Template(cosmo=CosmoprimoCosmology(engine='eisenstein_hu'), z=0.5)
        tracer = full_shape.FKPTJAXTracerSpectrum2Poles(k=_SNAP_K, template=template, tracers='LRG1', use_jax_tables=use_jax_tables)
        graph = build(tracer)
        assert tracer.pt._is_external is not use_jax_tables
        values[use_jax_tables] = np.asarray(graph({'omega_cdm': 0.13, 'h': 0.65}))
    scale = np.max(np.abs(values[False]), axis=-1, keepdims=True)  # per multipole
    assert np.all(np.abs(values[True] - values[False]) < 5e-4 * scale)  # 6e-5 measured


def test_fkptjax_without_modified_gravity():
    """With EdS kernels in general relativity, the multipoles of fkptjax are those of folps. The kernels depend on dark energy through the cosmology.
    The calculator has no option about gravity."""
    pytest.importorskip('folps')
    pytest.importorskip('fkptjax')
    from desilike.base import build
    from desilike.theories import CosmoprimoCosmology
    from desilike.theories.galaxy_clustering import DirectSpectrum2Template, full_shape
    template = DirectSpectrum2Template(cosmo=CosmoprimoCosmology(engine='eisenstein_hu'), z=0.5)
    pts = [full_shape.FKPTJAXPTSpectrum2Poles(template=template, kernel_mode='eds_fk'), full_shape.FOLPSPTSpectrum2Poles(template=template)]
    poles = [jax.jit(build(full_shape.FOLPSTracerSpectrum2Poles(k=_SNAP_K, pt=pt, damping_method='loop+ctr', use_GTNS=True)))() for pt in pts]
    assert np.all(np.abs(poles[0] - poles[1]) < 3e-3 * np.max(np.abs(poles[1]), axis=-1, keepdims=True))  # 2e-4, 8e-4 and 1.4e-3 measured with the spectra of ebax
    # the stochastic terms and the errors on redshifts have the same effect
    options = dict(damping_method='loop+ctr', use_GTNS=True, redshift_smearing=lambda kmu: jax.numpy.exp(-(3. * kmu)**2))
    others = [jax.jit(build(full_shape.FOLPSTracerSpectrum2Poles(k=_SNAP_K, pt=pt, **options)))({'sn1': 3., 'sn4': 5.}) for pt in pts]
    changes = [np.asarray(others[index] - poles[index]) for index in range(2)]
    assert np.all(np.abs(changes[0] - changes[1]) < 1e-2 * np.max(np.abs(changes[1]), axis=-1, keepdims=True))

    pt = full_shape.FKPTJAXPTSpectrum2Poles(template=template)
    get_kernel_constants = jax.jit(build(pt, output=lambda: pt._kernel_constants))
    constants = [np.array(get_kernel_constants(values)) for values in [{}, {'w0_fld': -0.7, 'wa_fld': -1.}]]
    assert np.max(np.abs(constants[1] / constants[0] - 1.)) > 1e-4
    for cls in [full_shape.FKPTJAXPTSpectrum2Poles, full_shape.FKPTJAXTracerSpectrum2Poles, full_shape.FKPTJAXTracerSpectrum3Poles]:
        with pytest.raises(TypeError):
            cls(template=template, mg_variant='BZ')
    # options go to the calculator that declares them
    with pytest.raises(ValueError):
        full_shape.FKPTJAXTracerSpectrum3Poles(template=template, model='HS')
    for cls in [full_shape.FKPTJAXTracerSpectrum2Poles, full_shape.FKPTJAXTracerSpectrum3Poles]:
        tracer = cls(template=template, tracers='QSO1', redshift_smearing=lambda kmu: jax.numpy.exp(-kmu**2), kernel_mode='eds', nbar=2e-5)
        assert tracer.redshift_smearing is not None and tracer.pt._init[1]['kernel_mode'] == 'eds'


def test_fkptjax_with_an_excess_near_the_horizon():
    """The loops do not follow the slope of the linear spectrum at the smallest wavenumbers of the template. In this theory of gravity, the density contrast is
    up to 40 times that of general relativity near the horizon, and P(k) decreases with k at 1e-3 h/Mpc."""
    pytest.importorskip('fkptjax')
    pytest.importorskip('ebax')
    from desilike.base import build
    from desilike.theories import CosmoprimoCosmology
    from desilike.theories.galaxy_clustering import DirectSpectrum2Template, FKPTJAXPTSpectrum2Poles

    params = CosmoprimoCosmology.propose_params(engine='ebax', model='propto_omega')
    for name in ['w0_fld', 'wa_fld']:
        params[name].update(fixed=False)
    template = DirectSpectrum2Template(z=0.5, cosmo=CosmoprimoCosmology(engine='ebax', model='propto_omega', params=params))
    graph = build(FKPTJAXPTSpectrum2Poles(template=template))
    graph({'h': 0.726, 'omega_cdm': 0.129, 'n_s': 0.951, 'logA': 2.28, 'w0_fld': -0.871, 'wa_fld': -1.405, 'c_B': -0.887, 'c_M': 4.623})
    spectrum = np.asarray(graph.root.template.pk_dd)
    assert spectrum[0] > 1.2 * spectrum[10]
    k, linear, *columns = (np.asarray(column) for column in graph.root._table_w)
    mask = (k > 0.01) & (k < 0.3)
    for column in columns:
        if column.shape == k.shape:
            assert np.max(np.abs(column / linear)[mask]) < 5.  # up to 2000 with the slope of the template


@pytest.mark.parametrize('cls_name', ['FKPTJAXTracerSpectrum2Poles', 'FKPTJAXTracerSpectrum3Poles'])
def test_fkptjax_with_exchange(cls_name):
    """Without exchange of energy, and with light neutrinos, the kernels for interacting dark energy are the usual ones. An exchange changes the multipoles."""
    pytest.importorskip('folps')
    pytest.importorskip('fkptjax')
    pytest.importorskip('ebax')
    from desilike.base import build
    from desilike.theories import CosmoprimoCosmology
    from desilike.theories.galaxy_clustering import DirectSpectrum2Template, full_shape
    k = {'FKPTJAXTracerSpectrum2Poles': _SNAP_K, 'FKPTJAXTracerSpectrum3Poles': np.column_stack([[0.02, 0.06, 0.1]] * 2)}[cls_name]
    graphs = []
    for model, kernel_mode in [('interacting', 'exchange'), (None, 'fkpt')]:
        template = DirectSpectrum2Template(cosmo=CosmoprimoCosmology(engine='ebax', model=model), z=0.5)
        graphs.append(jax.jit(build(getattr(full_shape, cls_name)(k=k, template=template, kernel_mode=kernel_mode))))
    usual = graphs[1]({'m_ncdm': 1e-3})
    scale = np.max(np.abs(usual), axis=-1, keepdims=True)
    assert np.all(np.abs(graphs[0]({'m_ncdm': 1e-3, 'dark_exchange': 0.}) - usual) < 3e-4 * scale)  # 7e-5 measured
    assert np.all(np.max(np.abs(graphs[0]({'m_ncdm': 1e-3, 'dark_exchange': -0.3}) - usual), axis=-1) > 0.02 * scale[..., 0])
    # the kernels of a theory of gravity cannot be used by mistake, nor those for an exchange with a theory of gravity
    for model, kernel_mode in [('interacting', 'fkpt'), ('ndgp', 'exchange')]:
        template = DirectSpectrum2Template(cosmo=CosmoprimoCosmology(engine='ebax', model=model), z=0.5)
        with pytest.raises(NotImplementedError):
            build(getattr(full_shape, cls_name)(k=k, template=template, kernel_mode=kernel_mode))


# ── Kaiser ────────────────────────────────────────────────────────────────────

class TestKaiserPoles:

    def test_spectrum_templates(self):
        """KaiserPTSpectrum2Poles: all three templates produce correct shape and finite output."""
        from desilike.theories.galaxy_clustering import (
            KaiserPTSpectrum2Poles, BAOSpectrum2Template, ShapeFitSpectrum2Template,
        )
        k = np.linspace(0.02, 0.3, 60)
        for template in [BAOSpectrum2Template(), ShapeFitSpectrum2Template(), _direct_template()]:
            theory = KaiserPTSpectrum2Poles(k=k, template=template)
            _compile(theory)()  # __call__ returns None; output is in table['pk_dd']
            result = np.asarray(theory.table['pk_dd'])
            _check(result, 'KaiserPTSpectrum2Poles')
            assert result.shape == (len(theory.ells), len(k))

    def test_tracer_spectrum(self):
        """KaiserTracerSpectrum2Poles: shape, b1 sensitivity, and ells=(0,) edge case."""
        from desilike.theories.galaxy_clustering import KaiserTracerSpectrum2Poles
        k = np.linspace(0.02, 0.3, 60)
        theory = KaiserTracerSpectrum2Poles(k=k)
        run = _compile(theory)
        base = run()  # default params (b1 == 1.)
        _check(base, 'KaiserTracerSpectrum2Poles')
        assert base.shape == (len(theory.ells), len(k))
        _check_sensitivity(run, base, 'KaiserTracerSpectrum2Poles', b1=2.0)
        _check_sensitivity(run, base, 'KaiserTracerSpectrum2Poles', logA=2.0)
        # ells=(0,) edge case requires a fresh construction (different output shape)
        assert _compile(KaiserTracerSpectrum2Poles(k=k, ells=(0,)))().shape[0] == 1

    def test_tracer_correlation(self):
        """KaiserTracerCorrelation2Poles: shape and b1 sensitivity."""
        from desilike.theories.galaxy_clustering import KaiserTracerCorrelation2Poles
        s = np.linspace(50., 150., 50)
        theory = KaiserTracerCorrelation2Poles(s=s)
        run = _compile(theory)
        base = run()
        _check(base, 'KaiserTracerCorrelation2Poles')
        assert base.shape == (len(theory.ells), len(s))
        _check_sensitivity(run, base, 'KaiserTracerCorrelation2Poles', b1=2.0)

    def test_emulated(self):
        """KaiserPTSpectrum2Poles emulated as pt= in spectrum and correlation."""
        from desilike import build
        from desilike.base import copy
        from desilike.theories.galaxy_clustering import (
            KaiserPTSpectrum2Poles, KaiserTracerSpectrum2Poles, KaiserTracerCorrelation2Poles,
            BAOSpectrum2Template)

        k = np.linspace(0.02, 0.2, 15)
        ells = (0, 2)
        template = BAOSpectrum2Template(z=0.5, fiducial=('DESI', {'engine': 'camb'}), apmode='qparqper')

        # `copy(template)` for the emulated arm: two graphs are kept alive here, the exact one and
        # the emulated one, and a theory's constructor configures the template it is handed
        # (`template.update(k=...)`), which would leave the exact graph reading a template that
        # has been reconfigured under it. The copy shares the Parameters by name, so both arms
        # are the same function of the same values.
        pipe_exact = build(KaiserTracerSpectrum2Poles(k=k, ells=ells, template=template))
        theory_emu = KaiserTracerSpectrum2Poles(k=k, ells=ells,
                                                pt=KaiserPTSpectrum2Poles(k=k, ells=ells, template=copy(template)))
        # `max_axes=None`: the one case here that trains over EVERY varied parameter, so the
        # full-box path stays covered.  Kaiser is the cheapest PT here, which is why it carries it.
        _check_emulator(pipe_exact, _emulate(theory_emu, max_axes=None), shift_param='b1')

        s = np.linspace(50., 150., 10)
        template_s = BAOSpectrum2Template(z=0.5, fiducial=('DESI', {'engine': 'camb'}), apmode='qparqper')
        pipe_exact = build(KaiserTracerCorrelation2Poles(s=s, ells=ells, template=template_s))
        theory_emu = KaiserTracerCorrelation2Poles(s=s, ells=ells, template=copy(template_s))
        _check_emulator(pipe_exact, _emulate(theory_emu, inner_pt=theory_emu.pt.pt), shift_param='b1')


# ── TNS ───────────────────────────────────────────────────────────────────────

class TestTNSPoles:

    def test_spectrum_templates_and_param(self):
        """TNSPTSpectrum2Poles: all three templates give correct shape/finite output,
        and the first varied parameter changes the result."""
        from desilike.theories.galaxy_clustering import (
            TNSPTSpectrum2Poles, BAOSpectrum2Template, ShapeFitSpectrum2Template,
        )
        from desilike.base import get_params
        k = np.linspace(0.02, 0.3, 60)
        for template in [BAOSpectrum2Template(), ShapeFitSpectrum2Template(), _direct_template()]:
            theory = TNSPTSpectrum2Poles(k=k, template=template)
            _compile(theory)()  # __call__ returns None; output is in table['pk_dd']
            result = np.asarray(theory.table['pk_dd'])
            _check(result, 'TNSPTSpectrum2Poles')
            assert result.shape == (len(theory.ells), len(k))

        # Parameter sensitivity on the (cheap default) template, reusing one build.
        theory = TNSPTSpectrum2Poles(k=k)
        run = _compile(theory)
        param = next(iter(get_params(theory).select(fixed=False)))
        lo, hi = (float(v) for v in np.asarray(param.ref.sample(jax.random.key(0), shape=2)))
        run(**{param.name: lo})
        r0 = np.asarray(theory.table['pk_dd'])
        _check(r0, 'TNSPTSpectrum2Poles')
        if not np.isclose(lo, hi):
            run(**{param.name: hi})
            r1 = np.asarray(theory.table['pk_dd'])
            assert not np.allclose(r0, r1), f"result invariant to {param.name}"

    def test_tracer_spectrum(self):
        """TNSTracerSpectrum2Poles: shape, b1 sensitivity, and ells=(0, 2) edge case."""
        from desilike.theories.galaxy_clustering import TNSTracerSpectrum2Poles
        k = np.linspace(0.02, 0.3, 60)
        theory = TNSTracerSpectrum2Poles(k=k)
        run = _compile(theory)
        base = run()
        _check(base, 'TNSTracerSpectrum2Poles')
        assert base.shape == (len(theory.ells), len(k))
        _check_sensitivity(run, base, 'TNSTracerSpectrum2Poles', b1=2.0)
        assert _compile(TNSTracerSpectrum2Poles(k=k, ells=(0, 2)))().shape[0] == 2

    def test_tracer_correlation(self):
        """TNSTracerCorrelation2Poles: shape and finite values."""
        from desilike.theories.galaxy_clustering import TNSTracerCorrelation2Poles
        s = np.linspace(50., 150., 50)
        theory = TNSTracerCorrelation2Poles(s=s)
        result = _compile(theory)()
        _check(result, 'TNSTracerCorrelation2Poles')
        assert result.shape == (len(theory.ells), len(s))

    def test_emulated(self):
        """TNSPTSpectrum2Poles emulated as pt= in spectrum and correlation."""
        from desilike import build
        from desilike.theories.galaxy_clustering import (
            TNSPTSpectrum2Poles, TNSTracerSpectrum2Poles, TNSTracerCorrelation2Poles,
        )
        k = np.linspace(0.02, 0.3, 20)
        ells = (0, 2)

        pipe_exact = build(TNSTracerSpectrum2Poles(k=k, ells=ells))
        theory_emu = TNSTracerSpectrum2Poles(k=k, ells=ells, pt=TNSPTSpectrum2Poles(k=k, ells=ells))
        _check_emulator(pipe_exact, _emulate(theory_emu), shift_param='b1')

        s = np.linspace(50., 150., 10)
        pipe_exact = build(TNSTracerCorrelation2Poles(s=s, ells=ells))
        theory_emu = TNSTracerCorrelation2Poles(s=s, ells=ells)
        _check_emulator(pipe_exact, _emulate(theory_emu, inner_pt=theory_emu.pt.pt), shift_param='b1')


# ── LPT velocileptors ─────────────────────────────────────────────────────────

class TestLPTVelocileptors:

    @pytest.fixture(autouse=True)
    def skip_if_missing(self):
        # the JAX LPT lives on velocileptors' refactor-jax, not in its released versions
        pytest.importorskip('velocileptors.LPT.lpt_rsd_jax')

    # Dropped for now: LPTVelocileptorsPTSpectrum2Poles.table is now the stage-1 q-functions (lpt_rsd_jax), no longer (ells, k, 19).
    # def test_matter_spectrum(self):
    #     """LPTVelocileptorsPTSpectrum2Poles: table shape."""
    #     from desilike.theories.galaxy_clustering import LPTVelocileptorsPTSpectrum2Poles
    #     k = np.linspace(0.02, 0.3, 60)
    #     theory = LPTVelocileptorsPTSpectrum2Poles(k=k)
    #     _compile(theory)()
    #     assert np.asarray(theory.table).shape[0] == len(theory.ells)

    def test_tracer_spectrum(self):
        """LPTVelocileptorsTracerSpectrum2Poles: shape, parameter sensitivity and
        ells=(0, 2) edge case in both physical and standard bases (b1 is the
        user-facing parameter name in both; physical basis uses narrower priors)."""
        from desilike.theories.galaxy_clustering import LPTVelocileptorsTracerSpectrum2Poles
        k = np.linspace(0.02, 0.3, 60)

        theory = LPTVelocileptorsTracerSpectrum2Poles(k=k)  # physical basis
        run = _compile(theory)
        base = run()
        _check(base, 'LPTVelocileptorsTracer (physical)')
        assert base.shape == (len(theory.ells), len(k))
        _check_sensitivity(run, base, 'LPTVelocileptorsTracer (physical)', b1=2.0)

        theory_std = LPTVelocileptorsTracerSpectrum2Poles(k=k, prior_basis='standard')
        run_std = _compile(theory_std)
        base_std = run_std()
        _check(base_std, 'LPTVelocileptorsTracer (standard)')
        _check_sensitivity(run_std, base_std, 'LPTVelocileptorsTracer (standard)', b1=2.0)

        assert _compile(LPTVelocileptorsTracerSpectrum2Poles(k=k, ells=(0, 2)))().shape[0] == 2

    def test_tracer_presets(self):
        """LPTVelocileptorsTracerSpectrum2Poles: LRG/ELG/QSO fsat/sigv settings run."""
        from desilike.theories.galaxy_clustering import LPTVelocileptorsTracerSpectrum2Poles
        from desilike.theories.galaxy_clustering.full_shape import get_physical_stochastic_settings
        k = np.linspace(0.02, 0.3, 60)
        for tracer in ['LRG', 'ELG', 'QSO']:
            settings = get_physical_stochastic_settings(tracer)
            theory = LPTVelocileptorsTracerSpectrum2Poles(k=k, **settings)
            _check(_compile(theory)(), f'LPTVelocileptorsTracer tracer={tracer}')

    def test_tracer_correlation(self):
        """LPTVelocileptorsTracerCorrelation2Poles: shape in both bases."""
        from desilike.theories.galaxy_clustering import LPTVelocileptorsTracerCorrelation2Poles
        s = np.linspace(50., 150., 50)
        theory = LPTVelocileptorsTracerCorrelation2Poles(s=s)
        result = _compile(theory)()
        _check(result, 'LPTVelocileptorsTracerCorrelation2Poles')
        assert result.shape == (len(theory.ells), len(s))

        theory_std = LPTVelocileptorsTracerCorrelation2Poles(s=s, prior_basis='standard')
        _check(_compile(theory_std)(), 'LPTVelocileptorsTracerCorrelation2Poles (standard)')

    def test_emulated(self):
        """LPTVelocileptorsPTSpectrum2Poles emulated as pt= in spectrum and correlation."""
        from desilike import build
        from desilike.theories.galaxy_clustering import (
            LPTVelocileptorsPTSpectrum2Poles,
            LPTVelocileptorsTracerSpectrum2Poles, LPTVelocileptorsTracerCorrelation2Poles,
        )
        k = np.linspace(0.02, 0.3, 20)
        ells = (0, 2)

        pipe_exact = build(LPTVelocileptorsTracerSpectrum2Poles(k=k, ells=ells))
        theory_emu = LPTVelocileptorsTracerSpectrum2Poles(
            k=k, ells=ells, pt=LPTVelocileptorsPTSpectrum2Poles(k=k, ells=ells))
        _check_emulator(pipe_exact, _emulate(theory_emu), shift_param='b1')

        s = np.linspace(50., 150., 10)
        pipe_exact = build(LPTVelocileptorsTracerCorrelation2Poles(s=s, ells=ells))
        theory_emu = LPTVelocileptorsTracerCorrelation2Poles(s=s, ells=ells)
        _check_emulator(pipe_exact, _emulate(theory_emu, inner_pt=theory_emu.pt.pt), shift_param='b1')


# ── REPT velocileptors ────────────────────────────────────────────────────────

class TestREPTVelocileptors:

    @pytest.fixture(autouse=True)
    def skip_if_missing(self):
        pytest.importorskip('velocileptors')

    def test_matter_spectrum(self):
        """REPTVelocileptorsPTSpectrum2Poles: the stage-1 table on velocileptors' kv grid, and the (ells, k, 19) bias-term multipoles from it."""
        from desilike.theories.galaxy_clustering import REPTVelocileptorsPTSpectrum2Poles
        k = np.linspace(0.02, 0.3, 60)
        theory = REPTVelocileptorsPTSpectrum2Poles(k=k)
        _compile(theory)()
        nkv = np.asarray(theory.table['kv']).size
        assert np.asarray(theory.table['plin_nw']).shape == (nkv,)
        assert np.asarray(theory.table['fk_over_f']).shape == (nkv,)
        bias_table = np.asarray(theory.bias_table())
        assert bias_table.shape == (len(theory.ells), len(k), 19), bias_table.shape
        assert np.all(np.isfinite(bias_table))

    def test_tracer_spectrum(self):
        """REPTVelocileptorsTracerSpectrum2Poles: shape and parameter sensitivity
        in both physical and standard bases."""
        from desilike.theories.galaxy_clustering import REPTVelocileptorsTracerSpectrum2Poles
        k = np.linspace(0.02, 0.3, 60)

        theory = REPTVelocileptorsTracerSpectrum2Poles(k=k)  # physical basis
        run = _compile(theory)
        base = run()
        _check(base, 'REPTVelocileptorsTracer (physical)')
        assert base.shape == (len(theory.ells), len(k))
        _check_sensitivity(run, base, 'REPTVelocileptorsTracer (physical)', b1=2.0)

        theory_std = REPTVelocileptorsTracerSpectrum2Poles(k=k, prior_basis='standard')
        run_std = _compile(theory_std)
        base_std = run_std()
        _check(base_std, 'REPTVelocileptorsTracer (standard)')
        _check_sensitivity(run_std, base_std, 'REPTVelocileptorsTracer (standard)', b1=2.0)

    def test_fixed_template_recompute_caching(self):
        """REPTVelocileptorsTracerSpectrum2Poles + FixedSpectrum2Template, eager: varying
        only the bias parameter b1 must not re-run the external REPT PT calculator
        (its own params and deps -- FixedSpectrum2Template has none free -- are
        unchanged), only the cheap JAX bias-combination step in the Tracer.

        Note this caching is an eager-only optimization (graph.py's _run_graph skips a
        node when its own params are unchanged and no dep was called): jax.jit traces
        and re-embeds every node's pure_callback unconditionally, so a single
        jax.jit(pipe) re-runs REPT on every call regardless of which parameter changed
        -- this test therefore exercises the eager (non-jit) path specifically.
        """
        from desilike.base import build, get_params
        from desilike.theories.galaxy_clustering import REPTVelocileptorsTracerSpectrum2Poles, FixedSpectrum2Template

        k = np.linspace(0.02, 0.3, 60)
        theory = REPTVelocileptorsTracerSpectrum2Poles(k=k, template=FixedSpectrum2Template())
        pipe = build(theory)
        defaults = {p.name: p._value for p in get_params(theory)}

        base = np.asarray(pipe(defaults))  # first call: also runs REPT
        _check(base, 'REPTVelocileptorsTracer (FixedSpectrum2Template, eager, first call)')
        first_call_time = _time(lambda: pipe(defaults))  # repeat default call: nothing changed at all

        # First time a *different* b1 is seen, the (cheap) bias-combination JAX ops get
        # dispatched for that code path; REPT itself must still be skipped. Treat this as
        # a second warm-up call, then check several more b1 values are all fast.
        _time(lambda: pipe({**defaults, 'b1': 2.0}))

        times, results = [], []
        for b1 in [1.6, 2.4, 3.2]:
            results.append(np.asarray(pipe({**defaults, 'b1': b1})))
            times.append(_time(lambda b1=b1: pipe({**defaults, 'b1': b1})))

        assert not np.allclose(base, results[0]), 'result invariant to b1'
        assert max(times) < 0.3 * first_call_time, (
            f'varying only b1 took {times} (max {max(times):.3f}s), not much faster than '
            f'a repeated default-params call at {first_call_time:.3f}s -- expected the '
            f'external REPT PT calculator (unchanged params/deps) to be skipped, not re-run'
        )

    def test_tracer_correlation(self):
        """REPTVelocileptorsTracerCorrelation2Poles: shape and finite values."""
        from desilike.theories.galaxy_clustering import REPTVelocileptorsTracerCorrelation2Poles
        s = np.linspace(50., 150., 50)
        theory = REPTVelocileptorsTracerCorrelation2Poles(s=s)
        result = _compile(theory)()
        _check(result, 'REPTVelocileptorsTracerCorrelation2Poles')
        assert result.shape == (len(theory.ells), len(s))

    def test_emulated(self):
        """REPTVelocileptorsPTSpectrum2Poles emulated as pt= in spectrum and correlation."""
        from desilike import build
        from desilike.theories.galaxy_clustering import (
            REPTVelocileptorsPTSpectrum2Poles,
            REPTVelocileptorsTracerSpectrum2Poles, REPTVelocileptorsTracerCorrelation2Poles,
        )
        k = np.linspace(0.02, 0.3, 20)
        ells = (0, 2)

        pipe_exact = build(REPTVelocileptorsTracerSpectrum2Poles(k=k, ells=ells))
        theory_emu = REPTVelocileptorsTracerSpectrum2Poles(
            k=k, ells=ells, pt=REPTVelocileptorsPTSpectrum2Poles(k=k, ells=ells))
        _check_emulator(pipe_exact, _emulate(theory_emu), shift_param='b1')

        s = np.linspace(50., 150., 10)
        pipe_exact = build(REPTVelocileptorsTracerCorrelation2Poles(s=s, ells=ells))
        theory_emu = REPTVelocileptorsTracerCorrelation2Poles(s=s, ells=ells)
        _check_emulator(pipe_exact, _emulate(theory_emu, inner_pt=theory_emu.pt.pt), shift_param='b1')


# ── PyBird ────────────────────────────────────────────────────────────────────

class TestPyBird:

    @pytest.fixture(autouse=True)
    def skip_if_missing(self):
        pytest.importorskip('pybird')
        # The installed pybird imports `numpy.trapz`, removed in numpy 2 (it is `trapezoid`
        # now), so every one of these dies in pybird's own import.  Nothing on the desilike
        # side can fix that; skip until pybird is rebuilt against numpy 2.
        try:
            import pybird.module  # noqa: F401
        except ImportError as exc:
            pytest.skip(f'installed pybird is not numpy 2 compatible: {exc}')

    def test_matter_spectrum(self):
        """PyBirdPTSpectrum2Poles: runs without error."""
        from desilike.theories.galaxy_clustering import PyBirdPTSpectrum2Poles
        _compile(PyBirdPTSpectrum2Poles(k=np.linspace(0.02, 0.3, 60)))()

    def test_tracer_spectrum(self):
        """PyBirdTracerSpectrum2Poles: shape, b1 sensitivity (eftoflss),
        plus westcoast/eastcoast bases run."""
        from desilike.theories.galaxy_clustering import PyBirdTracerSpectrum2Poles
        k = np.linspace(0.02, 0.3, 60)
        theory = PyBirdTracerSpectrum2Poles(k=k)
        run = _compile(theory)
        base = run()
        _check(base, 'PyBirdTracerSpectrum2Poles')
        assert base.shape == (len(theory.ells), len(k))
        _check_sensitivity(run, base, 'PyBirdTracerSpectrum2Poles', b1=2.0)

        for prior_basis in ['westcoast', 'eastcoast']:
            theory = PyBirdTracerSpectrum2Poles(k=k, prior_basis=prior_basis)
            _check(_compile(theory)(), f'PyBirdTracerSpectrum2Poles ({prior_basis})')

    def test_tracer_correlation(self):
        """PyBirdTracerCorrelation2Poles: shape and b1 sensitivity."""
        from desilike.theories.galaxy_clustering import (
            PyBirdPTCorrelation2Poles, PyBirdTracerCorrelation2Poles,
        )
        s = np.linspace(50., 150., 50)
        _compile(PyBirdPTCorrelation2Poles(s=s))()  # smoke-test matter correlation

        theory = PyBirdTracerCorrelation2Poles(s=s)
        run = _compile(theory)
        base = run()
        _check(base, 'PyBirdTracerCorrelation2Poles')
        assert base.shape == (len(theory.ells), len(s))
        _check_sensitivity(run, base, 'PyBirdTracerCorrelation2Poles', b1=2.0)

    @pytest.mark.parametrize('name, coordinate', [('PyBirdTracerSpectrum2Poles', {'k': np.linspace(0.02, 0.2, 10)}),
                                                  ('PyBirdTracerCorrelation2Poles', {'s': np.linspace(50., 150., 11)})])
    def test_cosmology(self, name, coordinate):
        """A graph called at another cosmology, of another growth rate, gives the poles of a graph built at that cosmology."""
        from desilike import build
        from desilike.theories import CosmoprimoCosmology
        from desilike.theories.galaxy_clustering import DirectSpectrum2Template, full_shape
        poles = []
        for omega_cdm in [0.12, 0.14]:
            cosmo = CosmoprimoCosmology(engine='eisenstein_hu')
            cosmo.params['omega_cdm'].update(value=omega_cdm)
            pipe = build(getattr(full_shape, name)(template=DirectSpectrum2Template(cosmo=cosmo, z=0.5), **coordinate))
            poles.append(np.asarray(pipe({'omega_cdm': 0.14})))
        assert np.allclose(poles[0], poles[1], rtol=1e-8, atol=1e-8 * np.max(np.abs(poles[1])))

    def test_emulated(self):
        """PyBirdPTSpectrum2Poles / PyBirdPTCorrelation2Poles emulated in spectrum and correlation."""
        from desilike import build
        from desilike.theories.galaxy_clustering import (
            PyBirdPTSpectrum2Poles, PyBirdTracerSpectrum2Poles,
            PyBirdPTCorrelation2Poles, PyBirdTracerCorrelation2Poles,
        )
        k = np.linspace(0.02, 0.3, 20)
        ells = (0, 2)

        pipe_exact = build(PyBirdTracerSpectrum2Poles(k=k, ells=ells))
        theory_emu = PyBirdTracerSpectrum2Poles(k=k, ells=ells, pt=PyBirdPTSpectrum2Poles(k=k, ells=ells))
        _check_emulator(pipe_exact, _emulate(theory_emu), shift_param='b1')

        s = np.linspace(50., 150., 10)
        pipe_exact = build(PyBirdTracerCorrelation2Poles(s=s, ells=ells))
        theory_emu = PyBirdTracerCorrelation2Poles(s=s, ells=ells, pt=PyBirdPTCorrelation2Poles(s=s, ells=ells))
        _check_emulator(pipe_exact, _emulate(theory_emu), shift_param='b1')

    

# ── FOLPS ─────────────────────────────────────────────────────────────────────

class TestFOLPS:

    @pytest.fixture(autouse=True)
    def skip_if_missing(self):
        pytest.importorskip('folps')

    def test_matter_spectrum(self):
        """FOLPSPTSpectrum2Poles: table shape."""
        from desilike.theories.galaxy_clustering import FOLPSPTSpectrum2Poles
        theory = FOLPSPTSpectrum2Poles(k=np.linspace(0.02, 0.3, 60))
        _compile(theory)()
        assert np.asarray(theory.table[0]).shape[0] > 0

    def test_tracer_spectrum(self):
        """FOLPSTracerSpectrum2Poles: shape, parameter sensitivity and ells=(0, 2)
        edge case across all four prior_basis options."""
        from desilike.theories.galaxy_clustering import FOLPSTracerSpectrum2Poles
        k = np.linspace(0.02, 0.3, 60)

        # Default physical_aap basis.
        theory = FOLPSTracerSpectrum2Poles(k=k)
        run = _compile(theory)
        base = run()
        _check(base, 'FOLPSTracerSpectrum2Poles (physical_aap)')
        assert base.shape == (len(theory.ells), len(k))
        _check_sensitivity(run, base, 'FOLPSTracerSpectrum2Poles (physical_aap)', b1=2.0)

        # Standard basis (different priors, same parameter names).
        theory_std = FOLPSTracerSpectrum2Poles(k=k, prior_basis='standard')
        run_std = _compile(theory_std)
        base_std = run_std()
        _check(base_std, 'FOLPSTracerSpectrum2Poles (standard)')
        _check_sensitivity(run_std, base_std, 'FOLPSTracerSpectrum2Poles (standard)', b1=2.0)

        # Remaining physical variants.
        for prior_basis in ['physical', 'tcm_chudaykin_aap']:
            theory_pb = FOLPSTracerSpectrum2Poles(k=k, prior_basis=prior_basis)
            run_pb = _compile(theory_pb)
            base_pb = run_pb()
            _check(base_pb, f'FOLPSTracerSpectrum2Poles ({prior_basis})')
            _check_sensitivity(run_pb, base_pb, f'FOLPSTracerSpectrum2Poles ({prior_basis})', b1=2.0)

        # fsat / sigv passed directly (e.g. the output of get_physical_stochastic_settings).
        from desilike.theories.galaxy_clustering.full_shape import get_physical_stochastic_settings
        settings = get_physical_stochastic_settings('LRG')
        theory_lrg = FOLPSTracerSpectrum2Poles(k=k, prior_basis='physical_aap', **settings)
        _check(_compile(theory_lrg)(), 'FOLPSTracerSpectrum2Poles (LRG fsat/sigv)')

        assert _compile(FOLPSTracerSpectrum2Poles(k=k, ells=(0, 2)))().shape[0] == 2

    def test_use_gtns(self):
        """``use_GTNS`` controls the perturbative FoG term independently of ``damping_method``.

        ``None`` (the default) must reproduce the ``damping_method``-driven behavior exactly --
        GTNS kept for the legacy ``'loop+ctr'``, dropped for every ``'tree+...'`` method -- while
        ``True`` / ``False`` override it.  In particular ``'tree+loop+ctr'`` with ``use_GTNS=True``
        is the tree-damped, GTNS-kept convention (comet's ``VDG_infty`` structure), which no
        ``damping_method`` alone can express.
        """
        from desilike.theories.galaxy_clustering import FOLPSTracerSpectrum2Poles
        k = np.linspace(0.02, 0.3, 40)
        values = dict(b1=2.0, b2=0.5, bs=0.3, alpha0=2.0, sn0=0.5, X_FoG=4.0)

        def poles(damping_method, use_GTNS=None, damping='vdg', **overrides):
            theory = FOLPSTracerSpectrum2Poles(k=k, damping=damping, damping_method=damping_method,
                                               use_GTNS=use_GTNS)
            return np.asarray(_compile(theory)(**{**values, **overrides}))

        for damping_method in ['loop+ctr', 'tree+loop', 'tree+loop+ctr', 'tree+loop+ctr+sn']:
            implied = (damping_method == 'loop+ctr')
            default = poles(damping_method)
            np.testing.assert_allclose(poles(damping_method, use_GTNS=implied), default, rtol=1e-12, atol=0.,
                                       err_msg=f'use_GTNS=None != use_GTNS={implied} for {damping_method!r}')
            flipped = poles(damping_method, use_GTNS=not implied)
            assert np.max(np.abs(flipped - default)) / np.max(np.abs(default)) > 1e-3, \
                f'use_GTNS={not implied} did not change the model for {damping_method!r}'

        # With W = 1 (damping='lor', X_FoG=0) the damping_method is inert, so use_GTNS is the
        # only difference left between the two methods.
        undamped = dict(damping='lor', X_FoG=0.)
        np.testing.assert_allclose(poles('tree+loop+ctr', use_GTNS=True, **undamped),
                                   poles('loop+ctr', **undamped), rtol=1e-12, atol=0.,
                                   err_msg="W=1: 'tree+loop+ctr' + use_GTNS=True != 'loop+ctr'")

        for bad in ['yes', 2]:
            with pytest.raises(ValueError):
                _compile(FOLPSTracerSpectrum2Poles(k=k, use_GTNS=bad))

    def test_sn1(self):
        """The isotropic stochastic term ``sn1 * rvir**2 * k**2 / nbar`` (physical bases, rvir the host virial radius; ``sn1 * k**2 / nbar`` in the standard one).

        Off by default (fixed at 0): bit-identical to the term freed at 0. At the fiducial (q = 1) it shifts the monopole by
        exactly that amount and leaves the quadrupole and hexadecapole alone; away from it, by the mu-integral of the
        AP-distorted k^2, which reaches the quadrupole too.
        """
        from desilike.base import get_params
        from desilike.theories.galaxy_clustering import FOLPSTracerSpectrum2Poles
        from desilike.theories.galaxy_clustering.full_shape import get_physical_stochastic_settings
        k = np.linspace(0.02, 0.3, 40)
        nbar, sn1 = 3e-4, 2.
        settings = get_physical_stochastic_settings('LRG')
        assert np.isclose(settings['rvir'], 0.163 * 10**(1. / 3.) * 1.8 / (0.315 * 1.8**3 + 0.685)**(1. / 3.))
        assert np.isclose(get_physical_stochastic_settings()['rvir'], settings['rvir'])  # generic default: the LRG value

        for prior_basis, normalization in [('physical_aap', settings['rvir']**2 / nbar), ('standard', 1. / nbar)]:
            theory_off = FOLPSTracerSpectrum2Poles(k=k, ells=(0, 2, 4), nbar=nbar, prior_basis=prior_basis, **settings)
            assert get_params(theory_off)['sn1'].fixed
            poles_off = np.asarray(_compile(theory_off)())
            theory_free = FOLPSTracerSpectrum2Poles(k=k, ells=(0, 2, 4), nbar=nbar, prior_basis=prior_basis, **settings)
            for param in get_params(theory_free).select(basename='sn1'):
                param.update(fixed=False)
            run_free = _compile(theory_free)
            np.testing.assert_array_equal(np.asarray(run_free(sn1=0.)), poles_off)
            poles_on = np.asarray(run_free(sn1=sn1))
            np.testing.assert_allclose(poles_on[0] - poles_off[0], sn1 * normalization * k**2, rtol=1e-8, atol=1e-12 * np.abs(poles_off[0]).max())
            np.testing.assert_allclose(poles_on[1:], poles_off[1:], rtol=0., atol=1e-10 * np.abs(poles_off).max())

        # away from the fiducial: kap^2 = k^2 [mu^2 / qpar^2 + (1 - mu^2) / qper^2], times the volume Jacobian, which the
        # physical_aap normalisation (1 / A_AP) cancels
        theory_free = FOLPSTracerSpectrum2Poles(k=k, ells=(0, 2, 4), nbar=nbar, prior_basis='physical_aap', **settings)
        for param in get_params(theory_free).select(basename='sn1'):
            param.update(fixed=False)
        run_free = _compile(theory_free)
        names = [param.basename for param in get_params(theory_free)]
        shift = {'h': 0.72} if 'h' in names else ({'qpar': 1.03, 'qper': 0.98} if 'qpar' in names else None)
        if shift is not None:
            delta = np.asarray(run_free(sn1=sn1, **shift)) - np.asarray(run_free(sn1=0., **shift))
            qpar, qper = float(theory_free.pt.qpar), float(theory_free.pt.qper)
            assert abs(qpar - 1.) > 1e-3
            amplitude = sn1 * settings['rvir']**2 / nbar * k**2
            np.testing.assert_allclose(delta[0], amplitude * (1. / qpar**2 + 2. / qper**2) / 3., rtol=1e-8)
            np.testing.assert_allclose(delta[1], amplitude * 2. / 3. * (1. / qpar**2 - 1. / qper**2), rtol=1e-6, atol=1e-10 * amplitude.max())

    def test_tracer_correlation(self):
        """FOLPSTracerCorrelation2Poles: shape in both bases."""
        from desilike.theories.galaxy_clustering import FOLPSTracerCorrelation2Poles
        s = np.linspace(50., 150., 50)
        theory = FOLPSTracerCorrelation2Poles(s=s)
        result = _compile(theory)()
        _check(result, 'FOLPSTracerCorrelation2Poles')
        assert result.shape == (len(theory.ells), len(s))

        theory_std = FOLPSTracerCorrelation2Poles(s=s, prior_basis='standard')
        _check(_compile(theory_std)(), 'FOLPSTracerCorrelation2Poles (standard)')

    def test_tracer_bispectrum(self):
        """FOLPSTracerSpectrum3Poles: shape, parameter sensitivity and prior_basis variants."""
        from desilike.theories.galaxy_clustering import FOLPSTracerSpectrum3Poles

        k = np.column_stack([np.linspace(0.01, 0.1, 11)] * 2)  # diagonal (k1, k2) pairs

        # Default physical_aap basis.
        theory = FOLPSTracerSpectrum3Poles(k=k)
        run = _compile(theory)
        base = run()
        _check(base, 'FOLPSTracerSpectrum3Poles (physical_aap)')
        assert base.shape == (len(theory.ells), len(k))
        _check_sensitivity(run, base, 'FOLPSTracerSpectrum3Poles (physical_aap)', b1=2.0)

        # Standard basis (b1 defaults to 2.0; use 3.0 for sensitivity check).
        theory_std = FOLPSTracerSpectrum3Poles(k=k, prior_basis='standard')
        run_std = _compile(theory_std)
        base_std = run_std()
        _check(base_std, 'FOLPSTracerSpectrum3Poles (standard)')
        _check_sensitivity(run_std, base_std, 'FOLPSTracerSpectrum3Poles (standard)', b1=3.0)

        # Remaining physical variants.
        for prior_basis in ['physical', 'tcm_chudaykin_aap']:
            theory_pb = FOLPSTracerSpectrum3Poles(k=k, prior_basis=prior_basis)
            _check(_compile(theory_pb)(), f'FOLPSTracerSpectrum3Poles ({prior_basis})')

        # Custom ells subset.
        theory_ells = FOLPSTracerSpectrum3Poles(k=k, ells=((0, 0, 0),))
        assert _compile(theory_ells)().shape[0] == 1

    def test_tracer_bispectrum_scoccimarro(self):
        """FOLPSTracerSpectrum3Poles in the Scoccimarro basis: integer ells, (k1, k2, k3) triangles."""
        from desilike.theories.galaxy_clustering import FOLPSTracerSpectrum3Poles

        k = np.array([[0.05, 0.05, 0.05], [0.05, 0.08, 0.10], [0.06, 0.10, 0.12], [0.08, 0.10, 0.15]])
        ells = (0, 2, 4)

        theory = FOLPSTracerSpectrum3Poles(k=k, ells=ells)
        # The basis follows the shape of ells, as jaxpower's estimator names them, so a
        # Scoccimarro window drives the theory over on its own.
        assert theory._basis == 'scoccimarro' and theory.ells == ells
        run = _compile(theory)
        base = run()
        _check(base, 'FOLPSTracerSpectrum3Poles (scoccimarro)')
        assert base.shape == (len(ells), len(k))
        _check_sensitivity(run, base, 'FOLPSTracerSpectrum3Poles (scoccimarro)', b1=2.0)

        # The multipoles are taken about the third leg (jaxpower puts the Y_lm on `meshes[2]`),
        # which the theory arranges by rotating the triplet.  The monopole cannot see that -- it
        # is an orientation average of a function symmetric in its three legs -- while every
        # higher multipole depends on it entirely.
        for permutation in [[1, 2, 0], [2, 0, 1]]:
            other = _compile(FOLPSTracerSpectrum3Poles(k=k[:, permutation], ells=ells))()
            assert np.allclose(other[0], base[0], rtol=1e-6), 'B0 should not see the leg ordering'
            assert np.max(np.abs(other[1] / base[1] - 1.)) > 0.1, 'B2 should follow the leg ordering'

        # Angular quadrature.  Measured here (z = 0.8, the triangles above, against (10, 40)),
        # max |dB/B| per ell: (10, 6) -> 1e-8, 1e-6, 3e-3; (10, 8) -> 2e-11, 5e-10, 3e-7;
        # (10, 10) -> 3e-15, 2e-13, 2e-10.  Nphi matters more here than in the Sugiyama basis:
        # (4, 10) is off by 1% on B2 and 4% on B4, (6, 10) by 3e-4.
        assert _compile(FOLPSTracerSpectrum3Poles(k=k, ells=ells, precision=(10, 16)))() is not None
        # Nmu <= ell is not inaccurate but empty: the nodes are the roots of P_Nmu.  Refused
        # when the pipeline is built, `precision` being non-node setup (__post_init__).
        for precision in [(10, 4), (10, 2)]:
            try:
                _compile(FOLPSTracerSpectrum3Poles(k=k, ells=ells, precision=precision))
            except ValueError:
                pass
            else:
                raise AssertionError(f'precision={precision} should be refused for ells={ells}')

        # k and ells must agree on the basis.
        for kk, ee in [(k, ((0, 0, 0),)), (k[:, :2], (0, 2))]:
            try:
                FOLPSTracerSpectrum3Poles(k=kk, ells=ee)
            except ValueError:
                pass
            else:
                raise AssertionError(f'k of shape {kk.shape} with ells={ee} should be refused')

    def test_emulated(self):
        """FOLPSPTSpectrum2Poles emulated as pt= in spectrum and correlation."""
        from desilike import build
        from desilike.theories.galaxy_clustering import (
            FOLPSPTSpectrum2Poles,
            FOLPSTracerSpectrum2Poles, FOLPSTracerCorrelation2Poles,
        )
        k = np.linspace(0.02, 0.3, 20)
        ells = (0, 2)

        pipe_exact = build(FOLPSTracerSpectrum2Poles(k=k, ells=ells))
        theory_emu = FOLPSTracerSpectrum2Poles(k=k, ells=ells, pt=FOLPSPTSpectrum2Poles(k=k, ells=ells))
        _check_emulator(pipe_exact, _emulate(theory_emu), shift_param='b1')

        s = np.linspace(50., 150., 10)
        pipe_exact = build(FOLPSTracerCorrelation2Poles(s=s, ells=ells))
        theory_emu = FOLPSTracerCorrelation2Poles(s=s, ells=ells)
        _check_emulator(pipe_exact, _emulate(theory_emu, inner_pt=theory_emu.pt.pt), shift_param='b1')


# ── JAXEffort ────────────────────────────────────────────────────────────────

class TestJAXEffort:

    @pytest.fixture(autouse=True)
    def skip_if_missing(self):
        pytest.importorskip('jaxeffort')

    def test_tracer_spectrum_standard(self):
        """JAXEffortTracerSpectrum2Poles standard basis: shape, finite output, b1 sensitivity."""
        from desilike.theories.galaxy_clustering.full_shape import JAXEffortTracerSpectrum2Poles
        k = np.linspace(0.01, 0.2, 20)
        theory = JAXEffortTracerSpectrum2Poles(k=k, ells=(0, 2, 4))
        run = _compile(theory)
        base = run()
        _check(base, 'JAXEffortTracerSpectrum2Poles (standard)')
        assert base.shape == (3, len(k))
        _check_sensitivity(run, base, 'JAXEffortTracerSpectrum2Poles (standard)', b1=3.0)
        _check_sensitivity(run, base, 'JAXEffortTracerSpectrum2Poles (standard)', logA=2.5)

    def test_tracer_spectrum_physical(self):
        """JAXEffortTracerSpectrum2Poles physical basis: shape, finite output, b1 sensitivity."""
        from desilike.theories.galaxy_clustering.full_shape import JAXEffortTracerSpectrum2Poles
        k = np.linspace(0.01, 0.2, 20)
        theory = JAXEffortTracerSpectrum2Poles(k=k, ells=(0, 2, 4), prior_basis='physical')
        run = _compile(theory)
        base = run()
        _check(base, 'JAXEffortTracerSpectrum2Poles (physical)')
        assert base.shape == (3, len(k))
        _check_sensitivity(run, base, 'JAXEffortTracerSpectrum2Poles (physical)', b1=3.0)

    def test_tracer_presets(self):
        """JAXEffortTracerSpectrum2Poles: LRG/ELG/QSO fsat/sigv settings run without error."""
        from desilike.theories.galaxy_clustering.full_shape import (
            JAXEffortTracerSpectrum2Poles, get_physical_stochastic_settings,
        )
        k = np.linspace(0.01, 0.2, 20)
        for tracer in ['LRG', 'ELG', 'QSO']:
            settings = get_physical_stochastic_settings(tracer)
            theory = JAXEffortTracerSpectrum2Poles(k=k, **settings)
            _check(_compile(theory)(), f'JAXEffortTracerSpectrum2Poles tracer={tracer}')

    def test_ells_subset(self):
        """JAXEffortTracerSpectrum2Poles: ells=(0, 2) gives the right output shape."""
        from desilike.theories.galaxy_clustering.full_shape import JAXEffortTracerSpectrum2Poles
        k = np.linspace(0.01, 0.2, 20)
        assert _compile(JAXEffortTracerSpectrum2Poles(k=k, ells=(0, 2)))().shape[0] == 2

    def test_training_ranges(self):
        """training_ranges / truncate_priors classmethods (PT and tracer classes): the
        'emulator' basis keeps the networks' native inputs (z, H0, m_ncdm_tot), the 'cosmo'
        basis maps them to sampled parameter names; out-of-range parameters violate the
        training-range constraint at runtime."""
        from desilike import Parameter, VariableCollection
        from desilike.theories.galaxy_clustering.full_shape import (
            JAXEffortPTSpectrum2Poles, JAXEffortTracerSpectrum2Poles, _JAXEFFORT_THETA_NAMES,
        )

        ranges_emulator = JAXEffortTracerSpectrum2Poles.training_ranges(basis='emulator')
        assert set(ranges_emulator) == set(_JAXEFFORT_THETA_NAMES)
        ranges = JAXEffortTracerSpectrum2Poles.training_ranges()  # basis='cosmo'
        assert 'z' not in ranges and 'H0' not in ranges and 'm_ncdm_tot' not in ranges
        assert ranges['h'] == (ranges_emulator['H0'][0] / 100., ranges_emulator['H0'][1] / 100.)
        assert ranges['m_ncdm'] == ranges_emulator['m_ncdm_tot']
        assert all(low < high for low, high in ranges.values())
        # PT and tracer classes expose the same classmethods.
        assert JAXEffortPTSpectrum2Poles.training_ranges() == ranges

        params = VariableCollection()
        params.set(Parameter('h', value=0.6736, prior=dict(limits=[0.1, 10.])))
        params.set(Parameter('logA', value=3.036, prior=dict(limits=[1.61, 3.91])))
        JAXEffortTracerSpectrum2Poles.truncate_priors(params)
        assert params['h'].prior.limits == ranges['h']
        low, high = ranges['logA']
        assert params['logA'].prior.limits == (max(1.61, low), min(3.91, high))

        # Runtime out-of-training-range guard: the networks run at clipped inputs (no silent
        # extrapolation) and the distance outside the box is the jaxeffort_range_spectrum2 Constraint.
        k = np.linspace(0.01, 0.2, 20)
        theory = JAXEffortTracerSpectrum2Poles(k=k, ells=(0, 2))
        run = _compile(theory)
        assert np.isfinite(np.asarray(run())).all()
        assert _training_violation(theory, name='jaxeffort_range_spectrum2') == 0.
        low, high = ranges['logA']
        assert np.isfinite(np.asarray(run(logA=high + 0.5))).all(), \
            'JAXEffortTracerSpectrum2Poles: expected finite (clipped) poles outside the training range'
        assert np.allclose(_training_violation(theory, name='jaxeffort_range_spectrum2'), 0.5 / (high - low))


# ── COMET ─────────────────────────────────────────────────────────────────────

class TestCOMET:

    @pytest.fixture(autouse=True)
    def skip_if_missing(self):
        pytest.importorskip('comet')

    def test_matter_spectrum(self):
        """COMETPTSpectrum2Poles: table has shape (ndiagrams, nells, nk) with finite values."""
        from desilike.theories.galaxy_clustering.full_shape import COMETPTSpectrum2Poles
        k = np.linspace(0.02, 0.3, 60)
        theory = COMETPTSpectrum2Poles(k=k)
        _compile(theory)()
        table = np.asarray(theory.table)
        assert table.shape == (len(COMETPTSpectrum2Poles._diagrams), len(theory.ells), len(k)), \
            f'table shape mismatch: {table.shape}'
        assert np.isfinite(table).all(), 'COMETPTSpectrum2Poles: non-finite table'

    def test_cosmo_sensitivity(self):
        """COMETTracerSpectrum2Poles/3Poles: jit-vs-eager sensitivity to *cosmological*
        parameters (h, omega_cdm, omega_b, n_s), not just bias -- regression test for
        comet's background/growth machinery (AP via compute_ap_params, the s12/f
        derived via compute_s12_f) under jit. Includes h=0.3, an extreme-but-finite
        value that pushes Om0 above 1 (Ode0 < 0): comet's growth Ode0 floor keeps the
        derived s12/f finite *and in range* there (f(z=1) ~ 1.03 < 1.05), so the result
        stays finite. h=3.0 instead drives f(z=1) ~ 0.3 below its GP training range
        (0.5, 1.05): comet's jax path then taints the outputs with NaN (instead of
        silently evaluating at the clipped point), while every raw parameter is in range."""
        from desilike.theories.galaxy_clustering.full_shape import COMETTracerSpectrum2Poles, COMETTracerSpectrum3Poles
        comet_tol = dict(rtol=2e-3, atol=1e-6)
        cosmo_overrides = [('h', 0.7), ('h', 0.3), ('omega_cdm', 0.13), ('omega_b', 0.0235), ('n_s', 0.98)]

        k = np.linspace(0.02, 0.3, 60)
        theory = COMETTracerSpectrum2Poles(k=k)
        run = _compile(theory)
        base = run()
        for param_name, value in cosmo_overrides:
            result = run(**{param_name: value})
            assert np.isfinite(result).all(), f'COMETTracerSpectrum2Poles ({param_name}={value}): non-finite result'
            _check_sensitivity(run, base, f'COMETTracerSpectrum2Poles ({param_name}={value})',
                               **{param_name: value}, **comet_tol)
        # out of range the outputs stay finite and the violation is the calculator's Constraint
        assert np.isfinite(np.asarray(run(h=3.))).all(), 'COMETTracerSpectrum2Poles (h=3.0): expected finite (clipped) poles'
        assert _training_violation(theory, name='comet_range_derived_spectrum2') > 0., 'COMETTracerSpectrum2Poles (h=3.0): expected a violation (derived f below its training range)'

        k3 = np.column_stack([np.linspace(0.02, 0.1, 11)] * 2)
        theory3 = COMETTracerSpectrum3Poles(k=k3)
        run3 = _compile(theory3)
        base3 = run3()
        for param_name, value in cosmo_overrides:
            result3 = run3(**{param_name: value})
            assert np.isfinite(result3).all(), f'COMETTracerSpectrum3Poles ({param_name}={value}): non-finite result'
            _check_sensitivity(run3, base3, f'COMETTracerSpectrum3Poles ({param_name}={value})',
                               **{param_name: value}, **comet_tol)
        assert np.isfinite(np.asarray(run3(h=3.))).all(), 'COMETTracerSpectrum3Poles (h=3.0): expected finite (clipped) poles'
        assert _training_violation(theory3, name='comet_range_derived_spectrum3') > 0., 'COMETTracerSpectrum3Poles (h=3.0): expected a violation (derived f below its training range)'

    def test_out_of_training_range(self):
        """Parameters outside comet's training ranges are reported by their own
        Constraint (``comet_range_n_s`` here) (both the PT-split and pt=False direct paths), the poles staying finite; the
        priors are left untouched, and a build-time warning flags the effective prior truncation."""
        import warnings as _warnings
        from desilike.base import get_params
        from desilike.theories.galaxy_clustering.full_shape import COMETTracerSpectrum2Poles

        k = np.linspace(0.02, 0.3, 20)
        for pt in [None, False]:
            with _warnings.catch_warnings(record=True) as caught:
                _warnings.simplefilter('always')
                theory = COMETTracerSpectrum2Poles(k=k, pt=pt)
                run = _compile(theory)
                base = run()
            assert any('training range' in str(warning.message) for warning in caught), f'no truncation warning (pt={pt})'
            # priors are no longer narrowed to the emulator training ranges
            prior_limits = get_params(theory)['n_s'].prior.limits
            assert prior_limits[1] > 1.03, prior_limits
            assert np.isfinite(base).all()
            assert _training_violation(theory, name='comet_range_n_s') == 0.
            result = run(n_s=1.08)  # outside comet's ns training range (0.9, 1.03)
            assert np.isfinite(np.asarray(result)).all(), f'expected finite (clipped) poles (pt={pt}): {result}'
            # distance beyond the box edge in units of the box width
            assert np.allclose(_training_violation(theory, name='comet_range_n_s'), (1.08 - 1.03) / (1.03 - 0.9)), f'pt={pt}'

    def test_tracer_spectrum(self):
        """COMETTracerSpectrum2Poles: shape, sensitivity, and all bias/counterterm basis variants."""
        from desilike.theories.galaxy_clustering.full_shape import COMETTracerSpectrum2Poles
        k = np.linspace(0.02, 0.3, 60)

        # Default EggScoSmi+Comet basis.
        theory = COMETTracerSpectrum2Poles(k=k)
        run = _compile(theory)
        base = run()
        _check(base, 'COMETTracerSpectrum2Poles (EggScoSmi+Comet)')
        assert base.shape == (len(theory.ells), len(k))
        # COMET is a genuinely-compiled (non pure_callback) GP-emulator pipeline: jit's XLA
        # fusion can reorder floating-point ops relative to eager, giving ~1e-7 relative
        # differences in the GP output (Pk_lin). The bias decomposition then amplifies these
        # by up to ~1000x due to near-cancellation between tree-level and one-loop terms
        # (poles ~5 from terms of order ~400), giving up to ~1e-3 relative error in poles.
        comet_tol = dict(rtol=2e-3, atol=1e-6)
        _check_sensitivity(run, base, 'COMETTracerSpectrum2Poles (EggScoSmi+Comet)', logA=2.5, **comet_tol)
        # All free bias params: b1 (linear), b2/g2/g21 (higher-order). cnlo is fixed=True for VDG_infty.
        _check_sensitivity(run, base, 'COMETTracerSpectrum2Poles (EggScoSmi+Comet)', b1=2.0, b2=0.5, g2=0.5, g21=0.3, **comet_tol)
        # Comet counterterms (c0/c2/c4; cnlo is fixed=True for VDG_infty).
        _check_sensitivity(run, base, 'COMETTracerSpectrum2Poles (EggScoSmi+Comet)', c0=1.0, c2=1.0, c4=1.0, **comet_tol)
        # Stochastic shot-noise params.
        _check_sensitivity(run, base, 'COMETTracerSpectrum2Poles (EggScoSmi+Comet)', NP0=0.1, NP20=0.1, NP22=0.1, **comet_tol)
        # avir (VDG_infty FoG damping): regression test ensuring avir is correctly passed to
        # PX_ell() (which, unlike Pell(), doesn't internally refresh RSD params from its params dict).
        _check_sensitivity(run, base, 'COMETTracerSpectrum2Poles (EggScoSmi+Comet)', avir=10.0, **comet_tol)

        # Other bias bases (each with Comet counterterms); bias_overrides covers all free bias params,
        # ct_overrides covers all free counterterm + stochastic params.
        # bGam3 (AssBauGre), b3t (AmiGleKok), btd (DESI non-physical) are fixed=True → omitted.
        # cnlo is fixed=True for VDG_infty → omitted. The physical bases expose FOLPSD's names
        # (b1/b2/bs/b3, alpha0/alpha2/alpha4, sn0/sn1/sn2/sn4), not comet's own.
        comet_ct = dict(c0=1.0, c2=1.0, c4=1.0, NP0=0.1, NP20=0.1, NP22=0.1)
        physical_ct = dict(alpha0=1.0, alpha2=1.0, alpha4=1.0, sn0=0.1, sn1=0.1, sn2=0.1, sn4=0.1)
        for prior_basis, bias_overrides, ct_overrides in [
            ('AssBauGre+Comet', dict(b1=2.0, b2=0.5, bG2=0.5), comet_ct),
            ('AmiGleKok+Comet', dict(b1t=2.0, b2t=0.5, b4t=0.3), comet_ct),
            ('DESI+Comet',      dict(b1=2.0, b2d=0.5, bk2=0.3), comet_ct),
            ('physical',        dict(b1=2.0, b2=0.5, bs=0.3, b3=0.2), physical_ct),
        ]:
            theory_bb = COMETTracerSpectrum2Poles(k=k, prior_basis=prior_basis)
            run_bb = _compile(theory_bb)
            base_bb = run_bb()
            _check(base_bb, f'COMETTracerSpectrum2Poles ({prior_basis})')
            _check_sensitivity(run_bb, base_bb, f'COMETTracerSpectrum2Poles ({prior_basis})', **bias_overrides, **comet_tol)
            _check_sensitivity(run_bb, base_bb, f'COMETTracerSpectrum2Poles ({prior_basis})', **ct_overrides, **comet_tol)

        # Other counterterm bases (each with EggScoSmi bias): check all free ct + stochastic params.
        # cnlo/cnlos are fixed=True for VDG_infty → omitted.
        # DESIct's stochastic terms are comet's SN basis, in units of 1/nbar like the other bases.
        for ct_basis, ct_overrides in [
            ('ClassPT', dict(b1=2.0, c0s=1.0, c2s=1.0, c4s=1.0, NP0=0.1, NP20s=0.1, NP22s=0.1)),
            ('PBJ',     dict(b1=2.0, c0t=1.0, c2t=1.0, c4t=1.0, NP0=0.1, eps0=0.1, eps2=0.1)),
            ('DESIct',  dict(b1=2.0, a0=1.0, a2=1.0, a4=1.0, SN0=0.1, SN20=0.1, SN22=0.1, SN4=0.1)),
        ]:
            theory_ct = COMETTracerSpectrum2Poles(k=k, prior_basis=f'EggScoSmi+{ct_basis}')
            run_ct = _compile(theory_ct)
            base_ct = run_ct()
            _check(base_ct, f'COMETTracerSpectrum2Poles (EggScoSmi+{ct_basis})')
            _check_sensitivity(run_ct, base_ct, f'COMETTracerSpectrum2Poles (EggScoSmi+{ct_basis})', **ct_overrides, **comet_tol)

        # ells subset.
        assert _compile(COMETTracerSpectrum2Poles(k=k, ells=(0, 2)))().shape[0] == 2

    def test_tracer_spectrum_direct(self):
        """COMETTracerSpectrum2Poles(pt=False): comet's Pell() (monolithic, bias-combined,
        no separate PT calculator) must agree with the default PX_ell()-decomposed path."""
        from desilike.theories.galaxy_clustering.full_shape import COMETTracerSpectrum2Poles
        k = np.linspace(0.02, 0.3, 60)
        comet_tol = dict(rtol=2e-3, atol=1e-6)

        theory = COMETTracerSpectrum2Poles(k=k, pt=False)
        run = _compile(theory)
        base = run()
        _check(base, 'COMETTracerSpectrum2Poles direct (EggScoSmi+Comet)')
        assert base.shape == (len(theory.ells), len(k))
        _check_sensitivity(run, base, 'COMETTracerSpectrum2Poles direct (EggScoSmi+Comet)', logA=2.5, **comet_tol)
        _check_sensitivity(run, base, 'COMETTracerSpectrum2Poles direct (EggScoSmi+Comet)', b1=2.0, **comet_tol)
        _check_sensitivity(run, base, 'COMETTracerSpectrum2Poles direct (EggScoSmi+Comet)', avir=10.0, **comet_tol)

        theory_shared = COMETTracerSpectrum2Poles(k=k)
        run_shared = _compile(theory_shared)
        for prior_basis, sensitivity_param, override in [
            ('EggScoSmi+Comet', 'b1', dict(b1=2.0)),
            ('AssBauGre+Comet', 'b1', dict(b1=2.0)),
            ('AmiGleKok+Comet', 'b1t', dict(b1t=2.0)),
            ('DESI+Comet',      'b1', dict(b1=2.0)),
            ('physical_aap',        'b1', dict(b1=2.0)),
            ('EggScoSmi+ClassPT', None, {}),
            ('EggScoSmi+PBJ', None, {}),
            ('EggScoSmi+DESIct', None, {}),
        ]:
            theory_bb = COMETTracerSpectrum2Poles(k=k, prior_basis=prior_basis)
            theory_bb_direct = COMETTracerSpectrum2Poles(k=k, prior_basis=prior_basis, pt=False)
            base_shared = np.asarray(_compile(theory_bb)(**override))
            base_direct = np.asarray(_compile(theory_bb_direct)(**override))
            np.testing.assert_allclose(base_direct, base_shared, rtol=1e-7, atol=1e-8,
                                       err_msg=f'COMETTracerSpectrum2Poles ({prior_basis}): pt=False disagrees with shared PT')

    def test_stochastic_normalization(self):
        """The stochastic terms are analytic, so both COMET paths must reproduce them exactly:
        NP0 -> 1/nbar on the monopole, NP20 -> k^2/nbar (isotropic), NP22 -> k^2/nbar on the
        quadrupole.  Regression for the pt=False path, which used to divide NP0/NP20/NP22 by
        h^3/h^5: that rescaling compensates the PX_ell() spline's Mpc -> Mpc/h conversion of
        the noise columns (pt=True), but Pell() adds its stochastic term outside the spline,
        already in (Mpc/h)^3."""
        from desilike.theories.galaxy_clustering.full_shape import COMETTracerSpectrum2Poles
        k = np.linspace(0.02, 0.3, 20)
        nbar = 3e-4

        runs = {}
        for pt in [None, False]:
            theory = COMETTracerSpectrum2Poles(k=k, nbar=nbar, prior_basis='EggScoSmi+Comet')
            if pt is False:
                theory = COMETTracerSpectrum2Poles(k=k, nbar=nbar, prior_basis='EggScoSmi+Comet', pt=False)
            runs[pt] = run = _compile(theory)
            base = np.asarray(run(b1=2.))
            # NP0 is a pure constant added to the monopole: exact, no spline involved.
            response = np.asarray(run(b1=2., NP0=1.)) - base
            np.testing.assert_allclose(response[0], 1. / nbar, rtol=1e-9,
                                       err_msg=f'COMETTracerSpectrum2Poles (pt={pt}): NP0 monopole response is not 1/nbar')
            np.testing.assert_allclose(response[1:], 0., atol=1e-6,
                                       err_msg=f'COMETTracerSpectrum2Poles (pt={pt}): NP0 leaks into ell > 0')

        # NP20 (isotropic k^2) and NP22 (quadrupole k^2) go through the spline on the pt=True
        # path, so the two paths agree only at the ~1e-3 interpolation level.
        for name in ['NP20', 'NP22']:
            responses = [np.asarray(run(b1=2., **{name: 1.})) - np.asarray(run(b1=2.)) for run in runs.values()]
            np.testing.assert_allclose(responses[1], responses[0], rtol=1e-3, atol=1e-8,
                                       err_msg=f'COMETTracerSpectrum2Poles: pt=False {name} response disagrees with shared PT')

    def test_physical_stochastic_convention(self):
        """In the ``physical``/``physical_aap`` bases the stochastic sector follows the
        TG_2pt3pt_priors document rather than comet's native columns.

        P(k): ``sn2`` is the document's SN_2 (comet's SN22), multiplying k^2 mu^2 = k^2 [1/3 + 2/3 L_2(mu)],
        so it feeds both of comet's k^2 columns and means the same thing as FOLPSD's ``sn2``; ``sn1`` is the
        document's SN_1 (comet's SN20), the isotropic k^2 term, the same as FOLPSD's ``sn1``.
        B: the pair noise carries a single f mu^2 ``NP0``, as comet's own, without the document's factor 2
        (which fails the Poisson limit), and it is the power spectrum's ``sn0``, as FOLPSD's P_shot; the constant
        N^B_0 is FOLPSD's ``sn0b``, the free A_shot / nbar^2.
        The native bases keep comet's own convention.
        """
        from desilike.theories.galaxy_clustering import (COMETTracerSpectrum2Poles, COMETTracerSpectrum3Poles,
                                                         FOLPSTracerSpectrum2Poles, FOLPSTracerSpectrum3Poles)
        from desilike.theories.galaxy_clustering.full_shape import get_physical_stochastic_settings
        k = np.linspace(0.02, 0.3, 20)
        nbar, b1 = 3e-4, 2.
        settings = get_physical_stochastic_settings()
        sn2_amplitude = settings['fsat'] * settings['sigv']**2 / nbar

        run = _compile(COMETTracerSpectrum2Poles(k=k, pt=False, nbar=nbar, prior_basis='physical_aap'))
        response = np.asarray(run(b1=b1, sn2=1.)) - np.asarray(run(b1=b1))
        # SN_2 k^2 mu^2 -> (1/3, 2/3, 0) on (P0, P2, P4).
        for iell, weight in enumerate([1. / 3., 2. / 3., 0.]):
            np.testing.assert_allclose(response[iell], weight * sn2_amplitude * k**2, rtol=1e-6, atol=1e-8,
                                       err_msg=f'COMET physical_aap: sn2 is not SN_2 k^2 mu^2 (ell index {iell})')
        # ... and it is then the same parameter as FOLPSD's sn2.
        run_folps = _compile(FOLPSTracerSpectrum2Poles(k=k, nbar=nbar, prior_basis='physical_aap'))
        folps_response = np.asarray(run_folps(b1=b1, sn2=1.)) - np.asarray(run_folps(b1=b1))
        np.testing.assert_allclose(response, folps_response, rtol=1e-6, atol=1e-8,
                                   err_msg='COMET sn2 != FOLPSD sn2 in physical_aap')
        # sn1, the isotropic SN_1 k^2, is FOLPSD's sn1, both normalized by R_vir^2 / nbar (FOLPSD fixes it by default, and ignores a
        # fixed value, so it is freed there).
        response = np.asarray(run(b1=b1, sn1=1.)) - np.asarray(run(b1=b1))
        run_folps = _compile(FOLPSTracerSpectrum2Poles(k=k, nbar=nbar, prior_basis='physical_aap', params={'sn1': {'value': 0., 'fixed': False}}))
        folps_response = np.asarray(run_folps(b1=b1, sn1=1.)) - np.asarray(run_folps(b1=b1))
        assert np.max(np.abs(folps_response)) > 0., 'FOLPSD: the freed sn1 has no effect'
        np.testing.assert_allclose(response, folps_response, rtol=1e-6, atol=1e-8,
                                   err_msg='COMET sn1 != FOLPSD sn1 in physical_aap')

        # The physical bases expose FOLPSD's names, so the two theories share them.
        from desilike.base import get_params
        cosmo_names = {'h', 'logA', 'n_s', 'omega_b', 'omega_cdm', 'm_ncdm', 'tau_reio', 'N_eff',
                       'Omega_k', 'w0_fld', 'wa_fld'}
        from desilike.parameter import Constraint
        comet_names = {par.basename for par in get_params(COMETTracerSpectrum2Poles(k=k, pt=False, prior_basis='physical_aap'))
                       if not isinstance(par, Constraint)} - cosmo_names
        folps_names = {par.basename for par in get_params(FOLPSTracerSpectrum2Poles(k=k, prior_basis='physical_aap'))} - cosmo_names
        # sn1 (the document's isotropic k^2 noise) and sn4 (its k^4 mu^4 noise) are in both; bA: folps' anisotropic linear bias (off by default)
        assert folps_names - comet_names == {'ct', 'X_FoG', 'bA'}, sorted(folps_names - comet_names)
        assert comet_names - folps_names == {'avir'}, sorted(comet_names - folps_names)

        # Native bases keep comet's own names, and its isotropic-k^2 NP20 (no quadrupole).
        run_native = _compile(COMETTracerSpectrum2Poles(k=k, pt=False, nbar=nbar, prior_basis='EggScoSmi+Comet'))
        native = np.asarray(run_native(b1=b1, NP20=1.)) - np.asarray(run_native(b1=b1))
        assert np.max(np.abs(native[1])) < 1e-9 * np.max(np.abs(native[0])), 'native NP20 leaked into the quadrupole'

        # Bispectrum: the pair noise carries a single f mu^2 NP0 (no factor 2: it would fail the Poisson
        # limit), the power spectrum's sn0, as FOLPSD's P_shot -- check the two match. B is linear in it
        # (the constant is the free sn0b, no longer tied to SN_0^2).
        k3 = np.column_stack([np.linspace(0.02, 0.12, 8)] * 2)
        run_b = _compile(COMETTracerSpectrum3Poles(k=k3, pt=False, nbar=nbar, prior_basis='physical_aap'))
        run_bf = _compile(FOLPSTracerSpectrum3Poles(k=k3, nbar=nbar, prior_basis='physical_aap', damping='lor'))
        comet_np0 = np.asarray(run_b(b1=b1, sn0=1.)) - np.asarray(run_b(b1=b1))
        folps_sn0 = np.asarray(run_bf(b1=b1, sn0=1.)) - np.asarray(run_bf(b1=b1))
        # The two codes use different PT for the Z1 P legs, so compare at the lowest k, where
        # they agree best; a factor 2 on either side would put this ratio at ~2 or ~0.5.
        # Checked on (2, 0, 2), not (0, 0, 0): FOLPSD's P-hat term multiplies the full
        # Z1 = b1 + f mu^2, so it carries an f^2 mu^4 piece COMET lacks.  That is a mu-structure
        # difference, not a normalization one, and it lands almost entirely on the monopole --
        # at the lowest k the quadrupole agrees to 0.9% while the monopole is 8.5% off.
        ratio = folps_sn0[1, 0] / comet_np0[1, 0]
        assert abs(ratio - 1.) < 0.02, f'COMET and FOLPSD bispectrum pair noise differ: FOLPSD/COMET = {ratio}'

        # B is linear in sn0 (pair noise) and sn0b (constant); the constant A_shot / nbar^2 is k-independent and lives only
        # in the (0, 0, 0) multipole.
        grid = np.array([-1., -0.5, 0., 0.5, 1.])
        vander = np.vander(grid, 2)  # [x, 1]
        for label, run_shot in [('COMET', run_b), ('FOLPSD', run_bf)]:
            for name in ['sn0', 'sn0b']:
                poles = np.array([np.asarray(run_shot(b1=b1, **{name: value})) for value in grid])
                coeff, *_ = np.linalg.lstsq(vander, poles.reshape(len(grid), -1), rcond=None)
                residual = np.max(np.abs(poles.reshape(len(grid), -1) - vander @ coeff)) / np.max(np.abs(poles))
                assert residual < 1e-11, f'{label}: B is not linear in {name} ({residual})'
            constant = np.asarray(run_shot(b1=b1, sn0b=1.)) - np.asarray(run_shot(b1=b1))
            np.testing.assert_allclose(constant[0], 1. / nbar**2, rtol=1e-8,
                                       err_msg=f'{label}: the sn0b constant is not A_shot / nbar^2')
            assert np.max(np.abs(constant[1])) < 1e-8 / nbar**2, f'{label}: the sn0b constant leaked into B_202'

        # The pair noise is the power spectrum's sn0 (one parameter in a joint P + B fit), the constant sn0b.
        for theory in [COMETTracerSpectrum3Poles(k=k3, pt=False, prior_basis='physical_aap'), FOLPSTracerSpectrum3Poles(k=k3, prior_basis='physical_aap')]:
            basenames = {param.basename for param in get_params(theory)}
            assert {'sn0', 'sn0b', 'snb0'} <= basenames and 'NB0' not in basenames, type(theory).__name__
        assert {'NP0', 'NB0'} <= {param.basename for param in get_params(COMETTracerSpectrum3Poles(k=k3, pt=False, prior_basis='EggScoSmi+Comet'))}

    def test_desict_sn_basis(self):
        """DESIct: alpha4's full f^2 mu^6 term (c0, c2, c4 and the L6 counterterm c6), and comet's SN stochastic basis.

        The native basis is comet's own DESIct (a PTEmu built with counterterm_basis='DESIct', given a4 and
        SN0 + SN20 k^2 + SN22 k^2 mu^2 + SN4 k^4 mu^4, in units of 1/nbar).  In the physical bases these are the prior
        document's SN_0, SN_1, SN_2, SN_4 (sn0, sn1, sn2, sn4), normalized as FOLPSD's: 1 / nbar, R_vir^2 / nbar,
        fsat sigma_v^2 / nbar, fsat sigma_v^4 / nbar; the COMET team's convention keeps comet's NP20 / NP22 columns
        (sn2, sn22) and fixes sn4 at 0.  The shared-PT path agrees with pt=False at the ~1e-3 spline level."""
        from comet.PTEmu import PTEmu
        from desilike.base import get_params
        from desilike.parameter import Constraint
        from desilike.theories.galaxy_clustering import COMETTracerSpectrum2Poles, COMETTracerSpectrum3Poles
        from desilike.theories.galaxy_clustering.full_shape import get_physical_stochastic_settings
        k = np.linspace(0.02, 0.3, 20)
        nbar, b1 = 3e-4, 2.

        def basenames(theory):
            return {param.basename: param.fixed for param in get_params(theory) if not isinstance(param, Constraint)}

        # Native DESIct, against comet's own DESIct given the same nbar (both in units of 1/nbar).  At the default
        # (fiducial) cosmology q_par = q_per = 1.
        theory = COMETTracerSpectrum2Poles(k=k, pt=False, nbar=nbar, prior_basis='DESI+DESIct')
        run_native = _compile(theory)
        emulator = PTEmu(model='VDG_infty', use_Mpc=False, bias_basis='DESI', counterterm_basis='DESIct')
        emulator.define_nbar(nbar)
        # Plain floats: comet's numpy path (a mix of JAX and numpy inputs is not supported by Pell).
        comet_params = {name: float(value) for name, value in theory._fid_comet.items()} | dict(b1=b1, avir=0.)

        def comet_pell(**params):
            poles = emulator.Pell(k, comet_params | params, [0, 2, 4], de_model=theory._de_model, q_tr_lo=(1., 1.),
                                  ell_for_recon=[0, 2, 4, 6])
            return np.stack([np.squeeze(poles[f'ell{ell}']) for ell in (0, 2, 4)])

        for name in ['a4', 'SN0', 'SN20', 'SN22', 'SN4']:
            response = run_native(b1=b1, **{name: 1.}) - run_native(b1=b1)
            comet_response = comet_pell(**{name: 1.}) - comet_pell()
            assert np.max(np.abs(response)) > 0., f'native DESIct: {name} has no effect'
            np.testing.assert_allclose(response, comet_response, rtol=1e-4, atol=1e-6 * np.max(np.abs(comet_response)),
                                       err_msg=f"native DESIct: {name} response differs from comet's own DESIct")
        assert {'SN0', 'SN20', 'SN22', 'SN4'} <= set(basenames(theory)) and not {'NP0', 'NP20', 'NP22', 'NP4'} & set(basenames(theory))

        # Physical basis: the document's stochastic terms, exact on pt=False (the noise is added outside the spline) ...
        settings = get_physical_stochastic_settings()
        fsat, sigv, rvir = settings['fsat'], settings['sigv'], settings['rvir']
        runs = {pt: _compile(COMETTracerSpectrum2Poles(k=k, pt=pt, nbar=nbar, prior_basis='physical_aap')) for pt in [None, False]}
        expected = {'sn0': ([1., 0., 0.], np.ones_like(k) / nbar),
                    'sn1': ([1., 0., 0.], rvir**2 * k**2 / nbar),
                    'sn2': ([1. / 3., 2. / 3., 0.], fsat * sigv**2 * k**2 / nbar),
                    'sn4': ([1. / 5., 4. / 7., 8. / 35.], fsat * sigv**4 * k**4 / nbar)}
        for name, (weights, amplitude) in expected.items():
            response = runs[False](b1=b1, **{name: 1.}) - runs[False](b1=b1)
            for ell_idx, weight in enumerate(weights):
                np.testing.assert_allclose(response[ell_idx], weight * amplitude, rtol=1e-6, atol=1e-8 * np.max(amplitude),
                                           err_msg=f'COMET physical_aap: {name} is not the document term (ell index {ell_idx})')
        # ... and the shared-PT table agrees with it, as with the counterterm alpha4 (whose c6 is in both).
        for name in ['sn1', 'sn2', 'sn4', 'alpha4']:
            responses = [run(b1=b1, **{name: 1.}) - run(b1=b1) for run in runs.values()]
            np.testing.assert_allclose(responses[0], responses[1], rtol=1e-3, atol=1e-3 * np.max(np.abs(responses[1])),
                                       err_msg=f'COMETTracerSpectrum2Poles: shared-PT {name} response disagrees with pt=False')

        # Free by default in the desi convention, except sn4 (fixed, as FOLPSD has no such term); the COMET team's keeps sn2 / sn22
        # and fixes sn4; none in the bispectrum.
        physical = basenames(COMETTracerSpectrum2Poles(k=k, pt=False, prior_basis='physical_aap'))
        assert all(physical[name] is False for name in ['sn0', 'sn1', 'sn2']) and physical['sn4'] is True and 'sn22' not in physical, physical
        comet_team = basenames(COMETTracerSpectrum2Poles(k=k, pt=False, prior_basis='physical_aap', conventions='comet'))
        assert comet_team['sn22'] is False and comet_team['sn4'] is True and 'sn1' not in comet_team, comet_team
        k3 = np.column_stack([np.linspace(0.02, 0.12, 8)] * 2)
        assert not {'sn1', 'sn4'} & set(basenames(COMETTracerSpectrum3Poles(k=k3, pt=False, prior_basis='physical_aap')))

        # Native DESIct bispectrum: its pair noise is the power spectrum's SN0 (as comet's DESIct, NP0 = SN0).
        bispectrum = COMETTracerSpectrum3Poles(k=k3, pt=False, nbar=nbar, prior_basis='DESI+DESIct')
        assert 'SN0' in basenames(bispectrum) and 'NP0' not in basenames(bispectrum), basenames(bispectrum)
        run_bispectrum = _compile(bispectrum)
        assert np.max(np.abs(run_bispectrum(b1=b1, SN0=1.) - run_bispectrum(b1=b1))) > 0., 'native DESIct bispectrum: SN0 has no effect'

    def test_tracer_bispectrum(self):
        """COMETTracerSpectrum3Poles: shape, finite output, b1 sensitivity."""
        from desilike.theories.galaxy_clustering.full_shape import (
            COMETTracerSpectrum3Poles, COMETPTSpectrum3Poles,
        )
        k = np.column_stack([np.linspace(0.02, 0.1, 11)] * 2)  # diagonal (k1, k2) pairs

        theory = COMETTracerSpectrum3Poles(k=k)
        run = _compile(theory)
        base = run()
        _check(base, 'COMETTracerSpectrum3Poles (EggScoSmi+Comet)')
        assert base.shape == (len(theory.ells), len(k))
        # See test_tracer_spectrum's comment on comet_tol (same XLA-fusion amplification applies).
        comet_tol = dict(rtol=2e-3, atol=1e-6)
        _check_sensitivity(run, base, 'COMETTracerSpectrum3Poles (EggScoSmi+Comet)', logA=2.5, **comet_tol)
        # All free bias params for EggScoSmi: b1, b2, g2. cnlo is fixed=True for VDG_infty.
        _check_sensitivity(run, base, 'COMETTracerSpectrum3Poles (EggScoSmi+Comet)', b1=2.0, b2=0.5, g2=0.5, **comet_tol)
        # Bispectrum stochastic params (NP0/NB0/MB0 all enter the coeff vector).
        _check_sensitivity(run, base, 'COMETTracerSpectrum3Poles (EggScoSmi+Comet)', NP0=0.1, NB0=0.1, MB0=0.1, **comet_tol)
        # avir (VDG_infty FoG damping): regression for BX_ell_Sugi() silently ignoring it.
        _check_sensitivity(run, base, 'COMETTracerSpectrum3Poles (EggScoSmi+Comet)', avir=5.0, **comet_tol)

    def test_tracer_bispectrum_direct(self):
        """COMETTracerSpectrum3Poles(pt=False): comet's Bell_Sugi() (monolithic,
        bias-combined, no separate PT calculator) must agree with the default
        BX_ell_Sugi()-decomposed path."""
        from desilike.theories.galaxy_clustering.full_shape import COMETTracerSpectrum3Poles
        k = np.column_stack([np.linspace(0.02, 0.1, 11)] * 2)
        comet_tol = dict(rtol=2e-3, atol=1e-6)

        theory = COMETTracerSpectrum3Poles(k=k, pt=False)
        run = _compile(theory)
        base = run()
        _check(base, 'COMETTracerSpectrum3Poles direct (EggScoSmi+Comet)')
        assert base.shape == (len(theory.ells), len(k))
        _check_sensitivity(run, base, 'COMETTracerSpectrum3Poles direct (EggScoSmi+Comet)', logA=2.5, **comet_tol)
        _check_sensitivity(run, base, 'COMETTracerSpectrum3Poles direct (EggScoSmi+Comet)', b1=2.0, **comet_tol)
        _check_sensitivity(run, base, 'COMETTracerSpectrum3Poles direct (EggScoSmi+Comet)', avir=5.0, **comet_tol)

        theory_shared = COMETTracerSpectrum3Poles(k=k)
        run_shared = _compile(theory_shared)
        base_shared = np.asarray(run_shared(b1=2.0))
        base_direct = np.asarray(run(b1=2.0))
        np.testing.assert_allclose(base_direct, base_shared, rtol=1e-7, atol=1e-8,
                                   err_msg='COMETTracerSpectrum3Poles: pt=False disagrees with shared PT')

    def test_tracer_bispectrum_eft(self):
        """COMETTracerSpectrum3Poles(model='EFT'): comet's IvaPhiNis counterterms, Z1 -> Z1 - cB1 k^2 mu^2 - cB2 k^2 mu^4.

        The shared-PT table is recombined from comet's own diagram coefficients (quadratic in the counterterms), so it
        must reproduce comet's Bell_Sugi (pt=False) for any values.  In the physical bases the counterterms are FOLPSD's
        c1 / c2 (c2 fixed), normalized as c / k_NL^2 / (A^2 A_AP)."""
        from desilike.base import get_params
        from desilike.parameter import Constraint
        from desilike.theories.galaxy_clustering.full_shape import COMETTracerSpectrum3Poles
        k = np.column_stack([np.linspace(0.02, 0.12, 8)] * 2)
        b1 = 2.

        def params_fixed(theory):
            return {param.basename: param.fixed for param in get_params(theory) if not isinstance(param, Constraint)}

        runs = {pt: _compile(COMETTracerSpectrum3Poles(k=k, model='EFT', pt=pt)) for pt in [None, False]}
        for overrides in [dict(), dict(cB1=5.), dict(cB2=-3.), dict(cB1=5., cB2=-3., b2=0.5, g2=-0.3, NP0=0.2, MB0=0.1, NB0=0.1)]:
            poles = [run(b1=b1, **overrides) for run in runs.values()]
            _check(poles[0], f'COMETTracerSpectrum3Poles EFT ({overrides})')
            np.testing.assert_allclose(poles[0], poles[1], rtol=1e-8, atol=1e-12 * np.max(np.abs(poles[1])),
                                       err_msg=f'COMETTracerSpectrum3Poles EFT: shared PT disagrees with pt=False ({overrides})')
        base = runs[False](b1=b1)
        for name in ['cB1', 'cB2']:
            assert np.max(np.abs(runs[False](b1=b1, **{name: 5.}) - base)) > 1e-6 * np.max(np.abs(base)), f'EFT: {name} has no effect'

        # The counterterms exist only for EFT, free in the native bases; cnloB is gone.
        native = params_fixed(COMETTracerSpectrum3Poles(k=k, model='EFT', pt=False))
        assert native['cB1'] is False and native['cB2'] is False and 'cnloB' not in native, native
        vdg = params_fixed(COMETTracerSpectrum3Poles(k=k, pt=False))
        assert not {'cB1', 'cB2', 'c1', 'c2', 'cnloB'} & set(vdg), sorted(vdg)
        physical_params = params_fixed(COMETTracerSpectrum3Poles(k=k, model='EFT', pt=False, prior_basis='physical_aap'))
        assert physical_params['c1'] is False and physical_params['c2'] is True and 'cB1' not in physical_params, physical_params

        # Physical normalization: at the fiducial cosmology A = A_AP = 1, so c1 = k_NL^2 is cB1 = 1.  The physical bs is
        # centred on co-evolution at the sampled b1, so bs = 0 is g2 = -2/7 (b1 - 1), and b2 = 0 is comet's b2 = 4/3 g2.
        physical = _compile(COMETTracerSpectrum3Poles(k=k, model='EFT', pt=False, prior_basis='physical_aap'))
        g2 = -2. / 7. * (b1 - 1.)
        native_bias = dict(b1=b1, b2=4. / 3. * g2, g2=g2)
        native_response = runs[False](**native_bias, cB1=1.) - runs[False](**native_bias)
        physical_response = physical(b1=b1, c1=COMETTracerSpectrum3Poles._KNL**2) - physical(b1=b1)
        np.testing.assert_allclose(physical_response, native_response, rtol=1e-5, atol=1e-5 * np.max(np.abs(native_response)),
                                   err_msg='COMET EFT physical_aap: c1 is not cB1 k_NL^2')

    def test_numpy_backend(self):
        """backend='numpy' produces finite results and agrees with backend='jax' to within ~5%.

        The numpy backend sets _is_external=True so comet is called via jax.pure_callback;
        params are passed as numpy arrays so PTEmu uses the sklearn GP (not the JAX-ported GP),
        guaranteeing a numpy Pk_lin and a proper scipy spline build (with extrapolation_min set).
        The two backends use different GP implementations (sklearn vs JAX port), which naturally
        differ by ~1e-4 in Pk_lin; the bias combination amplifies this by up to ~1000x
        due to near-cancellation, giving up to ~5% relative difference in the final poles.
        """
        from desilike.theories.galaxy_clustering.full_shape import (
            COMETTracerSpectrum2Poles, COMETTracerSpectrum3Poles,
        )
        k2 = np.linspace(0.02, 0.3, 60)
        k3 = np.column_stack([np.linspace(0.02, 0.1, 11)] * 2)

        for Theory, k in [(COMETTracerSpectrum2Poles, k2), (COMETTracerSpectrum3Poles, k3)]:
            for direct in [False, True]:
                pt_arg = False if direct else None  # False = monolithic Pell/Bell_Sugi; None = shared PT table
                name = f'{Theory.__name__}(pt={pt_arg}, backend=...)'
                theory_jax = Theory(k=k, pt=pt_arg, backend='jax')
                theory_np = Theory(k=k, pt=pt_arg, backend='numpy')
                result_jax = np.asarray(_compile(theory_jax)())
                result_np = np.asarray(_compile(theory_np)())
                assert np.isfinite(result_np).all(), f'{name}: non-finite numpy result'
                np.testing.assert_allclose(result_np, result_jax, rtol=0.05, atol=1.0,
                                           err_msg=f'{name}: numpy backend disagrees with jax')

    def test_training_ranges(self):
        """training_ranges / truncate_priors classmethods (PT and tracer, 2- and 3-poles): the
        'emulator' basis keeps native comet names and units (wc, As in 1e-9, GP coordinates
        s12/f), the 'cosmo' basis maps them to sampled desilike parameter names."""
        from desilike import Parameter, VariableCollection
        from desilike.theories.galaxy_clustering.full_shape import (
            COMETPTSpectrum2Poles, COMETTracerSpectrum2Poles, COMETPTSpectrum3Poles, COMETTracerSpectrum3Poles,
        )

        ranges_emulator = COMETTracerSpectrum2Poles.training_ranges(basis='emulator')
        # VDG_infty GP inputs: shape parameters (wb, wc, ns, As, Mnu) + derived coordinates (s12, f);
        # no h -- it only enters through the derived s12/f, checked at runtime.
        assert 'wc' in ranges_emulator and 's12' in ranges_emulator and 'h' not in ranges_emulator
        ranges = COMETTracerSpectrum2Poles.training_ranges()  # basis='cosmo'
        assert 'wc' not in ranges and 's12' not in ranges and 'f' not in ranges
        assert ranges['omega_cdm'] == ranges_emulator['wc']
        if 'As' in ranges_emulator:
            low, high = ranges_emulator['As']
            assert ranges['A_s'] == (low * 1e-9, high * 1e-9)
            np.testing.assert_allclose(ranges['logA'], (np.log(low * 10.), np.log(high * 10.)))
        assert all(low < high for low, high in ranges.values())
        # All four COMET calculators expose the same classmethods.
        for calculator_cls in (COMETPTSpectrum2Poles, COMETPTSpectrum3Poles, COMETTracerSpectrum3Poles):
            assert calculator_cls.training_ranges() == ranges

        params = VariableCollection()
        params.set(Parameter('h', value=0.6736, prior=dict(limits=[0.1, 10.])))
        params.set(Parameter('omega_cdm', value=0.12, prior=dict(limits=[0.01, 0.99])))
        COMETTracerSpectrum2Poles.truncate_priors(params)
        assert params['h'].prior.limits == (0.1, 10.)  # no comet range on h: untouched
        low, high = ranges['omega_cdm']
        assert params['omega_cdm'].prior.limits == (max(0.01, low), min(0.99, high))


class TestGeoFPTAX:
    @pytest.fixture(autouse=True)
    def skip_if_missing(self):
        pytest.importorskip('geofptax')

    
    def test_pt_spectrum(self):
        """GeoFPTAXPTSpectrum2Poles: shape and finite output of the 1-loop P(k)."""
        from desilike.theories.galaxy_clustering.full_shape import GeoFPTAXPTSpectrum2Poles
        k = np.linspace(0.02, 0.3, 60)
        theory = GeoFPTAXPTSpectrum2Poles(k=k)
        print(theory.template, flush = True)
        result = _compile(theory)()
        assert result.shape == (len(k),)
        assert np.isfinite(result).all()

    def test_tracer_bispectrum_sugiyama(self):
        """GeoFPTAXTracerSpectrum3Poles (Sugiyama basis): shape and parameter sensitivity."""
        from desilike.theories.galaxy_clustering.full_shape import GeoFPTAXTracerSpectrum3Poles
        
        # Sugiyama basis expects (N, 2)
        k = np.column_stack([np.linspace(0.01, 0.1, 11)] * 2)
        
        theory = GeoFPTAXTracerSpectrum3Poles(k=k, basis='sugiyama')
        run = _compile(theory)
        base = run()
        _check(base, 'GeoFPTAXTracerSpectrum3Poles (Sugiyama)')
        assert base.shape == (len(theory.ells), len(k))
        
        # Sensitivity
        _check_sensitivity(run, base, 'GeoFPTAXTracerSpectrum3Poles (Sugiyama)', b1=2.0, b2=0.5, bs=0.3)

    def test_tracer_bispectrum_scoccimarro(self):
        """GeoFPTAXTracerSpectrum3Poles (Scoccimarro basis): shape and parameter sensitivity with valid triangles."""
        from desilike.theories.galaxy_clustering.full_shape import GeoFPTAXTracerSpectrum3Poles
        
        # Scoccimarro basis expects (N, 3) valid triangles.
        # We use equilateral triangles which are strictly valid.
        k_diag = np.linspace(0.02, 0.1, 11)
        k = np.column_stack([k_diag, k_diag, k_diag])
        
        theory = GeoFPTAXTracerSpectrum3Poles(k=k, basis='scoccimarro')
        run = _compile(theory)
        base = run()
        _check(base, 'GeoFPTAXTracerSpectrum3Poles (Scoccimarro)')
        assert base.shape == (len(theory.ells), len(k))
        
        # Sensitivity
        _check_sensitivity(run, base, 'GeoFPTAXTracerSpectrum3Poles (Scoccimarro)', b1=2.0, b2=0.5, bs=0.3)

    def test_tracer_bispectrum_shapefit(self):
        """GeoFPTAXTracerSpectrum3Poles (Scoccimarro basis): shape and parameter sensitivity with valid triangles."""
        from desilike.theories.galaxy_clustering.full_shape import GeoFPTAXTracerSpectrum3Poles
        from desilike.theories.galaxy_clustering.template import ShapeFitSpectrum2Template
        
        # Scoccimarro basis expects (N, 3) valid triangles.
        # We use equilateral triangles which are strictly valid.
        k_diag = np.linspace(0.02, 0.1, 11)
        k = np.column_stack([k_diag, k_diag, k_diag])
        
        
        template = ShapeFitSpectrum2Template(z=0.8, apmode = 'qisoqap')
        theory = GeoFPTAXTracerSpectrum3Poles(k=k, basis='scoccimarro', template = template)
        run = _compile(theory)
        base = run()
        _check(base, 'GeoFPTAXTracerSpectrum3Poles (Scoccimarro)')
        assert base.shape == (len(theory.ells), len(k))
        
        # Sensitivity
        _check_sensitivity(run, base, 'GeoFPTAXTracerSpectrum3Poles (Scoccimarro)', qiso = 0.95, qap = 0.95, dm = 0.02, df =1.2)

    def test_invalid_triangles_scoccimarro(self):
        """GeoFPTAXTracerSpectrum3Poles: fails if invalid triangles are provided for Scoccimarro."""
        from desilike.theories.galaxy_clustering.full_shape import GeoFPTAXTracerSpectrum3Poles
        
        # Invalid triangle: k3 > k1 + k2
        k_invalid = np.array([[0.1, 0.1, 0.3]])
        
        with pytest.raises(ValueError, match="violate the triangle inequality"):
            GeoFPTAXTracerSpectrum3Poles(k=k_invalid, basis='scoccimarro')
            
        # Also test wrong shape
        k_2d = np.column_stack([np.linspace(0.01, 0.1, 11)] * 2)
        with pytest.raises(ValueError, match="shape \\(N, 3\\)"):
            GeoFPTAXTracerSpectrum3Poles(k=k_2d, basis='scoccimarro')
    
    def test_k_validation(self):
        """GeoFPTAXTracerSpectrum3Poles: k array shape validation based on basis."""
        from desilike.theories.galaxy_clustering.full_shape import GeoFPTAXTracerSpectrum3Poles
        
        # Sugiyama expects (N, 2)
        k_2d = np.column_stack([np.linspace(0.01, 0.1, 11)] * 2)
        theory_sugiyama = GeoFPTAXTracerSpectrum3Poles(k=k_2d, basis='sugiyama')
        _check(_compile(theory_sugiyama)(), 'Sugiyama with (N,2) k')
        
        # Wrong shape for Sugiyama should raise error
        k_3d = np.column_stack([np.linspace(0.01, 0.1, 11)] * 3)
        with pytest.raises(ValueError, match=r"basis='sugiyama'.*shape \(N, 2\)"):
            GeoFPTAXTracerSpectrum3Poles(k=k_3d, basis='sugiyama')
        
        # Scoccimarro expects (N, 3)
        theory_scoccimarro = GeoFPTAXTracerSpectrum3Poles(k=k_3d, basis='scoccimarro')
        _check(_compile(theory_scoccimarro)(), 'Scoccimarro with (N,3) k')
        
        # Wrong shape for Scoccimarro should raise error
        with pytest.raises(ValueError, match=r"basis='scoccimarro'.*shape \(N, 3\)"):
            GeoFPTAXTracerSpectrum3Poles(k=k_2d, basis='scoccimarro')
        
        # Invalid triangles for Scoccimarro should raise error
        k_invalid = np.array([[0.1, 0.1, 0.3]])  # violates triangle inequality
        with pytest.raises(ValueError, match="triangle inequality"):
            GeoFPTAXTracerSpectrum3Poles(k=k_invalid, basis='scoccimarro')
    
    def test_integration_with_template(self):
        """GeoFPTAXTracerSpectrum3Poles: integration with DirectSpectrum2Template."""
        from desilike.theories.galaxy_clustering.full_shape import GeoFPTAXTracerSpectrum3Poles
        from desilike.theories.galaxy_clustering.template import DirectSpectrum2Template, ShapeFitSpectrum2Template
        
        k = np.column_stack([np.linspace(0.02, 0.1, 8)] * 2)
        
        # Test with explicit template
        template = DirectSpectrum2Template(engine='eisenstein_hu', z=0.5)
        theory = GeoFPTAXTracerSpectrum3Poles(k=k, template=template, num_points=5)
        result = _compile(theory)()
        _check(result, 'GeoFPTAXTracerSpectrum3Poles with explicit template')
        assert result.shape == (len(theory.ells), len(k))
        
        # Verify that changing template parameters affects the result
        template2 = DirectSpectrum2Template(engine='eisenstein_hu', z=0.8)
        theory2 = GeoFPTAXTracerSpectrum3Poles(k=k, template=template2, num_points=5)
        result2 = _compile(theory2)()
        assert not np.allclose(result, result2), 'Result should change with different template'


        template3 = ShapeFitSpectrum2Template(z=0.8)
        theory3 = GeoFPTAXTracerSpectrum3Poles(k=k, template=template3, num_points=5)
        result3 = _compile(theory3)()
        assert not np.allclose(result, result3), 'Result should change with ShapeFit template'
    
    def test_num_points_sensitivity(self):
        """GeoFPTAXTracerSpectrum3Poles: verify that num_points affects accuracy."""
        from desilike.theories.galaxy_clustering.full_shape import GeoFPTAXTracerSpectrum3Poles
        
        k = np.column_stack([np.linspace(0.02, 0.08, 5)] * 2)
        
        # Low precision
        theory_low = GeoFPTAXTracerSpectrum3Poles(k=k, num_points=5)
        result_low = _compile(theory_low)()
        
        # High precision
        theory_high = GeoFPTAXTracerSpectrum3Poles(k=k, num_points=15)
        result_high = _compile(theory_high)()
        
        # Results should be similar but not identical
        # (higher num_points should be more accurate)
        reldiff = np.max(np.abs(result_high - result_low) / (np.abs(result_high) + 1e-30))
        assert reldiff < 0.1, f'Low and high precision results differ by {reldiff:.3f}'
    
    def test_emulated(self):
        """GeoFPTAXPTSpectrum2Poles emulated as pt= in bispectrum."""
        from desilike import build
        from desilike.theories.galaxy_clustering.template import DirectSpectrum2Template, ShapeFitSpectrum2Template
        try:
            from desilike.theories.galaxy_clustering.full_shape import (
                GeoFPTAXPTSpectrum2Poles,
                GeoFPTAXTracerSpectrum3Poles,
            )
        except ImportError:
            pytest.skip("GeoFPTAXPTSpectrum2Poles not available yet; skipping emulation test.")
        
        # GeoFPTAXTracerSpectrum3Poles expects a 2D (k1, k2) grid, 
        # while GeoFPTAXPTSpectrum2Poles expects a 1D k grid.
        k_2d = np.column_stack([np.linspace(0.02, 0.1, 11)] * 2)
        k_1d = np.linspace(0.02, 0.1, 11)
        ells = ((0, 0, 0), (2, 0, 2))
        
        # 1. Exact pipeline (using the default internal 1-loop computation)
        pipe_exact = build(GeoFPTAXTracerSpectrum3Poles(k=k_2d, ells=ells))
        
        # 2. Emulated pipeline: replace the internal PT with an emulator
        # Note: This requires GeoFPTAXTracerSpectrum3Poles to accept a `pt` argument,
        # following the standard desilike pattern (e.g., FOLPSTracerSpectrum3Poles).
        try:
            theory_emu = GeoFPTAXTracerSpectrum3Poles(
                k=k_2d, ells=ells, pt=GeoFPTAXPTSpectrum2Poles(k=k_1d, ells=(0,)),
            )
            # _emulate fits a degree-1 Taylor expansion on the PT calculator and 
            # replaces it in-place, then compiles the full tracer pipeline.
            _check_emulator(pipe_exact, _emulate(theory_emu), shift_param='logA')
        except TypeError:
            # Gracefully skip if the `pt` argument hasn't been added to the tracer yet
            pytest.skip("GeoFPTAXTracerSpectrum3Poles does not yet accept a `pt` argument; skipping emulation test.")


    def test_pt_emulated(self):
        """GeoFPTAXPTSpectrum2Poles emulated directly (bypassing the bispectrum tracer).
        This avoids the large amplitudes and non-linear bias expansion of the bispectrum,
        which can easily cause a 1st-order Taylor emulator to exceed tight tolerances."""
        from desilike import build
        from desilike.emulators import Emulator, Space
        from desilike.theories.galaxy_clustering.full_shape import GeoFPTAXPTSpectrum2Poles
        
        k = np.linspace(0.02, 0.2, 20)
        theory = GeoFPTAXPTSpectrum2Poles(k=k)
        pipe_exact = build(theory)
        
        # Emulate the PT directly. Ported from the legacy `TaylorEmulator`, which this branch's
        # emulator refactor replaced: the box now comes from a `Space` rather than from an
        # expansion order, and `train` from `fit`. `_fd_box` gives the same finite-difference
        # steps the old expansion used, so this stays the test it was.
        emu = Emulator(theory, Space(bounds=_fd_box(theory)))
        emu.train(budget=1, verbose=False)
        pipe_emu = build(emu.to_calculator())
        
        # 1. Check center (exact match)
        center = {p.name: p.value for p in pipe_exact.params}
        np.testing.assert_allclose(
            np.asarray(pipe_emu(center)), 
            np.asarray(pipe_exact(center)),
            atol=1e-5, rtol=0., 
            err_msg='PT emulator mismatch at expansion center'
        )
        
        # 2. Check shifted (relative error)
        # GeoFPTAX PT depends on cosmological parameters via the template, e.g., logA
        shift_param = 'logA'
        if shift_param in center:
            shifted = {**center, shift_param: center[shift_param] * 1.05}
            exact_s = np.asarray(pipe_exact(shifted))
            emu_s = np.asarray(pipe_emu(shifted))
            reldiff = float(np.max(np.abs(emu_s - exact_s) / (np.abs(exact_s) + 1e-30)))
            assert reldiff < 0.10, f'[{shift_param}+5%] PT max reldiff={reldiff:.3f} > 0.10'

        
def test_jit():

    from desilike import build, get_params
    from desilike.theories import CosmoprimoCosmology
    from desilike.theories.galaxy_clustering import DirectSpectrum2Template, FOLPSTracerSpectrum2Poles
    k = np.linspace(0.02, 0.3, 20)
    ells = (0, 2)
    for engine in ['camb', 'eisenstein_hu']:
        cosmo = CosmoprimoCosmology(engine=engine)
        template = DirectSpectrum2Template(cosmo=cosmo, z=1.)
        pipe = build(FOLPSTracerSpectrum2Poles(k=k, ells=ells, template=template))

        pipe_jit = jax.jit(pipe)
        for i in range(3):
            params = {param.name: param.prior.sample(key=jax.random.key(42 + i)) for param in get_params(cosmo).select(varied=True)}
            poles = pipe(params)
            poles_jit = pipe_jit(params)
            assert np.allclose(poles_jit, poles)



def test_compile_input():
    """
    Demonstrates ``build(root, input=fn)``: feed pre-computed cosmological results
    from an external pipeline into a theory pipeline via the ``input`` callable.

    Design
    ------
    ``cosmo_ext`` (CosmoprimoCosmology) runs the real solver and exposes its
    computed arrays as JAX leaves via ``tree_flatten``.

    ``cosmo`` (PrimordialCosmology) is a lightweight proxy in the theory graph: its
    ``__call__`` is a no-op when ``_results`` is already populated, so it acts as a
    pass-through holder for externally provided results.

    ``pipe_ext`` compiles ``cosmo_ext`` and returns its leaves on each call.
    ``pipe`` compiles the theory with an ``input`` callable that injects the
    pre-computed cosmo results into the proxy for side-effects only.
    The parameter dict is passed as the second positional argument::

        cosmo_leaves = pipe_ext(cosmo_params)          # run external cosmo
        poles = pipe(cosmo_leaves, bias_params)        # inject + theory params
    """
    from desilike.base import build, get_params
    from desilike.theories import PrimordialCosmology, CosmoprimoCosmology
    from desilike.theories.galaxy_clustering import DirectSpectrum2Template, KaiserTracerSpectrum2Poles

    k = np.linspace(0.02, 0.3, 20)

    # cosmo_ext: the real solver (eisenstein_hu is JAX-native, not truly external,
    # but the pattern works identically for camb/class).
    cosmo_ext = CosmoprimoCosmology(engine='eisenstein_hu')

    # cosmo: a lightweight proxy that holds results but does not run a solver.
    # Uses the same Parameter objects as cosmo_ext so naming is consistent.
    cosmo = PrimordialCosmology(params=get_params(cosmo_ext))

    template = DirectSpectrum2Template(cosmo=cosmo, z=1.)
    theory = KaiserTracerSpectrum2Poles(k=k, template=template)

    # input callable: pure side-effect — injects pre-computed cosmo results into
    # the proxy.  The parameter dict is passed separately as the second arg to pipe.
    # `cosmo_ext_aux` is bound below, before this is ever called.
    def input_fn(cosmo_leaves):
        proxy = PrimordialCosmology.tree_unflatten(cosmo_ext_aux, cosmo_leaves)
        cosmo._results = proxy._results

    # Compile the theory FIRST: the build registers on the cosmology what the template reads from it,
    # so before this `cosmo._requirements` holds nothing of what the theory reads -- and cosmo_ext
    # would then be asked for none of it, leaving the proxy to fill the spectra with its zero
    # placeholders and the poles to come out NaN.
    pipe = build(theory, input=input_fn)

    # Register on cosmo_ext the requirements that the build registered on cosmo.
    # Conversion: cosmo._requirements format  →  add_requirements dict format.  A spec carries a
    # coordinate only when it was registered with one (`params.*` has neither z nor k).
    ext_reqs = {}
    for (method_key, static_items), spec in cosmo._requirements.items():
        entries = ext_reqs.setdefault(method_key, [])
        base = dict(static_items)
        if 'k' in spec:
            base['k'] = spec['k']
        if 'z' in spec:
            entries.extend({**base, 'z': float(z_val)} for z_val in spec['z'])
        else:
            entries.append(base)
    cosmo_ext.add_requirements(ext_reqs)

    # Compile cosmo_ext: output is the flat list of JAX leaves
    # [param_marker, results_0, results_1, ...].
    pipe_ext = build(cosmo_ext, output=lambda: cosmo_ext.tree_flatten()[0])
    # Capture aux (engine + ordered_specs) after build so __post_init__ has run.
    _, cosmo_ext_aux = cosmo_ext.tree_flatten()

    # Separate the compiled params into cosmo vs bias sets.
    ext_param_names = {p.name for p in pipe_ext.params}
    all_defaults = {p.name: p.value for p in pipe.params}
    cosmo_defaults = {name: val for name, val in all_defaults.items() if name in ext_param_names}
    bias_defaults = {name: val for name, val in all_defaults.items() if name not in ext_param_names}

    # Run external cosmo pipeline to get pre-computed leaves.
    cosmo_leaves = pipe_ext(cosmo_defaults)

    # Feed pre-computed cosmo results into the theory pipeline.
    poles = pipe(cosmo_leaves, bias_defaults)
    _check(poles, 'test_compile_input')

    # jax.jit(pipe): input_fn runs as a Python side-effect at trace time; the JAX
    # computation graph then includes the full data-flow from cosmo_leaves to poles.
    poles_jit = jax.jit(pipe)(cosmo_leaves, bias_defaults)
    np.testing.assert_allclose(np.asarray(poles_jit), np.asarray(poles), rtol=1e-5)

    # Cross-check: the same result should come from the monolithic pipeline.
    cosmo_full = CosmoprimoCosmology(engine='eisenstein_hu')
    template_full = DirectSpectrum2Template(cosmo=cosmo_full, z=1.)
    theory_full = KaiserTracerSpectrum2Poles(k=k, template=template_full)
    pipe_full = build(theory_full)
    ref = np.asarray(pipe_full(all_defaults))
    np.testing.assert_allclose(np.asarray(poles), ref, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(poles_jit), ref, rtol=1e-5)





if __name__ == '__main__':

    test = TestREPTVelocileptors()
    test.test_fixed_template_jit_timing()
