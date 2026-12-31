"""Tests for the power spectrum templates and the extractors of compressed parameters: snap, and their AP parameters renamed by the user."""

import numpy as np
import jax
import pytest


_K = np.geomspace(1e-3, 0.5, 60)


def _assert_snap_matches_unsnapped(calculators, expected_groups):
    """Minus the sum of the squared outputs of *calculators* (what reads them downstream, the roots not being snapped): the snap groups
    *expected_groups* form, and the value and gradient, every varied parameter shifted (more in namespace 'LRG2'), are those of the
    unsnapped graph."""
    from desilike.base import Likelihood, build
    from desilike.context import override

    class SquaredOutputs(Likelihood):

        def __init__(self, calculators):
            self.calculators = list(calculators)

        def __call__(self):
            self.logpdf = -sum(jax.numpy.sum(leaf**2) for calculator in self.calculators for leaf in jax.tree_util.tree_leaves(calculator.tree_flatten()[0]))
            return self.logpdf

    pipe = build(SquaredOutputs(calculators))
    groups = {type(plan['members'][0]).__name__ for plan in pipe._snap_plans}
    assert set(expected_groups) <= groups, groups
    values = {param.name: param.value * 1.01 + (0.02 if param.namespace == 'LRG2' else 0.01) for param in pipe.params.select(varied=True)}
    function = lambda values: pipe(values)
    with override(pipe, snap=False):
        reference_value = jax.jit(function)(values)
        reference_gradient = jax.jit(jax.grad(function))(values) if values else {}
    assert np.allclose(jax.jit(function)(values), reference_value, rtol=1e-10, atol=0.)
    gradient = jax.jit(jax.grad(function))(values) if values else {}
    for name in values:
        assert np.allclose(gradient[name], reference_gradient[name], rtol=1e-8, atol=1e-10 * np.abs(reference_value)), name


_TEMPLATES = ['BAOSpectrum2Template', 'FixedSpectrum2Template', 'ShapeFitSpectrum2Template', 'BAOPhaseShiftSpectrum2Template', 'TurnOverSpectrum2Template',
              'DirectSpectrum2Template', 'DirectWiggleSplitSpectrum2Template']


@pytest.mark.parametrize('name', _TEMPLATES)
def test_snap_templates_match_unsnapped(name):
    """Two templates at two redshifts (their fiducial spectra, growth rates and distances batched), their own parameters renamed by tracer,
    run as one vmapped call in traced graphs: the value and gradient of the unsnapped graph."""
    from desilike.theories import CosmoprimoCosmology
    from desilike.theories.galaxy_clustering import template as module

    cosmo = CosmoprimoCosmology(engine='eisenstein_hu')
    options = {'cosmo': cosmo} if name.startswith('Direct') else {'engine': 'eisenstein_hu'} if name.startswith('Fixed') else {}
    templates = []
    for tracer, z in [('LRG1', 0.5), ('LRG2', 0.8)]:
        template = getattr(module, name)(k=_K, z=z, **options)
        # the parameters of the template itself, not those of the cosmology the direct ones share
        for param in getattr(template, 'params', ()):
            param.update(namespace=tracer)
        templates.append(template)
    _assert_snap_matches_unsnapped(templates, [name])


_EXTRACTORS = ['BAOTheory', 'BAOPhaseShiftTheory', 'TurnOverTheory', 'ShapeFitTheory', 'ScalingScalars']


@pytest.mark.parametrize('name', _EXTRACTORS)
def test_snap_extractors_match_unsnapped(name):
    """Two extractors at two redshifts (their fiducial distances batched, the cosmology read at their own redshifts) run as one vmapped call
    in traced graphs: the value and gradient in the cosmological parameters of the unsnapped graph."""
    import cosmoprimo
    from desilike.theories import CosmoprimoCosmology
    from desilike.theories.galaxy_clustering import template as module

    fiducial = cosmoprimo.fiducial.DESI(engine='eisenstein_hu')
    cosmo = CosmoprimoCosmology(engine='eisenstein_hu', fiducial=fiducial)
    _assert_snap_matches_unsnapped([getattr(module, name)(z=z, fiducial=fiducial, cosmo=cosmo) for z in [0.5, 0.8]], [name])


@pytest.mark.parametrize('name', ['BAOSpectrum2Template', 'ShapeFitSpectrum2Template', 'TurnOverSpectrum2Template'])
def test_renamed_ap_parameters(name):
    """AP parameters renamed by the user (``param.update(namespace=...)``) are read by their basename: the template, built and called,
    gives (qpar, qper) from LRG1.qpar and LRG1.qper."""
    from desilike.base import Likelihood, build
    from desilike.theories.galaxy_clustering import template as module

    class ReadAP(Likelihood):
        """qpar + 10 qper of the template."""

        def __init__(self, template):
            self.template = template

        def __call__(self):
            self.logpdf = self.template.qpar + 10. * self.template.qper
            return self.logpdf

    template = getattr(module, name)(k=_K, z=0.5, apmode='qparqper')
    for param in template.params:
        param.update(namespace='LRG1')
    pipe = build(ReadAP(template))
    assert {'LRG1.qpar', 'LRG1.qper'} <= set(pipe.params.names())
    assert np.isclose(pipe({'LRG1.qpar': 1.03, 'LRG1.qper': 0.98}), 1.03 + 10. * 0.98, rtol=1e-12, atol=0.)


@pytest.mark.parametrize('name', ['BAOSpectrum2Template', 'ShapeFitSpectrum2Template'])
def test_snap_pts_read_each_template_ap(name):
    """Kaiser pts over two templates whose AP parameters, renamed by the user, differ run as one vmapped call in traced graphs, the pt
    reading the first member's template with each member's outputs: each pt distorted by its own template's (qpar, qper), read by
    ``ap_k_mu`` from the outputs, as in the unsnapped graph."""
    from desilike import get_params
    from desilike.theories.galaxy_clustering import KaiserPTSpectrum2Poles, template as module

    pts = []
    for tracer, z in [('LRG1', 0.5), ('LRG2', 0.8)]:
        template = getattr(module, name)(z=z)
        for param in template.params:
            param.update(namespace=tracer)
        pts.append(KaiserPTSpectrum2Poles(k=np.linspace(0.02, 0.2, 10), template=template))
        # the namespace kept through the pt's update of the template's k: the two templates' AP parameters are distinct
        assert {f'{tracer}.qpar', f'{tracer}.qper'} <= set(get_params(pts[-1]).names())
    _assert_snap_matches_unsnapped(pts, ['KaiserPTSpectrum2Poles', name])
