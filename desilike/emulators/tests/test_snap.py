"""Tests of the snap of calculators deployed from emulators: two emulators of one calculator, differing in their trained arrays alone, run as
one snap group (see `CalculatorEmulator.snap_flatten`), whatever their engine."""

import functools

import jax
import numpy as np
import pytest
from jax import numpy as jnp

from desilike.base import Calculator, Variable, build
from desilike.context import override
from desilike.emulators import Emulator, Space, engines
from desilike.emulators.api import CalculatorEmulator

K = np.linspace(0.01, 0.3, 20)

#: Options of each engine, small enough for the suite.
ENGINE_OPTIONS = {'chebyshev': dict(budget=3), 'polynomial': dict(order=3), 'taylor': dict(order=2),
                  'mlp': dict(nsamples=128, nhidden=(16, 16), epochs=50, patience=20)}

PARAMS = {'h': 0.72, 'amplitude': 1.3}


class Tilted(Calculator):
    """A spectrum whose tilt, set at construction, is not a parameter: emulators of two tilts differ in their trained arrays alone."""

    def __init__(self, h=0.7, amplitude=1., tilt=-1.5):
        self.h = h
        self.amplitude = amplitude

    def __post_init__(self, h=0.7, amplitude=1., tilt=-1.5):
        self._tilt = float(tilt)

    def __call__(self):
        self.pk = self.amplitude * K**self._tilt * (1. + self.h * K)
        return self.pk

    def tree_flatten(self):
        return [self.pk], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.pk = children[0]
        return obj


class Pair(Calculator):
    """The root, reading two spectra through their attributes."""

    def __init__(self, first=None, second=None):
        self.first = first
        self.second = second

    def __call__(self):
        self.total = jnp.sum(self.first.pk * self.second.pk)
        return self.total

    def tree_flatten(self):
        return [self.total], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.total = children[0]
        return obj


def _trained_emulators(engine, cls=None, emulator_options=({}, {})):
    """Two trained emulators of :class:`Tilted` (tilts -1.5 and -1) on the same parameters, over one box, of *engine*."""
    if engine == 'mlp':
        pytest.importorskip('optax')
    h, amplitude = Variable('h', value=0.7), Variable('amplitude', value=1.)
    space = Space(bounds={'h': (0.6, 0.8), 'amplitude': (0.5, 2.)})
    return [Emulator(Tilted(h=h, amplitude=amplitude, tilt=tilt), space, cls=cls, engine=engine, **ENGINE_OPTIONS[engine], **options).train()
            for tilt, options in zip([-1.5, -1.], emulator_options)]


def _assert_snap_is_exact(graph):
    """The graph's value and gradient are the unsnapped graph's."""
    with override(graph, snap=False):
        reference_value = jax.jit(graph)(PARAMS)
        reference_gradient = jax.jit(jax.grad(graph))(PARAMS)
    assert np.allclose(jax.jit(graph)(PARAMS), reference_value, rtol=1e-10, atol=0.)
    gradient = jax.jit(jax.grad(graph))(PARAMS)
    for name in PARAMS:
        assert np.allclose(gradient[name], reference_gradient[name], rtol=1e-10, atol=1e-12), name


@pytest.mark.parametrize('engine', list(ENGINE_OPTIONS))
def test_calculators_deployed_from_emulators_of_any_engine_run_as_one_snap_group(engine):
    """The engines' trained arrays are the snap children, which differ: the deployed calculators run as one group, with the unsnapped value
    and gradient."""
    graph = build(Pair(*[emulator.to_calculator() for emulator in _trained_emulators(engine)]))
    groups = [(type(plan['members'][0]).__name__, len(plan['members'])) for plan in graph._snap_plans]
    assert groups == [('EmulatedTilted', 2)], groups
    assert any(stacked is not None for stacked in graph._snap_plans[0]['children_stacked']), 'the trained arrays differ'
    _assert_snap_is_exact(graph)


@pytest.mark.parametrize('engine', list(ENGINE_OPTIONS))
def test_emulators_read_back_keep_their_snap(engine, tmp_path):
    """Read back, the engines are of the desilike classes, and the calculators deployed from them run as one group, predicting as before."""
    emulators = _trained_emulators(engine)
    reloaded = [Emulator.read(emulator.write(str(tmp_path / f'tilted{index:d}.h5'))) for index, emulator in enumerate(emulators)]
    for emulator in reloaded:
        assert all(type(fit).__module__ == engines.__name__ and fit.name == engine for fit, _, _ in emulator._engines.values())
    graph = build(Pair(*[emulator.to_calculator() for emulator in reloaded]))
    assert [len(plan['members']) for plan in graph._snap_plans] == [2]
    _assert_snap_is_exact(graph)
    reference = build(Pair(*[emulator.to_calculator() for emulator in emulators]))
    assert np.allclose(jax.jit(graph)(PARAMS), jax.jit(reference)(PARAMS), rtol=1e-12, atol=0.)


@functools.cache
def _scaled_pk_method(scale):
    """Return the method `ScaledEmulator` adds, one per *scale*: deployments of the same scale hold the same function."""

    def scaled_pk(self):
        return scale * self.pk

    return scaled_pk


class ScaledEmulator(CalculatorEmulator):
    """Adds to the deployed calculator a method reading its spectrum, closing over a scale of its own."""

    def __init__(self, calculator, space, scale=2., **options):
        self.scale = float(scale)
        super().__init__(calculator, space, **options)

    def emulator_namespace(self):
        return {'scaled_pk': _scaled_pk_method(self.scale)}


class Reader(Calculator):
    """Reads a spectrum through the method its emulator adds; it runs as one call with readers of spectra of one kind."""

    def __init__(self, spectrum=None):
        self.spectrum = spectrum

    def __call__(self):
        self.power = self.spectrum.scaled_pk()
        return self.power

    def tree_flatten(self):
        return [self.power], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.power = children[0]
        return obj

    def snap_flatten(self):
        return (), None

    def snap_unflatten(self, children):
        pass


class ReaderPair(Pair):
    """The root, reading two readers."""

    def __call__(self):
        self.total = jnp.sum(self.first.power * self.second.power)
        return self.total


@pytest.mark.parametrize('scales, groups', [((2., 2.), [('EmulatedTilted', 2), ('Reader', 2)]), ((2., 3.), [])])
def test_deployments_whose_emulator_adds_methods_run_as_one_snap_group_when_the_methods_are_the_same(scales, groups):
    """The methods an emulator adds (`emulator_namespace`) are equal to themselves only, and made once per scale: with the same scale,
    the deployed calculators run as one group, and so do the readers calling the method; with different scales, neither do, as the
    batched readers would call the first spectrum's method. The graph gives the unsnapped value and gradient."""
    emulators = _trained_emulators('chebyshev', cls=ScaledEmulator, emulator_options=[{'scale': scale} for scale in scales])
    graph = build(ReaderPair(*[Reader(spectrum=emulator.to_calculator()) for emulator in emulators]))
    assert sorted((type(plan['members'][0]).__name__, len(plan['members'])) for plan in graph._snap_plans) == groups
    _assert_snap_is_exact(graph)
