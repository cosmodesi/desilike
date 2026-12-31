"""Tests for `desilike.emulators.emulate`.

The first test is the important one: it pins the behaviour whose absence invalidated a whole
comparison in practice.
"""

import numpy as np
import pytest

from desilike.base import Calculator, Variable
from desilike.emulators import Emulator, emulate, Space

K = np.linspace(0.01, 0.3, 20)


class Toy(Calculator):
    """A minimal calculator exposing `h` (not `H0`) and `amplitude`."""

    def __init__(self, h=0.7, amplitude=1.):
        self.h = h
        self.amplitude = amplitude

    def __call__(self):
        self.pk = self.amplitude * K**(-1.5) * (1. + self.h * K)
        return self.pk

    def tree_flatten(self):
        return [self.pk], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.pk = children[0]
        return obj


def toy():
    return Toy(h=Variable('h', value=0.7), amplitude=Variable('amplitude', value=1.))


def box():
    return Space(bounds={'h': (0.6, 0.8), 'amplitude': (0.5, 2.)})


def test_unknown_parameter_raises_instead_of_being_ignored():
    """CompiledGraph merges the given dict with defaults and reads only the names it knows, so
    'H0' would be silently dropped and h left at its default -- which is exactly how a whole
    comparison ran with one parameter frozen and nothing said so."""
    emu = Emulator(toy(), box())
    with pytest.raises(ValueError, match='H0'):
        emu.compute({'H0': 70., 'amplitude': 1.2})


def test_the_error_suggests_a_close_name():
    emu = Emulator(toy(), box())
    with pytest.raises(ValueError, match='did you mean'):
        emu.compute({'amplitud': 1.})


def test_the_calculators_pytree_state_is_what_is_emulated():
    """Not the return value: a calculator used as a dependency is read through its attributes."""
    emu = Emulator(toy(), box())
    low = emu.compute({'h': 0.65, 'amplitude': 1.})
    high = emu.compute({'h': 0.75, 'amplitude': 2.})
    assert set(low) == {'0'}
    assert not np.allclose(low['0'], high['0'])
    assert np.allclose(high['0'] / 2., emu.compute({'h': 0.75, 'amplitude': 1.})['0'])


def test_emulate_a_desilike_calculator_end_to_end():
    emu = Emulator(toy(), box()).train(budget=3)
    point = {'h': 0.72, 'amplitude': 1.3}
    assert np.allclose(emu.predict(**point)['0'],
                       emu.compute(point)['0'], rtol=1e-6)


def test_deployed_emulator_reports_its_box_as_a_constraint():
    """Outside the trained box a deployed emulator predicts at the clipped point -- not silently:
    each of the emulator's constraints (cosmoprimo's ``constraints()``: the box, the node cloud) is a
    Constraint node of its own (eager and under jit), which a Posterior turns into a hard wall by
    default and a soft one in ``override(posterior, constraints='soft')``."""
    import jax
    from cosmoprimo.emulators.tools import Emulator as CosmoprimoEmulator
    from desilike import override
    from desilike.base import build, get_params, GaussianLikelihood, Posterior
    if not hasattr(CosmoprimoEmulator, 'constraints'):
        pytest.skip('this cosmoprimo has no emulator constraints')

    emulator = Emulator(toy(), box()).train(budget=3)
    emulated = emulator.to_calculator()
    graph = build(emulated)
    listed = get_params(graph, filter='constraint')
    assert sorted(param.basename for param in listed) == ['box']   # a bounds-only space: the nodes fill the box
    assert all(param.namespace.startswith('emulator_Toy_') for param in listed)
    name = next(param.name for param in listed if param.basename == 'box')

    inside = {'h': 0.72, 'amplitude': 1.3}
    graph(inside)
    assert all(float(np.asarray(param.value)) == 0. for param in listed)
    assert np.allclose(emulated.pk, emulator.predict(**inside)['0'], rtol=1e-12)

    outside = {'h': 0.9, 'amplitude': 1.3}   # 0.1 above the box (0.6, 0.8): half its width
    graph(outside)
    assert np.allclose(float(np.asarray(listed[name].value)), 0.5)
    assert np.allclose(emulated.pk, emulator.predict(h=0.8, amplitude=1.3)['0'], rtol=1e-12)
    _, derived = jax.jit(lambda params: graph(params, return_derived=True))(outside)
    assert np.allclose(float(derived[name]), 0.5)

    class Likelihood(GaussianLikelihood):

        def __init__(self, theory):
            self.theory = theory
            self.flatdata = np.asarray(emulator.predict(**inside)['0'])
            self.precision = np.eye(len(K)) * 1e4

        def __call__(self):
            self.flattheory = self.theory.pk
            return super().__call__()

    posterior = build(Posterior(Likelihood(emulator.to_calculator())))
    assert np.isfinite(float(posterior(inside)))
    assert float(posterior(outside)) == -np.inf
    with override(posterior, constraints=None):
        free = float(posterior(outside))
    with override(posterior, constraints='soft'):
        assert np.allclose(float(posterior(outside)), free - 0.5 * (0.5 / 0.01) ** 2)


def test_partial_parameters_use_defaults():
    """Omitting a parameter is fine -- only unknown names are an error."""
    emu = Emulator(toy(), box())
    assert np.allclose(emu.compute({'h': 0.7})['0'],
                       emu.compute({'h': 0.7, 'amplitude': 1.})['0'])


def test_to_calculator_gives_back_the_original_class():
    """No adapter to type, and what comes back is a calculator of the same class.

    Driven through the graph, as desilike drives calculators: values come from the parameter
    nodes, not from attributes set on the instance. On a real theory the cosmological parameters
    live on a sub-calculator (the template) and are not attributes of the theory at all.
    """
    from desilike.base import build

    emulated = Emulator(toy(), box()).train(budget=3).to_calculator()
    assert isinstance(emulated, Toy)

    point = {'h': 0.72, 'amplitude': 1.3}
    reference = toy()
    build(emulated)(point)
    build(reference)(point)
    assert np.allclose(emulated.pk, reference.pk, rtol=1e-6)


def test_space_is_derived_from_the_parameters_when_omitted():
    """A convenience, not a recommendation -- ref limits are a box, and a covariance is worth
    orders of magnitude more."""
    from desilike.parameter import Parameter

    # ref limits live on Parameter (Variable has none): the emulator reads ref, not prior,
    # because the region to cover is the posterior
    calculator = Toy(h=Parameter('h', value=0.7, ref={'limits': [0.65, 0.75]}),
                     amplitude=Parameter('amplitude', value=1., ref={'limits': [0.8, 1.2]}))
    space = Space(calculator)
    assert set(space.params) == {'h', 'amplitude'}
    assert space.limits['h'] == (0.65, 0.75)

    from desilike.base import build

    emulated = Emulator(calculator).train(budget=3).to_calculator()  # space derived
    point = {'h': 0.70, 'amplitude': 1.05}
    reference = Toy(h=Parameter('h', value=0.7, ref={'limits': [0.65, 0.75]}),
                    amplitude=Parameter('amplitude', value=1., ref={'limits': [0.8, 1.2]}))
    build(emulated)(point)
    build(reference)(point)
    assert np.allclose(emulated.pk, reference.pk, rtol=1e-6)


class Parent(Calculator):
    """Reads its child through an attribute, as a real parent does."""

    def __init__(self, child=None):
        self.child = child

    def __call__(self):
        self.total = self.child.pk.sum()
        return self.total

    def tree_flatten(self):
        return [self.total], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.total = children[0]
        return obj


def test_emulated_calculator_substitutes_into_a_parent():
    """The use case: emulate an expensive sub-calculator and swap it into the pipeline.

    `update()` is only legal during construction (it raises on a constructed node), so the
    supported route is `replace(parent, old, new)` followed by a recompile.
    """
    from desilike.base import build

    child = toy()
    parent = Parent(child=child)
    reference = build(parent)({'h': 0.71, 'amplitude': 1.4})

    emulated_child = Emulator(child, box()).train(budget=3).to_calculator()
    swapped = Parent(child=emulated_child)
    graph = build(swapped)
    assert {param.name for param in graph.params} >= {'h', 'amplitude'}
    assert np.allclose(np.asarray(graph({'h': 0.71, 'amplitude': 1.4})),
                       np.asarray(reference), rtol=1e-5)


def test_replace_swaps_the_dependency_in_place():
    from desilike.base import build, replace

    child = toy()
    parent = Parent(child=child)
    reference = build(parent)({'h': 0.69, 'amplitude': 0.9})

    emulated_child = Emulator(child, box()).train(budget=3).to_calculator()
    replace(parent, child, emulated_child)
    assert np.allclose(np.asarray(build(parent)({'h': 0.69, 'amplitude': 0.9})),
                       np.asarray(reference), rtol=1e-5)


def test_a_subclass_can_divide_out_what_a_theory_knows():
    """The extension point: `pk` is exactly linear in `amplitude`, so a subclass takes it off the
    grid -- without the calculator, the target or `emulate` changing at all."""
    from desilike.emulators.api import CalculatorEmulator

    class Scaled(CalculatorEmulator):

        def select_params(self, names):
            return [name for name in names if name != 'amplitude']

        def transform(self, values, params):
            return {name: value / params['amplitude'] for name, value in values.items()}

        def inverse_transform(self, values, params):
            return {name: value * params['amplitude'] for name, value in values.items()}

    emu = Emulator(toy(), box(), cls=Scaled).train(budget=3)
    assert emu.params == ['h'] and emu.exact_params == ['amplitude']
    point = {'h': 0.72, 'amplitude': 1.3}
    assert np.allclose(emu.predict(**point)['0'], emu.compute(point)['0'], rtol=1e-6)


def test_emulate_builds_and_trains_in_one_call():
    """`Emulator` builds; `emulate` also pays."""
    from desilike.base import build

    emulated = emulate(toy(), box(), budget=3).to_calculator()
    point = {'h': 0.72, 'amplitude': 1.3}
    reference = toy()
    build(emulated)(point)
    build(reference)(point)
    assert np.allclose(emulated.pk, reference.pk, rtol=1e-6)


def test_an_emulated_calculator_responds_to_parameters_on_a_SUB_calculator():
    """The regression the toy tests missed for a while.

    `Toy` holds its own parameter nodes, so reading a dict of nodes captured at fit time happened
    to work. A real theory does not: its cosmological parameters live on a sub-calculator, the
    graph evaluates a copy of the tree, and the captured nodes belong to a different copy whose
    `.value` never leaves its construction default. Measured before the fix: an emulated pt
    returned the fiducial spectrum whatever it was asked for -- silently, and identically to a
    plain emulator, which is what makes it worth a test.
    """
    from desilike.base import build

    child = toy()
    parent = Parent(child=child)
    emulated = emulate(parent, Space(bounds={'h': (0.6, 0.8), 'amplitude': (0.5, 2.)}),
                       budget=3).to_calculator()
    graph = build(emulated)

    def at(point):
        # an emulated calculator's __call__ returns `self`: it is meant as a dependency, read
        # through its attributes
        graph(point)
        return float(np.asarray(emulated.total))

    low, high = at({'h': 0.65, 'amplitude': 0.8}), at({'h': 0.75, 'amplitude': 1.9})
    assert not np.isclose(low, high), 'the emulated calculator ignored its parameters'

    reference = build(Parent(child=toy()))
    assert np.isclose(low, float(np.asarray(reference({'h': 0.65, 'amplitude': 0.8}))), rtol=1e-5)
    assert np.isclose(high, float(np.asarray(reference({'h': 0.75, 'amplitude': 1.9}))), rtol=1e-5)


# ── packing several calculators ───────────────────────────────────────────────

class Shaped(Calculator):
    """Like Toy, with a second parameter, so two of them can share one node."""

    def __init__(self, h=0.7, amplitude=1.):
        self.h, self.amplitude = h, amplitude

    def __call__(self):
        self.pk = self.amplitude * K**(-1.5) * (1. + self.h * K)
        return self.pk

    def tree_flatten(self):
        return [self.pk], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.pk = children[0]
        return obj


def test_a_list_of_calculators_is_refused():
    """Packing was removed: a pack emulated every part with the generic expansion, throwing
    away the routed class each calculator asks for through `get_emulator_cls`."""
    with pytest.raises(TypeError, match='one calculator at a time'):
        Emulator([Shaped(h=Variable('h', value=0.7), amplitude=Variable('amplitude', value=1.))],
                 Space(bounds={'h': (0.6, 0.8)}))


# ── derived parameters ────────────────────────────────────────────────────────

class WithDerived(Calculator):
    """Exposes a derived quantity alongside its state, as a cosmology exposes sigma8."""

    def __init__(self, h=0.7, amplitude=1.):
        self.h, self.amplitude = h, amplitude
        self.scale = Variable('scale', value=0., derived=True)

    def __call__(self):
        self.pk = self.amplitude * K**(-1.5) * (1. + self.h * K)
        self.scale.value = self.amplitude * self.h**2
        return self.pk

    def tree_flatten(self):
        return [self.pk], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.pk = children[0]
        return obj


def test_derived_parameters_are_emulated_and_written_back():
    """A derived quantity is an output of the pipeline. Emulating only the pytree state leaves
    anything downstream reading it stuck on the construction-time default for ever."""
    from desilike.base import build

    calculator = WithDerived(h=Variable('h', value=0.7),
                             amplitude=Variable('amplitude', value=1.))
    emu = Emulator(calculator, Space(bounds={'h': (0.6, 0.8), 'amplitude': (0.5, 2.)}))
    emu.train(budget=3)
    assert 'scale' in emu.derived_names

    point = {'h': 0.72, 'amplitude': 1.3}
    predicted = emu.predict(**point)
    assert np.isclose(np.asarray(predicted['derived.scale']), 1.3 * 0.72**2, rtol=1e-6)

    emulated = emu.to_calculator()
    graph = build(emulated)
    _, derived = graph(point, return_derived=True)
    assert np.isclose(np.asarray(derived['scale']), 1.3 * 0.72**2, rtol=1e-6)
    # and it moves, which is the whole point
    _, other = graph({'h': 0.62, 'amplitude': 0.7}, return_derived=True)
    assert not np.isclose(np.asarray(derived['scale']), np.asarray(other['scale']))


class DictChild(Calculator):
    """A calculator whose state is a dict child, the way a cosmology's requirement results are.

    `CosmoprimoCosmology` flattens to `[parameter dict, {'tt': ..., 'ee': ...}, ...]`, so the
    children are not arrays and the emulator has to reach through the pytree to reach the leaves.
    """

    def __init__(self, h=0.7):
        self.h = h

    def __call__(self):
        self.cl = {'tt': self.h * K, 'ee': self.h**2 * K}
        return self

    def tree_flatten(self):
        return [self.cl], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.cl = children[0]
        return obj


def dict_child():
    return DictChild(h=Variable('h', value=0.7))


def test_a_dict_child_is_flattened_through_the_pytree():
    """`jnp.asarray` on a dict child is `dtype object is not a valid JAX array type`, so the
    children are flattened through the tree rather than one level."""
    emu = Emulator(dict_child(), Space(bounds={'h': (0.6, 0.8)}))
    emu.train(budget=2)
    assert emu.children_leafnames == ['0.ee', '0.tt']
    assert np.allclose(emu.to_calculator()().cl['tt'], 0.7 * K, rtol=1e-10)


def test_a_trained_emulator_round_trips_through_hdf5(tmp_path):
    """The state must hold no live JAX object. Keeping a `PyTreeDef` in it -- the obvious way to
    remember the leaf layout -- makes every emulator of a dict-child calculator unsaveable, and
    only at the end of a training run: 'cannot write PyTreeDef to HDF5'. The leaf paths carry the
    same information and are strings.
    """
    emu = Emulator(dict_child(), Space(bounds={'h': (0.6, 0.8)}))
    emu.train(budget=2)
    reloaded = Emulator.read(emu.write(str(tmp_path / 'dict_child.h5')))

    assert reloaded.children_leafnames == emu.children_leafnames
    before, after = emu.predict(h=0.72), reloaded.predict(h=0.72)
    assert all(np.allclose(after[key], before[key], rtol=1e-12, atol=0.) for key in before)


def test_a_training_restored_entirely_from_a_checkpoint_still_deploys(tmp_path):
    """A checkpoint that covers every node means `compute` is never called, so the pytree
    structure is never captured -- and `to_calculator()` then refused, which defeats checkpoints
    on exactly the long trainings they exist for."""
    checkpoint = str(tmp_path / 'nodes.npz')
    first = Emulator(toy(), box())
    first.train(budget=2, checkpoint=checkpoint, verbose=False)

    restored = Emulator(toy(), box())
    restored.train(budget=2, checkpoint=checkpoint, verbose=False)
    assert np.allclose(restored.predict(h=0.72, amplitude=1.3)['0'],
                       first.predict(h=0.72, amplitude=1.3)['0'], rtol=1e-12)
    # the part that used to raise
    assert restored.to_calculator()() is not None


def test_read_does_not_require_knowing_the_subclass(tmp_path):
    """`Emulator` is a factory -- a function -- so `read` is hung off it, and a saved emulator
    comes back as whatever subclass wrote it without the caller importing that class."""
    emu = Emulator(toy(), box())
    emu.train(budget=2, verbose=False)
    reloaded = Emulator.read(emu.write(str(tmp_path / 'toy.h5')))
    assert np.allclose(reloaded.predict(h=0.72, amplitude=1.3)['0'],
                       emu.predict(h=0.72, amplitude=1.3)['0'], rtol=1e-12)


class TupleChild(Calculator):
    """A calculator whose child is a TUPLE of arrays, not a dict or a bare array.

    The point of persisting jax's own `PyTreeDef`: reassembling from the leaf paths alone cannot
    tell a tuple from a list or a dict, so this would come back the wrong shape -- silently, and
    only once deployed.
    """

    def __init__(self, h=0.7):
        self.h = h

    def __call__(self):
        self.pair = (self.h * K, self.h**2 * K)
        return self

    def tree_flatten(self):
        return [self.pair], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.pair = children[0]
        return obj


def test_a_tuple_child_survives_the_round_trip(tmp_path):
    emu = Emulator(TupleChild(h=Variable('h', value=0.7)), Space(bounds={'h': (0.6, 0.8)}))
    emu.train(budget=2, verbose=False)

    rebuilt = emu.to_calculator()()
    assert isinstance(rebuilt.pair, tuple), f'container type lost: {type(rebuilt.pair).__name__}'
    assert np.allclose(rebuilt.pair[0], 0.7 * K, rtol=1e-10)

    # and through a file, where the structure travels as the pickled aux
    reloaded = Emulator.read(emu.write(str(tmp_path / 'tuple.h5')))
    assert reloaded.children_treedef == emu.children_treedef


# ── Space derived from the parameters: a declared range, never a synthesised one ───────────────

def _toy_with(param):
    from desilike.parameter import Parameter
    return Toy(h=param, amplitude=Parameter('amplitude', value=1., ref={'limits': [0.8, 1.2]}))


def test_space_prefers_an_explicit_fd_range():
    """`fd.limits` is a collocation range declared for exactly this purpose: it wins over `ref`."""
    from desilike.parameter import Parameter
    param = Parameter('h', value=0.7, ref={'limits': [0.65, 0.75]}, fd={'limits': [0.6, 0.8]})
    assert Space(_toy_with(param)).limits['h'] == (0.6, 0.8)


def test_space_uses_ref_limits_when_no_fd_range_is_declared():
    from desilike.parameter import Parameter
    param = Parameter('h', value=0.7, ref={'limits': [0.65, 0.75]})
    assert Space(_toy_with(param)).limits['h'] == (0.65, 0.75)


def test_space_refuses_to_synthesise_a_range_from_a_step_size():
    """A step size is not a range.

    A box synthesised as `value +- nsigma * fd.eps` where nothing was declared was
    measured 2-5x wider than the posterior it had to cover. Raise instead, naming the
    parameter, rather than hand back a box nobody chose.
    """
    from desilike.parameter import Parameter
    param = Parameter('h', value=0.7, prior={'dist': 'norm', 'loc': 0.7, 'scale': np.inf},
                      fd={'eps': 0.01})
    with pytest.raises(ValueError, match="'h'"):
        Space(_toy_with(param))


def test_space_never_leaves_the_prior():
    """The emulator must not be asked for a point the prior forbids."""
    from desilike.parameter import Parameter
    param = Parameter('h', value=0.7, prior={'limits': [0.68, 0.72]}, fd={'limits': [0.55, 0.85]})
    assert Space(_toy_with(param)).limits['h'] == (0.68, 0.72)


def test_space_insets_from_a_downstream_valid_range():
    """`clip` is inset, not merely clipped.

    Nodes include the endpoints, and one landing a ULP outside a downstream emulator's training
    range is refused as non-finite -- which poisons every coefficient, not just that node.
    """
    from desilike.parameter import Parameter
    param = Parameter('h', value=0.7, prior={'limits': [0., 2.]}, fd={'limits': [0.55, 0.85]})
    low, high = Space(_toy_with(param), clip={'h': (0.6, 0.8)}).limits['h']
    assert low > 0.6 and high < 0.8
    assert np.allclose([low, high], [0.6 + 1e-3 * 0.2, 0.8 - 1e-3 * 0.2])


def test_space_bounds_override_the_declared_range():
    """For regions that are not boxes in these coordinates (w0 + wa < 0, say)."""
    from desilike.parameter import Parameter
    param = Parameter('h', value=0.7, ref={'limits': [0.65, 0.75]})
    assert Space(_toy_with(param), bounds={'h': (0.5, 0.9)}).limits['h'] == (0.5, 0.9)


def test_space_says_which_parameter_declares_no_range():
    from desilike.parameter import Parameter
    param = Parameter('h', value=0.7, prior={'dist': 'norm', 'loc': 0.7, 'scale': np.inf})
    with pytest.raises(ValueError, match="'h'"):
        Space(_toy_with(param))


def test_a_bare_deploy_carries_the_trained_grid_not_the_default():
    """`to_calculator()` with no arguments rebuilds a tracer whose k and ells are the trained ones.

    The constructor runs with its defaults -- there is nothing else to run it with for an emulator
    read back from a file -- but the grid that decides what `poles` means is in `tree_flatten`'s
    aux, and `tree_unflatten` restores it on every evaluation. Without that the deployed object
    carried the default grid beside poles computed on the trained one, which `plot()` reads both of.
    """
    from desilike.base import build
    from desilike.theories.galaxy_clustering import DirectSpectrum2Template, KaiserTracerSpectrum2Poles

    k_trained = np.linspace(0.05, 0.2, 7)
    theory = KaiserTracerSpectrum2Poles(k=k_trained, ells=(0, 2),
                                        template=DirectSpectrum2Template(z=0.5, fiducial='DESI'))
    default_k = KaiserTracerSpectrum2Poles().k
    assert not (np.shape(default_k) == k_trained.shape and np.allclose(default_k, k_trained))

    emulator = Emulator(theory, Space(bounds={'b1': (1.5, 2.5)}), budget=1).train()
    deployed = emulator.to_calculator()
    build(deployed)(b1=2.)
    assert np.allclose(deployed.k, k_trained) and tuple(deployed.ells) == (0, 2)
    assert np.shape(deployed.poles) == (2, k_trained.size)


def test_training_nodes_in_batches():
    """`batch_size` evaluates the training nodes together, for one emulator (derived parameters included) or several trained jointly."""
    point = {'h': 0.72, 'amplitude': 1.3}
    with_derived = [Emulator(WithDerived(h=Variable('h', value=0.7), amplitude=Variable('amplitude', value=1.)), box()) for _ in range(2)]
    joint = [Emulator(toy(), box()) for _ in range(2)]
    reference = with_derived[0].train(budget=2).predict(**point)
    with_derived[1].train(budget=2, batch_size=4)
    type(joint[0]).train(joint, budget=2, batch_size=4)
    for emulator in [with_derived[1], *joint]:
        for name, value in emulator.predict(**point).items():
            assert np.allclose(value, reference[name], rtol=1e-12), name
    assert set(with_derived[1].predict(**point)) == set(reference)


def test_deployed_at_the_centre_of_a_transformed_axis():
    """The centre of a box with a logarithmic axis is given to the calculator in its own parameter."""
    from desilike.base import get_params

    emulator = Emulator(toy(), Space(bounds={'h': (0.6, 0.8), 'amplitude': (0.01, 1.)}, transforms={'amplitude': 'log'})).train(budget=2)
    exact = emulator.compute({'h': 0.7, 'amplitude': 0.1})['0']
    deployed = emulator.to_calculator()
    assert np.allclose([get_params(deployed)[name].value for name in ['h', 'amplitude']], [0.7, 0.1])
    assert np.allclose(deployed.pk, exact)
