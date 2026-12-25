"""ACECosmology's file-loaded networks on GPU: P_cb served at several redshifts at once must be the network's.

XLA on GPU with cuBLASLt on (``--xla_gpu_enable_cublaslt=true``, which the cosmodesi environment sets) miscompiles
``(x @ W + b) * c`` for a constant scalar ``c`` and ``x`` of two rows or more: the bias comes out unscaled. A custom P_cb
network with one output range for all its PCA coefficients, run at several redshifts, is that pattern (its last Dense layer,
then jaxace's ``inv_maximin``); see ``_FencedNetwork`` in desilike/theories/primordial_cosmology.py. This test builds such a
network (random weights) in a temporary directory, asks ACECosmology for its P_cb at five redshifts on the network's own k
knots, and compares with the same network evaluated in numpy. It needs a GPU (it skips without one); on a GPU it fails
without the fence when cuBLASLt is on.
"""

import json

import numpy as np
import pytest

jax = pytest.importorskip('jax')
for _module in ['jaxace', 'jaxmapse', 'interpax']:
    pytest.importorskip(_module)

pytestmark = pytest.mark.skipif(jax.default_backend() != 'gpu', reason='the miscompilation is GPU-only (needs a GPU)')

INPUTS = ['z', 'logA', 'n_s', 'H0', 'omega_b', 'omega_cdm']  # logA and n_s enter through the postprocessing only
NETWORK_INPUTS = ['z', 'H0', 'omega_b', 'omega_cdm']
IN_MINMAX = np.array([[0., 3.], [50., 90.], [0.019, 0.026], [0.08, 0.18]])
HIDDEN, NCOEFFS = [16, 16], 8
OUT_MINMAX = np.tile([-1.5, 1.5], (NCOEFFS, 1))  # one range for all coefficients: the de-normalisation multiplies by a scalar
K = np.geomspace(1e-3, 1., 40)  # h/Mpc
POSTPROCESSING = '''import jax.numpy as jnp


def postprocessing(input_params, output, D, emu):
    logA, n_s, H0 = input_params[0], input_params[1], input_params[2]
    return jnp.exp(logA) * 1e-10 * (emu.k_grid * H0 / 100. / 0.05) ** (n_s - 1.) * jnp.exp(output)
'''
PREPROCESSING = '''def preprocessing(input_params):
    return input_params[2:]
'''


def write_network(leaf_dir, rng):
    """A desilike-style custom P_cb network in *leaf_dir*; returns its layers [(W, b)], PCA mean and projection."""
    leaf_dir.mkdir(parents=True)
    sizes = [len(NETWORK_INPUTS)] + HIDDEN + [NCOEFFS]
    layers = [(rng.normal(size=(n_in, n_out)) / np.sqrt(n_in), rng.normal(size=n_out)) for n_in, n_out in zip(sizes[:-1], sizes[1:])]
    pca_mean = np.log(2e4 * (K / 0.02) / (1. + (K / 0.02)**2.5))
    pca_projection = 0.1 * rng.normal(size=(len(K), NCOEFFS))
    setup = {'layers': {f'layer_{i + 1}': {'n_neurons': n, 'activation_function': 'tanh'} for i, n in enumerate(HIDDEN)},
             'n_hidden_layers': len(HIDDEN), 'n_input_features': len(NETWORK_INPUTS), 'n_output_features': NCOEFFS,
             'parameters': '', 'emulator_description': {'input': INPUTS, 'network_input': NETWORK_INPUTS, 'growth': False,
                                                         'output': ['fourier.pk.delta_cb.delta_cb']}}
    (leaf_dir / 'nn_setup.json').write_text(json.dumps(setup))
    np.save(leaf_dir / 'weights.npy', np.concatenate([np.concatenate([w.ravel(), b]) for w, b in layers]))
    for name, array in [('k', K), ('inminmax', IN_MINMAX), ('outminmax', OUT_MINMAX), ('pca_mean', pca_mean),
                        ('pca_projection', pca_projection)]:
        np.save(leaf_dir / f'{name}.npy', array)
    (leaf_dir / 'postprocessing.py').write_text(POSTPROCESSING)
    (leaf_dir / 'preprocessing.py').write_text(PREPROCESSING)
    return layers, pca_mean, pca_projection


def numpy_pk(network, point, z):
    """P_cb of *network* (from :func:`write_network`) at *point* and redshifts *z*, in numpy: shape (nz, nk)."""
    layers, pca_mean, pca_projection = network
    H0 = 100. * point['h']
    x = np.array([[zz, H0, point['omega_b'], point['omega_cdm']] for zz in z])
    x = (x - IN_MINMAX[:, 0]) / (IN_MINMAX[:, 1] - IN_MINMAX[:, 0])
    for w, b in layers[:-1]:
        x = np.tanh(x @ w + b)
    coeffs = (x @ layers[-1][0] + layers[-1][1]) * (OUT_MINMAX[:, 1] - OUT_MINMAX[:, 0]) + OUT_MINMAX[:, 0]
    log_pk = pca_mean + coeffs @ pca_projection.T
    return np.exp(point['logA']) * 1e-10 * (K * H0 / 100. / 0.05)**(point['n_s'] - 1.) * np.exp(log_pk)


def test_custom_pk_several_redshifts_on_gpu(tmp_path):
    from desilike.base import build, get_params
    from desilike.theories.primordial_cosmology import ACECosmology

    network = write_network(tmp_path / 'toy' / 'pk_cb', np.random.default_rng(0))
    z = np.array([0.3, 0.5, 0.7, 0.9, 1.3])
    point = dict(h=0.6736, omega_b=0.02237, omega_cdm=0.12, logA=3.036, n_s=0.9649)
    cosmo = ACECosmology(engine={'fourier': 'toy'}, base_dir=tmp_path, fiducial='DESI')
    params = get_params(cosmo)
    for name in point:
        params[name].update(fixed=False)
    cosmo.update(params=params, requirements={'fourier.pk': [{'of': 'delta_cb', 'z': z, 'k': K}]})
    pipe = build(cosmo)
    pipe(point)
    pk = np.array([np.asarray(cosmo.get('fourier.pk', of='delta_cb', z=zz, k=K)) for zz in z])
    np.testing.assert_allclose(pk, numpy_pk(network, point, z), rtol=1e-8)
