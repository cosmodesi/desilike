import numpy as np
import pytest
from scipy.linalg import eigvalsh
from scipy.signal import lfilter
from scipy.stats import genpareto

from desilike.samples import MCSamples
from desilike.samples.diagnostics import effective_sample_size, gelman_rubin, pareto_khat


def test_eigen_gelman_rubin_generalized_eigenproblem():
    rng = np.random.default_rng(1234)
    covariance = np.array([[1.0, 0.95], [0.95, 1.0]])
    means = 0.1 * np.array([
        [-1.0, 1.0],
        [-0.3, 0.5],
        [0.5, -0.2],
        [1.2, -1.0],
    ])

    chains = []
    for mean in means:
        values = rng.multivariate_normal(mean, covariance, size=200)
        chains.append(MCSamples({'x': values[:, 0], 'y': values[:, 1]}))

    gr_xy, (V, W) = gelman_rubin(
        chains, params=['x', 'y'], method='eigen', return_matrices=True
    )
    gr_yx = gelman_rubin(chains, params=['y', 'x'], method='eigen')

    np.testing.assert_allclose(gr_xy, eigvalsh(V, W), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gr_xy, gr_yx, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('shape', [(20000,), (20000, 8)])
def test_effective_sample_size_counts_all_samples(shape):
    """The ESS is the total number of samples, over chains and walkers, divided by the IAT."""
    correlation, nchains = 0.5, 4
    iat = (1. + correlation) / (1. - correlation)
    noise = np.random.default_rng(42).normal(size=(nchains,) + shape)
    chains = [MCSamples({'x': values}) for values in lfilter([1.], [1., -correlation], noise, axis=1)]
    np.testing.assert_allclose(effective_sample_size(chains, params='x'), noise.size / iat, rtol=0.1)


@pytest.mark.parametrize('shape', [0., 0.3, 0.5, 0.7, 1.])
def test_pareto_khat_recovers_shape(shape):
    """k-hat is the shape of the generalized Pareto distribution the weights are drawn from."""
    weights = genpareto.rvs(shape, size=(20, 20000), random_state=42)
    khat = np.mean([pareto_khat(np.log(row)) for row in weights])
    np.testing.assert_allclose(khat, shape, atol=0.05)


def test_pareto_khat_ties():
    """Repeated weights, as in a Metropolis-Hastings chain, do not break the fit; equal weights have no tail."""
    log_weights = np.log(genpareto.rvs(0.5, size=20000, random_state=42))
    np.testing.assert_allclose(pareto_khat(np.repeat(log_weights, 3)), 0.5, atol=0.15)
    assert np.isnan(pareto_khat(np.zeros(1000)))
