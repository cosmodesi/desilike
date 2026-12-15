import numpy as np
import pytest

from desilike import Samples
from desilike.base import PipelineError
from desilike.likelihoods import ObservablesGaussianLikelihood
from desilike.observables.galaxy_clustering import BAOCompressionObservable
from desilike.theories import Cosmoprimo


def make_observable(data, covariance):
    cosmo = Cosmoprimo(fiducial='DESI', engine='eisenstein_hu')
    for param in cosmo.init.params:
        param.update(fixed=True)
    return BAOCompressionObservable(
        data=data, covariance=covariance, quantities=['qiso', 'qap'], z=0.7,
        cosmo=cosmo)


@pytest.mark.mpi_skip
def test_bao_compression_data():
    # Measured BAO parameters can be given as arrays or lists.
    mean = np.array([0.98, 1.01])
    covariance = np.array([[1e-4, 2e-5], [2e-5, 4e-4]])

    for data, cov in [(mean, covariance), (list(mean), covariance.tolist())]:
        observable = make_observable(data, cov)
        assert np.allclose(observable.flatdata, mean)
        assert np.allclose(observable.covariance, covariance)
        likelihood = ObservablesGaussianLikelihood(observables=[observable])
        assert np.isfinite(likelihood())

    # Errors raised while initializing are wrapped by the pipeline.
    with pytest.raises(PipelineError) as error:
        make_observable(mean[:1], covariance).flatdata
    assert isinstance(error.value.__cause__, ValueError)


@pytest.mark.mpi_skip
def test_bao_compression_samples():
    # Measured BAO parameters can be given as samples: their mean and
    # covariance are used.
    rng = np.random.default_rng(42)
    values = rng.multivariate_normal(
        [0.98, 1.01], [[1e-4, 2e-5], [2e-5, 4e-4]], size=1000)
    samples = Samples(qiso=values[:, 0], qap=values[:, 1],
                      log_weight=rng.normal(size=1000))
    observable = make_observable(samples, samples)
    assert np.allclose(observable.flatdata, samples.mean(['qiso', 'qap']))
    assert np.allclose(observable.covariance,
                       samples.covariance(['qiso', 'qap']))
