"""Tests for angular-spectrum observables."""

import numpy as np
import jax.numpy as jnp
import lsstypes as types

from desilike.base import Calculator, build
import itertools


class PowerLawSpectrum(Calculator):
    """A theory with the angular-theory contract: an ``ell`` argument, a ``spectrum`` on it."""

    def __init__(self, ell=None):
        pass

    def __post_init__(self, ell=None):
        self.ell = np.asarray(ell, dtype='f8')

    def __call__(self):
        self.spectrum = jnp.asarray(1e-7 * (self.ell + 1.)**-1.2)
        return self.spectrum

    def tree_flatten(self):
        return [self.spectrum], {'ell': self.ell}

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.spectrum, = children
        obj.ell = aux['ell']
        return obj


def _bandpowers(ellin, edges):
    """Top-hat bandpower window from ``ellin`` to the bands ``edges``."""
    window = np.zeros((len(edges) - 1, ellin.size))
    for index, (low, high) in enumerate(itertools.pairwise(edges)):
        mask = (ellin >= low) & (ellin < high)
        window[index, mask] = 1. / mask.sum()
    return window


def test_angular2_spectrum_observable():
    """flattheory is the window on the theory at the window's theory multipoles; data as an array or an lsstypes Angular2Spectrum;
    in a likelihood with a covariance, or with a precision only."""
    from desilike.observables.angular import Angular2SpectrumObservable
    from desilike.likelihoods import ObservablesGaussianLikelihood

    ellin = np.arange(2., 1001.)
    edges = np.linspace(20., 1000., 11)
    ell = 0.5 * (edges[:-1] + edges[1:])
    window = _bandpowers(ellin, edges)
    expected = window @ (1e-7 * (ellin + 1.)**-1.2)
    observable = Angular2SpectrumObservable(data=expected, ell=ell, window=window, ellin=ellin, theory=PowerLawSpectrum(), name='clkg')
    np.testing.assert_allclose(build(observable)(), expected, rtol=1e-12)
    assert isinstance(observable.data, types.Angular2Spectrum)
    np.testing.assert_array_equal(observable.theory.ell, ellin)
    # data as an lsstypes Angular2Spectrum, with the window as an lsstypes WindowMatrix
    data = types.Angular2Spectrum(ell=ell, num_raw=expected)
    window_matrix = types.WindowMatrix(value=window, observable=data.clone(value=np.zeros(ell.size)),
                                       theory=types.Angular2Spectrum(ell=ellin, num_raw=np.zeros(ellin.size)))
    observable = Angular2SpectrumObservable(data=data, window=window_matrix, theory=PowerLawSpectrum(), name='clkg')
    np.testing.assert_allclose(build(observable)(), expected, rtol=1e-12)
    # likelihoods: at the data, zero; with a covariance or a precision only
    covariance = np.diag((0.1 * expected)**2)
    for kwargs in [dict(covariance=covariance), dict(precision=np.linalg.inv(covariance))]:
        observable = Angular2SpectrumObservable(data=1.1 * expected, ell=ell, window=window, ellin=ellin, theory=PowerLawSpectrum(), name='clkg')
        likelihood = build(ObservablesGaussianLikelihood([observable], **kwargs))
        np.testing.assert_allclose(-2. * float(likelihood()), ell.size, rtol=1e-8)


def test_angular2_spectrum_observable_zpt():
    """zpt: the window on the departure from its zero-point theory, plus its zero-point bandpowers, as lsstypes WindowMatrix.dot(zpt=True);
    refused with a plain-array window."""
    import pytest
    from desilike.observables.angular import Angular2SpectrumObservable

    ellin = np.arange(2., 1001.)
    edges = np.linspace(20., 1000., 11)
    ell = 0.5 * (edges[:-1] + edges[1:])
    window = _bandpowers(ellin, edges)
    theory = 1e-7 * (ellin + 1.)**-1.2
    theory_zpt = 0.9 * theory
    observable_zpt = window @ theory_zpt * (1. + 0.01 * np.arange(ell.size))
    window_matrix = types.WindowMatrix(value=window, observable=types.Angular2Spectrum(ell=ell, num_raw=observable_zpt),
                                       theory=types.Angular2Spectrum(ell=ellin, num_raw=theory_zpt))
    expected = window_matrix.dot(theory, zpt=True)
    np.testing.assert_allclose(expected, observable_zpt + window @ (theory - theory_zpt), rtol=1e-14)
    observable = Angular2SpectrumObservable(data=np.zeros(ell.size), ell=ell, window=window_matrix, theory=PowerLawSpectrum(), zpt=True, name='clkk')
    np.testing.assert_allclose(build(observable)(), expected, rtol=1e-12)
    # without zpt, the zero point is ignored
    observable = Angular2SpectrumObservable(data=np.zeros(ell.size), ell=ell, window=window_matrix, theory=PowerLawSpectrum(), name='clkk')
    np.testing.assert_allclose(build(observable)(), window @ theory, rtol=1e-12)
    with pytest.raises(ValueError, match='zpt'):
        Angular2SpectrumObservable(data=np.zeros(ell.size), ell=ell, window=window, ellin=ellin, theory=PowerLawSpectrum(), zpt=True)
