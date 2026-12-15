"""
Observables of angular (harmonic-space) spectra.

Classes
-------
Angular2SpectrumObservable
    Angular power spectrum observable: applies the bandpower window to the theory, compares to data.
"""

import numpy as np
import jax.numpy as jnp
import lsstypes as types

from ..base import Calculator, Variable
from .galaxy_clustering.stats import _parse_templates, _apply_templates


def _format_angular_data_window_covariance(data, window, covariance, ell=None, ellin=None):
    """Data, window and covariance as lsstypes objects (:class:`lsstypes.Angular2Spectrum`, :class:`lsstypes.WindowMatrix`,
    :class:`lsstypes.CovarianceMatrix`; covariance may be None)."""
    if not isinstance(data, types.ObservableLike):
        if ell is None:
            raise ValueError('when input data is an array or None, provide ell')
        ell = np.asarray(ell, dtype='f8')
        data = np.zeros(ell.size, dtype='f8') if data is None else np.ravel(data)
        if data.size != ell.size:
            raise ValueError(f'ell size {ell.size} should match data size {data.size}')
        data = types.Angular2Spectrum(ell=ell, num_raw=data)
    zeros = data.clone(value=np.zeros_like(data.value()))
    if window is None:  # the theory on the data multipoles
        ellin = np.asarray(data.coords('ell'), dtype='f8')
        window = np.eye(ellin.size)
    if not isinstance(window, types.WindowMatrix):
        window = np.asarray(window, dtype='f8')
        if window.ndim != 2:
            raise ValueError(f'window must be a 2D array, got shape {window.shape}')
        if ellin is None:
            raise ValueError('when input window is an array, provide ellin')
        ellin = np.asarray(ellin, dtype='f8')
        theory = types.Angular2Spectrum(ell=ellin, num_raw=np.zeros(ellin.size))
        window = types.WindowMatrix(value=window, theory=theory, observable=zeros)
    else:
        window = window.at.observable.match(data)
    if window.shape[0] != data.size:
        raise ValueError(f'window output dimension {window.shape[0]} must match data size {data.size}')
    if covariance is not None:
        if not isinstance(covariance, types.CovarianceMatrix):
            covariance = np.asarray(covariance, dtype='f8')
            if covariance.ndim == 1:
                covariance = np.diag(covariance)
            covariance = types.CovarianceMatrix(value=covariance, observable=zeros)
        else:
            covariance = covariance.at.observable.match(data)
        if covariance.shape[0] != data.size:
            raise ValueError('covariance shape must match data size')
    return data, window, covariance


class Angular2SpectrumObservable(Calculator):
    r"""
    Angular power spectrum observable (:math:`C_\ell^{\kappa\kappa}`, :math:`C_\ell^{\kappa g}`, ...).

    Computes ``flattheory = window_matrix @ theory.spectrum`` (bandpowers from the theory on the window's theory multipoles), plus any
    linear templates, and stores ``flatdata`` for comparison by a likelihood
    (:class:`~desilike.likelihoods.ObservablesGaussianLikelihood`). With ``zpt``, the window applies to the departure from its
    zero-point theory, as :meth:`lsstypes.WindowMatrix.dot` with ``zpt=True``:
    ``flattheory = window.observable + window_matrix @ (theory.spectrum - window.theory)``.

    Parameters
    ----------
    data : array, lsstypes.Angular2Spectrum, or None
        Bandpowers, or flat data vector (then ``ell`` is required); None for zeros.
    theory : Calculator
        Angular theory, with an ``ell`` argument and a ``spectrum`` attribute on it after calling, e.g.
        :class:`~desilike.theories.angular.spectra.KappaGalaxySpectrum`. Updated to the window's theory multipoles.
    window : 2-D array, lsstypes.WindowMatrix, or None, default=None
        Theory-to-bandpower window. If None, the theory on the data multipoles.
    ell : array, default=None
        Bandpower multipoles, if ``data`` is an array.
    ellin : array, default=None
        Theory multipoles, if ``window`` is an array.
    covariance : 2-D array, lsstypes.CovarianceMatrix, or None, default=None
        Covariance, stored for :class:`~desilike.likelihoods.ObservablesGaussianLikelihood`.
    templates : list of (Parameter or dict, array) pairs, or None, default=None
        Linear templates added to ``flattheory``, each ``(param, array)`` with ``array`` of shape ``(n_data,) + param.shape``.
    zpt : bool, default=False
        Apply the window to the departure of the theory from the window's zero-point theory (``window.theory``), and add the
        zero-point bandpowers (``window.observable``). ``window`` must then be a :class:`lsstypes.WindowMatrix` carrying both.
    name : str, default='angular2spectrum'
        Observable name.
    """

    def __init__(self, data, theory, window=None, ell=None, ellin=None, covariance=None, templates=None, zpt=False, name='angular2spectrum'):
        if zpt and not isinstance(window, types.WindowMatrix):
            raise ValueError('zpt needs window to be a lsstypes.WindowMatrix, carrying the zero-point theory and bandpowers')
        self.name = str(name)
        self.data, self.window, self.covariance = _format_angular_data_window_covariance(data, window, covariance, ell=ell, ellin=ellin)
        self.flatdata = Variable(f'{self.name}.flatdata', value=jnp.asarray(self.data.value()))
        self._window_matrix = self.window.value()
        # the zero point folded into one constant: window.observable - window_matrix @ window.theory
        self._window_offset = self.window.observable.value() - self._window_matrix.dot(self.window.theory.value()) if zpt else None
        self.theory = theory
        self.theory.update(ell=np.asarray(self.window.theory.coords('ell'), dtype='f8'))
        self.templates = _parse_templates(templates, n_data=self.flatdata.size)

    def __call__(self):
        flattheory = jnp.dot(self._window_matrix, jnp.ravel(self.theory.spectrum))
        if self._window_offset is not None:
            flattheory = flattheory + self._window_offset
        self.flattheory = _apply_templates(flattheory, self.templates)
        return self.flattheory

    def tree_flatten(self):
        return [self.flattheory], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        obj = object.__new__(cls)
        obj.flattheory, = children
        return obj
