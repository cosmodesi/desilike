"""Tests of the export of desilike likelihoods to cobaya (:mod:`desilike.bindings.cobaya`).

An exported likelihood evaluated by cobaya is compared with the same likelihood evaluated by desilike, at the same points: on cobaya's camb
against :class:`CosmoprimoCosmology` with engine 'camb', both at the settings of cosmoprimo's DESI fiducial (one massive neutrino, N_eff,
YHe), so that what differs is the accuracy settings of the two CAMB runs; with ``cosmo='desilike'``, exactly.
"""

import numpy as np
import pytest

pytest.importorskip('cobaya')
pytest.importorskip('camb')

import cosmoprimo
from cobaya.model import get_model

from desilike.base import build, get_params, Likelihood, Posterior
from desilike.parameter import Parameter
from desilike.bindings.cobaya import CobayaLikelihoodFactory
from desilike.likelihoods.bao import DESIDR2BAOLikelihood
from desilike.likelihoods.base import ObservablesGaussianLikelihood
from desilike.likelihoods.tests.test_bao import _make_bao_files, _all_synthetic_specs
from desilike.observables.galaxy_clustering.stats import Spectrum2PolesObservable
from desilike.theories.galaxy_clustering import DirectSpectrum2Template
from desilike.theories.galaxy_clustering.full_shape import KaiserTracerSpectrum2Poles
from desilike.theories.primordial_cosmology import CosmoprimoCosmology


FIDUCIAL = cosmoprimo.fiducial.DESI()
# floats: cobaya takes a fixed value that is not a number for a function
FIDUCIAL_VALUES = {name: float(FIDUCIAL[name]) for name in ['h', 'omega_b', 'omega_cdm', 'A_s', 'logA', 'n_s', 'tau_reio', 'm_ncdm_tot', 'N_eff', 'N_ur']}
# the fiducial's YHe is 'BBN', computed when its engine is set: the value given to CAMB
FIDUCIAL_VALUES['YHe'] = float(FIDUCIAL.clone(engine='camb')._engine._camb_params.YHe)
# cobaya's camb at the settings of the DESI fiducial; H0 and omch2 sampled
CAMB_PARAMS = {'ombh2': FIDUCIAL_VALUES['omega_b'], 'As': FIDUCIAL_VALUES['A_s'], 'ns': FIDUCIAL_VALUES['n_s'], 'tau': FIDUCIAL_VALUES['tau_reio'], 'mnu': FIDUCIAL_VALUES['m_ncdm_tot'],
               'nnu': FIDUCIAL_VALUES['N_eff'], 'YHe': FIDUCIAL_VALUES['YHe'],
               'H0': {'prior': {'min': 55., 'max': 85.}}, 'omch2': {'prior': {'min': 0.08, 'max': 0.16}}}
POINTS = [{'H0': 100. * FIDUCIAL_VALUES['h'] * 1.02, 'omch2': FIDUCIAL_VALUES['omega_cdm'] * 0.97},
          {'H0': 100. * FIDUCIAL_VALUES['h'] * 0.99, 'omch2': FIDUCIAL_VALUES['omega_cdm'] * 1.02}]


def _desilike_point(point):
    """The desilike cosmological parameters of the cobaya *point*."""
    return {'h': point['H0'] / 100., 'omega_cdm': point['omch2']}


def _camb_cosmology(derived=('rs_drag', 'sigma8_m')):
    """A CosmoprimoCosmology on camb, with the derived parameters *derived*."""
    cosmo = CosmoprimoCosmology(engine='camb', fiducial='DESI')
    params = get_params(cosmo)
    for name in derived:
        params.set(Parameter(name, derived=True))
    cosmo.update(params=params)
    return cosmo


def _bao_likelihood(data_dir, cosmo):
    specs = {zbin: spec for zbin, spec in _all_synthetic_specs().items() if zbin in ('BGS', 'LRG1', 'ELG2')}
    _make_bao_files(data_dir, specs)
    return DESIDR2BAOLikelihood(zbins=list(specs), data_dir=data_dir, cosmo=cosmo)


def _compare_results(exported, native):
    """The largest relative difference of each result of the cosmology read from cobaya to the native one."""
    differences = {}
    for spec_key, result in native._results.items():
        exported_result = exported._results[spec_key]
        if isinstance(result, dict):
            # the C_ell from ell = 2
            pairs = [(np.asarray(exported_result[name])[2:], np.asarray(result[name])[2:]) for name in result]
        else:
            pairs = [(np.asarray(exported_result), np.asarray(result))]
        differences[spec_key[0] + str(dict(spec_key[1]))] = max(np.max(np.abs(exported_value / native_value - 1.)) for exported_value, native_value in pairs)
    return differences


def test_bao_camb(tmp_path):
    cosmo = _camb_cosmology()
    likelihood = _bao_likelihood(tmp_path, cosmo)
    exported = CobayaLikelihoodFactory(likelihood, name='desi_bao')
    assert set(exported.params) == {'rs_drag', 'sigma8_m'}
    model = get_model({'theory': {'camb': None}, 'likelihood': {'desi_bao': {'external': exported}}, 'params': CAMB_PARAMS})
    native = build(likelihood)
    for point in POINTS:
        loglikes, derived = model.loglikes(point, as_dict=True)
        native_loglike, native_derived = native(_desilike_point(point), return_derived=True)
        differences = _compare_results(exported._cobaya_cosmology, cosmo)
        print(point, loglikes['desi_bao'], float(native_loglike), differences, derived, {name: float(native_derived[name]) for name in derived})
        assert np.isclose(loglikes['desi_bao'], native_loglike, rtol=1e-3, atol=1e-2)
        assert all(difference < 1e-3 for difference in differences.values()), differences
        assert np.isclose(derived['rs_drag'], native_derived['rs_drag'], rtol=1e-4)
        assert np.isclose(derived['sigma8_m'], native_derived['sigma8_m'], rtol=2e-3)


def test_bao_classy(tmp_path):
    pytest.importorskip('classy')
    cosmo = CosmoprimoCosmology(engine='class', fiducial='DESI')
    likelihood = _bao_likelihood(tmp_path, cosmo)
    exported = CobayaLikelihoodFactory(likelihood, name='desi_bao')
    # classy's names; N_eff is not one of its inputs (N_ur and the massive species are), m_ncdm is the mass of one species
    params = {'omega_b': FIDUCIAL_VALUES['omega_b'], 'A_s': FIDUCIAL_VALUES['A_s'], 'n_s': FIDUCIAL_VALUES['n_s'], 'tau_reio': FIDUCIAL_VALUES['tau_reio'],
              'N_ur': FIDUCIAL_VALUES['N_ur'], 'm_ncdm': FIDUCIAL_VALUES['m_ncdm_tot'], 'YHe': FIDUCIAL_VALUES['YHe'],
              'H0': {'prior': {'min': 55., 'max': 85.}}, 'omega_cdm': {'prior': {'min': 0.08, 'max': 0.16}}}
    model = get_model({'theory': {'classy': {'extra_args': {'N_ncdm': 1}}}, 'likelihood': {'desi_bao': {'external': exported}}, 'params': params})
    # the same class on camb
    camb_model = get_model({'theory': {'camb': None}, 'likelihood': {'desi_bao': {'external': exported}}, 'params': CAMB_PARAMS})
    native = build(likelihood)
    for point in POINTS:
        cobaya_point = {'H0': point['H0'], 'omega_cdm': point['omch2']}
        loglike = model.loglikes(cobaya_point, as_dict=True)[0]['desi_bao']
        native_loglike = native(_desilike_point(point))
        differences = _compare_results(exported._cobaya_cosmology, cosmo)
        camb_loglike = camb_model.loglikes(point, as_dict=True)[0]['desi_bao']
        print(point, loglike, float(native_loglike), camb_loglike, differences)
        assert np.isclose(loglike, native_loglike, rtol=1e-3, atol=1e-2)
        assert all(difference < 1e-3 for difference in differences.values()), differences
        assert np.isclose(camb_loglike, native_loglike, rtol=1e-3, atol=1e-2)


def _kaiser_likelihood(cosmo, with_now=False):
    """A Kaiser likelihood of P0 and P2 at z = 0.8 on *cosmo*, whose data is the model at the fiducial, with 2% errors."""
    k, ells = np.linspace(0.02, 0.2, 10), (0, 2)
    template = DirectSpectrum2Template(z=0.8, cosmo=cosmo, with_now=with_now)
    theory = KaiserTracerSpectrum2Poles(k=k, ells=ells, template=template)
    poles = np.asarray(build(theory)()).ravel()
    observable = Spectrum2PolesObservable(data=poles, theory=theory, k=k, ells=ells, covariance=np.diag((0.02 * poles) ** 2))
    return ObservablesGaussianLikelihood(observable)


def test_full_shape_camb():
    cosmo = _camb_cosmology(derived=())
    # the template computes the no-wiggle spectrum (pknow_dd), which the Kaiser model does not read
    likelihood = _kaiser_likelihood(cosmo, with_now='wallish2018')
    exported = CobayaLikelihoodFactory(likelihood, name='kaiser')
    assert set(exported.params) == {'b1', 'sn0'}
    model = get_model({'theory': {'camb': None}, 'likelihood': {'kaiser': {'external': exported}}, 'params': CAMB_PARAMS})
    native = build(likelihood)
    for point in POINTS:
        nuisance = {'b1': 1.3, 'sn0': 0.1}
        loglike = model.loglikes({**point, **nuisance}, as_dict=True)[0]['kaiser']
        native_loglike = native({**_desilike_point(point), **nuisance})
        differences = _compare_results(exported._cobaya_cosmology, cosmo)
        print(point, loglike, float(native_loglike), differences)
        assert np.isclose(loglike, native_loglike, rtol=1e-2)
        assert all(difference < 2e-3 for difference in differences.values()), differences


def test_analytic_marginalisation():
    """cobaya's log-likelihood is desilike's log-posterior but the priors of what cobaya samples, and the solved parameter is derived."""
    likelihood = _kaiser_likelihood(CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI'))
    get_params(likelihood)['sn0'].update(derived='marg')
    exported = CobayaLikelihoodFactory(likelihood, name='kaiser', cosmo='desilike')
    assert exported.params['sn0'] == {'derived': True, 'latex': 's_{n,0}'}
    model = get_model({'likelihood': {'kaiser': {'external': exported}}})
    posterior = build(Posterior(likelihood))
    sampled = get_params(likelihood).select(varied=True, derived=False)
    for scale in [1.02, 0.98]:
        point = {'h': FIDUCIAL_VALUES['h'] * scale, 'omega_cdm': FIDUCIAL_VALUES['omega_cdm'] / scale, 'omega_b': FIDUCIAL_VALUES['omega_b'],
                 'logA': FIDUCIAL_VALUES['logA'], 'n_s': FIDUCIAL_VALUES['n_s'], 'b1': 1.3 * scale}
        loglikes, derived = model.loglikes(point, as_dict=True)
        logposterior, native_derived = posterior(point, return_derived=True)
        logprior = sum(float(param.prior.logpdf(point[param.name])) for param in sampled)
        print(point, loglikes['kaiser'], float(logposterior), logprior, derived)
        assert np.isclose(loglikes['kaiser'], logposterior - logprior, rtol=1e-8)
        assert np.isclose(derived['sn0'], native_derived['sn0'], rtol=1e-8)


def test_desilike_cosmology(tmp_path):
    likelihood = _bao_likelihood(tmp_path, CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI'))
    exported = CobayaLikelihoodFactory(likelihood, name='desi_bao', cosmo='desilike')
    assert set(exported.params) == {'h', 'omega_cdm', 'omega_b', 'logA', 'n_s'}
    assert exported.params['h']['prior'] == {'min': 0.1, 'max': 10.}
    model = get_model({'likelihood': {'desi_bao': {'external': exported}}})
    native = build(likelihood)
    for scale in [1.02, 0.98]:
        point = {'h': FIDUCIAL_VALUES['h'] * scale, 'omega_cdm': FIDUCIAL_VALUES['omega_cdm'] / scale, 'omega_b': FIDUCIAL_VALUES['omega_b'], 'logA': FIDUCIAL_VALUES['logA'],
                 'n_s': FIDUCIAL_VALUES['n_s']}
        assert np.isclose(model.loglikes(point, as_dict=True)[0]['desi_bao'], native(point), rtol=1e-10)


class _GrowthLikelihood(Likelihood):
    """A likelihood of the growth factor at z = 0.5, which cobaya's theory codes do not give."""

    def __init__(self, cosmo=None):
        self.cosmo = CosmoprimoCosmology(engine='eisenstein_hu', fiducial='DESI') if cosmo is None else cosmo

    def __call__(self):
        self.logpdf = -0.5 * (self.cosmo.get_background().growth_factor(z=0.5) - 0.8) ** 2
        return self.logpdf


def test_what_cobaya_does_not_give_is_refused():
    with pytest.raises(NotImplementedError, match=r"'background\.growth_factor'"):
        CobayaLikelihoodFactory(_GrowthLikelihood())
    # the same likelihood, with desilike's cosmology
    exported = CobayaLikelihoodFactory(_GrowthLikelihood(), cosmo='desilike')
    assert 'h' in exported.params
