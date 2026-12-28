"""Tests for CMB likelihoods: Planck NPIPE (PR4) CamSpec, CamSpec-NPIPE-lite, ACT DR6 + SPT-3G lensing, and the CMB acoustic priors.

Uses a small synthetic CamSpec-NPIPE-format dataset written to a temporary directory
(via the ``data_dir`` argument) instead of downloading the real (~85 MB compressed)
released data, so these tests run offline and fast. Harmonic :math:`C_\\ell` require a
real Boltzmann engine (the JAX-native ``eisenstein_hu`` engine cannot compute them), so
``cosmo`` is built with ``engine='camb'`` here.

``test_camspec_npipe_lite_install`` downloads the real CamSpec-NPIPE-lite SACC data file
(~300 MB) from GitHub (network required) and verifies end-to-end construction and evaluation.

``test_act_dr6_spt_lensing_install`` downloads the ACT DR6 likelihood data tarball (~220 MB)
from NASA LAMBDA (network required) and verifies end-to-end construction and evaluation
of the ``actplanck_baseline`` variant.

Note
----
``jax.grad`` through the external-engine finite-difference path is not exercised here:
it currently hits an unresolved ``CosmologyInputError`` inside ``cosmoprimo.camb`` when
perturbing parameters at low ``ellmax`` (see the docstring of ``_BasePlanckNPIPECamspecLikelihood``
in ``camspec.py``); only the forward pass and jit-consistency are checked.
"""

import numpy as np
import jax
import pytest

from desilike.base import build, get_params
from desilike.theories.primordial_cosmology import CosmoprimoCosmology
from desilike.likelihoods.cmb import (TTTEEEHighlPlanckNPIPECamspecLikelihood,
                                       TTHighlPlanckNPIPECamspecLikelihood,
                                       CamspecNPIPELiteLikelihood,
                                       ACTDR6SPTLensingLikelihood,
                                       CMBAcousticPriorsLikelihood)


def _write_camspec_fixture(data_dir):
    """Write a small synthetic CamSpec-NPIPE-format dataset: spectra, ell-ranges and a
    diagonal (hence positive-definite) covariance, matching the real data's file layout."""
    all_cls = ['100x100', '143x143', '217x217', '143x217', 'TE', 'EE']
    elllims = {'100x100': (2, 10), '143x143': (2, 12), '217x217': (5, 15),
               '143x217': (5, 15), 'TE': (2, 12), 'EE': (2, 12)}
    nrows = max(hi for _, hi in elllims.values()) + 1

    spectra = np.ones((nrows, len(all_cls)), dtype='f8')
    with open(data_dir / 'like_NPIPE_12.6_unified_data_ranges.txt', 'w') as file:
        for cl in all_cls:
            lo, hi = elllims[cl]
            file.write(f'{cl} {lo} {hi}\n')

    nx = sum(hi - lo + 1 for lo, hi in elllims.values())
    covariance = (np.eye(nx, dtype='f4') * 1e-2)
    covariance.tofile(data_dir / 'like_NPIPE_12.6_unified_cov.bin')

    np.savetxt(data_dir / 'like_NPIPE_12.6_unified_spectra.txt', spectra)


_LIKELIHOODS = [TTTEEEHighlPlanckNPIPECamspecLikelihood, TTHighlPlanckNPIPECamspecLikelihood]


@pytest.mark.parametrize('Likelihood', _LIKELIHOODS, ids=[cls.__name__ for cls in _LIKELIHOODS])
def test_likelihood(tmp_path, Likelihood):
    """Each CamSpec likelihood constructs, compiles, and evaluates to a finite logpdf,
    matching between direct and jit-compiled evaluation."""
    _write_camspec_fixture(tmp_path)
    cosmo = CosmoprimoCosmology(engine='camb', fiducial=('DESI', dict(lensing=True, ellmax_cl=20, non_linear='mead')))
    like = Likelihood(data_dir=str(tmp_path), cosmo=cosmo)

    assert like.ellmax == 15
    assert like.has_foregrounds

    params = get_params(like)
    pipe = build(like)
    defaults = {p.name: p._value for p in params}

    logpdf = pipe(defaults)
    assert np.isfinite(logpdf)

    jit_logpdf = jax.jit(pipe)(defaults)
    assert np.isclose(float(logpdf), float(jit_logpdf))


def test_select_cls_excludes_100x100(tmp_path):
    """Both likelihood variants drop '100x100' (per the reference implementation's default)."""
    _write_camspec_fixture(tmp_path)
    cosmo = CosmoprimoCosmology(engine='camb', fiducial=('DESI', dict(lensing=True, ellmax_cl=20, non_linear='mead')))
    like = TTTEEEHighlPlanckNPIPECamspecLikelihood(data_dir=str(tmp_path), cosmo=cosmo)
    assert '100x100' not in like.index_ells
    assert set(like.index_ells) == {'143x143', '217x217', '143x217', 'TE', 'EE'}


def test_tt_only_excludes_polarization(tmp_path):
    """TTHighlPlanckNPIPECamspecLikelihood drops TE/EE spectra and their calibration nuisances."""
    _write_camspec_fixture(tmp_path)
    cosmo = CosmoprimoCosmology(engine='camb', fiducial=('DESI', dict(lensing=True, ellmax_cl=20, non_linear='mead')))
    like = TTHighlPlanckNPIPECamspecLikelihood(data_dir=str(tmp_path), cosmo=cosmo)
    assert set(like.index_ells) == {'143x143', '217x217', '143x217'}
    assert not hasattr(like, 'calTE')
    assert not hasattr(like, 'calEE')


@pytest.mark.parametrize('matter', ['omega_bc', 'a_eq'])
@pytest.mark.parametrize('engine', ['class', 'camb'])
def test_cmb_acoustic_priors(engine, matter):
    """CMBAcousticPriorsLikelihood matches a hand-computed chi2 against cosmoprimo's DESI fiducial,
    and jit-compiled evaluation gives the same logpdf."""
    import cosmoprimo
    from desilike.likelihoods.cmb.acoustic_priors import _DATASETS, _DATASETS_A_EQ

    like = CMBAcousticPriorsLikelihood(dataset='SPA', matter=matter, cosmo=CosmoprimoCosmology(engine=engine, fiducial='DESI'))
    pipe = build(like)
    defaults = {param.name: param._value for param in get_params(like)}
    logpdf = pipe(defaults)

    fiducial = cosmoprimo.fiducial.DESI(engine=engine)
    theory = np.array([fiducial.get_thermodynamics().theta_star_noreion, fiducial['omega_b'], fiducial['omega_b'] + fiducial['omega_cdm']])
    if matter == 'a_eq':
        # equality of baryons + cold dark matter with photons + massless neutrinos, in closed form
        theory[2] = fiducial['Omega_g'] * fiducial['h']**2 * (1. + 7. / 8. * (4. / 11.)**(4. / 3.) * fiducial['N_eff']) / theory[2]
    mean, covariance = (np.array(value) for value in (_DATASETS_A_EQ if matter == 'a_eq' else _DATASETS)['SPA'])
    residual = mean - theory
    # CLASS's own physical constants move a_eq by 2e-6 from the closed form, hence logpdf by 2e-4
    assert np.isclose(float(logpdf), -0.5 * residual @ np.linalg.solve(covariance, residual), rtol=1e-3 if matter == 'a_eq' else 1e-6)

    jit_logpdf = jax.jit(pipe)(defaults)
    assert np.isclose(float(logpdf), float(jit_logpdf))


def test_cmb_acoustic_priors_ide():
    """With an IDE coupling, omega_bc takes the dark matter at recombination scaled as a^-3 (isitide's), not today's."""
    pytest.importorskip('isitide')
    import cosmoprimo
    from desilike.theories.ide_early_cdm import omega_cdm_early

    settings = dict(dark_energy_model='IDEModel1', beta=-0.3)
    like = CMBAcousticPriorsLikelihood(dataset='SPA', cosmo=CosmoprimoCosmology(engine='isitide', fiducial=('DESI', settings)))
    pipe = build(like)
    pipe({param.name: param._value for param in get_params(like)})

    fiducial = cosmoprimo.fiducial.DESI(engine='isitide', **settings)
    expected = omega_cdm_early(fiducial['omega_cdm'], fiducial['omega_b'], fiducial['h'], -0.3, m_ncdm=float(np.sum(fiducial['m_ncdm'])),
                               N_eff=fiducial['N_eff'], T_cmb=fiducial['T_cmb'], num_massive_neutrinos=fiducial['N_ncdm'], dark_energy_model='IDEModel1')
    assert expected > 1.1 * fiducial['omega_cdm']
    assert np.isclose(float(like.flattheory[2] - like.flattheory[1]), float(expected), rtol=1e-5)


def test_cmb_acoustic_priors_datasets():
    """Every dataset has a symmetric positive-definite covariance, the two versions of the prior agree on (theta_star, omega_b),
    and an unknown dataset or matter variable is refused."""
    from desilike.likelihoods.cmb.acoustic_priors import _DATASETS, _DATASETS_A_EQ

    assert list(_DATASETS) == list(_DATASETS_A_EQ)
    for datasets in [_DATASETS, _DATASETS_A_EQ]:
        for dataset, (mean, covariance) in datasets.items():
            covariance = np.array(covariance)
            assert np.shape(mean) == (3,) and covariance.shape == (3, 3), dataset
            assert np.array_equal(covariance, covariance.T), dataset
            assert np.all(np.linalg.eigvalsh(covariance) > 0), dataset
            assert np.array_equal(mean[:2], _DATASETS[dataset][0][:2]), dataset
            assert np.array_equal(covariance[:2, :2], np.array(_DATASETS[dataset][1])[:2, :2]), dataset
    with pytest.raises(ValueError):
        CMBAcousticPriorsLikelihood(dataset='unknown')
    with pytest.raises(ValueError):
        CMBAcousticPriorsLikelihood(matter='unknown')


@pytest.mark.download
def test_camspec_npipe_lite_install(tmp_path, monkeypatch):
    """Install CamspecNPIPELiteLikelihood to a temporary directory and run it.

    Downloads the CamSpec-NPIPE-lite SACC FITS file (~300 MB) from GitHub
    (network required) and verifies the compiled logpdf is finite at fiducial parameters.
    """
    from desilike.install import Installer

    monkeypatch.setenv('DESILIKE_CONFIG_DIR', str(tmp_path))
    monkeypatch.setenv('DESILIKE_INSTALL_DIR', str(tmp_path))

    CamspecNPIPELiteLikelihood.install(Installer())

    like = CamspecNPIPELiteLikelihood()
    pipe = build(like)
    defaults = {p.name: p._value for p in get_params(like)}
    logpdf = pipe(defaults)
    assert np.isfinite(float(logpdf)), f'logpdf not finite: {logpdf}'


@pytest.mark.download
def test_act_dr6_spt_lensing_install(tmp_path, monkeypatch):
    """Install ACTDR6SPTLensingLikelihood and run the actplanck_baseline variant.

    Downloads the ACT DR6 likelihood data tarball (~220 MB) from NASA LAMBDA
    (network required). The ``act_dr6_spt_lenslike`` package must already be importable
    (install with ``pip install .`` from the spt_act_likelihood repository).
    """
    from desilike.install import Installer

    # Not on PyPI: `pip install .` from the spt_act_likelihood repository.
    pytest.importorskip('act_dr6_spt_lenslike')

    monkeypatch.setenv('DESILIKE_CONFIG_DIR', str(tmp_path))
    monkeypatch.setenv('DESILIKE_INSTALL_DIR', str(tmp_path))

    ACTDR6SPTLensingLikelihood.install(Installer())

    like = ACTDR6SPTLensingLikelihood(variant='actplanck_baseline')
    pipe = build(like)
    defaults = {p.name: p._value for p in get_params(like)}
    logpdf = pipe(defaults)
    assert np.isfinite(float(logpdf)), f'logpdf not finite: {logpdf}'


if __name__ == '__main__':

    import os
    import tempfile
    from pathlib import Path

    for Likelihood in _LIKELIHOODS:
        with tempfile.TemporaryDirectory() as tmp:
            test_likelihood(Path(tmp), Likelihood)
    with tempfile.TemporaryDirectory() as tmp:
        test_select_cls_excludes_100x100(Path(tmp))
    with tempfile.TemporaryDirectory() as tmp:
        test_tt_only_excludes_polarization(Path(tmp))
    for engine in ['class', 'camb']:
        for matter in ['omega_bc', 'a_eq']:
            test_cmb_acoustic_priors(engine, matter)
    test_cmb_acoustic_priors_datasets()
    with tempfile.TemporaryDirectory() as tmp:
        os.environ['DESILIKE_CONFIG_DIR'] = tmp
        os.environ['DESILIKE_INSTALL_DIR'] = tmp
        test_camspec_npipe_lite_install(Path(tmp), type('_MP', (), {'setenv': lambda self, k, v: None})())
    with tempfile.TemporaryDirectory() as tmp:
        os.environ['DESILIKE_CONFIG_DIR'] = tmp
        os.environ['DESILIKE_INSTALL_DIR'] = tmp
        test_act_dr6_spt_lensing_install(Path(tmp), type('_MP', (), {'setenv': lambda self, k, v: None})())
