"""Tests for the early dark matter of the isitide coupled dark-energy models (the CDM input of the isitide emulators)."""

import numpy as np
import jax
import pytest

_POINT = dict(omega_cdm=0.12, omega_b=0.0224, h=0.68, beta=0.2)
_Z_E = 1100.


def _omega_de(omega_cdm=0.12, omega_b=0.0224, h=0.68, **kwargs):
    from desilike.theories.ide_early_cdm import radiation_and_neutrinos
    omega_r, omega_nu, _ = radiation_and_neutrinos(0.06)
    return h**2 - omega_b - float(omega_nu) - float(omega_r) - omega_cdm


def test_model1_lambda():
    """Model 1, w = -1: rho_de a^3 = omega_de a^(3 - beta), so omega_cdm_early = omega_cdm - beta omega_de / (3 - beta) (1 - a_e^(3 - beta))."""
    from desilike.theories.ide_early_cdm import omega_cdm_early
    for beta in (-0.8, 0.2, 0.5):
        point = _POINT | dict(beta=beta)
        expected = point['omega_cdm'] - beta * _omega_de(**point) / (3. - beta) * (1. - (1. + _Z_E)**(beta - 3.))
        assert np.isclose(omega_cdm_early(**point, dark_energy_model='IDEModel1'), expected, rtol=1e-12, atol=0.)


def _model1_cpl(point, w0, wa):
    """Model 1, CPL: omega_cdm - beta int rho_de a^3 dN, rho_de a^3 = omega_de a^(-3 (w0 + wa) - beta) e^(-3 wa (1 - a))."""
    from scipy.integrate import quad
    beta = point['beta']
    density = lambda efold: _omega_de(**point) * np.exp((-3. * (w0 + wa) - beta) * efold - 3. * wa * (1. - np.exp(efold)))
    return point['omega_cdm'] - beta * quad(density, -np.log1p(_Z_E), 0., epsabs=0., epsrel=1e-13, limit=200)[0]


def test_model1_cpl():
    """Model 1, CPL: the closed form of :func:`_model1_cpl`."""
    from desilike.theories.ide_early_cdm import omega_cdm_early
    for beta, w0, wa in [(0.2, -0.8, -0.6), (-0.5, -0.4, -2.), (0.3, -1.2, 0.5)]:
        point = _POINT | dict(beta=beta)
        expected = _model1_cpl(point, w0, wa)
        assert np.isclose(omega_cdm_early(**point, w0=w0, wa=wa, dark_energy_model='IDEModel1'), expected, rtol=1e-9, atol=0.)


def test_model2():
    """Model 2, any w(a): rho_c a^3 = omega_cdm a^beta."""
    from desilike.theories.ide_early_cdm import omega_cdm_early
    for beta, w0, wa in [(0.4, -1., 0.), (-0.3, -0.8, -0.6)]:
        point = _POINT | dict(beta=beta)
        expected = point['omega_cdm'] * (1. + _Z_E)**(-beta)
        assert np.isclose(omega_cdm_early(**point, w0=w0, wa=wa, dark_energy_model='IDEModel2'), expected, rtol=1e-9, atol=0.)
        assert np.isclose(omega_cdm_early(**point, w0=w0, wp=1., wb=0.5, dark_energy_model='IDEModel2thaw'), expected, rtol=1e-9, atol=0.)


def test_isitide():
    """isitide's own rho_c a^3 at z_e, with the generation settings (one massive neutrino of 0.06 eV, N_eff = 3.044)."""
    camb = pytest.importorskip('isitide')
    from desilike.theories.ide_early_cdm import omega_cdm_early
    for model, dark_energy in [('IDEModel1', dict(w=-0.8, wa=-0.6)), ('IDEModel4', dict(w=-1., wa=0.)), ('IDEModel6', dict(w=-0.8, wa=-0.6)),
                               ('IDEModel3thaw', dict(w=0.3, wa=0., wp=1., wb=0.5))]:
        pars = camb.set_params(H0=100. * _POINT['h'], ombh2=_POINT['omega_b'], omch2=_POINT['omega_cdm'], omk=0, neutrino_hierarchy='degenerate',
                               num_massive_neutrinos=1, mnu=0.06, nnu=3.044, TCMB=2.7255, dark_energy_model=model, beta=_POINT['beta'], **dark_energy)
        results = camb.get_background(pars)
        expected = float(results.get_Omega('cdm', z=_Z_E)) * (float(results.hubble_parameter(_Z_E)) / 100.)**2 / (1. + _Z_E)**3
        kwargs = {('w0' if name == 'w' else name): value for name, value in dark_energy.items()}
        assert np.isclose(omega_cdm_early(**_POINT, **kwargs, dark_energy_model=model), expected, rtol=2e-9, atol=0.), model


def _early_of(model):
    """omega_cdm_early of *model* as a function of a dict of the varied parameters (w_b = 0.5 for the thawing models)."""
    from desilike.theories.ide_early_cdm import omega_cdm_early
    return lambda values: omega_cdm_early(**values, **({'wb': 0.5} if model.endswith('thaw') else {}), dark_energy_model=model)


def test_gradient():
    """Autodiff gradients against central finite differences, including the H(a) of Model 4 and the thawing w(a)."""
    for model, values in [('IDEModel1', dict(w0=-0.8, wa=-0.6)), ('IDEModel4', dict(w0=-0.8, wa=-0.6, m_ncdm=0.06)), ('IDEModel1thaw', dict(w0=-0.5, wp=1.))]:
        values = _POINT | values
        function = _early_of(model)
        gradient = jax.jit(jax.grad(function))(values)
        for name, value in values.items():
            step = 1e-6 * max(abs(value), 1e-2)
            difference = (function(values | {name: value + step}) - function(values | {name: value - step})) / (2. * step)
            assert np.isclose(gradient[name], difference, rtol=1e-6, atol=1e-9), (model, name)


def test_vmap():
    """vmap over a batch gives the values one by one."""
    from desilike.theories.ide_early_cdm import omega_cdm_early
    betas = np.linspace(-0.5, 0.5, 5)
    batch = jax.vmap(lambda beta: omega_cdm_early(0.12, 0.0224, 0.68, beta, w0=-0.9, wa=-0.3, dark_energy_model='IDEModel6'))(betas)
    for beta, value in zip(betas, batch):
        assert np.isclose(value, omega_cdm_early(0.12, 0.0224, 0.68, beta, w0=-0.9, wa=-0.3, dark_energy_model='IDEModel6'), rtol=1e-14, atol=0.)


def test_omega_cdm_today():
    """Brent inverse: today's omega_cdm gives back the early one; no root when the early value cannot be reached."""
    from desilike.theories.ide_early_cdm import omega_cdm_early, omega_cdm_today
    assert not np.isfinite(omega_cdm_early(0., 0.0224, 0.70, 0.5, dark_energy_model='IDEModel3'))  # H^2 < 0 on the way back: bracket must start above 0
    for model, beta, kwargs in [('IDEModel1', -0.8, {}), ('IDEModel2', 0.05, dict(w0=-0.8, wa=-0.6)), ('IDEModel4thaw', 0.2, dict(w0=-0.5, wp=1., wb=0.5)), ('IDEModel3', 0.5, {})]:
        kwargs = kwargs | dict(dark_energy_model=model)
        omega_cdm = omega_cdm_today(0.12, 0.0224, 0.70, beta, **kwargs)
        assert np.isclose(omega_cdm_early(omega_cdm, 0.0224, 0.70, beta, **kwargs), 0.12, rtol=1e-11, atol=0.)
    with pytest.raises(ValueError, match='no positive omch2 for omch2_early'):
        omega_cdm_today(0.12, 0.0224, 0.80, -0.8, dark_energy_model='IDEModel1')
