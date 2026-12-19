"""Early dark matter of the isitide coupled dark-energy models: omega_cdm_early = rho_c(a_e) a_e^3 h^2 / rho_crit,0 at z_e = 1100.

The CDM input of the isitide emulators: their training box is drawn in it (desi-emulators-pipeline, camb/data_generation_isitide.jl,
which finds today's omega_cdm with :func:`omega_cdm_today`), and :class:`~desilike.theories.primordial_cosmology.ACECosmology`
computes it from the sampled parameters with :func:`omega_cdm_early`. Generation loads this file by its path, without the desilike
package (whose import starts MPI), so it must import nothing from desilike.

The background equations are integrated backwards from a = 1, as isitide's Solve_CF does, in N = ln a:
d(rho_c a^3)/dN = (Q/H) a^3 and d(rho_de a^3)/dN = -3 w(a) rho_de a^3 - (Q/H) a^3, from today's omega_cdm and
omega_de = h^2 - omega_b - omega_nu - omega_r - omega_cdm, with isitide's constants, radiation and massive neutrinos.
"""

import functools

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update('jax_enable_x64', True)

# isitide's constants (isitide/constants.py)
_SPEED_OF_LIGHT, _NEWTON_G, _SIGMA_BOLTZMANN, _MPC = 2.99792458e8, 6.67430e-11, 5.670374419e-8, 3.085677581e22
_HBAR, _K_BOLTZMANN, _ELECTRONVOLT = 6.62607015e-34 / 2. / np.pi, 1.380649e-23, 1.602176634e-19
_ZETA3, _COBE_T_CMB, _DEFAULT_N_EFF = 1.2020569031595942853997, 2.7255, 3.044
_KAPPA = 8. * np.pi * _NEWTON_G
_FERMI_DIRAC = 7. / 120. * np.pi**4  # int q^3 / (e^q + 1) dq
# sum of masses in eV per omega_nu of thermal neutrinos at the COBE temperature (~94.07), as isitide
_NEUTRINO_MASS_FAC = 1. / (_ZETA3 * 3. / 2. / np.pi**2 * 4. / 11. * ((_K_BOLTZMANN * _COBE_T_CMB / _HBAR / _SPEED_OF_LIGHT)**3 * _KAPPA / 3.
                                                                   / (100. * 1000. / _MPC)**2 / (_SPEED_OF_LIGHT**2 / _ELECTRONVOLT)))
# Gauss-Laguerre nodes of the massive-neutrino density integral: 2e-9 at a m / (k_B T_nu0) >= 0.3 (z <= 1100 for 0.06 eV)
_LAGUERRE_NODES, _LAGUERRE_WEIGHTS = np.polynomial.laguerre.laggauss(48)
# fixed RK4 steps in ln a from a = 1 to a_e, growing geometrically (last / first = e^2): <= 2e-10 from DOP853 over IDE boxes
# (Models 1-6, w0 + wa down to -4.5, thawing w0 up to 1)
_N_STEPS, _GRID_STRETCH = 1500, 2.
_MODELS = {f'IDEModel{model}': (model, False) for model in range(1, 7)} | {f'IDEModel{model}thaw': (model, True) for model in range(1, 5)}


def _neutrino_density(mass_ratio):
    """Density of one massive neutrino species over that of one massless species, at m c^2 / (k_B T_nu) = mass_ratio (any shape)."""
    momenta, mass_ratio = _LAGUERRE_NODES, jnp.asarray(mass_ratio)[..., None]
    return jnp.sum(_LAGUERRE_WEIGHTS * momenta**2 * jnp.sqrt(momenta**2 + mass_ratio**2) / (1. + jnp.exp(-momenta)), axis=-1) / _FERMI_DIRAC


def radiation_and_neutrinos(m_ncdm, T_cmb=_COBE_T_CMB, N_eff=_DEFAULT_N_EFF, num_massive_neutrinos=1):
    """Today's omega_r (photons and massless neutrinos) and omega_nu (massive neutrinos, of total mass m_ncdm in eV, degenerate),
    and the function omega_nu(a) (in omega units, a^-3 when non-relativistic), as isitide sets them with neutrino_hierarchy='degenerate'."""
    omega_photon = _KAPPA * 4. * _SIGMA_BOLTZMANN * T_cmb**4 * _MPC**2 / (3e10 * _SPEED_OF_LIGHT**3)
    omega_one_neutrino = 7. / 8. * (4. / 11.)**(4. / 3.) * omega_photon
    massive_degeneracy = num_massive_neutrinos * _DEFAULT_N_EFF / 3.
    omega_r = omega_photon + omega_one_neutrino * (N_eff - massive_degeneracy)
    omega_nu = m_ncdm / _NEUTRINO_MASS_FAC * (T_cmb / _COBE_T_CMB)**3 * (jnp.minimum(N_eff, _DEFAULT_N_EFF) / 3.)**0.75
    # isitide's ThermalNuBackground%find_nu_mass_for_rho (non-relativistic mass, then one correction for the velocity)
    density = omega_nu / (omega_one_neutrino * massive_degeneracy)
    mass_ratio = _FERMI_DIRAC / (1.5 * _ZETA3) * density
    mass_ratio = mass_ratio * (1. + (_neutrino_density(mass_ratio) - density) / ((_neutrino_density(0.9 * mass_ratio) - _neutrino_density(mass_ratio)) / 0.1))
    omega_nu_of_a = lambda scale_factor: omega_one_neutrino * massive_degeneracy * _neutrino_density(scale_factor * mass_ratio) / scale_factor**4
    return omega_r, omega_nu, omega_nu_of_a


@functools.partial(jax.jit, static_argnames=('dark_energy_model', 'z_e', 'num_massive_neutrinos'))
def omega_cdm_early(omega_cdm, omega_b, h, beta, w0=-1., wa=0., wp=None, wb=None, m_ncdm=0.06, T_cmb=_COBE_T_CMB, N_eff=_DEFAULT_N_EFF,
                    num_massive_neutrinos=1, dark_energy_model='IDEModel1', z_e=1100.):
    """rho_c a^3 h^2 / rho_crit,0 at z_e (omega units) of isitide's *dark_energy_model* ('IDEModel1' to 'IDEModel6', 'IDEModel1thaw' to
    'IDEModel4thaw'), from today's omega_cdm, omega_b, h, the coupling beta and w(a): w0 + wa (1 - a), or isitide's thawing w(a)
    of w0, wp, wb for the 'thaw' models. Fixed-step RK4 (_N_STEPS steps in ln a): jit, grad and vmap safe."""
    if dark_energy_model not in _MODELS:
        raise ValueError(f'dark_energy_model must be one of {list(_MODELS)}, got {dark_energy_model!r}')
    model, thaw = _MODELS[dark_energy_model]
    if thaw and (wp is None or wb is None):
        raise ValueError(f'{dark_energy_model} needs wp and wb')
    omega_r, omega_nu, omega_nu_of_a = radiation_and_neutrinos(m_ncdm, T_cmb=T_cmb, N_eff=N_eff, num_massive_neutrinos=num_massive_neutrinos)
    omega_de = h**2 - omega_b - omega_nu - omega_r - omega_cdm

    def equation_of_state(efold):
        if thaw:  # isitide's thawing w_de: 1 + w = (1 + w0) a^wp [(1 + wb) / (1 + wb a^-3)]^(1 - wp / 3), either sign of 1 + w0
            return -1. + (1. + w0) * jnp.exp(wp * efold + (1. - wp / 3.) * jnp.log((1. + wb) / (1. + wb * jnp.exp(-3. * efold))))
        return w0 + wa * (1. - jnp.exp(efold))

    def derivatives(efold, densities, uncoupled):
        cdm, dark_energy = densities[0], densities[1]  # rho a^3, omega units
        if model in (1, 3):
            transfer = beta * dark_energy  # (Q / H) a^3
        elif model in (2, 4):
            transfer = beta * cdm
        else:
            transfer = beta * cdm * dark_energy / (cdm + dark_energy)
        if model in (3, 4, 6):  # Q / H = beta (H0 / H) rho, with (H / 100)^2 a^3 = uncoupled + cdm + dark_energy
            transfer = transfer * h * jnp.exp(1.5 * efold) / jnp.sqrt(uncoupled + cdm + dark_energy)
        return jnp.stack([transfer, -3. * equation_of_state(efold) * dark_energy - transfer])

    efolds = -np.log1p(z_e) * np.expm1(_GRID_STRETCH * np.linspace(0., 1., _N_STEPS + 1)) / np.expm1(_GRID_STRETCH)
    steps = np.diff(efolds)
    # (H / 100)^2 a^3 of baryons, radiation and massive neutrinos at the three RK4 stages of every step, at once (Models 3, 4, 6)
    uncoupled = jnp.zeros((_N_STEPS, 3))
    if model in (3, 4, 6):
        stage_scale_factors = np.exp(np.stack([efolds[:-1], efolds[:-1] + steps / 2., efolds[1:]], axis=-1))
        uncoupled = omega_b + omega_r / stage_scale_factors + omega_nu_of_a(stage_scale_factors) * stage_scale_factors**3

    def rk4_step(densities, step_inputs):
        efold, step, stage_uncoupled = step_inputs
        slope1 = derivatives(efold, densities, stage_uncoupled[0])
        slope2 = derivatives(efold + step / 2., densities + step / 2. * slope1, stage_uncoupled[1])
        slope3 = derivatives(efold + step / 2., densities + step / 2. * slope2, stage_uncoupled[1])
        slope4 = derivatives(efold + step, densities + step * slope3, stage_uncoupled[2])
        return densities + step / 6. * (slope1 + 2. * slope2 + 2. * slope3 + slope4), None

    densities = jnp.stack([jnp.asarray(omega_cdm, dtype='f8'), jnp.asarray(omega_de, dtype='f8')])
    return jax.lax.scan(rk4_step, densities, (efolds[:-1], steps, uncoupled))[0][0]


def omega_cdm_today(target, omega_b, h, beta, xtol=1e-12, **kwargs):
    """Today's omega_cdm in (0, h^2 - omega_b - omega_nu - omega_r) whose :func:`omega_cdm_early` is *target* (Brent);
    *kwargs* go to :func:`omega_cdm_early`. Raises ValueError when there is none."""
    from scipy.optimize import brentq
    omega_r, omega_nu, _ = radiation_and_neutrinos(kwargs.get('m_ncdm', 0.06), **{name: kwargs[name] for name in ('T_cmb', 'N_eff', 'num_massive_neutrinos') if name in kwargs})
    upper = h**2 - omega_b - float(omega_nu) - float(omega_r)
    excess = lambda omega_cdm: float(omega_cdm_early(omega_cdm, omega_b, h, beta, **kwargs)) - target
    lower = 0.
    if not np.isfinite(excess(lower)):  # H^2 < 0 on the way back (e.g. Model 3, beta > 0): start at the smallest omch2 with a finite result
        bad, good = 0., upper
        for _ in range(50):
            middle = (bad + good) / 2.
            bad, good = (bad, middle) if np.isfinite(excess(middle)) else (middle, good)
        lower = good
    low, high = excess(lower), excess(upper)
    if not low < 0. < high:
        raise ValueError(f'no positive omch2 for omch2_early = {target:.6g}: omch2 in ({lower:.6g}, {upper:.6g}) gives omch2_early in ({low + target:.6g}, {high + target:.6g})')
    return brentq(excess, lower, upper, xtol=xtol)
