"""Export a desilike likelihood to cobaya. :func:`CobayaLikelihoodFactory` makes a cobaya likelihood class out of it, and
:class:`CobayaCosmology` reads its cosmology from cobaya's theory code (see :ref:`user-cobaya`)."""

import itertools
from collections import Counter

import numpy as np
import jax
from cobaya.likelihood import Likelihood as CobayaLikelihood
from cosmoprimo import PowerSpectrumInterpolator2D, constants

from ..base import build, copy, get_params, replace, Posterior
from ..calculator import walk
from ..parameter import Parameter, VariableCollection
from ..theories.primordial_cosmology import PrimordialCosmology, CosmoprimoCosmology, _get_fiducial, _kw_pk, _SPECTRA


# This maps desilike's (cosmoprimo's) name of each perturbation to cobaya's (camb's).
_COBAYA_PERTURBATIONS = {'delta_m': 'delta_tot', 'delta_cb': 'delta_nonu', 'theta_cdm': 'v_newtonian_cdm', 'theta_b': 'v_newtonian_baryon',
                         'phi_plus_psi': 'Weyl'}
# This maps desilike's name of each density parameter at z to cobaya's.
_COBAYA_DENSITIES = {'background.Omega_b': 'Omega_b', 'background.Omega_cdm': 'Omega_cdm', 'background.Omega_ncdm_tot': 'Omega_nu_massive'}
# Some cosmological parameters a calculator may read (``cosmo['n_s']``, a 'params.<name>' requirement) are inputs of the theory code. This
# lists the names camb and classy take each under, cobaya's renames included. The first the model gives (a cobaya parameter, or in the
# theory code's extra_args) is read.
_INPUT_NAMES = {'n_s': ('n_s', 'ns'), 'A_s': ('A_s', 'As'), 'logA': ('logA', 'ln_A_s_1e10', 'ln10^{10}A_s'), 'tau_reio': ('tau_reio', 'tau'),
                'm_ncdm_tot': ('m_ncdm_tot', 'mnu'), 'w0_fld': ('w0_fld', 'w'), 'wa_fld': ('wa_fld', 'wa'), 'Omega_k': ('Omega_k', 'omk', 'omegak'),
                'T_cmb': ('T_cmb', 'TCMB')}
# The inputs a model may leave to the theory code take these defaults, the same in camb and classy.
_INPUT_DEFAULTS = {'w0_fld': -1., 'wa_fld': 0., 'Omega_k': 0., 'T_cmb': 2.7255}
# These cosmological parameters are taken from the background, H(z = 0) and the density parameters at z = 0, which every theory code gives
# whatever it samples. N_eff is taken from H(z) deep in the radiation era.
_DENSITY_PARAMS = ('h', 'H0', 'omega_b', 'omega_cdm', 'Omega_b', 'Omega_cdm', 'Omega_m')
# This redshift lies deep in the radiation era, well after electron-positron annihilation. There the matter is 3e-4 of the density, and
# the massive neutrinos are relativistic.
_Z_RADIATION = 1e7
# These quantities are read from the power spectrum.
_FOURIER = ('fourier.pk', 'fourier.pk_now', 'fourier.sigma8_z', 'fourier.sigma_rz')


class CobayaCosmology(PrimordialCosmology):
    """A cosmology read from the provider of a cobaya likelihood: what cobaya's theory code computed at the point.

    It is made by :func:`CobayaLikelihoodFactory`, which hands it the provider (``_provider``) and sets its parameter
    ``cobaya_theory_state``, a count of the points of the theory code. Evaluated outside JAX (``_is_external``), it is computed again only when that count moves, that
    is when cobaya's theory code has moved to another point. Without a provider (at the build) it answers with the fiducial cosmology,
    computed by cosmoprimo, whose results have the same shapes.

    Parameters
    ----------
    fiducial : str, tuple, dict or cosmoprimo.Cosmology, default='DESI'
        The fiducial cosmology. It answers at the build, and is the reference of the BAO filters (``fourier.pk_now``).
    engine : str, default='class'
        cosmoprimo's engine computing the fiducial cosmology. It is that of the cosmology the export replaces, so that the BAO filters have
        the reference they have in desilike.
    params : VariableCollection, default=None
        Derived parameters (``sigma8_m``, ``rs_drag``, ...), as :class:`~desilike.theories.primordial_cosmology.PrimordialCosmology` takes
        them; the cosmological parameters are cobaya's.
    """

    _is_external = True

    def __init__(self, fiducial='DESI', engine='class', params=None):
        super().__init__(params=VariableCollection([Parameter('cobaya_theory_state', value=0., fixed=True)] + list(params or [])))
        self._provider = None

    def __post_init__(self, fiducial='DESI', engine='class', params=None):
        self._start_requirements()
        self._engine = 'cobaya'
        self._fiducial = _get_fiducial(fiducial).clone(engine=engine)
        self._bao_filters = {}

    def _param(self, name):
        """Return the cosmological parameter *name* (desilike's name and convention) from the provider."""
        provider = self._provider
        h = provider.get_Hubble(0.)[0] / 100.
        if name in ('h', 'H0'):
            return {'h': h, 'H0': 100. * h}[name]
        if name in _DENSITY_PARAMS:
            Omega_b, Omega_cdm = provider.get_Omega_b(0.)[0], provider.get_Omega_cdm(0.)[0]
            return {'omega_b': Omega_b * h ** 2, 'omega_cdm': Omega_cdm * h ** 2, 'Omega_b': Omega_b, 'Omega_cdm': Omega_cdm,
                    'Omega_m': Omega_b + Omega_cdm + provider.get_Omega_nu_massive(0.)[0]}[name]
        if name == 'N_eff':
            # N_eff is the radiation density less the photons', in units of one neutrino species. The matter density is taken off the
            # expansion rate, and the rest of the density is negligible there.
            omega_m = (provider.get_Omega_b(0.)[0] + provider.get_Omega_cdm(0.)[0]) * h ** 2
            omega_r = ((provider.get_Hubble(_Z_RADIATION)[0] / 100.) ** 2 - omega_m * (1. + _Z_RADIATION) ** 3) / (1. + _Z_RADIATION) ** 4
            omega_g = 4. * constants.Stefan_Boltzmann * self._param('T_cmb') ** 4 / constants.c ** 3 / constants.rho_crit_over_kgph_per_mph3
            return (omega_r / omega_g - 1.) / (7. / 8. * (4. / 11.) ** (4. / 3.))
        if name == 'm_ncdm':
            name = 'm_ncdm_tot'  # desilike's m_ncdm is the sum of the masses
        # The inputs of the model are cobaya's parameters and the theory code's settings.
        inputs = {**(getattr(provider.requirement_providers['Hubble'], 'extra_args', None) or {}), **provider.params}
        for input_name in _INPUT_NAMES[name]:
            if input_name in inputs:
                return inputs[input_name]
        if name in ('A_s', 'logA'):
            for input_name in _INPUT_NAMES['logA' if name == 'A_s' else 'A_s']:
                if input_name in inputs:
                    return 1e-10 * np.exp(inputs[input_name]) if name == 'A_s' else np.log(1e10 * inputs[input_name])
        if name in _INPUT_DEFAULTS:
            return _INPUT_DEFAULTS[name]
        if name == 'm_ncdm_tot':
            # The total mass is left to the theory code, or given per species (classy's m_ncdm). It is read from the density of the massive
            # neutrinos today, which cosmoprimo converts to their mass with the fiducial's species.
            omega_ncdm = provider.get_Omega_nu_massive(0.)[0] * h ** 2
            return self._fiducial.clone(base='input', engine='eisenstein_hu', omega_ncdm=omega_ncdm)['m_ncdm_tot'] if omega_ncdm > 0. else 0.
        raise ValueError(f'the likelihood reads the cosmological parameter {name!r}, and the cobaya model does not give it: give it as a parameter '
                         f'(under one of the names {list(_INPUT_NAMES[name])})')

    def _pk_table(self, of, non_linear):
        """Return k (h/Mpc), z and the power spectrum ((Mpc/h)^3, of shape (k, z)) of the pair of perturbations *of*, from cobaya's
        ``Pk_grid``, in cosmoprimo's conventions. In these, theta_cb is the cdm and baryon velocities weighted by their densities, and
        phi_plus_psi is 2 Weyl / k^2."""
        provider = self._provider
        for leg_idx, leg in enumerate(of):
            if leg == 'theta_cb':
                Omega_cdm, Omega_b = provider.get_Omega_cdm(0.)[0], provider.get_Omega_b(0.)[0]
                k, z, pk_cdm = self._pk_table(of[:leg_idx] + ('theta_cdm',) + of[leg_idx + 1:], non_linear)
                pk_b = self._pk_table(of[:leg_idx] + ('theta_b',) + of[leg_idx + 1:], non_linear)[2]
                return k, z, (Omega_cdm * pk_cdm + Omega_b * pk_b) / (Omega_cdm + Omega_b)
        k, z, pk = provider.get_Pk_grid(var_pair=tuple(_COBAYA_PERTURBATIONS[leg] for leg in of), nonlinear=non_linear)
        nweyl = sum(leg == 'phi_plus_psi' for leg in of)
        pk = pk.T * (2. / k[:, None] ** 2) ** nweyl
        h = provider.get_Hubble(0.)[0] / 100.
        return k / h, z, pk * h ** 3

    def __call__(self):
        self._param_values = {}
        if self._provider is None:
            # At the build, before cobaya hands its provider, the fiducial cosmology gives the results their shapes.
            self._cosmo = self._fiducial
            CosmoprimoCosmology._run_requirements(self, {})
            return
        provider = self._provider
        h = self._param('h')
        # This is the cosmology the filters ('fourier.pk_now') and z_star read at the point, in cosmoprimo's Eisenstein-Hu. It gives rs_drag
        # and the parameters of the no-wiggle spectrum some filters divide by, and the densities of the fit of z_star. It takes the massive
        # neutrinos through their density, with the fiducial's number of species.
        method_keys = {spec_key[0] for spec_key in self._requirements}
        point = None
        if method_keys & {'fourier.pk_now', 'thermodynamics.z_star'}:
            omega_ncdm = provider.get_Omega_nu_massive(0.)[0] * h ** 2
            neutrinos = {'omega_ncdm': omega_ncdm} if omega_ncdm > 0. else {'m_ncdm': []}
            primordial = {'n_s': self._param('n_s')} if 'fourier.pk_now' in method_keys else {}
            point = self._fiducial.clone(base='input', engine='eisenstein_hu', h=h, omega_b=self._param('omega_b'), omega_cdm=self._param('omega_cdm'),
                                         **neutrinos, **primordial)
            if 'fourier.pk_now' in method_keys:
                point.rs_drag = provider.get_param('rdrag') * h  # This shadows the section's, which cosmoprimo looks up when none is set.
        # Each spectrum gets one interpolator. Those 'fourier.pk' and 'fourier.pk_now' read are extrapolated as CosmoprimoCosmology's are, and
        # those integrated (sigma8_z, sigma_rz) take cosmoprimo's default range, as cosmoprimo's sections do.
        interpolators = {}
        for spec_key, spec in self._requirements.items():
            method_key, static = spec_key[0], spec['static']
            z = spec.get('z')
            if method_key in _FOURIER:
                non_linear = bool(static.get('non_linear', False))
                extrapolated = method_key in ('fourier.pk', 'fourier.pk_now')
                key = (static['of'], non_linear, extrapolated)
                if key not in interpolators:
                    k, z_grid, pk = self._pk_table(static['of'], non_linear)
                    interpolators[key] = PowerSpectrumInterpolator2D(k, z_grid, np.abs(pk), **(_kw_pk if extrapolated else {}))
                interpolator = interpolators[key]
            if method_key == 'fourier.pk':
                result = interpolator(k=spec['k'], z=z).T
            elif method_key == 'fourier.pk_now':
                result = self._bao_filter(spec_key, interpolator.to_1d(z=z),
                                          lambda of=static['of'], z=z: self._fiducial.get_fourier().pk_interpolator(of=of, **_kw_pk).to_1d(z=z),
                                          engine=static['engine'], cosmo=point, cosmo_fid=self._fiducial).smooth_pk_interpolator()(spec['k']).T
            elif method_key == 'fourier.sigma8_z':
                result = interpolator.sigma8_z(z=z)
            elif method_key == 'fourier.sigma_rz':
                # The result is (r, z), transposed to the (z, r) of the other spectra.
                result = interpolator.sigma_rz(spec['r'], z).T
            elif method_key == 'background.efunc':
                result = provider.get_Hubble(z) / (100. * h)
            elif method_key == 'background.comoving_radial_distance':
                result = provider.get_comoving_radial_distance(z) * h
            elif method_key == 'background.comoving_transverse_distance':
                result = provider.get_angular_diameter_distance(z) * (1. + z) * h
            elif method_key == 'background.luminosity_distance':
                result = provider.get_angular_diameter_distance(z) * (1. + z) ** 2 * h
            elif method_key in _COBAYA_DENSITIES:
                result = getattr(provider, f'get_{_COBAYA_DENSITIES[method_key]}')(z)
            elif method_key == 'background.age':
                result = provider.get_param('age')
            elif method_key == 'thermodynamics.rs_drag':
                result = provider.get_param('rdrag') * h
                if z is not None:
                    result = np.full(z.shape, result)
            elif method_key == 'thermodynamics.z_star':
                # The fit of Hu & Sugiyama (1996) is calibrated on the fiducial's z_star (as its engine defines it), which it misses by 6e-3.
                fiducial_fit = self._fiducial.clone(engine='eisenstein_hu').get_thermodynamics().z_star
                result = point.get_thermodynamics().z_star * self._fiducial.get_thermodynamics().z_star / fiducial_fit
            elif method_key in _SPECTRA:
                # These are the raw (dimensionless) C_ell from ell = 0, as cosmoprimo gives them; cobaya names a cross spectrum either way round.
                cl = (provider.get_unlensed_Cl if method_key == 'harmonic.unlensed_cl' else provider.get_Cl)(ell_factor=False, units='1')
                result = {name: np.asarray(cl[name if name in cl else name[::-1]])[:static['ellmax'] + 1] for name in _SPECTRA[method_key]}
            elif method_key.startswith('params.'):
                result = self._param(method_key[len('params.'):])
            else:
                raise ValueError(f'{method_key!r} is not taken from cobaya')  # The export refuses it already.
            self._results[spec_key] = result if isinstance(result, dict) else np.asarray(result, dtype='f8')
        for param, getter in self._get_derived.items():
            self.derived_params[param].value = np.reshape(self.get(getter[0], **getter[1]), self.derived_params[param].shape)


def _cobaya_requirements(cosmo):
    """Return the cobaya requirements of what the calculators read from *cosmo* (a built :class:`CobayaCosmology`), quantities every
    cosmological theory of cobaya gives under these names. The inputs of the theory code (``n_s``) need none, as cobaya hands every likelihood
    the parameters of the model."""
    requirements = {}

    def add_redshifts(name, z):
        requirements[name] = {'z': np.unique(np.concatenate([requirements.get(name, {'z': []})['z'], np.atleast_1d(z)]))}

    def add_densities():
        for name in ('Omega_b', 'Omega_cdm', 'Omega_nu_massive'):
            add_redshifts(name, 0.)

    add_redshifts('Hubble', 0.)  # H(z = 0) gives h, which converts to h units.
    pairs, nonlinear, pk_redshifts, k_max = set(), set(), [], 0.
    for (method_key, _), spec in cosmo._requirements.items():
        static, z = spec['static'], spec.get('z', [])
        if method_key in _FOURIER:
            # theta_cb takes the cdm and baryon velocities, which only camb gives (cobaya's classy refuses them).
            legs = [('v_newtonian_cdm', 'v_newtonian_baryon') if leg == 'theta_cb' else (_COBAYA_PERTURBATIONS[leg],) for leg in static['of']]
            pairs |= {tuple(sorted(pair)) for pair in itertools.product(*legs)}
            if 'theta_cb' in static['of'] or method_key == 'fourier.pk_now':
                add_densities()
            if method_key == 'fourier.pk_now':
                requirements['rdrag'] = None
            nonlinear.add(bool(static.get('non_linear', False)))
            pk_redshifts.append(np.atleast_1d(z))
            # cobaya's k_max is in 1/Mpc and the k read in h/Mpc, so their maximum covers any h < 1; the sigma integrals and the BAO filters
            # read the spectrum up to 10 h/Mpc, as cosmoprimo's engines compute it
            k_max = max(k_max, np.max(spec.get('k', 0.)), 0. if method_key == 'fourier.pk' else 10.)
        elif method_key == 'background.efunc':
            add_redshifts('Hubble', z)
        elif method_key == 'background.comoving_radial_distance':
            add_redshifts('comoving_radial_distance', z)
        elif method_key in ('background.comoving_transverse_distance', 'background.luminosity_distance'):
            add_redshifts('angular_diameter_distance', z)
        elif method_key in _COBAYA_DENSITIES:
            add_redshifts(_COBAYA_DENSITIES[method_key], z)
        elif method_key == 'background.age':
            requirements['age'] = None
        elif method_key == 'thermodynamics.rs_drag':
            requirements['rdrag'] = None
        elif method_key == 'thermodynamics.z_star':
            add_densities()
        elif method_key in _SPECTRA:
            cl_ellmax = requirements.setdefault('unlensed_Cl' if method_key == 'harmonic.unlensed_cl' else 'Cl', {})
            for name in _SPECTRA[method_key]:
                cl_ellmax[name] = max(cl_ellmax.get(name, 0), static['ellmax'])
        elif method_key.startswith('params.'):
            name = method_key[len('params.'):]
            if name in _DENSITY_PARAMS + ('N_eff', 'm_ncdm', 'm_ncdm_tot'):
                add_densities()
                if name == 'N_eff':
                    add_redshifts('Hubble', _Z_RADIATION)
            elif name not in _INPUT_NAMES:
                taken = _DENSITY_PARAMS + ('N_eff', 'm_ncdm') + tuple(_INPUT_NAMES)
                raise NotImplementedError(f'the likelihood reads the cosmological parameter {name!r}, which the export does not take from cobaya: '
                                          f"those it takes are {sorted(taken)}; export it with cosmo='desilike'")
        else:
            raise NotImplementedError(f"the likelihood reads {method_key!r} of the cosmology, which cobaya's theory codes do not give exactly: "
                                      "export it with cosmo='desilike'")
    if pairs:
        # The interpolation in z is cubic, so it needs at least 4 redshifts.
        requirements['Pk_grid'] = {'z': np.unique(np.concatenate(pk_redshifts + [np.linspace(0., 3., 4)])), 'k_max': k_max,
                                   'vars_pairs': sorted(pairs), 'nonlinear': sorted(nonlinear)}
    return requirements


def _cobaya_prior(prior, name):
    """Return the cobaya form of the desilike *prior* of the parameter *name*."""
    lower, upper = prior.limits
    if prior.dist == 'uniform':
        if not prior.is_proper():
            raise ValueError(f'{name!r} has the improper prior {prior}, which cobaya cannot sample: give it limits '
                             '(param.update(prior=dict(limits=(lower, upper))))')
        return {'min': lower, 'max': upper}
    attrs = dict(prior.attrs)
    if not prior.is_limited():
        return {'dist': prior.dist, **attrs}
    if prior.dist == 'norm':
        # scipy's truncnorm takes its limits in units of scale, from loc
        loc, scale = attrs.get('loc', 0.), attrs.get('scale', 1.)
        return {'dist': 'truncnorm', 'a': (lower - loc) / scale, 'b': (upper - loc) / scale, 'loc': loc, 'scale': scale}
    raise NotImplementedError(f'{name!r} has the prior {prior}: a {prior.dist!r} distribution with limits has no cobaya form')


def CobayaLikelihoodFactory(likelihood, name=None, cosmo='cobaya'):
    """Return a cobaya likelihood class evaluating the desilike *likelihood*, loaded by cobaya as ``{'external': cls}``.

    The likelihood is copied (the one given is left as it is) and built here, once: the class answers the parameters it samples and derives
    (``params``) and what it requires of the theory code, which are known only from a build.

    Parameters
    ----------
    likelihood : Likelihood
        The desilike likelihood.
    name : str, default=None
        The name of the class; that of the likelihood's class by default.
    cosmo : {'cobaya', 'desilike'}, default='cobaya'
        Who computes the cosmology, either the theory code of the cobaya model (camb, classy) or desilike, whose cosmological parameters are
        then cobaya parameters of the likelihood (see :ref:`user-cobaya`).

    Returns
    -------
    cls : type
        A subclass of ``cobaya.likelihood.Likelihood``.
    """
    if cosmo not in ('cobaya', 'desilike'):
        raise ValueError(f"cosmo must be 'cobaya' or 'desilike', not {cosmo!r}")
    if name is None:
        name = type(likelihood).__name__
    likelihood = copy(likelihood)
    cobaya_cosmo = None
    if cosmo == 'cobaya':
        cosmologies = [node for node in walk(likelihood) if isinstance(node, PrimordialCosmology) and node.params.select(varied=True)]
        if len(cosmologies) != 1:
            raise ValueError(f"cosmo='cobaya' replaces the cosmology of the likelihood by cobaya's theory code, and the likelihood has {len(cosmologies)} "
                             "cosmologies with varied parameters: share one (share_params, or one cosmology given to every theory), or export with "
                             "cosmo='desilike'")
        original = cosmologies[0]
        # The cobaya cosmology takes the fiducial of the cosmology it replaces, computed by its engine.
        engine = original._init[1].get('engine', 'class') if isinstance(original, CosmoprimoCosmology) else 'class'
        cobaya_cosmo = CobayaCosmology(fiducial=original._init[1].get('fiducial', 'DESI'), engine=engine, params=original.derived_params)
        replace(likelihood, original, cobaya_cosmo)
        cosmological = [param.name for param in get_params(likelihood) if any(param is cosmo_param for cosmo_param in original.params)]
        if cosmological:
            raise ValueError(f'the cosmological parameters {cosmological} are read by calculators of the likelihood other than its cosmology, which '
                             "cobaya's theory code replaces: export it with cosmo='desilike'")
    sampled = get_params(likelihood, filter='parameter').select(varied=True, derived=False)
    cobaya_params = {}
    for param in sampled:
        if param.shape != ():
            raise ValueError(f'{param.name!r} has shape {param.shape}: cobaya samples scalars only')
        cobaya_param = {'prior': _cobaya_prior(param.prior, param.name), 'latex': param.latex()}
        if param.ref.is_proper():
            cobaya_param['ref'] = _cobaya_prior(param.ref, param.name)
        cobaya_params[param.name] = cobaya_param
        # cobaya applies the prior
        param.update(prior=None, fixed=False)
    graph = build(Posterior(likelihood))
    if cobaya_cosmo is not None:
        _cobaya_requirements(cobaya_cosmo)  # raises here for what cobaya's theory codes do not give
    # The scalar outputs are cobaya derived parameters. They are the solved parameters (but those fixed), the cosmology's derived parameters,
    # and the values given to a build.
    derived = [param for param in graph.params if isinstance(param, Parameter) and param.derived and param.shape == ()
               and not (param.fixed and isinstance(param.derived, str) and param.derived in Parameter._solved_values)]
    for param in derived:
        cobaya_params[param.name] = {'derived': True, 'latex': param.latex()}
    cobaya_names = {param_name: param_name.replace('.', '_') for param_name in cobaya_params}
    taken = [cobaya_name for cobaya_name, count in Counter(cobaya_names.values()).items() if count > 1]
    if taken:
        raise ValueError(f"the parameters {[param_name for param_name in cobaya_names if cobaya_names[param_name] in taken]} have the same cobaya name "
                         "('.' made '_'): rename one")
    invalid = [cobaya_name for cobaya_name in cobaya_names.values() if not cobaya_name.isidentifier()]
    if invalid:
        raise ValueError(f'cobaya takes parameter names that are Python identifiers, not {invalid}')
    cobaya_params = {cobaya_names[param_name]: cobaya_param for param_name, cobaya_param in cobaya_params.items()}
    sampled_names = {param.name: cobaya_names[param.name] for param in sampled}
    derived_names = {param.name: cobaya_names[param.name] for param in derived}
    evaluate = jax.jit(lambda values: graph(values, return_derived=True))
    # This count tells the theory code's point, and is shared by every instance of the class, as the graph is. It moves when cobaya's input
    # parameters other than the likelihood's own change, or when another model calls.
    state = {'count': 0., 'inputs': None}

    def get_requirements(self):
        """Return what the likelihood requires of cobaya's theory code.

        Returns
        -------
        requirements : dict
            The cobaya requirements, empty with ``cosmo='desilike'``.
        """
        # The requirements are made again at each call, as cobaya consumes the dictionaries it is given.
        return _cobaya_requirements(cobaya_cosmo) if cobaya_cosmo is not None else {}

    def initialize_with_provider(self, provider):
        """Take the cobaya *provider*, which serves the quantities the likelihood requires.

        Parameters
        ----------
        provider : cobaya.theory.Provider
            The provider of the cobaya model.
        """
        CobayaLikelihood.initialize_with_provider(self, provider)
        if cobaya_cosmo is not None:
            # Cobaya takes a requirement with the name of a parameter some theory code derives (classy's Omega_b) for that parameter too,
            # and then fetches that parameter at each point, which the theory code has not computed. A requirement asked at redshifts is the
            # quantity, so it leaves the input parameters.
            self.input_params_extra.difference_update(name for name, options in _cobaya_requirements(cobaya_cosmo).items() if options is not None)

    def logp(self, _derived=None, **params_values):
        """Return the log-likelihood at the point.

        Parameters
        ----------
        _derived : dict, default=None
            If given, the derived parameters are written into it, under their cobaya names.
        **params_values : dict
            The values of the sampled parameters, under their cobaya names.

        Returns
        -------
        logp : float
            The desilike log-posterior, without the priors cobaya applies; ``-inf`` where it is NaN.
        """
        values = {param_name: params_values[cobaya_name] for param_name, cobaya_name in sampled_names.items()}
        if cobaya_cosmo is not None:
            cobaya_cosmo._provider = self.provider
            inputs = (id(self.provider), [(param_name, value) for param_name, value in self.provider.params.items() if param_name not in cobaya_params])
            if inputs != state['inputs']:
                state['count'] += 1.
                state['inputs'] = inputs
            values['cobaya_theory_state'] = state['count']
        logposterior, derived_values = evaluate(values)
        if _derived is not None:
            for param_name, cobaya_name in derived_names.items():
                _derived[cobaya_name] = float(derived_values[param_name])
        logposterior = float(logposterior)
        return -np.inf if np.isnan(logposterior) else logposterior

    # the graph and the cosmology read from cobaya are there to be inspected (the cosmology holds the results of the last point computed)
    return type(CobayaLikelihood)(name, (CobayaLikelihood,), {'params': cobaya_params, 'get_requirements': get_requirements,
                                                              'initialize_with_provider': initialize_with_provider, 'logp': logp,
                                                              '_graph': graph, '_cobaya_cosmology': cobaya_cosmo})
