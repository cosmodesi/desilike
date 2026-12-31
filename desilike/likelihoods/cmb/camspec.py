"""Planck NPIPE (PR4) CamSpec high-ell CMB likelihood."""

import os
import warnings

import numpy as np
import jax.numpy as jnp

from desilike.base import GaussianLikelihood
from desilike.parameter import Parameter, Variable, VariableCollection


class _BasePlanckNPIPECamspecLikelihood(GaussianLikelihood):
    r"""Shared setup for the Planck NPIPE (PR4) CamSpec high-ell likelihood (see
    :class:`TTTEEEHighlPlanckNPIPECamspecLikelihood` and :class:`TTHighlPlanckNPIPECamspecLikelihood`):
    data loading, power-law foreground/calibration model, and ``install()``.

    JAX adaptation of
    https://github.com/CobayaSampler/cobaya/blob/master/cobaya/likelihoods/base_classes/planck_2018_CamSpec_python.py

    Note
    ----
    The fast Chebyshev-projection foreground marginalization (``proj_order`` in the
    original implementation) is not ported; this likelihood always computes the full chi2.

    ``jax.grad`` through the external ``camb``/``class`` engine's finite-difference
    (``pure_callback``) path is currently unreliable for ``harmonic.lensed_cl``: it can
    raise a ``CosmologyInputError`` deep inside ``cosmoprimo`` when a finite-difference
    step perturbs a parameter (root cause not yet diagnosed). The forward pass (and jit
    thereof) is unaffected.

    Parameters
    ----------
    data_dir : str, Path, default=None
        Data directory (containing the extracted ``CamSpec_NPIPE`` archive). Defaults to the
        path saved by :class:`~desilike.install.Installer` once the likelihood has been installed.
    cosmo : PrimordialCosmology, default=None
        Cosmology calculator. If ``None``, defaults to ``CosmoprimoCosmology(engine='camb', fiducial='DESI')``
        (a Boltzmann engine is required to compute CMB :math:`C_\ell`).
    params : Parameter, VariableCollection, dict, default=None
        Override the default nuisance parameters (calibration and foreground amplitudes/tilts).
    """
    installer_section = 'PlanckNPIPECamspecLikelihood'
    all_cls = ['100x100', '143x143', '217x217', '143x217', 'TE', 'EE']
    select_cls = None  # set by concrete subclasses
    # Per-spectrum ell cuts applied on top of the data file's own ranges.
    # Dict mapping spectrum name (e.g. '143x143', 'TE') to (lmin, lmax).
    # None (default) means no extra restriction.
    ell_ranges = None
    # Fixed CMB temperature used for the dimensionless-Cl -> muK^2 unit conversion
    # (matches the reference implementation; not tied to the cosmology's T_cmb parameter).
    T0_cmb = 2.7255

    @classmethod
    def propose_params(cls):
        params = [
            Parameter('A_planck', value=1., prior=dict(dist='norm', loc=1., scale=0.0025),
                      ref=dict(dist='norm', loc=1., scale=0.002), latex=r'y_{\mathrm{cal}}'),
            Parameter('cal0', value=1., fixed=True, latex='c_{100}'),
            Parameter('cal2', value=1., fixed=True, latex='c_{217}'),
            Parameter('amp_100', value=0., fixed=True, latex=r'A^{\mathrm{power}}_{100}'),
            Parameter('amp_143', value=10., prior=dict(limits=[0., 50.]),
                      ref=dict(dist='norm', loc=10., scale=1.), latex=r'A^{\mathrm{power}}_{143}'),
            Parameter('amp_217', value=20., prior=dict(limits=[0., 50.]),
                      ref=dict(dist='norm', loc=20., scale=1.), latex=r'A^{\mathrm{power}}_{217}'),
            Parameter('amp_143x217', value=10., prior=dict(limits=[0., 50.]),
                      ref=dict(dist='norm', loc=10., scale=1.), latex=r'A^{\mathrm{power}}_{143\times217}'),
            Parameter('n_100', value=1., fixed=True, latex=r'\gamma^{\mathrm{power}}_{100}'),
            Parameter('n_143', value=1., prior=dict(limits=[0., 5.]),
                      ref=dict(dist='norm', loc=1., scale=0.2), latex=r'\gamma^{\mathrm{power}}_{143}'),
            Parameter('n_217', value=1., prior=dict(limits=[0., 5.]),
                      ref=dict(dist='norm', loc=1., scale=0.2), latex=r'\gamma^{\mathrm{power}}_{217}'),
            Parameter('n_143x217', value=1., prior=dict(limits=[0., 5.]),
                      ref=dict(dist='norm', loc=1., scale=0.2), latex=r'\gamma^{\mathrm{power}}_{143\times217}'),
        ]
        if cls.select_cls is None or 'TE' in cls.select_cls:
            params.append(Parameter('calTE', value=1., prior=dict(dist='norm', loc=1., scale=0.01),
                                     ref=dict(dist='norm', loc=1., scale=0.01), latex='c_{TE}'))
        if cls.select_cls is None or 'EE' in cls.select_cls:
            params.append(Parameter('calEE', value=1., prior=dict(dist='norm', loc=1., scale=0.01),
                                     ref=dict(dist='norm', loc=1., scale=0.01), latex='c_{EE}'))
        return VariableCollection(params)

    def __init__(self, data_dir=None, cosmo=None, params=None):
        cache_dir = None
        if data_dir is None:
            from desilike.install import Installer
            installer = Installer()
            # Read through the ``'ro'`` alias, cache on the canonical path. They are the same
            # bytes by different mounts, and on Perlmutter the read-only one cannot be written
            # to -- resolving both from `ro=True` made every variant here die with
            # "OSError: [Errno 30] Read-only file system" on the precision cache below, after
            # inverting the covariance (37 s for the full TT/TE/EE).
            data_files = [os.path.join('CamSpec_NPIPE', f'like_NPIPE_12.6_unified_{name}') for name in ['spectra.txt', 'data_ranges.txt', 'cov.bin']]
            data_dir = os.path.join(installer.data_dir(self, ro=True, files=data_files), 'CamSpec_NPIPE')
            cache_dir = os.path.join(installer.data_dir(self.installer_section), 'CamSpec_NPIPE')
        input_data = np.loadtxt(os.path.join(data_dir, 'like_NPIPE_12.6_unified_spectra.txt'))
        flatdata, masks, index_ells, all_cls = [], [], {}, []
        with open(os.path.join(data_dir, 'like_NPIPE_12.6_unified_data_ranges.txt'), encoding='utf-8-sig') as file:
            for line_idx, line in enumerate(file):
                if not line.strip():
                    continue
                items = line.split()
                cl = items[0]
                all_cls.append(cl)
                ell_limits = [int(item) for item in items[1:]]
                nells = ell_limits[1] - ell_limits[0] + 1
                flatdata.append(input_data[ell_limits[0]: ell_limits[1] + 1, line_idx])
                line_ells = np.arange(ell_limits[0], ell_limits[1] + 1)
                mask = np.zeros(nells, dtype='?')
                if ell_limits[1] and nells and cl in self.select_cls:
                    cut_lmin, cut_lmax = (self.ell_ranges or {}).get(cl, (None, None))
                    ell_mask = np.ones(nells, dtype=bool)
                    if cut_lmin is not None:
                        ell_mask &= line_ells >= cut_lmin
                    if cut_lmax is not None:
                        ell_mask &= line_ells <= cut_lmax
                    mask[ell_mask] = True
                masks.append(mask)
                if mask.any():
                    index_ells[cl] = line_ells[mask]
        if all_cls != self.all_cls:
            raise ValueError(f'Unexpected spectra order in data_ranges file: {all_cls}')
        mask = np.concatenate(masks)
        size = len(mask)
        with open(os.path.join(data_dir, 'like_NPIPE_12.6_unified_cov.bin'), 'rb') as file:
            covariance = np.fromfile(file, dtype=np.float32)
        if size ** 2 != covariance.shape[0]:
            raise ValueError(f'Covariance size {covariance.shape[0]} does not match expected {size}**2')
        self.flatdata = Variable(f'{type(self).__name__}.flatdata', value=jnp.asarray(np.concatenate(flatdata)[mask]))
        covariance = covariance.reshape(size, size)[np.ix_(mask, mask)].astype('f8')
        # Inverting the full (~11000x11000) matrix takes ~1 min; cache per (select_cls, ell_ranges).
        cache_key = '_'.join(self.select_cls)
        if self.ell_ranges:
            ranges_key = '_'.join(f"{cl}_{'' if cut_lmin is None else cut_lmin}-{'' if cut_lmax is None else cut_lmax}"
                                  for cl, (cut_lmin, cut_lmax) in sorted(self.ell_ranges.items()))
            cache_key = f'{cache_key}__{ranges_key}'
        # Two named float64 arrays, NOT `np.array([precision, covariance], dtype=object)`: with
        # both operands the same shape that does not build a 2-element array of arrays, it
        # broadcasts to a (2, n, n) object array boxing every one of n^2 floats. The file was
        # 1.77 GB, took 9.4 s to unpickle, and `allclose` against an object-dtype array raises --
        # swallowed here, so the cache never hit once and the covariance was re-inverted on every
        # construction. '.npz' also means the old, unreadable '.npy' files are simply ignored.
        basename = f'precision_{cache_key}.npz'
        try:
            with np.load(os.path.join(data_dir, basename)) as cached:
                precision, cached_covariance = cached['precision'], cached['covariance']
            if not np.allclose(covariance, cached_covariance):
                raise ValueError
        except Exception:
            precision = np.linalg.inv(covariance)
            # The cache is an optimisation, so failing to write it must not lose the inverse we
            # already have: a read-only or full filesystem costs the inversion again next time,
            # not the run. Written under a temporary name and renamed, so a reader never sees a
            # half-written file and concurrent ranks cannot interleave.
            precision_fn = os.path.join(cache_dir or data_dir, basename)
            tmp_fn = f'{precision_fn}.tmp.{os.getpid()}'
            try:
                os.makedirs(os.path.dirname(precision_fn), exist_ok=True)
                np.savez(tmp_fn, precision=precision, covariance=covariance)
                os.replace(f'{tmp_fn}.npz', precision_fn)
            except OSError as exc:
                warnings.warn(f'could not cache the precision matrix at {precision_fn}: {exc}. The covariance '
                              'will be inverted again on every construction.')
                try:
                    os.remove(f'{tmp_fn}.npz')
                except OSError:
                    pass
        self.precision = jnp.asarray(precision)
        self.index_ells = index_ells
        self.ellmax = max(max(ell) for ell in self.index_ells.values())
        self.has_foregrounds = any(cl in self.all_cls[:4] for cl in self.index_ells)
        pivot = 1500
        ells = jnp.arange(self.ellmax + 1)
        self._template_foreground_tilt = jnp.log(jnp.maximum(ells, 1) / pivot)
        self._template_foreground_amp = jnp.where(ells >= 1, jnp.ones_like(self._template_foreground_tilt), 0.)
        self._factor = ells * (ells + 1) / 2 / np.pi
        if cosmo is None:
            from desilike.theories.primordial_cosmology import CosmoprimoCosmology
            cosmo = CosmoprimoCosmology(engine='camb')
        self.cosmo = cosmo
        variable_collection = self.propose_params()
        if params is not None:
            variable_collection = variable_collection + VariableCollection(params)
        self.params = {param.basename: param for param in variable_collection}

    def __call__(self):
        cl = self.cosmo.get_harmonic().lensed_cl(ellmax=self.ellmax)
        unit = (self.T0_cmb * 1e6) ** 2
        cl_tt, cl_te, cl_ee = (self._factor * unit * cl[name] for name in ['tt', 'te', 'ee'])

        # The calibrations of the spectra, in the order of all_cls.
        calPlanck = self.params['A_planck'].value ** 2
        calTE = self.params['calTE'].value if 'calTE' in self.params else 1.
        calEE = self.params['calEE'].value if 'calEE' in self.params else 1.
        cal0, cal2 = self.params['cal0'].value, self.params['cal2'].value
        cals = jnp.array([cal0, 1., cal2, jnp.sqrt(cal2), calTE, calEE]) * calPlanck
        if self.has_foregrounds:
            # The power-law foregrounds of the four temperature spectra.
            names = ['100', '143', '217', '143x217']
            amp = jnp.array([self.params[f'amp_{name}'].value for name in names])
            tilt = jnp.array([self.params[f'n_{name}'].value for name in names])
            foregrounds = amp[:, None] * self._template_foreground_amp * jnp.exp(self._template_foreground_tilt * tilt[:, None])

        flattheory = []
        for cl_idx, name in enumerate(self.all_cls):
            if name in self.index_ells:
                index = self.index_ells[name]
                if cl_idx <= 3:
                    theory = cl_tt[index] + foregrounds[cl_idx][index]
                elif cl_idx == 4:
                    theory = cl_te[index]
                else:
                    theory = cl_ee[index]
                flattheory.append(theory / cals[cl_idx])
        self.flattheory = jnp.concatenate(flattheory)
        return super().__call__()

    @classmethod
    def install(cls, installer):
        try:
            data_dir = installer[cls.installer_section]['data_dir']
        except KeyError:
            data_dir = installer.data_dir(cls.installer_section)

        from desilike.install import exists_path, download, extract

        if installer.reinstall or not exists_path(os.path.join(data_dir, 'CamSpec_NPIPE')):
            zip_base = 'CamSpec_NPIPE.zip'
            url = f'https://github.com/CobayaSampler/planck_native_data/releases/download/v1/{zip_base}'
            zip_fn = os.path.join(data_dir, zip_base)
            download(url, zip_fn)
            extract(zip_fn, data_dir)

        installer.write({cls.installer_section: {'data_dir': data_dir}})


class TTTEEEHighlPlanckNPIPECamspecLikelihood(_BasePlanckNPIPECamspecLikelihood):
    """
    TT+TE+EE Planck NPIPE (PR4) CamSpec high-ell likelihood.

    Reference
    ---------
    https://arxiv.org/abs/2205.10869
    """
    select_cls = ['143x143', '217x217', '143x217', 'TE', 'EE']


class TTHighlPlanckNPIPECamspecLikelihood(_BasePlanckNPIPECamspecLikelihood):
    """
    TT-only Planck NPIPE (PR4) CamSpec high-ell likelihood.

    Reference
    ---------
    https://arxiv.org/abs/2205.10869
    """
    select_cls = ['143x143', '217x217', '143x217']


class TTTEEEHighlPlanckNPIPECamspecEllMax600Likelihood(_BasePlanckNPIPECamspecLikelihood):
    """
    TT+TE+EE Planck NPIPE (PR4) CamSpec high-ell likelihood with a global ell-max of 600.

    All spectra are restricted to ell ∈ [30, 600].  Useful as a conservative CMB prior
    when combining with ACT/SPT data that cover smaller scales.

    Reference
    ---------
    https://arxiv.org/abs/2205.10869
    """
    select_cls = ['143x143', '217x217', '143x217', 'TE', 'EE']
    ell_ranges = dict.fromkeys(select_cls, (30, 600))


class TTTEEEHighlPlanckNPIPECamspecCutsForACTLikelihood(_BasePlanckNPIPECamspecLikelihood):
    """
    TT+TE+EE Planck NPIPE (PR4) CamSpec high-ell likelihood with ACT-compatible ell cuts.

    Per-spectrum ell ranges chosen to avoid overlap with ACT DR6 TT/TE/EE:

    - 143×143 / TE / EE : [30, 2000] / [30, 1000] / [30, 1000]
    - 217×217 / 143×217 : [500, 2000]

    Reference
    ---------
    https://arxiv.org/abs/2205.10869
    """
    select_cls = ['143x143', '217x217', '143x217', 'TE', 'EE']
    ell_ranges = {
        '143x143': (30, 2000),
        '217x217': (500, 2000),
        '143x217': (500, 2000),
        'TE':      (30, 1000),
        'EE':      (30, 1000),
    }


class CamspecNPIPELiteLikelihood(GaussianLikelihood):
    r"""Planck NPIPE (PR4) CamSpec high-ell foreground-marginalized (lite) CMB likelihood.

    Reads the pre-marginalised (CMB-only) TT+TE+EE data vector and covariance from a SACC
    FITS file.  The only nuisance parameters are three calibration factors:

    .. math::

        D_\ell^{\rm theory, TT} / A_{\rm planck}^2, \quad
        D_\ell^{\rm theory, TE} / (c_{TE}\,A_{\rm planck}^2), \quad
        D_\ell^{\rm theory, EE} / (c_{EE}\,A_{\rm planck}^2).

    Ell ranges used: TT [30, 2500], TE [30, 2000], EE [30, 2000].

    Parameters
    ----------
    data_file : str, Path, default=None
        Path to ``CamSpec_NPIPE_cmb_sacc.fits``.  Defaults to the path saved by
        :class:`~desilike.install.Installer` once the likelihood has been installed.
    cosmo : PrimordialCosmology, default=None
        Cosmology calculator.  If ``None``, defaults to
        ``CosmoprimoCosmology(engine='camb', fiducial='DESI')`` at the ell_max
        determined by the data file.
    params : Parameter, VariableCollection, dict, default=None
        Override the default nuisance parameters.

    References
    ----------
    https://arxiv.org/abs/2510.09430
    """
    installer_section = 'CamspecNPIPELiteLikelihood'
    T0_cmb = 2.7255
    ell_cuts = {'TT': [30, 2500], 'TE': [30, 2000], 'EE': [30, 2000]}

    @classmethod
    def propose_params(cls):
        return VariableCollection([
            Parameter('A_planck', value=1., prior=dict(dist='norm', loc=1., scale=0.0025),
                      ref=dict(dist='norm', loc=1., scale=0.002), latex=r'y_{\mathrm{cal}}'),
            Parameter('calTE', value=1., prior=dict(dist='norm', loc=1., scale=0.01),
                      ref=dict(dist='norm', loc=1., scale=0.01), latex='c_{TE}'),
            Parameter('calEE', value=1., prior=dict(dist='norm', loc=1., scale=0.01),
                      ref=dict(dist='norm', loc=1., scale=0.01), latex='c_{EE}'),
        ])

    def __init__(self, data_file=None, ell_cuts=None, cosmo=None, params=None):
        if ell_cuts is not None:
            self.ell_cuts = ell_cuts
        if data_file is None:
            from desilike.install import Installer
            data_file = os.path.join(Installer().data_dir(self, ro=True, files=['CamSpec_NPIPE_cmb_sacc.fits']),
                                     'CamSpec_NPIPE_cmb_sacc.fits')
        import sacc

        sacc_data = sacc.Sacc.load_fits(data_file)

        pol_to_sacc_data_type = {'TT': 'cl_00', 'TE': 'cl_0e', 'EE': 'cl_ee'}
        spec_meta = []

        for pol in ['TT', 'TE', 'EE']:
            lmin, lmax = self.ell_cuts[pol]
            data_type = pol_to_sacc_data_type[pol]
            for tracer1, tracer2 in sacc_data.get_tracer_combinations(data_type):
                spectrum_ells, spectrum_values, indices = sacc_data.get_ell_cl(data_type, tracer1, tracer2, return_ind=True)
                mask = (spectrum_ells >= lmin) & (spectrum_ells <= lmax)
                if np.any(mask):
                    spec_meta.append({'pol': pol, 'ell': spectrum_ells[mask].astype(int),
                                      'value': spectrum_values[mask], 'index': indices[mask]})

        # Extract sub-block of the covariance for selected indices only.
        all_indices = np.concatenate([spec['index'] for spec in spec_meta])
        covmat = sacc_data.covariance.covmat
        sub_cov = covmat[np.ix_(all_indices, all_indices)]

        self.flatdata = Variable(f'{type(self).__name__}.flatdata', value=jnp.asarray(np.concatenate([spec['value'] for spec in spec_meta])))
        self.precision = jnp.asarray(np.linalg.inv(sub_cov))
        self._spec_meta = spec_meta
        self._ellmax = int(max(spec['ell'].max() for spec in spec_meta))
        if cosmo is None:
            from desilike.theories.primordial_cosmology import CosmoprimoCosmology
            cosmo = CosmoprimoCosmology(engine='camb')
        self.cosmo = cosmo
        variable_collection = self.propose_params()
        if params is not None:
            variable_collection = variable_collection + VariableCollection(params)
        self.params = {param.basename: param for param in variable_collection}

    def __call__(self):
        cl = self.cosmo.get_harmonic().lensed_cl(ellmax=self._ellmax)
        ells = jnp.arange(self._ellmax + 1)
        factor = ells * (ells + 1) / (2 * np.pi)
        unit = (self.T0_cmb * 1e6) ** 2
        dl = {spec: factor * unit * cl[spec.lower()] for spec in ['TT', 'TE', 'EE']}

        A_planck = self.params['A_planck'].value
        cals = {'TT': A_planck ** 2,
                'TE': self.params['calTE'].value * A_planck ** 2,
                'EE': self.params['calEE'].value * A_planck ** 2}

        self.flattheory = jnp.concatenate(
            [dl[spec['pol']][spec['ell']] / cals[spec['pol']] for spec in self._spec_meta]
        )
        return super().__call__()

    @classmethod
    def install(cls, installer):
        try:
            data_dir = installer[cls.installer_section]['data_dir']
        except KeyError:
            data_dir = installer.data_dir(cls.installer_section)

        from desilike.install import exists_path, download, extract

        installer.pip('sacc')

        target = os.path.join(data_dir, 'CamSpec_NPIPE_cmb_sacc.fits')
        if installer.reinstall or not exists_path(target):
            tar_fn = os.path.join(data_dir, 'CamSpec_NPIPE_cmb_sacc.tar.gz')
            download('https://github.com/HTJense/camspec_npipe-lite/releases/download/v1.0/CamSpec_NPIPE_cmb_sacc.tar.gz',
                     tar_fn)
            extract(tar_fn, data_dir)

        installer.write({cls.installer_section: {'data_dir': data_dir}})
