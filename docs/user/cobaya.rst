.. _user-cobaya:

Exporting to cobaya
===================

A desilike likelihood can be sampled by `cobaya <https://github.com/CobayaSampler/cobaya>`_:
:func:`~desilike.bindings.cobaya.CobayaLikelihoodFactory` makes a cobaya likelihood class out of it, which cobaya loads as an external
likelihood.

.. code-block:: python

  from cobaya.model import get_model
  from desilike.likelihoods.bao import DESIDR2BAOLikelihood
  from desilike.bindings.cobaya import CobayaLikelihoodFactory

  DESIBAO = CobayaLikelihoodFactory(DESIDR2BAOLikelihood(), name='desi_bao')
  info = {'theory': {'camb': None},
          'likelihood': {'desi_bao': {'external': DESIBAO}},
          'params': {'H0': {'prior': {'min': 50., 'max': 90.}}, 'ombh2': 0.02237, 'omch2': {'prior': {'min': 0.08, 'max': 0.16}},
                     'As': 2.1e-9, 'ns': 0.965, 'mnu': 0.06}}
  model = get_model(info)

The factory copies the likelihood and builds it once, which tells it the parameters of the class and what to ask of cobaya's theory code.

Who computes the cosmology
--------------------------

``cosmo='cobaya'`` (the default)
  cobaya's theory code does, whichever the model has: the same class runs with camb and with classy. The cosmology of the likelihood is
  replaced by a :class:`~desilike.bindings.cobaya.CobayaCosmology`, which reads from cobaya what the calculators of the likelihood read: the
  background, ``rs_drag``, the linear (or non-linear, with the theory code's model) power spectra and their no-wiggle part, ``sigma8``, the
  CMB spectra, and the cosmological parameters they read (``h``, ``n_s``, ``N_eff``, ...).

  cobaya asks a likelihood what it requires before it tells it which theory code computes it, so the likelihood requires only what camb and
  classy both give under one name. The rest is found from those, or from the parameters of the model, which cobaya hands every likelihood:

  * ``n_s``, ``A_s`` (or ``logA``), ``tau_reio``, the neutrino mass, ``w0_fld``, ``wa_fld``, ``Omega_k``, ``T_cmb`` are read from the
    model's parameters, or the theory code's ``extra_args``, under camb's name or classy's (``ns`` or ``n_s``, ``mnu`` or ``m_ncdm_tot``,
    ``w`` or ``w0_fld``, ...). ``w0_fld``, ``wa_fld``, ``Omega_k`` and ``T_cmb`` left out take the codes' default (-1, 0, 0, 2.7255);
    ``n_s`` and the amplitude must be given when the likelihood reads them. A neutrino mass left to the theory code, or given per species
    (classy's ``m_ncdm``), is found from the density of the massive neutrinos today.
  * ``N_eff`` is the radiation density, read off the expansion rate deep in the radiation era (z = 1e7), less that of the photons.
  * ``z_star`` (the CMB lensing kernels), which camb and classy name differently, is the fiducial's, moved from the fiducial to the point
    as the fit of Hu & Sugiyama (1996) to the densities moves.

  The velocity power spectrum (``theta_cb``), which the full-shape templates read, is given by camb only (classy refuses it when the model
  is made). The growth factor and rate, ``theta_star_noreion`` and the primordial spectrum have no exact counterpart in cobaya's theory
  codes: the export of a likelihood reading them raises, and ``cosmo='desilike'`` exports it.

``cosmo='desilike'``
  desilike does, and the cosmological parameters are cobaya parameters of the likelihood, with its priors; the model needs no theory code.

Parameters
----------

The varied parameters take their desilike priors to cobaya, which samples them, under their desilike names with ``.`` made ``_``
(``LRG1.b1`` is ``LRG1_b1``). The rest of the desilike prior stays in the likelihood: analytically marginalised parameters and their priors,
priors on derived quantities. Scalar derived parameters (analytically solved parameters,
derived parameters of the cosmology, values given to a build) are cobaya derived parameters.
