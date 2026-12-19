"""CMB acoustic priors on (thetastar, omega_b, omega_bc), arXiv:2611.33334."""

import jax.numpy as jnp

from desilike.base import GaussianLikelihood
from desilike.parameter import Variable


# Mean and covariance of (theta_star [rad], omega_b, omega_bc) for each CMB dataset,
# from data/<name>.txt of https://github.com/JiangJQ2000/CMBAcousticPrior (commit c189ced).
_DATASETS = {
    'SPA': ([1.0410026356e-02, 2.2439634786e-02, 1.4097667245e-01],
            [[4.4434276520e-12, 4.1749478096e-11, -7.9866044694e-10],
             [4.1749478096e-11, 9.8960247433e-09, -4.2218959988e-08],
             [-7.9866044694e-10, -4.2218959988e-08, 1.2217049940e-06]]),
    'SPA_no_lowlEE': ([1.0410030463e-02, 2.2440124422e-02, 1.4091630952e-01],
                      [[4.6273402595e-12, 4.0189389837e-11, -8.0279766546e-10],
                       [4.0189389837e-11, 9.8664176134e-09, -3.9194983887e-08],
                       [-8.0279766546e-10, -3.9194983887e-08, 1.2383795540e-06]]),
    'PR4': ([1.0410669409e-02, 2.2263013481e-02, 1.4123632689e-01],
            [[6.7334086902e-12, 1.6129374368e-10, -1.3354827173e-09],
             [1.6129374368e-10, 2.4908525870e-08, -1.1642635725e-07],
             [-1.3354827173e-09, -1.1642635725e-07, 1.6492312836e-06]]),
    'ACTDR6': ([1.0408599898e-02, 2.2587532953e-02, 1.4562030155e-01],
               [[1.2035284649e-11, 2.1360143533e-11, -6.4797347255e-09],
                [2.1360143533e-11, 2.7673932333e-08, -9.4181925757e-08],
                [-6.4797347255e-09, -9.4181925757e-08, 1.0428050233e-05]]),
    'SPT3GD1': ([1.0408712799e-02, 2.2221788736e-02, 1.4527338578e-01],
                [[4.6171699641e-11, -1.4419929152e-10, -1.7864713588e-08],
                 [-1.4419929152e-10, 4.5909458589e-08, -6.3236492429e-08],
                 [-1.7864713588e-08, -6.3236492429e-08, 2.8087269992e-05]]),
    'WMAP_ACTDR6_SPT3GD1': ([1.0409507818e-02, 2.2494579543e-02, 1.4339736027e-01],
                            [[8.3341947907e-12, 4.5206315724e-11, -2.9718293033e-09],
                             [4.5206315724e-11, 1.2295336805e-08, -6.4813040621e-08],
                             [-2.9718293033e-09, -6.4813040621e-08, 4.6943302003e-06]]),
}


class CMBAcousticPriorsLikelihood(GaussianLikelihood):
    r"""
    Gaussian CMB acoustic prior on :math:`(\theta_\star, \omega_b, \omega_{bc})`, with :math:`\omega_{bc} = \omega_b + \omega_{cdm}`.
    IDE MOD: with an IDE coupling, :math:`\omega_{cdm}` is the dark matter at recombination scaled as :math:`a^{-3}` (``omega_cdm_early``).

    The priors are measured from the CMB without assuming a late-time cosmology. Means and covariances are from
    ``data/<name>.txt`` of https://github.com/JiangJQ2000/CMBAcousticPrior (commit c189ced). The measured
    :math:`\theta_\star` is CAMB's ``thetastar`` with CosmoRec recombination. Here it is compared with cosmoprimo's
    ``theta_star_noreion``, the sound horizon angle at recombination computed without reionization.

    The priors assume N_eff = 3.044. cosmoprimo's DESI fiducial uses 3.046, which shifts thetastar by about a third of a sigma,
    so fix ``N_eff`` to 3.044.

    Parameters
    ----------
    dataset : str, default='SPA'
        Name of the CMB dataset the prior is measured from, one of 'SPA' (Planck PR4 + ACT DR6 + SPT-3G D1),
        'SPA_no_lowlEE' (the same without low-ell EE), 'PR4', 'ACTDR6', 'SPT3GD1' and 'WMAP_ACTDR6_SPT3GD1'.
    cosmo : BasePrimordialCosmology, default=None
        Cosmology calculator. If None, defaults to ``CosmoprimoCosmology(fiducial='DESI')``.

    Reference
    ---------
    https://arxiv.org/abs/2611.33334
    """
    def __init__(self, dataset='SPA', cosmo=None):
        if dataset not in _DATASETS:
            raise ValueError(f'Unknown dataset {dataset!r}, choose one of {list(_DATASETS)}.')
        if cosmo is None:
            from desilike.theories.primordial_cosmology import CosmoprimoCosmology
            cosmo = CosmoprimoCosmology(fiducial='DESI')
        self.cosmo = cosmo
        mean, covariance = _DATASETS[dataset]
        self.flatdata = Variable(f'{type(self).__name__}.flatdata', value=jnp.asarray(mean))
        self.precision = jnp.linalg.inv(jnp.asarray(covariance))

    def __post_init__(self, *args, **kwargs):
        # IDE MOD (option B): omega_bc from the early dark matter, which is omega_cdm without a coupling
        self.cosmo.add_requirements({'thermodynamics.theta_star_noreion': None, 'params.omega_b': None, 'params.omega_cdm_early': None})

    def __call__(self):
        omega_b = self.cosmo['omega_b']
        self.flattheory = jnp.array([self.cosmo.get_thermodynamics().theta_star_noreion, omega_b, omega_b + self.cosmo['omega_cdm_early']])  # IDE MOD (option B)
        return super().__call__()
