"""Unite type Ia supernovae likelihood (Pantheon+ and DES-SN5YR combined)."""

import os

import numpy as np
import jax.numpy as jnp

from .des import _BaseDESY5SNLikelihood, DESY5DovekieSNLikelihood


class UniteSNLikelihood(_BaseDESY5SNLikelihood):
    """
    Likelihood for the Unite type Ia supernovae sample (Pantheon+ and DES-SN5YR combined),
    nominal (unanchored) Hubble diagram.

    The light-curve file uses the same 'VARNAMES:'/'SN:'-prefixed layout as
    :class:`DESY5DovekieSNLikelihood`, and the distance-modulus theory is the same:
    ``MU`` is a distance modulus, so ``Mb`` is an offset relative to the fiducial absolute
    magnitude used to build it (of order 0.1, not :math:`M_B \\sim -19.3`).
    Set ``Mb`` to ``derived='marg'`` to marginalize over it analytically, as in the reference
    CosmoSIS module.

    The covariance file stores the upper triangle of the *precision* (inverse stat+sys
    covariance) matrix in a .npz archive, with the matrix size under ``arr_0`` and the packed
    values under ``arr_1``. It is inverted back to the covariance on reading, so that ``zrange``
    cuts mask the covariance, not its inverse. No redshift cut is applied by default:
    the reference analysis fits all supernovae.

    The data files are downloaded at installation (``installer(UniteSNLikelihood)``) from the
    release folder shared on OneDrive (:attr:`share_url`, its ``unite_data`` subfolder), or
    read from ``data_dir``, the directory containing ``Unite_COSMO_HD.txt`` and
    ``Unite_COSMO_covtot_inv_000.npz``.

    Reference
    ---------
    https://arxiv.org/abs/2609.05053
    """
    installer_section = 'UniteSNLikelihood'
    data_file = 'Unite_COSMO_HD.txt'
    covariance_file = 'Unite_COSMO_covtot_inv_000.npz'

    #: The OneDrive folder of the release, with the data files in its :attr:`share_subdir` subfolder.
    share_url = 'https://1drv.ms/f/c/ff670eabe3fc7c5c/IgA7uMXsUY02Q4-xozKdnoW5AdQIrSom9nCwsl-oXDdmMdg?e=hNZ7fY'
    share_subdir = 'unite_data'

    read_light_curve_params = DESY5DovekieSNLikelihood.read_light_curve_params

    def read_covariance(self, fn):
        """Unpack the .npz precision matrix (upper-triangle-packed, symmetrized) and return its inverse, the covariance."""
        data = np.load(fn)
        nsn = int(data['arr_0'])
        precision = np.zeros((nsn, nsn))
        precision[np.triu_indices(nsn)] = data['arr_1']
        idx_lower = np.tril_indices(nsn, -1)
        precision[idx_lower] = precision.T[idx_lower]
        return np.linalg.inv(precision)

    def __init__(self, data_dir=None, **kwargs):
        super().__init__(data_dir=data_dir, **kwargs)
        self.precision = jnp.linalg.inv(jnp.asarray(self.covariance))

    @classmethod
    def install(cls, installer):
        """
        Download :attr:`data_file` and :attr:`covariance_file` from the :attr:`share_subdir` subfolder of the shared OneDrive folder
        (:attr:`share_url`), listed through the OneDrive API with an anonymous token, as the OneDrive web page does when it opens a public link.
        """
        try:
            data_dir = installer[cls.installer_section]['data_dir']
        except KeyError:
            data_dir = installer.data_dir(cls.installer_section)

        from desilike.install import exists_path, download

        filenames = [cls.data_file, cls.covariance_file]
        if installer.reinstall or not all(exists_path(os.path.join(data_dir, filename)) for filename in filenames):
            import base64
            import requests
            token = requests.post('https://api-badgerp.svc.ms/v1.0/token', json={'appId': '5cbed6ac-a083-4e14-b191-b4ba07653de2'}, timeout=60)
            token.raise_for_status()
            headers = {'Authorization': f"Badger {token.json()['token']}", 'Prefer': 'autoredeem'}
            api = 'https://my.microsoftpersonalcontent.com/_api/v2.0'
            share_id = 'u!' + base64.urlsafe_b64encode(cls.share_url.encode()).decode().rstrip('=')
            root = requests.get(f'{api}/shares/{share_id}/driveitem', params={'$expand': 'children'}, headers=headers, timeout=60)
            root.raise_for_status()
            folders = [child for child in root.json().get('children', []) if child['name'] == cls.share_subdir and 'folder' in child]
            if not folders:
                raise ValueError(f'no folder {cls.share_subdir} in {cls.share_url}')
            folder = folders[0]
            children = requests.get(f"{api}/drives/{folder['parentReference']['driveId']}/items/{folder['id']}/children", headers=headers, timeout=60)
            children.raise_for_status()
            # file name -> (download url, size in bytes)
            shared_files = {child['name']: (child['@content.downloadUrl'], child['size']) for child in children.json()['value'] if '@content.downloadUrl' in child}
            for filename in filenames:
                if filename not in shared_files:
                    raise ValueError(f'{filename} not found in {cls.share_url} ({cls.share_subdir}): {list(shared_files)}')
                url, size = shared_files[filename]
                download(url, os.path.join(data_dir, filename), size=size)

        installer.write({cls.installer_section: {'data_dir': data_dir}})
