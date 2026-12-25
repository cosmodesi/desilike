"""ACECosmology on an isitide engine (custom desilike leaves trained on isitide by desi-emulators-pipeline's isitide chain), against its
held-out samples.

These tests run only when IDE_EMU_RUN_DIR (default: $SCRATCH/ide_emulator/production_IDEModel1) is a finalized isitide run: its
emulators/<engine>/ holds the leaves, and samples/<name>/ and samples_grids/ the isitide truth of the held-out samples.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

SCRATCH = Path(os.environ.get('SCRATCH', '/nonexistent'))
RUN_DIR = Path(os.environ.get('IDE_EMU_RUN_DIR', SCRATCH / 'ide_emulator' / 'production_IDEModel1'))
# isitide parameter names of a sample (capse_dict.json) to desilike's; omch2 (today's) is in derived.json
DESILIKE_NAMES = {'ln10As': 'logA', 'ns': 'n_s', 'ombh2': 'omega_b', 'beta': 'beta', 'w0': 'w0_fld', 'wa': 'wa_fld', 'wp': 'wp'}


@pytest.fixture(scope='module')
def engine():
    """(base_dir, engine name): the run's custom engine (the directory with a background leaf)."""
    for module in ['jaxace', 'jaxmapse', 'interpax']:
        pytest.importorskip(module)
    engines = sorted(path for path in (RUN_DIR / 'emulators').glob('*') if (path / 'background' / 'z.npy').is_file())
    if len(engines) != 1 or not (RUN_DIR / 'samples').is_dir():
        pytest.skip(f'no finalized isitide run under {RUN_DIR}')
    return engines[0].parent, engines[0].name


def held_out(base_dir, engine, count):
    """The first *count* held-out samples: [(name, desilike point)]."""
    names = json.loads((base_dir / engine / 'background' / 'test_samples.json').read_text())['samples'][:count]
    samples = []
    for name in names:
        params = json.loads((RUN_DIR / 'samples' / name / 'capse_dict.json').read_text())
        derived = json.loads((RUN_DIR / 'samples' / name / 'derived.json').read_text())
        point = {DESILIKE_NAMES[key]: value for key, value in params.items() if key in DESILIKE_NAMES}
        samples.append((name, point | {'h': params['H0'] / 100., 'omega_cdm': derived['omch2']}))
    return samples


def test_low_z_luminosity_distance(engine):
    """B-072: in the background table's first z interval (0 to 0.0204), D_L = (1 + z) D_M follows isitide's (the sample's D_M, cubic
    in ln(1 + z)) to 3e-5, the networks' own accuracy at the grid points the spline uses (D_M to 1.5e-5 at z = 0.06); the local 'cubic'
    spline erred by up to 7e-3 at z = 0.003."""
    from scipy.interpolate import CubicSpline
    from desilike.base import build, get_params
    from desilike.parameter import Parameter
    from desilike.theories.primordial_cosmology import ACECosmology

    base_dir, name = engine
    z = np.array([0.003, 0.005, 0.0075, 0.01, 0.0125, 0.015, 0.0175, 0.02])
    samples = held_out(base_dir, name, 10)
    cosmo = ACECosmology(engine={'fourier': name, 'background': name}, base_dir=base_dir, fiducial='DESI')
    params = get_params(cosmo)
    for param_name in samples[0][1]:
        if param_name not in params:
            params.set(Parameter(param_name, value=samples[0][1][param_name]))
        params[param_name].update(fixed=False)
    cosmo.update(params=params, requirements={'background.luminosity_distance': [{'z': z}]})
    pipe = build(cosmo)
    defaults = {param.name: float(param._value) for param in get_params(cosmo)}
    z_grid = np.load(str(RUN_DIR / 'samples') + '_grids/z_bg.npy')
    for sample, point in samples:
        pipe(defaults | point)
        distance = CubicSpline(np.log1p(z_grid), np.load(RUN_DIR / 'samples' / sample / 'background.npy')[1])(np.log1p(z))
        np.testing.assert_allclose(cosmo.get('background.luminosity_distance', z=z), (1. + z) * distance, rtol=3e-5, err_msg=sample)
