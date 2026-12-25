"""ACECosmology on an isitide engine (custom desilike leaves trained on isitide by desi-emulators-pipeline's isitide chain), against its
held-out samples.

These tests run only when IDE_EMU_RUN_DIR (default: $SCRATCH/ide_emulator/production_IDEModel1), and for the thawing model
IDE_EMU_THAW_RUN_DIR (default: $SCRATCH/ide_emulator/production_IDEModel1thaw), is a finalized isitide run: its emulators/<engine>/ holds
the leaves, and samples/<name>/ and samples_grids/ the isitide truth of the held-out samples.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

SCRATCH = Path(os.environ.get('SCRATCH', '/nonexistent'))
RUN_DIR = Path(os.environ.get('IDE_EMU_RUN_DIR', SCRATCH / 'ide_emulator' / 'production_IDEModel1'))
THAW_RUN_DIR = Path(os.environ.get('IDE_EMU_THAW_RUN_DIR', SCRATCH / 'ide_emulator' / 'production_IDEModel1thaw'))
# isitide parameter names of a sample (capse_dict.json) to desilike's; omch2 (today's) is in derived.json
DESILIKE_NAMES = {'ln10As': 'logA', 'ns': 'n_s', 'ombh2': 'omega_b', 'beta': 'beta', 'w0': 'w0_fld', 'wa': 'wa_fld', 'wp': 'wp'}


def find_engine(run_dir):
    """(base_dir, engine name): the custom engine of the run *run_dir* (the finalized directory with a background leaf)."""
    for module in ['jaxace', 'jaxmapse', 'interpax']:
        pytest.importorskip(module)
    engines = sorted(path for path in (run_dir / 'emulators').glob('*') if (path / 'background' / 'z.npy').is_file()
                     and 'output' in json.loads((path / 'background' / 'nn_setup.json').read_text()).get('emulator_description', {}))
    if len(engines) != 1 or not (run_dir / 'samples').is_dir() or not (Path(str(run_dir / 'samples') + '_grids') / 'z_bg.npy').is_file():
        pytest.skip(f'no finalized isitide run (engine, samples and their grids) under {run_dir}')
    return engines[0].parent, engines[0].name


@pytest.fixture(scope='module')
def engine():
    return find_engine(RUN_DIR)


def held_out(base_dir, engine, count, run_dir=RUN_DIR):
    """The first *count* held-out samples of the run *run_dir*: [(name, desilike point)]."""
    names = json.loads((base_dir / engine / 'background' / 'test_samples.json').read_text())['samples'][:count]
    samples = []
    for name in names:
        params = json.loads((run_dir / 'samples' / name / 'capse_dict.json').read_text())
        derived = json.loads((run_dir / 'samples' / name / 'derived.json').read_text())
        point = {DESILIKE_NAMES[key]: value for key, value in params.items() if key in DESILIKE_NAMES}
        samples.append((name, point | {'h': params['H0'] / 100., 'omega_cdm': derived['omch2']}))
    return samples


def cosmology(base_dir, name, point, requirements):
    """ACECosmology on the custom engine *name* (fourier and background), the parameters of *point* varied; and its pipeline."""
    from desilike.base import build, get_params
    from desilike.parameter import Parameter
    from desilike.theories.primordial_cosmology import ACECosmology

    cosmo = ACECosmology(engine={'fourier': name, 'background': name}, base_dir=base_dir, fiducial='DESI')
    params = get_params(cosmo)
    for param_name in point:
        if param_name not in params:
            params.set(Parameter(param_name, value=point[param_name]))
        params[param_name].update(fixed=False)
    cosmo.update(params=params, requirements=requirements)
    return cosmo, build(cosmo)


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


def test_thaw_w0_above_one_third():
    """B-080: the thawing model's box reaches w0 = 1 with wa_fld = 0 (w(a) from w0, wp, w_b: not CPL). Held-out samples with w0 > 1/3
    are served, outside jit and inside, to the networks' accuracy against isitide, rather than the analytic CPL cosmology refusing
    w0 + wa > 1/3 (outside jit) or turning every output into nan (inside)."""
    import jax

    base_dir, name = find_engine(THAW_RUN_DIR)
    samples = [sample for sample in held_out(base_dir, name, None, run_dir=THAW_RUN_DIR) if sample[1]['w0_fld'] > 1. / 3.][:5]
    assert samples
    z = np.array([0.3, 1., 2.])
    requirements = {'background.comoving_transverse_distance': [{'z': z}], 'thermodynamics.rs_drag': None,
                    'fourier.pk': [{'of': 'delta_cb', 'z': z, 'k': np.geomspace(0.01, 0.3, 5)}]}
    from desilike.base import build, get_params

    cosmo, _ = cosmology(base_dir, name, samples[0][1], requirements)
    pipe = build(cosmo, output=lambda: (cosmo.get('background.comoving_transverse_distance', z=z), cosmo.get('thermodynamics.rs_drag')))
    defaults = {param.name: float(param._value) for param in get_params(cosmo)}
    z_grid = np.load(str(THAW_RUN_DIR / 'samples') + '_grids/z_bg.npy')
    for evaluate in (pipe, jax.jit(pipe)):
        for sample, point in samples:
            distance, rs_drag = (np.asarray(value) for value in evaluate(defaults | point))
            truth = np.interp(np.log1p(z), np.log1p(z_grid), np.load(THAW_RUN_DIR / 'samples' / sample / 'background.npy')[1])
            derived = json.loads((THAW_RUN_DIR / 'samples' / sample / 'derived.json').read_text())
            np.testing.assert_allclose(distance, truth, rtol=2e-3, err_msg=sample)
            np.testing.assert_allclose(rs_drag, derived['rdrag'] * point['h'], rtol=2e-3, err_msg=sample)
