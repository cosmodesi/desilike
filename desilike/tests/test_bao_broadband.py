"""Tests of the BAO power spectrum broadband: the symmetrized kernel modes ('pcs-sym', ...)."""

import numpy as np
import pytest

from desilike.base import build
from desilike.theories.galaxy_clustering import DampedBAOWigglesTracerSpectrum2Poles, DampedBAOWigglesTracerCorrelation2Poles
from desilike.theories.galaxy_clustering.bao import _kernel_func


K = np.linspace(0.01, 0.3, 59)


def get_theory(broadband):
    theory = DampedBAOWigglesTracerSpectrum2Poles(k=K, ells=(0, 2), broadband=broadband)
    build(theory)  # runs __post_init__, which builds the broadband matrices
    return theory


def get_rows(theory):
    """{(ell, knot): basis row} of the kernel broadband."""
    rows = {}
    for ill, ell in enumerate(theory.ells):
        for row, index in zip(theory._bb_ell_matrices[ill], theory._bb_ell_param_indices[ill]):
            rows[ell, int(theory.bb_params[index].basename.split('_')[1])] = row
    return rows


def test_symmetrized_parameters():
    """'pcs-sym' has the knots 0..9 only; 'pcs' keeps -2..9."""
    for broadband, knots in [('pcs', range(-2, 10)), ('pcs-sym', range(0, 10))]:
        basenames = {param.basename for param in get_theory(broadband).bb_params}
        assert basenames == {f'al{ell}_{knot}' for ell in (0, 2) for knot in knots}, broadband


@pytest.mark.parametrize('kernel', ['pcs', 'tsc', 'cic', 'ngp'])
def test_symmetrized_basis(kernel):
    """Each symmetrized row is the plain row plus the kernel mirrored about k = 0, with the same P_nw(i k_p) amplitude."""
    plain, symmetric = get_theory(kernel), get_theory(f'{kernel}-sym')
    kp = 2. * np.pi / plain.pt.template._rs_drag_fid
    rows_plain, rows_symmetric = get_rows(plain), get_rows(symmetric)
    for (ell, knot), row in rows_symmetric.items():
        kernel_value = _kernel_func(np.abs(K / kp - knot), kernel=kernel)
        support = kernel_value > 1e-3
        if not np.any(support):
            assert np.allclose(row, 0.) and np.allclose(rows_plain[ell, knot], 0.)
            continue
        amplitude = np.median(rows_plain[ell, knot][support] / kernel_value[support])
        mirror = _kernel_func(np.abs(K / kp + knot), kernel=kernel) if knot > 0 else 0.
        assert np.allclose(row, rows_plain[ell, knot] + mirror * amplitude, rtol=1e-10, atol=0.), (kernel, ell, knot)


def test_symmetrized_evaluation():
    """The theory evaluates, with the broadband added to the bare poles."""
    theory = get_theory('pcs-sym')
    graph = build(theory)
    poles = np.asarray(graph({}))
    assert poles.shape == (2, K.size) and np.all(np.isfinite(poles))


def test_symmetrized_correlation_rejected():
    """The symmetrized modes are spectrum broadbands: the correlation function theory rejects them."""
    with pytest.raises(ValueError):
        DampedBAOWigglesTracerCorrelation2Poles(broadband='pcs-sym')
