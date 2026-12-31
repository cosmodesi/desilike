r"""Limber projections for CMB-lensing and galaxy angular spectra.

Units are desilike's: comoving distances in :math:`\mathrm{Mpc}/h`, wavenumbers in :math:`h/\mathrm{Mpc}`, power spectra in
:math:`(\mathrm{Mpc}/h)^3`, so that :math:`H_0 / c = 1 / 2997.92458\ h/\mathrm{Mpc}`.

The angular spectrum of two projected fields with kernels :math:`W_a`, :math:`W_b` (per unit comoving distance) is

.. math::

    C_\ell^{ab} = \int d\chi\, \frac{W_a(\chi) W_b(\chi)}{f_K(\chi)^2}\, P_{ab}\left(k = \frac{\ell + 1/2}{f_K(\chi)}, z(\chi)\right),

with :math:`f_K` the comoving transverse distance. A lensing field (CMB convergence, magnification) is the Weyl potential
:math:`\Phi + \Psi` times :math:`k^2 / 2` (:func:`lensing_leg`) and a geometric kernel, so that its spectra read the Weyl potential's
power: the Poisson equation, which relates it to the matter density, is the cosmology's (in GR,
:math:`(k^2 - 3K)(\Phi + \Psi) = 3 (H_0/c)^2 \Omega_m (1 + z) \delta_m`), not this module's. The integration variable and
:math:`\chi_\ast` are radial comoving distances; every transverse quantity uses :math:`f_K`. Curvature follows CAMB's
sign convention, :math:`K = -\Omega_k (H_0/c)^2`.

Reference: the DESI Y3 C3-CMBx likelihood (``desi_y3_c3_cmbx_lklh_theory.theory.angular`` and ``.clkk``).
"""

import functools

import numpy as np
import jax.numpy as jnp


#: :math:`H_0 / c` in :math:`h/\mathrm{Mpc}`.
H0_OVER_C = 100. / 299792.458


@functools.cache
def gauss_legendre(order):
    """
    Gauss-Legendre nodes and weights on [-1, 1].

    Parameters
    ----------
    order : int
        Number of nodes.

    Returns
    -------
    nodes, weights : array (order,)
    """
    return np.polynomial.legendre.leggauss(int(order))


def nodes_and_weights(lower, upper, order=128):
    """
    Gauss-Legendre nodes and weights on ``[lower, upper]``.

    Parameters
    ----------
    lower, upper : float, array
        Integration bounds; arrays (of the same shape) give one quadrature per entry.
    order : int, default=128
        Number of nodes.

    Returns
    -------
    nodes, weights : array (..., order)
        The bounds' shape, then the nodes.
    """
    nodes, weights = gauss_legendre(order)
    lower, upper = jnp.asarray(lower)[..., None], jnp.asarray(upper)[..., None]
    half_width = 0.5 * (upper - lower)
    return half_width * nodes + 0.5 * (upper + lower), half_width * weights


def curvature(Omega_k):
    r"""
    Spatial curvature :math:`K = -\Omega_k (H_0/c)^2`; :math:`K > 0` is closed.

    Parameters
    ----------
    Omega_k : float
        :math:`\Omega_k`.

    Returns
    -------
    curvature : float
        :math:`K` [:math:`(h/\mathrm{Mpc})^2`].
    """
    return -Omega_k * H0_OVER_C**2


def comoving_transverse_distance(chi, curvature):
    r"""
    Comoving transverse distance (cosmoprimo's name) at comoving radial distance :math:`\chi`, :math:`f_K(\chi)`: :math:`R \sin(\chi/R)`,
    :math:`\chi`, :math:`R \sinh(\chi/R)` for :math:`K > 0`, :math:`K = 0`, :math:`K < 0`, with :math:`R = |K|^{-1/2}`; differentiable
    in :math:`K` at :math:`K = 0`. Also of a distance difference, which the cosmology's ``comoving_transverse_distance(z)`` does not serve.

    Parameters
    ----------
    chi : float, array
        Comoving radial distance [Mpc/h].
    curvature : float
        :math:`K` [:math:`(h/\mathrm{Mpc})^2`], see :func:`curvature`.

    Returns
    -------
    f_k : array
        :math:`f_K(\chi)` [Mpc/h], the shape of ``chi``.
    """
    chi, curvature = jnp.asarray(chi), jnp.asarray(curvature)
    curvature_chi2 = curvature * chi**2
    # near K = 0, the series in K chi^2 (accurate to 1e-17): the closed forms go through |K|^(1/2), whose derivative diverges at K = 0
    small = jnp.abs(curvature_chi2) < 1e-3
    series = chi * (1. - curvature_chi2 / 6. + curvature_chi2**2 / 120. - curvature_chi2**3 / 5040.)
    # The closed forms are evaluated at a harmless point where small, so that the branch not taken carries no NaN into the gradient. A
    # placeholder curvature of 1 alone did not do it, as sinh(chi) overflows past chi ~ 710 Mpc/h, and its infinite derivative times the
    # zero cotangent of the branch not taken gave NaN reverse-mode gradients (every C_ell x CMB-lensing likelihood).
    root_curvature = jnp.sqrt(jnp.abs(jnp.where(small, 1., curvature)))
    argument = jnp.where(small, 0., root_curvature * chi)
    closed = jnp.where(curvature > 0., jnp.sin(argument) / root_curvature, jnp.sinh(argument) / root_curvature)
    return jnp.where(small, series, closed)


def lensing_leg(k):
    r"""
    Lensing leg in Fourier space, :math:`-\nabla^2 / 2 \to k^2 / 2`, applied to the Weyl potential :math:`\Phi + \Psi`: the convergence (or
    magnification) of a mode is :math:`(k^2 / 2) (\Phi + \Psi)` times the geometric kernel.

    Parameters
    ----------
    k : float, array
        Wavenumbers [h/Mpc].

    Returns
    -------
    factor : array
        :math:`k^2 / 2`, the shape of ``k``.
    """
    return 0.5 * jnp.asarray(k)**2


def redshift_at_distance(chi, z_lookup, chi_lookup):
    r"""
    Redshift at comoving radial distance ``chi``, from the (monotonic) distance tabulated on ``z_lookup``, linear in :math:`\chi`.

    Parameters
    ----------
    chi : float, array
        Comoving radial distances [Mpc/h].
    z_lookup, chi_lookup : array
        Redshifts and their comoving radial distances.

    Returns
    -------
    z : array
        The shape of ``chi``.
    """
    return jnp.interp(jnp.asarray(chi), chi_lookup, z_lookup)


def cmb_lensing_kernel(chi, chi_star, curvature):
    r"""
    Geometric CMB convergence kernel, multiplying :math:`(k^2 / 2)(\Phi + \Psi)` (:func:`lensing_leg`),

    .. math::

        g_\kappa(\chi) = \frac{f_K(\chi) f_K(\chi_\ast - \chi)}{f_K(\chi_\ast)}.

    Parameters
    ----------
    chi : array
        Comoving radial distances [Mpc/h] of the quadrature nodes.
    chi_star : float
        Comoving radial distance to last scattering [Mpc/h].
    curvature : float
        :math:`K` [:math:`(h/\mathrm{Mpc})^2`].

    Returns
    -------
    kernel : array
        :math:`g_\kappa` [Mpc/h], the shape of ``chi``.
    """
    return comoving_transverse_distance(chi, curvature) * comoving_transverse_distance(chi_star - chi, curvature)\
           / comoving_transverse_distance(chi_star, curvature)


def piecewise_linear_density(z, z_nodes, density_nodes):
    """
    Piecewise-linear density through ``(z_nodes, density_nodes)``, zero outside ``[z_nodes[0], z_nodes[-1]]``; not normalized.

    Parameters
    ----------
    z : float, array
        Redshifts.
    z_nodes, density_nodes : array
        Nodes of the density.

    Returns
    -------
    density : array
        The shape of ``z``.
    """
    z = jnp.asarray(z)
    inside = (z >= z_nodes[0]) & (z <= z_nodes[-1])
    return jnp.where(inside, jnp.interp(z, z_nodes, density_nodes), 0.)


def galaxy_kernel(z, efunc, density, normalization):
    r"""
    Galaxy clustering kernel per unit comoving distance, :math:`W_g = (H_0/c)\, E(z)\, (dN/dz) / \int dz\, dN/dz`.

    Parameters
    ----------
    z : array
        Redshifts.
    efunc : array
        :math:`E(z) = H(z) / H_0` there.
    density : array
        :math:`dN/dz` there.
    normalization : float
        :math:`\int dz\, dN/dz`.

    Returns
    -------
    kernel : array
        :math:`W_g` [h/Mpc].
    """
    return H0_OVER_C * efunc * density / normalization


def magnification_efficiency(chi, source_chi, source_weights, source_kernel, curvature):
    r"""
    Lensing efficiency of a source distribution,

    .. math::

        \int_{\max(\chi, \chi_\mathrm{min})}^{\chi_\mathrm{max}} d\chi'\, W_g(\chi') \frac{f_K(\chi' - \chi)}{f_K(\chi')}.

    Parameters
    ----------
    chi : array
        Comoving radial distances [Mpc/h] it is evaluated at.
    source_chi, source_weights : array (..., nsource)
        Per ``chi``, the quadrature nodes and weights over the sources (last axis).
    source_kernel : array (..., nsource)
        :math:`W_g` at ``source_chi``.
    curvature : float
        :math:`K` [:math:`(h/\mathrm{Mpc})^2`].

    Returns
    -------
    efficiency : array
        The shape of ``chi``.
    """
    integrand = source_kernel * comoving_transverse_distance(source_chi - chi[..., None], curvature)\
                / comoving_transverse_distance(source_chi, curvature)
    return jnp.sum(integrand * source_weights, axis=-1)


def magnification_kernel(chi, efficiency, curvature):
    r"""
    Geometric magnification kernel, multiplying :math:`(k^2 / 2)(\Phi + \Psi)` (:func:`lensing_leg`),
    :math:`g_\mu = f_K(\chi)\, \mathrm{efficiency}(\chi)`; the number-count factor :math:`5 s_\mu - 2` is not included.

    Parameters
    ----------
    chi : array
        Comoving radial distances [Mpc/h].
    efficiency : array
        :func:`magnification_efficiency` at ``chi``.
    curvature : float
        :math:`K` [:math:`(h/\mathrm{Mpc})^2`].

    Returns
    -------
    kernel : array
        :math:`g_\mu` [Mpc/h].
    """
    return comoving_transverse_distance(chi, curvature) * efficiency


def power_law_interpolate(k, k_table, pk_table):
    """
    Log-log linear interpolation of positive spectra, with power-law tails continued from the two end points.

    Parameters
    ----------
    k : array (..., nk)
        Wavenumbers to interpolate at.
    k_table : array (ntable,)
        Wavenumbers of the table.
    pk_table : array (..., ntable)
        Spectra on ``k_table``, broadcast against the leading axes of ``k``.

    Returns
    -------
    pk : array
        The shape of ``k``.
    """
    # the tails are the end intervals' lines continued: each point reads the line of its interval (the end ones beyond the table), its two
    # values a gather (jnp.interp, row by row, with the tails patched, took 2.4 ms of the 14 ms of ten KappaGalaxyBasis' Weyl ratios, batch of 16)
    log_k_table, log_pk_table, log_k = jnp.log(k_table), jnp.log(pk_table), jnp.log(k)
    # the interval of the increasing table each value lies in, from 0 to size - 2 (the end ones beyond)
    interval = jnp.clip(jnp.searchsorted(log_k_table, log_k, side='right') - 1, 0, log_k_table.shape[-1] - 2)
    if log_pk_table.ndim == 1:
        lower, upper = log_pk_table[interval], log_pk_table[interval + 1]
    else:
        log_pk_table = jnp.broadcast_to(log_pk_table, log_k.shape[:-1] + log_pk_table.shape[-1:])
        lower, upper = jnp.take_along_axis(log_pk_table, interval, axis=-1), jnp.take_along_axis(log_pk_table, interval + 1, axis=-1)
    x_lower, x_upper = log_k_table[interval], log_k_table[interval + 1]
    return jnp.exp(lower + (log_k - x_lower) / (x_upper - x_lower) * (upper - lower))


def local_cubic_stencils(x_table):
    r"""
    interpax's ``'cubic'`` interpolation (C1 local cubic: the slope at a knot the mean of the secants on both sides, one-sided at the
    ends) on the fixed knots ``x_table``, as a linear map of the data: in the interval ``i`` (between knots ``i`` and ``i + 1``), at the
    fraction ``t`` of it, the value is :math:`\sum_{p, m} t^p\, s_{p, i, m}\, f_{b_i + m}`, a stencil of four knots from ``b_i``.

    Parameters
    ----------
    x_table : array (n,)
        Knots, increasing, at least four (numpy: fixed).

    Returns
    -------
    stencils : array (4, n - 1, 4)
        :math:`s_{p, i, m}`.
    starts : array (n - 1,)
        :math:`b_i`.
    """
    x_table = np.asarray(x_table, dtype='f8')
    size = x_table.size
    if size < 4:
        raise ValueError(f'a local cubic stencil needs at least 4 knots, got {size}')
    data, widths = np.eye(size), np.diff(x_table)
    secants = np.diff(data, axis=0) / widths[:, None]  # (n - 1, n), of the unit data vectors
    slopes = np.concatenate([secants[:1], 0.5 * (secants[:-1] + secants[1:]), secants[-1:]])
    value0, value1 = data[:-1], data[1:]
    slope0, slope1 = slopes[:-1] * widths[:, None], slopes[1:] * widths[:, None]
    coefficients = np.stack([value0, slope0, -3. * value0 + 3. * value1 - 2. * slope0 - slope1, 2. * value0 - 2. * value1 + slope0 + slope1])
    starts = np.clip(np.arange(size - 1) - 1, 0, size - 4)
    stencils = np.take_along_axis(coefficients, (starts[:, None] + np.arange(4))[None, :, :], axis=2)
    assert np.allclose(np.abs(coefficients).sum(axis=-1), np.abs(stencils).sum(axis=-1), rtol=1e-12, atol=0.), 'a stencil is wider than four knots'
    return stencils, starts


def cubic_projection_matrix(k, k_table, factors):
    r"""
    The matrix :math:`M` of the sums over quadrature nodes :math:`\sum_i F_{i\ell}\, P(k_{i\ell})`, ``P`` a table on ``k_table`` interpolated
    as interpax's ``interp1d(log k, log k_table, P, method='cubic')`` (:func:`local_cubic_stencils`): :math:`M` times the table. The
    interpolation and the projection being linear in the table, a table of several columns is one matrix product, rather than its
    interpolation column by column at every (node, multipole) and a projection of each (9.7 of the 14 ms of ten KappaGalaxyBasis, batch of
    16). Each (node, multipole) adds its factor times its four stencil weights to its row.

    Parameters
    ----------
    k : array (nnodes, nell)
        Wavenumbers, within ``k_table`` (else the end intervals' cubics continue).
    k_table : array (ntable,)
        Wavenumbers of the table (numpy: fixed).
    factors : array (..., nnodes, nell)
        :math:`F`, e.g. quadrature weight times kernels over :math:`f_K^2` times lensing legs.

    Returns
    -------
    matrix : array (..., nell, ntable)
    """
    stencils, starts = local_cubic_stencils(np.log(k_table))
    log_k, log_k_table = jnp.log(k), jnp.log(jnp.asarray(k_table, dtype='f8'))
    interval = jnp.clip(jnp.searchsorted(log_k_table, log_k, side='right') - 1, 0, log_k_table.shape[-1] - 2)  # as in power_law_interpolate
    fraction = (log_k - log_k_table[interval]) / (log_k_table[interval + 1] - log_k_table[interval])
    local = jnp.asarray(stencils)[:, interval]  # (4 powers, nnodes, nell, 4 knots)
    weights = ((local[3] * fraction[..., None] + local[2]) * fraction[..., None] + local[1]) * fraction[..., None] + local[0]
    nell, ntable = k.shape[-1], len(k_table)
    columns = jnp.asarray(starts)[interval][..., None] + np.arange(4)  # (nnodes, nell, 4)
    index = (jnp.arange(nell)[:, None] * ntable + columns).ravel()  # flattened (multipole, table knot)
    values = (factors[..., None] * weights).reshape(factors.shape[:-2] + (-1,))
    matrix = jnp.zeros(factors.shape[:-2] + (nell * ntable,), dtype=values.dtype).at[..., index].add(values)
    return matrix.reshape(factors.shape[:-2] + (nell, ntable))


def cubic_spline_basis(x_table):
    """
    Return the not-a-knot cubic splines of the unit data vectors on the knots ``x_table``, which are the fixed linear map from the data
    to the spline's coefficients (:func:`cubic_spline`).

    Parameters
    ----------
    x_table : array (n,)
        Knots, increasing (numpy: fixed).

    Returns
    -------
    basis : array (4, n - 1, n)
        The piecewise-cubic coefficients, highest power first, per interval, of the spline of each unit data vector.
    """
    from scipy.interpolate import CubicSpline

    x_table = np.asarray(x_table, dtype='f8')
    return CubicSpline(x_table, np.eye(x_table.size), bc_type='not-a-knot', extrapolate=True).c


def cubic_spline(x, x_table, table, extrapolate=True, basis=None):
    """
    Cubic spline (not-a-knot) of the rows of ``table`` on the fixed knots ``x_table``, evaluated at ``x``: as
    ``scipy.interpolate.CubicSpline`` (and ``interpax.CubicSpline``), without a linear solve at run time.

    The knots being fixed, the spline's coefficients are a fixed linear map of the data (:func:`cubic_spline_basis`), computed once in
    numpy. ``interpax`` solves a tridiagonal system per column of ``table`` instead, which jax runs on GPU as one cuSPARSE call per column:
    under a batched likelihood, hundreds of thousands of launches per evaluation, with the GPU idle.

    Parameters
    ----------
    x : float, array
        Where to evaluate.
    x_table : array (n,)
        Knots, increasing (numpy: fixed; traced when ``basis`` is given, e.g. a calculator's knots batched by snap).
    table : array (n, ...)
        Values, first axis on ``x_table``.
    extrapolate : bool, default=True
        Continue the end intervals' cubics beyond the knots; else NaN there.
    basis : array (4, n - 1, n), default=None
        :func:`cubic_spline_basis` of ``x_table``, computed beforehand; by default computed here.

    Returns
    -------
    values : array
        ``x``'s shape, then ``table``'s trailing ones.
    """
    if basis is None:
        basis = cubic_spline_basis(x_table)
    x_table = jnp.asarray(x_table, dtype='f8')
    coefficients = jnp.tensordot(jnp.asarray(basis), table, axes=([2], [0]))  # (4, n - 1, ...)
    x = jnp.asarray(x)
    interval = jnp.clip(jnp.searchsorted(x_table, x, side='right') - 1, 0, x_table.shape[-1] - 2)  # as in power_law_interpolate
    offset = (x - x_table[interval]).reshape(x.shape + (1,) * (coefficients.ndim - 2))
    local = coefficients[:, interval]  # (4,) + x's shape + the rows' shape
    values = ((local[0] * offset + local[1]) * offset + local[2]) * offset + local[3]
    if extrapolate:
        return values
    outside = ((x < x_table[0]) | (x > x_table[-1])).reshape(offset.shape)
    return jnp.where(outside, jnp.nan, values)


def spline_in_redshift(z, z_table, pk_table, basis=None):
    r"""
    Cubic spline (not-a-knot) of :math:`\ln P` in :math:`\ln(1 + z)`, from the rows of ``pk_table`` on ``z_table`` to ``z``; the end
    intervals' cubics continue beyond the table.

    Parameters
    ----------
    z : float, array
        Redshifts to interpolate at.
    z_table : array (nz,)
        Redshifts of the table (fixed; traced when ``basis`` is given).
    pk_table : array (nz, ...)
        Positive spectra, first axis on ``z_table``.
    basis : array (4, nz - 1, nz), default=None
        :func:`cubic_spline_basis` of :math:`\ln(1 + z)` on ``z_table``, computed beforehand; by default computed here.

    Returns
    -------
    pk : array
        ``z``'s shape, then ``pk_table``'s trailing ones.
    """
    log_z_table = np.log1p(np.asarray(z_table, dtype='f8')) if basis is None else jnp.log1p(jnp.asarray(z_table, dtype='f8'))
    return jnp.exp(cubic_spline(jnp.log1p(jnp.asarray(z)), log_z_table, jnp.log(pk_table), basis=basis))


def limber_wavenumbers(ell, f_k):
    r"""
    Limber wavenumbers :math:`k = (\ell + 1/2) / f_K(\chi)`.

    Parameters
    ----------
    ell : array
        Multipoles.
    f_k : array
        :math:`f_K(\chi)` [Mpc/h] of the quadrature nodes.

    Returns
    -------
    k : array
        Shape ``f_k.shape + ell.shape``.
    """
    return (jnp.asarray(ell) + 0.5) / jnp.asarray(f_k)[..., None]


def project(weights, kernel_product, f_k, power):
    r"""
    Limber integral :math:`\sum_i w_i\, W_a W_b(\chi_i)\, P(k_i, z_i) / f_K(\chi_i)^2` over the quadrature nodes.

    Parameters
    ----------
    weights, kernel_product, f_k : array (..., nnodes)
        Quadrature weights, :math:`W_a W_b` and :math:`f_K` at the nodes (last axis).
    power : array (..., nnodes, nell)
        The power at the nodes' Limber wavenumbers, lensing legs included.

    Returns
    -------
    spectrum : array (..., nell)
    """
    return jnp.sum((weights * kernel_product / f_k**2)[..., None] * power, axis=-2)
