"""MCSamples diagnostics: Gelman-Rubin, autocorrelation, and Geweke statistics.

Adapted from desilike_bak/desilike/samples/diagnostics.py.
"""

import logging
import warnings

import numpy as np
from scipy.linalg import eigvalsh
from scipy.special import softmax

from .samples import _vals, _normalise_params


logger = logging.getLogger('Diagnostics')


# ── internal helpers ──────────────────────────────────────────────────────────

def _is_chain_sequence(chains):
    """Return ``True`` if *chains* is a list/tuple of chains."""
    return isinstance(chains, (list, tuple))


def _inv(mat, check_valid='raise'):
    """Return the inverse of a 2-D matrix with optional accuracy check.

    Parameters
    ----------
    mat : array_like
        Square 2-D matrix.
    check_valid : str, default='raise'
        What to do when :math:`mat \\cdot mat^{-1}` deviates from the identity:
        ``'raise'``, ``'warn'``, or ``'ignore'``.

    Returns
    -------
    invmat : array
        Inverse of *mat*, or ``None`` if the inversion failed and
        ``check_valid`` is not ``'raise'``.
    """
    mat = np.asarray(mat)
    if mat.ndim == 0:
        return 1.0 / mat
    invmat = None
    try:
        invmat = np.linalg.inv(mat)
    except np.linalg.LinAlgError as exc:
        if check_valid == 'raise':
            raise exc
        elif check_valid == 'warn':
            warnings.warn(f'Matrix inversion failed: {exc}')
        elif check_valid != 'ignore':
            raise ValueError('check_valid must be one of ["raise", "warn", "ignore"]') from exc
        return None

    # Accuracy check: mat @ invmat ≈ I
    if check_valid != 'ignore':
        tmp = mat.dot(invmat)
        ref = np.eye(tmp.shape[0], dtype=tmp.dtype)
        if not np.allclose(tmp, ref, rtol=1e-3, atol=1e-3):
            msg = f'Numerically inaccurate inverse matrix, max absolute diff {np.max(np.abs(tmp - ref)):.6f}.'
            if check_valid == 'raise':
                raise np.linalg.LinAlgError(msg)
            elif check_valid == 'warn':
                warnings.warn(msg)
    return invmat


def _varied_names(chain):
    """Return names of non-derived variables in *chain*."""
    return chain.names(derived=False)


def _auto_window(taus, c):
    """Automated windowing procedure following Sokal (1989)."""
    m = np.arange(len(taus)) < c * taus
    if np.any(m):
        return np.argmin(m)
    return len(taus) - 1


def _iat_from_corr(corr, size, criterion, reliable, check_valid, param_name, **kwargs):
    """Compute IAT scalar from a 1-D normalised autocorrelation array."""
    if criterion == 'min_corr':
        min_corr_val = kwargs.get('min_corr', 0.0)
        ix = np.argmin(corr > min_corr_val * corr[0])
        toret = 2.0 * np.sum(corr[:ix]) - 1.0
    elif criterion == 'sokal':
        c_val  = kwargs.get('c', 5.0)
        taus   = 2.0 * np.cumsum(corr) - 1.0
        window = _auto_window(taus, c_val)
        toret  = taus[window]
    elif criterion == 'geyer':
        size_even  = size - size % 2
        corr       = corr[:size_even]
        corr_even  = corr[0::2].copy()
        corr_odd   = corr[1::2].copy()
        corr_sum   = corr_even + corr_odd
        mask       = np.ones_like(corr_sum, dtype=bool)
        ix         = np.argmin(mask)
        mask[:ix]  = False
        corr_odd[mask] = 0.0
        if ix < len(mask):
            mask[ix] = corr_even[ix] <= 0.0
        corr_even[mask] = 0.0
        corr_sum = corr_even + corr_odd
        updated  = np.minimum.accumulate(corr_sum)
        corr_even[corr_sum > updated] = updated[corr_sum > updated] / 2.0
        corr_odd[corr_sum > updated]  = updated[corr_sum > updated] / 2.0
        corr_sum = corr_even + corr_odd
        toret    = 2.0 * np.sum(corr_sum) - 1.0 - corr_even[ix]
    else:
        raise ValueError(
            f'Unknown criterion {criterion!r}; must be one of "min_corr", "sokal", "geyer"'
        )

    if reliable * toret > size:
        msg = (
            f'The chain is shorter than {reliable:d} times the integrated autocorrelation '
            f'time for {param_name!r}. Use this estimate with caution and run a longer chain!\n'
            f'N/{reliable:d} = {size / reliable:.0f};\ntau: {toret}'
        )
        if check_valid == 'raise':
            raise ValueError(msg)
        elif check_valid == 'warn':
            warnings.warn(msg)
        elif check_valid != 'ignore':
            raise ValueError('check_valid must be one of ["raise", "warn", "ignore"]')

    return toret


# ── public API ────────────────────────────────────────────────────────────────

def gelman_rubin(chains, params=None, nsplits=None, statistic='mean', method='eigen', return_matrices=False, check_valid='raise'):
    """Estimate Gelman-Rubin statistics.

    Compares the covariance of chain means to the mean of intra-chain
    covariances.  For 2-D chains (shape ``(nsteps, nwalkers)``), each chain is
    first flattened to ``(nsteps * nwalkers,)`` and GR is computed across those
    flattened chains.

    Non-scalar parameters (``shape != ()``) are flattened element-wise so that
    a parameter of shape ``(k,)`` contributes k columns to the joint statistic,
    consistent with how :meth:`~desilike.samples.MCSamples.covariance` treats them.

    Parameters
    ----------
    chains : MCSamples or list of MCSamples
        One or more :class:`~desilike.samples.MCSamples` instances.
    params : str, list of str, optional
        Parameters to include.  Defaults to all varied (non-derived)
        parameters.
    nsplits : int, optional
        If fewer than 2 chains are provided, split each chain into
        *nsplits* parts to produce at least 2 sub-chains.
    statistic : str or callable, default='mean'
        If ``'mean'``, compare chain means.  Otherwise a callable
        ``(chain, params) -> 1-D array`` of length ``total_flat_size``
        (i.e. already flattened across non-scalar variable dimensions).
    method : str, default='eigen'
        If ``'eigen'``, return eigenvalues of the covariance ratio; if
        ``'diag'``, return diagonal ratios.
    return_matrices : bool, default=False
        If ``True``, also return the pair ``(V, Wn1)`` of covariance
        matrices.
    check_valid : str, default='raise'
        Inversion accuracy policy: ``'raise'``, ``'warn'``, or
        ``'ignore'``.

    Returns
    -------
    gr : scalar or array
        Gelman-Rubin statistics; scalar when *params* is a single scalar
        string, else 1-D array of length ``total_flat_size``.
    matrices : tuple of array, optional
        Only when *return_matrices* is ``True``: ``(V, Wn1)``.

    Reference
    ---------
    http://www.stat.columbia.edu/~gelman/research/published/brooksgelman2.pdf
    """
    if not _is_chain_sequence(chains):
        chains = [chains]

    if any(chain.ndim == 2 for chain in chains):
        chains = [chain.reshape(chain.size) for chain in chains]

    nchains = len(chains)
    if nchains < 2:
        if nsplits is None or nchains * nsplits < 2:
            raise ValueError(
                'Provide at least 2 chains to estimate Gelman-Rubin, or specify '
                f'nsplits >= {int(2.0 / nchains + 0.5):d}'
            )
        chains = [
            chain[islab * len(chain) // nsplits:(islab + 1) * len(chain) // nsplits]
            for islab in range(nsplits)
            for chain in chains
        ]

    sizes = [chain.size for chain in chains]
    if any(size < 2 for size in sizes):
        raise ValueError(f'Not enough samples ({sizes}) to estimate Gelman-Rubin')

    if params is None:
        params = _varied_names(chains[0])

    is_scalar, params = _normalise_params(chains[0], params)

    nchains = len(chains)  # may have grown after splitting

    if statistic == 'mean':
        def statistic(chain, params):
            # Flatten non-scalar param means to a 1-D array of total_flat_size,
            # matching the column layout used by covariance().
            parts = [np.atleast_1d(np.asarray(chain.mean(param))).ravel() for param in params]
            return np.concatenate(parts)

    means  = np.asarray([statistic(chain, params) for chain in chains])          # (nchains, total_flat_size)
    covs   = np.asarray([np.asarray(chain.covariance(params)) for chain in chains])  # (nchains, total_flat_size, total_flat_size)
    wsums  = np.asarray([chain.weight.sum() for chain in chains])
    w2sums = np.asarray([(chain.weight * chain.aweight).sum() for chain in chains])

    # W = "within-chain" covariance
    Wn1 = np.average(covs, weights=wsums, axis=0)
    Wn  = np.average(
        ((wsums - w2sums / wsums) / wsums)[:, None, None] * covs,
        weights=wsums,
        axis=0,
    )
    # B = "between-chain" covariance (unweighted by length — to detect short-chain outliers)
    B = np.cov(means.T, ddof=1)
    V = Wn + (nchains + 1.0) / nchains * B

    if method == 'eigen':
        # Normalise by std for numerical stability, then solve the symmetric
        # generalized eigenproblem V x = lambda W x directly.  inv(W) @ V is
        # not symmetric in general and therefore cannot be passed to eigvalsh.
        stddev  = np.sqrt(np.diag(V).real)
        V_norm  = V / stddev[:, None] / stddev[None, :]
        Wn1_norm = Wn1 / stddev[:, None] / stddev[None, :]
        try:
            toret = eigvalsh(V_norm, Wn1_norm)
        except np.linalg.LinAlgError as exc:
            raise ValueError('Generalized eigenvalue decomposition failed') from exc
    else:
        toret = np.diag(V) / np.diag(Wn1)

    # Only unwrap to a scalar when the single requested param is truly scalar
    # (contributes exactly one column); non-scalar params return an array.
    if is_scalar and toret.size == 1:
        toret = toret[0]

    if return_matrices:
        return toret, (V, Wn1)
    return toret


def autocorrelation(chains, params=None):
    """Estimate the weighted autocorrelation function.

    Adapted from https://github.com/dfm/emcee/blob/main/src/emcee/autocorr.py

    For non-scalar parameters (``shape != ()``), the autocorrelation is computed
    independently for each element.  A parameter of shape ``(k,)`` contributes
    k rows to the output.

    Parameters
    ----------
    chains : MCSamples or list of MCSamples
        One or more :class:`~desilike.samples.MCSamples` instances.
    params : str, list of str, optional
        Parameters to compute autocorrelation for.  Defaults to all varied
        (non-derived) parameters.

    Returns
    -------
    autocorr : array
        Normalised autocorrelation.

        - Single scalar parameter: shape ``(nsamples,)``.
        - Single non-scalar parameter of shape ``(*var_shape,)``:
          shape ``(*var_shape, nsamples)``.
        - List of parameters (possibly mixed): shape
          ``(total_flat_size, nsamples)`` where each non-scalar parameter
          contributes its flattened number of elements.
    """
    if not _is_chain_sequence(chains):
        chains = [chains]

    if params is None:
        params = _varied_names(chains[0])

    if isinstance(params, (list, tuple)):
        # Concatenate along axis 0 so mixed scalar/non-scalar shapes are handled.
        # np.atleast_2d turns a scalar result (size,) into (1, size).
        results = [np.atleast_2d(autocorrelation(chains, param)) for param in params]
        return np.concatenate(results, axis=0)

    # Single param from here on
    value_0 = _vals(chains[0], params)   # (size,) or (size, *var_shape)
    var_shape = value_0.shape[1:]
    size = value_0.shape[0]

    if var_shape:
        # Non-scalar: compute per element and return (*var_shape, size).
        flat_size = int(np.prod(var_shape))
        toret = np.zeros((flat_size, size))
        for chain in chains:
            value  = _vals(chain, params).reshape(size, flat_size)   # (size, flat_size)
            weight = chain.weight.ravel()
            for elem_idx in range(flat_size):
                col = value[:, elem_idx]
                x = (col - np.average(col, weights=weight)) * weight
                toret[elem_idx] += _autocorrelation_1d(x)
        return (toret / len(chains)).reshape(var_shape + (size,))

    # Scalar param
    toret = 0.0
    for chain in chains:
        value  = _vals(chain, params).ravel()
        weight = chain.weight.ravel()
        x = (value - np.average(value, weights=weight)) * weight
        toret += _autocorrelation_1d(x)
    return toret / len(chains)


def integrated_autocorrelation_time(chains, params=None, criterion='sokal', reliable=50, check_valid='warn', **kwargs):
    r"""Estimate the integrated autocorrelation time (IAT).

    Averaged over all chains.  2-D chains (shape ``(nsteps, nwalkers)``) are
    automatically expanded into ``nwalkers`` independent 1-D chains.
    Adapted from https://github.com/dfm/emcee/blob/main/src/emcee/autocorr.py
    and https://github.com/blackjax-devs/blackjax/blob/main/blackjax/diagnostics.py

    See :func:`effective_sample_size` for the corresponding effective sample size.

    For non-scalar parameters, IAT is computed independently for each element.

    Parameters
    ----------
    chains : MCSamples or list of MCSamples
        One or more :class:`~desilike.samples.MCSamples` instances.
    params : str, list of str, optional
        Parameters to compute IAT for.  Defaults to all varied (non-derived)
        parameters.
    criterion : str, default='sokal'
        Stopping criterion for the autocorrelation sum
        :math:`\\hat{\\tau} = -1 + 2 \\sum_{t=0}^{N} \\hat{\\rho}_{t}`:

        - ``'min_corr'``: largest :math:`N` with
          :math:`\\hat{\\rho}_{N} > \\text{min\\_corr}`.
          Pass ``min_corr`` in *kwargs* (default 0).
        - ``'sokal'``: smallest :math:`N` with :math:`N > c \\hat{\\tau}_{N}`.
          Pass ``c`` in *kwargs* (default 5).
        - ``'geyer'``: largest :math:`N` with
          :math:`\\hat{\\rho}_{2N} + \\hat{\\rho}_{2N+1} > 0`.

    reliable : int, default=50
        Minimum ratio of chain length to IAT for the estimate to be
        considered reliable.
    check_valid : str, default='warn'
        What to do when the chain is shorter than ``reliable * IAT``:
        ``'raise'``, ``'warn'``, or ``'ignore'``.

    Returns
    -------
    iat : scalar or array
        Integrated autocorrelation time.

        - Single scalar parameter: scalar.
        - Single non-scalar parameter of shape ``(*var_shape,)``:
          array of shape ``(*var_shape,)``.
        - List of parameters (possibly mixed): 1-D array of length
          ``total_flat_size``.
    """
    if not _is_chain_sequence(chains):
        chains = [chains]

    flat_chains = []
    for chain in chains:
        if chain.ndim == 2:
            flat_chains.extend(chain[:, walker_idx] for walker_idx in range(chain.shape[1]))
        else:
            flat_chains.append(chain)
    chains = flat_chains

    if params is None:
        params = _varied_names(chains[0])

    if isinstance(params, (list, tuple)):
        results = [
            np.atleast_1d(np.asarray(
                integrated_autocorrelation_time(
                    chains, param,
                    criterion=criterion, reliable=reliable,
                    check_valid=check_valid, **kwargs,
                )
            ))
            for param in params
        ]
        return np.concatenate(results)

    # Single parameter from here on
    sizes = [chain.size for chain in chains]
    if not all(size == sizes[0] for size in sizes):
        raise ValueError(f'All chains must have the same length; found {sizes}')
    if any(size < 2 for size in sizes):
        raise ValueError(f'Not enough samples ({sizes}) to estimate IAT')

    size = chains[0].size
    corr = autocorrelation(chains, params)   # (size,) for scalar, (*var_shape, size) for non-scalar

    if corr.ndim > 1:
        # Non-scalar parameter: compute IAT per element.
        flat_size = int(np.prod(corr.shape[:-1]))
        var_shape = corr.shape[:-1]
        corr_flat = corr.reshape(flat_size, size)
        iat_flat = np.array([
            _iat_from_corr(corr_flat[elem_idx], size, criterion, reliable, check_valid, params, **kwargs)
            for elem_idx in range(flat_size)
        ])
        return iat_flat.reshape(var_shape)

    return _iat_from_corr(corr, size, criterion, reliable, check_valid, params, **kwargs)


def effective_sample_size(chains, params=None, **kwargs):
    """Estimate the total effective sample size (ESS) of all chains.

    This is the number of samples, summed over chains and walkers, divided by the
    integrated autocorrelation time (IAT).

    Parameters
    ----------
    chains : MCSamples or list of MCSamples
        One or more :class:`~desilike.samples.MCSamples` instances.
    params : str, list of str, optional
        Parameters to compute ESS for.  Defaults to all varied (non-derived)
        parameters.
    **kwargs
        Passed to :func:`integrated_autocorrelation_time`.

    Returns
    -------
    ess : scalar or array
        Effective sample size, of the same shape as the IAT.
    """
    if not _is_chain_sequence(chains):
        chains = [chains]
    return sum(chain.size for chain in chains) / integrated_autocorrelation_time(chains, params=params, **kwargs)


def _autocorrelation_1d(x):
    """Estimate the normalised autocorrelation function of a 1-D time series.

    Taken from https://github.com/dfm/emcee/blob/main/src/emcee/autocorr.py

    Parameters
    ----------
    x : array_like
        1-D time series (already mean-subtracted and weighted if desired).

    Returns
    -------
    acf : array
        Normalised autocorrelation function of length ``len(x)``.
    """
    from numpy import fft

    x = np.atleast_1d(x)
    if x.ndim != 1:
        raise ValueError(
            f'Expected a 1-D array; got shape {x.shape}'
        )
    if x.size < 2:
        raise ValueError(
            f'Need at least 2 samples to compute autocorrelation; got {x.size:d}'
        )

    # Next power-of-2 length for zero-padding
    n   = 2 ** (2 * len(x) - 1).bit_length()
    f   = fft.fft(x, n=n)
    acf = fft.ifft(f * np.conjugate(f))[:len(x)].real
    acf /= acf[0]
    return acf


def geweke(chains, params=None, first=0.1, last=0.5):
    """Estimate Geweke convergence statistics.

    Tests stationarity by comparing the mean of the first and last
    fractions of each chain relative to the combined spectral variance.

    For non-scalar parameters, the statistic is computed independently
    for each element.

    Parameters
    ----------
    chains : MCSamples or list of MCSamples
        One or more :class:`~desilike.samples.MCSamples` instances.
    params : str, list of str, optional
        Parameters to include.  Defaults to all varied (non-derived)
        parameters.
    first : float, default=0.1
        Fraction of samples to take from the start of each chain.
    last : float, default=0.5
        Fraction of samples to take from the end of each chain.

    Returns
    -------
    geweke : array
        Geweke statistics.

        - Single scalar parameter: shape ``(nchains,)``.
        - Single non-scalar parameter of shape ``(*var_shape,)``:
          shape ``(*var_shape, nchains)``.
        - List of parameters (possibly mixed): shape
          ``(total_flat_size, nchains)``.
    """
    if not _is_chain_sequence(chains):
        chains = [chains]

    if params is None:
        params = _varied_names(chains[0])

    if isinstance(params, (list, tuple)):
        # np.atleast_2d turns (nchains,) → (1, nchains) so shapes are compatible.
        results = [np.atleast_2d(geweke(chains, param, first=first, last=last)) for param in params]
        return np.concatenate(results, axis=0)

    # Single parameter from here on
    toret = []
    for chain in chains:
        value   = _vals(chain, params)         # (nsamples,) or (nsamples, *var_shape)
        aweight = chain.aweight.ravel()        # (nsamples,)
        fweight = chain.fweight.ravel()        # (nsamples,)

        nsamples = chain.size                  # number of sample steps (not value.size!)
        ifirst = int(first * nsamples + 0.5)
        ilast  = int(last  * nsamples + 0.5)

        # Slice along the sample axis (axis 0); works for both scalar and non-scalar.
        value_first,   value_last   = value[:ifirst],   value[ilast:]
        aweight_first, aweight_last = aweight[:ifirst], aweight[ilast:]
        fweight_first, fweight_last = fweight[:ifirst], fweight[ilast:]

        nfirst = value_first.shape[0]
        nlast  = value_last.shape[0]
        if nfirst < 2 or nlast < 2:
            raise ValueError(
                f'Not enough samples ({nsamples:d}) to estimate Geweke statistics'
            )

        w_first = aweight_first * fweight_first
        w_last  = aweight_last  * fweight_last

        var_shape = value.shape[1:]
        if var_shape:
            # Non-scalar: compute per element.
            flat_size = int(np.prod(var_shape))
            vf = value_first.reshape(nfirst, flat_size)
            vl = value_last.reshape(nlast,   flat_size)
            diff_flat = np.empty(flat_size)
            for elem_idx in range(flat_size):
                mean_f = np.average(vf[:, elem_idx], weights=w_first)
                mean_l = np.average(vl[:, elem_idx], weights=w_last)
                var_f  = np.cov(vf[:, elem_idx], aweights=aweight_first, fweights=fweight_first)
                var_l  = np.cov(vl[:, elem_idx], aweights=aweight_last,  fweights=fweight_last)
                diff_flat[elem_idx] = np.abs(mean_f - mean_l) / (float(var_f) + float(var_l)) ** 0.5
            toret.append(diff_flat.reshape(var_shape))
        else:
            mean_first = np.average(value_first, weights=w_first)
            mean_last  = np.average(value_last,  weights=w_last)
            var_first = np.cov(value_first, aweights=aweight_first, fweights=fweight_first)
            var_last  = np.cov(value_last,  aweights=aweight_last,  fweights=fweight_last)
            toret.append(np.abs(mean_first - mean_last) / (float(var_first) + float(var_last)) ** 0.5)

    # Stack along a new last axis: scalar → (nchains,); (*var_shape,) → (*var_shape, nchains).
    return np.stack(toret, axis=-1)


# ── importance-sampling diagnostics ───────────────────────────────────────────

def kish_ess(log_weights):
    """Kish's effective sample size ``(sum w)^2 / sum w^2`` from log-weights.

    Parameters
    ----------
    log_weights : array
        Unnormalized log-weights; any additive constant cancels.

    Returns
    -------
    float
        Effective sample size, between 1 and ``log_weights.size``.
    """
    log_weights = np.asarray(log_weights, dtype='f8')
    log_weights = log_weights[np.isfinite(log_weights)]
    if not log_weights.size:
        return 0.
    weights = np.exp(log_weights - log_weights.max())
    return float(weights.sum()**2 / (weights**2).sum())


def systematic_resample(weights, nsamples, rng):
    r"""Systematic resampling of *weights*, returning *nsamples* indices.

    A single uniform draw :math:`u \sim \mathcal{U}(0, 1)` places a regular comb of
    :math:`N` positions on the unit interval, and each position picks the index whose
    normalized cumulative weight first exceeds it:

    .. math::

        p_k = \frac{u + k}{N}, \quad k = 0, \dots, N - 1, \qquad
        i_k = \min \Big\{ i : \sum_{j \le i} \bar{w}_j \ge p_k \Big\},
        \quad \bar{w}_j = \frac{w_j}{\sum_l w_l}.

    A particle of normalized weight :math:`\bar{w}_i` therefore appears either
    :math:`\lfloor N \bar{w}_i \rfloor` or :math:`\lceil N \bar{w}_i \rceil` times, never
    more and never fewer -- the counts are exactly the multinomial ones rounded, with only
    the single shared :math:`u` left random. That is the whole reason to prefer it:
    unbiased like multinomial resampling, at the same cost, but with lower variance, which
    makes it the standard choice inside sequential Monte Carlo.

    Parameters
    ----------
    weights : array
        Non-negative weights; normalized internally.
    nsamples : int
        Number of indices to draw.
    rng : numpy.random.Generator
        Random number generator, supplying the single uniform offset.

    Returns
    -------
    numpy.ndarray, shape ``(nsamples,)``
        Indices into *weights*.
    """
    weights = np.asarray(weights, dtype='f8')
    total = weights.sum()
    if not np.isfinite(total) or total <= 0.:
        raise ValueError('weights must contain at least one positive finite value.')
    positions = (rng.random() + np.arange(nsamples)) / nsamples
    index = np.searchsorted(np.cumsum(weights / total), positions)
    return np.clip(index, 0, weights.size - 1)


def _gpd_shape(tail):
    """Zhang & Stephens (2009) profile-likelihood estimate of the GPD shape parameter."""
    ntail = tail.size
    ngrid = 30 + int(np.sqrt(ntail))
    grid = 1. - np.sqrt(ngrid / (np.arange(1, ngrid + 1) - 0.5))
    grid /= 3. * tail[int(ntail / 4 + 0.5) - 1]
    grid += 1. / tail[-1]
    shapes = np.log1p(-grid[:, None] * tail).mean(axis=-1)
    profile = ntail * (np.log(-grid / shapes) - shapes - 1.)
    theta = (grid * softmax(profile)).sum()
    shape = np.log1p(-theta * tail).mean()
    # Weakly informative prior on the shape, as in the reference implementation.
    return (ntail * shape + 10. * 0.5) / (ntail + 10.)


def pareto_khat(log_weights):
    """Pareto-smoothed importance-sampling diagnostic k-hat.

    A generalized-Pareto distribution is fitted to the upper tail of the weights;
    its shape parameter k estimates the number of finite moments of the weight
    distribution. ``k < 0.5`` is fine, ``0.5-0.7`` is usable, ``> 0.7`` means the
    weight variance is effectively infinite and :func:`kish_ess` is optimistic --
    the failure mode to watch when a proposal under-covers the target in the tails,
    where a healthy-looking Kish ESS hides a broken correction.

    .. rubric:: References
    - Vehtari et al., https://arxiv.org/abs/1507.02646

    Parameters
    ----------
    log_weights : array
        Unnormalized log-weights.

    Returns
    -------
    float
        Estimated shape parameter, or ``nan`` when there is no tail to fit: too few
        samples, or (nearly) all weights equal.
    """
    log_weights = np.asarray(log_weights, dtype='f8')
    log_weights = log_weights[np.isfinite(log_weights)]
    nsamples = log_weights.size
    ntail = int(np.ceil(min(nsamples / 5., 3. * np.sqrt(nsamples))))
    if ntail < 5:
        return np.nan
    weights = np.sort(np.exp(log_weights - log_weights.max()))
    cutoff = weights[-ntail - 1]
    # Weights tied with the cutoff (e.g. repeated chain points) are not part of the tail.
    tail = weights[weights > cutoff] - cutoff
    return float(_gpd_shape(tail)) if tail.size >= 5 else np.nan
