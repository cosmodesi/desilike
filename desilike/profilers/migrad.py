"""JAX MIGRAD profiler kernel: Minuit's variable-metric minimiser in JAX, jit-compiled and vectorized over starting points.

:func:`migrad` follows Minuit2 (VariableMetricBuilder) in its main steps:

- parameters with limits are mapped to an unbounded internal space (Minuit's sin / sqrt transforms);
- the seed: initial gradient and second derivatives from the parameter errors (InitialGradientCalculator), refined by the numerical
  gradient, and the inverse Hessian V = diag(1 / g2);
- the numerical gradient: two-point differences with Minuit's step tuning from the second derivatives (Numerical2PGradientCalculator),
  all the parameters' shifted points evaluated in one vmapped call; or the gradient of the function by JAX;
- each iteration: the step -V g, a parabolic line search along it, the gradient at the new point, the Davidon (DFP) update of V;
- V made positive definite where needed (MnPosDef);
- the stop when the expected distance to the minimum, edm = g^T V g / 2 inflated by (1 + 3 dcovar), is below 0.002 tolerance errordef.

HESSE runs as an outer stage, after the iterations of all the starts: with jax.hessian, or without any gradient as Minuit2's MnHesse
(each parameter's step searched for so that the second difference reaches a target set by the function's precision and value, the
off-diagonal elements from one more point per pair with the diagonal steps), all the parameters at once. Its V gives the edm and
restarts MIGRAD for the starts whose line search failed or whose edm is above target, as Minuit (strategy 1) restarts after HESSE; a
last HESSE gives the covariance, 2 errordef V, in the external parameters. Inside the iterations a failed line search restarts V from its
diagonal seed instead: under jax.vmap a conditional HESSE would be computed for every start at every iteration.
It leaves out Minuit2's strategy levels and MINOS.

Under jax.vmap, the iterations go on until the slowest start has stopped; the starts that have stopped are carried unchanged.

Measured on w0waCDM DESI BAO + Lya + CMB-SP4A (14 parameters, cosmology emulated, one A100): 32 starts without a gradient all reach the
minimum (chi2 4054.25) in 22-30 s after a 131 s compilation, where iminuit takes ~8 min per start.
"""

import dataclasses
import logging
import time

import numpy as np
import jax
import jax.numpy as jnp

from .base import Kernel, ProfilerState


def external_from_internal(internal, lower, upper):
    """External parameters from internal ones: Minuit's sin transform with two limits, sqrt transforms with one, identity with none."""
    has_lower, has_upper = jnp.isfinite(lower), jnp.isfinite(upper)
    finite_lower, finite_upper = jnp.where(has_lower, lower, 0.), jnp.where(has_upper, upper, 0.)
    root = jnp.sqrt(internal**2 + 1.)
    return jnp.where(has_lower & has_upper, finite_lower + 0.5 * (finite_upper - finite_lower) * (jnp.sin(internal) + 1.),
                     jnp.where(has_lower, finite_lower - 1. + root, jnp.where(has_upper, finite_upper + 1. - root, internal)))


def internal_from_external(external, lower, upper):
    """Internal parameters from external ones, the inverse of :func:`external_from_internal` (positive branch for one limit)."""
    has_lower, has_upper = jnp.isfinite(lower), jnp.isfinite(upper)
    finite_lower, finite_upper = jnp.where(has_lower, lower, 0.), jnp.where(has_upper, upper, 1.)
    width = jnp.where(has_lower & has_upper, finite_upper - finite_lower, 1.)
    return jnp.where(has_lower & has_upper, jnp.arcsin(jnp.clip(2. * (external - finite_lower) / width - 1., -1., 1.)),
                     jnp.where(has_lower, jnp.sqrt(jnp.maximum((external - finite_lower + 1.)**2 - 1., 0.)),
                               jnp.where(has_upper, jnp.sqrt(jnp.maximum((finite_upper - external + 1.)**2 - 1., 0.)), external)))


def make_positive_definite(matrix, epsilon):
    """Minuit's MnPosDef: the matrix, normalised by its diagonal, gets its diagonal raised until its smallest eigenvalue is 1e-3 of its largest."""
    diagonal = jnp.diag(matrix)
    diagonal = jnp.where(diagonal > epsilon, diagonal, 1.)
    scale = 1. / jnp.sqrt(diagonal)
    normalized = matrix * scale[:, None] * scale[None, :]
    normalized = jnp.where(jnp.eye(matrix.shape[0], dtype=bool), 1., normalized)
    eigenvalues = jnp.linalg.eigvalsh(normalized)
    minimum, maximum = eigenvalues[0], eigenvalues[-1]
    addition = jnp.where(minimum > max(1e-6, epsilon) * maximum, 0., 1e-3 * maximum - minimum)
    normalized = normalized + addition * jnp.eye(matrix.shape[0])
    return normalized / (scale[:, None] * scale[None, :])


def migrad(function, start, lower=None, upper=None, errors=None, gradient=False, errordef=1., tolerance=0.1, precision=4e-16,
           max_iterations=500, max_calls=None, ncycles=2, step_tolerance=0.5, gradient_tolerance=0.1, nlinesearch=6,
           hesse='auto', hesse_ncycles=5, hesse_step_tolerance=0.3, hesse_g2_tolerance=0.05, hesse_batch_size=64, max_restarts=1,
           verbose=False):
    """
    Minimise ``function`` from ``start`` with MIGRAD's algorithm.

    Parameters
    ----------
    function : callable
        Scalar function of a 1D array, traceable by JAX (and vmappable, since the numerical gradient evaluates it on a batch of points).
        Non-finite values are taken as +inf: the line search backs off from them.
    start : array
        Starting point, shape (ndim,).
    lower, upper : array, optional
        Limits; -inf / +inf (the default) for none.
    errors : array, optional
        Initial step sizes, Minuit's parameter errors; default 1.
    gradient : bool or callable, default=False
        False for the numerical gradient, True for JAX's gradient of ``function``, or a function returning the gradient in external parameters.
    errordef : float, default=1.
        Change of ``function`` for one sigma: 1 for a chi2, 0.5 for a negative log-likelihood.
    tolerance : float, default=0.1
        Minuit's tolerance: the iterations stop when edm < 0.002 tolerance errordef.
    precision : float, default=4e-16
        Relative precision of ``function`` (Minuit's machine precision).
    max_iterations : int, default=500
        Maximum number of iterations.
    max_calls : int, optional
        Maximum number of function evaluations; default Minuit's 200 + 100 ndim + 5 ndim^2, times the cost of a numerical gradient.
    ncycles, step_tolerance, gradient_tolerance : int, float, float
        Numerical gradient's cycles and stopping tolerances (Minuit's strategy 0: 2, 0.5, 0.1; strategy 1: 3, 0.3, 0.05).
    nlinesearch : int, default=6
        Maximum number of evaluations per line search.
    hesse : {'auto', 'jax', 'numerical', None}, default='auto'
        HESSE after MIGRAD: 'jax' for jax.hessian of ``function``, 'numerical' for Minuit2's MnHesse without any gradient,
        'auto' for 'jax' with ``gradient=True`` and 'numerical' otherwise, None for no HESSE (the covariance is then MIGRAD's V).
    hesse_ncycles, hesse_step_tolerance, hesse_g2_tolerance : int, float, float
        MnHesse's cycles of its step search and their stopping tolerances (Minuit's strategy 1: 5, 0.3, 0.05). The step of each
        parameter is searched for so that the second difference (f(x + d) + f(x - d) - 2 f(x)) / 2 reaches
        sqrt(2 sqrt(precision)) (|f(x)| + errordef): with the default precision, a change of ~1 for a chi2 of ~5000, well above the
        noise of an emulator; raise ``precision`` for a noisier function.
    hesse_batch_size : int, default=64
        Numerical HESSE's points evaluated at once (jax.lax.map), per start.
    max_restarts : int, default=1
        Number of MIGRAD restarts from HESSE's V, for the starts whose line search failed or whose edm with HESSE's V is above target.
    verbose : bool, default=False
        Print each iteration (the function, the line search's points, the step, the edm) with jax.debug.print: for one start at a time.

    Returns
    -------
    result : dict
        ``x`` (the minimum), ``fval``, ``edm`` (with HESSE's V), ``covariance`` (2 errordef V, HESSE's or MIGRAD's, external parameters), ``ncalls`` (function evaluations),
        ``ngradients`` (gradient evaluations, with ``gradient``), ``niterations``, ``valid`` (converged, with the edm below its target) and ``status``
        (1 converged, 2 too many iterations or calls, 3 no improvement in two line searches in a row, the second after V's restart,
        4 not finite at the start).
    """
    start = jnp.asarray(start, dtype=float)
    ndim = start.shape[-1]
    lower = jnp.full(ndim, -jnp.inf) if lower is None else jnp.asarray(lower, dtype=float)
    upper = jnp.full(ndim, jnp.inf) if upper is None else jnp.asarray(upper, dtype=float)
    errors = jnp.ones(ndim) if errors is None else jnp.asarray(errors, dtype=float)
    bounded = jnp.isfinite(lower) | jnp.isfinite(upper)
    epsilon = precision
    epsilon2 = 2. * precision**0.5
    edm_target = 0.002 * tolerance * errordef
    if hesse == 'auto':
        hesse = 'jax' if gradient is True else 'numerical'
    if max_calls is None:
        max_calls = (200 + 100 * ndim + 5 * ndim**2) * (1 if gradient is not False else 2 * ndim * ncycles)

    def internal_function(internal):
        value = function(external_from_internal(internal, lower, upper))
        return jnp.where(jnp.isfinite(value), value, jnp.inf)

    batch_function = jax.vmap(internal_function)

    if gradient is True:
        value_and_gradient = jax.value_and_grad(internal_function)
    elif callable(gradient):
        def value_and_gradient(internal):
            external = external_from_internal(internal, lower, upper)
            jacobian = jax.jvp(lambda value: external_from_internal(value, lower, upper), (internal,), (jnp.ones_like(internal),))[1]
            return internal_function(internal), gradient(external) * jacobian

    def numerical_gradient(internal, fval, previous_gradient, g2, gstep):
        """Minuit's Numerical2PGradientCalculator, all the parameters at once: (gradient, g2, gstep)."""
        dfmin = 8. * epsilon2 * (jnp.abs(fval) + errordef)
        very_small = 8. * epsilon**2

        def cycle(carry, _):
            current_gradient, g2, gstep, step_before, active = carry
            epsilon_prime = epsilon2 + jnp.abs(current_gradient * epsilon2)
            step = jnp.maximum(jnp.sqrt(dfmin / (jnp.abs(g2) + epsilon_prime)), jnp.abs(0.1 * gstep))
            step = jnp.where(bounded, jnp.minimum(step, 0.5), step)
            step = jnp.minimum(step, 10. * jnp.abs(gstep))
            step = jnp.maximum(step, jnp.maximum(very_small, 8. * jnp.abs(epsilon2 * internal)))
            active = active & (jnp.abs((step - step_before) / step) >= step_tolerance)
            shifts = jnp.diag(step)
            values = batch_function(jnp.concatenate([internal + shifts, internal - shifts], axis=0))
            plus, minus = values[:ndim], values[ndim:]
            both_finite = jnp.isfinite(plus) & jnp.isfinite(minus)
            # one-sided where one of the two points is not finite
            new_gradient = jnp.where(both_finite, 0.5 * (plus - minus) / step,
                                     jnp.where(jnp.isfinite(plus), (plus - fval) / step,
                                               jnp.where(jnp.isfinite(minus), (fval - minus) / step, current_gradient)))
            new_g2 = jnp.where(both_finite, (plus + minus - 2. * fval) / step**2, g2)
            converged = jnp.abs(current_gradient - new_gradient) / (jnp.abs(new_gradient) + dfmin / step) < gradient_tolerance
            current_gradient = jnp.where(active, new_gradient, current_gradient)
            g2 = jnp.where(active, new_g2, g2)
            gstep = jnp.where(active, step, gstep)
            return (current_gradient, g2, gstep, step, active & ~converged), None

        initial = (previous_gradient, g2, gstep, jnp.zeros(ndim), jnp.ones(ndim, dtype=bool))
        (new_gradient, g2, gstep, _, _), _ = jax.lax.scan(cycle, initial, None, length=ncycles)
        return new_gradient, g2, gstep

    calls_per_gradient = 0 if gradient is not False else 2 * ndim * ncycles

    def evaluate_gradient(internal, fval, previous_gradient, g2, gstep):
        if gradient is False:
            return numerical_gradient(internal, fval, previous_gradient, g2, gstep)
        return value_and_gradient(internal)[1], g2, gstep

    def line_search(internal, fval, step, slope):
        """Parabolic line search along ``step`` from ``fval``, ``slope`` = step . gradient < 0: (alpha, fval at alpha, evaluations)."""
        alphas = jnp.full(nlinesearch + 1, jnp.nan).at[0].set(0.).at[1].set(1.)
        values = jnp.full(nlinesearch + 1, jnp.inf).at[0].set(fval).at[1].set(internal_function(internal + step))

        def condition(carry):
            alphas, values, count, done = carry
            return (count < nlinesearch) & ~done

        def body(carry):
            alphas, values, count, done = carry
            evaluated = jnp.isfinite(alphas)
            best = jnp.argmin(jnp.where(evaluated, values, jnp.inf))
            alpha_best, value_best = alphas[best], values[best]
            left_mask = evaluated & (alphas < alpha_best)
            right_mask = evaluated & (alphas > alpha_best)
            left = jnp.argmax(jnp.where(left_mask, alphas, -jnp.inf))
            right = jnp.argmin(jnp.where(right_mask, alphas, jnp.inf))
            has_left, has_right = jnp.any(left_mask), jnp.any(right_mask)
            alpha_left, value_left = alphas[left], values[left]
            alpha_right, value_right = alphas[right], values[right]
            # three points around the best: the vertex of their parabola
            numerator = ((alpha_best - alpha_left)**2 * (value_best - value_right)
                         - (alpha_best - alpha_right)**2 * (value_best - value_left))
            denominator = ((alpha_best - alpha_left) * (value_best - value_right)
                           - (alpha_best - alpha_right) * (value_best - value_left))
            vertex = alpha_best - 0.5 * numerator / denominator
            three_points = has_left & has_right & jnp.isfinite(value_right) & (denominator < 0.)
            vertex = jnp.clip(vertex, alpha_left + 0.05 * (alpha_best - alpha_left), alpha_right - 0.05 * (alpha_right - alpha_best))
            # the start and the slope there, with the nearest point beyond
            curvature = (value_right - fval - slope * alpha_right) / alpha_right**2
            slope_vertex = jnp.where(curvature > 0., -slope / (2. * curvature), 0.5 * alpha_right)
            slope_vertex = jnp.clip(slope_vertex, 0.1 * alpha_right, 0.9 * alpha_right)
            # best at the largest alpha so far: extend
            extended = jnp.minimum(3. * alpha_best, 1000.)
            new_alpha = jnp.where(~has_right, extended,
                                  jnp.where(~has_left, jnp.where(jnp.isfinite(value_right), slope_vertex, 0.2 * alpha_right),
                                            jnp.where(three_points, vertex, 0.5 * (alpha_best + alpha_right))))
            # the vertex at the best point: done
            done = (value_best < fval) & (jnp.abs(new_alpha - alpha_best) < 0.05 * alpha_best)
            alphas = jnp.where(done, alphas, alphas.at[count + 1].set(new_alpha))
            values = jnp.where(done, values, values.at[count + 1].set(internal_function(internal + new_alpha * step)))
            return alphas, values, count + jnp.where(done, 0, 1).astype(count.dtype), done

        alphas, values, count, _ = jax.lax.while_loop(condition, body, (alphas, values, jnp.asarray(1), jnp.asarray(False)))
        best = jnp.argmin(jnp.where(jnp.isfinite(alphas), values, jnp.inf))
        if verbose:
            jax.debug.print('    line search: alphas {alphas}, values {values}', alphas=alphas, values=values)
        return alphas[best], values[best], count

    def dfp_update(matrix, dcovar, delta_internal, delta_gradient):
        """Minuit's DavidonErrorUpdator: (updated V, dcovar)."""
        delta_gamma = delta_internal @ delta_gradient
        matrix_delta_gradient = matrix @ delta_gradient
        gamma_matrix_gamma = delta_gradient @ matrix_delta_gradient
        valid = (delta_gamma > 0.) & (gamma_matrix_gamma > 0.)
        safe_delta_gamma = jnp.where(valid, delta_gamma, 1.)
        safe_gamma_matrix_gamma = jnp.where(valid, gamma_matrix_gamma, 1.)
        update = (jnp.outer(delta_internal, delta_internal) / safe_delta_gamma
                  - jnp.outer(matrix_delta_gradient, matrix_delta_gradient) / safe_gamma_matrix_gamma)
        flnu = delta_internal / safe_delta_gamma - matrix_delta_gradient / safe_gamma_matrix_gamma
        update = update + jnp.where(delta_gamma > gamma_matrix_gamma, safe_gamma_matrix_gamma * jnp.outer(flnu, flnu), 0.)
        new_matrix = matrix + update
        new_dcovar = 0.5 * (dcovar + jnp.sum(jnp.abs(update)) / jnp.sum(jnp.abs(new_matrix)))
        return jnp.where(valid, new_matrix, matrix), jnp.where(valid, new_dcovar, dcovar)

    # The seed: Minuit's InitialGradientCalculator from the errors, then the gradient at the start.
    internal = internal_from_external(start, lower, upper)
    external_plus = jnp.minimum(start + errors, jnp.where(jnp.isfinite(upper), upper, jnp.inf))
    external_minus = jnp.maximum(start - errors, jnp.where(jnp.isfinite(lower), lower, -jnp.inf))
    dirin = 0.5 * (jnp.abs(internal_from_external(external_plus, lower, upper) - internal)
                   + jnp.abs(internal_from_external(external_minus, lower, upper) - internal))
    dirin = jnp.maximum(dirin, epsilon2)
    g2 = 2. * errordef / dirin**2
    gstep = jnp.maximum(8. * epsilon2 * (jnp.abs(internal) + epsilon2), 0.1 * dirin)
    gstep = jnp.where(bounded, jnp.minimum(gstep, 0.5), gstep)
    fval = internal_function(internal)
    if gradient is not False:
        # The second derivatives of the seed from the numerical gradient's differences, as Minuit2 computes them for a user gradient: from
        # the errors alone, V can be orders of magnitude too wide where the chi2 is steep (a start on a soft wall), and the first step
        # lands where it is infinite. (Not jax.hessian: a second Hessian graph next to HESSE's ran out of host memory at compilation.)
        _, numerical_g2, gstep = numerical_gradient(internal, fval, g2 * dirin, g2, gstep)
        g2 = jnp.where(jnp.isfinite(numerical_g2) & (numerical_g2 > 0.), numerical_g2, g2)
    current_gradient, g2, gstep = evaluate_gradient(internal, fval, g2 * dirin, g2, gstep)
    matrix = jnp.diag(jnp.where(jnp.abs(g2) > epsilon2, 1. / jnp.abs(g2), 1.))
    matrix = make_positive_definite(matrix, epsilon)
    edm = 0.5 * current_gradient @ matrix @ current_gradient
    status = jnp.where(jnp.isfinite(fval), 0, 4).astype(jnp.asarray(0).dtype)
    ncalls = jnp.asarray(1 + 2 * ndim * ncycles, dtype=jnp.asarray(0).dtype)
    ngradients = jnp.asarray(0 if gradient is False else 1, dtype=jnp.asarray(0).dtype)
    state = (internal, fval, current_gradient, g2, gstep, matrix, edm, jnp.asarray(1.), ncalls, ngradients, jnp.asarray(0, dtype=jnp.asarray(0).dtype),
             jnp.asarray(False), status)

    def condition(state):
        return state[-1] == 0

    def body(state):
        internal, fval, current_gradient, g2, gstep, matrix, edm, dcovar, ncalls, ngradients, niterations, restarted, status = state
        step = -matrix @ current_gradient
        slope = step @ current_gradient
        # V not positive definite (the step goes uphill): made so
        matrix = jnp.where(slope >= 0., make_positive_definite(matrix, epsilon), matrix)
        step = -matrix @ current_gradient
        slope = step @ current_gradient
        alpha, new_fval, nsearch = line_search(internal, fval, step, slope)
        improved = new_fval < fval
        if verbose:
            jax.debug.print('iteration {iteration}: fval {fval} -> {new_fval} at alpha {alpha}; |gradient| {norm}, slope {slope}, '
                            'step {step}, V diagonal {diagonal}, edm {edm}', iteration=niterations, fval=fval, new_fval=new_fval, alpha=alpha,
                            norm=jnp.linalg.norm(current_gradient), slope=slope, step=step, diagonal=jnp.diag(matrix), edm=edm)
        new_internal = internal + alpha * step
        new_gradient, new_g2, new_gstep = evaluate_gradient(new_internal, new_fval, current_gradient, g2, gstep)
        new_edm = 0.5 * new_gradient @ matrix @ new_gradient
        new_matrix, new_dcovar = dfp_update(matrix, dcovar, new_internal - internal, new_gradient - current_gradient)
        new_edm = jnp.where(new_edm < 0., 0.5 * new_gradient @ new_matrix @ new_gradient, new_edm)
        new_ncalls = ncalls + nsearch + calls_per_gradient
        new_ngradients = ngradients + (0 if gradient is False else 1)
        converged = new_edm * (1. + 3. * new_dcovar) < edm_target
        exhausted = (niterations + 1 >= max_iterations) | (new_ncalls >= max_calls)
        new_status = jnp.where(converged, 1, jnp.where(exhausted, 2, 0)).astype(jnp.asarray(0).dtype)
        new_state = (new_internal, new_fval, new_gradient, new_g2, new_gstep, new_matrix, new_edm * (1. + 3. * new_dcovar), new_dcovar,
                     new_ncalls, new_ngradients, niterations + 1, jnp.asarray(False), new_status)
        # Without an improvement, the point before the line search is kept and V restarts from its diagonal seed, as Minuit restarts
        # from a new HESSE; a second failure in a row stops (status 3).
        seed_matrix = jnp.diag(jnp.where(jnp.abs(g2) > epsilon2, 1. / jnp.abs(g2), 1.))
        old_status = jnp.where(restarted, 3, jnp.where(exhausted, 2, 0)).astype(jnp.asarray(0).dtype)
        old_state = (internal, fval, current_gradient, g2, gstep, seed_matrix, edm, jnp.asarray(1.), new_ncalls, new_ngradients, niterations + 1,
                     jnp.asarray(True), old_status)
        return jax.tree_util.tree_map(lambda new, old: jnp.where(improved, new, old), new_state, old_state)

    def numerical_hessian(internal, fval, g2, gstep):
        """Minuit2's MnHesse, all the parameters at once: (hessian, evaluations).

        Each parameter's step d, from the gradient's step, is searched for so that the sag (f(x + d) + f(x - d) - 2 f(x)) / 2 reaches
        aimsag = sqrt(eps2) (|f(x)| + errordef): d = sqrt(2 aimsag / g2), at most 0.5 with limits, at least dmin, between 0.1 and 10 times
        the previous one, until d changes by less than hesse_step_tolerance or g2 by less than hesse_g2_tolerance (relative); a sag below
        eps2 multiplies d by 10 (at most 0.51 with limits), each such try taking a cycle (4 more cycles are allowed for them). The pair
        (i, j) then adds f(x + d_i e_i + d_j e_j): H_ij = (f_ij + f(x) - f(x + d_i e_i) - f(x + d_j e_j)) / (d_i d_j). A parameter whose
        sag stays below eps2 gets a nan, so that the Hessian is not used.
        """
        aimsag = jnp.sqrt(epsilon2) * (jnp.abs(fval) + errordef)
        dmin = 8. * epsilon2 * (jnp.abs(internal) + epsilon2)
        rows, columns = np.triu_indices(ndim, 1)
        nsearch = hesse_ncycles + 4

        def cycle(carry, _):
            step, g2, step_used, plus_used, active, found = carry
            shifts = jnp.diag(step)
            values = jax.lax.map(internal_function, jnp.concatenate([internal + shifts, internal - shifts], axis=0), batch_size=hesse_batch_size)
            plus, minus = values[:ndim], values[ndim:]
            sag = 0.5 * (plus + minus - 2. * fval)
            curved = active & (sag > epsilon2)
            new_g2 = 2. * sag / step**2
            new_step = jnp.sqrt(2. * aimsag / jnp.abs(new_g2))
            new_step = jnp.where(bounded, jnp.minimum(new_step, 0.5), new_step)
            new_step = jnp.maximum(new_step, dmin)
            converged = (jnp.abs((new_step - step) / new_step) < hesse_step_tolerance) | (jnp.abs((new_g2 - g2) / new_g2) < hesse_g2_tolerance)
            g2 = jnp.where(curved, new_g2, g2)
            step_used = jnp.where(curved, step, step_used)
            plus_used = jnp.where(curved, plus, plus_used)
            found = found | curved
            larger = jnp.where(bounded, jnp.minimum(10. * step, 0.51), 10. * step)
            next_step = jnp.where(curved, jnp.clip(new_step, 0.1 * step, 10. * step), larger)
            active = active & ~(curved & converged)
            step = jnp.where(active, next_step, step)
            return (step, g2, step_used, plus_used, active, found), None

        step = jnp.maximum(jnp.abs(gstep), dmin)
        initial = (step, g2, step, jnp.full(ndim, jnp.inf), jnp.ones(ndim, dtype=bool), jnp.zeros(ndim, dtype=bool))
        (_, g2, step_used, plus_used, _, found), _ = jax.lax.scan(cycle, initial, None, length=nsearch)
        shifts = jnp.diag(step_used)
        corners = jax.lax.map(internal_function, internal + shifts[rows] + shifts[columns], batch_size=hesse_batch_size)
        off_diagonal = (corners + fval - plus_used[rows] - plus_used[columns]) / (step_used[rows] * step_used[columns])
        hessian = jnp.diag(jnp.where(found, g2, jnp.nan)).at[rows, columns].set(off_diagonal).at[columns, rows].set(off_diagonal)
        return hessian, 2 * ndim * nsearch + rows.size

    # The stages, each MIGRAD's iterations then HESSE, in one scan so that the function is traced once for the iterations and once for
    # HESSE. HESSE at every start's end point gives V and the edm; the next stage restarts MIGRAD from there (dcovar = 0, as Minuit after
    # HESSE) for the starts whose line search failed or whose edm with HESSE's V is above target, the others carried unchanged (their
    # iterations end at once); after the last stage's HESSE, its V gives the covariance.
    nstages = 1 if hesse is None else max_restarts + 1

    def stage(state, stage_index):
        state = jax.lax.while_loop(condition, body, state)
        if hesse is None:
            return state, None
        internal, fval, current_gradient, g2, gstep, matrix, edm, dcovar, ncalls, ngradients, niterations, restarted, status = state
        if hesse == 'jax':
            hessian = jax.hessian(internal_function)(internal)
            hessian = 0.5 * (hessian + hessian.T)
        else:
            hessian, nhessian = numerical_hessian(internal, fval, g2, gstep)
            ncalls = ncalls + nhessian
        finite = jnp.all(jnp.isfinite(hessian))
        hesse_matrix = jnp.linalg.inv(make_positive_definite(jnp.where(finite, hessian, jnp.eye(ndim)), epsilon))
        usable = finite & (status != 4)
        matrix = jnp.where(usable, hesse_matrix, matrix)
        edm = jnp.where(usable, 0.5 * current_gradient @ hesse_matrix @ current_gradient, edm)
        restart = usable & (stage_index < nstages - 1) & ((status == 3) | ((status == 1) & (edm >= edm_target)))
        status = jnp.where(restart, 0, status).astype(status.dtype)
        dcovar = jnp.where(restart, 0., dcovar)
        restarted = jnp.where(restart, False, restarted)
        return (internal, fval, current_gradient, g2, gstep, matrix, edm, dcovar, ncalls, ngradients, niterations, restarted, status), None

    state, _ = jax.lax.scan(stage, state, jnp.arange(nstages))

    internal, fval, current_gradient, g2, gstep, matrix, edm, dcovar, ncalls, ngradients, niterations, _, status = state
    external = external_from_internal(internal, lower, upper)
    jacobian = jax.jvp(lambda value: external_from_internal(value, lower, upper), (internal,), (jnp.ones_like(internal),))[1]
    covariance = 2. * errordef * matrix * jacobian[:, None] * jacobian[None, :]
    return dict(x=external, fval=fval, edm=edm, covariance=covariance, ncalls=ncalls, ngradients=ngradients, niterations=niterations,
                valid=(edm < edm_target) & (status == 1), status=status)


class JaxMigrad(Kernel):
    """Optimisation kernel running :func:`migrad`, Minuit's MIGRAD + HESSE in JAX, on many starts at once.

    It is vectorized: :class:`Profiler` hands it every optimisation of a step at once (:meth:`run_batch`): the starts of
    :meth:`Profiler.maximize`, and the scan points of :meth:`Profiler.profile`, :meth:`Profiler.grid`, :meth:`Profiler.interval` and
    :meth:`Profiler.contour`. They run as ``jax.jit(jax.vmap(migrad))``, in batches of at most ``batch_size`` starts, the smaller ones
    padded to a power of 2, so that the number of compilations stays small. Use it with a likelihood that traces in JAX.

    Parameters
    ----------
    gradient : bool, default=False
        If ``True``, MIGRAD uses the JAX gradient of the chi2; otherwise Minuit's numerical gradient (for likelihoods that are not
        differentiable, or whose gradient is not trusted).
    hesse : {'auto', 'jax', 'numerical', None}, default='auto'
        The covariance at the minimum: 'jax' for the JAX Hessian, 'numerical' for central finite differences without any gradient,
        'auto' for 'jax' with ``gradient=True`` and 'numerical' otherwise, None for MIGRAD's V (no HESSE).
    precision : float, default=4e-16
        Relative precision of the chi2 (Minuit's machine precision): raise it to the noise of an emulated likelihood.
    tolerance : float, default=0.1
        Minuit's tolerance: the iterations stop when edm < 0.002 tolerance.
    batch_size : int, default=64
        Maximum number of starts run at once; more are run in several batches.
    **kwargs
        Other options of :func:`migrad` (``max_calls``, ``ncycles``, ``hesse_ncycles``, ``max_restarts``, ``verbose``...).
    """

    logger = logging.getLogger('JaxMigrad')

    #: :class:`Profiler` hands all the optimisations of a step to :meth:`run_batch`.
    vectorized = True
    #: The gradient, when used, is taken inside :func:`migrad`: the profiler need not compile its own.
    with_gradient = False

    def __init__(self, gradient=False, hesse='auto', precision=4e-16, tolerance=0.1, batch_size=64, **kwargs):
        if hesse not in ('auto', 'jax', 'numerical', None):
            raise ValueError(f"hesse must be 'auto', 'jax', 'numerical' or None, not {hesse!r}")
        self.gradient = bool(gradient)
        self.hesse = hesse
        self.batch_size = int(batch_size)
        self.options = dict(precision=precision, tolerance=tolerance, **kwargs)
        # compiled batches, by chi2, HESSE and maximum number of iterations
        self._compiled = {}

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_compiled'] = {}
        return state

    def run(self, state: ProfilerState, chi2, grad=None, **kwargs) -> ProfilerState:
        """Run one optimisation, as :meth:`run_batch` with one state."""
        return self.run_batch([state], chi2, **kwargs)[0]

    def run_batch(self, states, chi2, args=(), grad=None, max_iterations=500, **kwargs):
        """Run the optimisations of all *states* at once.

        Parameters
        ----------
        states : list of ProfilerState
            One per optimisation, each with its own ``start``, ``bounds`` and ``proposals`` (MIGRAD's initial errors), in rescaled space;
            ``fast`` (no HESSE) is taken from the first. A start on a bound is moved inside by 1e-6 of the bounds' width (MIGRAD's sin
            transform has no gradient there).
        chi2 : callable
            ``chi2(x_rescaled, *arguments) -> scalar``, traceable by JAX. Reused across calls, it is compiled once per batch shape.
        args : tuple of arrays, default=()
            Further arguments of *chi2*, one row per state (e.g. the values of the parameters held fixed by a profile).
        max_iterations : int, default=500
            Maximum number of MIGRAD iterations, per stage.

        Returns
        -------
        states : list of ProfilerState
            The input states, ``best`` and ``logpdf`` filled in (and ``cov`` without ``fast``), ``best`` left ``None`` where the chi2 is
            not finite at the start.
        """
        nstates = len(states)
        lower = np.array([[bound[0] for bound in state.bounds] for state in states], dtype='f8')
        upper = np.array([[bound[1] for bound in state.bounds] for state in states], dtype='f8')
        finite = np.isfinite(lower) & np.isfinite(upper)
        margin = np.where(finite, 1e-6 * (np.where(finite, upper, 1.) - np.where(finite, lower, 0.)), 0.)
        starts = np.clip(np.array([state.start for state in states], dtype='f8'), lower + margin, upper - margin)
        errors = np.array([[proposal if np.isfinite(proposal) and proposal > 0. else 1. for proposal in state.proposals] for state in states], dtype='f8')
        args = tuple(np.asarray(argument) for argument in args)
        hesse = None if states[0].fast else self.hesse
        key = (chi2, hesse, max_iterations)
        if key not in self._compiled:
            options = dict(gradient=self.gradient, hesse=hesse, max_iterations=max_iterations, **self.options)
            self._compiled[key] = jax.jit(jax.vmap(lambda start, lower, upper, errors, *arguments: migrad(lambda x: chi2(x, *arguments), start, lower=lower,
                                                                                                         upper=upper, errors=errors, **options)))
        # batches of batch_size, a smaller one padded to a power of 2 (repeating its first row): few distinct shapes, so few compilations
        batch_size = min(self.batch_size, 2**int(np.ceil(np.log2(max(nstates, 1)))))
        inputs = (starts, lower, upper, errors) + args
        time_start = time.time()
        results = []
        for batch_start in range(0, nstates, batch_size):
            batch = [array[batch_start:batch_start + batch_size] for array in inputs]
            npad = batch_size - len(batch[0])
            batch = [np.concatenate([array, np.repeat(array[:1], npad, axis=0)], axis=0) for array in batch]
            result = jax.tree_util.tree_map(np.asarray, jax.block_until_ready(self._compiled[key](*batch)))
            results.append(jax.tree_util.tree_map(lambda value: value[:batch_size - npad], result))
        result = jax.tree_util.tree_map(lambda *values: np.concatenate(values, axis=0), *results)
        status = result['status']
        self.logger.info(f'{nstates} optimisations in {time.time() - time_start:.1f} s (compilation included, the first time), '
                         f'batches of {batch_size}; minimum chi2 {np.min(result["fval"]):.3f}; '
                         f'{int(np.sum(status == 1))} converged, {int(np.sum(status == 2))} exhausted, {int(np.sum(status == 3))} with failed '
                         f'line searches, {int(np.sum(status == 4))} not finite at the start; {int(result["valid"].sum())} valid')
        output = []
        for index, state in enumerate(states):
            state = dataclasses.replace(state, start=starts[index])
            if status[index] != 4:
                state.best = result['x'][index]
                state.logpdf = np.array(-0.5 * result['fval'][index])
                if hesse is not None:
                    state.cov = result['covariance'][index]
            output.append(state)
        return output
