"""Derivatives of a graph (:func:`differentiate`, :func:`jacfwd`, :func:`hessian`), automatic or by finite differences, and the finite
differences of the calculators evaluated outside JAX."""

import math
from typing import NamedTuple

import numpy as np
import jax
import jax.numpy as jnp
from cosmoprimo.emulators.tools.utils import fd_stencil as _fd_stencil, chebyshev_lobatto_nodes, interpolation_weights, TRANSFORMS as _FD_TRANSFORMS

from .parameter import Variable
from .context import version as settings_version
from .graph import CompiledGraph, build


def _fd_parse_eps(eps):
    """Return the steps ``(eps_below, eps_above, eps_avg)`` of a finite-difference step value.

    Parameters
    ----------
    eps : float, tuple or None
        A scalar step applies to both sides, and a 2-tuple ``(eps_below, eps_above)`` gives asymmetric steps
        (``ParameterFiniteDifference.eps``). The legacy 3-tuple ``(center, eps_below, eps_above)`` is read as the 2-tuple, its first element
        (the expansion anchor, now ``param.fd.center``) being ignored. ``None`` or a non-finite scalar means 1e-5.

    Returns
    -------
    eps_below, eps_above, eps_avg : float
    """
    if eps is None or (np.ndim(eps) == 0 and not np.isfinite(eps)):
        eps = 1e-5
    if isinstance(eps, (tuple, list)):
        eps_below, eps_above = (float(step) for step in eps[-2:])
    else:
        eps_below = eps_above = float(eps)
    return eps_below, eps_above, (eps_below + eps_above) * 0.5


def _fd_direct_wrap(fn, name, offsets, coeffs, eps, k, prior_limits=None, transform=None, nodes=None):
    """Return the function giving the k-th derivative of *fn* with respect to the parameter *name*, by one finite-difference stencil.

    The function takes the dictionary of parameter values, as *fn* does, and its output has the structure of *fn*'s. For an array parameter
    of shape S, each leaf gains the trailing axes S, which hold the diagonal elements for k > 1 (the cross-element terms are not computed).

    Parameters
    ----------
    fn : callable
        Function of the dictionary of parameter values, returning any pytree.
    name : str
        The parameter to differentiate with respect to.
    offsets, coeffs : array
        The offsets (in steps) and the coefficients of the centered order-k stencil.
    eps : float or tuple
        The step, a scalar or ``(eps_below, eps_above)`` (see :func:`_fd_parse_eps`).
    k : int
        The derivative order.
    prior_limits : tuple, default=None
        Hard prior limits ``(low, high)``. The stencil nodes are then shifted inside them, while the derivative is still taken at the
        requested point. With symmetric steps and no transform, the centered stencil is used wherever it fits within the limits.
    transform : str, default=None
        The name of an expansion-variable transform of ``_FD_TRANSFORMS``. The stencil is then uniform in the transformed variable u (steps
        and limits in u units), *fn* is evaluated at the back-transformed values, and the derivative is d^k/du^k.
    nodes : array, default=None
        Collocation nodes, in transformed units. If given, the derivative at the point is taken from all nodes through polynomial-interpolation
        weights, and *offsets*, *coeffs*, *eps* and *prior_limits* are not used.

    Returns
    -------
    wrapped : callable
        The derivative, a function of the dictionary of parameter values.
    """
    def stencil_sum(param_values, center, node_values, weights, divisor=None):
        """Return ``sum_j weights_j fn(param_values with name at node j) / divisor``, over any pytree *fn* returns.

        Every finite-difference stencil of this module is such a sum. Fixed collocation nodes come with interpolation weights and no divisor,
        a uniform grid with the centered coefficients, and a grid shifted inside the prior limits with weights solved at the point.

        Parameters
        ----------
        param_values : dict
            The parameter values; that of *name* is replaced by each node in turn.
        center : array
            The parameter's current value; its ``ndim`` selects the scalar or the array stencil.
        node_values : sequence
            The value *name* takes at each node. For a scalar *center* each is a scalar. For an array *center* each broadcasts to
            ``(center.size,)`` and gives the value an element takes when it is the one stepped, every other element keeping its *center* value.
        weights : array
            The weights, of shape ``(nnodes,)`` for a scalar *center* and ``(center.size, nnodes)`` for an array one, so that each element may
            carry its own weights.
        divisor : float, default=None
            Divided out at the end, unless ``None``.

        Returns
        -------
        derivative : pytree
            The sum, with the structure of *fn*'s output; for an array *center*, each leaf gains the trailing axes ``center.shape``.
        """
        nnodes = len(node_values)

        if center.ndim == 0:
            accumulated = None
            for node_idx in range(nnodes):
                weight = weights[node_idx]
                contribution = jax.tree_util.tree_map(lambda leaf, weight=weight: weight * leaf, fn({**param_values, name: node_values[node_idx]}))
                if accumulated is None:
                    accumulated = contribution
                else:
                    accumulated = jax.tree_util.tree_map(lambda total, leaf: total + leaf, accumulated, contribution)
            if divisor is None:
                return accumulated
            return jax.tree_util.tree_map(lambda leaf: leaf / divisor, accumulated)

        # An array parameter takes one vmapped pass per node over the one-hot basis directions, so the Python loop runs over the stencil only.
        flat_size = center.size
        center_flat = center.reshape(-1)
        basis = jnp.eye(flat_size)
        accumulated = None
        for node_idx in range(nnodes):
            nodes_flat = jnp.broadcast_to(node_values[node_idx], (flat_size,))

            def eval_along(one_hot, nodes_flat=nodes_flat):
                stepped = center_flat * (1. - one_hot) + nodes_flat * one_hot
                return fn({**param_values, name: stepped.reshape(center.shape)})

            # Each leaf of the values has shape (flat_size, *leaf_shape).
            values = jax.vmap(eval_along)(basis)
            weight_column = weights[:, node_idx]
            scaled = jax.tree_util.tree_map(lambda leaf, weight_column=weight_column: leaf * weight_column.reshape((flat_size,) + (1,) * (leaf.ndim - 1)),
                                            values)
            if accumulated is None:
                accumulated = scaled
            else:
                accumulated = jax.tree_util.tree_map(lambda total, leaf: total + leaf, accumulated, scaled)

        if divisor is not None:
            accumulated = jax.tree_util.tree_map(lambda leaf: leaf / divisor, accumulated)

        # Each leaf comes out of the vmap as (flat_size, *leaf_shape), and its leading batch axis moves to trailing axes of the parameter's shape.
        def move_batch_to_param_axes(leaf):
            nleaf_axes = leaf.ndim - 1
            if nleaf_axes == 0:
                return leaf.reshape(center.shape)
            moved = jnp.transpose(leaf, tuple(range(1, nleaf_axes + 1)) + (0,))   # (*leaf_shape, flat_size)
            return moved.reshape(moved.shape[:-1] + center.shape)

        return jax.tree_util.tree_map(move_batch_to_param_axes, accumulated)

    forward = inverse = None
    if transform is not None:
        forward, inverse = _FD_TRANSFORMS[transform]

    if nodes is not None:
        # The nodes are fixed in transformed units, spanning the parameter's fd.limits. The k-th derivative at the point is taken from the full
        # node set through polynomial-interpolation weights, so the order-n Taylor expansion built from these calls is the degree-n interpolant
        # through the nodes.
        node_positions = np.asarray(nodes, dtype='f8')
        nnodes = len(node_positions)
        if k >= nnodes:
            raise ValueError(f'collocation for {name}: derivative order {k} needs more than {nnodes} nodes')
        node_values = list(node_positions if inverse is None else inverse(node_positions))

        def wrapped(param_values):
            center = jnp.asarray(param_values[name])
            transformed_center = center if forward is None else forward(center)
            # Every element shares the same fixed nodes, and has its own weights.
            weights = interpolation_weights(node_positions, transformed_center if center.ndim == 0 else transformed_center.reshape(-1), k)
            return stencil_sum(param_values, center, node_values, weights)

        return wrapped

    eps_below, eps_above, eps_avg = _fd_parse_eps(eps)
    divisor = eps_avg ** k

    # The finite prior limits are Python floats (None where unbounded), in transformed units with a transform, whose forward map increases.
    prior_low = prior_high = None
    if prior_limits is not None:
        low, high = prior_limits
        if np.isfinite(low):
            prior_low = float(low) if forward is None else float(forward(low))
        if np.isfinite(high):
            prior_high = float(high) if forward is None else float(forward(high))

    def centred(param_values, center):
        # With symmetric steps, no transform and the stencil within the limits, the uniform centered weights apply as they are, and the
        # zero-weight nodes stay skipped.
        base = center if center.ndim == 0 else center.reshape(-1)
        node_values = [base + offset * eps_avg for offset in offsets]
        weights = jnp.asarray(coeffs)
        if center.ndim:
            weights = jnp.broadcast_to(weights, (center.size, len(coeffs)))
        return stencil_sum(param_values, center, node_values, weights, divisor)

    if prior_low is None and prior_high is None and eps_below == eps_above and transform is None:
        return lambda param_values: centred(param_values, jnp.asarray(param_values[name]))

    # The node grid is shifted inside the prior limits or the steps are asymmetric, so every node of the full contiguous stencil is needed
    # (those of vanishing centered weight included), and the weights are solved at the point from the Vandermonde system in the scaled node
    # positions.
    half_width = int(np.max(offsets))
    full_offsets = np.arange(-half_width, half_width + 1)
    nnodes = len(full_offsets)
    # This is the signed distance of each node from the (possibly shifted) stencil base.
    signed_steps = np.array([offset * (eps_below if offset < 0 else eps_above) for offset in full_offsets])
    rhs = np.zeros(nnodes)
    rhs[k] = math.factorial(k)

    base_low = -np.inf if prior_low is None else prior_low + half_width * eps_below
    base_high = np.inf if prior_high is None else prior_high - half_width * eps_above
    if base_low > base_high:
        raise ValueError(f'cannot fit the order-{k:d} stencil for {name} (steps {eps_below}, {eps_above}) within prior limits {prior_limits}; '
                         'decrease fd_eps or widen the prior')

    def wrapped(param_values):
        center = jnp.asarray(param_values[name])
        # The stencil geometry (base shift, node positions, weights) lives in the expansion variable u; only the evaluations of fn map back.
        transformed_center = center if forward is None else forward(center)
        # The stencil base shifts inward so that every node stays within the prior limits.
        transformed_base = jnp.clip(transformed_center, base_low, base_high)
        if center.ndim:
            transformed_center, transformed_base = transformed_center.reshape(-1), transformed_base.reshape(-1)

        def shifted():
            # Each element's own value sets its shift, and so its weights w, such that f^(k)(center) = sum_j w_j f(node_j) / divisor. They
            # solve the Vandermonde system sum_j w_j u_j^r = r! delta_{r k}, where u_j = (node_j - center) / eps_avg are the scaled node
            # positions, of shape (*batch, nnodes).
            scaled_positions = (transformed_base - transformed_center)[..., None] / eps_avg + jnp.asarray(signed_steps) / eps_avg
            rows = [jnp.ones_like(scaled_positions)]
            for _ in range(nnodes - 1):
                rows.append(rows[-1] * scaled_positions)
            matrix = jnp.stack(rows, axis=-2)  # (*batch, nrows, nnodes)
            rhs_batched = jnp.broadcast_to(rhs, matrix.shape[:-1])
            weights = jnp.linalg.solve(matrix, rhs_batched[..., None])[..., 0]
            node_values = [transformed_base + step if inverse is None else inverse(transformed_base + step) for step in signed_steps]
            return stencil_sum(param_values, center, node_values, weights, divisor)

        if eps_below != eps_above or transform is not None:
            return shifted()
        # With symmetric steps and the limits only, the centered stencil (without its zero-weight nodes, one call fewer) applies wherever it
        # fits within them, chosen at run time under a trace.
        inside = jnp.all(transformed_base == transformed_center)
        if isinstance(inside, jax.core.Tracer):
            return jax.lax.cond(inside, lambda: centred(param_values, center), shifted)
        return centred(param_values, center) if inside else shifted()

    return wrapped


class FDSpec(NamedTuple):
    """Everything :func:`_fd_direct_wrap` needs to build one parameter's stencil.

    It is either a collocation spec (*nodes* set, *offsets*, *coeffs* and *eps* ``None``) or a finite-difference one (the reverse), and
    *transform* applies to both.

    Attributes
    ----------
    offsets, coeffs : array or None
        The offsets (in steps) and the coefficients of the centered stencil.
    eps : float, tuple or None
        The step (see :func:`_fd_parse_eps`).
    prior_limits : tuple or None
        The prior limits the stencil nodes stay within.
    transform : str or None
        The name of the expansion-variable transform.
    nodes : array or None
        The collocation nodes, in transformed units.
    """
    offsets: object
    coeffs: object
    eps: object
    prior_limits: object
    transform: object
    nodes: object


def differentiate(graph, order, params=None, fd=None, fd_acc=None, fd_eps=None, fd_transform=False, jit=False):
    """Return a function computing derivatives of *graph*.

    Analogous to ``jax.jacfwd`` / ``jax.hessian`` on a dict input, ``differentiate(graph, order)`` returns a function, which evaluates the
    derivatives at the parameter values it is called with. The form of *order* selects what is computed.

    - A ``dict[str | Variable, int]`` gives a **single mixed partial**, e.g. ``{'omega_m': 2, 'sigma8': 1}`` for d³/(dω_m² dσ₈).
    - An ``int`` (1 or 2), with the *params* argument selecting the parameters, gives **all** partial derivatives of that total order in one
      call. ``order=1`` returns ``{name: d/dname}`` (like ``jax.jacfwd`` on a dict input), and ``order=2`` returns the Hessian as a nested
      dict ``{name1: {name2: d²/dname1 dname2}}`` (like ``jax.hessian`` on a dict input), with symmetric entries computed once. See also the
      :func:`jacfwd` and :func:`hessian` shorthands.
    - A sequence of dicts gives a **batch of mixed partials** sharing setup and evaluations, and the returned function yields a tuple aligned
      with *order*.

    The parameters that feed only JAX calculators are differentiated automatically (forward mode), and those that feed a calculator evaluated
    outside JAX (``_is_external=True``), or without forward-mode derivatives (``_has_forward_mode=False``), by finite differences.

    Parameters
    ----------
    graph : CompiledGraph or Calculator
        A calculator is built on the spot.
    order : dict[str | Variable, int], int, or sequence of dict
        The derivatives to compute, as described above.
    params : sequence of str or Variable, optional
        Only with an ``int`` *order*, the parameters to differentiate with respect to. Defaults to all varied, non-derived parameters of
        *graph*.
    fd : dict, optional
        ``dict(eps=..., acc=...)``, spelled as for ``Parameter(fd=...)``. The flat ``fd_acc`` / ``fd_eps`` below are the older spelling and win
        where both are given; per-parameter values go through those, e.g. ``fd_eps={'omega_m': 1e-4}``.
    fd_acc : int or dict[str | Variable, int], optional
        FD accuracy order; overrides ``param.fd.acc`` for each FD parameter in *order*. A scalar value applies to all FD parameters, and a
        dict gives per-parameter control. Falls back to ``param.fd.acc`` (default 2) when absent. A parameter given in a dict is
        differentiated by finite differences even if it feeds only JAX calculators.
    fd_eps : float or dict[str | Variable, float], optional
        FD step size; overrides ``param.fd.eps`` for each FD parameter in *order*. A scalar value applies to all FD parameters, and a dict
        gives per-parameter control. Falls back to ``param.fd.eps`` (then ``param.ref.std()``, then ``1e-5``) when absent. A parameter given in
        a dict is differentiated by finite differences even if it feeds only JAX calculators.
    fd_transform : bool, default=False
        If ``True``, differentiate with respect to the transformed variable of each FD parameter (``param.fd.transform``), with ``fd.eps`` and
        ``fd.center`` in transformed units; else with respect to the parameter itself.
    jit : bool, default=False
        If ``True``, evaluate the graph through its jit-compiled function.

    Returns
    -------
    callable
        ``(params: dict = None, return_derived: bool = False, **kwargs) -> derivatives``

        The derivative structure depends on the *order* form: a jax array (dict form), a (nested) dict keyed by parameter name (int form), or
        a tuple (sequence form). When ``return_derived=True`` a tuple ``(d_return_val, d_derived)`` is returned instead, where each part
        carries that same structure (``d_derived`` is keyed by derived parameter name, e.g. ``d_derived[dname][name1][name2]`` for the
        Hessian form).

        *params* defaults to stored parameter values, and *kwargs* are merged as overrides. The returned function is compatible with
        ``jax.jit``. For graphs with only JAX parameters it can also be passed to ``jax.vmap``.

    Notes
    -----
    For an array-valued parameter of shape ``S``, each derivative level appends trailing axes. The Hessian entry ``[name1][name2]`` has
    trailing axes ``S_name1 + S_name2``, including the full cross-element block for ``[name][name]`` (matching ``jax.hessian``). The legacy
    dict form ``{'x': 2}`` instead computes element-wise (diagonal) derivatives only.

    Examples
    --------
    Compute a first derivative, then call it at the default parameters::

        grad_omega = differentiate(graph, {'omega_m': 1})
        gradient = grad_omega()

    Override the step and the accuracy::

        second = differentiate(graph, {'omega_m': 2}, fd_acc=4, fd_eps=1e-4)
        value = second({'omega_m': 0.3})

    Take a mixed partial with respect to a JAX and an FD parameter::

        cross = differentiate(graph, {'a': 1, 'x': 1})   # 'a' JAX, 'x' FD
        value = cross()

    Compute the gradient and the Hessian over several parameters in one call::

        jacobian = differentiate(graph, 1, params=['omega_m', 'sigma8'])
        jacobian()['omega_m']                       # d/dω_m

        second_derivatives = differentiate(graph, 2, params=['omega_m', 'sigma8'])
        second_derivatives()['omega_m']['sigma8']   # d²/(dω_m dσ₈)

    Compute a batch of mixed partials sharing setup::

        batch = differentiate(graph, [{'a': 1}, {'a': 1, 'b': 1}, {'b': 2}])
        d_a, d_ab, d_bb = batch(values)

    Differentiate the return value and the derived parameters together::

        derivative = differentiate(graph, {'omega_m': 1})
        d_value, d_derived = derivative(return_derived=True)
    """
    # `jacfwd` and `hessian` both route through here. Building is not free (it sets up and traces every node), so an already-built graph is
    # taken as it is.
    graph = graph if isinstance(graph, CompiledGraph) else build(graph)
    # `fd=dict(eps=..., acc=...)` is spelled as `Parameter(fd=...)`; the flat `fd_acc=` / `fd_eps=` arguments still work and win where both
    # are given.
    fd_fields = dict(fd or {})
    if fd_acc is None:
        fd_acc = fd_fields.pop('acc', None)
    if fd_eps is None:
        fd_eps = fd_fields.pop('eps', None)
    if fd_fields:
        raise ValueError(f'unknown fd field(s) {sorted(fd_fields)}; expected eps, acc')

    def per_param(value, names):
        """Return a scalar-or-dict override as a ``{name: value}`` dict, a scalar *value* applying to all *names*."""
        if value is None:
            return {}
        if isinstance(value, dict):
            return {(key.name if isinstance(key, Variable) else str(key)): item for key, item in value.items()}
        return dict.fromkeys(names, value)

    # Normalise the form of order.
    if isinstance(order, dict):
        form = 'single'
        order_dicts = [{(key.name if isinstance(key, Variable) else str(key)): int(k) for key, k in order.items()}]
        names = list(order_dicts[0])
    elif isinstance(order, (int, np.integer)):
        form = 'tree'
        total_order = int(order)
        if total_order not in (1, 2):
            raise ValueError(f'int order must be 1 (jacobian) or 2 (hessian), got {total_order}; '
                             'pass explicit multi-index dicts for higher orders')
        if params is None:
            names = [param.name for param in graph.params if getattr(param, 'varied', True) and not param.derived]
        else:
            names = [key.name if isinstance(key, Variable) else str(key) for key in params]
        if not names:
            raise ValueError('No varied parameter to differentiate with respect to; pass params=[...] explicitly')
        if len(set(names)) != len(names):
            raise ValueError(f'Duplicate parameter(s) in params: {names}')
        order_dicts = None
    elif isinstance(order, (list, tuple)):
        form = 'sequence'
        order_dicts = [{(key.name if isinstance(key, Variable) else str(key)): int(k) for key, k in order_dict.items()} for order_dict in order]
        names = sorted({name for order_dict in order_dicts for name in order_dict})
    else:
        raise TypeError(f'order must be a dict, an int, or a sequence of dicts, got {type(order)}')

    if params is not None and form != 'tree':
        raise ValueError('params is only accepted together with an int order')

    # This is the maximum requested derivative order per parameter, which sets the number of collocation nodes.
    if order_dicts is not None:
        max_fd_order = {}
        for order_dict in order_dicts:
            for order_name, order_k in order_dict.items():
                max_fd_order[order_name] = max(max_fd_order.get(order_name, 0), order_k)
    else:
        max_fd_order = dict.fromkeys(names, total_order)

    known = set(graph._fd_names) | set(graph._jax_names)
    unknown = set(names) - known
    if unknown:
        raise ValueError(f'Unknown parameter(s): {sorted(unknown)}')

    # The graph classifies a parameter as FD only when it reaches a non-traceable node. A caller may still need FD for a traceable one, as a
    # jax-traceable graph can be undifferentiable in *forward* mode: a custom_vjp (e.g. the ACE cosmology network) defines a reverse rule
    # only, and jacfwd through it raises. The parameters feeding a calculator that says so (`_has_forward_mode = False`, e.g. a cosmology of
    # engine 'ebax') are in the FD set, and an explicit fd_acc / fd_eps moves another one there. FD is always valid for a traceable
    # parameter, only slower, so this can never make a correct call wrong.
    forced_fd = set(graph._reverse_names)
    for override in (fd_acc, fd_eps):
        if isinstance(override, dict):
            forced_fd |= {name if isinstance(name, str) else getattr(name, 'name', None) for name in override}
    fd_names_sel = [name for name in names if name in graph._fd_names or name in forced_fd]
    jax_names_sel = [name for name in names if name in graph._jax_names and name not in forced_fd]

    # These are the fd_acc / fd_eps overrides of the FD parameters.
    acc_overrides = per_param(fd_acc, fd_names_sel)
    eps_overrides = per_param(fd_eps, fd_names_sel)

    def stencil_spec(name, k):
        """Return the :class:`FDSpec` of the order-*k* stencil of the FD parameter *name*."""
        param = graph.params[name]
        param_fd = param.fd
        # fd_transform=True honours param.fd.transform (derivatives with respect to the transformed variable, fd.eps and fd.center in
        # transformed units); the default False keeps derivatives in parameter space.
        transform = param_fd.transform if fd_transform else None
        if param_fd.limits is not None:
            # The order-n Chebyshev collocation takes n + 1 Chebyshev-Lobatto nodes spanning fd.limits (in parameter units, mapped through the
            # transform), and every derivative from the full node set, so the order-n Taylor expansion is the degree-n Chebyshev interpolant
            # over the range.
            low, high = param_fd.limits
            if transform is not None:
                forward = _FD_TRANSFORMS[transform][0]
                low, high = float(forward(low)), float(forward(high))
            nnodes = max(max_fd_order.get(name, k), k) + 1
            nodes = chebyshev_lobatto_nodes(nnodes, limits=(low, high))
            return FDSpec(None, None, None, None, transform, nodes)
        eps = eps_overrides.get(name, param_fd.eps)
        if eps is None and getattr(param, 'ref', None) is not None:
            eps = param.ref.std()
        if eps is None or (np.ndim(eps) == 0 and not np.isfinite(eps)):
            eps = 1e-5
        acc = acc_overrides.get(name, param_fd.acc)
        offsets, coeffs = _fd_stencil(k, acc)
        prior_limits = param.prior.limits if param.prior is not None else None
        return FDSpec(offsets, coeffs, eps, prior_limits, transform, None)

    def stencil(fn, name, spec, k):
        """Return the order-*k* finite-difference derivative of *fn* with respect to *name*, by the stencil *spec* (:class:`FDSpec`)."""
        return _fd_direct_wrap(fn, name, spec.offsets, spec.coeffs, spec.eps, k, prior_limits=spec.prior_limits, transform=spec.transform,
                               nodes=spec.nodes)

    # The one-element box derived_requested is shared by evaluate and the returned function. evaluate reads it at trace time, so that with
    # return_derived=False (the common case) the derivative chain differentiates the value only, not the derived parameters. jax.jacfwd traces
    # again at every call, so changing the flag between calls is safe.
    derived_requested = [False]
    call_fn = graph._call_fn
    if jit:
        # The graph's function is jitted once per active settings (:func:`~desilike.context.version`), cached on the graph: priors and
        # constraint settings are read when the graph is traced, so a call under a new :func:`~desilike.context.override` retraces, and one
        # after it has exited finds what was traced before.
        current = settings_version()
        jitted = graph.__dict__.setdefault('_jit_call_fn_cache', {})
        if current not in jitted:
            if len(jitted) >= 8:   # the settings of exited overrides are not active again
                del jitted[next(iter(jitted))]
            jitted[current] = jax.jit(graph._call_fn)
        call_fn = jitted[current]

    def evaluate(param_values):
        fd_values = tuple(jnp.asarray(param_values[name]) for name in graph._fd_names)
        jax_values = tuple(jnp.asarray(param_values[name]) for name in graph._jax_names)
        value, derived, _ = call_fn(fd_values, jax_values)
        if derived_requested[0]:
            return value, derived
        return value

    # The strategy split decides here, not the graph's own classification. A parameter the caller forced to FD must nest an FD stencil too,
    # otherwise this path silently rebuilds the jacfwd chain the override exists to avoid.
    fd_set, jax_set = set(fd_names_sel), set(jax_names_sel)

    if form in ('single', 'sequence'):
        signatures = [tuple(order_dict.items()) for order_dict in order_dicts]
        chains = {}
        for signature, order_dict in zip(signatures, order_dicts):
            if signature in chains:
                continue
            # One mixed partial nests the JAX jacfwd passes inside and the direct FD stencils outside. The JAX derivative is the cheaper inner
            # function, and the nesting order does not change the result, as the partial derivatives of a smooth function commute. A direct
            # order-k stencil costs k + acc - 1 evaluations, where nesting k order-1 stencils would cost acc^k.
            fn = evaluate
            for name, k in order_dict.items():
                if name in jax_set and k > 0:
                    # One `jax.jacfwd` pass per order, nested k times, gives the k-th derivative.
                    for _ in range(k):
                        def fn(param_values, inner=fn, param_name=name):
                            return jax.jacfwd(lambda value: inner({**param_values, param_name: value}))(param_values[param_name])
            for name, k in order_dict.items():
                if name in fd_set and k > 0:
                    fn = stencil(fn, name, stencil_spec(name, k), k)
            chains[signature] = fn

        def run(values):
            results = {signature: chain(values) for signature, chain in chains.items()}
            if form == 'single':
                return results[signatures[0]]
            entries = tuple(results[signature] for signature in signatures)
            if derived_requested[0]:
                return tuple(entry[0] for entry in entries), tuple(entry[1] for entry in entries)
            return entries

    else:
        # The tree form takes all partials of total order 1 (Jacobian) or 2 (Hessian).
        param_ndims = {name: len(graph.params[name].shape or ()) for name in names}

        def permute_param_axes(entry, source_names, target_names):
            """Return *entry* with the trailing parameter axis blocks of every leaf reordered from *source_names* to *target_names* (a
            permutation of it)."""
            if list(source_names) == list(target_names) or all(param_ndims[name] == 0 for name in source_names):
                return entry
            total_axes = sum(param_ndims[name] for name in source_names)
            starts = {}
            position = 0
            for name in source_names:
                starts[name] = position
                position += param_ndims[name]

            def permute_leaf(leaf):
                nlead = leaf.ndim - total_axes
                permutation = list(range(nlead))
                for name in target_names:
                    permutation.extend(range(nlead + starts[name], nlead + starts[name] + param_ndims[name]))
                return jnp.transpose(leaf, permutation)

            return jax.tree_util.tree_map(permute_leaf, entry)

        def extract(result, getter):
            """Apply *getter* (indexing into the ``{name: ...}`` dicts jacfwd grafts) to the return-value part and to each derived entry of a
            chain result."""
            if derived_requested[0]:
                value_derivative, derived_derivatives = result
                return getter(value_derivative), {derived_name: getter(derivative) for derived_name, derivative in derived_derivatives.items()}
            return getter(result)

        def jacfwd_over_jax_params(fn):
            """Return the derivative of *fn* by one ``jax.jacfwd`` pass with respect to the dictionary of the JAX parameters, in one trace.

            Each leaf of *fn*'s output becomes ``{name: d leaf / d name}``, the parameter's axes after the leaf's own, as ``jax.jacfwd`` does on
            a dict input. Nested twice, it gives ``[name1][name2]`` with ``name1``'s axes first, as ``jax.hessian`` does on a dict input.
            """
            def wrapped(param_values):
                jax_values = {name: jnp.asarray(param_values[name]) for name in jax_names_sel}
                return jax.jacfwd(lambda values: fn({**param_values, **values}))(jax_values)
            return wrapped

        # The JAX parameters take one (nested) jacfwd pass over their dictionary, a single trace giving the whole gradient or Hessian block.
        jacfwd_inner = jacfwd_over_jax_params(evaluate) if jax_names_sel else None
        chain_jax = None
        if jax_names_sel:
            chain_jax = jacfwd_inner if total_order == 1 else jacfwd_over_jax_params(jacfwd_inner)

        fd_chains = {}     # At order 1, each FD name maps to its chain.
        cross_chains = {}  # At order 2, each FD name maps to an FD stencil over the JAX gradient dict, which gives all (jax, fd) cross terms at once.
        fdfd_chains = {}   # At order 2, each pair (p, q) with p <= q in `names` order maps to its chain, whose axes are appended (q, p).

        if total_order == 1:
            for name in fd_names_sel:
                fd_chains[name] = stencil(evaluate, name, stencil_spec(name, 1), 1)
        else:
            for name in fd_names_sel:
                if jax_names_sel:
                    cross_chains[name] = stencil(jacfwd_inner, name, stencil_spec(name, 1), 1)
            for name_p_idx, name_p in enumerate(fd_names_sel):
                for name_q in fd_names_sel[name_p_idx:]:
                    if name_p == name_q and not graph.params[name_p].shape:
                        # A scalar diagonal takes the direct order-2 stencil, which needs fewer evaluations.
                        fdfd_chains[(name_p, name_q)] = stencil(evaluate, name_p, stencil_spec(name_p, 2), 2)
                    elif name_p == name_q:
                        # An array diagonal takes nested order-1 stencils, which give the full cross-element block. The inner stencil gets no
                        # prior limits and the outer stencil's limits are shrunk by the inner reach, so all nested points stay in bounds and the
                        # inner base is never shifted (a shift there would distort the outer stencil grid).
                        spec = stencil_spec(name_p, 1)
                        inner = stencil(evaluate, name_p, spec._replace(prior_limits=None), 1)
                        eps_below, eps_above, _ = _fd_parse_eps(spec.eps)
                        margin = (len(spec.offsets) // 2) * max(eps_below, eps_above)
                        outer_limits = None
                        if spec.prior_limits is not None:
                            low, high = spec.prior_limits
                            outer_limits = (low + margin if np.isfinite(low) else low, high - margin if np.isfinite(high) else high)
                        fdfd_chains[(name_p, name_q)] = stencil(inner, name_p, spec._replace(prior_limits=outer_limits), 1)
                    else:
                        inner = stencil(evaluate, name_q, stencil_spec(name_q, 1), 1)
                        fdfd_chains[(name_p, name_q)] = stencil(inner, name_p, stencil_spec(name_p, 1), 1)

        def run(values):
            entries = {}  # Each ordered name tuple (n1,) or (n1, n2) maps to its derivative entry, whose axes follow the tuple order.
            if total_order == 1:
                if chain_jax is not None:
                    result = chain_jax(values)
                    for name in jax_names_sel:
                        entries[(name,)] = extract(result, lambda tree, key=name: tree[key])
                for name, chain in fd_chains.items():
                    entries[(name,)] = chain(values)
            else:
                if chain_jax is not None:
                    result = chain_jax(values)
                    for name_1 in jax_names_sel:
                        for name_2 in jax_names_sel:
                            entries[(name_1, name_2)] = extract(result, lambda tree, key1=name_1, key2=name_2: tree[key1][key2])
                for name_q, chain in cross_chains.items():
                    result = chain(values)  # Its axes are (jax name, name_q).
                    for name in jax_names_sel:
                        entry = extract(result, lambda tree, key=name: tree[key])
                        entries[(name, name_q)] = entry
                        entries[(name_q, name)] = permute_param_axes(entry, [name, name_q], [name_q, name])
                for (name_p, name_q), chain in fdfd_chains.items():
                    entry = chain(values)  # Its axes are (name_q, name_p).
                    entries[(name_q, name_p)] = entry
                    if name_p != name_q:
                        entries[(name_p, name_q)] = permute_param_axes(entry, [name_q, name_p], [name_p, name_q])

            def nest(getter):
                if total_order == 1:
                    return {name: getter(entries[(name,)]) for name in names}
                return {name_1: {name_2: getter(entries[(name_1, name_2)]) for name_2 in names} for name_1 in names}

            if derived_requested[0]:
                derived_names = list(next(iter(entries.values()))[1])
                return nest(lambda entry: entry[0]), {derived_name: nest(lambda entry, key=derived_name: entry[1][key]) for derived_name in derived_names}
            return nest(lambda entry: entry)

    def derivative(params=None, return_derived=False, **kwargs):
        # The current parameter values are the defaults (which supports in-place mutation after the build); every parameter is restored to
        # them after the call (see the `finally` below).
        saved = {param.name: param._value for param in graph.params}
        values = dict(saved)
        # This closes the same hole as the graph's own __call__ does. An unknown name would be added to the values and never read again,
        # leaving the parameter at its default.
        if params is not None:
            graph._check_names(params)
            values.update(params)
        if kwargs:
            graph._check_names(kwargs)
        values.update(kwargs)
        derived_requested[0] = return_derived
        try:
            return run(values)
        finally:
            # Every parameter is restored, not just the inputs, and whether or not this was traced. A stencil steps the parameter it
            # differentiates (and a traced one leaves tracers), so a derivative has to leave the point it was asked about. Without this a
            # bare `graph()` afterwards would evaluate at the last stencil node instead of at the point.
            for param in graph.params:
                param._value = saved[param.name]

    return derivative


def jacfwd(graph, params=None, fd=None, fd_acc=None, fd_eps=None, jit=False):
    """Return a function computing the first derivatives of *graph* with respect to several parameters in one call.

    Analogous to ``jax.jacfwd`` on a dict input, the function returns ``{name: d graph / d name}``. It is a shorthand for
    ``differentiate(graph, 1, params=params, ...)``.

    Parameters
    ----------
    graph : CompiledGraph or Calculator
        A calculator is built on the spot.
    params : sequence of str or Variable, optional
        The parameters to differentiate with respect to. Defaults to all varied, non-derived parameters of *graph*.
    fd : dict, optional
        ``dict(eps=..., acc=...)``, as for :func:`differentiate`.
    fd_acc : int or dict[str | Variable, int], optional
        The FD accuracy order, as for :func:`differentiate`.
    fd_eps : float or dict[str | Variable, float], optional
        The FD step size, as for :func:`differentiate`.
    jit : bool, default=False
        If ``True``, evaluate the graph through its jit-compiled function.

    Returns
    -------
    callable
        ``(params: dict = None, return_derived: bool = False, **kwargs) -> {name: derivative}``, as described in :func:`differentiate`.

    Examples
    --------
    ::

        jacobian = jacfwd(graph, params=['omega_m', 'sigma8'])
        jacobian()['omega_m']            # d graph / dω_m at default params
    """
    return differentiate(graph, 1, params=params, fd=fd, fd_acc=fd_acc, fd_eps=fd_eps, jit=jit)


def hessian(graph, params=None, fd=None, fd_acc=None, fd_eps=None, jit=False):
    """Return a function computing the second derivatives (Hessian) of *graph* with respect to several parameters in one call.

    Analogous to ``jax.hessian`` on a dict input, the function returns the nested dict ``{name1: {name2: d² graph / dname1 dname2}}``, with
    symmetric entries computed once. It is a shorthand for ``differentiate(graph, 2, params=params, ...)``.

    Parameters
    ----------
    graph : CompiledGraph or Calculator
        A calculator is built on the spot.
    params : sequence of str or Variable, optional
        The parameters to differentiate with respect to. Defaults to all varied, non-derived parameters of *graph*.
    fd : dict, optional
        ``dict(eps=..., acc=...)``, as for :func:`differentiate`.
    fd_acc : int or dict[str | Variable, int], optional
        The FD accuracy order, as for :func:`differentiate`.
    fd_eps : float or dict[str | Variable, float], optional
        The FD step size, as for :func:`differentiate`.
    jit : bool, default=False
        If ``True``, evaluate the graph through its jit-compiled function.

    Returns
    -------
    callable
        ``(params: dict = None, return_derived: bool = False, **kwargs) -> {name1: {name2: derivative}}``, as described in
        :func:`differentiate`.

    Examples
    --------
    ::

        second_derivatives = hessian(graph, params=['omega_m', 'sigma8'])
        second_derivatives()['omega_m']['sigma8']   # d² graph / (dω_m dσ₈) at default params
    """
    return differentiate(graph, 2, params=params, fd=fd, fd_acc=fd_acc, fd_eps=fd_eps, jit=jit)
