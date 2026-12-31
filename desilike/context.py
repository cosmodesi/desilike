"""Local, reversible settings on built graphs. One context manager, :func:`override`, sets parameter values, priors, refs, which
parameters are fixed, how the solved ones are solved, how constraints enter the posterior and whether calculators run snapped; it
undoes them on exit (also on error), with no new :func:`~desilike.base.build`::

    with desilike.override(posterior, value={'h': 0.68}, prior={'h': {'limits': [0.6, 0.8]}},
                           ref={'b1': {'dist': 'norm', 'loc': 2., 'scale': 0.1}}, fixed={'n_s': True},
                           solved={'sn0': 'best'}, constraints={'mode': 'soft', 'scale': {'LRG1.training_range': 0.01}}):
        profiler = Profiler(posterior, ...)
    profiler.maximize()

Settings are read when a graph is traced. A function jitted outside an override (the graph's own, or the user's
``jax.jit(posterior)``) is traced again inside it rather than answering from the old settings. A kernel (profiler, sampler) captures
the settings active when it is constructed (:func:`capture`) and makes them active again whenever it evaluates (:func:`use_settings`),
also after the :func:`override` it was constructed in has exited.
"""

from __future__ import annotations

import contextlib
import fnmatch
import itertools
import threading
import warnings

import numpy as np
import jax
import jax.numpy as jnp

class _SettingsState(threading.local):
    """The settings active in a thread."""

    def __init__(self):
        #: The active :class:`Settings`, innermost last.
        self.stack = []


_local = _SettingsState()
_MODES = ('hard', 'soft', None)
_tokens = itertools.count(1)
#: The default of ``constraints=`` / ``snap=``, which keeps the active settings.
_UNSET = object()
#: How many times graphs were invalidated (:func:`advance`), which is part of :func:`version`.
_epoch = 0
#: The jit cache key of JAX that holds :func:`version`, so that a function traced under other settings is traced again, and what sets its
#: value outside any override (:func:`advance`): ``make_user_context`` sets local values only, its global value is set on the config it
#: wraps (a private attribute). A JAX without them is said at import: only the graphs' own jitted functions are then traced again.
_jit_key = jax.make_user_context(default_value=(_epoch,)) if hasattr(jax, 'make_user_context') else None
_set_jit_key_global = getattr(getattr(_jit_key, '_obj', None), 'set_global', None)
if _set_jit_key_global is None:
    warnings.warn(f'this JAX ({jax.__version__}) has no jax.make_user_context with a global value desilike can set: a jax.jit wrapping a graph '
                  '(yours, or a sampler\'s) and traced before an override, an update() or a param.update() keeps the settings and the tree it was '
                  'traced with, rather than being traced again or refusing to run. The graphs called directly are not affected.')


class Settings:
    """What one :func:`override` sets: parameter attributes, how constraints enter the posterior, and whether calculators run
    snapped (as around it when not given).

    Its token identifies it in :func:`version`, so that making the same settings active again (a kernel does, around each
    evaluation) finds what was traced under them.

    Parameters
    ----------
    edits : sequence of tuple, default=()
        The ``(parameter, attribute, value)`` to set, in order.
    constraints : str, dict or None, optional
        How constraints enter the posterior, as in :func:`override`. If not given, the active settings stay.
    snap : bool, optional
        Whether calculators run snapped in traced graphs. If not given, the active setting stays.
    """

    __slots__ = ('constraints', 'edits', 'snap', 'token')

    def __init__(self, edits=(), constraints=_UNSET, snap=_UNSET):
        self.token = next(_tokens)
        self.edits = tuple(edits)   # (parameter, attribute, value), in order
        self.constraints = None if constraints is _UNSET else _normalize_constraints(constraints)
        if snap is not _UNSET and not isinstance(snap, (bool, np.bool_)):
            raise TypeError(f'snap must be True or False, not {snap!r}')
        self.snap = None if snap is _UNSET else bool(snap)

    def __hash__(self):
        return self.token

    def __eq__(self, other):
        return self is other


def active_settings():
    """The active :class:`Settings`, innermost last.

    Returns
    -------
    settings : tuple of Settings
    """
    return tuple(_local.stack)


def version():
    """The active settings, after the number of graph invalidations, as a hashable key. It keys the graphs' jit caches and the eager
    node caches.

    Returns
    -------
    version : tuple
        ``(epoch,)`` outside any override, followed by the token of each active :class:`Settings`.
    """
    return (_epoch,) + tuple(settings.token for settings in _local.stack)


def advance():
    """Change :func:`version` for good, when a graph is invalidated (a node reconfigured or superseded by a later build, a parameter
    updated). Called again, the graph is traced again, also through a ``jax.jit`` of it traced before, and refuses to run."""
    global _epoch
    _epoch += 1
    if _set_jit_key_global is not None:
        _set_jit_key_global((_epoch,))


def _normalize_constraints(settings):
    """``'hard'`` / ``'soft'`` / ``None`` / dict → ``{'mode', 'scale', 'grad'}``."""
    if isinstance(settings, dict):
        settings = dict(settings)
    else:
        settings = {'mode': settings}
    unknown = set(settings) - {'mode', 'scale', 'grad'}
    if unknown:
        raise ValueError(f'unknown constraint settings {sorted(unknown)}; expected mode, scale, grad')
    settings.setdefault('mode', 'hard')
    settings.setdefault('scale', None)
    settings.setdefault('grad', None)
    if settings['mode'] not in _MODES:
        raise ValueError(f"constraint mode must be one of {_MODES}, not {settings['mode']!r}")
    if settings['grad'] not in (None, 'soft'):
        raise ValueError(f"constraint grad must be None or 'soft', not {settings['grad']!r}")
    return settings


def current_constraints():
    """The innermost active constraint settings, or ``None`` when no active settings name any."""
    for settings in reversed(_local.stack):
        if settings.constraints is not None:
            return settings.constraints
    return None


def current_snap():
    """Whether calculators run snapped in traced graphs.

    Returns
    -------
    snap : bool
        The innermost active setting, ``True`` when none sets it.
    """
    for settings in reversed(_local.stack):
        if settings.snap is not None:
            return settings.snap
    return True


def resolve_constraints(default):
    """The active constraint settings if any, else *default* (a mode or settings dict)."""
    current = current_constraints()
    return dict(current) if current is not None else _normalize_constraints(default)


def capture(default_constraints):
    """The active settings, for a kernel to make active again around each evaluation (:func:`use_settings`).

    Parameters
    ----------
    default_constraints : str or dict
        The constraint settings (a mode or settings dict) unless an active :func:`override` sets them.

    Returns
    -------
    settings : tuple of Settings
    """
    captured = tuple(_local.stack)
    if current_constraints() is None:
        captured += (Settings(constraints=default_constraints),)
    return captured


@contextlib.contextmanager
def use_settings(*settings):
    """Make *settings* active on top of those already: set their parameter attributes, restored on exit (also on error).

    It does nothing when exactly these are active already, as in a kernel method called from another.

    Parameters
    ----------
    *settings : Settings
        The settings to make active, in order.
    """
    stack = _local.stack
    if tuple(stack) == settings:
        yield
        return
    saved, depth = [], len(stack)
    try:
        for record in settings:
            for param, attribute, value in record.edits:
                saved.append((param, attribute, getattr(param, attribute)))
                setattr(param, attribute, value)
            stack.append(record)
        with _jit_key(version()) if _jit_key is not None else contextlib.nullcontext():
            yield
    finally:
        del stack[depth:]
        for param, attribute, old in reversed(saved):
            setattr(param, attribute, old)


def use_constraints(settings):
    """Make the constraint settings *settings* active, nothing else.

    Parameters
    ----------
    settings : str, dict or None
        A mode or settings dict, as ``constraints=`` of :func:`override`.

    Returns
    -------
    context : context manager
        The context of :func:`use_settings`.
    """
    return use_settings(Settings(constraints=settings))


def constraint_logpdf(constraints, values, settings=None):
    """Log-density term of *constraints* (list of Constraint) at *values* (``{name: value}``).

    *settings* default to the active ones, or ``'hard'`` outside any context.
    """
    if not constraints:
        return jnp.zeros(())
    settings = _normalize_constraints(settings if settings is not None else (current_constraints() or 'hard'))
    mode, scale_setting = settings['mode'], settings['scale']
    if mode is None:
        return jnp.zeros(())
    violations, scales = [], []
    for constraint in constraints:
        value = jnp.maximum(jnp.ravel(jnp.asarray(values[constraint.name])), 0.)
        if isinstance(scale_setting, dict):
            # the constraint's name, else the longest wildcard pattern matching it, else the constraint's own scale
            patterns = [pattern for pattern in scale_setting if fnmatch.fnmatchcase(constraint.name, pattern)]
            if constraint.name in scale_setting:
                scale = scale_setting[constraint.name]
            elif patterns:
                scale = scale_setting[max(patterns, key=len)]
            else:
                scale = constraint.scale
        elif scale_setting is not None:
            scale = scale_setting
        else:
            scale = constraint.scale
        violations.append(value)
        scales.append(np.full(value.shape, float(scale)))
    violations = jnp.concatenate(violations)
    scales = jnp.asarray(np.concatenate(scales))

    def soft(violations):
        return -0.5 * jnp.sum((violations / scales) ** 2)

    def hard(violations):
        return jnp.where(jnp.any(violations > 0.), -jnp.inf, 0.)

    if mode == 'soft':
        return soft(violations)
    if settings['grad'] == 'soft':

        @jax.custom_jvp
        def hard_soft_grad(violations):
            return hard(violations)

        @hard_soft_grad.defjvp
        def hard_soft_grad_jvp(primals, tangents):
            (violations,), (dviolations,) = primals, tangents
            return hard(violations), jnp.sum(-(violations / scales ** 2) * dviolations)

        return hard_soft_grad(violations)
    return hard(violations)


_PRIOR_LIKE = ('prior', 'ref')


@contextlib.contextmanager
def override(graph, value=None, prior=None, ref=None, fixed=None, solved=None, constraints=_UNSET, snap=_UNSET):
    """Temporarily change parameter values, priors, refs, which parameters are fixed, how the solved ones are solved, the
    constraint settings of a built graph, and whether its calculators run snapped.

    Everything is restored on exit, also on error.  A kernel constructed inside keeps these settings (:func:`capture`).
    Structural changes (making a parameter solved or no longer solved, ``derived`` expressions, adding or removing
    parameters) change the graph itself and need a new :func:`~desilike.base.build`; they cannot be overridden.

    Parameters
    ----------
    graph : CompiledGraph or Calculator
        Graph whose parameters to override.
    value : dict, optional
        ``{name: value}``.
    prior, ref : dict, optional
        ``{name: {field: value}}``, merged into the current distribution (``{'limits': [0.6, 0.8]}``
        keeps the distribution and narrows its limits); a dict with ``dist`` replaces it.
    fixed : dict, optional
        ``{name: bool}``: fix a parameter, at its value (or the one given in *value*), or free a fixed one.  A kernel samples or
        fits the parameters varied when it is constructed.  A solved parameter fixed is left out of the solve, at its value.
    solved : dict, optional
        ``{name: 'marg' or 'best'}``, for parameters solved at the build: marginalise them, or profile them out.
    constraints : str, dict or None, optional
        How :class:`~desilike.parameter.Constraint` values enter the posterior: a mode, or
        ``{'mode': ..., 'scale': ..., 'grad': ...}``.  Not given: the active settings stay.

        - ``mode``: ``'hard'`` (the default outside any override: ``-inf`` wherever a constraint
          is violated, the exact truncated posterior), ``'soft'`` (add ``-1/2 sum (value / scale)^2``,
          continuous at the boundary) or ``None`` (ignore constraints).
        - ``scale``: soft-penalty widths, one for all or ``{constraint name: scale}``; default each
          constraint's own.  Keys may be wildcard patterns (``fnmatch``, e.g. ``'*comet_range_*'``):
          a constraint takes its exact name's entry, else that of the longest pattern matching it.
        - ``grad``: ``'soft'`` takes the derivative from the soft penalty while the value stays
          hard (with ``mode='hard'``).  No effect in NUTS (a step into the wall ends the trajectory
          before its gradient is used); meant for fixed-length HMC.
    snap : bool, optional
        With ``False``, every calculator runs on its own in traced graphs, rather than in one ``jax.vmap`` with the others of its class
        the build grouped it with (see :meth:`~desilike.base.Calculator.snap_flatten`).  Eager calls run them on their
        own anyway.  If not given, the active setting stays (``True`` outside any override).

    Yields
    ------
    params : VariableCollection
        The parameters of *graph*, with the settings applied.
    """
    from .base import get_params
    params = get_params(graph)
    requested = {'value': value or {}, 'prior': prior or {}, 'ref': ref or {}, 'fixed': fixed or {}, 'solved': solved or {}}
    for field, entries in requested.items():
        unknown = [name for name in entries if name not in params]
        if unknown:
            raise ValueError(f'override {field}: unknown parameters {unknown}')
        for name, setting in entries.items():
            param = params[name]
            if field != 'value' and not hasattr(param, 'fixed'):
                raise ValueError(f'override {field}: {name!r} is a {type(param).__name__}, which has no {field}')
            if field in _PRIOR_LIKE and not isinstance(setting, dict):
                raise TypeError(f'override {field}[{name!r}] must be a dict of distribution fields, not {type(setting).__name__}')
            if field == 'fixed' and not isinstance(setting, (bool, np.bool_)):
                raise TypeError(f'override fixed[{name!r}] must be True or False, not {setting!r}')
            if field == 'solved':
                if setting not in param._solved_values:
                    raise ValueError(f"override solved[{name!r}] must be one of {sorted(param._solved_values)}, not {setting!r}")
                if param.derived not in param._solved_values:
                    raise ValueError(f"override solved: {name!r} was not solved at the build; solving it changes the graph: "
                                     "param.update(derived='marg') then build again")
    edits = []
    for name, new in requested['value'].items():
        param = params[name]
        old = param._value
        param.value = new   # the setter checks the shape, and refuses a parameter computed from an expression
        edits.append((param, '_value', param._value))
        param._value = old
    from .parameter import ParameterPrior
    for field in _PRIOR_LIKE:
        for name, update in requested[field].items():
            # The new distribution replaces the current one when it names a ``dist``, else is merged into it.
            current = getattr(params[name], field)
            if 'dist' in update:
                state = {'shape': current.shape, **update}
            else:
                state = current.__getstate__()
                attrs = state.pop('attrs', {}) if isinstance(state.get('attrs', None), dict) else {}
                state = {**state, **attrs, **update}
            edits.append((params[name], field, ParameterPrior(**state)))
    edits += [(params[name], 'fixed', bool(flag)) for name, flag in requested['fixed'].items()]
    edits += [(params[name], '_derived', mode) for name, mode in requested['solved'].items()]
    with use_settings(Settings(edits, constraints, snap)):
        yield params
