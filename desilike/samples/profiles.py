"""Profiles — container for the results of likelihood profiling."""

import os
import copy

import numpy as np

from ..parameter import VariableCollection
from ..utils import register_type, write as _utils_write, read as _utils_read


_SLOT_NAMES = ('start', 'best', 'logpdf', 'error', 'interval', 'profile', 'grid', 'contour', 'covariance')

# Slots that hold plain dicts and benefit from ParameterDict wrapping
_DICT_SLOTS = frozenset(('start', 'best', 'error', 'interval', 'profile', 'grid'))


class ParameterDict(dict):
    """dict subclass that accepts :class:`~desilike.parameter.Variable` or
    :class:`~desilike.parameter.Parameter` objects as keys by resolving them
    to their ``.name`` string attribute.

    Tuple keys (e.g. contour pairs ``(param1, param2)``) are resolved
    element-wise, so ``d[(param1, param2)]`` and ``d[('p1', 'p2')]`` are
    equivalent.
    """

    @staticmethod
    def _key(key):
        if isinstance(key, tuple):
            return tuple(item.name if hasattr(item, 'name') else item for item in key)
        return key.name if hasattr(key, 'name') else key

    def __getitem__(self, key):
        return super().__getitem__(self._key(key))

    def __setitem__(self, key, value):
        super().__setitem__(self._key(key), value)

    def __contains__(self, key):
        return super().__contains__(self._key(key))

    def get(self, key, *args):
        return super().get(self._key(key), *args)


@register_type
class Profiles:
    r"""Container for likelihood profiling results.

    Attributes
    ----------
    attrs : dict
        Free-form metadata (e.g. ``ndof``, ``sampler``).
    params : VariableCollection, optional
        Parameter metadata (priors, latex labels, …).
    start : ParameterDict[str, np.ndarray], optional
        Starting points per minimiser run.
        Shape per key: ``(n_runs,) + param.shape``.
    best : ParameterDict[str, np.ndarray], optional
        Best-fit values per run.
        Shape per key: ``(n_runs,) + param.shape``.
    logpdf : np.ndarray, shape ``(n_runs,)``, optional
        Log-posterior value at each run's best-fit point.
    error : ParameterDict[str, np.ndarray], optional
        Parabolic errors per run.
        Shape per key: ``(n_runs,) + param.shape``.
    interval : ParameterDict[str, tuple[np.ndarray, np.ndarray]], optional
        Confidence intervals per run.
        ``interval[p] = (lo, hi)`` — each array has shape ``(n_runs,) + param.shape``.
    profile : ParameterDict[str, tuple[np.ndarray, np.ndarray]], optional
        1-D profiles.
        ``profile[p] = (scan_values, lp_values)`` — shapes ``(n_scan,) + param.shape``
        and ``(n_scan,)`` respectively (scalar params only for file I/O).
    grid : ParameterDict[str, np.ndarray], optional
        Parameter grid.
        Shape per key: arbitrary leading dimensions + ``param.shape``; no flatness
        requirement is enforced.
    contour : dict[cl, dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]], optional
        2-D contours.  ``contour[cl][(p1, p2)] = (x_arr, y_arr)``.
    """

    _name = 'Profiles'

    def __init__(self, params=None, attrs=None, **kwargs):
        self.attrs = dict(attrs or {})
        self.params = VariableCollection(params) if params is not None else None
        for name in _SLOT_NAMES:
            object.__setattr__(self, name, None)
        if kwargs:
            self.set(**kwargs)

    # ── auto-wrap dict slots with ParameterDict ──────────────────────────────

    def __setattr__(self, name, value):
        if isinstance(value, dict):
            if name in _DICT_SLOTS and not isinstance(value, ParameterDict):
                value = ParameterDict(value)
            elif name == 'contour':
                # Nested dict: keep the per-cl outer dict plain, wrap each
                # pair-dict so contour[cl][(param1, param2)] resolves Parameter keys.
                value = {cl: ParameterDict(pairs) for cl, pairs in value.items()}
        object.__setattr__(self, name, value)

    # ── set / get ─────────────────────────────────────────────────────────────

    def set(self, **kwargs):
        """Set one or more slots by name."""
        for name, value in kwargs.items():
            if name == 'params':
                self.params = VariableCollection(value) if value is not None else None
            elif name == 'attrs':
                self.attrs.update(value)
            elif name in _SLOT_NAMES:
                setattr(self, name, value)
            else:
                raise ValueError(
                    f'Unknown Profiles slot {name!r}; '
                    f'valid: params, attrs, {list(_SLOT_NAMES)}'
                )

    def get(self, name, *args):
        """Return attribute *name*, with an optional default."""
        return getattr(self, name, *args)

    def __contains__(self, name):
        return hasattr(self, name) and getattr(self, name) is not None

    # ── per-run convenience ───────────────────────────────────────────────────

    @property
    def chi2min(self):
        r"""Minimum :math:`\chi^2 = -2 \times \max(\text{logpdf})`."""
        return float(-2. * np.max(self.logpdf))

    @property
    def argmax(self):
        """Index of the run with the highest log-posterior."""
        return int(np.argmax(self.logpdf))

    @property
    def nruns(self):
        """Number of minimiser runs stored in :attr:`best`."""
        if self.logpdf is not None:
            return len(self.logpdf)
        return 0

    def choice(self, index='argmax', squeeze=False):
        """Return a new :class:`Profiles` sliced to one or more runs.

        ``start``, ``best``, ``logpdf``, ``error``, and ``interval`` are sliced
        along axis 0.  ``profile``, ``grid``, and ``contour`` are copied unchanged.
        A scalar *index* is wrapped in a list so the leading axis is always
        preserved (result shape ``(1,) + …``), unless *squeeze* is ``True``.

        Parameters
        ----------
        index : 'argmax' or int or array-like
        squeeze : bool, default=False
            When ``True`` and *index* was a scalar, drop the leading axis of every
            sliced array so shapes are ``param.shape`` rather than ``(1,) + param.shape``.
        """
        if isinstance(index, str) and index == 'argmax':
            index = self.argmax
        was_scalar = np.ndim(index) == 0
        if was_scalar:
            index = [index]
        new = copy.copy(self)
        for name in ('start', 'best', 'error'):
            slot = getattr(self, name)
            if slot is not None:
                setattr(new, name, {key: value[index] for key, value in slot.items()})
        if self.logpdf is not None:
            new.logpdf = self.logpdf[index]
        if self.interval is not None:
            new.interval = {key: (lower[index], upper[index])
                            for key, (lower, upper) in self.interval.items()}
        if squeeze and was_scalar:
            for name in ('start', 'best', 'error'):
                slot = getattr(new, name)
                if slot is not None:
                    setattr(new, name, {key: value[0] for key, value in slot.items()})
            if new.logpdf is not None:
                new.logpdf = new.logpdf[0]
            if new.interval is not None:
                new.interval = {key: (lower[0], upper[0]) for key, (lower, upper) in new.interval.items()}
        return new

    def select(self, **kwargs):
        """Return a new :class:`Profiles` restricted to matching parameters.

        Selection criteria are forwarded to
        :meth:`~desilike.parameter.VariableCollection.select` on :attr:`params`
        (e.g. name wildcards, ``fixed=False``), so :attr:`params` must be set.
        Every per-parameter slot (``start``, ``best``, ``error``, ``interval``,
        ``profile``, ``grid``) and ``contour`` is filtered to the selected names.
        :attr:`logpdf` is not per-parameter and is always carried over unchanged.

        Examples
        --------
        >>> profiles.select(varied=True)
        >>> profiles.select(name='omega_*')
        """
        if self.params is None:
            raise ValueError('Profiles.select requires params to be set')
        selected = self.params.select(**kwargs)
        names = set(selected.names())
        new = copy.copy(self)
        new.params = selected
        for name in ('start', 'best', 'error', 'interval', 'profile', 'grid'):
            slot = getattr(self, name)
            if slot is None:
                continue
            setattr(new, name, {key: value for key, value in slot.items() if key in names})
        if self.contour is not None:
            new.contour = {cl: {(name1, name2): xy for (name1, name2), xy in pairs.items()
                                if name1 in names and name2 in names}
                           for cl, pairs in self.contour.items()}
        return new

    # ── concatenation / merge ─────────────────────────────────────────────────

    def update(self, other):
        """Merge *other* :class:`Profiles` into *self* in-place.

        ``start``, ``best``, ``error``, and ``interval`` are concatenated
        along axis 0.  ``profile``, ``grid``, and ``contour`` are merged:
        entries already present in *self* are kept; new keys from *other* are
        added.
        """
        self.attrs.update(other.attrs)
        if other.params is not None:
            self.params = (other.params if self.params is None
                           else self.params + other.params)
        self_nruns, other_nruns = self.nruns, other.nruns

        # Concatenate logpdf along axis 0
        if other.logpdf is not None:
            self.logpdf = (other.logpdf.copy() if self.logpdf is None
                           else np.concatenate([self.logpdf, other.logpdf], axis=0))

        # Concatenate per-run plain dicts along axis 0. A run may lack an entry (no error when
        # the minimiser returned no covariance): pad it with NaN, so that row i stays run i.
        for name in ('start', 'best', 'error'):
            self_slot, other_slot = getattr(self, name) or {}, getattr(other, name) or {}
            if not other_slot and not self_slot:
                continue
            merged = {}
            for key in dict.fromkeys(list(self_slot) + list(other_slot)):
                tail = np.shape((self_slot if key in self_slot else other_slot)[key])[1:]
                parts = [np.asarray(slot[key]) if key in slot else np.full((nruns,) + tail, np.nan)
                         for slot, nruns in [(self_slot, self_nruns), (other_slot, other_nruns)]]
                merged[key] = np.concatenate(parts, axis=0)
            setattr(self, name, merged)

        # Interval: concatenate (lower, upper) tuples along axis 0
        if other.interval is not None:
            if self.interval is None:
                self.interval = {key: (lower.copy(), upper.copy())
                                 for key, (lower, upper) in other.interval.items()}
            else:
                merged = {}
                for key in dict.fromkeys(list(self.interval) + list(other.interval)):
                    if key in self.interval and key in other.interval:
                        self_lower, self_upper = self.interval[key]
                        other_lower, other_upper = other.interval[key]
                        merged[key] = (np.concatenate([self_lower, other_lower], axis=0),
                                       np.concatenate([self_upper, other_upper], axis=0))
                    elif key in self.interval:
                        merged[key] = self.interval[key]
                    else:
                        merged[key] = other.interval[key]
                self.interval = merged

        # Profile / grid: merge — existing entries in self win
        for name in ('profile', 'grid'):
            other_slot = getattr(other, name)
            if other_slot is None:
                continue
            self_slot = getattr(self, name)
            if self_slot is None:
                setattr(self, name, dict(other_slot))
            else:
                for key, value in other_slot.items():
                    self_slot.setdefault(key, value)

        # Contour: merge nested dicts — existing entries in self win
        if other.contour is not None:
            if self.contour is None:
                self.contour = {cl: dict(pairs)
                                for cl, pairs in other.contour.items()}
            else:
                for cl, pairs in other.contour.items():
                    if cl not in self.contour:
                        self.contour[cl] = ParameterDict(pairs)
                    else:
                        for pair, xy in pairs.items():
                            self.contour[cl].setdefault(pair, xy)

        # Covariance: keep self's value if present, otherwise take other's
        if self.covariance is None and other.covariance is not None:
            self.covariance = other.covariance

    @classmethod
    def concatenate(cls, *others):
        """Concatenate multiple :class:`Profiles` instances.

        Accepts either ``Profiles.concatenate(profiles1, profiles2, …)`` or
        ``Profiles.concatenate([profiles1, profiles2, …])``.
        """
        if not others:
            return cls()
        if len(others) == 1 and isinstance(others[0], (list, tuple)):
            others = others[0]
        new = copy.deepcopy(others[0])
        for other in others[1:]:
            new.update(other)
        return new

    def extend(self, other):
        """In-place :meth:`concatenate`."""
        new = self.concatenate(self, other)
        self.__dict__.update(new.__dict__)

    def items(self):
        """Yield ``(name, value)`` for all non-None slots (including params)."""
        if self.params is not None:
            yield 'params', self.params
        for name in _SLOT_NAMES:
            value = getattr(self, name, None)
            if value is not None:
                yield name, value

    # ── copy ──────────────────────────────────────────────────────────────────

    def __copy__(self):
        new = self.__class__.__new__(self.__class__)
        object.__setattr__(new, 'attrs', dict(self.attrs))
        object.__setattr__(new, 'params', self.params)  # shared VariableCollection reference
        for name in ('start', 'best', 'error', 'grid'):
            slot = getattr(self, name, None)
            object.__setattr__(new, name, ParameterDict(slot) if slot is not None else None)
        logpdf = getattr(self, 'logpdf', None)
        object.__setattr__(new, 'logpdf', logpdf.copy() if logpdf is not None else None)
        for name in ('interval', 'profile'):
            slot = getattr(self, name, None)
            object.__setattr__(new, name, ParameterDict(slot) if slot is not None else None)
        if self.contour is not None:
            object.__setattr__(new, 'contour', {cl: ParameterDict(pairs) for cl, pairs in self.contour.items()})
        else:
            object.__setattr__(new, 'contour', None)
        object.__setattr__(new, 'covariance', self.covariance)
        return new

    def deepcopy(self):
        """Return a deep copy."""
        return copy.deepcopy(self)

    # ── serialisation ─────────────────────────────────────────────────────────

    def __getstate__(self, to_file=False):
        state = {}
        if to_file:
            state['attrs'] = {'__class__': self._name,
                              **{str(key): str(value) for key, value in self.attrs.items()}}
        else:
            state['attrs'] = dict(self.attrs)

        if self.params is not None:
            state['params'] = self.params.__getstate__(to_file=to_file)

        # Plain per-run dicts: already arrays
        for name in ('start', 'best', 'error', 'grid'):
            slot = getattr(self, name, None)
            if slot is not None:
                state[name] = {key: np.asarray(value) for key, value in slot.items()}

        # logpdf: plain 1-D array
        logpdf = getattr(self, 'logpdf', None)
        if logpdf is not None:
            state['logpdf'] = np.asarray(logpdf)

        # Interval: (lower, upper) → (2, n_runs, …) when to_file
        if self.interval is not None:
            if to_file:
                state['interval'] = {
                    key: np.stack([np.asarray(lower), np.asarray(upper)], axis=0)
                    for key, (lower, upper) in self.interval.items()
                }
            else:
                state['interval'] = dict(self.interval)

        # Profile: (scan_values, logpdf_values) → (2, n_scan, …) when to_file
        if self.profile is not None:
            if to_file:
                state['profile'] = {
                    key: np.stack([np.asarray(scan), np.asarray(scan_logpdf)], axis=0)
                    for key, (scan, scan_logpdf) in self.profile.items()
                }
            else:
                state['profile'] = dict(self.profile)

        # Covariance object
        if self.covariance is not None:
            state['covariance'] = self.covariance.__getstate__(to_file=to_file)

        # Contour: contour[cl][(name1, name2)] = (x, y)
        # to_file → {str(cl): {f'{name1}::{name2}': (2, n_pts) array}}
        if self.contour is not None:
            if to_file:
                contour_state = {}
                for cl, pairs in self.contour.items():
                    contour_state[str(cl)] = {
                        f'{name1}::{name2}': np.stack(
                            [np.asarray(x_values), np.asarray(y_values)], axis=0
                        )
                        for (name1, name2), (x_values, y_values) in pairs.items()
                    }
                state['contour'] = contour_state
            else:
                state['contour'] = {cl: dict(pairs)
                                    for cl, pairs in self.contour.items()}

        return state

    def __setstate__(self, state):
        is_file = '__class__' in state.get('attrs', {})
        object.__setattr__(self, 'attrs',
                           {key: value for key, value in state.get('attrs', {}).items() if key != '__class__'})

        # params
        if 'params' in state:
            params = VariableCollection.__new__(VariableCollection)
            params.__setstate__(state['params'])
            object.__setattr__(self, 'params', params)
        else:
            object.__setattr__(self, 'params', None)

        # Plain per-run dicts
        for name in ('start', 'best', 'error', 'grid'):
            slot_state = state.get(name)
            value = ParameterDict({key: np.asarray(array) for key, array in slot_state.items()}) if slot_state is not None else None
            object.__setattr__(self, name, value)

        # logpdf: dedicated 1-D array; fall back to best['logpdf'] for old files
        if 'logpdf' in state:
            object.__setattr__(self, 'logpdf', np.asarray(state['logpdf']))
        else:
            best_d = getattr(self, 'best', None)
            if best_d is not None and 'logpdf' in best_d:
                object.__setattr__(self, 'logpdf', best_d.pop('logpdf'))
            else:
                object.__setattr__(self, 'logpdf', None)

        # Interval: (2, n_runs, …) → (lower, upper) from file
        slot_state = state.get('interval')
        if slot_state is not None:
            value = ParameterDict({key: (array[0], array[1]) for key, array in slot_state.items()} if is_file else slot_state)
            object.__setattr__(self, 'interval', value)
        else:
            object.__setattr__(self, 'interval', None)

        # Profile: (2, n_scan, …) → (scan_values, logpdf_values) from file
        slot_state = state.get('profile')
        if slot_state is not None:
            value = ParameterDict({key: (array[0], array[1]) for key, array in slot_state.items()} if is_file else slot_state)
            object.__setattr__(self, 'profile', value)
        else:
            object.__setattr__(self, 'profile', None)

        # Covariance object
        cov_state = state.get('covariance')
        if cov_state is not None:
            from .covariance import Covariance
            cov_obj = Covariance.__new__(Covariance)
            cov_obj.__setstate__(cov_state)
            object.__setattr__(self, 'covariance', cov_obj)
        else:
            object.__setattr__(self, 'covariance', None)

        # Contour: str keys → (cl, (name1, name2)) keys from file
        contour_state = state.get('contour')
        if contour_state is not None:
            if is_file:
                contour = {}
                for cl_key, pairs in contour_state.items():
                    try:
                        cl = int(cl_key)
                    except ValueError:
                        try:
                            cl = float(cl_key)
                        except ValueError:
                            cl = cl_key
                    contour[cl] = ParameterDict()
                    for pair_key, array in pairs.items():
                        name1, name2 = pair_key.split('::', 1)
                        contour[cl][(name1, name2)] = (array[0], array[1])
                object.__setattr__(self, 'contour', contour)
            else:
                object.__setattr__(self, 'contour',
                                   {cl: ParameterDict(pairs) for cl, pairs in contour_state.items()})
        else:
            object.__setattr__(self, 'contour', None)

    def write(self, filename):
        """Write to an HDF5 (``.h5``) or text (``.txt``) file."""
        _utils_write(filename, self)

    @classmethod
    def read(cls, filename):
        """Read a :class:`Profiles` from an HDF5 or text file."""
        return _utils_read(filename)

    # ── repr / eq ─────────────────────────────────────────────────────────────

    def __repr__(self):
        slots = [name for name in ('params',) + _SLOT_NAMES if name in self]
        return f'Profiles(slots={slots})'

    def __eq__(self, other):
        if not isinstance(other, Profiles):
            return NotImplemented
        if (self.logpdf is None) != (other.logpdf is None):
            return False
        if self.logpdf is not None and not np.array_equal(self.logpdf, other.logpdf):
            return False
        for name in ('start', 'best', 'error', 'grid'):
            self_slot, other_slot = getattr(self, name), getattr(other, name)
            if (self_slot is None) != (other_slot is None):
                return False
            if self_slot is not None:
                if set(self_slot) != set(other_slot):
                    return False
                if not all(np.array_equal(self_slot[key], other_slot[key]) for key in self_slot):
                    return False
        for name in ('interval', 'profile'):
            self_slot, other_slot = getattr(self, name), getattr(other, name)
            if (self_slot is None) != (other_slot is None):
                return False
            if self_slot is not None:
                if set(self_slot) != set(other_slot):
                    return False
                for key in self_slot:
                    if not all(np.array_equal(self_value, other_value) for self_value, other_value in zip(self_slot[key], other_slot[key])):
                        return False
        if (self.contour is None) != (other.contour is None):
            return False
        if self.contour is not None:
            if set(self.contour) != set(other.contour):
                return False
            for cl in self.contour:
                if set(self.contour[cl]) != set(other.contour[cl]):
                    return False
                for pair in self.contour[cl]:
                    self_x, self_y = self.contour[cl][pair]
                    other_x, other_y = other.contour[cl][pair]
                    if not (np.array_equal(self_x, other_x) and np.array_equal(self_y, other_y)):
                        return False
        return True

    # ── to_stats ──────────────────────────────────────────────────────────────

    def to_stats(self, params=None, quantities=None, sigfigs=2,
                 tablefmt='latex_raw', fn=None):
        r"""Export a summary table of profiling results.

        Parameters
        ----------
        params : list[str], optional
            Parameter names to include.  Defaults to all varied params in
            :attr:`params`, or all best keys excluding ``'logpdf'``.
        quantities : list[str], optional
            Quantities to include.  Defaults to every member of
            ``['best', 'error', 'interval']`` that is present.
        sigfigs : int, default=2
            Significant figures for value formatting.
        tablefmt : str, default='latex_raw'
            ``tabulate`` format string.  Use ``'list'`` to return
            ``(rows, headers)`` instead of a formatted string.
        fn : str, optional
            If given, write the table to this file path.

        Returns
        -------
        str or tuple[list, list]
            Formatted table, or ``(rows, headers)`` when ``tablefmt='list'``.
        """
        import tabulate

        if self.best is None:
            raise ValueError('No best available on this Profiles object')

        best_idx = self.argmax

        if params is None:
            if self.params is not None:
                params = self.params.select(fixed=False).names()
            else:
                params = list(self.best.keys())

        allowed = ['best', 'error', 'interval']
        if quantities is None:
            quantities = [quantity for quantity in allowed if getattr(self, quantity) is not None]

        is_latex = 'latex' in tablefmt

        def format_value(value, ref=None):
            # sigfigs significant figures of value, or of ref (the error) when given
            if ref is None or ref == 0.:
                return f'{value:.{sigfigs}g}'
            magnitude = np.int32(np.floor(np.log10(abs(ref)))) - (sigfigs - 1)
            rounded = np.round(float(value), -magnitude)
            decimals = np.max([0, -magnitude])
            return f'{rounded:.{decimals}f}'

        rows = []
        for pname in params:
            param = (self.params[pname]
                     if self.params is not None and pname in self.params else None)

            # Determine element shape from params metadata or from best array.
            if param is not None:
                var_shape = param.shape
            elif self.best is not None and pname in self.best:
                var_shape = np.asarray(self.best[pname]).shape[1:]   # strip n_runs
            else:
                var_shape = ()

            # One table row per element.
            for elem_idx in (np.ndindex(var_shape) if var_shape else [()]):
                row = []
                if var_shape:
                    row.append(f'{pname}[{", ".join(str(index) for index in elem_idx)}]')
                elif is_latex and param is not None and hasattr(param, 'latex'):
                    row.append(param.latex(inline=True))
                else:
                    row.append(str(pname))

                ref_err = None
                if self.error is not None and pname in self.error:
                    ref_err = abs(float(np.asarray(self.error[pname][best_idx])[elem_idx]))

                for quantity in quantities:
                    slot = getattr(self, quantity, None)
                    if slot is None or pname not in slot:
                        row.append('')
                        continue
                    if quantity in ('best', 'error'):
                        formatted = format_value(float(np.asarray(slot[pname][best_idx])[elem_idx]), ref_err)
                        row.append(f'${formatted}$' if is_latex else formatted)
                    elif quantity == 'interval':
                        lower, upper = slot[pname]
                        # computed once, at the best fit of all the runs (a leading axis of 1, see `Profiler.interval`), else one per run
                        interval_idx = best_idx if np.ndim(lower) > 0 and len(lower) > 1 else 0
                        lower_value = float(np.asarray(lower[interval_idx])[elem_idx]) if np.ndim(lower) > 0 else float(lower)
                        upper_value = float(np.asarray(upper[interval_idx])[elem_idx]) if np.ndim(upper) > 0 else float(upper)
                        lower_formatted, upper_formatted = format_value(lower_value, ref_err), format_value(upper_value, ref_err)
                        row.append(f'$[{lower_formatted},\\,{upper_formatted}]$' if is_latex
                                   else f'[{lower_formatted}, {upper_formatted}]')
                rows.append(row)

        chi2_str = f'{self.chi2min:.2f}'
        ndata = self.attrs.get('ndata')
        nvaried = self.attrs.get('nvaried')
        if ndata is not None and nvaried is not None:
            chi2_str += f' / ({int(ndata):d} - {int(nvaried):d})'
        elif self.attrs.get('ndof') is not None:
            chi2_str += f' / {int(self.attrs["ndof"]):d}'
        header_chi2 = rf'$\chi^2 = {chi2_str}$' if is_latex else f'chi2 = {chi2_str}'
        headers = [header_chi2] + quantities

        if 'list' in tablefmt:
            return rows, headers

        table = tabulate.tabulate(rows, headers=headers, tablefmt=tablefmt)
        if fn is not None:
            os.makedirs(os.path.dirname(fn) or '.', exist_ok=True)
            with open(fn, 'w') as file:
                file.write(table)
        return table
