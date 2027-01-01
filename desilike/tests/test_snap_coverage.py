"""Every calculator class that snaps is run snapped against unsnapped by a test."""

import importlib
import pkgutil

import desilike
from desilike.calculator import Calculator
from desilike.graph import _watched_classes


def _snapping_classes():
    """Return the names of the public desilike calculator classes whose ``snap_flatten`` is not :class:`Calculator`'s, their own or inherited.

    Every module of the package but the tests is imported first, so that every class is defined; except those that need an optional package that is not installed.
    """
    for module_info in pkgutil.walk_packages(desilike.__path__, 'desilike.'):
        if '.tests' not in module_info.name:
            try:
                importlib.import_module(module_info.name)
            except ModuleNotFoundError as exc:
                if exc.name.split('.')[0] == 'desilike': raise
    names, stack = set(), [Calculator]
    while stack:
        for subclass in stack.pop().__subclasses__():
            # The class a calculator wears while a build watches it (`watched_class` in `graph._build_graph`) carries the name of the class it watches.
            if subclass in _watched_classes.values():
                continue
            stack.append(subclass)
            # Classes deployed from emulators (generated, with a `_snap_kind`) are tested in desilike/emulators/tests/test_snap.py, those
            # defined by tests are their own; a private class is a base, run through its public subclasses.
            if (subclass.__module__.startswith('desilike.') and '.tests' not in subclass.__module__ and not subclass.__name__.startswith('_')
                    and '_snap_kind' not in vars(subclass) and subclass.snap_flatten is not Calculator.snap_flatten):
                names.add(subclass.__name__)
    return names


def test_every_class_that_snaps_is_tested_snapped():
    """Each public calculator class with a ``snap_flatten`` (its own or inherited) is in the snap groups that a test asserts form, and runs
    against the unsnapped graph: a new class, or one inheriting a ``snap_flatten``, needs a case in one of these tests."""
    from desilike.theories.tests import test_angular, test_bao, test_full_shape, test_png, test_template
    tested = set(test_bao._SNAP_THEORIES) | set(test_png._SNAP_THEORIES) | set(test_template._TEMPLATES) | set(test_template._EXTRACTORS)
    tested |= {name for _, groups in test_full_shape._SNAP_CASES.values() for name in groups}
    tested |= {name for groups in test_angular._SNAP_GROUPS.values() for name in groups}
    missing = sorted(_snapping_classes() - tested)
    assert not missing, f'no test runs these classes snapped against unsnapped: {missing}'
