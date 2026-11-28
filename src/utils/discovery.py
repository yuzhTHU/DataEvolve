"""Discover public functions defined by a package and its importable modules."""

from importlib import import_module
from inspect import getmembers, isfunction
from pkgutil import iter_modules


def public_functions(module, *, skip=(), errors=None):
    """Yield locally defined (name, function) pairs, skipping private and test modules."""
    for name, function in getmembers(module, isfunction):
        if not name.startswith("_") and function.__module__ == module.__name__:
            yield name, function

    for info in iter_modules(getattr(module, "__path__", ()), prefix=module.__name__ + "."):
        name = info.name.rsplit(".", 1)[-1]
        if name in skip or name in {"test", "tests"} or name.startswith(("_", "test_")):
            continue
        try:
            child = import_module(info.name)
        except ImportError as exc:
            if errors is not None:
                errors[info.name] = str(exc)
            continue
        yield from public_functions(child, skip=skip, errors=errors)
