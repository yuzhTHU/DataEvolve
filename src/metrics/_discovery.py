"""Discover numerical and model-based metrics defined in this package."""

from importlib import import_module
from inspect import getmembers, isfunction
from pkgutil import iter_modules


def report_scope(scope):
    """Override a public metric's default window scope. None marks a helper."""
    def mark(function):
        function.report_scope = scope
        return function
    return mark


def _metric_modules(package, errors):
    yield package
    for info in iter_modules(package.__path__, prefix=package.__name__ + "."):
        name = info.name.rsplit(".", 1)[-1]
        if name in {"report", "utils"} or name.startswith(("_", "test_")):
            continue
        try:
            module = import_module(info.name)
        except ImportError as exc:
            errors[info.name] = str(exc)
            continue
        if info.ispkg:
            yield from _metric_modules(module, errors)
        else:
            yield module


def discover_metrics(errors=None):
    """Group locally defined public functions and record unavailable modules."""
    groups = {"full": {}, "window": {}, "review": {}}
    for module in _metric_modules(import_module(__package__), {} if errors is None else errors):
        for name, function in getmembers(module, isfunction):
            if name.startswith("_") or function.__module__ != module.__name__:
                continue
            scope = getattr(function, "report_scope", "window")
            if scope is not None:
                if name in groups[scope]:
                    raise ValueError(f"Duplicate metric in {scope}: {name}")
                groups[scope][name] = function
    return groups
