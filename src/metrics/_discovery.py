"""Discover numerical and model-based metrics defined in this package."""

from importlib import import_module

from ..utils.discovery import public_functions


def report_scope(scope):
    """Override a public metric's default window scope. None marks a helper."""
    def mark(function):
        function.report_scope = scope
        return function
    return mark


def discover_metrics(errors=None):
    """Group locally defined public functions and record unavailable modules."""
    groups = {"full": {}, "window": {}, "review": {}}
    for name, function in public_functions(import_module(__package__), skip={"report", "utils"}, errors=errors):
        scope = getattr(function, "report_scope", "window")
        if scope is not None:
            if name in groups[scope]:
                raise ValueError(f"Duplicate metric in {scope}: {name}")
            groups[scope][name] = function
    return groups
