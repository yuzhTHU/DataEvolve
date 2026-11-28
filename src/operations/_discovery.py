"""Find composable activity-matrix transforms for preprocessing searches."""

from importlib import import_module
from inspect import Parameter, signature

from ..utils.discovery import public_functions


def operation_helper(function):
    """Keep a public helper importable while omitting it from search plans."""
    function._operation_helper = True
    return function


def discover_operations(errors=None):
    """Find transforms called as operation(data, **parameters) in public modules."""
    operations = {}
    for name, function in public_functions(import_module(__package__), skip={"utils"}, errors=errors):
        if getattr(function, "_operation_helper", False):
            continue
        params = list(signature(function).parameters.values())
        if not params or params[0].kind not in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD):
            continue
        if any(p.kind == Parameter.POSITIONAL_ONLY and p.default is Parameter.empty for p in params[1:]):
            continue
        if name in operations:
            raise ValueError(f"Duplicate operation {name!r} in {operations[name].__module__} and {function.__module__}")
        operations[name] = function
    return operations
