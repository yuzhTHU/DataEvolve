from .base_api import BaseAPI
from .intern_api import InternAPI

_APIS = {InternAPI.__name__: InternAPI}


def load_api(name: str) -> type[BaseAPI]:
    """Look up a client class by its registered name."""
    if name not in _APIS:
        raise ValueError(f"Unknown API {name!r}. Available clients: {', '.join(_APIS)}")
    return _APIS[name]


__all__ = ["BaseAPI", "InternAPI", "load_api"]
