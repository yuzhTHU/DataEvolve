from abc import ABC, abstractmethod


class BaseAPI(ABC):
    """A synchronous text model used by search and evaluation."""

    @abstractmethod
    def ask(self, messages: list[dict[str, str]]) -> str:
        """Return the assistant's reply to an ordered list of chat messages."""
