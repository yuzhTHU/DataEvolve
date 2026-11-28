from abc import ABC, abstractmethod


class BaseAPI(ABC):
    """A synchronous text model used by search and evaluation."""

    @abstractmethod
    def ask(self, messages: list[dict[str, str]]) -> str:
        """Return the assistant's reply to an ordered list of chat messages."""

    def ask_json(self, messages: list[dict[str, str]]) -> str:
        """Request a JSON reply, using ordinary text on clients without a native mode."""
        return self.ask(messages)
