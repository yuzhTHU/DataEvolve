""" 上海 AI Lab 提供的 Intern API Key, 详情参见 https://discovery.intern-ai.org.cn """

import os
from pathlib import Path
from openai import OpenAI
from dotenv import dotenv_values

from .base_api import BaseAPI


class InternAPI(BaseAPI):
    """Text chat client for the Intern Discovery API."""

    def __init__(
        self,
        model: str = "intern-s2",
        *,
        api_key: str | None = None,
        base_url: str = "https://discovery-api.intern-ai.org.cn/v1",
        timeout: float = 120.0,
        temperature: float | None = None,
        max_tokens: int | None = None,
        thinking_mode: bool | None = None,
    ):
        if api_key is None:
            env_file = Path(__file__).resolve().parents[2] / ".env"
            api_key = os.getenv("INTERN_API_KEY") or dotenv_values(env_file).get("INTERN_API_KEY")
        if not api_key or not api_key.strip():
            raise ValueError("Set INTERN_API_KEY in the environment or project .env, or pass api_key.")

        self.model = model
        self.base_url = base_url
        self.api_key = api_key.strip()
        self._timeout = timeout
        self._pid = os.getpid()
        self.client = OpenAI(api_key=self.api_key, base_url=base_url, timeout=timeout)
        self._options = {}
        if temperature is not None:
            self._options["temperature"] = temperature
        if max_tokens is not None:
            self._options["max_tokens"] = max_tokens
        if thinking_mode is not None:
            self._options["extra_body"] = {"chat_template_kwargs": {"enable_thinking": thinking_mode}}

        suffix = self.api_key[-3:] if len(self.api_key) > 3 else ""
        print(f"InternAPI({model}) key ***{suffix}")

    def ask(self, messages: list[dict[str, str]]) -> str:
        return self._complete(messages)

    def ask_json(self, messages: list[dict[str, str]]) -> str:
        return self._complete(messages, response_format={"type": "json_object"})

    def _complete(self, messages, **options) -> str:
        if not messages:
            raise ValueError("messages must contain at least one chat message")
        if self._pid != os.getpid():
            # Metric workers must open their own HTTP connection pool after fork.
            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self._timeout)
            self._pid = os.getpid()
        reply = self.client.chat.completions.create(
            model=self.model, messages=messages, **self._options, **options
        )
        if not reply.choices:
            raise RuntimeError("InternAPI returned no completion choices")
        choice = reply.choices[0]
        text = choice.message.content if choice.message else None
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError(f"InternAPI returned no assistant text (finish_reason={choice.finish_reason})")
        return text
