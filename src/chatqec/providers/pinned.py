"""Pin sampling temperature on an Anthropic-shaped client (evaluation runs)."""

from __future__ import annotations

from typing import Any


class _PinnedMessages:
    def __init__(self, messages: Any, temperature: float) -> None:
        self._messages = messages
        self._temperature = temperature

    def create(self, **kwargs: Any) -> Any:
        kwargs["temperature"] = self._temperature  # overrides any per-call value
        return self._messages.create(**kwargs)


class TemperaturePinnedClient:
    """Wraps ``client.messages.create`` so every call uses one fixed temperature."""

    def __init__(self, client: Any, temperature: float) -> None:
        self._client = client
        self.temperature = temperature
        self.messages = _PinnedMessages(client.messages, temperature)
