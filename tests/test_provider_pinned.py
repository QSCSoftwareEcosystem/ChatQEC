"""TemperaturePinnedClient fixes temperature on every messages.create call."""

from unittest.mock import MagicMock

from chatqec.providers.pinned import TemperaturePinnedClient


def test_every_call_gets_the_pinned_temperature():
    inner = MagicMock()
    client = TemperaturePinnedClient(inner, 0.0)
    client.messages.create(model="m", max_tokens=5, messages=[], temperature=0.7)
    client.messages.create(model="m", max_tokens=5, messages=[])
    temps = [c.kwargs["temperature"] for c in inner.messages.create.call_args_list]
    assert temps == [0.0, 0.0]
