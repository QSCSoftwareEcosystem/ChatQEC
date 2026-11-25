"""The Streamlit app wires the MCP/Stim server from CHATQEC_MCP_SERVER."""

import pytest

pytest.importorskip("streamlit")


def test_build_bot_passes_mcp_server_from_env(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        "chatqec_app.utils._build_chatqec", lambda **kw: captured.update(kw) or "bot"
    )
    monkeypatch.setenv("CHATQEC_MCP_SERVER", "chatqec-mcp-tools")

    from chatqec_app.utils import _build_bot

    _build_bot()
    assert captured["mcp_server"] == "chatqec-mcp-tools"


def test_build_bot_no_mcp_server_when_env_unset(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        "chatqec_app.utils._build_chatqec", lambda **kw: captured.update(kw) or "bot"
    )
    monkeypatch.delenv("CHATQEC_MCP_SERVER", raising=False)

    from chatqec_app.utils import _build_bot

    _build_bot()
    assert captured["mcp_server"] is None


def test_build_bot_loads_dotenv(monkeypatch):
    # Streamlit doesn't go through the CLI's main(), so the app must load .env
    # itself or provider keys (GEMINI_API_KEY, ...) are missing.
    calls = []
    monkeypatch.setattr(
        "chatqec_app.utils.load_dotenv", lambda *a, **k: calls.append(True), raising=False
    )
    monkeypatch.setattr("chatqec_app.utils._build_chatqec", lambda **kw: "bot")

    from chatqec_app.utils import _build_bot

    _build_bot()
    assert calls == [True]


# --------------------------------------------------------------------------- #
# per-IP question limit
# --------------------------------------------------------------------------- #


def test_rate_limit_key_is_the_client_ip_and_localhost_is_one_client():
    from chatqec_app.utils import rate_limit_key

    assert rate_limit_key("10.1.2.3") == "10.1.2.3"
    assert rate_limit_key("2001:db8::1") == "2001:db8::1"
    assert rate_limit_key(None) == "localhost"


def test_reloading_does_not_reset_the_count(tmp_path):
    """Two sessions from one IP share the limit; another IP has its own."""
    from datetime import UTC, datetime

    from chatqec.guards.rate_limit import LimitExceeded, RateLimiter
    from chatqec_app.utils import rate_limit_key

    rl = RateLimiter(db_path=tmp_path / "g.db", limits={"ask": (2, "day")})
    now = datetime(2026, 11, 25, tzinfo=UTC)
    rl.check_and_record(rate_limit_key("10.0.0.5"), action="ask", now=now)  # first tab
    rl.check_and_record(rate_limit_key("10.0.0.5"), action="ask", now=now)  # after reload
    with pytest.raises(LimitExceeded):
        rl.check_and_record(rate_limit_key("10.0.0.5"), action="ask", now=now)
    rl.check_and_record(rate_limit_key("10.0.0.6"), action="ask", now=now)


@pytest.mark.parametrize(("value", "expected"), [(None, 20), ("50", 50), ("0", 1), ("x", 20)])
def test_daily_question_limit_from_env(monkeypatch, value, expected):
    from chatqec_app.utils import daily_question_limit

    if value is None:
        monkeypatch.delenv("CHATQEC_DAILY_QUESTION_LIMIT", raising=False)
    else:
        monkeypatch.setenv("CHATQEC_DAILY_QUESTION_LIMIT", value)
    assert daily_question_limit() == expected
