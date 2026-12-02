"""cached_checker: arXiv existence verdicts cached on disk, safe for parallel runs."""

import json

import pytest

from chatqec.eval.benchmarks.arxiv_check import cached_checker

_FEED = "<entry><id>http://arxiv.org/abs/{}v1</id></entry>"


def _fetch(arxiv_id: str) -> str:
    return _FEED.format(arxiv_id)


def test_two_parallel_checkers_do_not_erase_each_others_entries(tmp_path):
    cache = tmp_path / "arxiv_exists.json"
    a = cached_checker(cache, fetch=_fetch)  # both load the (empty) cache first,
    b = cached_checker(cache, fetch=_fetch)  # like two bench processes started together
    assert a("2401.00001") and b("2401.00002")
    assert json.loads(cache.read_text()) == {"2401.00001": True, "2401.00002": True}


def test_offline_checker_never_fetches_and_names_the_missing_id(tmp_path):
    from chatqec.eval.benchmarks.arxiv_check import MissingFromCache, offline_fetch

    cache = tmp_path / "arxiv_exists.json"
    cache.write_text(json.dumps({"2401.00001": True}))
    check = cached_checker(cache, fetch=offline_fetch)
    assert check("2401.00001") is True
    with pytest.raises(MissingFromCache, match=r"2401\.99999"):
        check("2401.99999")


def test_fetch_backs_off_on_rate_limit_then_succeeds(monkeypatch):
    import io
    import urllib.error

    from chatqec.eval.benchmarks import arxiv_check

    calls = []

    def fake_urlopen(req, timeout):
        calls.append(req.full_url)
        if len(calls) < 3:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many", {}, io.BytesIO())
        return io.BytesIO(_FEED.format("2401.00001").encode())

    monkeypatch.setattr(arxiv_check.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(arxiv_check.time, "sleep", lambda s: None)
    assert "2401.00001" in arxiv_check._fetch("2401.00001")
    assert len(calls) == 3
