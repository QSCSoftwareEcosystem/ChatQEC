"""Does an arXiv id exist? Cached on disk so citation verdicts are reproducible.

Used to tell a real paper a model cites from one it invented. The cache file is committed with
the comparison results; a run never changes a verdict already in it.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

_TOO_MANY_REQUESTS, _SERVER_ERROR = 429, 500
_API = "https://export.arxiv.org/api/query?id_list={}"
_ENTRY_ID = re.compile(r"<entry>.*?<id>https?://arxiv\.org/abs/([^<v]+)", re.DOTALL)


def _fetch(arxiv_id: str, attempts: int = 8, wait_s: float = 3.0) -> str:
    """Query the arXiv API, backing off on rate limits (429), server errors and timeouts.

    arXiv asks API clients to leave about 3 s between requests.
    """
    req = urllib.request.Request(_API.format(arxiv_id), headers={"User-Agent": "chatqec-eval"})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return str(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            retryable = exc.code == _TOO_MANY_REQUESTS or exc.code >= _SERVER_ERROR
            if not retryable or attempt == attempts - 1:
                raise
        except (TimeoutError, urllib.error.URLError):
            if attempt == attempts - 1:
                raise
        time.sleep(wait_s * 2**attempt)
    raise AssertionError("unreachable")


def exists_from_feed(feed: str, arxiv_id: str) -> bool:
    """arXiv answers an unknown id with an entry titled 'Error'; a real one echoes its id."""
    return any(found.strip() == arxiv_id for found in _ENTRY_ID.findall(feed))


class MissingFromCache(LookupError):
    """An arXiv id the cache has no verdict for, met while checking offline."""


def offline_fetch(arxiv_id: str) -> str:
    """A ``fetch`` for checking stored results: never touches the network."""
    raise MissingFromCache(f"arXiv id {arxiv_id} is not in the cache")


def _read(cache: Path) -> dict[str, bool]:
    data: dict[str, bool] = json.loads(cache.read_text()) if cache.exists() else {}
    return data


def cached_checker(cache: Path, fetch: Callable[[str], str] = _fetch) -> Callable[[str], bool]:
    known = _read(cache)

    def exists(arxiv_id: str) -> bool:
        if arxiv_id not in known:
            known.update(_read(cache))  # another process may have looked it up already
        if arxiv_id not in known:
            known[arxiv_id] = exists_from_feed(fetch(arxiv_id), arxiv_id)
            # Merge with what is on disk now, so parallel runs never erase each other's
            # entries, and replace atomically, so a reader never sees half a file.
            merged = {**_read(cache), **known}
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_name(f"{cache.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(dict(sorted(merged.items())), indent=1) + "\n")
            tmp.replace(cache)
        return known[arxiv_id]

    return exists


def corpus_arxiv_ids(registry: Path) -> set[str]:
    ids = set()
    for line in registry.read_text().splitlines():
        sid = str(json.loads(line).get("id", ""))
        if sid.startswith("arxiv:"):
            ids.add(sid.removeprefix("arxiv:"))
    return ids
