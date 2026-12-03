"""Write or verify the manifest of a compare run (ChatQEC versus the bare model).

    uv run python scripts/check_api_compare.py --write eval/results/api_compare_<stamp>
    uv run python scripts/check_api_compare.py eval/results/api_compare_<stamp>

--write records, for every result file, its sha256, provenance header essentials and summary.
Without --write it checks that:
  1. every file still has the recorded sha256 (nothing edited after the run),
  2. every file finished all items and has no errored rows,
  3. each header names the model the file claims and its provider's pinned temperature
     (EXPECTED_TEMPERATURE), every verdict comes from one judge per answering model, never
     the answering model itself, and no verdict is still pending (a deferred-judge run
     graded by `bench rescore --judge-model`),
  4. rescoring the stored answers (replaying the stored judge verdicts) reproduces every
     row's score, so the numbers follow from the saved answers and the current scorer.
     arXiv existence verdicts come from the committed eval/compare/arxiv_exists.json; an id
     missing from it fails the check unless --online is given (which then caches it).
It then prints the pass rate per config and category as mean [min, max] over repeats.
No model is called.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from chatqec.eval.benchmarks.arxiv_check import MissingFromCache, cached_checker, offline_fetch
from chatqec.eval.benchmarks.cli import ARXIV_CACHE, _bench
from chatqec.eval.benchmarks.compare import PENDING, CompareBench, ReplayJudge
from chatqec.eval.benchmarks.run import load_rows, rescore_rows, summarize

logger = logging.getLogger(__name__)
MANIFEST = "manifest.json"
NAME = re.compile(r"compare_(bare|chatqec)_(.+)_r(\d+)\.jsonl$")
CATEGORIES = ("computation", "literature", "abstain", "definition", "knowledge")
# Claude at 0; Gemini 3 at Google's recommended 1.0 (lower values can degrade it).
# Local models run at their served default (no pinned temperature).
EXPECTED_TEMPERATURE = {"anthropic": 0.0, "gemini": 1.0, "local": None}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _files(run_dir: Path) -> list[Path]:
    files = sorted(p for p in run_dir.glob("compare_*_r*.jsonl") if NAME.search(p.name))
    if not files:
        raise SystemExit(f"no compare_*_r*.jsonl files in {run_dir}")
    return files


def _entry(path: Path) -> dict[str, Any]:
    header, rows = load_rows(path)
    system, model, repeat = NAME.search(path.name).groups()  # type: ignore[union-attr]
    settings = header.get("settings", {})
    return {
        "file": path.name,
        "sha256": _sha256(path),
        "system": system,
        "model": model,
        "repeat": int(repeat),
        "chatqec_commit": header.get("chatqec", {}).get("commit"),
        "chatqec_dirty": header.get("chatqec", {}).get("dirty"),
        "tools_commit": header.get("tools", {}).get("commit"),
        "gold_sha256": (header.get("gold") or {}).get("sha256"),
        "benchmark": settings.get("benchmark", "compare"),
        "provider": settings.get("provider"),
        "temperature": settings.get("temperature"),
        # the grader of the stored verdicts: the rescore judge when a run was regraded
        "judge_model": header.get("rescore_judge") or settings.get("judge_model"),
        "role_models": settings.get("role_models"),
        "tool_timeout_s": settings.get("tool_timeout_s"),
        # Errored rows asked again (bench run --retry-errors); the replaced rows stay in the header.
        "retries": [
            {"utc": r["utc"], "ids": r["ids"], "tool_timeout_s": r.get("tool_timeout_s")}
            for r in header.get("retries", [])
        ],
        "summary": summarize(rows),
    }


def _problems(path: Path, entry: dict[str, Any], n_items: int) -> list[str]:
    _, rows = load_rows(path)
    out = []
    if len(rows) != n_items:
        out.append(f"{len(rows)} of {n_items} items")
    errored = [r["id"] for r in rows if r.get("error")]
    if errored:
        out.append(f"{len(errored)} errored rows: {errored[:3]}")
    roles = entry["role_models"] or {}
    answering = roles.get("answer") or roles.get("synthesizer")
    if answering != entry["model"]:
        out.append(f"header answering model {answering} is not {entry['model']}")
    expected = EXPECTED_TEMPERATURE.get(entry["provider"])
    if entry["provider"] not in EXPECTED_TEMPERATURE or entry["temperature"] != expected:
        out.append(f"temperature {entry['temperature']}, not {expected} for {entry['provider']}")
    if entry["judge_model"] in (None, "", "deferred", entry["model"]):
        out.append(f"judge {entry['judge_model']!r} cannot grade {entry['model']}")
    pending = [r["id"] for r in rows if (r.get("score") or {}).get("judge") == PENDING]
    if pending:
        out.append(f"{len(pending)} verdicts pending: {pending[:3]}")
    return out


def _rescore_mismatches(path: Path, benchmark: str, online: bool) -> list[str]:
    bench, _ = _bench(benchmark, None)  # same construction as `chatqec eval bench rescore`
    assert isinstance(bench, CompareBench)
    if not online:  # verdicts come from the committed cache only; no network
        bench._exists = cached_checker(ARXIV_CACHE, fetch=offline_fetch)
    _, stored = load_rows(path)
    bench._judge = ReplayJudge.from_rows(stored, bench)
    bench._judge_model = "replay"
    _, again = rescore_rows(bench, path)
    return [a["id"] for a, b in zip(stored, again, strict=True) if a["score"] != b["score"]]


def _table(entries: list[dict[str, Any]], run_dir: Path) -> None:
    by_config: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)
    for e in entries:
        _, rows = load_rows(run_dir / e["file"])
        rates = {"all": e["summary"]["passed"]}
        for cat in CATEGORIES:
            cat_rows = [r for r in rows if r["score"].get("category") == cat]
            if cat_rows:
                rates[cat] = sum(bool(r["score"].get("passed")) for r in cat_rows) / len(cat_rows)
        by_config[(e["model"], e["system"])].append(rates)
    cols = ("all", *CATEGORIES)
    print("model / system".ljust(30) + "".join(c.rjust(22) for c in cols))
    for (model, system), reps in sorted(by_config.items()):
        cells = []
        for c in cols:
            vals = [r[c] for r in reps if c in r]
            cells.append(
                f"{100 * statistics.mean(vals):.0f}% [{100 * min(vals):.0f},{100 * max(vals):.0f}]"
                if vals
                else "-"
            )
        print(f"{model} / {system} (n={len(reps)})".ljust(30) + "".join(x.rjust(22) for x in cells))


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--write", action="store_true", help="write the manifest instead of checking")
    ap.add_argument(
        "--online",
        action="store_true",
        help=f"look up arXiv ids missing from {ARXIV_CACHE.name} (default: fail on them)",
    )
    args = ap.parse_args()
    files = _files(args.run_dir)
    manifest_path = args.run_dir / MANIFEST

    if args.write:
        entries = [_entry(p) for p in files]
        manifest_path.write_text(json.dumps({"files": entries}, indent=2) + "\n")
        logger.info("wrote %s (%d files)", manifest_path, len(entries))
    entries = json.loads(manifest_path.read_text())["files"]
    recorded = {e["file"] for e in entries}
    present = {p.name for p in files}
    failures = [f"{f}: listed in the manifest but missing" for f in recorded - present]
    failures += [f"{f}: present but not in the manifest" for f in present - recorded]

    n_items = max(e["summary"]["n"] for e in entries)
    judges: dict[str, set[str]] = defaultdict(set)
    for e in entries:
        judges[e["model"]].add(e["judge_model"])
    failures += [f"{m}: more than one judge {sorted(j)}" for m, j in judges.items() if len(j) > 1]
    if len({e.get("benchmark", "compare") for e in entries}) != 1:
        failures.append("files from more than one benchmark")
    intact = []
    for e in entries:
        path = args.run_dir / e["file"]
        if not path.exists():
            continue
        if _sha256(path) != e["sha256"]:  # edited after the run: nothing else in it counts
            failures.append(f"{e['file']}: sha256 differs from the manifest")
            continue
        intact.append(e)
        failures += [f"{e['file']}: {p}" for p in _problems(path, e, n_items)]
        try:
            changed = _rescore_mismatches(path, e.get("benchmark", "compare"), args.online)
        except MissingFromCache as exc:
            failures.append(f"{e['file']}: {exc} (rerun once with --online, commit the cache)")
            continue
        failures += [f"{e['file']}: rescoring changes {i}" for i in changed]

    _table(intact, args.run_dir)
    if failures:
        logger.error("FAILED %d checks:\n  %s", len(failures), "\n  ".join(failures))
        return 1
    logger.info("OK: %d files verified (hashes, completeness, headers, rescoring)", len(entries))
    return 0


if __name__ == "__main__":
    sys.exit(main())
