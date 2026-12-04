"""Rebuild the full ChatQEC corpus index from the public source registry.

A clone ships ``sources/registry.jsonl`` (every source's arXiv id, URL, or pinned
GitHub commit) and the canonical wiki, but no third-party text. This script
re-fetches every source from its origin, so nothing copyrighted is redistributed:

* arXiv papers (full LaTeX), blog/vendor/documentation pages, and GitHub docs at
  the recorded commit are downloaded automatically;
* public PDFs (lecture notes) are downloaded automatically;
* book chapters are ingested from your own copies placed in ``--pdf-dir``
  (``--list-pdfs`` prints what to put there).

Run ``uv run chatqec bootstrap`` first (starts Qdrant, indexes the canonical wiki),
then:

    uv run python scripts/rebuild_corpus.py            # everything available
    uv run python scripts/rebuild_corpus.py --list-pdfs

It ingests into a separate working registry (``data/rebuild/registry.jsonl``),
because the committed registry already lists every id, then embeds the new chunks
into the same Qdrant collection. Rerunning resumes: sources already ingested are
skipped. Needs GEMINI_API_KEY for embeddings (well under $1 for the full corpus).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "sources" / "registry.jsonl"
WORK_REGISTRY = ROOT / "data" / "rebuild" / "registry.jsonl"
LOG = ROOT / "logs" / "rebuild_corpus.log"
FIGURE_GPU_MIB = 24000  # the local vision model needs about this much free on GPU 0

# PDFs that are free to download; keyed by the 8-hex prefix of their SHA-256.
PUBLIC_PDFS = {
    "6abdf6cf": "https://www.preskill.caltech.edu/ph229/notes/chap7.pdf",
}

logger = logging.getLogger("rebuild_corpus")


def load_registry(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def notes_field(row: dict[str, Any], key: str) -> str | None:
    """Value of ``key=...`` in a registry row's notes (e.g. pdf=, pages=, paths=)."""
    for part in str(row.get("notes") or "").split():
        if part.startswith(f"{key}="):
            return part.split("=", 1)[1]
    return None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_pdfs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One entry per PDF file the corpus needs (a book file may serve several chapters)."""
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row["type"] != "pdf":
            continue
        sha = str(row.get("content_sha256") or "")
        entry = out.setdefault(
            sha,
            {
                "file": notes_field(row, "pdf") or "",
                "sha256": sha,
                "public_url": PUBLIC_PDFS.get(sha[:8]),
                "chapters": [],
            },
        )
        entry["chapters"].append(f"{row['title']} (pages {notes_field(row, 'pages') or 'all'})")
    return list(out.values())


def find_pdf(
    row: dict[str, Any], pdf_dir: Path, by_hash: dict[str, Path], *, download: bool = True
) -> Path | None:
    """Your copy of a source's PDF: same SHA-256 first, then the recorded file name."""
    sha = str(row.get("content_sha256") or "")
    if sha in by_hash:
        return by_hash[sha]
    named = pdf_dir / (notes_field(row, "pdf") or "")
    if named.is_file():
        logger.warning(
            "%s: %s differs from the indexed file; ingesting it under a new id",
            row["id"],
            named.name,
        )
        return named
    url = PUBLIC_PDFS.get(sha[:8])
    if url and download:
        target = pdf_dir / (notes_field(row, "pdf") or f"{sha[:8]}.pdf")
        logger.info("downloading %s", url)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            target.write_bytes(resp.read())
        return target
    return None


def figures_available() -> bool:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", "0"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
        return int(out.strip().splitlines()[0]) >= FIGURE_GPU_MIB
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return False


def ingest_args(row: dict[str, Any], figs: list[str], pdf: Path | None) -> list[str] | None:
    kind = row["type"]
    if kind == "arxiv":
        return ["--arxiv", row["id"].split(":", 1)[1], "--full-text", *figs]
    if kind == "blog":
        return ["--url", row["url"]]
    if kind == "github":
        repo = row["id"].split(":", 1)[1].split("@", 1)[0]
        args = ["--github", repo, "--commit-sha", notes_field(row, "commit_sha") or ""]
        for p in (notes_field(row, "paths") or "docs").split(","):
            args += ["--github-paths", p]
        return args
    if kind == "pdf" and pdf is not None:
        args = ["--pdf", str(pdf), "--title", row["title"], "--tier", row["authority_tier"], *figs]
        pages = notes_field(row, "pages")
        if pages and pages != "all":
            args += ["--pages", pages]
        if row.get("authors"):
            args += ["--pdf-author", ", ".join(row["authors"])]
        if row.get("license"):
            args += ["--source-license", row["license"]]
        return args
    return None


def run_chatqec(args: list[str], timeout: int) -> bool:
    cmd = ["uv", "run", "chatqec", *args]
    with LOG.open("a") as log:
        log.write(f"$ {' '.join(cmd)}\n")
        log.flush()
        try:
            return (
                subprocess.run(
                    cmd,
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=timeout,
                    check=False,
                ).returncode
                == 0
            )
        except subprocess.TimeoutExpired:
            log.write(f"timed out after {timeout} s\n")
            return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--pdf-dir",
        type=Path,
        default=ROOT / "data" / "pdfs",
        help="folder with your copies of the book PDFs (default: data/pdfs)",
    )
    ap.add_argument(
        "--figures",
        choices=["auto", "on", "off"],
        default="auto",
        help="describe figures with the local vision model (auto: if GPU 0 has room)",
    )
    ap.add_argument("--timeout", type=int, default=2400, help="seconds per source")
    ap.add_argument("--list-pdfs", action="store_true", help="print the PDFs to provide and exit")
    ap.add_argument("--dry-run", action="store_true", help="print the plan without ingesting")
    ap.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="ID",
        help="rebuild only this source id (repeatable)",
    )
    ap.add_argument("--work-registry", type=Path, default=WORK_REGISTRY)
    ap.add_argument("--chunks-dir", type=Path, default=ROOT / "data" / "chunks")
    ap.add_argument("--collection", default="chatqec_chunks")
    opts = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    rows = [
        r
        for r in load_registry(REGISTRY)
        if r.get("status") == "active"
        and r["type"] != "canonical_wiki"
        and (not opts.only or r["id"] in opts.only)
    ]
    if opts.list_pdfs:
        logger.info("Put these files in %s (any file name; matched by SHA-256):", opts.pdf_dir)
        for e in expected_pdfs(rows):
            src = (
                f"downloaded automatically from {e['public_url']}"
                if e["public_url"]
                else "your own copy"
            )
            logger.info("\n  %s  (%s)\n    sha256 %s", e["file"], src, e["sha256"])
            for ch in e["chapters"]:
                logger.info("    - %s", ch)
        return 0

    opts.pdf_dir.mkdir(parents=True, exist_ok=True)
    opts.work_registry.parent.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in load_registry(opts.work_registry)}
    by_hash = {sha256(p): p for p in opts.pdf_dir.glob("*.pdf")}
    use_figs = opts.figures == "on" or (opts.figures == "auto" and figures_available())
    figs = ["--describe-figures"] if use_figs else ["--no-describe-figures"]
    logger.info(
        "%d sources to rebuild, %d already done; figures %s; log %s",
        len(rows),
        len(done),
        "on" if use_figs else "off",
        LOG,
    )

    return rebuild(rows, opts, done, by_hash, figs)


def rebuild(
    rows: list[dict[str, Any]],
    opts: argparse.Namespace,
    done: set[str],
    by_hash: dict[str, Path],
    figs: list[str],
) -> int:
    """Ingest every row not yet done, embed the new chunks, and report."""
    ok, failed, missing = 0, [], []
    for row in rows:
        if row["id"] in done:
            continue
        pdf = (
            find_pdf(row, opts.pdf_dir, by_hash, download=not opts.dry_run)
            if row["type"] == "pdf"
            else None
        )
        args = ingest_args(row, figs, pdf)
        if args is None:
            missing.append(f"{row['title']}: {notes_field(row, 'pdf')}")
            continue
        logger.info("ingest %s", row["id"])
        if opts.dry_run:
            continue
        common = ["--registry", str(opts.work_registry), "--chunks-dir", str(opts.chunks_dir)]
        if run_chatqec(["ingest", *args, *common], opts.timeout):
            ok += 1
        else:
            failed.append(row["id"])

    if not opts.dry_run and ok:
        logger.info("embedding new chunks into Qdrant ...")
        embed = [
            "embed",
            "--all-pending",
            "--registry",
            str(opts.work_registry),
            "--chunks-dir",
            str(opts.chunks_dir),
            "--collection",
            opts.collection,
        ]
        if not run_chatqec(embed, 7200):
            logger.error("embedding failed; see %s and rerun this script", LOG)
            return 1
    logger.info("ingested %d, failed %d, skipped (no PDF) %d", ok, len(failed), len(missing))
    for sid in failed:
        logger.info("  failed: %s (rerun to retry; see %s)", sid, LOG)
    for m in missing:
        logger.info("  no PDF: %s (put your copy in %s and rerun)", m, opts.pdf_dir)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
