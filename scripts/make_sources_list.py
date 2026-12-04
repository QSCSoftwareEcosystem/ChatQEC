"""Write sources/INGESTED.md: a human-readable list of every source in the registry.

Run after each ingest: uv run python scripts/make_sources_list.py
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "sources" / "registry.jsonl"
OUT = ROOT / "sources" / "INGESTED.md"

ORDER = ["arxiv", "pdf", "github", "blog", "canonical_wiki"]
HEADINGS = {
    "arxiv": "arXiv papers",
    "pdf": "Book chapters and PDFs",
    "github": "GitHub documentation",
    "blog": "Blog and vendor pages",
    "canonical_wiki": "Canonical wiki pages",
}


def _authors(row: dict) -> str:
    names = row.get("authors") or []
    if not names:
        return ""
    first = str(names[0]).split()[-1]
    return first + (" et al." if len(names) > 1 else "")


def main() -> None:
    rows = [json.loads(line) for line in REGISTRY.read_text().splitlines() if line.strip()]
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row.get("type", "other")].append(row)
    chunks = sum(int(r.get("chunk_count") or 0) for r in rows)
    lines = [
        "# Ingested sources",
        "",
        "Generated from `sources/registry.jsonl` by `scripts/make_sources_list.py`; do not edit.",
        "",
        f"{len(rows)} sources, {chunks:,} chunks.",
        "",
    ]
    for kind in ORDER + sorted(set(groups) - set(ORDER)):
        items = groups.get(kind)
        if not items:
            continue
        items.sort(key=lambda r: (str(r.get("year") or ""), r.get("id", "")))
        lines += [f"## {HEADINGS.get(kind, kind)} ({len(items)})", ""]
        lines += ["| Year | ID | Title | Authors | Chunks |", "|---|---|---|---|---|"]
        for r in items:
            title = str(r.get("title") or "").replace("|", "/")
            lines.append(
                f"| {r.get('year') or ''} | `{r['id']}` | {title} | {_authors(r)} "
                f"| {r.get('chunk_count') or 0} |"
            )
        lines.append("")
    OUT.write_text("\n".join(lines))
    print(f"wrote {OUT} ({len(rows)} sources)")


if __name__ == "__main__":
    main()
