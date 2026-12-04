"""Write the paper's result tables as LaTeX, straight from the run files (no typed numbers).

    uv run python scripts/make_paper_tables.py 6ac52ba22379cb285b6dc6d7/tables

Writes:
  bench.tex    decoder-bench (shipped and audited gold) and FTPrimitiveBench, per model
  compare.tex  ChatQEC versus the same model without retrieval or tools, by category
  numbers.tex  \\newcommand macros for the comparison numbers quoted in the text
  sources.txt  which run file each column came from (for docs/benchmarks/REPRODUCE.md)

The paper \\input{}s these. Re-run after any rescore; every number traces to a file below.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

from chatqec.eval.benchmarks.run import summarize

logger = logging.getLogger(__name__)
REPO = Path(__file__).resolve().parent.parent
R = REPO / "eval/results"
MODELS = {"muse-glimmer": "Muse", "gemma-4": "Gemma"}

DB = {m: R / f"decoder-bench_{m}_20261104_173715.jsonl" for m in MODELS}
DB_AUDITED = {m: R / f"decoder-bench_{m}_20261104_173715.audited.jsonl" for m in MODELS}
FTPB = {
    "muse-glimmer": R / "ft-primitive-bench_muse-glimmer_20261105_153626.jsonl",
    "gemma-4": R / "ft-primitive-bench_gemma-4_20261105_222146.jsonl",
}
CMP = {
    (system, m): R / f"compare_{system}_{m}_20261105_222146.rescored.jsonl"
    for system in ("chatqec", "bare")
    for m in MODELS
}
# API models: three repeats each (scripts/run_api_compare.sh); cells are means over repeats.
API_RUN = R / "api_compare_20261202_115139"
API_MODELS = {"claude-sonnet-4-6": "Claude", "gemini-3.1-pro-preview": "Gemini"}
API_REPEATS = (1, 2, 3)
CMP_API = {
    (system, m): [API_RUN / f"compare_{system}_{m}_r{r}.jsonl" for r in API_REPEATS]
    for system in ("chatqec", "bare")
    for m in API_MODELS
}
# The 71 compare-extra items: all four models, three repeats (scripts/run_compare_extra.sh).
EXTRA_RUN = R / "compare_extra_20261202_164315"
CMP_EXTRA = {
    (system, m): [EXTRA_RUN / f"compare_{system}_{m}_r{r}.jsonl" for r in API_REPEATS]
    for system in ("chatqec", "bare")
    for m in {**MODELS, **API_MODELS}
}
CATEGORIES = [
    ("computation", "Computation"),
    ("literature", "Literature"),
    ("abstain", "Should refuse"),
    ("definition", "Definition"),
    ("knowledge", "Knowledge"),
]


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text().splitlines()[1:] if x.strip()]


def _mean(rows: list[dict[str, Any]], key: str) -> float | None:
    """The same aggregate `chatqec eval bench report` prints: boolean scores are rates over all
    rows (a row that errored, e.g. a tool timeout, counts as not passed / not routed); the
    numeric and ranking scores are means over the rows where they apply."""
    return summarize(rows)[key]


def _pct(x: float | None) -> str:
    return "--" if x is None else f"{100 * x:.0f}\\%"


def bench_table() -> str:
    db = {m: _rows(DB[m]) for m in MODELS}
    dba = {m: _rows(DB_AUDITED[m]) for m in MODELS}
    ft = {m: _rows(FTPB[m]) for m in MODELS}
    lines = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r" & \multicolumn{2}{c}{decoder-bench} & \multicolumn{2}{c}{FTPrimitiveBench} \\",
        r" & Muse & Gemma & Muse & Gemma \\",
        r"\midrule",
    ]
    specs = [
        ("Routed", "routed", db, ft),
        ("Args exact", "args_exact", db, ft),
        ("Numeric (published)", "numeric_in_ci", db, ft),
        ("Numeric (re-run)", "numeric_in_ci", dba, None),
        ("Ranking", "ranking_agreement", db, None),
        ("Passed", "passed", dba, ft),
    ]
    for label, key, left, right in specs:
        cells = [_pct(_mean(left[m], key)) for m in MODELS]
        cells += [_pct(_mean(right[m], key)) if right else "--" for m in MODELS]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    n_db, n_ft = len(db["muse-glimmer"]), len(ft["muse-glimmer"])
    errs = [sum(1 for r in rows if r.get("error")) for rows in (*db.values(), *ft.values())]
    lines += [r"\midrule", f"Items & {n_db} & {n_db} & {n_ft} & {n_ft}" + r" \\"]
    lines += ["Errored items & " + " & ".join(str(e) for e in errs) + r" \\"]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Items passed per category, the total, and invented codes and fabricated ids."""
    out = {cat: 0 for cat, _ in CATEGORIES}
    for r in rows:
        out[r["meta"]["category"]] += bool(r["score"].get("passed"))
    out["total"] = sum(bool(r["score"].get("passed")) for r in rows)
    out["invented"] = sum(int(r["score"].get("invented") or 0) for r in rows)
    out["fabricated"] = sum(int(r["score"].get("fabricated") or 0) for r in rows)
    return out


def _num(values: list[int]) -> str:
    """One run: the count. Several: the mean, to one decimal unless it is whole."""
    mean = sum(values) / len(values)
    return f"{mean:.0f}" if mean == int(mean) else f"{mean:.1f}"


def compare_table() -> str:
    """A ChatQEC block and a bare-model block, one row per model; API rows are means over their repeats, with the
    total's range across repeats in small type. A row that errored counts as not passed."""
    runs = _compare_runs()
    n_items = {cat: 0 for cat, _ in CATEGORIES}
    for r in runs[("chatqec", next(iter(MODELS)))][0]:
        n_items[r["meta"]["category"]] += 1
    cols = [cat for cat, _ in CATEGORIES] + ["total", "invented", "fabricated"]
    heads = ["Comp.", "Lit.", "Refuse", "Def.", "Know.", "Total", "Inv.", "Fab."]
    sizes = [f"({n_items[c]})" for c, _ in CATEGORIES] + [f"({sum(n_items.values())})", "", ""]
    lines = [
        r"\begin{tabular}{l" + "c" * len(cols) + "}",
        r"\toprule",
        "Model & " + " & ".join(heads) + r" \\",
        " & " + " & ".join(sizes) + r" \\",
    ]
    names = {**MODELS, **API_MODELS}
    for system, label in (("chatqec", "ChatQEC"), ("bare", "Bare model")):
        lines += [r"\midrule", rf"\multicolumn{{{len(cols) + 1}}}{{l}}{{\emph{{{label}}}}} \\"]
        for m, name in names.items():
            counts = [_counts(rows) for rows in runs[(system, m)]]
            cells = [_num([c[col] for c in counts]) for col in cols]
            totals = [c["total"] for c in counts]
            if len(counts) > 1:  # show the spread across repeats on the total
                cells[cols.index("total")] += f" {{\\scriptsize({min(totals)}--{max(totals)})}}"
            lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _compare_runs() -> dict[tuple[str, str], list[list[dict[str, Any]]]]:
    """Per (system, model), three runs over all 98 items: repeat r of the 27-item set plus
    repeat r of the 71 compare-extra items. Muse and Gemma ran the 27 items once, so each of
    their repeats reuses that run."""
    base = {
        **{k: [_rows(p)] * len(API_REPEATS) for k, p in CMP.items()},
        **{k: [_rows(p) for p in ps] for k, ps in CMP_API.items()},
    }
    return {
        k: [a + _rows(e) for a, e in zip(base[k], CMP_EXTRA[k], strict=True)] for k in CMP_EXTRA
    }


def numbers_tex() -> str:
    """Macros for numbers the text quotes, e.g. \\cmpClaudeChatqecTotal, so prose cannot drift
    from the table. Means over repeats for the API models, as in the table."""
    names = {**MODELS, **API_MODELS}
    lines = ["% Written by scripts/make_paper_tables.py; do not edit."]
    runs_by_key = _compare_runs()
    first = next(iter(runs_by_key.values()))[0]
    lines.append(rf"\newcommand{{\cmpItems}}{{{len(first)}}}")
    for cat, _ in CATEGORIES:
        n = sum(r["meta"]["category"] == cat for r in first)
        lines.append(rf"\newcommand{{\cmpItems{cat.capitalize()}}}{{{n}}}")
    # Percent of all items passed, lowest and highest model mean, per system (abstract, conclusion).
    for system in ("chatqec", "bare"):
        pcts = [
            100 * sum(_counts(rows)["total"] for rows in runs) / len(runs) / len(first)
            for (sys_, _m), runs in runs_by_key.items()
            if sys_ == system
        ]
        for edge, value in (("Min", min(pcts)), ("Max", max(pcts))):
            lines.append(rf"\newcommand{{\cmp{system.capitalize()}Pct{edge}}}{{{value:.0f}}}")
    for (system, m), runs in runs_by_key.items():
        counts = [_counts(rows) for rows in runs]
        for col in ("total", "invented", "fabricated", "computation", "abstain", "knowledge"):
            macro = f"cmp{names[m]}{system.capitalize()}{col.capitalize()}"
            lines.append(rf"\newcommand{{\{macro}}}{{{_num([c[col] for c in counts])}}}")
    return "\n".join(lines) + "\n"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "6ac52ba22379cb285b6dc6d7/tables"
    out.mkdir(parents=True, exist_ok=True)
    (out / "bench.tex").write_text(bench_table())
    (out / "compare.tex").write_text(compare_table())
    (out / "numbers.tex").write_text(numbers_tex())
    api_files = [p for ps in [*CMP_API.values(), *CMP_EXTRA.values()] for p in ps]
    used = [*DB.values(), *DB_AUDITED.values(), *FTPB.values(), *CMP.values(), *api_files]
    (out / "sources.txt").write_text("".join(f"{p.relative_to(REPO)}\n" for p in used))
    logger.info("wrote %s/{bench,compare,numbers}.tex from %d run files", out, len(used))


if __name__ == "__main__":
    main()
