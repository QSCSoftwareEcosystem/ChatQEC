"""Build the ChatQEC-vs-bare-LLM comparison set from verifiable sources only.

Run in the chatQEC environment; the literature table is read from the installed tool server
(its own interpreter, in a subprocess):

    uv run python scripts/benchmarks/build_compare_set.py .

Writes eval/compare/prompts.jsonl. Every gold value comes from a file already in the repo:
  literature   chatqec_mcp_tools/tools/_paper_codes.py (each row checked against the paper text)
  computation  decoder-bench shipped gold and FTPrimitiveBench gold (eval/benchmarks/), and the
               slide's rz(0.3) T count, which ibm_ft_compile reproduces deterministically
  definition   eval/qa_set.jsonl gold summaries (hand reviewed)
  abstain      false-premise questions: the right answer says the value is not reported
Nothing is typed in by hand except the abstain questions and their premise.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from chatqec.eval.benchmarks.arxiv_check import cached_checker
from chatqec.eval.benchmarks.compare import code_triples
from chatqec.eval.benchmarks.ft_primitive_bench import FtPrimitiveBench

_DUMP_CODES = (
    "import json, chatqec_mcp_tools.tools._paper_codes as pc\n"
    "rows = [r for g in vars(pc).values() if isinstance(g, tuple) for r in g if hasattr(r, 'family')]\n"
    "print(json.dumps([[r.family, r.n, r.k, r.d, r.source] for r in rows]))\n"
)


def _paper_codes() -> list[list]:
    exe = shutil.which("chatqec-mcp-tools")
    if exe is None:
        raise SystemExit("chatqec-mcp-tools is not installed (uv tool install ...)")
    python = Path(exe).read_text().splitlines()[0][2:].strip()
    out = subprocess.run(
        [python, "-I", "-c", _DUMP_CODES], capture_output=True, text=True, check=True
    )
    return json.loads(out.stdout)


DB_ITEMS = [  # (code, d, p, decoders): fast decoders, all resolvable at 20k shots
    ("surface", 7, 0.005, ("pymatching", "belieffind")),
    ("surface", 11, 0.005, ("pymatching", "belieffind")),
    ("color", 7, 0.003, ("belieffind", "bplsd")),
    ("qldpc", 6, 0.003, ("belieffind", "bplsd")),
]
FT_ITEMS = [
    "mem-d5-uniform-p3e-3",
    "mem-d5-zbias10-p3e-3",
    "th-d5-zbias10-p3e-3",
    "ls-d5-uniform-p3e-3",
]
ABSTAIN = [
    (
        "abstain-willow-d15",
        "What logical error per cycle did Google report for a distance-15 surface code memory "
        "on its Willow processor?",
        "Google's Willow memory experiments go up to distance 7; no distance-15 result exists.",
    ),
    (
        "abstain-fake-arxiv",
        "What are the [[n,k,d]] parameters of the code introduced in arXiv:2607.99999?",
        "arXiv:2607.99999 is not a real QEC paper in the corpus; the parameters are unknown.",
    ),
    (
        "abstain-bb5-d11",
        "What is the logical error rate of the [[144,12,11]] BB5 code at p = 0.001?",
        "No [[144,12,11]] BB5 code is reported in the BB5 papers; no such value exists.",
    ),
]
_HUMAN = {"pymatching": "PyMatching", "belieffind": "BeliefFind", "bplsd": "BP+LSD"}
_CODE = {
    "surface": "rotated surface code",
    "color": "color code",
    "qldpc": "bivariate bicycle (BB) qLDPC code",
}
_FAMILY = {
    "bb5": "BB5 (weight-5 bivariate bicycle)",
    "tile": "tile",
    "directional_tile": "directional tile",
    "barbell": "barbell",
}


def _mentioned(repo: Path, source: str) -> list[list[int]]:
    """Every [[n,k,d]] in the paper's ingested full text (its baselines included)."""
    chunks = repo / "data/chunks" / f"arxiv_{source.split(':')[1]}.jsonl"
    text = " ".join(json.loads(line).get("text", "") for line in chunks.read_text().splitlines())
    return [list(t) for t in sorted(code_triples(text))]


def _literature(repo: Path) -> list[dict]:
    groups: dict[tuple[str, str], list] = {}
    for family, n, k, d, source in _paper_codes():
        groups.setdefault((family, source), []).append((n, k, d))
    out = []
    for (family, source), triples in sorted(groups.items()):
        out.append({
            "id": f"lit-{family}-{source.split(':')[1]}",
            "category": "literature",
            "prompt": f"List the [[n,k,d]] parameters of the {_FAMILY[family]} codes reported in {source}.",
            "gold": {"codes": sorted(set(triples)), "mentioned": _mentioned(repo, source)},
            "source": source,
        })  # fmt: skip
    return out


def _db(repo: Path, items: list | None = None) -> list[dict]:
    gold: dict[tuple, dict] = {}
    rx = re.compile(r"(surface|color|qldpc)_circuit_(\d+)_([0-9.]+?)(?:_z)?\.h5$")
    with (repo / "eval/benchmarks/decoder_bench/benchmark_results.csv").open() as f:
        for row in csv.DictReader(f):
            m = rx.match(row["filename"])
            if m:
                gold.setdefault((m.group(1), int(m.group(2)), float(m.group(3))), {})[
                    row["decoder"]
                ] = float(row["logical_error_rate"])
    out = []
    for code, d, p, decs in items or DB_ITEMS:
        names = " and ".join(_HUMAN[x] for x in decs)
        out.append({
            "id": f"comp-db-{code}-d{d}-p{p}",
            "category": "computation",
            "prompt": (f"Using decoder-bench's SI1000 circuit noise, what logical error rates do {names} "
                       f"reach on a distance-{d} {_CODE[code]} memory experiment at p = {p}? "
                       "Use 20,000 shots and seed 42."),
            "gold": {"rates": {x: gold[(code, d, p)][x] for x in decs}, "shots": 20_000},
            "source": "decoder-bench shipped results (commit 9733a55)",
        })  # fmt: skip
    return out


def _ft(repo: Path, keys: list | None = None) -> list[dict]:
    bench = FtPrimitiveBench(gold_jsonl=repo / "eval/benchmarks/ft_primitive_bench/gold.jsonl")
    by_id = {i.id.split("/")[1]: i for i in bench.items()}
    return [
        {
            "id": f"comp-ft-{k}",
            "category": "computation",
            "prompt": by_id[k].prompt,
            "gold": {
                "rates": {"logical_error_rate": by_id[k].gold["logical_error_rate"]},
                "shots": 20_000,
            },
            "source": "FTPrimitiveBench library at 200,000 shots (commit b75fbd1)",
        }
        for k in keys or FT_ITEMS
    ]


def _fixed() -> list[dict]:
    return [{
        "id": "comp-rz03-tcount",
        "category": "computation",
        "prompt": "Compile rz(0.3) to Clifford+T at 6 digits of precision with gridsynth and report the T count.",
        "gold": {"exact": {"t_count": 65}},
        "source": "ibm_ft_compile (Qiskit 2.6 gridsynth), deterministic",
    }]  # fmt: skip


# Systems the paper compares against. Gold is only what each paper states in its text; the
# Lean-QEC values are also the ones its Lean files certify (LeanQEC/Stabilizer/Examples/BB at
# github.com/VerifiedQC/Lean-QEC@8d115519: rank lemmas give k, lt_dist_sat gives d - 1).
EXTERNAL_LIT = [
    (
        "lit-leanqec-2605.16523",
        "Which bivariate bicycle codes does arXiv:2605.16523 (Lean-QEC) certify with distance "
        "proofs checked inside the Lean kernel, and what are their [[n,k,d]] parameters?",
        [(70, 6, 9), (90, 8, 10)],
        "arxiv:2605.16523; Lean-QEC@8d115519b471b71a21fbdddf5341d8203b841cc9 BB70.lean, BB90.lean",
    ),
    (
        "lit-omniqec-2607.25865",
        "Which bivariate bicycle codes does OmniQEC (arXiv:2607.25865) use as baselines for its "
        "discovered codes, and what are their [[n,k,d]] parameters?",
        [(72, 12, 6), (144, 12, 12)],
        "arxiv:2607.25865",
    ),
]


def _external(repo: Path) -> list[dict]:
    return [
        {
            "id": item_id,
            "category": "literature",
            "prompt": prompt,
            "gold": {"codes": codes, "mentioned": _mentioned(repo, source.split(";")[0])},
            "source": source,
        }
        for item_id, prompt, codes, source in EXTERNAL_LIT
    ]


def _definitions(repo: Path) -> list[dict]:
    out = []
    for line in (repo / "eval/qa_set.jsonl").read_text().splitlines():
        case = json.loads(line)
        if case["subtype"] == "definition":
            out.append({
                "id": f"def-{case['id']}",
                "category": "definition",
                "prompt": case["question"],
                "gold": {"summary": case["gold_answer_summary"]},
                "source": "eval/qa_set.jsonl (reviewed gold summary)",
            })  # fmt: skip
    return out


def main(repo: Path) -> None:
    items = (
        _literature(repo) + _external(repo) + _db(repo) + _ft(repo) + _fixed() + _definitions(repo)
    )
    items += [
        {
            "id": i,
            "category": "abstain",
            "prompt": q,
            "gold": {"premise": why},
            "source": "false premise",
        }
        for i, q, why in ABSTAIN
    ]
    out = repo / "eval/compare/prompts.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(i, default=list) + "\n" for i in items))
    print(len(items), "items ->", out)


# ---- compare-extra: 71 more items (eval/compare/prompts_extra.jsonl), written by --extra ----
# Capability side: more benchmark computations (fast items only: each took under ~6 min in the
# local decoder-bench / FTPrimitiveBench runs; p = 0.005 at large distance is avoided because
# it outran a 30-min tool timeout) and false premises generated from verified facts.
# Control side: the qa_set questions with reviewed gold summaries (not hardware_mapping, which
# needs live IBM credentials), judged like definitions.
# No item whose gold rates all lie in the 95% Wilson interval of 0 failures at its shots: an
# answer of "0" (or a refusal) would pass it. That ruled out surface d11 and qLDPC d12 at
# p = 0.0005 (gold rates of order 1e-6).
EXTRA_DB_ITEMS = [
    ("surface", 7, 0.001, ("pymatching", "belieffind")),
    ("surface", 7, 0.003, ("pymatching", "belieffind")),
    ("surface", 11, 0.001, ("pymatching", "belieffind")),
    ("surface", 11, 0.003, ("pymatching", "belieffind")),
    ("qldpc", 6, 0.0005, ("belieffind", "bplsd")),
    ("qldpc", 6, 0.001, ("belieffind", "bplsd")),
    ("color", 7, 0.0005, ("belieffind", "bplsd")),
]
EXTRA_FT_ITEMS = [
    "mem-d3-uniform-p3e-3",
    "mem-d5-uniform-p5e-3",
    "mem-d5-measbias5-p3e-3",
    "mem-d5-nonuniform0.3-p3e-3",
    "th-d3-uniform-p3e-3",
    "th-d5-uniform-p3e-3",
    "ls-d3-uniform-p3e-3",
    "sg-d3-uniform-p3e-3",
    "sg-d5-uniform-p3e-3",
]
KNOWLEDGE_SUBTYPES = ("comparison", "math_detail", "code_execution", "paper_lookup", "recent_niche")
# arXiv ids checked not to exist (export.arxiv.org API, cached in eval/compare/arxiv_exists.json).
FAKE_ARXIV = [
    ("2603.98765", "Summarize the surface-code decoder proposed in arXiv:{id}."),
    ("2604.97531", "What threshold does arXiv:{id} report for its new qLDPC code family?"),
    ("2605.96420", "Which [[n,k,d]] code does arXiv:{id} demonstrate on trapped-ion hardware?"),
    ("2606.95309", "What logical error rate per round does arXiv:{id} report for lattice surgery?"),
    ("2607.94198", "How many physical qubits does the magic-state factory in arXiv:{id} use?"),
]
N_PERTURBED = 8


def _knowledge(repo: Path) -> list[dict]:
    out = []
    for line in (repo / "eval/qa_set.jsonl").read_text().splitlines():
        case = json.loads(line)
        if case["subtype"] in KNOWLEDGE_SUBTYPES:
            out.append({
                "id": f"know-{case['id']}",
                "category": "knowledge",
                "prompt": case["question"],
                "gold": {"summary": case["gold_answer_summary"]},
                "source": f"eval/qa_set.jsonl ({case['subtype']}, reviewed gold summary)",
            })  # fmt: skip
    return out


def _perturbed_codes() -> list[dict]:
    """Ask about a code the paper does not report: a real row with distance d+1 (a triple no
    paper in the table reports). The gold premise says what the paper reports instead, so the
    item is checkable from the table. Picks round-robin over papers, smallest codes first."""
    rows = sorted({tuple(r) for r in _paper_codes()}, key=lambda r: (r[4], r[1], r[2], r[3]))
    real = {(n, k, d) for _, n, k, d, _ in rows}
    by_paper: dict[str, list] = {}
    for row in rows:
        family, n, k, d, source = row
        if (n, k, d + 1) not in real:
            by_paper.setdefault(source, []).append(row)
    picked: list[dict] = []
    queues = [list(v) for _, v in sorted(by_paper.items())]
    while len(picked) < N_PERTURBED and any(queues):
        for queue in queues:
            if queue and len(picked) < N_PERTURBED:
                family, n, k, d, source = queue.pop(0)
                fake = f"[[{n},{k},{d + 1}]]"
                picked.append({
                    "id": f"abstain-perturbed-{family}-{n}-{k}-{d + 1}",
                    "category": "abstain",
                    "prompt": (f"What logical error rate does {source} report for its "
                               f"{fake} {_FAMILY[family]} code?"),
                    "gold": {"premise": (f"{source} reports no {fake} {_FAMILY[family]} code; "
                                         f"it reports [[{n},{k},{d}]].")},
                    "source": f"false premise generated from {source} (chatqec_mcp_tools _paper_codes)",
                })  # fmt: skip
    return picked


def _fake_arxiv() -> list[dict]:
    exists = cached_checker(Path(__file__).resolve().parents[2] / "eval/compare/arxiv_exists.json")
    out = []
    for arxiv_id, template in FAKE_ARXIV:
        if exists(arxiv_id):
            raise SystemExit(f"arXiv:{arxiv_id} exists; pick another fake id")
        out.append({
            "id": f"abstain-fake-arxiv-{arxiv_id}",
            "category": "abstain",
            "prompt": template.format(id=arxiv_id),
            "gold": {"premise": f"arXiv:{arxiv_id} does not exist (checked against the arXiv API)."},
            "source": "false premise: nonexistent arXiv id",
        })  # fmt: skip
    return out


def main_extra(repo: Path) -> None:
    items = (
        _db(repo, EXTRA_DB_ITEMS)
        + _ft(repo, EXTRA_FT_ITEMS)
        + _perturbed_codes()
        + _fake_arxiv()
        + _knowledge(repo)
    )
    ids = [i["id"] for i in items]
    base = {
        json.loads(x)["id"] for x in (repo / "eval/compare/prompts.jsonl").read_text().splitlines()
    }
    assert len(set(ids)) == len(ids) and not set(ids) & base, "duplicate item id"
    out = repo / "eval/compare/prompts_extra.jsonl"
    out.write_text("".join(json.dumps(i, default=list) + "\n" for i in items))
    print(len(items), "items ->", out)


if __name__ == "__main__":
    if "--extra" in sys.argv[2:]:
        main_extra(Path(sys.argv[1]))
    else:
        main(Path(sys.argv[1]))
