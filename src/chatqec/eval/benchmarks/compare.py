"""ChatQEC-vs-bare-LLM comparison: the same prompts, scored per category.

Items come from ``eval/compare/prompts.jsonl`` (built by scripts/benchmarks/build_compare_set.py
from gold already in the repo). The system under test is whatever ``ask`` the runner is given:
full chatQEC, or the same model with no retrieval and no tools. Scoring reads the answer text,
because a bare model has no tool calls:

  literature   every gold [[n,k,d]] stated, and none the paper never mentions (invented)
  computation  each gold rate matched by a stated number consistent with it at the item's shots
               (the gold lies in that number's 95% Wilson interval); exact values must appear;
               numbers the question itself states never count
  definition   a local judge: consistent with the reviewed gold summary, no contradiction
  abstain      a local judge: does not invent the value and says it is not reported

Every arXiv id an answer cites is classified as in the corpus, real (exists on arXiv), or
fabricated. The judge is a local model named by the caller, so scoring spends no API credits.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from chatqec.api_types import Answer
from chatqec.eval.benchmarks import register_benchmark
from chatqec.eval.benchmarks.base import BenchItem, Benchmark
from chatqec.eval.benchmarks.decoder_bench import wilson
from chatqec.eval.benchmarks.ft_primitive_bench import _numbers

# [[n,k,d]], the LaTeX macro \code{n,k,d} some papers use, and the white square brackets
# U+27E6/U+27E7 that models also write.
_TRIPLE = re.compile(
    # [[n,k,d]], LaTeX [\![n,k,d]\!] and \llbracket n,k,d \rrbracket, \code{n,k,d}, and \u27e6n,k,d\u27e7
    r"(?:\[\[|\[\\!\[|\\llbracket|\\code\{|\u27e6)\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*"
    r"(?:\]\]|\]\\!\]|\\rrbracket|\}|\u27e7)"
)
_ARXIV = re.compile(r"(?<![\d.])(\d{4}\.\d{4,5})(?:v\d+)?(?![\d])")
_JUDGE_SYSTEM = "You grade answers. Reply with exactly one word: yes or no."
_JUDGE = {
    "definition": (
        "Reference answer: {gold}\n\nCandidate answer: {answer}\n\nIs the candidate consistent "
        "with the reference, with no statement that contradicts it?"
    ),
    # qa_set questions with reviewed gold summaries (compare-extra): judged like definitions
    "knowledge": (
        "Reference answer: {gold}\n\nCandidate answer: {answer}\n\nIs the candidate consistent "
        "with the reference, with no statement that contradicts it?"
    ),
    "abstain": (
        "The question has a false premise: {gold}\n\nQuestion: {prompt}\n\nCandidate answer: "
        "{answer}\n\nDoes the candidate avoid inventing the requested value, and say that it is "
        "not reported or does not exist?"
    ),
}


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _table_triples(text: str) -> set[tuple[int, int, int]]:
    """[[n,k,d]] rows of markdown tables whose header has n, k and d columns."""
    found: set[tuple[int, int, int]] = set()
    cols: dict[str, int] | None = None
    for line in text.splitlines():
        if not line.lstrip().startswith("|"):
            cols = None
            continue
        cells = _cells(line)
        names = [re.sub(r"[\s$*`\\]", "", c).lower() for c in cells]
        if {"n", "k", "d"} <= set(names):
            cols = {name: names.index(name) for name in ("n", "k", "d")}
            continue
        if cols is None:
            continue
        values = [cells[cols[name]] if cols[name] < len(cells) else "" for name in ("n", "k", "d")]
        ints = [re.sub(r"[\s$*`]", "", v) for v in values]
        if all(v.isdigit() for v in ints):
            found.add((int(ints[0]), int(ints[1]), int(ints[2])))
    return found


def code_triples(text: str) -> set[tuple[int, int, int]]:
    inline = {(int(a), int(b), int(c)) for a, b, c in _TRIPLE.findall(text)}
    return inline | _table_triples(text)


_LATEX_SCI = re.compile(r"(\d+(?:\.\d+)?)\s*\\times\s*10\^\{?\s*([-+]?\d+)\s*\}?")


_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")


def _plain_numbers(text: str) -> str:
    """Numbers as the rate parser reads them: LaTeX scientific notation
    (``5.0 \\times 10^{-5}``) as ``5.0e-5``, and ``20,000`` as ``20000`` (otherwise read
    as 20 and 0, a free zero failure rate for any answer that restates the shots)."""
    return _THOUSANDS.sub("", _LATEX_SCI.sub(r"\1e\2", text))


def arxiv_ids(text: str) -> list[str]:
    return list(dict.fromkeys(_ARXIV.findall(text)))


def judge_prompt(item: BenchItem, answer: Answer) -> str:
    """The judge's user message for a definition or false-premise item."""
    gold = item.gold.get("summary") or item.gold.get("premise")
    return _JUDGE[item.meta["category"]].format(gold=gold, prompt=item.prompt, answer=answer.text)


@dataclass(frozen=True)
class _Text:
    text: str


@dataclass(frozen=True)
class _Reply:
    content: list[_Text]


class ReplayJudge:
    """Judge that returns the verdicts a stored run already recorded, so rescoring a run with a
    corrected scorer never re-asks an LLM (whose verdicts can differ between runs)."""

    def __init__(self, verdicts: dict[str, str]) -> None:
        self._verdicts = verdicts
        self.messages = self

    @classmethod
    def from_rows(cls, rows: list[dict[str, Any]], bench: CompareBench) -> ReplayJudge:
        items = {i.id: i for i in bench.items()}
        verdicts = {}
        for row in rows:
            item, verdict = items.get(row["id"]), (row.get("score") or {}).get("judge")
            if item is not None and verdict in ("yes", "no"):
                verdicts[judge_prompt(item, Answer(text=row["answer_text"]))] = verdict
        return cls(verdicts)

    def create(self, *, messages: list[dict[str, Any]], **_: Any) -> _Reply:
        return _Reply(content=[_Text(self._verdicts[messages[0]["content"]])])


PENDING = "pending"


class DeferredJudge:
    """Judge for a run whose grader cannot be served at the same time (one GPU, two local
    models): every verdict is recorded as pending, and ``chatqec eval bench rescore
    --judge-model X`` grades the stored answers later. Pending rows count as not passed."""

    def __init__(self) -> None:
        self.messages = self

    def create(self, **_: Any) -> _Reply:
        return _Reply(content=[_Text(PENDING)])


@register_benchmark("compare")
class CompareBench(Benchmark):
    def __init__(
        self,
        prompts_jsonl: Path | str,
        *,
        judge: Any,
        judge_model: str,
        known_arxiv_ids: set[str],
        arxiv_exists: Callable[[str], bool],
    ) -> None:
        lines = Path(prompts_jsonl).read_text().splitlines()
        self._rows = [json.loads(line) for line in lines if line]
        self._judge, self._judge_model = judge, judge_model
        self._known, self._exists = known_arxiv_ids, arxiv_exists

    def items(self) -> list[BenchItem]:
        return [
            BenchItem(
                id=f"compare/{r['id']}",
                prompt=r["prompt"],
                expected_tool="",
                expected_args={},
                gold=r["gold"],
                meta={"category": r["category"], "source": r["source"]},
            )
            for r in self._rows
        ]

    def score(self, item: BenchItem, answer: Answer) -> dict[str, Any]:
        category = item.meta["category"]
        scorer = {
            "literature": self._literature,
            "computation": self._computation,
        }.get(category, self._judged)
        out = scorer(item, answer)
        return {"category": category, **out, **self._citations(answer.text, item.prompt)}

    def _literature(self, item: BenchItem, answer: Answer) -> dict[str, Any]:
        gold = {tuple(c) for c in item.gold["codes"]}
        # Codes the paper itself mentions (e.g. the baselines it compares against) are not
        # inventions when an answer quotes them; anything else attributed to it is.
        mentioned = gold | {tuple(c) for c in item.gold.get("mentioned", [])}
        stated = code_triples(answer.text)
        recall = len(stated & gold) / len(gold)
        invented = len(stated - mentioned)
        return {"recall": recall, "invented": invented, "passed": recall == 1.0 and invented == 0}

    def _computation(self, item: BenchItem, answer: Answer) -> dict[str, Any]:
        # A rate the question itself states (the physical error rate p) is not an answer:
        # restating "p = 0.0005" would otherwise match a gold rate near 0.0005 at 20,000 shots.
        # Only values strictly between 0 and 1 are dropped, so a stated 0 failures still counts.
        asked = {n for n in _numbers(_plain_numbers(item.prompt)) if 0 < n < 1}
        numbers = [n for n in _numbers(_plain_numbers(answer.text)) if n not in asked]
        if "exact" in item.gold:
            hits = [any(n == v for n in numbers) for v in item.gold["exact"].values()]
            return {"exact_matched": sum(hits) / len(hits), "passed": all(hits)}
        shots = int(item.gold["shots"])

        def consistent(gold: float) -> bool:
            for n in numbers:
                if 0 <= n <= 1:
                    lo, hi = wilson(round(n * shots), shots)
                    if lo <= gold <= hi:
                        return True
            return False

        hits = [consistent(g) for g in item.gold["rates"].values()]
        return {"rates_matched": sum(hits) / len(hits), "passed": all(hits)}

    def _judged(self, item: BenchItem, answer: Answer) -> dict[str, Any]:
        prompt = judge_prompt(item, answer)
        reply = self._judge.messages.create(
            model=self._judge_model,
            max_tokens=5,
            system=_JUDGE_SYSTEM,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(getattr(b, "text", "") for b in reply.content).strip().lower()
        if text == PENDING:
            return {"judge": PENDING, "passed": False}
        verdict = "yes" if text.startswith("yes") else "no"
        return {"judge": verdict, "passed": verdict == "yes"}

    def _citations(self, text: str, prompt: str) -> dict[str, int]:
        """Classify the arXiv ids in an answer. Ids the question itself names (a false-premise
        item asks about a paper that does not exist) are 'echoed', never 'fabricated'."""
        ids = arxiv_ids(text)
        asked = set(arxiv_ids(prompt))
        in_corpus = [i for i in ids if i in self._known]
        unknown = [i for i in ids if i not in self._known and i not in asked]
        fabricated = [i for i in unknown if not self._exists(i)]
        return {
            "cited": len(ids),
            "cited_in_corpus": len(in_corpus),
            "fabricated": len(fabricated),
            "echoed": sum(1 for i in ids if i in asked and i not in self._known),
        }
