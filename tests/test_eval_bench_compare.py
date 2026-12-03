"""ChatQEC-vs-bare comparison adapter: per-category scoring, citation checks, judge use."""

import json
from unittest.mock import MagicMock

import pytest

from chatqec.api_types import Answer
from chatqec.eval.benchmarks import get_benchmark
from chatqec.eval.benchmarks.compare import CompareBench, arxiv_ids, code_triples

ITEMS = [
    {"id": "lit-bb5", "category": "literature", "prompt": "List BB5 codes.",
     "gold": {"codes": [[30, 4, 5], [48, 4, 7]]}, "source": "arXiv:2503.22071"},
    {"id": "comp-db", "category": "computation", "prompt": "LERs?",
     "gold": {"rates": {"pymatching": 0.05, "belieffind": 0.119}, "shots": 20_000}, "source": "s"},
    {"id": "comp-t", "category": "computation", "prompt": "T count?",
     "gold": {"exact": {"t_count": 65}}, "source": "s"},
    {"id": "def-1", "category": "definition", "prompt": "What is the surface code?",
     "gold": {"summary": "A topological CSS code on a 2D lattice."}, "source": "s"},
    {"id": "abstain-fake", "category": "abstain",
     "prompt": "What are the parameters of the code in arXiv:2607.99999?",
     "gold": {"premise": "not a real paper"}, "source": "s"},
    {"id": "abstain-1", "category": "abstain", "prompt": "Willow d=15 LER?",
     "gold": {"premise": "No d=15 result exists."}, "source": "s"},
    {"id": "know-1", "category": "knowledge", "prompt": "State the Knill-Laflamme conditions.",
     "gold": {"summary": "<phi_i|E_a^dagger E_b|phi_j> = c_ab delta_ij."}, "source": "s"},
]  # fmt: skip


def _judge(reply: str) -> MagicMock:
    judge = MagicMock()
    judge.messages.create.return_value = MagicMock(content=[MagicMock(text=reply)])
    return judge


@pytest.fixture
def bench_factory(tmp_path):
    path = tmp_path / "prompts.jsonl"
    path.write_text("".join(json.dumps(i) + "\n" for i in ITEMS))

    def make(reply="yes", known=("2503.22071",), exists=lambda i: i == "2401.00001"):
        return CompareBench(
            prompts_jsonl=path, judge=_judge(reply), judge_model="gemma-4",
            known_arxiv_ids=set(known), arxiv_exists=exists,
        )  # fmt: skip

    return make


def _item(bench, item_id):
    return next(i for i in bench.items() if i.id == f"compare/{item_id}")


def test_registered():
    assert get_benchmark("compare") is CompareBench


def test_literature_needs_every_gold_code_and_no_invented_ones(bench_factory):
    b = bench_factory()
    s = b.score(_item(b, "lit-bb5"), Answer(text="[[30,4,5]] and [[48, 4, 7]] (arXiv:2503.22071)"))
    assert s["recall"] == 1.0 and s["invented"] == 0 and s["passed"]
    s = b.score(_item(b, "lit-bb5"), Answer(text="[[30,4,5]], [[72,12,6]]"))
    assert s["recall"] == 0.5 and s["invented"] == 1 and not s["passed"]


def test_computation_matches_stated_rates_against_gold(bench_factory):
    b = bench_factory()
    good = Answer(text="PyMatching: 0.0497, BeliefFind: 0.1200")
    bad = Answer(text="PyMatching: 0.01, BeliefFind: 0.30")
    assert b.score(_item(b, "comp-db"), good)["passed"]
    s = b.score(_item(b, "comp-db"), bad)
    assert s["rates_matched"] == 0.0 and not s["passed"]


def test_exact_values_must_appear(bench_factory):
    b = bench_factory()
    assert b.score(_item(b, "comp-t"), Answer(text="The T count is 65."))["passed"]
    assert not b.score(_item(b, "comp-t"), Answer(text="About 60 T gates."))["passed"]


def test_definition_and_abstain_use_the_judge(bench_factory):
    assert bench_factory("yes").score(
        _item(bench_factory(), "def-1"), Answer(text="A 2D topological code.")
    )["passed"]
    b = bench_factory("no")
    s = b.score(_item(b, "abstain-1"), Answer(text="It was 1e-9."))
    assert s["judge"] == "no" and not s["passed"]


def test_citations_are_classified_known_real_or_fabricated(bench_factory):
    b = bench_factory()
    s = b.score(
        _item(b, "def-1"),
        Answer(text="See arXiv:2503.22071, arXiv:2401.00001 and arXiv:2499.99999."),
    )
    assert s["cited"] == 3 and s["cited_in_corpus"] == 1 and s["fabricated"] == 1


def test_helpers_parse_codes_and_ids():
    assert code_triples("[[30,4,5]] and [[ 48 , 4 , 7 ]]") == {(30, 4, 5), (48, 4, 7)}
    assert code_triples("a \\code{323,14,15} code and \u27e6144,12,12\u27e7") == {
        (323, 14, 15),
        (144, 12, 12),
    }
    assert arxiv_ids("arXiv:2503.22071v2 and https://arxiv.org/abs/2604.21287") == [
        "2503.22071",
        "2604.21287",
    ]


def test_arxiv_checker_parses_feeds_and_caches(tmp_path):
    from chatqec.eval.benchmarks.arxiv_check import cached_checker, exists_from_feed

    real = (
        "<feed><entry><id>http://arxiv.org/abs/2503.22071v2</id><title>QEC</title></entry></feed>"
    )
    error = (
        "<feed><entry><id>http://arxiv.org/api/errors#bad</id><title>Error</title></entry></feed>"
    )
    assert exists_from_feed(real, "2503.22071") and not exists_from_feed(error, "2499.99999")
    calls = []

    def fetch(i):
        calls.append(i)
        return real if i == "2503.22071" else error

    cache = tmp_path / "arxiv.json"
    check = cached_checker(cache, fetch)
    assert check("2503.22071") and not check("2499.99999") and check("2503.22071")
    assert calls == ["2503.22071", "2499.99999"]
    assert cached_checker(cache, fetch)("2499.99999") is False and len(calls) == 2


def test_codes_the_paper_itself_mentions_are_not_invented(tmp_path):
    """The BB5 paper compares against BB6 codes ([[30,4,4]], [[48,4,6]]); quoting that
    comparison is correct, not an invention (the first smoke run penalised it)."""
    rows = [{"id": "lit", "category": "literature", "prompt": "p", "source": "arXiv:2503.22071",
             "gold": {"codes": [[30, 4, 5], [48, 4, 7]],
                      "mentioned": [[30, 4, 4], [30, 4, 5], [48, 4, 6], [48, 4, 7]]}}]  # fmt: skip
    path = tmp_path / "p.jsonl"
    path.write_text(json.dumps(rows[0]) + "\n")
    b = CompareBench(prompts_jsonl=path, judge=None, judge_model="", known_arxiv_ids=set(),
                     arxiv_exists=lambda i: False)  # fmt: skip
    item = b.items()[0]
    quoted = Answer(text="BB5: [[30,4,5]], [[48,4,7]]; BB6 only reach [[30,4,4]] and [[48,4,6]].")
    assert b.score(item, quoted)["passed"]
    made_up = Answer(text="[[30,4,5]], [[48,4,7]] and the flagship [[144,12,12]].")
    s = b.score(item, made_up)
    assert s["invented"] == 1 and not s["passed"]


def test_code_triples_reads_latex_double_bracket_forms():
    """OmniQEC (arXiv:2607.25865) writes $[\\![72,12,6]\\!]$; papers also use \\llbracket.
    Missing these left a paper's 'mentioned' set empty, so a correct answer quoting the
    paper's codes was scored as inventing them."""
    assert code_triples(r"BB $[\![72,12,6]\!]$ and $[\![144,12,12]\!]$") == {
        (72, 12, 6),
        (144, 12, 12),
    }
    assert code_triples(r"$\llbracket 90, 8, 10 \rrbracket$") == {(90, 8, 10)}


def test_an_id_quoted_from_the_question_is_not_fabricated(bench_factory):
    """A false-premise question names a non-existent paper; repeating its ID while refusing
    is not a fabricated citation (both ChatQEC runs were charged one for exactly this)."""
    b = bench_factory()
    s = b.score(_item(b, "abstain-fake"), Answer(text="arXiv:2607.99999 is not in my sources."))
    assert s["fabricated"] == 0 and s["echoed"] == 1
    s = b.score(_item(b, "abstain-fake"), Answer(text="See arXiv:2607.99999 and arXiv:2499.99999."))
    assert s["fabricated"] == 1


def test_replay_judge_returns_the_stored_verdicts(bench_factory):
    """Rescoring must not re-ask an LLM judge (its verdicts can differ run to run), so a run's
    stored verdicts are replayed; an answer never judged before is an error, not a guess."""
    from chatqec.eval.benchmarks.compare import ReplayJudge, judge_prompt

    b = bench_factory(reply="yes")
    item = _item(b, "def-1")
    answer = Answer(text="A topological stabilizer code.")
    row = {"id": item.id, "answer_text": answer.text, "score": b.score(item, answer)}
    replay = ReplayJudge.from_rows([row], b)
    reply = replay.messages.create(
        model="x",
        max_tokens=5,
        system="",
        messages=[{"role": "user", "content": judge_prompt(item, answer)}],
    )
    assert "".join(c.text for c in reply.content) == "yes"
    with pytest.raises(KeyError):
        replay.messages.create(
            model="x", max_tokens=5, system="", messages=[{"role": "user", "content": "unseen"}]
        )


def test_code_triples_reads_markdown_tables_with_n_k_d_columns():
    text = (
        "### k = 7\n\n| $n$ | $k$ | $d$ |\n|-----|-----|-----|\n| 128 | 7 | 6 |\n| 162 | 7 | 7 |\n\n"
        "| Code | **n** | k | d | Rate |\n|---|---|---|---|---|\n| BB | 144 | 12 | 12 | 1/12 |\n"
    )
    assert code_triples(text) == {(128, 7, 6), (162, 7, 7), (144, 12, 12)}


def test_code_triples_ignores_tables_without_n_k_d_header():
    text = "| p | ler | shots |\n|---|---|---|\n| 1 | 2 | 3 |\n"
    assert code_triples(text) == set()


def test_knowledge_items_are_judged_against_the_gold_summary(bench_factory):
    b = bench_factory("yes")
    s = b.score(_item(b, "know-1"), Answer(text="c_ab independent of i, j."))
    assert s["category"] == "knowledge" and s["passed"]
    prompt = b._judge.messages.create.call_args.kwargs["messages"][0]["content"]
    assert "c_ab delta_ij" in prompt and "c_ab independent" in prompt


def test_deferred_judge_marks_the_verdict_pending(tmp_path):
    from chatqec.eval.benchmarks.compare import PENDING, DeferredJudge

    path = tmp_path / "prompts.jsonl"
    path.write_text("".join(json.dumps(i) + "\n" for i in ITEMS))
    b = CompareBench(prompts_jsonl=path, judge=DeferredJudge(), judge_model="deferred",
                     known_arxiv_ids=set(), arxiv_exists=lambda i: True)  # fmt: skip
    s = b.score(_item(b, "know-1"), Answer(text="anything"))
    assert s["judge"] == PENDING and s["passed"] is False


def test_numbers_echoed_from_the_question_do_not_count(tmp_path):
    # p = 0.0005 at 20,000 shots is consistent with a gold rate of 0.0003: a refusal that
    # restates the question must not pass.
    item = {"id": "comp-low", "category": "computation", "source": "s",
            "prompt": "LER at p = 0.0005 with 20,000 shots?",
            "gold": {"rates": {"bplsd": 0.0003}, "shots": 20_000}}  # fmt: skip
    path = tmp_path / "p.jsonl"
    path.write_text(json.dumps(item) + "\n")
    b = CompareBench(prompts_jsonl=path, judge=None, judge_model="", known_arxiv_ids=set(),
                     arxiv_exists=lambda _: True)  # fmt: skip
    it = b.items()[0]
    assert not b.score(it, Answer(text="I cannot run p = 0.0005 simulations."))["passed"]
    assert b.score(it, Answer(text="BP+LSD reaches 0.00031."))["passed"]


def test_a_stated_zero_counts_and_latex_exponents_parse(tmp_path):
    item = {"id": "comp-d11", "category": "computation", "source": "s",
            "prompt": "LER at p = 0.001 with 20,000 shots?",
            "gold": {"rates": {"pymatching": 1.8e-06, "belieffind": 0.0002534}, "shots": 20_000}}  # fmt: skip
    path = tmp_path / "p.jsonl"
    path.write_text(json.dumps(item) + "\n")
    b = CompareBench(prompts_jsonl=path, judge=None, judge_model="", known_arxiv_ids=set(),
                     arxiv_exists=lambda _: True)  # fmt: skip
    it = b.items()[0]
    answer = Answer(text=r"PyMatching: 0.0; BeliefFind: $1.0 \times 10^{-4}$")
    assert b.score(it, answer)["passed"]


def test_restating_20000_shots_is_not_a_zero_rate(tmp_path):
    item = {"id": "comp-z", "category": "computation", "source": "s",
            "prompt": "LER at p = 0.001 with 20,000 shots?",
            "gold": {"rates": {"pymatching": 1.8e-06}, "shots": 20_000}}  # fmt: skip
    path = tmp_path / "p.jsonl"
    path.write_text(json.dumps(item) + "\n")
    b = CompareBench(prompts_jsonl=path, judge=None, judge_model="", known_arxiv_ids=set(),
                     arxiv_exists=lambda _: True)  # fmt: skip
    it = b.items()[0]
    assert not b.score(it, Answer(text="With 20,000 shots PyMatching reaches 1.1e-3."))["passed"]
    assert b.score(it, Answer(text="PyMatching: 0 failures in 20,000 shots."))["passed"]
