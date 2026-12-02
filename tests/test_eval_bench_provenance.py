"""Provenance header: real values where available, 'unavailable' where not, never a guess."""

from pathlib import Path

from chatqec.eval.benchmarks import provenance as prov

REPO = Path(__file__).resolve().parent.parent


def test_collect_records_commits_hashes_and_settings(tmp_path):
    pins = REPO / "eval/benchmarks/pins.yaml"
    gold = REPO / "eval/benchmarks/decoder_bench/benchmark_results.csv"
    p = prov.collect(
        chatqec_repo=REPO, tools_repo=tmp_path, pins=pins, gold=gold,
        model="muse-glimmer", model_url=None, settings={"seed": 42},
    )  # fmt: skip
    assert len(p["chatqec"]["commit"]) == 40
    assert p["tools"]["commit"] == prov.UNAVAILABLE  # tmp_path is not a git repo
    assert p["gold"]["sha256"] == prov.sha256_file(gold) and len(p["pins_sha256"]) == 64
    assert p["model"] == "muse-glimmer" and p["served_model"] == prov.UNAVAILABLE
    assert p["settings"] == {"seed": 42}


def test_served_model_is_unavailable_when_nothing_listens():
    assert prov.served_model("http://127.0.0.1:9/v1") == prov.UNAVAILABLE


def test_git_state_lists_the_dirty_files(tmp_path):
    import subprocess

    from chatqec.eval.benchmarks.provenance import git_state

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "a.txt").write_text("1")
    git("add", "a.txt")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    assert git_state(tmp_path)["dirty_files"] == []
    (tmp_path / "a.txt").write_text("2")
    (tmp_path / "b.txt").write_text("new")
    state = git_state(tmp_path)
    assert state["dirty"] is True
    assert state["dirty_files"] == ["a.txt", "b.txt"]
