"""decoder_compare reports 95% Wilson intervals and which decoders are tied with the best,
so the model repeats the tool's verdict instead of inventing one."""

import pytest

from chatqec_mcp_tools.tools._stats import fisher_two_sided, wilson95
from chatqec_mcp_tools.tools.decoder_compare import (
    DecoderCompareInput,
    DecoderResult,
    _summarize,
    decoder_compare,
)


def _r(name: str, k: int, n: int = 2000, ok: bool = True) -> DecoderResult:
    return DecoderResult(decoder=name, ok=ok, logical_error_rate=k / n, num_errors=k, shots=n)


def test_wilson95_matches_known_values():
    low, high = wilson95(2, 2000)
    assert low == pytest.approx(0.000274, abs=2e-6)
    assert high == pytest.approx(0.003639, abs=2e-6)
    assert wilson95(0, 100)[0] == 0.0


def test_fisher_two_sided():
    assert fisher_two_sided(2, 2000, 3, 2000) == pytest.approx(1.0)
    assert fisher_two_sided(2, 2000, 56, 2000) < 1e-9
    # symmetric in the two groups
    assert fisher_two_sided(5, 1000, 20, 1000) == pytest.approx(fisher_two_sided(20, 1000, 5, 1000))
    # textbook 2x2 table [[1, 9], [11, 3]]: two-sided p = 0.002759
    assert fisher_two_sided(1, 10, 11, 14) == pytest.approx(0.002759, abs=1e-5)


def test_summarize_marks_ties_and_clear_losers():
    results, best, tied, note = _summarize(
        [_r("pymatching", 56), _r("tesseract", 2), _r("cudaq_relay_bp", 3)]
    )
    assert best == "tesseract"
    assert tied == ["cudaq_relay_bp"]
    assert "statistically tied" in note and "pymatching" in note
    by = {r.decoder: r for r in results}
    assert by["tesseract"].wilson_low == pytest.approx(0.000274, abs=2e-6)
    assert by["pymatching"].wilson_high > by["pymatching"].logical_error_rate


def test_summarize_ignores_failed_decoders():
    results, best, tied, _ = _summarize([_r("tesseract", 2), _r("mwpf", 0, ok=False)])
    assert best == "tesseract" and tied == []
    failed = next(r for r in results if r.decoder == "mwpf")
    assert failed.wilson_low == 0.0 and failed.wilson_high == 0.0


def test_decoder_compare_output_carries_intervals_and_ties():
    out = decoder_compare(
        DecoderCompareInput(
            code_family="repetition_code",
            distance=3,
            p=0.05,
            shots=500,
            seed=1,
            decoders=["pymatching"],
        )
    )
    assert out.ok
    r = out.results[0]
    assert r.wilson_low <= r.logical_error_rate <= r.wilson_high
    assert out.tied_with_best == [] and out.comparison
