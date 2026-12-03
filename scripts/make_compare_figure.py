"""Draw the paper's ChatQEC-versus-bare figure straight from the run files.

    uv run python scripts/make_compare_figure.py 6ac52ba22379cb285b6dc6d7/figures/compare.pdf

Per category and in total: the share of the 98 items passed by each model without retrieval or
tools (hollow marker, left) and with ChatQEC (filled, right), side by side so equal scores stay
visible. Every model has three runs (Muse and Gemma reuse their one run of the first 27 items);
markers are means, with min-max bars across runs. The run files are the ones
scripts/make_paper_tables.py reads; a row that errored counts as failed.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from make_paper_tables import (
    API_MODELS,
    CATEGORIES,
    MODELS,
    REPO,
    _compare_runs,
    _counts,
)
from matplotlib.lines import Line2D

logger = logging.getLogger(__name__)

# Categorical slots 1-4 of the dataviz reference palette (validated: CVD and normal-vision
# separation pass on white). Three sit below 3:1 contrast on white, so each model also has
# its own marker shape and a dark outline, and the legend names every model.
STYLE = {
    "muse-glimmer": ("#257de0", "o"),
    "gemma-4": ("#f47230", "s"),
    "claude-sonnet-4-6": ("#00b894", "^"),
    "gemini-3.1-pro-preview": ("#f2a600", "D"),
}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
COLUMN_WIDTH_IN = 3.03  # one ACL column


def _rates() -> dict[tuple[str, str], dict[str, tuple[float, float, float]]]:
    """(system, model) -> group -> (mean, min, max) percent passed over the runs."""
    sizes = {cat: 0 for cat, _ in CATEGORIES}
    runs = _compare_runs()
    for r in runs[("chatqec", next(iter(MODELS)))][0]:
        sizes[r["meta"]["category"]] += 1
    sizes["total"] = sum(sizes.values())
    out = {}
    for key, rows_per_run in runs.items():
        counts = [_counts(rows) for rows in rows_per_run]
        out[key] = {
            g: (
                100 * sum(c[g] for c in counts) / len(counts) / n,
                100 * min(c[g] for c in counts) / n,
                100 * max(c[g] for c in counts) / n,
            )
            for g, n in sizes.items()
        }
    return out, sizes


MS, EDGE = 3.5, 0.8  # marker size and edge width (points)


def _marker(model: str, *, filled: bool) -> Line2D:
    """Filled: ChatQEC, model color with a dark outline. Hollow: bare, model-colored outline."""
    color, marker = STYLE[model]
    return Line2D(
        [],
        [],
        lw=0,
        marker=marker,
        ms=MS,
        mew=EDGE,
        mfc=color if filled else "white",
        mec=INK if filled else color,
    )


def _point(
    ax: Any, x: float, mean: float, lo: float, hi: float, model: str, *, filled: bool
) -> None:
    """The mean over runs; a min-max bar when the runs differ (API models, three runs)."""
    color = STYLE[model][0]
    if hi > lo:
        ax.errorbar(
            x,
            mean,
            yerr=[[mean - lo], [hi - mean]],
            color=color,
            lw=0.7,
            capsize=1.4,
            capthick=0.7,
            zorder=2,
        )
    style = _marker(model, filled=filled)
    ax.plot(
        x,
        mean,
        marker=style.get_marker(),
        ms=MS,
        mew=EDGE,
        mfc=style.get_markerfacecolor(),
        mec=style.get_markeredgecolor(),
        ls="none",
        zorder=3,
    )


def draw(path: Path) -> None:
    rates, sizes = _rates()
    groups = [cat for cat, _ in CATEGORIES] + ["total"]
    labels = {
        "computation": "Comp.",
        "literature": "Lit.",
        "abstain": "Refuse",
        "definition": "Def.",
        "knowledge": "Know.",
    }
    labels["total"] = "Total"
    models = list({**MODELS, **API_MODELS})
    names = {**MODELS, **API_MODELS}
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [
                "Liberation Serif",
                "Tinos",
                "Times New Roman",
                "DejaVu Serif",
            ],  # TrueType, Times metrics
            "font.size": 7,
            "pdf.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.2))
    step, pair = 0.235, 0.055  # model slot inside a category; bare left, ChatQEC right
    for gi, g in enumerate(groups):
        for mi, m in enumerate(models):
            slot = gi + (mi - (len(models) - 1) / 2) * step
            for system, dx in (("bare", -pair), ("chatqec", pair)):
                mean, lo, hi = rates[(system, m)][g]
                # side by side, so equal scores (e.g. both 100%) never hide a marker
                _point(ax, slot + dx, mean, lo, hi, m, filled=system == "chatqec")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{labels[g]}\n({sizes[g]})" for g in groups], color=INK)
    ax.axvline(len(groups) - 1.5, color=GRID, lw=0.8, zorder=0)  # sets Total apart
    ax.set_ylim(-5, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Items passed (%)", color=INK)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelcolor=INK, length=2, width=0.6)
    # Two legend rows, "ChatQEC:" with filled markers and "Bare:" with hollow ones. Legend
    # columns fill top to bottom, so each column holds one model's (ChatQEC, bare) pair.
    blank = Line2D([], [], lw=0, marker="none")
    handles, texts = [blank, blank], ["ChatQEC:", "Bare:"]
    for m in models:
        handles += [_marker(m, filled=True), _marker(m, filled=False)]
        texts += [names[m], names[m]]
    ax.legend(
        handles,
        texts,
        ncol=len(models) + 1,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
        handlelength=0.9,
        handletextpad=0.3,
        columnspacing=0.8,
        borderaxespad=0.2,
        fontsize=6.5,
    )
    fig.tight_layout(pad=0.2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=300)
    logger.info("wrote %s (and .png)", path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    default = REPO / "6ac52ba22379cb285b6dc6d7/figures/compare.pdf"
    draw(Path(sys.argv[1]) if len(sys.argv) > 1 else default)


if __name__ == "__main__":
    main()
