"""Draw the ChatQEC-versus-bare comparison as a dumbbell chart, straight from the run files.

    uv run python scripts/make_compare_dumbbell.py 6ac52ba22379cb285b6dc6d7/figures/compare_dumbbell.pdf

One row per model inside each category (and the total): a line from the share of items the
bare model passed (hollow marker) to the share it passed with ChatQEC (filled marker), so
the line's length is the gain and a line running left is a loss. Markers are means over the
three runs; thin bars span the lowest to the highest run. Same runs and rates as
scripts/make_compare_figure.py.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from make_compare_figure import COLUMN_WIDTH_IN, EDGE, GRID, INK, MUTED, STYLE, _rates
from make_paper_tables import API_MODELS, CATEGORIES, MODELS, REPO
from matplotlib.lines import Line2D

logger = logging.getLogger(__name__)
MS = 3.6  # marker size (points)
LABELS = {
    "computation": "Computation",
    "literature": "Literature",
    "abstain": "Should refuse",
    "definition": "Definition",
    "knowledge": "QA set",
    "total": "Total",
}


def _end(ax: Any, y: float, value: tuple[float, float, float], model: str, *, filled: bool) -> None:
    """One end of a dumbbell: the mean, with a min-max bar when the runs differ."""
    color, marker = STYLE[model]
    mean, lo, hi = value
    if hi > lo:
        ax.plot([lo, hi], [y, y], color=color, lw=0.6, solid_capstyle="butt", zorder=2)
        ax.plot([lo, hi], [y, y], ls="none", marker="|", ms=2.6, mew=0.6, color=color, zorder=2)
    ax.plot(
        mean,
        y,
        marker=marker,
        ms=MS,
        mew=EDGE,
        mfc=color if filled else "white",
        mec=INK if filled else color,
        ls="none",
        zorder=4,
    )


def draw(path: Path) -> None:
    rates, sizes = _rates()
    groups = [cat for cat, _ in CATEGORIES] + ["total"]
    names = {**MODELS, **API_MODELS}
    models = list(names)
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Liberation Serif", "Tinos", "Times New Roman", "DejaVu Serif"],
            "font.size": 7,
            "pdf.fonttype": 42,
        }
    )
    row, gap = 1.0, 1.5  # row pitch and the extra space between groups
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 3.0))
    y, ticks, ticklabels, headers = 0.0, [], [], []
    for gi, g in enumerate(groups):
        if gi:
            y += gap
        if g == "total":  # set the total apart
            ax.axhline(y - (gap + row) / 2, color=GRID, lw=0.8, zorder=0)
        headers.append((y - 1.15, f"{LABELS[g]} ({sizes[g]})"))
        for m in models:
            bare, chatqec = rates[("bare", m)][g], rates[("chatqec", m)][g]
            ax.plot(
                [bare[0], chatqec[0]],
                [y, y],
                color=STYLE[m][0],
                lw=1.6,
                alpha=0.45,
                solid_capstyle="round",
                zorder=1,
            )
            _end(ax, y, bare, m, filled=False)
            _end(ax, y, chatqec, m, filled=True)
            ticks.append(y)
            ticklabels.append(names[m])
            y += row
    ax.set_ylim(y - row + 0.6, -1.85)  # top to bottom, room for the first header
    ax.set_yticks(ticks)
    ax.set_yticklabels(ticklabels, fontsize=6, color=INK)
    for hy, text in headers:
        ax.text(
            -0.02, hy, text, transform=ax.get_yaxis_transform(), ha="right", va="center",
            fontsize=7, fontweight="bold", color=INK,
        )  # fmt: skip
    ax.set_xlim(-3, 103)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Items passed (%)", color=INK)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.spines["bottom"].set_linewidth(0.6)
    ax.tick_params(axis="x", colors=MUTED, labelcolor=INK, length=2, width=0.6)
    ax.tick_params(axis="y", length=0, pad=2)
    legend = [
        Line2D([], [], lw=0, marker="o", ms=MS, mew=EDGE, mfc="white", mec=MUTED, label="Bare"),
        Line2D([], [], lw=0, marker="o", ms=MS, mew=EDGE, mfc=MUTED, mec=INK, label="ChatQEC"),
    ]
    ax.legend(
        handles=legend,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
        handletextpad=0.3,
        columnspacing=1.2,
        borderaxespad=0.1,
        fontsize=6.5,
    )
    fig.tight_layout(pad=0.2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=300)
    logger.info("wrote %s (and .png)", path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    default = REPO / "6ac52ba22379cb285b6dc6d7/figures/compare_dumbbell.pdf"
    draw(Path(sys.argv[1]) if len(sys.argv) > 1 else default)


if __name__ == "__main__":
    main()
