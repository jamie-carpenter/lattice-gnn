"""Slide 4 of the 10-minute talk ("Why a surrogate?"): CPU time for the whole catalog.

Usage (repo root):
    .venv/Scripts/python scripts/make_talk_slide3_cost.py

Writes reports/figures/talk/slide3_cost.{png,pdf}: a log-scale bar chart of the CPU time needed
to get the stiffness of all 17,087 catalog cells by finite elements (one load case, and all six)
versus the surrogate (training once, then prediction of all nine constants). Numbers are those of
the final report: FE homogenization of the simplest cells took 61-341 CPU-s per cell and load
case on a laptop (so the FE bars are lower bounds); the GNN trains in about 10 CPU-hours and
predicts the catalog in 1.3 CPU-minutes.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "figures" / "talk"

N_CELLS = 17_087
FE_S = (61, 341)            # CPU-s per cell and load case (simplest cells)
LOAD_CASES = 6
TRAIN_H = 10.0              # CPU-hours, once
PREDICT_MIN = 1.3           # CPU-minutes for the catalog, all nine constants

INK, MUTED, GRID = "#191919", "#666666", "#d9d9d9"
FE, SUR = "#7a7f87", "#257de0"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 17,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.9,
})


def main():
    h = lambda s: s / 3600  # noqa: E731
    fe1 = [h(s * N_CELLS) for s in FE_S]
    fe6 = [v * LOAD_CASES for v in fe1]
    rows = [  # label, low, high, colour, annotation
        ("Finite elements,\none load case", *fe1, FE, "12–67 days"),
        ("Finite elements,\nall six load cases", *fe6, FE, "72–405 days"),
        ("Surrogate: train once", TRAIN_H, TRAIN_H, SUR, "≈10 hours"),
        ("Surrogate: predict\nall nine constants", PREDICT_MIN / 60, PREDICT_MIN / 60, SUR, "1.3 minutes"),
    ]
    print("FE one load case (days):", [round(v / 24, 1) for v in fe1])
    print("FE six load cases (days):", [round(v / 24, 1) for v in fe6])

    fig, ax = plt.subplots(figsize=(8.2, 4.9), dpi=220)
    fig.subplots_adjust(left=0.3, right=0.97, top=0.97, bottom=0.17)
    x0 = 1 / 120  # left edge of the axis, 30 s
    for i, (lab, lo, hi, col, note) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y, lo - x0, left=x0, height=0.56, color=col, zorder=3)
        if hi > lo:  # the range: lighter bar from the fastest to the slowest timing
            ax.barh(y, hi - lo, left=lo, height=0.56, color=col, alpha=0.4, zorder=3)
        if hi > lo:  # long finite-element bars: label inside, in white
            ax.text(lo / 1.6, y, note, va="center", ha="right", fontsize=17, color="white", zorder=4)
        else:
            ax.text(hi * 1.35, y, note, va="center", ha="left", fontsize=17, color=INK, zorder=4)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=16)
    ax.tick_params(axis="y", length=0)
    ax.set_xscale("log")
    ticks = {"1 min": 1 / 60, "1 hour": 1, "1 day": 24, "1 month": 730, "1 year": 8760}
    ax.set_xticks(list(ticks.values()))
    ax.set_xticklabels(list(ticks), fontsize=15)
    ax.minorticks_off()
    ax.set_xlim(x0, 8760 * 2)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("CPU time for the whole catalog (17,087 cells)", fontsize=16)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide3_cost.{ext}", facecolor="white")
    print("wrote", OUT / "slide3_cost.png")


if __name__ == "__main__":
    main()
