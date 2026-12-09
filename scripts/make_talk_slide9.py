"""Slide 12 of the 10-minute talk: the planted-fault test - planted faults, three deciders.

Usage (repo root):
    .venv/Scripts/python scripts/make_talk_slide9.py

Writes reports/figures/talk/slide9_fairtest.{png,pdf}: top, the test design (one planted fault, the
same starting ranges and the same 44 CPU-hours for Optuna, the agent loop and the rule-table loop;
scored in code); bottom, one card per planted case with its hidden answer-key checks
(config/planted.yaml: collapse, units_low_lr, width_trap; 4 checks in all). Drawn at slide size so
on-slide text is 14-16 pt.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_talk_slide2 as s2  # noqa: E402  (shared style: rcParams, colours)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "figures" / "talk"
INK, MUTED = s2.INK, s2.MUTED
AI_EDGE, AI_FILL = s2.STRETCH, "#fde3d3"
CODE_FILL = "#f4f4f2"
KEY_FILL = "#e9f1fb"
W, H = 12.4, 5.3
FS_T, FS_B, FS_S = 16, 14, 13   # titles, body, small labels

CASES = [
    ("Collapse",
     "learning rate 10–100× too high;\ntraining collapses to the mean",
     ["first decision lowers the\nlearning rate below $3\\times10^{-3}$"]),
    ("Units error + low learning rate",
     "one family’s moduli ×10 (units\nerror) and learning rate too low",
     ["a retune sets learning rate $\\geq 10^{-4}$\nan escalation names the family"]),
    ("Width trap",
     "widths 256 and 512 at learning\nrates where width 512 failed before",
     ["first decision drops width 512 or\nsets learning rate $\\leq 4\\times10^{-4}$"]),
]


def rbox(ax, x, y, w, h, fc, ec=INK, lw=1.3, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1", fc=fc,
                                ec=ec, lw=lw, ls=ls, zorder=2))


def arrow(ax, p0, p1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=18, color=INK, lw=1.5,
                                 zorder=1, shrinkA=2, shrinkB=2))


def main() -> None:
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # --- test design ------------------------------------------------------------------------
    yc, hh = 4.15, 2.1                           # centre and height of the top row
    x0, w0 = 0.05, 2.85
    rbox(ax, x0, yc - hh / 2, w0, hh, CODE_FILL)
    ax.text(x0 + w0 / 2, yc + hh / 2 - 0.2, "Same start for all", ha="center", va="top",
            fontsize=FS_T, fontweight="bold", color=INK)
    ax.text(x0 + w0 / 2, yc + 0.35, "one planted fault\nsame search ranges\n44 CPU-hours each\n"
            "2,000-lattice subset", ha="center", va="top", fontsize=FS_B, color=INK,
            linespacing=1.3)

    deciders = [("Optuna alone", "no diagnosis between rounds", CODE_FILL, INK, 1.3),
                ("Agent loop", "Optuna + the LLM decides", AI_FILL, AI_EDGE, 2.0),
                ("Rule-table loop", "Optuna + fixed if-then rules", CODE_FILL, INK, 1.3)]
    xd, wd, hd = 3.55, 5.0, 0.6
    ys = [yc + hh / 2 - hd, yc - hd / 2, yc - hh / 2]
    for (name, body, fc, ec, lw), y in zip(deciders, ys):
        rbox(ax, xd, y, wd, hd, fc, ec=ec, lw=lw)
        ax.text(xd + 0.18, y + hd / 2, name, ha="left", va="center", fontsize=FS_T - 1,
                fontweight="bold", color=INK)
        ax.text(xd + 1.95, y + hd / 2, body, ha="left", va="center", fontsize=FS_B, color=INK)
        arrow(ax, (x0 + w0, yc), (xd, y + hd / 2))
        arrow(ax, (xd + wd, y + hd / 2), (9.2, yc))

    x2, w2 = 9.2, W - 0.05 - 9.2
    rbox(ax, x2, yc - hh / 2, w2, hh, KEY_FILL)
    ax.text(x2 + w2 / 2, yc + hh / 2 - 0.2, "Scored in code", ha="center", va="top",
            fontsize=FS_T, fontweight="bold", color=INK)
    ax.text(x2 + w2 / 2, yc + 0.35, "best validation loss\n+ hidden answer-key\nchecks", ha="center",
            va="top", fontsize=FS_B, color=INK, linespacing=1.3)

    # --- fault cards -------------------------------------------------------------------------
    ax.text(0.05, 2.78, "THREE PLANTED FAULTS", ha="left", va="center", fontsize=FS_S + 1,
            fontweight="bold", color=MUTED)
    ax.text(W - 0.05, 2.78, "4 answer-key checks in all, written before any run", ha="right",
            va="center", fontsize=FS_S, color=MUTED, style="italic")
    gap = 0.25
    cw = (W - 0.1 - 2 * gap) / 3
    for i, (name, planted, checks) in enumerate(CASES):
        x = 0.05 + i * (cw + gap)
        rbox(ax, x, 0.03, cw, 2.5, "white")
        ax.text(x + 0.18, 2.38, name, ha="left", va="top", fontsize=FS_T - 1, fontweight="bold",
                color=INK)
        ax.text(x + 0.18, 1.98, planted, ha="left", va="top", fontsize=FS_B, color=INK,
                linespacing=1.25)
        rbox(ax, x + 0.12, 0.15, cw - 0.24, 1.15, KEY_FILL, ec="none")
        ax.text(x + 0.25, 1.2, "answer key (hidden from the agent)", ha="left", va="top",
                fontsize=FS_S, color=MUTED, style="italic")
        sub = (cw - 0.4) / len(checks)
        for k, c in enumerate(checks):
            ax.text(x + 0.25 + k * sub, 0.88, c, ha="left", va="top", fontsize=FS_B, color=INK,
                    linespacing=1.2)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide9_fairtest.{ext}", dpi=220, pad_inches=0)
    print("wrote", OUT / "slide9_fairtest.png")


if __name__ == "__main__":
    main()
