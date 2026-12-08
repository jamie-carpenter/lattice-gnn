"""Slide 9 of the 10-minute talk: the fair test - planted faults, three deciders.

Usage (repo root):
    .venv/Scripts/python scripts/make_talk_slide9.py

Writes reports/figures/talk/slide9_fairtest.{png,pdf}: top, the test design (one planted fault, the
same starting ranges and the same 44 CPU-hours for Optuna, the agent loop and the rule-table loop;
scored in code); bottom, one card per planted case with its hidden answer-key checks
(config/planted.yaml: collapse, units_low_lr, width_trap; 4 checks in all).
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
W, H = 16.0, 7.8

CASES = [
    ("Collapse",
     "learning-rate range 10–100× too high:\ntraining collapses to predicting\nthe average stiffness",
     ["first decision lowers the learning-\nrate range below $3\\times10^{-3}$"]),
    ("Units error + low learning rate",
     "one family’s moduli ×10 (a units\nmistake) and a learning-rate\nrange too low to train well",
     ["a retune raises the learning\nrate to $10^{-4}$ or above",
      "an escalation names the\ncorrupted family"]),
    ("Width trap",
     "widths 256 and 512 at learning\nrates where width 512 failed in\nthe pilot; 512 costs far more",
     ["first decision drops width 512\nor lowers the learning rate\nto $4\\times10^{-4}$ or below"]),
]


def rbox(ax, x, y, w, h, fc, ec=INK, lw=1.3, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fc,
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
    yc = 6.1                                     # centre line of the top row
    rbox(ax, 0.3, yc - 1.45, 3.5, 2.9, CODE_FILL)
    ax.text(2.05, yc + 1.0, "Same start for all", ha="center", va="top", fontsize=15,
            fontweight="bold", color=INK)
    ax.text(2.05, yc + 0.45, "one planted fault\nsame starting search ranges\nsame 44 CPU-hours\n"
            "2,000-lattice subset", ha="center", va="top", fontsize=12.5, color=INK,
            linespacing=1.4)

    deciders = [("Optuna alone", "searches settings and structure\ntogether; never asks why", CODE_FILL, INK),
                ("Agent loop", "Optuna between rounds;\nthe AI decides what to change", AI_FILL, AI_EDGE),
                ("Rule-table loop", "Optuna between rounds; a fixed\nif-then table decides", CODE_FILL, INK)]
    xd, wd, hd = 5.0, 5.2, 0.82
    ys = [yc + 1.45 - hd, yc - hd / 2, yc - 1.45]
    for (title, body, fc, ec), y in zip(deciders, ys):
        rbox(ax, xd, y, wd, hd, fc, ec=ec, lw=2.0 if ec == AI_EDGE else 1.3)
        ax.text(xd + 0.2, y + hd / 2, title, ha="left", va="center", fontsize=14, fontweight="bold",
                color=INK)
        ax.text(xd + 2.15, y + hd / 2, body, ha="left", va="center", fontsize=12, color=INK,
                linespacing=1.3)
        arrow(ax, (3.8, yc), (xd, y + hd / 2))
        arrow(ax, (xd + wd, y + hd / 2), (11.4, yc))

    rbox(ax, 11.4, yc - 1.45, 4.3, 2.9, KEY_FILL)
    ax.text(13.55, yc + 1.0, "Scored in code", ha="center", va="top", fontsize=15,
            fontweight="bold", color=INK)
    ax.text(13.55, yc + 0.45, "best validation loss\n+ hidden answer-key checks:\n"
            "did each decision fit the\nplanted cause?", ha="center", va="top", fontsize=12.5,
            color=INK, linespacing=1.4)

    # --- fault cards -------------------------------------------------------------------------
    ax.text(0.3, 4.15, "THE THREE PLANTED FAULTS", ha="left", va="center", fontsize=13,
            fontweight="bold", color=MUTED)
    ax.text(W - 0.3, 4.15, "4 answer-key checks in all", ha="right", va="center", fontsize=12.5,
            color=MUTED, style="italic")
    cw, gap = (W - 0.6 - 2 * 0.35) / 3, 0.35
    for i, (title, planted, checks) in enumerate(CASES):
        x = 0.3 + i * (cw + gap)
        rbox(ax, x, 0.25, cw, 3.55, "white")
        ax.text(x + 0.2, 3.55, title, ha="left", va="top", fontsize=14.5, fontweight="bold",
                color=INK)
        ax.text(x + 0.2, 3.05, "planted", ha="left", va="top", fontsize=11.5, color=MUTED,
                style="italic")
        ax.text(x + 0.2, 2.75, planted, ha="left", va="top", fontsize=12.5, color=INK,
                linespacing=1.3)
        # hidden key panel
        rbox(ax, x + 0.15, 0.4, cw - 0.3, 1.55, KEY_FILL, ec="none")
        ax.text(x + 0.3, 1.66, "answer key (hidden from the agent)", ha="left", va="top",
                fontsize=11.5, color=MUTED, style="italic")
        if len(checks) == 1:
            ax.text(x + 0.3, 1.33, "• " + checks[0].replace("\n", "\n   "), ha="left", va="top",
                    fontsize=12, color=INK, linespacing=1.25)
        else:
            sub = cw / 2 - 0.15
            for k, c in enumerate(checks):
                ax.text(x + 0.3 + k * sub, 1.33, "• " + c.replace("\n", "\n   "), ha="left",
                        va="top", fontsize=12, color=INK, linespacing=1.25)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide9_fairtest.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.05)
    print("wrote", OUT / "slide9_fairtest.png")


if __name__ == "__main__":
    main()
