"""Slide 6 of the 10-minute talk: the system, drawn for a general audience.

Usage (repo root):
    .venv/Scripts/python scripts/make_talk_slide6.py

Writes reports/figures/talk/slide6_system.{png,pdf}: a plain-language redraw of
reports/final_report/figures/agent_design_final, with the same tool numbers. The loop order follows
agents/diagnostician/loop.py: optimize -> train -> evaluate -> check -> agent -> validate ->
human gate -> apply. Below the line: the planted-failure harness and the literature agent.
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
CODE_EDGE, CODE_FILL = INK, "#f4f4f2"
DASH = (0, (4, 3))
STYLES = {"code": (CODE_EDGE, CODE_FILL, "-"), "ai": (AI_EDGE, AI_FILL, "-"),
          "human": (INK, "white", DASH)}
W, H = 16.7, 9.4
BW, BH = 3.2, 1.75             # box size


def box(ax, x, y, title, body, kind="code", w=BW, h=BH, num=None):
    """Box with lower-left corner (x, y). kind: code | ai | human."""
    edge, fill, ls = STYLES[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fill,
                                ec=edge, lw=2.0 if kind == "ai" else 1.3, ls=ls, zorder=2))
    label = f"{num}  {title}" if num else title
    ax.text(x + w / 2, y + h - 0.22, label, ha="center", va="top", fontsize=15, color=INK,
            fontweight="bold", zorder=3)
    ax.text(x + w / 2, y + h - 0.68, body, ha="center", va="top", fontsize=12.5, color=INK,
            linespacing=1.35, zorder=3)


def arrow(ax, p0, p1, label=None, lx=0.0, ly=0.0, color=INK, style="-|>", ls="-", ha="center"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=18, color=color, lw=1.5,
                                 ls=ls, zorder=1, shrinkA=2, shrinkB=2))
    if label:
        mx, my = (p0[0] + p1[0]) / 2 + lx, (p0[1] + p1[1]) / 2 + ly
        ax.text(mx, my, label, ha=ha, va="center", fontsize=12, color=color, style="italic",
                linespacing=1.25)


def main() -> None:
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    xs = [0.3, 4.6, 8.9, 13.2]                    # loop columns
    yt, yb = 7.2, 4.25                            # top and bottom rows of the loop
    xh = (xs[1] + xs[2]) / 2                      # human box sits between columns 2 and 3
    box(ax, xs[0], yt, "Optimizer", "Optuna proposes 5 sets\nof training settings", num=1)
    box(ax, xs[1], yt, "Train", "trains the surrogate 5 times;\nrecords CPU-hours used", num=2)
    box(ax, xs[2], yt, "Evaluate", "error for each family;\nphysical-validity check", num=3)
    box(ax, xs[3], yt, "Checks", "did the last decision help\n(beyond seed noise)? enough\nCPU-hours for a round?",
        num=4)
    box(ax, xs[3], yb, "Diagnostician (AI)",
        "reads the report; makes one\ndecision: retune, change\nstructure, or escalate", kind="ai")
    box(ax, xh, yb, "Human", "approves structural changes;\nanswers escalations", kind="human")
    box(ax, xs[0], yb, "Validator", "rejects decisions outside\nthe allowed ranges, menu\nor budget",
        num=5)

    mid = BH / 2
    arrow(ax, (xs[0] + BW, yt + mid), (xs[1], yt + mid), "settings", ly=0.24)
    arrow(ax, (xs[1] + BW, yt + mid), (xs[2], yt + mid), "models", ly=0.24)
    arrow(ax, (xs[2] + BW, yt + mid), (xs[3], yt + mid), "report", ly=0.24)
    arrow(ax, (xs[3] + BW / 2, yt), (xs[3] + BW / 2, yb + BH), "report +\ncheck results",
          lx=0.12, ha="left")
    arrow(ax, (xs[0] + BW / 2, yb + BH), (xs[0] + BW / 2, yt), "apply: new ranges\nor structure",
          lx=0.12, ha="left")
    arrow(ax, (xs[3], yb + BH - 0.5), (xh + BW, yb + BH - 0.5), "escalate", ly=0.24,
          color=AI_EDGE, ls=DASH)
    arrow(ax, (xh, yb + BH - 0.5), (xs[0] + BW, yb + BH - 0.5), "structural\nchange?", ly=0.36,
          style="<|-|>", ls=DASH)
    # retune / change-structure decisions go to the validator, under the human box
    ax.add_patch(FancyArrowPatch((xs[3] + BW / 2, yb), (xs[0] + BW / 2, yb), arrowstyle="-|>",
                                 mutation_scale=18, color=AI_EDGE, lw=1.5,
                                 connectionstyle="bar,fraction=-0.035", zorder=1,
                                 shrinkA=2, shrinkB=2))
    ax.text(xh + BW / 2, yb - 0.27, "decision: retune or change structure", ha="center",
            va="center", fontsize=12, color=AI_EDGE, style="italic")

    # one round, repeated until the budget is spent
    ax.text(xh + BW / 2, (yt + yb + BH) / 2 + 0.02,
            "one round  ·  repeats until the\n44 CPU-hour budget is spent", ha="center",
            va="center", fontsize=12.5, color=MUTED, linespacing=1.35)

    # outside the loop
    yd = 3.25
    ax.plot([0.3, W - 0.3], [yd, yd], color=MUTED, lw=1.0, ls=(0, (1.5, 3)))
    ax.text(W - 0.3, yd + 0.1, "outside the loop", ha="right", va="bottom", fontsize=12.5,
            color=MUTED, style="italic")
    ys, hs = 1.0, 1.9
    box(ax, xs[0], ys, "Planted-failure harness",
        "plants a known fault in the data or model;\nscores each decision in code against\na hidden answer key",
        w=xh + BW - xs[0] - 0.6, h=hs)
    xl = xh + BW
    wl = (W - 0.3 - xl - 0.7) / 2
    box(ax, xl, ys, "Literature agent (AI)",
        "searches papers, reads\nthe PDFs, writes a review\nwith page citations", kind="ai",
        w=wl, h=hs)
    box(ax, xl + wl + 0.7, ys, "Citation check",
        "I checked its page\ncitations against the PDFs\nby hand: 10 of 11 held up",
        kind="human", w=wl, h=hs)
    arrow(ax, (xl + wl, ys + hs / 2), (xl + wl + 0.7, ys + hs / 2))

    # key
    ky = 0.3
    for i, (kind, text) in enumerate([("ai", "AI (language model)"), ("code", "fixed code"),
                                      ("human", "human")]):
        x = 0.3 + i * 3.4
        edge, fill, ls = STYLES[kind]
        ax.add_patch(FancyBboxPatch((x, ky - 0.15), 0.5, 0.3,
                                    boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=fill, ec=edge, lw=1.3, ls=ls))
        ax.text(x + 0.7, ky, text, ha="left", va="center", fontsize=12.5, color=INK)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide6_system.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.05)
    print("wrote", OUT / "slide6_system.png")


if __name__ == "__main__":
    main()
