"""Slide 9 of the 10-minute talk ("System overview"): the research loop, drawn for a live audience.

Usage (repo root):
    .venv/Scripts/python scripts/make_talk_slide6.py

Writes reports/figures/talk/slide6_system.{png,pdf}: the loop of agents/diagnostician/loop.py,
optimize -> train -> evaluate -> check -> agent -> validate -> human gate -> apply, at slide size.
Only the loop is drawn; the planted-failure harness has its own slide and the literature agent is
in the speaker notes. Facts drawn from loop.py: Optuna runs the round's trials sequentially
(study.optimize); "improved" means the loss dropped by more than min_loss_drop (0.02, final report);
the loop stops on its stopping check or when the budget cannot pay for another round; with
--approve all every structure change is approved and an escalation ends the study. The three
decision types use slide 8's colours (make_talk_slide5.ACTIONS).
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
from make_talk_slide5 import ACTIONS  # noqa: E402  (decision-type colours)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "figures" / "talk"
INK, MUTED = s2.INK, s2.MUTED
AI_EDGE, AI_FILL = s2.STRETCH, "#fde3d3"
CODE_EDGE, CODE_FILL = INK, "#f4f4f2"
DASH = (0, (4, 3))
STYLES = {"code": (CODE_EDGE, CODE_FILL, "-"), "ai": (AI_EDGE, AI_FILL, "-"),
          "human": (INK, "white", DASH)}
W, H = 12.4, 5.3
BW, BH = 2.5, 1.3              # box size
FS_T, FS_B, FS_L = 17, 15, 14  # title, body, arrow-label font sizes


def box(ax, x, y, title, body="", kind="code", w=BW, h=BH, num=None):
    """Box with lower-left corner (x, y). kind: code | ai | human."""
    edge, fill, ls = STYLES[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fill,
                                ec=edge, lw=2.2 if kind == "ai" else 1.5, ls=ls, zorder=2))
    label = f"{num}  {title}" if num else title
    ax.text(x + w / 2, y + h - 0.16, label, ha="center", va="top", fontsize=FS_T, color=INK,
            fontweight="bold", zorder=3)
    if body:
        ax.text(x + w / 2, y + h - 0.58, body, ha="center", va="top", fontsize=FS_B, color=INK,
                linespacing=1.3, zorder=3)


def arrow(ax, p0, p1, color=INK, style="-|>", ls="-", conn="arc3,rad=0"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=20, color=color, lw=1.8,
                                 ls=ls, zorder=1, shrinkA=2, shrinkB=2, connectionstyle=conn))


def label(ax, x, y, t, color=INK, ha="center"):
    ax.text(x, y, t, ha=ha, va="center", fontsize=FS_L, color=color, style="italic",
            linespacing=1.25, zorder=3)


def main() -> None:
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-0.05, W + 0.05)
    ax.set_ylim(0, H)
    ax.axis("off")

    gap = (W - 4 * BW) / 3
    xs = [i * (BW + gap) for i in range(4)]       # loop columns
    yt, yb, hb = 3.25, 0.55, 1.6                  # top row y, bottom row y, bottom box height
    xh = (xs[1] + xs[2]) / 2                      # human box sits between columns 2 and 3

    # Top row: code that runs every round.
    box(ax, xs[0], yt, "Optimize", "5 Optuna trials\nper round", num=1)
    box(ax, xs[1], yt, "Train", "train the GNN;\nlog CPU-hours", num=2)
    box(ax, xs[2], yt, "Evaluate", "error per family;\nPD check", num=3)
    box(ax, xs[3], yt, "Checks", "loss drop > 0.02?\nbudget left?", num=4)
    for i in range(3):
        arrow(ax, (xs[i] + BW, yt + BH / 2), (xs[i + 1], yt + BH / 2))
    # Stop: out of the top of Checks.
    arrow(ax, (xs[3] + BW / 2, yt + BH), (xs[3] + BW / 2, H - 0.02))
    label(ax, xs[3] + BW / 2 - 0.15, yt + BH + 0.38, "stop: target met or\ninsufficient budget", ha="right")

    # Bottom row: validator (code), human gate, LLM agent.
    box(ax, xs[0], yb, "Validator", "valid ranges,\nstructural option\nand budget?", h=hb, num=5)
    box(ax, xh, yb, "Human checkpoint", "approves structural\nchanges; handles\nescalations",
        kind="human", h=hb)
    box(ax, xs[3], yb, "LLM agent", kind="ai", h=hb)
    for i, key in enumerate(["retune", "structure", "escalate"]):
        name, _, col = ACTIONS[key]
        name = "escalate" if key == "escalate" else name
        ax.text(xs[3] + BW / 2, yb + hb - 0.62 - i * 0.3, name, ha="center", va="center",
                fontsize=FS_B, color=col, fontweight="bold", zorder=3)

    # Checks -> agent: what it receives.
    arrow(ax, (xs[3] + BW / 2, yt), (xs[3] + BW / 2, yb + hb))
    label(ax, xs[3] + BW / 2 - 0.15, (yt + yb + hb) / 2,
          "evaluation + trial history\n+ decision history", ha="right")
    # Agent -> human: escalate.  Human <-> validator: structure change.
    ye = yb + hb - 0.45
    arrow(ax, (xs[3], ye), (xh + BW, ye), color=ACTIONS["escalate"][2], ls=DASH)
    label(ax, (xs[3] + xh + BW) / 2, ye + 0.24, "escalate", color=ACTIONS["escalate"][2])
    arrow(ax, (xh, ye), (xs[0] + BW, ye), style="<|-|>", ls=DASH)
    label(ax, (xh + xs[0] + BW) / 2, ye + 0.3, "structure\nchange?")
    # Agent -> validator, under the human box: the decision to apply.
    ax.add_patch(FancyArrowPatch((xs[3] + BW / 2, yb), (xs[0] + BW / 2, yb), arrowstyle="-|>",
                                 mutation_scale=20, color=AI_EDGE, lw=1.8,
                                 connectionstyle="bar,fraction=-0.04", zorder=1,
                                 shrinkA=2, shrinkB=2))
    ax.text(xh + BW / 2, 0.14, "decision: retune or modify structure", ha="center", va="center",
            fontsize=FS_L, color=AI_EDGE, style="italic", zorder=3,
            bbox=dict(fc="white", ec="none", pad=2))
    # Validator -> optimize: apply.
    arrow(ax, (xs[0] + BW / 2, yb + hb), (xs[0] + BW / 2, yt))
    label(ax, xs[0] + BW / 2 + 0.15, (yt + yb + hb) / 2, "apply new ranges\nor structure", ha="left")

    yc = (yt + yb + hb) / 2
    ax.text(xh + BW / 2, yc + 0.27, "One research round", ha="center", va="center",
            fontsize=FS_B, color=INK, fontweight="bold", zorder=3)
    ax.text(xh + BW / 2, yc - 0.12, "five training trials → evaluation → one LLM decision\n"
            "44 CPU-hour budget (soft cap)", ha="center", va="center", fontsize=FS_L,
            color=MUTED, linespacing=1.3, zorder=3)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide6_system.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.05)
    print("wrote", OUT / "slide6_system.png")


if __name__ == "__main__":
    main()
