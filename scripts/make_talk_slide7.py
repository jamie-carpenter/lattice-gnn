"""Slide 10 of the 10-minute talk: keeping the agent honest.

Usage (repo root):
    .venv/Scripts/python scripts/make_talk_slide7.py

Writes reports/figures/talk/slide7_checks.{png,pdf}: the checks on each decision along a timeline
(before it is applied / after the next round) and the checks on the agent itself. Drawn at slide
size so on-slide text is 14-16 pt. Sources: lattice_gnn/validate.py (`validate`: format, failed
options, ranges, menu, structural-change cap, budget), config/loop_lr4.yaml (min_loss_drop 0.02,
min_non_pd_drop 0.04, max_structural_changes 3), agents/diagnostician/loop.py (human gate,
outcome), LOG.md 2026-11 (answer keys, failed call stops the run) and the final report (10-call
consistency on six planted cases).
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
DASH = (0, (4, 3))
W, H = 12.4, 5.55
FS_T, FS_B, FS_H = 16, 14, 14   # item title, item body, column header

BEFORE = [
    ("code", "Decision format", "valid JSON with a reason and evidence"),
    ("code", "Allowed actions", "search limits and structural menu"),
    ("code", "No failed-option repeats", ""),
    ("code", "Budget constraints", "CPU-hours; ≤ 3 structural changes"),
    ("code", "API failure handling", "a failed call halts the run"),
    ("human", "Approval gate", "structural changes; automatic in experiments"),
]
AFTER = [
    ("code", "Empirical improvement", "loss drop > 0.02, or non-PD rate\ndrop > 4 percentage points;\notherwise the option is marked failed"),
    ("code", "Positive definiteness", "checked on every predicted\nstiffness tensor"),
]
AGENT = [
    ("code", "Hidden answer keys", "predefined faults, scored in code;\nthe key never reaches the agent"),
    ("code", "Decision consistency", "10 repeated calls per case, 6 cases;\ndecision type unchanged,\nnumerical bounds varied"),
]


def checkbox(ax, x, y, kind):
    """Check box with top-left corner (x, y)."""
    fc, ls = (CODE_FILL, "-") if kind == "code" else ("white", DASH)
    ax.add_patch(FancyBboxPatch((x, y - 0.3), 0.3, 0.3, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=fc, ec=INK, lw=1.3, ls=ls))
    ax.plot([x + 0.06, x + 0.13, x + 0.25], [y - 0.15, y - 0.23, y - 0.06], color=INK, lw=1.9,
            solid_capstyle="round", solid_joinstyle="round", zorder=3)


def items(ax, x, y, rows):
    for kind, title, body in rows:
        checkbox(ax, x, y, kind)
        ax.text(x + 0.45, y - 0.15, title, ha="left", va="center", fontsize=FS_T, color=INK,
                fontweight="bold")
        if body:
            ax.text(x + 0.45, y - 0.38, body, ha="left", va="top", fontsize=FS_B, color=MUTED,
                    linespacing=1.25)
        y -= 0.48 + (0.3 + 0.25 * body.count("\n") if body else 0)
    return y


def main() -> None:
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # Timeline of one decision across the first two columns.
    xa, xb, xd = 0.1, 4.45, 8.55          # column x: before, after; divider
    yl = H - 0.55
    xend = xd - 0.35
    ax.add_patch(FancyArrowPatch((xa + 0.15, yl), (xend, yl), arrowstyle="-|>", mutation_scale=20,
                                 color=INK, lw=1.6))
    for x, label, ai in [(xa + 0.15, "LLM decides", True), (xb + 0.15, "applied", False),
                         (xend - 0.1, "next round done", False)]:
        ax.plot([x], [yl], "o", ms=12, mfc=AI_FILL if ai else "white",
                mec=AI_EDGE if ai else INK, mew=2, zorder=3)
        ax.text(x + (0.2 if x < xend - 0.5 else -0.2), yl + 0.22, label,
                ha="left" if x < xend - 0.5 else "right", va="bottom", fontsize=FS_B,
                color=AI_EDGE if ai else INK, style="italic")
    yh = yl - 0.45
    ax.text(xa, yh, "BEFORE INTERVENTION", ha="left", va="center", fontsize=FS_H, color=MUTED,
            fontweight="bold")
    ax.text(xb, yh, "AFTER INTERVENTION", ha="left", va="center", fontsize=FS_H, color=MUTED,
            fontweight="bold")

    y0 = yh - 0.35
    items(ax, xa, y0, BEFORE)
    items(ax, xb, y0, AFTER)

    # Checks on the agent itself.
    ax.plot([xd, xd], [0.05, H - 0.1], color=MUTED, lw=1.0, ls=(0, (1.5, 3)))
    xg = xd + 0.3
    ax.text(xg, yl + 0.05, "AGENT EVALUATION", ha="left", va="center", fontsize=FS_H,
            color=MUTED, fontweight="bold")
    ax.text(xg, yh, "independent, outside the studies", ha="left", va="center", fontsize=FS_B,
            color=MUTED, style="italic")
    items(ax, xg, y0, AGENT)

    # Key, bottom of the middle column.
    for i, (kind, text) in enumerate([("code", "checked by code"), ("human", "human gate")]):
        y = 0.85 - i * 0.45
        checkbox(ax, xb, y, kind)
        ax.text(xb + 0.45, y - 0.15, text, ha="left", va="center", fontsize=FS_B, color=INK)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide7_checks.{ext}", dpi=220, pad_inches=0)
    print("wrote", OUT / "slide7_checks.png")


if __name__ == "__main__":
    main()
