"""Slide 7 of the 10-minute talk: keeping the agent honest.

Usage (repo root):
    .venv/Scripts/python scripts/make_talk_slide7.py

Writes reports/figures/talk/slide7_checks.{png,pdf}: the checks on each decision along a timeline
(before it is applied / after the next round) and the checks on the agent itself. Sources:
lattice_gnn/validate.py (`validate`: format, failed options, ranges, menu, structural-change cap,
budget), config/loop_lr4.yaml (min_loss_drop 0.02, min_non_pd_drop 0.04, max_structural_changes 3),
agents/diagnostician/loop.py (human gate, outcome), LOG.md 2026-11 (answer keys, failed call stops
the run) and the final report (10-call consistency on six planted cases).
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
W, H = 16.4, 6.7

BEFORE = [
    ("code", "Format", "valid JSON with a reason and the\nevidence it used; otherwise rejected"),
    ("code", "Allowed ranges and menu", "settings stay inside the search limits;\nstructure changes only from the menu"),
    ("code", "No repeats", "an option that already failed cannot\nbe tried again: forced escalation"),
    ("code", "Budget and cap", "enough CPU-hours left for a round;\nat most 3 structural changes"),
    ("human", "Human approval", "every structural change; set to approve\nall in the unattended 44 CPU-h studies"),
]
AFTER = [
    ("code", "“Improved” only beyond noise", "loss must drop by more than the\nseed spread (0.02), or the non-PD\nrate by more than 0.04;\notherwise the option is marked failed"),
    ("code", "Physical validity", "PD check on every prediction"),
]
AGENT = [
    ("code", "Hidden answer keys", "planted faults scored in code;\nthe key never reaches the agent\n(unit test)"),
    ("code", "Consistency", "10 repeated calls on the same report,\n6 cases: decision type never changed"),
    ("code", "A failed call stops the run", "an expired sign-in was once logged\nas fake escalations; now it halts"),
]


def tick(ax, x, y):
    ax.plot([x + 0.06, x + 0.13, x + 0.25], [y - 0.12, y - 0.2, y - 0.03], color=INK, lw=1.8,
            solid_capstyle="round", solid_joinstyle="round", zorder=3)


def items(ax, x, y, rows, step=0.86, tall=()):
    for i, (kind, title, body) in enumerate(rows):
        fc, ls = (CODE_FILL, "-") if kind == "code" else ("white", DASH)
        ax.add_patch(FancyBboxPatch((x, y - 0.27), 0.3, 0.3, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=fc, ec=INK, lw=1.2, ls=ls))
        ax.text(x + 0.48, y - 0.12, title, ha="left", va="center", fontsize=14, color=INK,
                fontweight="bold")
        ax.text(x + 0.48, y - 0.36, body, ha="left", va="top", fontsize=12, color=MUTED,
                linespacing=1.3)
        tick(ax, x, y)
        y -= step + (0.42 if i in tall else 0) + 0.2 * body.count("\n")
    return y


def main() -> None:
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # timeline of one decision
    yl = H - 0.75
    xa, xb, xc = 0.45, 5.75, 10.6
    ax.add_patch(FancyArrowPatch((xa, yl), (xc + 0.15, yl), arrowstyle="-|>", mutation_scale=20,
                                 color=INK, lw=1.6))
    for x, label, col in [(xa, "AI makes a\ndecision", AI_EDGE), (xb, "decision\napplied", INK),
                          (xc - 0.05, "next round\nfinished", INK)]:
        ax.plot([x], [yl], "o", ms=11, mfc=AI_FILL if col == AI_EDGE else "white", mec=col, mew=1.8,
                zorder=3)
        ax.text(x, yl + 0.22, label, ha="center", va="bottom", fontsize=12, color=INK,
                linespacing=1.2)
    ax.text((xa + xb) / 2, yl - 0.42, "BEFORE IT IS APPLIED", ha="center", va="center",
            fontsize=13, color=MUTED, fontweight="bold")
    ax.text((xb + xc) / 2, yl - 0.42, "AFTER THE NEXT ROUND", ha="center", va="center",
            fontsize=13, color=MUTED, fontweight="bold")

    y0 = yl - 0.95
    items(ax, xa, y0, BEFORE)
    items(ax, xb + 0.25, y0, AFTER)

    # checks on the agent itself
    xd = 11.45
    ax.plot([xd, xd], [0.2, H - 0.25], color=MUTED, lw=1.0, ls=(0, (1.5, 3)))
    ax.text((xd + W) / 2, yl + 0.1, "ON THE AGENT ITSELF", ha="center", va="center", fontsize=13,
            color=MUTED, fontweight="bold")
    ax.text((xd + W) / 2, yl - 0.42, "tested outside the studies", ha="center", va="center",
            fontsize=12, color=MUTED, style="italic")
    items(ax, xd + 0.3, y0, AGENT)

    # key
    ky = 0.35
    for i, (fc, ls, text) in enumerate([(CODE_FILL, "-", "checked by code"),
                                        ("white", DASH, "checked by a human")]):
        x = xb + 0.25 + i * 2.75
        ax.add_patch(FancyBboxPatch((x, ky - 0.15), 0.3, 0.3, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=fc, ec=INK, lw=1.2, ls=ls))
        tick(ax, x, ky + 0.12)
        ax.text(x + 0.45, ky, text, ha="left", va="center", fontsize=12, color=INK)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide7_checks.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.05)
    print("wrote", OUT / "slide7_checks.png")


if __name__ == "__main__":
    main()
