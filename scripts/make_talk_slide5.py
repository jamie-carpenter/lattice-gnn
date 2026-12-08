"""Slide 5 of the 10-minute talk: why deciding the next step is hard.

Usage (repo root):
    .venv/Scripts/python scripts/make_talk_slide5.py

Writes, in reports/figures/talk/:
  slide5_symptoms.{png,pdf}  two symptoms from the planted-fault studies, each with several causes
                             and a different remedy per cause; the cause a fixed rule assumes is
                             marked (agents/diagnostician/rules.py: non-PD -> PD layer).
  slide5_views.{png,pdf}     what Optuna sees (settings and one score per run; the rows are the
                             first trials of runs/planted-width_trap-optuna-44) against what the
                             agent receives (.claude/agents/diagnostician.md, "What you receive").
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_talk_slide2 as s2  # noqa: E402  (shared style)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "figures" / "talk"
INK, MUTED = s2.INK, s2.MUTED
SYMPTOM_FC, SYMPTOM_EC = "#fde3d3", s2.STRETCH      # orange: what the report shows
CAUSE_FC, CAUSE_EC = "#f4f4f2", "#8a8a86"           # neutral: hidden cause
FIX_FC, FIX_EC = "#e3eefb", "#257de0"               # blue: remedy
AGENT_FC, AGENT_EC = "#e3eefb", "#257de0"


def box(ax, x, y, w, h, text, fc, ec, fs=12, bold=False, ha="center", lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1",
                                fc=fc, ec=ec, lw=lw, zorder=2))
    tx = x + w / 2 if ha == "center" else x + 0.18
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.25, zorder=3)


def link(ax, p, q, color=INK, lw=1.2, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=13, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, zorder=1, connectionstyle="arc3,rad=0"))


def canvas(w, h):
    fig = plt.figure(figsize=(w, h), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.set_aspect("equal"); ax.set_axis_off()
    return fig, ax


def symptoms_figure():
    W, H = 13.0, 6.9
    fig, ax = canvas(W, H)
    # Column headers.
    for x, t in [(1.6, "What the report shows"), (6.0, "Possible cause"), (10.6, "Remedy")]:
        ax.text(x, H - 0.25, t, ha="center", va="top", fontsize=14, color=INK, fontweight="bold")

    groups = [
        ("Predictions not\nphysically valid\n(non-PD)", [
            ("Output layer unconstrained", "Turn on the PD output layer\n(change structure)", True),
            ("Model under-trained:\nlearning rate too low", "Raise the learning rate\n(retune)", False),
        ]),
        ("High error on\none family", [
            ("Learning-rate range poor", "Search new ranges\n(retune)", False),
            ("Labels corrupted\n(e.g. a units error, ×10)", "Fix the data\n(escalate to a human)", False),
            ("Family unlike anything\nin training", "New data or a new model\n(escalate to a human)", False),
        ]),
    ]
    row_h, gap_rows, gap_groups = 0.92, 0.22, 0.55
    y = H - 0.85
    for symptom, causes in groups:
        n = len(causes)
        block = n * row_h + (n - 1) * gap_rows
        ys = [y - i * (row_h + gap_rows) - row_h for i in range(n)]
        sy = y - block / 2 - 0.55
        box(ax, 0.2, sy, 2.8, 1.1, symptom, SYMPTOM_FC, SYMPTOM_EC, fs=12.5, bold=True)
        for (cause, fix, rule), cy in zip(causes, ys):
            link(ax, (3.0, sy + 0.55), (4.25, cy + row_h / 2))
            box(ax, 4.25, cy, 3.5, row_h, cause, CAUSE_FC, CAUSE_EC, fs=12)
            link(ax, (7.75, cy + row_h / 2), (8.85, cy + row_h / 2))
            box(ax, 8.85, cy, 3.5, row_h, fix, FIX_FC, FIX_EC, fs=12)
            if rule:
                ax.text(12.45, cy + row_h / 2, "a fixed rule\nalways picks this", ha="left", va="center",
                        fontsize=10.5, color=MUTED, linespacing=1.15)
        y -= block + gap_groups

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide5_symptoms.{ext}", facecolor="white", bbox_inches="tight",
                    pad_inches=0.08)
    print("wrote", OUT / "slide5_symptoms.png")


def views_figure():
    W, H = 13.0, 5.4
    fig, ax = canvas(W, H)

    # Optuna.
    ax.text(0.2, H - 0.2, "Optuna (the optimizer) sees", ha="left", va="top", fontsize=14,
            color=INK, fontweight="bold")
    # The first three trials of runs/planted-width_trap-optuna-44/trials.json (validation loss).
    trials = json.loads((ROOT / "runs" / "planted-width_trap-optuna-44" / "trials.json").read_text())
    rows = [(f"lr {t['params']['lr']:.1e}, width {t['params']['hidden']}, {t['params']['layers']} layers, ...",
             f"{t['value']:.3f}") for t in trials["trials"][:3]] + [("...", "...")]
    ax.text(0.35, H - 0.85, "settings tried", ha="left", va="center", fontsize=11.5, color=MUTED)
    ax.text(5.2, H - 0.85, "one score", ha="center", va="center", fontsize=11.5, color=MUTED)
    for i, (s, v) in enumerate(rows):
        yy = H - 1.35 - i * 0.48
        ax.text(0.35, yy, s, ha="left", va="center", fontsize=12, color=INK, family="monospace")
        ax.text(5.2, yy, v, ha="center", va="center", fontsize=12, color=INK, family="monospace")
    box(ax, 0.2, 0.35, 5.6, 1.15, "→  next settings to try\n(never asks why a run failed)",
        "#f4f4f2", CAUSE_EC, fs=12.5)

    # Agent.
    x0 = 6.6
    ax.text(x0, H - 0.2, "The agent (diagnostician) reads", ha="left", va="top", fontsize=14,
            color=INK, fontweight="bold")
    items = ["errors for every target and every held-out family",
             "how many predictions are not physically valid, and where",
             "every run so far: settings, scores and CPU-hours",
             "its own earlier decisions and whether each helped",
             "the budget left and the options already tried"]
    for i, t in enumerate(items):
        yy = H - 0.85 - i * 0.5
        ax.plot(x0 + 0.12, yy, "o", ms=5, color=AGENT_EC)
        ax.text(x0 + 0.35, yy, t, ha="left", va="center", fontsize=12, color=INK)
    box(ax, x0, 0.35, 6.2, 1.15,
        "→  one decision: retune the ranges,\nchange the structure, or escalate to a human",
        AGENT_FC, AGENT_EC, fs=12.5)
    ax.plot([6.25, 6.25], [0.3, H - 0.2], color="#d9d9d6", lw=1.0)

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide5_views.{ext}", facecolor="white", bbox_inches="tight",
                    pad_inches=0.08)
    print("wrote", OUT / "slide5_views.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    symptoms_figure()
    views_figure()
