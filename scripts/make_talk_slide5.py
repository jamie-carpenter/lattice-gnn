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
# The agent's three decision types (slide 7), one colour each.
ACTIONS = {"retune": ("retune", "#e3eefb", "#257de0"),
           "structure": ("modify structure", "#ece6f7", "#7b5ea7"),
           "escalate": ("escalate to a human", "#e9eaec", "#4a5260")}
AGENT_FC, AGENT_EC ="#fde3d3", s2.STRETCH          # orange: the AI agent, as in the deck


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
    W, H = 12.4, 5.15
    fig, ax = canvas(W, H)
    xs, ws = (0.05, 3.55, 7.4), (2.9, 3.2, 3.6)   # column x and width: symptom, cause, intervention
    # Column headers.
    for x, w, t in zip(xs, ws, ["Observed symptom", "Possible cause", "Candidate intervention"]):
        ax.text(x + w / 2, H - 0.05, t, ha="center", va="top", fontsize=17, color=INK,
                fontweight="bold")

    groups = [
        ("Non-positive-definite\npredictions", [
            ("Unconstrained\noutput layer", "Enable PD output layer", "structure", True),
            ("Under-training\n(learning rate too low)", "Raise the learning rate", "retune", False),
        ]),
        ("High error on\none family", [
            ("Poor learning-rate\nrange", "Revise learning-rate range", "retune", False),
            ("Corrupted labels\n(units error)", "Investigate and correct labels", "escalate", False),
            ("Family unlike\ntraining data", "Expand training data or revise model", "escalate", False),
        ]),
    ]
    row_h, gap_rows, gap_groups = 0.74, 0.14, 0.38
    y = H - 0.62
    for symptom, causes in groups:
        n = len(causes)
        block = n * row_h + (n - 1) * gap_rows
        ys = [y - i * (row_h + gap_rows) - row_h for i in range(n)]
        sh = 1.15
        sy = y - block / 2 - sh / 2
        box(ax, xs[0], sy, ws[0], sh, symptom, SYMPTOM_FC, SYMPTOM_EC, fs=16, bold=True, lw=1.6)
        for (cause, fix, act, rule), cy in zip(causes, ys):
            mid = cy + row_h / 2
            link(ax, (xs[0] + ws[0], sy + sh / 2), (xs[1], mid), lw=1.8)
            box(ax, xs[1], cy, ws[1], row_h, cause, CAUSE_FC, CAUSE_EC, fs=15, lw=1.4)
            link(ax, (xs[1] + ws[1], mid), (xs[2], mid), lw=1.8)
            label, fc, ec = ACTIONS[act]
            box(ax, xs[2], cy, ws[2], row_h, "", fc, ec, lw=1.6)
            ax.text(xs[2] + ws[2] / 2, mid + 0.14, fix, ha="center", va="center", fontsize=15,
                    color=INK, zorder=3)
            ax.text(xs[2] + ws[2] / 2, mid - 0.18, label, ha="center", va="center", fontsize=14,
                    color=ec, fontweight="bold", zorder=3)
            if rule:  # the rule table's fixed answer (agents/diagnostician/rules.py: non-PD -> PD layer)
                tx = xs[2] + ws[2] + 0.15
                ax.add_patch(FancyBboxPatch((tx, mid - 0.32), W - tx - 0.02, 0.64,
                                            boxstyle="round,pad=0,rounding_size=0.12",
                                            fc="#1e242c", ec="none", zorder=2))
                ax.text(tx + (W - tx - 0.02) / 2, mid, "rule-table\ndefault", ha="center",
                        va="center", fontsize=12.5, color="white", linespacing=1.15, zorder=3)
        y -= block + gap_groups

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide5_symptoms.{ext}", facecolor="white", bbox_inches="tight",
                    pad_inches=0.08)
    print("wrote", OUT / "slide5_symptoms.png")


def views_figure():
    W, H = 12.4, 4.25
    fig, ax = canvas(W, H)
    fs = 16

    # Conventional optimization: Optuna, which sees settings and the validation loss.
    ax.text(0.15, H - 0.12, "Conventional optimization: Optuna", ha="left", va="top", fontsize=18,
            color=INK, fontweight="bold")
    ax.text(0.15, H - 0.55, "automated search (TPE) over the training settings", ha="left", va="top",
            fontsize=fs - 1, color=MUTED)
    # The first three trials of runs/planted-width_trap-optuna-44/trials.json (validation loss).
    trials = json.loads((ROOT / "runs" / "planted-width_trap-optuna-44" / "trials.json").read_text())
    rows = [(f"lr {t['params']['lr']:.1e}, width {t['params']['hidden']}, {t['params']['layers']} layers",
             f"{t['value']:.3f}") for t in trials["trials"][:3]]
    ax.text(0.3, H - 1.18, "trial settings", ha="left", va="center", fontsize=fs - 2, color=MUTED)
    ax.text(5.3, H - 1.18, "validation loss", ha="center", va="center", fontsize=fs - 2, color=MUTED)
    for i, (s, v) in enumerate(rows):
        yy = H - 1.6 - i * 0.4
        ax.text(0.3, yy, s, ha="left", va="center", fontsize=fs - 2, color=INK, family="monospace")
        ax.text(5.3, yy, v, ha="center", va="center", fontsize=fs - 2, color=INK, family="monospace")
    box(ax, 0.15, 0.05, 5.75, 0.95, "→  next configuration to try\n(no explicit fault diagnosis)",
        "#f4f4f2", CAUSE_EC, fs=fs)

    # LLM-guided optimization: the agent reads the full evaluation and steers Optuna.
    x0 = 6.45
    ax.text(x0, H - 0.12, "LLM-guided optimization", ha="left", va="top", fontsize=18,
            color=INK, fontweight="bold")
    ax.text(x0, H - 0.55, "the agent reads the evaluation and steers Optuna", ha="left", va="top",
            fontsize=fs - 1, color=MUTED)
    items = ["errors per target and per held-out family",
             "non-PD predictions: how many, and where",
             "trial history: settings, losses, CPU-hours",
             "earlier decisions and their observed effect"]
    for i, t in enumerate(items):
        yy = H - 1.18 - i * 0.4
        ax.plot(x0 + 0.1, yy, "o", ms=6, color=AGENT_EC)
        ax.text(x0 + 0.32, yy, t, ha="left", va="center", fontsize=fs - 1, color=INK)
    box(ax, x0, 0.05, 5.9, 0.95,
        "→  one decision per round: retune Optuna's ranges,\nmodify the model structure, or escalate",
        AGENT_FC, AGENT_EC, fs=fs)
    ax.plot([6.18, 6.18], [0.05, H - 0.12], color="#d9d9d6", lw=1.0)

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide5_views.{ext}", facecolor="white", bbox_inches="tight",
                    pad_inches=0.08)
    print("wrote", OUT / "slide5_views.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    symptoms_figure()
    views_figure()
