"""Figures for the final presentation: the 9 Dec study (progress.png) and the cost of labelling
the catalog with the GNN against solid FE (cost.png).

Usage (repo root):
    .venv/Scripts/python scripts/make_final_figures.py      # -> reports/figures/final/*.png

Inputs: runs/planted-<case>-{optuna,agent,rules}-44/trials.json (LOG.md 2026-12-07).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
OUT = ROOT / "reports" / "figures" / "final"

CASES = [("units_low_lr", "units_low_lr"), ("collapse", "collapse"), ("width_trap", "width_trap")]
# Categorical slots 1-3 in fixed order (validated all-pairs for colour-vision deficiency).
METHODS = [("optuna", "Optuna", "#2a78d6"), ("agent", "Agent loop", "#eb6834"),
           ("rules", "Rule-table loop", "#1baf7a")]
BUDGET = 44.0
INK, MUTED, GRID = "#1f1f1e", "#6b6b68", "#e4e4e1"


def best_so_far(case: str, method: str) -> tuple[list[float], list[float]]:
    """Cumulative CPU-hours after each run and the best loss reached so far."""
    t = json.loads((RUNS / f"planted-{case}-{method}-44" / "trials.json").read_text())
    trials = sorted(t["trials"], key=lambda r: r["number"])
    x, y, cpu, best = [0.0], [None], 0.0, float("inf")
    for r in trials:
        cpu += r.get("cpu_hours") or 0.0
        if r.get("value") is not None:
            best = min(best, r["value"])
        x.append(cpu)
        y.append(best if best < float("inf") else None)
    return x, y


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=11, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def progress():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), dpi=200)
    for ax, (case, label) in zip(axes, CASES):
        style(ax)
        finals = []
        for method, name, color in METHODS:
            x, y = best_so_far(case, method)
            pts = [(a, b) for a, b in zip(x, y) if b is not None]
            xs, ys = zip(*pts)
            ax.step(xs, ys, where="post", color=color, linewidth=2, label=name, zorder=3)
            ax.plot(xs[-1], ys[-1], "o", color=color, markersize=7, zorder=4,
                    markeredgecolor="white", markeredgewidth=1.5)
            finals.append((ys[-1], xs[-1], color))
        ax.axvline(BUDGET, color=MUTED, linewidth=1, linestyle=(0, (3, 3)), zorder=1)
        ax.set_title(label, fontsize=13, color=INK, loc="left", family="monospace")
        ax.set_xlabel("CPU-hours used", fontsize=11, color=MUTED)
        ax.set_xlim(0, 62)
        label_x = max(xe for _, xe, _ in finals) + 1.5   # labels in one column, right of every line
        # Final values as direct labels, nudged apart when close.
        finals.sort()
        placed = []
        lo, hi = ax.get_ylim()
        gap = (hi - lo) * 0.09
        for v, xe, color in finals:
            yv = v
            while any(abs(yv - p) < gap for p in placed):
                yv += gap
            placed.append(yv)
            ax.annotate(f"{v:.3f}", (xe, v), xytext=(label_x, yv), fontsize=11,
                        color=INK, va="center", annotation_clip=False)
    axes[0].set_ylabel("Best validation loss so far", fontsize=11, color=MUTED)
    axes[0].text(BUDGET, axes[0].get_ylim()[1], " budget", color=MUTED, fontsize=10, va="top")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=12,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "progress.png", facecolor="white")
    plt.close(fig)


# Time to label the 17,087-cell catalog (one load case each), from measurements on this laptop:
# scripts/time_gnn_inference.py and scripts/time_fe_voxel.py (runs/logs/fe-timing.log).
N_CATALOG = 17087
COST = [  # label, CPU-seconds for the whole catalog (summed over threads)
    ("GNN, prediction only\n(4.5 CPU-ms per lattice)", N_CATALOG * 4.543e-3),
    ("GNN, incl. reading and graph building\n(20.6 CPU-ms per lattice)", N_CATALOG * (4.543e-3 + 16.03e-3)),
    ("Solid voxel FE, relative density 0.01\n(285k DOF, 61 CPU-s per cell)", N_CATALOG * 61.1),
    ("Solid voxel FE, relative density 0.1\n(295k DOF, 341 CPU-s per cell)", N_CATALOG * 341.1),
]


def human(sec):
    for unit, size in (("days", 86400), ("h", 3600), ("min", 60)):
        if sec >= size:
            return f"{sec / size:.1f} {unit}" if sec / size < 10 else f"{sec / size:.0f} {unit}"
    return f"{sec:.0f} s"


def cost():
    fig, ax = plt.subplots(figsize=(10, 3.4), dpi=200)
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    labels, secs = zip(*COST)
    y = range(len(COST))[::-1]
    colors = ["#eb6834", "#eb6834", "#2a78d6", "#2a78d6"]
    ax.barh(list(y), secs, color=colors, height=0.55, zorder=3)
    ax.set_xscale("log")
    ax.set_yticks(list(y), labels, fontsize=11, color=INK)
    for yi, sec in zip(y, secs):
        ax.text(sec * 1.25, yi, human(sec), va="center", fontsize=12, color=INK)
    ticks = [1, 60, 3600, 86400, 86400 * 30, 86400 * 365]
    ax.set_xticks(ticks, ["1 s", "1 min", "1 h", "1 day", "1 month", "1 year"])
    ax.set_xlim(1, 86400 * 365 * 3)
    ax.set_xlabel("CPU time to compute the 17,087-cell catalog on this laptop (one load case per cell; log scale)",
                  fontsize=10, color=MUTED)
    fig.tight_layout()
    fig.savefig(OUT / "cost.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    progress()
    cost()
    print("wrote", OUT / "progress.png", OUT / "cost.png")
