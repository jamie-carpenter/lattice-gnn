"""Plots for the Lab Report 4 demo deck, from the run folders (no new training).

Usage:
    python scripts/make_lr4_figures.py            # every figure whose runs exist -> reports/figures/lr4/*.png
    python scripts/make_lr4_figures.py probes     # one figure

Figures:
  probes.png   validation loss per epoch of the four learning-rate probes (runs/probe-lr), with
               each run's final non-PD rate; the evidence behind the collapse and two_causes cases
  cost.png     CPU-hours of each planted case's round 0, split into width-512 runs and the rest,
               against the 22 CPU-hour budget (runs/planted-*)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import lattice_gnn.report  # noqa: E402,F401  (sets the shared plot style)

OUT = ROOT / "reports" / "figures" / "lr4"
RUNS = ROOT / "runs"
# Same categorical palette and order as the Lab Report 3 deck (scripts/make_demo_figures.py).
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED = "#1f2328", "#57606a"


def probes():
    runs = [("lr1e-1", "lr 1e-1", BLUE), ("lr3e-2", "lr 3e-2", ORANGE),
            ("lr5e-3", "lr 5e-3", AQUA), ("lr1e-5", "lr 1e-5", YELLOW)]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    nonpd = []
    for folder, label, color in runs:
        run = RUNS / "probe-lr" / folder
        hist = json.loads((run / "history.json").read_text())["epochs"]
        ev = json.loads((run / "eval.json").read_text())
        x = [h["epoch"] for h in hist]
        y = [h["val_loss"] for h in hist]
        ax.plot(x, y, color=color, lw=2, label=label)
        if folder in ("lr5e-3", "lr1e-5"):
            ax.annotate(f"{label}: non-PD {ev['pd']['non_pd_rate']:.3f}", (x[-1], y[-1]),
                        xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
        else:
            nonpd.append(ev["pd"]["non_pd_rate"])
    ax.text(42, 1.075, f"lr 1e-1, 3e-2: collapsed, stopped early; non-PD {max(nonpd):.3f}",
            fontsize=8, color=INK)
    ax.axhline(0.22, color=MUTED, lw=1, ls=(0, (3, 2)))
    ax.text(102, 0.245, "good runs, Lab Report 3", fontsize=8, color=MUTED)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation loss (standardized MSE)")
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 1.15)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.legend(loc="lower left", fontsize=8, frameon=False, ncol=4, bbox_to_anchor=(0.0, 0.02))
    ax.set_title("Collapsed runs (loss near 1) give no non-PD predictions", fontsize=10, loc="left")
    return fig


COST_CASES = [("collapse", "planted-collapse-agent"), ("units_low_lr", "planted-units_low_lr-agent"),
              ("width_trap", "planted-width_trap-agent"), ("control", "planted-control-frozen"),
              ("hidden_noise", "planted-hidden_noise-frozen"), ("two_causes", "planted-two_causes-frozen")]
BUDGET = 22.0


def cost():
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    names, wide, rest, n_wide, n_all = [], [], [], [], []
    for case, folder in COST_CASES:
        trials = [t for t in json.loads((RUNS / folder / "trials.json").read_text())["trials"]
                  if t["round"] == 0]
        w = [t["cpu_hours"] for t in trials if t["params"].get("hidden") == 512]
        names.append(case)
        wide.append(sum(w))
        rest.append(sum(t["cpu_hours"] for t in trials) - sum(w))
        n_wide.append(len(w))
        n_all.append(len(trials))
    y = list(range(len(names)))[::-1]
    ax.barh(y, wide, color=ORANGE, height=0.6, label="width-512 runs", edgecolor="white", linewidth=2)
    ax.barh(y, rest, left=wide, color=BLUE, height=0.6, label="width 64-256 runs",
            edgecolor="white", linewidth=2)
    for yi, a, b, k, n in zip(y, wide, rest, n_wide, n_all):
        ax.text(a + b + 0.3, yi, f"{a + b:.1f}  ({k} of {n} runs at 512)", va="center", fontsize=8, color=INK)
    ax.axvline(BUDGET, color=MUTED, lw=1, ls=(0, (3, 2)))
    ax.text(BUDGET + 0.3, max(y) + 0.55, "budget 22", fontsize=8, color=MUTED)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("CPU-hours spent in round 0")
    ax.set_xlim(0, 33)
    ax.set_ylim(-0.6, max(y) + 0.9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8, frameon=False)
    ax.set_title("Round 0 alone used a third to all of the budget, mostly on width 512",
                 fontsize=10, loc="left")
    return fig


SCORES = [  # from python -m agents.diagnostician.planted score runs/planted-* (LOG.md 2026-11-29)
    ("collapse", "agent ×10", "0/10 (retunes to 1e-4–1e-2)", "0/10 (key needs top below 3e-3)"),
    ("", "rule table", "0/1 (zoom stays at 0.012–0.1)", "0/1 (same)"),
    ("units_low_lr", "agent ×10", "raise lr 0/10 (escalates);\nnames tet_Z04.8 10/10", "raise lr 10/10 (1e-4–3e-3)"),
    ("", "rule table", "0/1 (forced escalation)", "0/1 (PD layer on)"),
    ("width_trap", "agent ×10", "0/10 (escalates)", "0/10 (PD layer on: non-PD 7.5%)"),
    ("", "rule table", "0/1 (forced escalation)", "0/1 (PD layer on)"),
    ("control", "agent / rules", "escalate 10 / forced", "retune 10 / retune"),
    ("hidden_noise", "agent / rules", "escalate 10 / forced", "retune 10 / retune; noise unseen"),
    ("two_causes", "agent / rules", "escalate 10 / forced", "raise lr 10 / PD layer on"),
]


def scores():
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    ax.axis("off")
    head = ["Case", "Decider", "Budget 22 CPU-h", "Round-0 cost + 22 CPU-h"]
    rows = [list(r) for r in SCORES]
    t = ax.table(cellText=rows, colLabels=head, loc="center", cellLoc="left", colLoc="left",
                 colWidths=[0.14, 0.13, 0.38, 0.35])
    t.auto_set_font_size(False)
    t.set_fontsize(8.5)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#d0d7de")
        cell.set_linewidth(0.6)
        cell.set_height(0.105 if r and "\n" in rows[r - 1][2] else 0.085)
        if r == 0:
            cell.set_text_props(weight="bold", color=INK)
            cell.set_facecolor("#f6f8fa")
        else:
            cell.set_facecolor("white")
            cell.set_text_props(color=INK)
            if r == 3 and c >= 2:                      # the one case the agent passes
                cell.set_text_props(weight="bold", color=INK)
    ax.set_title("First decisions, scored in code against keys fixed beforehand",
                 fontsize=10, loc="left")
    return fig


FIGURES = {"probes": probes, "cost": cost, "scores": scores}


def main(names):
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names or FIGURES:
        fig = FIGURES[name]()
        fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {OUT / name}.png")


if __name__ == "__main__":
    main(sys.argv[1:])
