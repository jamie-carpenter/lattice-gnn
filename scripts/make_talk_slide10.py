"""Slide 10 of the 10-minute talk: results of the 9 Dec study.

Usage (repo root):
    .venv/Scripts/python scripts/make_talk_slide10.py

Writes reports/figures/talk/slide10_results.{png,pdf}: best validation loss so far against
CPU-hours used, for each planted case and decider; the part of a study after the 44 CPU-hour
budget (checked only between rounds) is faded and its labels give the best loss within budget (data: runs/planted-<case>-<method>-44/trials.json,
the same as scripts/make_final_figures.py `progress`), plus the answer-key scorecard
(LOG.md 2026-12-07, `planted score`), split into the choice of fix and the diagnosis.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_talk_slide2 as s2  # noqa: E402  (shared style: rcParams, colours)

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
OUT = ROOT / "reports" / "figures" / "talk"
INK, MUTED = s2.INK, s2.MUTED
BUDGET = 44.0
CASES = [("collapse", "Collapse"), ("units_low_lr", "Units error + low learning rate"),
         ("width_trap", "Width trap")]
METHODS = [("optuna", "Optuna alone", s2.BEND, "s"), ("agent", "Agent loop", s2.STRETCH, "o"),
           ("rules", "Rule-table loop", "#555555", "D")]
# answer-key checks (LOG.md 2026-12-07): group -> (case, check, agent passed, rule table passed)
CHECKS = [("Fix chosen", [("Collapse", "first decision lowers\nlearning rate enough", False, False),
                          ("Units error", "raises learning rate", True, False),
                          ("Width trap", "first decision drops\n512 or lowers rate", False, False)]),
          ("Diagnosis", [("Units error", "escalates, naming\nthe corrupted family", False, False)])]
FADE = 0.3                                        # alpha of the part after the budget
SYM = "DejaVu Sans"                               # STIX lacks the tick and cross glyphs


def best_so_far(case: str, method: str):
    t = json.loads((RUNS / f"planted-{case}-{method}-44" / "trials.json").read_text())
    x, y, cpu, best = [], [], 0.0, float("inf")
    for r in sorted(t["trials"], key=lambda r: r["number"]):
        cpu += r.get("cpu_hours") or 0.0
        if r.get("value") is not None:
            best = min(best, r["value"])
        if best < float("inf"):
            x.append(cpu)
            y.append(best)
    return x, y


def main() -> None:
    fig = plt.figure(figsize=(12.4, 5.1))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.3], wspace=0.5, left=0.07, right=0.995,
                          top=0.83, bottom=0.15)
    for k, (case, title) in enumerate(CASES):
        ax = fig.add_subplot(gs[0, k])
        finals = []
        for method, name, col, mk in METHODS:
            x, y = best_so_far(case, method)
            n_in = sum(xi <= BUDGET for xi in x)
            xs, ys = x[:n_in], y[:n_in]
            if n_in < len(x):                     # study ran past the budget: fade the rest
                xs, ys = xs + [BUDGET], ys + [ys[-1]]
                ax.step([BUDGET] + x[n_in:], [ys[-1]] + y[n_in:], where="post", color=col, lw=2.0,
                        alpha=FADE, zorder=2)
                ax.plot(x[-1], y[-1], mk, color=col, ms=6, mec="white", mew=1.0, alpha=FADE,
                        zorder=2)
            ax.step(xs, ys, where="post", color=col, lw=2.0, zorder=3)
            ax.plot(xs[-1], ys[-1], mk, color=col, ms=8, mec="white", mew=1.3, zorder=4)
            finals.append((ys[-1], xs[-1], col, method))
            print(f"{case:13s} {method:7s} best within budget {ys[-1]:.3f}; at end {y[-1]:.3f} "
                  f"({x[-1]:.1f} CPU-h, {len(x)} runs)")
        ax.axvline(BUDGET, color=MUTED, lw=1.0, ls=(0, (3, 3)), zorder=1)
        ax.set_xlim(0, 74)
        ax.set_xticks([0, 20, 40, 60])
        lo, hi = ax.get_ylim()
        if k == 0:
            ax.text(BUDGET + 0.8, hi - 0.02 * (hi - lo), "budget", color=MUTED, fontsize=13,
                    va="top", ha="left")
        # direct labels for the final values, nudged apart
        gap = 0.1 * (hi - lo)
        placed = []
        lx = 52.0                                 # one label column, right of every line
        for v, xe, col, method in sorted(finals):
            yv = v
            while any(abs(yv - p) < gap for p in placed):
                yv += gap
            placed.append(yv)
            bold = "bold" if v == min(f[0] for f in finals) else "normal"
            ax.annotate(f"{v:.3f}", (xe, v), xytext=(lx, yv), fontsize=14, color=INK,
                        va="center", fontweight=bold, annotation_clip=False, zorder=5,
                        bbox=dict(fc="white", ec="none", pad=0.5),
                        arrowprops=dict(arrowstyle="-", color=col, lw=0.8, shrinkA=0, shrinkB=5))
        ax.set_title(title, loc="left", fontsize=14.5, color=INK, pad=8)
        ax.set_xlabel("CPU-hours used", fontsize=14)
        ax.tick_params(labelsize=13)
        ax.yaxis.grid(True, color="#e4e4e0", lw=0.8, zorder=0)
        if k == 0:
            ax.set_ylabel("best validation loss so far", fontsize=14)

    handles = [Line2D([], [], color=col, lw=2.0, marker=mk, ms=8, mec="white", label=name)
               for _, name, col, mk in METHODS]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 1.01), ncol=3,
               frameon=False, fontsize=14, columnspacing=2.0)
    fig.text(0.07, 0.025, "Lower is better. Labels: best loss within the 44 CPU-hour budget (bold: lowest); "
             "faded: after the budget.\nOne study per method per case; seed-to-seed spread "
             "≈ 0.02 in loss.", fontsize=12.5, color=MUTED, ha="left", va="top",
             linespacing=1.35)
    fig.text(0.07, -0.115, "Agent vs Optuna: lower loss in 2 of 3 cases.   Agent vs rule table: "
             "lower by more than 0.02 in 1 of 3.", fontsize=13.5, color=INK, ha="left",
             va="top", fontweight="bold")

    # scorecard
    ax = fig.add_subplot(gs[0, 3])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.0, 1.06, "Answer-key checks", fontsize=15, color=INK, ha="left", va="bottom",
            transform=ax.transAxes)
    xa, xr = 0.75, 0.93
    ax.text(xa, 0.95, "agent", ha="center", va="center", fontsize=13, color=s2.STRETCH,
            fontweight="bold")
    ax.text(xr, 0.95, "rules", ha="center", va="center", fontsize=13, color="#555555",
            fontweight="bold")
    ax.plot([0, 1], [0.9, 0.9], color=INK, lw=0.8)
    y = 0.86
    for group, rows in CHECKS:
        ax.text(0.0, y, group, fontsize=14, color=INK, ha="left", va="center", fontweight="bold")
        for xx, i in ((xa, 2), (xr, 3)):
            ax.text(xx, y, f"{sum(row[i] for row in rows)} / {len(rows)}", fontsize=13, color=INK,
                    ha="center", va="center", fontweight="bold")
        y -= 0.045
        for case, text, a, r in rows:
            ax.text(0.0, y, case, fontsize=12, color=MUTED, ha="left", va="top", style="italic")
            ax.text(0.0, y - 0.055, text, fontsize=13, color=INK, ha="left", va="top",
                    linespacing=1.15)
            for xx, ok in ((xa, a), (xr, r)):
                ax.text(xx, y - 0.09, "✓" if ok else "✗", ha="center", va="center",
                        fontsize=18, family=SYM, color=s2.STRETCH if ok else "#9a9a96")
            y -= 0.105 + 0.052 * (text.count("\n") + 1)
        y -= 0.03
    ax.plot([0, 1], [y + 0.03, y + 0.03], color=INK, lw=0.8)
    ax.text(0.0, y - 0.03, "passed", fontsize=14, color=INK, ha="left", va="center",
            fontweight="bold")
    ax.text(xa, y - 0.03, "1 / 4", fontsize=14, color=INK, ha="center", va="center",
            fontweight="bold")
    ax.text(xr, y - 0.03, "0 / 4", fontsize=14, color=INK, ha="center", va="center",
            fontweight="bold")
    ax.text(0.0, y - 0.1, "pre-registered criterion not met\nsame decision type in 10/10 repeat calls\n"
            "Optuna alone makes no decisions to score", fontsize=12, color=MUTED, ha="left",
            va="top", style="italic", linespacing=1.3)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide10_results.{ext}", dpi=220, bbox_inches="tight", pad_inches=0.05)
    print("wrote", OUT / "slide10_results.png")


if __name__ == "__main__":
    main()
