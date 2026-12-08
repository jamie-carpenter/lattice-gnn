"""Slide 8 of the 10-minute talk: the budget must charge real cost.

Usage (repo root):
    .venv/Scripts/python scripts/make_talk_slide8.py

Writes reports/figures/talk/slide8_pilot.{png,pdf}: the 20 runs of the Lab Report 3 pilot
(runs/agent-pilot, 5-11 Nov, budget = 20 runs), one bar per run, height = wall-clock hours, colour =
network width, hatched = trained badly (loss > 0.2). The pilot recorded no CPU-hours, so the time is
config.json -> eval.json file times (as in scripts/check_demo_numbers.py), standby pauses included.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_talk_slide2 as s2  # noqa: E402  (shared style: rcParams, colours)

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "runs" / "agent-pilot"
OUT = ROOT / "reports" / "figures" / "talk"
INK, MUTED = s2.INK, s2.MUTED
WIDTH_COL = {64: "#c8c8c4", 128: "#c8c8c4", 256: s2.BEND, 512: s2.STRETCH}
BAD = 0.2


def load():
    rows = []
    for t in json.loads((RUN / "trials.json").read_text())["trials"]:
        f = RUN / t["run_id"]
        hours = ((f / "eval.json").stat().st_mtime - (f / "config.json").stat().st_mtime) / 3600
        rows.append(dict(round=t["round"], width=t["params"]["hidden"], loss=t["value"], hours=hours))
    return rows


def main() -> None:
    rows = load()
    total = sum(r["hours"] for r in rows)
    wide = sum(r["hours"] for r in rows if r["width"] == 512)
    bad = sum(r["hours"] for r in rows if r["loss"] > BAD)
    print(f"total {total:.0f} h, width 512 {wide:.0f} h, trained badly {bad:.0f} h")

    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    xs = [i + 0.8 * r["round"] for i, r in enumerate(rows)]
    for x, r in zip(xs, rows):
        col = WIDTH_COL[r["width"]]
        if r["loss"] > BAD:
            ax.bar(x, r["hours"], 0.78, fc="white", ec=col, lw=1.6, hatch="///", zorder=2)
        else:
            ax.bar(x, r["hours"], 0.78, fc=col, ec="none", zorder=2)

    # rounds
    for k in range(4):
        sel = [x for x, r in zip(xs, rows) if r["round"] == k]
        ax.text((sel[0] + sel[-1]) / 2, -1.6, f"round {k}", ha="center", va="top", fontsize=13,
                color=MUTED)
    # the decision that opened width 512 (after round 1)
    xm = (xs[9] + xs[10]) / 2
    ax.annotate("agent allows\nwidth 512", xy=(xm, 6.2), xytext=(xm, 14.5), ha="center",
                va="bottom", fontsize=13, color=s2.STRETCH, linespacing=1.2,
                arrowprops=dict(arrowstyle="-|>", color=s2.STRETCH, lw=1.4))

    ax.text(0.015, 0.97, "budget: 20 runs  →  every bar cost the same: one run\n"
            f"total {total:.0f} h (6 days); width-512 runs {wide:.0f} h; "
            f"badly trained runs {bad:.0f} h",
            transform=ax.transAxes, ha="left", va="top", fontsize=13, color=INK, linespacing=1.5)

    ax.set_xlim(xs[0] - 0.8, xs[-1] + 0.8)
    ax.set_ylim(0, 24)
    ax.set_xticks([])
    ax.tick_params(axis="x", which="both", bottom=False, top=False)
    ax.set_ylabel("wall-clock hours per run", fontsize=14)
    ax.tick_params(axis="y", labelsize=12.5)
    ax.yaxis.grid(True, color="#e4e4e0", lw=0.8, zorder=0)
    ax.set_axisbelow(True)

    handles = [Patch(fc=WIDTH_COL[64], ec="none", label="width 64–128"),
               Patch(fc=WIDTH_COL[256], ec="none", label="width 256"),
               Patch(fc=WIDTH_COL[512], ec="none", label="width 512"),
               Patch(fc="white", ec=INK, hatch="///", label="trained badly")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False,
              fontsize=12.5, handlelength=1.6, columnspacing=2.2)
    fig.text(0.01, 0.005, "Lab Report 3 pilot, 5–11 Nov. Wall-clock time including laptop standby "
             "pauses; the pilot did not record CPU-hours.", fontsize=11, color=MUTED, ha="left",
             va="bottom")

    fig.tight_layout(rect=(0, 0.04, 1, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide8_pilot.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.05)
    print("wrote", OUT / "slide8_pilot.png")


if __name__ == "__main__":
    main()
