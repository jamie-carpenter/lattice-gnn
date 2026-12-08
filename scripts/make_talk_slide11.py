"""Slide 11 of the 10-minute talk: what broke, and what the AI costs.

Usage (repo root):
    .venv/Scripts/python scripts/make_talk_slide11.py

Writes reports/figures/talk/
  slide11_failure.{png,pdf}  the expired sign-in: before (errors logged as forced escalations, so a
                             study could run on decisions the AI never made) and after (a failed
                             call stops the run). LOG.md, 2026-11-24 entry; agents/diagnostician.
  slide11_cost.{png,pdf}     per 44 CPU-hour study: total AI call time against training CPU-hours,
                             log scale, with the AI cost in US$. Data: runs/planted-<case>-agent-44/
                             agent/response-*.json (total_cost_usd, duration_ms) and trials.json.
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
import make_talk_slide2 as s2  # noqa: E402  (shared style: rcParams, colours)

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
OUT = ROOT / "reports" / "figures" / "talk"
INK, MUTED = s2.INK, s2.MUTED
AI_EDGE, AI_FILL = s2.STRETCH, "#fde3d3"
CODE_FILL = "#f4f4f2"
BAD_FILL = "#fbe9e9"
BAD_EDGE = "#c0392b"
CASES = [("collapse", "Collapse"), ("units_low_lr", "Units error"), ("width_trap", "Width trap")]


def rbox(ax, x, y, w, h, text, fc=CODE_FILL, ec=INK, lw=1.3, bold=False, color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1", fc=fc,
                                ec=ec, lw=lw, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=12.5, color=color,
            fontweight="bold" if bold else "normal", linespacing=1.3, zorder=3)


def arrow(ax, x0, x1, y, color=INK):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=16, color=color,
                                 lw=1.4, zorder=1, shrinkA=1, shrinkB=1))


def failure_figure() -> None:
    W, H = 16.6, 4.6
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    bw, bh, gap = 2.45, 1.05, 0.5
    x0 = 1.45
    # before
    yb = 2.85
    ax.text(0.3, yb + bh / 2, "Before", ha="left", va="center", fontsize=15, fontweight="bold",
            color=INK)
    steps = ["sign-in to the AI\nservice expires", "every AI call returns\nan error",
             "error read as an\ninvalid answer", "logged as a “forced\nescalation”"]
    for i, s in enumerate(steps):
        x = x0 + i * (bw + gap)
        rbox(ax, x, yb, bw, bh, s)
        arrow(ax, x + bw, x + bw + gap, yb + bh / 2)
    xl = x0 + 4 * (bw + gap)
    rbox(ax, xl, yb, W - 0.3 - xl, bh, "the study carries on with\ndecisions the AI never made",
         fc=BAD_FILL, ec=BAD_EDGE, lw=1.8, color=BAD_EDGE, bold=True)

    # after
    ya = 0.95
    ax.text(0.3, ya + bh / 2, "Now", ha="left", va="center", fontsize=15, fontweight="bold",
            color=INK)
    rbox(ax, x0, ya, bw, bh, "an AI call fails\n(any reason)")
    arrow(ax, x0 + bw, x0 + bw + gap, ya + bh / 2)
    rbox(ax, x0 + bw + gap, ya, 2 * bw + gap, bh, "the run stops with an error;\nnothing is logged as a decision",
         fc="white", lw=1.8)
    ax.text(x0 + 3 * (bw + gap) + 0.1, ya + bh / 2, "unit test checks this; found while\n"
            "preparing the planted-fault study", ha="left", va="center", fontsize=12, color=MUTED,
            style="italic", linespacing=1.3)
    ax.plot([0.3, W - 0.3], [2.3, 2.3], color=MUTED, lw=0.8, ls=(0, (1.5, 3)))

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide11_failure.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("wrote", OUT / "slide11_failure.png")


def cost_rows():
    rows = []
    for case, label in CASES:
        resp = sorted((RUNS / f"planted-{case}-agent-44" / "agent").glob("response-*.json"))
        calls = [json.loads(p.read_text()) for p in resp]
        usd = sum(c["total_cost_usd"] for c in calls)
        ai_h = sum(c["duration_ms"] for c in calls) / 3.6e6
        trials = json.loads((RUNS / f"planted-{case}-agent-44" / "trials.json").read_text())["trials"]
        cpu = sum(t.get("cpu_hours") or 0.0 for t in trials)
        rows.append(dict(label=label, calls=len(calls), usd=usd, ai_h=ai_h, cpu=cpu))
        print(f"{case:13s} {len(calls)} calls  ${usd:.2f}  AI {ai_h * 3600:.0f} s  training {cpu:.1f} CPU-h")
    return rows


def cost_figure() -> None:
    rows = cost_rows()
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([r["ai_h"], r["cpu"]], [y, y], color="#b8b8b4", lw=2.0, zorder=2)
        ax.plot(r["cpu"], y, "o", color="#555555", ms=12, zorder=3)
        ax.plot(r["ai_h"], y, "o", color=AI_EDGE, ms=12, zorder=3)
        ax.text(r["cpu"] * 1.35, y, f"training\n{r['cpu']:.0f} CPU-hours", va="center", ha="left",
                fontsize=12.5, color=INK, linespacing=1.2)
        ax.text(r["ai_h"] / 1.35, y, f"AI: {r['ai_h'] * 3600:.0f} s\nUS\\${r['usd']:.2f}, "
                f"{r['calls']} call{'s' if r['calls'] > 1 else ''}", va="center", ha="right",
                fontsize=12.5, color=INK, linespacing=1.2)
        ratio = float(f"{r['cpu'] / r['ai_h']:.2g}")    # two significant figures
        xm = (r["cpu"] * r["ai_h"]) ** 0.5
        ax.text(xm, y + 0.12, f"{ratio:,.0f}× longer", ha="center", va="bottom",
                fontsize=12, color=MUTED, style="italic")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["label"] for r in rows][::-1], fontsize=13.5)
    ax.tick_params(axis="y", which="both", left=False, right=False)
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1e3)
    ax.set_xlabel("hours per study (log scale)", fontsize=13)
    ax.tick_params(axis="x", labelsize=12)
    ax.xaxis.grid(True, which="major", color="#e4e4e0", lw=0.8, zorder=0)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    total = sum(r["usd"] for r in rows)
    ax.set_title(f"AI decisions are cheap next to training: US\\${total:.2f} for all three studies",
                 loc="left", fontsize=14, color=INK, pad=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide11_cost.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("wrote", OUT / "slide11_cost.png")


if __name__ == "__main__":
    failure_figure()
    cost_figure()
