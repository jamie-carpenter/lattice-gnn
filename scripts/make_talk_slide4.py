"""Slide 4 of the 10-minute talk: what a lattice family is, how the split holds families out,
and how the default surrogate does on families it has never seen.

Usage (repo root):
    .venv/Scripts/python scripts/make_talk_slide4.py

Writes, in reports/figures/talk/:
  slide4_families.{png,pdf}  one example family (four of its cells) and the 456 families of the
                             locked split (splits/main.json) as tiles, grouped by crystal system and
                             coloured by train / validation / test.
  slide4_parity.{png,pdf}    predicted against simulated Ex for the default model (runs/main-full,
                             no PD layer) on the 2,032 validation lattices, non-PD predictions in
                             orange (lattice_gnn.evaluate.is_positive_definite).
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))
import make_talk_slide2 as s2  # noqa: E402  (shared style)
import render_unit_cells as cells  # noqa: E402
from lattice_gnn.evaluate import is_positive_definite  # noqa: E402
from lattice_gnn.splits import crystal_system, family, read_names  # noqa: E402

OUT = ROOT / "reports" / "figures" / "talk"
INK, MUTED = s2.INK, s2.MUTED
COL = {"train": "#cfcfcb", "val": "#257de0", "test": "#00a383"}
LABEL = {"train": "training", "val": "validation", "test": "test"}
SYSTEMS = [("cub", "cubic"), ("tet", "tetragonal"), ("ort", "orthorhombic"), ("hex", "hexagonal"),
           ("trig", "trigonal"), ("mon", "monoclinic")]
EXAMPLE_FAMILY = "cub_Z06.0"
EXAMPLE_CELLS = ["cub_Z06.0_E1", "cub_Z06.0_E947", "cub_Z06.0_E2969", "cub_Z06.0_R1627"]
BIG = 200  # families above this size always go to training (splits/main.json meta max_family)


def families_figure():
    names = read_names(cells.CATALOG)
    size = collections.Counter(family(n) for n in names)
    split = json.loads((ROOT / "splits" / "main.json").read_text())
    part = {f: p for p in ("train", "val", "test") for f in split[p]}
    systems_present = {crystal_system(f) for f in size}
    systems = [(k, v) for k, v in SYSTEMS if k in systems_present]
    assert len(systems) == len(systems_present), systems_present

    fig = plt.figure(figsize=(11.5, 6.6), dpi=200)
    # Top: one family, four of its cells.
    recs = cells.parse(set(EXAMPLE_CELLS))
    fig.text(0.015, 0.975, f"One family = same crystal system and average connectivity Z",
             ha="left", va="top", fontsize=15, color=INK, fontweight="bold")
    fig.text(0.015, 0.925, f"Example: family {EXAMPLE_FAMILY} (cubic, Z = 6), {size[EXAMPLE_FAMILY]} cells, "
             f"all held out for {LABEL[part[EXAMPLE_FAMILY]]}. Four of them:",
             ha="left", va="top", fontsize=12.5, color=INK)
    for i, n in enumerate(EXAMPLE_CELLS):
        ax = fig.add_axes([0.03 + i * 0.165, 0.555, 0.15, 0.34], projection="3d")
        cells.draw(ax, recs[n], label=False)
        ax.set_title(n + "\n" + rf"$E_x/E_s$ = {s2.sci(recs[n]['Ex'])}", fontsize=11, color=INK,
                     pad=-6, y=-0.12)
    fig.text(0.70, 0.75, "related, but not identical:\nsame symmetry and connectivity,\n"
             "different strut arrangements\nand stiffness", ha="left", va="center", fontsize=12, color=INK,
             linespacing=1.35)

    # Bottom: every family as a tile, grouped by crystal system.
    ax = fig.add_axes([0.015, 0.02, 0.97, 0.43])
    ax.set_axis_off()
    fig.text(0.015, 0.47, f"All {len(size)} families, split whole: no family appears in two parts",
             ha="left", va="bottom", fontsize=15, color=INK, fontweight="bold")
    cols, gap = 20, 1.4
    order = {"train": 0, "val": 1, "test": 2}
    x0 = 0.0
    for key, label in systems:
        fams = sorted((f for f in size if crystal_system(f) == key),
                      key=lambda f: (order[part[f]], -size[f]))
        ncol = min(cols, max(4, int(np.ceil(np.sqrt(len(fams) * 1.4)))))
        for j, f in enumerate(fams):
            r, c = divmod(j, ncol)
            ax.add_patch(Rectangle((x0 + c, -r), 0.86, 0.86, fc=COL[part[f]], ec="none"))
            if size[f] > BIG:  # always-train large family: dark outline
                ax.add_patch(Rectangle((x0 + c, -r), 0.86, 0.86, fc="none", ec=INK, lw=1.1))
        ax.text(x0, 1.35, f"{label}\n{len(fams)} families", ha="left", va="bottom", fontsize=11.5,
                color=INK, linespacing=1.15)
        x0 += ncol + gap
    nrows = max(int(np.ceil(sum(1 for f in size if crystal_system(f) == k) /
                            min(cols, max(4, int(np.ceil(np.sqrt(sum(1 for f in size if crystal_system(f) == k) * 1.4)))))))
                for k, _ in systems)
    ax.set_xlim(-0.2, x0 - gap + 0.2)
    ax.set_ylim(-nrows - 2.2, 2.9)
    ax.set_aspect("equal")
    # Legend with counts.
    ly = -nrows - 0.9
    lx = 0.0
    for p in ("train", "val", "test"):
        n_f, n_l = len(split[p]), split["meta"]["lattices"][p]
        ax.add_patch(Rectangle((lx, ly - 0.43), 0.86, 0.86, fc=COL[p], ec="none"))
        ax.text(lx + 1.3, ly, f"{LABEL[p]}: {n_f} families, {n_l:,} cells", ha="left", va="center",
                fontsize=12, color=INK)
        lx += 17.5
    n_big = sum(1 for f in size if size[f] > BIG)
    ax.add_patch(Rectangle((lx, ly - 0.43), 0.86, 0.86, fc=COL["train"], ec=INK, lw=1.1))
    ax.text(lx + 1.3, ly, f"{n_big} families over {BIG} cells: always training", ha="left", va="center",
            fontsize=12, color=INK)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide4_families.{ext}", facecolor="white")
    print("wrote", OUT / "slide4_families.png")
    print({k: sum(1 for f in size if crystal_system(f) == k) for k, _ in systems})


def parity_figure():
    d = np.load(ROOT / "runs" / "main-full" / "val_pred.npz", allow_pickle=True)
    pred, true = d["pred"], d["true"]
    pd_ok = is_positive_definite(pred)
    ev = json.loads((ROOT / "runs" / "main-full" / "eval.json").read_text())
    assert int((~pd_ok).sum()) == ev["pd"]["non_pd"], (int((~pd_ok).sum()), ev["pd"]["non_pd"])
    x, y = 10.0 ** true[:, 0], 10.0 ** pred[:, 0]          # Ex/Es (targets are log10 moduli)
    err = (10 ** np.abs(pred[:, 0] - true[:, 0]) - 1) * 100
    n_fam = len({family(str(n)) for n in d["names"]})

    fig, ax = plt.subplots(figsize=(6.4, 6.0), dpi=200)
    lo, hi = min(x.min(), y.min()) / 2, max(x.max(), y.max()) * 2
    t = np.array([lo, hi])
    band = ax.fill_between(t, t / 2, t * 2, color="#ececea", lw=0, zorder=0)
    line, = ax.plot(t, t, color=INK, lw=1.0, zorder=1)
    ok = ax.scatter(x[pd_ok], y[pd_ok], s=7, color=COL["val"], alpha=0.45, lw=0, zorder=2, rasterized=True)
    bad = ax.scatter(x[~pd_ok], y[~pd_ok], s=14, color=s2.STRETCH, alpha=0.9, lw=0, zorder=3,
                     rasterized=True)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel(r"simulated $E_x/E_s$ (catalog)")
    ax.set_ylabel(r"predicted $E_x/E_s$ (surrogate)")
    ax.set_title(f"{len(x):,} lattices in {n_fam} families never seen in training",
                 fontsize=13, color=INK, loc="left")
    ax.legend([line, band, ok, bad],
              ["perfect prediction", "within a factor of 2", "physically valid prediction",
               f"not physically valid: {(~pd_ok).sum()} ({(~pd_ok).mean():.1%})"],
              loc="upper left", fontsize=11, frameon=False, markerscale=2.2, handlelength=1.6)
    ax.text(0.96, 0.04, f"median error in $E_x$: {np.median(err):.0f}%", transform=ax.transAxes,
            fontsize=12, color=INK, ha="right", va="bottom")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide4_parity.{ext}", facecolor="white")
    print("wrote", OUT / "slide4_parity.png")
    print(f"non-PD {(~pd_ok).sum()} of {len(x)}; median Ex error {np.median(err):.1f}%; "
          f"within factor 2: {np.mean(np.abs(pred[:, 0] - true[:, 0]) < np.log10(2)):.1%}")


if __name__ == "__main__":
    families_figure()
    parity_figure()
