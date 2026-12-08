"""Render example unit cells from the Lumpe & Stankovic catalog for the presentation background.

Usage (repo root):
    .venv/Scripts/python scripts/render_unit_cells.py                 # default selection
    .venv/Scripts/python scripts/render_unit_cells.py NAME [NAME ...]  # catalog names, e.g. cub_Z06.0_E1

Writes reports/figures/final/unit_cells.png (a row of lattices, each a 2 x 2 x 2 tiling of one cell with that cell outlined, each labelled with its family,
average connectivity Z and normalized Ex) and one PNG per cell in reports/figures/final/cells/.
Nodes are drawn at their fractional positions scaled by the cell parameters a, b, c (all
catalog cells shown here are orthogonal; oblique cells are drawn with their angles applied).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "Unit_Cell_Catalog" / "Unit_Cell_Catalog.txt"
OUT = ROOT / "reports" / "figures" / "final"
STRUT, NODE, INK, MUTED = "#2a78d6", "#1f1f1e", "#1f1f1e", "#6b6b68"


def parse(names: set[str]) -> dict[str, dict]:
    """Read only the named records from the catalog."""
    found, rec, section = {}, None, None
    with CATALOG.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("Name:"):
                if rec and rec["name"] in names:
                    found[rec["name"]] = rec
                rec, section = {"name": line.split(":", 1)[1].strip(), "nodes": [], "bars": []}, None
                if len(found) == len(names):
                    break
                continue
            if rec is None:
                continue
            if line.startswith("Normalized unit cell parameters"):
                section = "cell"
            elif line.startswith("Average connectivity"):
                rec["Z"] = float(line.split("=")[1])
            elif line.startswith("Ex "):
                rec["Ex"] = float(line.split(",")[0].split("=")[1])
            elif line.startswith("Nodal positions"):
                section = "nodes"
            elif line.startswith("Bar connectivities"):
                section = "bars"
            elif line.startswith("---") or not line.strip():
                section = None if section in ("nodes", "bars") else section
            elif section == "cell":
                rec["cell"] = [float(v) for v in line.split(",")]
                section = None
            elif section == "nodes":
                rec["nodes"].append([float(v) for v in line.split()])
            elif section == "bars":
                i, j = line.split()[:2]
                rec["bars"].append((int(i) - 1, int(j) - 1))
        if rec and rec["name"] in names:
            found[rec["name"]] = rec
    missing = names - found.keys()
    if missing:
        raise SystemExit(f"not in catalog: {sorted(missing)}")
    return found


def lattice_vectors(a, b, c, alpha, beta, gamma):
    al, be, ga = (math.radians(v) for v in (alpha, beta, gamma))
    va = np.array([a, 0, 0])
    vb = np.array([b * math.cos(ga), b * math.sin(ga), 0])
    cx = c * math.cos(be)
    cy = c * (math.cos(al) - math.cos(be) * math.cos(ga)) / math.sin(ga)
    vc = np.array([cx, cy, math.sqrt(max(c * c - cx * cx - cy * cy, 0))])
    return np.vstack([va, vb, vc])


def draw(ax, rec, label=True, tiles=2):
    M = lattice_vectors(*rec["cell"])
    F = np.array(rec["nodes"])
    shifts = [np.array([i, j, k]) for i in range(tiles) for j in range(tiles) for k in range(tiles)]
    P = np.vstack([(F + t) @ M for t in shifts])
    n = len(F)
    bars = [(i + m * n, j + m * n) for m in range(len(shifts)) for i, j in rec["bars"]]
    # Cell outline (thin), then struts, then nodes.
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float) @ M  # one cell
    for i in range(8):
        for j in range(i + 1, 8):
            if bin(i ^ j).count("1") == 1:
                ax.plot(*zip(corners[i], corners[j]), color="#c9c9c5", lw=0.6, ls=(0, (2, 2)))
    for i, j in bars:
        ax.plot(*zip(P[i], P[j]), color=STRUT, lw=1.5, solid_capstyle="round")
    ax.scatter(*P.T, s=6, color=NODE, depthshade=False, zorder=5)
    ax.set_box_aspect(np.ptp(P, axis=0) + 1e-9)
    ax.view_init(elev=18, azim=-58)
    ax.set_axis_off()
    if label:
        family = rec["name"].rsplit("_", 1)[0]
        ax.set_title(f"{family}\nZ = {rec['Z']:.2f},  Ex = {rec['Ex']:.1e}", fontsize=11, color=INK,
                     family="monospace", pad=0)


DEFAULT = ["cub_Z06.0_E1", "cub_Z08.0_E3", "cub_Z12.0_E19", "tet_Z04.0_E5", "hex_Z08.0_E4"]


def main(names):
    recs = parse(set(names))
    (OUT / "cells").mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(3.0 * len(names), 3.4), dpi=200)
    for k, name in enumerate(names, start=1):
        ax = fig.add_subplot(1, len(names), k, projection="3d")
        draw(ax, recs[name])
        one = plt.figure(figsize=(3.2, 3.4), dpi=200)
        draw(one.add_subplot(projection="3d"), recs[name])
        one.savefig(OUT / "cells" / f"{name}.png", facecolor="white", bbox_inches="tight")
        plt.close(one)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.86, wspace=0.02)
    fig.savefig(OUT / "unit_cells.png", facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / "unit_cells.png")


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAULT)
