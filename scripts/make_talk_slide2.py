"""Slide 2 of the 10-minute talk: topology, not connectivity alone, sets lattice stiffness.

Usage (repo root):
    .venv/Scripts/python scripts/make_talk_slide2.py

Writes reports/figures/talk/slide2_stiffness.{png,pdf}: four catalog cells (2 x 2 tiles), the
modulus-density chart with the ideal stretch- (slope 1) and bending-dominated (slope 2) lines and
the four cells at relative density 0.01. It also prints, for the slide's connectivity callout,
the spread of Ex among catalog cells with the same Z. Ex is the catalog's normalized Young's modulus in x (Es = 1 MPa, relative density
0.01 for every cell [Lumpe & Stankovic 2021]).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_unit_cells as cells  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "figures" / "talk"
RHO = 0.01  # relative density of every catalog cell

# Highlighted cells, numbered from stiffest to softest; label = plain-language name.
PICKS = [
    ("cub_Z06.0_E1", "simple cubic"),
    ("tet_Z04.0_E5", "tetragonal"),
    ("cub_Z12.0_E19", "cubic"),
    ("cub_Z08.0_E3", "body-centred cubic"),
]

INK, MUTED, GRID = "#191919", "#666666", "#d9d9d9"
STRETCH, BEND = "#f47230", "#257de0"  # reference palette slots 2 and 1
CLOUD = "#b8b8b8"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 16,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.9,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "xtick.major.size": 6, "ytick.major.size": 6,
    "xtick.labelsize": 15, "ytick.labelsize": 15, "axes.labelsize": 17,
    "xtick.minor.size": 2.5, "ytick.minor.size": 2.5,
})


def read_catalog():
    """Name, Z and Ex of every catalog record that has stiffness data."""
    names, Z, Ex = [], [], []
    name = z = None
    with cells.CATALOG.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("Name:"):
                name, z = line.split(":", 1)[1].strip(), None
            elif line.startswith("Average connectivity"):
                z = float(line.split("=")[1])
            elif line.startswith("Ex ") and name is not None and z is not None:
                m = re.match(r"Ex\s*=\s*([-+0-9.Ee]+)", line)
                if m:
                    names.append(name), Z.append(z), Ex.append(float(m.group(1)))
                name = None
    return names, np.array(Z), np.array(Ex)


def badge(ax, x, y, k, size=15):
    """Numbered marker: ink circle with a white digit."""
    ax.plot(x, y, "o", ms=size, mfc=INK, mec="white", mew=1.4, zorder=6)
    ax.text(x, y, str(k), color="white", ha="center", va="center", fontsize=size * 0.62,
            fontweight="bold", zorder=7)


def zlabel(k, z):
    """Bold 'Z_k = z' in mathtext, tying a chart point to cell k."""
    return rf"$\mathbf{{Z_{{{k}}} = {z:g}}}$"


def sci(v):
    """3.3e-3 -> $3.3\times10^{-3}$"""
    exp = int(np.floor(np.log10(v)))
    return rf"${v / 10 ** exp:.1f}\times10^{{{exp}}}$"


def line_angle(ax, x0, f):
    """On-screen angle (degrees) of the curve y = f(x) at x0, for rotating a label along it."""
    p = ax.transData.transform([(x0, f(x0)), (x0 * 1.5, f(x0 * 1.5))])
    d = p[1] - p[0]
    return np.degrees(np.arctan2(d[1], d[0]))


def main():
    names, Z, Ex = read_catalog()
    pos = Ex > 0
    print(f"catalog records with stiffness: {len(Ex)}; Ex > 0: {pos.sum()}")
    recs = cells.parse({n for n, _ in PICKS})
    picks = [(k + 1, n, lab, recs[n]["Z"], recs[n]["Ex"]) for k, (n, lab) in enumerate(PICKS)]
    spread = picks[0][4] / picks[-1][4]
    print("picks:", [(n, z, e) for _, n, _, z, e in picks], f"spread {spread:.0f}x")

    fig = plt.figure(figsize=(10.0, 6.0), dpi=220)
    outer = fig.add_gridspec(1, 2, width_ratios=[1.4, 2.0], wspace=0.22,
                             left=0.005, right=0.985, top=0.97, bottom=0.13)
    cg = outer[0].subgridspec(2, 2, wspace=0.02, hspace=0.3)

    # Left: the four cells, 2 x 2 x 2 tiling each, numbered, with Z_k in bold underneath.
    for i, (k, n, lab, z, e) in enumerate(picks):
        ax = fig.add_subplot(cg[i // 2, i % 2], projection="3d")
        cells.draw(ax, recs[n], label=False)
        ax.set_title(lab, fontsize=14, color=INK, pad=-2)
        ax.text2D(0.5, -0.02, zlabel(k, z), transform=ax.transAxes, ha="center", va="top",
                  fontsize=18, color=INK)
        bb = ax.get_position()
        b = fig.add_axes([bb.x0 - 0.004, bb.y1 - 0.05, 0.04, 0.06])
        b.set_axis_off(); b.set_xlim(0, 1); b.set_ylim(0, 1)
        badge(b, 0.5, 0.5, k, size=20)

    # Right: modulus-density chart.
    ax = fig.add_subplot(outer[1])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1e-3, 1); ax.set_ylim(1e-7, 1)
    rho = np.logspace(-3, 0, 50)
    ax.plot(rho, rho, color=STRETCH, lw=2.6, ls=(0, (6, 3)))
    ax.plot(rho, rho ** 2, color=BEND, lw=2.6, ls=(0, (6, 3)))
    fig.canvas.draw()  # fix the axes layout before measuring on-screen angles
    a1 = line_angle(ax, 0.035, lambda x: x)
    a2 = line_angle(ax, 0.2, lambda x: x ** 2)
    ax.text(0.035, 0.035 * 2.2, r"stretching, $n = 1$", rotation=a1,
            rotation_mode="anchor", ha="center", va="bottom", fontsize=16, color=STRETCH)
    ax.text(0.2, 0.04 / 3.0, r"bending, $n = 2$", rotation=a2,
            rotation_mode="anchor", ha="center", va="top", fontsize=16, color=BEND)
    ax.axvline(RHO, color=MUTED, lw=0.9, ls=":", zorder=1)
    ax.text(RHO * 1.1, 1.4e-7, r"$\bar\rho = 0.01$", color=MUTED, fontsize=14, va="bottom")
    # Points at their true position, each labelled with its connectivity Z. Labels sit where the
    # reference lines leave room: Z = 12 to the left (it would cross the bending line on the right).
    label_xy = {1: (0.0125, 4.8e-3, "left"), 2: (0.0125, 1.9e-3, "left"),
                3: (0.0084, 1.11e-3, "right"), 4: (0.0125, 9.18e-6, "left")}
    for k, n, lab, z, e in picks:
        lx, ly, ha = label_xy[k]
        ax.plot([RHO, lx], [e, ly], color=MUTED, lw=0.8, zorder=4)
        ax.plot(RHO, e, "o", ms=8, mfc=INK, mec="white", mew=1, zorder=5)
        ax.text(lx * (1.03 if ha == "left" else 0.97), ly, zlabel(k, z), ha=ha, va="center",
                fontsize=17, color=INK, zorder=7)
    ax.set_xlabel(r"relative density, $\bar\rho = \rho^*/\rho_s$")
    ax.set_ylabel(r"relative modulus, $E^*/E_s$")

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide2_stiffness.{ext}", facecolor="white")
    print("wrote", OUT / "slide2_stiffness.png")
    for zz in (4, 6, 8, 12):
        sel = pos & (np.abs(Z - zz) < 1e-6)
        print(f"Z = {zz}: n = {sel.sum()}, Ex {Ex[sel].min():.2e} to {Ex[sel].max():.2e} "
              f"({np.log10(Ex[sel].max() / Ex[sel].min()):.1f} decades)")
    print(f"Z range {Z[pos].min()} to {Z[pos].max()}")


if __name__ == "__main__":
    main()
