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
    ("cub_Z12.0_E19", "cubic, Z = 12"),
    ("cub_Z08.0_E3", "body-centred cubic"),
]

INK, MUTED, GRID = "#191919", "#666666", "#d9d9d9"
STRETCH, BEND = "#f47230", "#257de0"  # reference palette slots 2 and 1
CLOUD = "#b8b8b8"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 13,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.9,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "xtick.major.size": 5, "ytick.major.size": 5,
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

    fig = plt.figure(figsize=(11.5, 6.4), dpi=200)
    outer = fig.add_gridspec(1, 2, width_ratios=[1.25, 2.1], wspace=0.2,
                             left=0.005, right=0.985, top=0.92, bottom=0.12)
    cg = outer[0].subgridspec(2, 2, wspace=0.02, hspace=0.25)

    # Left: the four cells, 2 x 2 x 2 tiling each, numbered.
    for i, (k, n, lab, z, e) in enumerate(picks):
        ax = fig.add_subplot(cg[i // 2, i % 2], projection="3d")
        cells.draw(ax, recs[n], label=False)
        ax.set_title(f"{lab}\nZ = {z:g}", fontsize=11.5, color=INK, pad=-4)
        bb = ax.get_position()
        b = fig.add_axes([bb.x0 - 0.004, bb.y1 - 0.045, 0.03, 0.05])
        b.set_axis_off(); b.set_xlim(0, 1); b.set_ylim(0, 1)
        badge(b, 0.5, 0.5, k, size=17)

    # Right: modulus-density chart.
    ax = fig.add_subplot(outer[1])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1e-3, 1); ax.set_ylim(1e-7, 1)
    rho = np.logspace(-3, 0, 50)
    ax.plot(rho, rho, color=STRETCH, lw=2.2, ls=(0, (6, 3)))
    ax.plot(rho, rho ** 2, color=BEND, lw=2.2, ls=(0, (6, 3)))
    fig.canvas.draw()  # fix the axes layout before measuring on-screen angles
    a1 = line_angle(ax, 0.0034, lambda x: x)
    a2 = line_angle(ax, 0.1, lambda x: x ** 2)
    ax.text(0.0034, 0.0034 * 1.9, "ideal stretch-dominated\n" + r"$E^*/E_s=\bar\rho$", rotation=a1,
            rotation_mode="anchor", ha="center", va="bottom", fontsize=12, color=STRETCH)
    ax.text(0.3, 0.09 / 5.0, "ideal bending-dominated\n" + r"$E^*/E_s=\bar\rho^{\,2}$", rotation=a2,
            rotation_mode="anchor", ha="center", va="top", fontsize=12, color=BEND)
    ax.axvline(RHO, color=MUTED, lw=0.9, ls=":", zorder=1)
    ax.text(RHO * 1.08, 1.4e-7, r"$\bar\rho = 0.01$ (catalog)", color=MUTED, fontsize=11, va="bottom")
    # Points at their true position; numbered badges beside them, with short leaders.
    badge_xy = {1: (0.0058, 3.34e-3), 2: (0.0165, 2.51e-3 * 0.9), 3: (0.0165, 1.11e-3 * 0.75),
                4: (0.0165, 9.18e-6)}
    for k, n, lab, z, e in picks:
        bx, by = badge_xy[k]
        ax.plot([RHO, bx], [e, by], color=MUTED, lw=0.8, zorder=4)
        ax.plot(RHO, e, "o", ms=6, mfc=INK, mec="white", mew=1, zorder=5)
        badge(ax, bx, by, k, size=14)
    # The spread, just left of the points.
    xa = 0.0078
    ax.annotate("", xy=(xa, picks[0][4]), xytext=(xa, picks[-1][4]),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=1.1, shrinkA=0, shrinkB=0))
    ax.text(xa * 0.88, np.sqrt(picks[0][4] * picks[-1][4]), f"{round(spread, -1):.0f}×\nat the same\ndensity",
            ha="right", va="center", fontsize=12, color=INK)
    # Key in the empty lower right.
    key = "\n".join(f"{k}   Z = {z:g}:   $E_x/E_s$ = {sci(e)}" for k, n, lab, z, e in picks)
    ax.text(0.97, 0.04, key, transform=ax.transAxes, ha="right", va="bottom", fontsize=12, color=INK,
            linespacing=1.55)
    ax.set_xlabel(r"relative density, $\bar\rho = \rho^*/\rho_s$")
    ax.set_ylabel(r"relative modulus, $E^*/E_s$")
    ax.set_title("Same density, very different stiffness", fontsize=14, color=INK, loc="left")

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
