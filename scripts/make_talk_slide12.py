"""Slide 12 of the 10-minute talk: outlook - manufacturing defects.

Usage (repo root):
    .venv/Scripts/python scripts/make_talk_slide12.py

Writes reports/figures/talk/slide12_defects.{png,pdf}: one catalog cell (cub_Z08.0_E3, body-centred
cubic) as designed and with four manufacturing defects drawn on it (strut thickness variation,
waviness, missing struts, a misplaced node), a finite 2x2x2 specimen, and how each would enter the surrogate's graph.
The defects are illustrations, not simulated or measured data.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_talk_slide2 as s2  # noqa: E402  (shared style: rcParams, colours)
import render_unit_cells as cells  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "figures" / "talk"
INK, MUTED = s2.INK, s2.MUTED
STRUT = cells.STRUT
DEFECT = s2.STRETCH
GHOST = "#c9c9c5"
CELL = "cub_Z08.0_E3"
PANELS = [("as designed", "", "perfect"),
          ("thickness variation", "strut feature:\nlocal thickness", "thick"),
          ("waviness", "strut feature:\ncurvature or offset", "wavy"),
          ("missing struts", "graph: edge\nremoved", "missing"),
          ("misplaced node", "node feature:\nshifted position", "moved"),
          ("finite specimen", "graph: finite specimen,\nboundary conditions", "finite")]


def geometry():
    rec = cells.parse({CELL})[CELL]
    M = cells.lattice_vectors(*rec["cell"])
    P = np.array(rec["nodes"]) @ M
    return P, rec["bars"], M


def outline(ax, M):
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float) @ M
    for i in range(8):
        for j in range(i + 1, 8):
            if bin(i ^ j).count("1") == 1:
                ax.plot(*zip(corners[i], corners[j]), color="#dcdcd8", lw=0.6, ls=(0, (2, 2)))


def strut(ax, a, b, **kw):
    ax.plot(*zip(a, b), solid_capstyle="round", **kw)


def draw_finite(ax, P, bars, M):
    """A 2x2x2 block of the cell: a finite specimen whose surface nodes have no periodic partner."""
    shifts = [np.array([i, j, k], float) @ M for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    big = 2 * M
    outline(ax, big)
    nodes = []
    for sh in shifts:
        Q = P + sh
        for i, j in bars:
            strut(ax, Q[i], Q[j], color=STRUT, lw=1.3)
        nodes.append(Q)
    Q = np.unique(np.round(np.vstack(nodes), 9), axis=0)
    frac = Q @ np.linalg.inv(big)
    surf = np.any((frac < 1e-6) | (frac > 1 - 1e-6), axis=1)
    ax.scatter(*Q[~surf].T, s=8, color=INK, depthshade=False, zorder=5)
    ax.scatter(*Q[surf].T, s=12, color=DEFECT, depthshade=False, zorder=6)
    ax.set_box_aspect(np.ptp(np.vstack([np.zeros(3), big.sum(axis=0)]), axis=0) + 1e-9)
    ax.view_init(elev=18, azim=-58)
    ax.set_axis_off()


def draw(ax, mode, P, bars, M, rng):
    if mode == "finite":
        return draw_finite(ax, P, bars, M)
    outline(ax, M)
    P = P.copy()
    if mode == "moved":
        k = int(np.argmax(P[:, 2] - P[:, 0]))       # a top corner node (one strut)
        old = P[k].copy()
        P[k] = old + np.array([0.2, -0.12, -0.16])
    for n, (i, j) in enumerate(bars):
        a, b = P[i], P[j]
        if mode == "thick":
            lw = rng.uniform(0.7, 4.2)
            strut(ax, a, b, color=STRUT if lw < 3.0 else DEFECT, lw=lw)
        elif mode == "wavy":
            t = np.linspace(0, 1, 60)
            d = b - a
            perp = np.cross(d, rng.normal(size=3))
            perp /= np.linalg.norm(perp) + 1e-12
            amp = 0.035 * np.linalg.norm(d)
            pts = a + np.outer(t, d) + np.outer(amp * np.sin(2 * np.pi * t * rng.integers(1, 3)), perp)
            ax.plot(*pts.T, color=DEFECT if n % 3 == 0 else STRUT, lw=1.8)
        elif mode == "missing" and n in (1, 5):
            strut(ax, a, b, color=DEFECT, lw=1.2, ls=(0, (2, 2.5)))
        elif mode == "moved" and k in (i, j):
            strut(ax, a, b, color=DEFECT, lw=2.0)
        else:
            strut(ax, a, b, color=STRUT, lw=2.0)
    if mode == "moved":
        for i, j in bars:
            if k in (i, j):
                o = j if i == k else i
                strut(ax, old, P[o], color=GHOST, lw=1.0, ls=(0, (2, 2)))
        ax.scatter(*old, s=28, facecolor="white", edgecolor=GHOST, lw=1.2, depthshade=False, zorder=6)
        ax.scatter(*P[k], s=34, color=DEFECT, depthshade=False, zorder=7)
    ax.scatter(*np.delete(P, k, axis=0).T if mode == "moved" else P.T, s=10, color=INK,
               depthshade=False, zorder=5)
    ax.set_box_aspect(np.ptp(np.vstack([P, np.zeros(3), M.sum(axis=0)]), axis=0) + 1e-9)
    ax.view_init(elev=18, azim=-58)
    ax.set_axis_off()


def main() -> None:
    P, bars, M = geometry()
    print(f"{CELL}: {len(P)} nodes, {len(bars)} struts")
    fig = plt.figure(figsize=(16, 4.6))
    n = len(PANELS)
    dx = 1.0 / n
    for i, (title, how, mode) in enumerate(PANELS):
        ax = fig.add_axes([0.005 + i * dx, 0.25, dx - 0.01, 0.62], projection="3d")
        ax.patch.set_alpha(0)
        draw(ax, mode, P, bars, M, np.random.default_rng(3 + i))
        cx = (i + 0.5) * dx
        fig.text(cx, 0.93, title, ha="center", va="center", fontsize=14.5, color=INK,
                 fontweight="bold" if i else "normal", style="normal" if i else "italic")
        if how:
            fig.text(cx, 0.13, how, ha="center", va="center", fontsize=12.5,
                     color=INK, linespacing=1.3)
    fig.text(0.5 * dx, 0.13, "how each change would\nenter the graph $\\rightarrow$", ha="center",
             va="center", fontsize=12.5, color=MUTED, style="italic", linespacing=1.3)
    fig.add_artist(plt.Line2D([dx, dx], [0.06, 0.96], color=GHOST, lw=1.0, ls=(0, (1.5, 3))))
    fig.add_artist(plt.Line2D([5 * dx, 5 * dx], [0.06, 0.96], color=GHOST, lw=1.0, ls=(0, (1.5, 3))))
    fig.text(0.995, 0.005, "Illustrations, not simulated or measured defects or specimens.", ha="right",
             va="bottom", fontsize=11, color=MUTED)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide12_defects.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.05)
    print("wrote", OUT / "slide12_defects.png")
    grid(P, bars, M)


def grid(P, bars, M) -> None:
    """The same six panels as a 3 x 2 grid, for the right-hand column of the conclusion slide."""
    fig = plt.figure(figsize=(6.4, 5.4))
    cols, rows = 3, 2
    dx, dy = 1.0 / cols, 0.93 / rows
    for i, (title, how, mode) in enumerate(PANELS):
        r, c = divmod(i, cols)
        y0 = 0.05 + (rows - 1 - r) * dy
        ax = fig.add_axes([c * dx + 0.005, y0 + 0.2 * dy, dx - 0.01, 0.62 * dy], projection="3d")
        ax.patch.set_alpha(0)
        draw(ax, mode, P, bars, M, np.random.default_rng(3 + i))
        cx = (c + 0.5) * dx
        fig.text(cx, y0 + 0.9 * dy, title, ha="center", va="center", fontsize=13, color=INK,
                 fontweight="bold" if i else "normal", style="normal" if i else "italic")
        fig.text(cx, y0 + 0.08 * dy, how or "graph: one\nperiodic cell", ha="center", va="center",
                 fontsize=11.5, color=INK if how else MUTED, linespacing=1.25,
                 style="normal" if how else "italic")
    fig.text(0.995, 0.0, "Illustrations, not simulated or measured defects or specimens.", ha="right",
             va="bottom", fontsize=9.5, color=MUTED)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide12_defects_grid.{ext}", dpi=250, bbox_inches="tight", pad_inches=0.05)
    print("wrote", OUT / "slide12_defects_grid.png")


if __name__ == "__main__":
    main()
