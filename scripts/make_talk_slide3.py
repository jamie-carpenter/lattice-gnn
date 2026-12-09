"""Slide 3 of the 10-minute talk: what the surrogate is, and the terms used later in the talk.

Usage (repo root):
    .venv/Scripts/python scripts/make_talk_slide3.py

Writes reports/figures/talk/slide3_network.{png,pdf}: a five-stage schematic of the GNN surrogate
(lattice -> periodic graph -> message passing -> pooling -> nine elastic constants), following
lattice_gnn/graph.py (`to_pyg`, `edge_features`) and lattice_gnn/model.py (`LatticeGNN`). The
training terms (learning rate, batch size, weight decay, epoch) go on the slide as text.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_talk_slide2 as s2  # noqa: E402  (shared style: rcParams, colours)
import render_unit_cells as cells  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "figures" / "talk"
INK, MUTED = s2.INK, s2.MUTED
STRUT = cells.STRUT            # strut blue, as in the lattice renders
HOT = s2.STRETCH               # orange: the node being followed
HOT_FILL = "#fde3d3"
PANEL = "#f4f4f2"
W, H = 16.0, 7.2               # canvas in inches = data units
Y0 = 1.75                      # bottom of the drawn area (the training strip below it is slide text)


def panel(ax, x0, x1, title, y0=1.95, y1=6.75):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=PANEL, ec="none", zorder=0))
    ax.text(x0 + 0.15, y1 - 0.12, title, ha="left", va="top", fontsize=14.5, color=INK,
            fontweight="bold")


def arrow(ax, x0, x1, y=4.2):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=18,
                                 color=INK, lw=1.4, zorder=3))


def grid_graph(n):
    """n x n square grid with one diagonal per square: a 2-D stand-in for a lattice graph."""
    pts = {(i, j): (i, j) for i in range(n) for j in range(n)}
    edges = []
    for i in range(n):
        for j in range(n):
            if i + 1 < n:
                edges.append(((i, j), (i + 1, j)))
            if j + 1 < n:
                edges.append(((i, j), (i, j + 1)))
            if i + 1 < n and j + 1 < n and (i + j) % 2 == 0:
                edges.append(((i, j), (i + 1, j + 1)))
    return pts, edges


def hops(edges, start):
    adj = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    dist, frontier = {start: 0}, [start]
    while frontier:
        nxt = []
        for u in frontier:
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    nxt.append(v)
        frontier = nxt
    return dist


def draw_graph(ax, origin, scale, pts, edges, hot=None, reach=None, node_r=0.07, lw=1.6):
    ox, oy = origin
    P = {k: (ox + scale * x, oy + scale * y) for k, (x, y) in pts.items()}
    dist = hops(edges, hot) if hot is not None else {}
    for a, b in edges:
        on = reach is not None and dist.get(a, 99) <= reach and dist.get(b, 99) <= reach
        ax.plot(*zip(P[a], P[b]), color=HOT if on else STRUT, lw=lw + (0.8 if on else 0),
                solid_capstyle="round", zorder=2)
    for k, (x, y) in P.items():
        if k == hot:
            ax.add_patch(Circle((x, y), node_r * 1.9, fc=HOT, ec="white", lw=1.2, zorder=4))
        elif reach is not None and dist.get(k, 99) <= reach:
            ax.add_patch(Circle((x, y), node_r * 1.3, fc=HOT, ec="white", lw=0.8, zorder=4))
        else:
            ax.add_patch(Circle((x, y), node_r, fc=INK, ec="none", zorder=4))
    return P


def vector(ax, x, y, n=6, w=0.16, h=0.16, color=STRUT, label=None):
    """A column of small squares standing for one feature vector."""
    shades = np.linspace(0.35, 1.0, n)
    for i in range(n):
        ax.add_patch(Rectangle((x, y + i * h), w, h, fc=color, alpha=float(shades[(i * 3) % n]),
                               ec="white", lw=0.8, zorder=5))
    if label:
        ax.text(x + w / 2, y - 0.1, label, ha="center", va="top", fontsize=11, color=INK)


def mlp_drawing(ax, x0, y0, widths=(3, 4, 4, 3), dx=0.42, dy=0.34):
    cols = []
    for c, n in enumerate(widths):
        ys = y0 + dy * (np.arange(n) - (n - 1) / 2)
        cols.append([(x0 + c * dx, y) for y in ys])
    for a, b in zip(cols, cols[1:]):
        for p in a:
            for q in b:
                ax.plot(*zip(p, q), color="#b9b9b5", lw=0.7, zorder=2)
    for col in cols:
        for x, y in col:
            ax.add_patch(Circle((x, y), 0.07, fc=INK, ec="none", zorder=3))
    return cols


def main():
    fig = plt.figure(figsize=(W, H - Y0), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(Y0, H); ax.set_aspect("equal"); ax.set_axis_off()

    xs = [(0.15, 2.85), (3.25, 6.15), (6.55, 11.05), (11.45, 13.15), (13.55, 15.85)]
    titles = ["1  Lattice", "2  Graph", "3  Message passing", "4  Pooling", "5  Prediction"]
    for (x0, x1), t in zip(xs, titles):
        panel(ax, x0, x1, t)
    for (a0, a1), (b0, b1) in zip(xs, xs[1:]):
        arrow(ax, a1 + 0.04, b0 - 0.04)

    # 1 Lattice: a real catalog cell, tiled 2 x 2 x 2.
    rec = cells.parse({"cub_Z06.0_E1"})["cub_Z06.0_E1"]
    a3 = fig.add_axes([0.2 / W, (2.7 - Y0) / (H - Y0), 2.6 / W, 3.4 / (H - Y0)], projection="3d")
    cells.draw(a3, rec, label=False)
    a3.set_facecolor(PANEL); a3.patch.set_alpha(0.0)
    ax.text(1.5, 2.55, "one unit cell,\nrepeated in space", ha="center", va="top", fontsize=12,
            color=INK, linespacing=1.3)

    # 2 Graph: joints -> nodes, struts -> edges, with periodic edges to the next cell's copy.
    pts, edges = grid_graph(3)
    P = draw_graph(ax, (3.85, 3.45), 0.8, pts, edges, node_r=0.075)
    for (i, j) in [(2, 0), (2, 1), (2, 2)]:          # periodic edges leaving the right face
        x, y = P[(i, j)]
        ax.plot([x, x + 0.45], [y, y], color=STRUT, lw=1.6, ls=(0, (2, 1.6)), zorder=2)
        ax.add_patch(Circle((x + 0.52, y), 0.075, fc="white", ec=INK, lw=1.0, zorder=4))
    nx, ny = P[(0, 2)]
    ax.annotate("node = joint\n(number of struts)", xy=(nx, ny), xytext=(3.45, 6.0),
                fontsize=11.5, color=INK, va="center",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkB=4))
    ex, ey = (np.array(P[(0, 0)]) + np.array(P[(1, 0)])) / 2
    ax.annotate("edge = strut\n(length, direction)", xy=(ex, ey), xytext=(3.45, 2.75),
                fontsize=11.5, color=INK, va="center",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkB=2))
    gx, gy = P[(2, 0)]
    ax.text(gx + 0.62, gy - 0.32, "copy in the\nnext cell", fontsize=10.5, color=MUTED, ha="center",
            va="top", linespacing=1.15)

    # 3 Message passing: the orange node's view after 1, 2, 3 layers.
    pts5, edges5 = grid_graph(5)
    centre = (2, 2)
    for k, x0 in enumerate([6.8, 8.25, 9.7], start=1):
        draw_graph(ax, (x0, 3.5), 0.29, pts5, edges5, hot=centre, reach=k, node_r=0.045, lw=1.1)
        ax.text(x0 + 0.58, 3.25, f"after {k} layer" + ("s" if k > 1 else ""), ha="center", va="top",
                fontsize=11.5, color=INK)
    ax.text(8.8, 6.05, "Each layer, every strut collects from its two end joints\n"
                        "and every joint collects from its struts. After k layers a joint\n"
                        "has 'seen' the lattice up to k struts away.",
            ha="center", va="top", fontsize=11.5, color=INK, linespacing=1.3)
    # width: the vector each joint carries
    vector(ax, 6.85, 2.2, n=4, h=0.14)
    ax.text(7.12, 2.48, r"$\leftarrow$ each joint and strut carries a list of numbers;"
                        "\n     its length is the width (64 to 512)",
            ha="left", va="center", fontsize=11.5, color=INK, linespacing=1.25)

    # 4 Pooling: many joint vectors -> one vector for the whole cell, plus two global features.
    for i, x in enumerate(np.linspace(11.7, 12.65, 5)):
        vector(ax, x, 4.55, n=5, w=0.13, h=0.13, color=STRUT)
    ax.add_patch(FancyArrowPatch((12.3, 4.45), (12.3, 3.75), arrowstyle="-|>", mutation_scale=14,
                                 color=INK, lw=1.2))
    ax.text(12.3, 5.35, "all joints\nand struts", ha="center", va="bottom", fontsize=11.5, color=INK)
    ax.text(12.45, 4.1, "mean, max", ha="left", va="center", fontsize=11, color=MUTED)
    vector(ax, 12.0, 2.85, n=6, w=0.16, h=0.14, color=STRUT)
    vector(ax, 12.42, 2.85, n=2, w=0.16, h=0.14, color=HOT)
    ax.text(12.3, 2.75, "one vector per\nlattice, + Z and\nstrut length", ha="center", va="top",
            fontsize=10.5, color=INK, linespacing=1.15)

    # 5 Prediction: a small network maps the vector to the nine elastic constants.
    mlp_drawing(ax, 13.85, 4.75)
    ax.text(14.7, 4.1, "small fully\nconnected network", ha="center", va="top", fontsize=11,
            color=MUTED, linespacing=1.15)
    ax.text(14.7, 3.4, r"$E_x,\ E_y,\ E_z$" "\n" r"$G_{yz},\ G_{xz},\ G_{xy}$" "\n3 Poisson couplings",
            ha="center", va="top", fontsize=12.5, color=INK, linespacing=1.35)
    ax.text(14.7, 2.5, "optional PD layer: stiffness\nalways physically valid", ha="center", va="top",
            fontsize=10.5, color=MUTED, linespacing=1.15)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"slide3_network.{ext}", facecolor="white")
    print("wrote", OUT / "slide3_network.png")


if __name__ == "__main__":
    main()
