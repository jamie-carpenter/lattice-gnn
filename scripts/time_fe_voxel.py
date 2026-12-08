"""Time a solid (voxel) finite-element model of one lattice unit cell, for the cost comparison
in the final presentation. Not part of the surrogate pipeline.

Model: the simple cubic cell cub_Z06.0 (struts of radius r on the 12 cell edges, each shared by
four cells, so three struts per cell), meshed with 8-node hexahedra (voxels) on an N^3 grid;
isotropic solid with Es = 1, nu_s = 0.3. One load case: uniaxial strain 1e-3 in x, applied
through ux on the x faces, with symmetry conditions uy = 0 on y = 0 and uz = 0 on z = 0 (the
cell is mirror-symmetric, so these hold for the normal load cases). Ex is the mean x-stress
over the cell face divided by the strain; with free lateral faces this approximates the
uniaxial-stress modulus that the catalog reports.

Usage (repo root; needs scipy):
    .venv/Scripts/python scripts/time_fe_voxel.py N RHO [N RHO ...]
Prints elements, degrees of freedom, assembly and solve times (wall and CPU) and Ex.
"""
from __future__ import annotations

import math
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve


def hex8_stiffness(E=1.0, nu=0.3, h=1.0):
    """24 x 24 stiffness of a cube of side h, 2 x 2 x 2 Gauss quadrature."""
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] += 2 * mu
    D[3:, 3:] = np.eye(3) * mu
    corners = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float) * 2 - 1
    g = 1 / math.sqrt(3)
    K = np.zeros((24, 24))
    for xi in (-g, g):
        for eta in (-g, g):
            for zeta in (-g, g):
                dN = np.array([[c[0] * (1 + eta * c[1]) * (1 + zeta * c[2]),
                                c[1] * (1 + xi * c[0]) * (1 + zeta * c[2]),
                                c[2] * (1 + xi * c[0]) * (1 + eta * c[1])] for c in corners]) / 8
                dN *= 2 / h                      # d/dx = (2/h) d/dxi
                B = np.zeros((6, 24))
                for a in range(8):
                    x, y, z = dN[a]
                    B[0, 3 * a], B[1, 3 * a + 1], B[2, 3 * a + 2] = x, y, z
                    B[3, 3 * a + 1], B[3, 3 * a + 2] = z, y
                    B[4, 3 * a], B[4, 3 * a + 2] = z, x
                    B[5, 3 * a], B[5, 3 * a + 1] = y, x
                K += B.T @ D @ B * (h / 2) ** 3
    return K


def strut_radius(rho):
    """Radius (cell length 1) giving solid fraction rho for three struts, ignoring joint overlap."""
    return math.sqrt(rho / (3 * math.pi))


def run(N, rho):
    h = 1.0 / N
    r = strut_radius(rho)
    c = (np.arange(N) + 0.5) * h
    X, Y, Z = np.meshgrid(c, c, c, indexing="ij")
    # distance from each voxel centre to the nearest cell edge parallel to x, y and z
    dx = lambda u: np.minimum(u, 1 - u)
    solid = ((dx(Y) ** 2 + dx(Z) ** 2 < r * r) | (dx(X) ** 2 + dx(Z) ** 2 < r * r)
             | (dx(X) ** 2 + dx(Y) ** 2 < r * r))
    ie, je, ke = np.nonzero(solid)
    n_el = ie.size
    offs = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                     [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
    gid = lambda i, j, k: (i * (N + 1) + j) * (N + 1) + k
    conn_g = np.stack([gid(ie + o[0], je + o[1], ke + o[2]) for o in offs], axis=1)
    used, conn = np.unique(conn_g, return_inverse=True)
    conn = conn.reshape(n_el, 8)
    n_dof = 3 * used.size

    t0, c0 = time.perf_counter(), time.process_time()
    Ke = hex8_stiffness(h=h)
    edof = (3 * conn[:, :, None] + np.arange(3)).reshape(n_el, 24)
    rows = np.repeat(edof, 24, axis=1).ravel()
    cols = np.tile(edof, (1, 24)).ravel()
    vals = np.tile(Ke.ravel(), n_el)
    K = sp.csr_matrix((vals, (rows, cols)), shape=(n_dof, n_dof))
    ta, ca = time.perf_counter() - t0, time.process_time() - c0

    gi = used // ((N + 1) ** 2)
    gj = (used // (N + 1)) % (N + 1)
    gk = used % (N + 1)
    eps = 1e-3
    u = np.zeros(n_dof)
    fixed = np.zeros(n_dof, bool)
    for mask, comp, val in ((gi == 0, 0, 0.0), (gi == N, 0, eps), (gj == 0, 1, 0.0), (gk == 0, 2, 0.0)):
        d = 3 * np.nonzero(mask)[0] + comp
        fixed[d], u[d] = True, val
    free = ~fixed
    t0, c0 = time.perf_counter(), time.process_time()
    u[free] = spsolve(K[free][:, free].tocsc(), -K[free][:, fixed] @ u[fixed])
    ts, cs = time.perf_counter() - t0, time.process_time() - c0
    f = K @ u
    Ex = f[3 * np.nonzero(gi == N)[0]].sum() / eps        # force on the unit face / strain
    print(f"N={N:4d} rho={rho:.3f} (voxel {solid.mean():.4f}) r/h={r / h:4.1f} elements={n_el:8d} "
          f"dof={n_dof:9d} assembly {ta:6.1f} s solve wall {ts:7.1f} s CPU {cs:7.1f} s  Ex={Ex:.3e} "
          f"(rho/3 = {solid.mean() / 3:.3e})", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:] or ["64", "0.01"]
    for N, rho in zip(args[::2], args[1::2]):
        run(int(N), float(rho))
