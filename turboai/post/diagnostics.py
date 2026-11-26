"""Flow diagnostics on axial planes: mass-averaged total pressure and total temperature.

Useful to check energy conservation (T0 must stay at its inlet value in an adiabatic cascade)
and to see where the loss is generated.

Usage::

    python -m turboai.post.diagnostics <case_dir>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from turboai.config import CP, GAMMA as G, R_GAS as R
from turboai.post.post import read_case

PLANES = (-0.03, -0.005, 0.02, 0.04, 0.05, 0.07, 0.09, 0.105)   # x positions [m]; blade spans 0..0.037


def main(case):
    mesh, t = read_case(Path(case).expanduser())
    vol = mesh["internalMesh"]
    c = vol.cell_centers().points
    p = np.asarray(vol.cell_data["p"])
    T = np.asarray(vol.cell_data["T"])
    U = np.asarray(vol.cell_data["U"])
    V = np.asarray(vol.compute_cell_sizes()["Volume"])
    M = np.linalg.norm(U, axis=1) / np.sqrt(G * R * T)
    p0 = p * (1 + 0.5 * (G - 1) * M ** 2) ** (G / (G - 1))
    T0 = T + (U ** 2).sum(1) / (2 * CP)
    rho = p / (R * T)
    print(f"time {t}: T {T.min():.1f}..{T.max():.1f} K, max Mach {M.max():.3f}")
    for x in PLANES:
        k = np.abs(c[:, 0] - x) < 1.5e-3            # thin slab of cells around the plane
        w = rho[k] * U[k, 0] * V[k]
        print(f"x={x:+.3f} m: cells={k.sum():5d}  P0={np.sum(w * p0[k]) / w.sum():9.0f} Pa  "
              f"T0={np.sum(w * T0[k]) / w.sum():6.1f} K  reversed cells={np.sum(U[k, 0] < 0)}")


if __name__ == "__main__":
    main(sys.argv[1])
