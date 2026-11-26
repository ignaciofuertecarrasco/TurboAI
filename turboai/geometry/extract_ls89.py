"""Extract the VKI LS-89 blade profile from the public multi-block Plot3D mesh.

Source: https://github.com/pavanakumar/LS89 (file ``LS89.p3d``). Block 1 of that mesh is an
O-grid wrapped around the blade; its j = 1 grid line is the blade wall. The coordinates are in
metres and the cascade is periodic in y with a pitch of 57.5 mm.

Usage::

    python -m turboai.geometry.extract_ls89 external/LS89/LS89.p3d data/geometry
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def read_plot3d(path):
    """Read a formatted (ASCII) multi-block Plot3D grid.

    Returns a list of arrays shaped (3, nk, nj, ni) holding x, y, z. Plot3D stores each block
    coordinate by coordinate with the i index running fastest.
    """
    tok = Path(path).read_text().split()
    n_blocks = int(tok[0])
    dims = [tuple(int(t) for t in tok[1 + 3 * b: 4 + 3 * b]) for b in range(n_blocks)]
    vals = np.array(tok[1 + 3 * n_blocks:], dtype=float)
    blocks, q = [], 0
    for ni, nj, nk in dims:
        n = ni * nj * nk
        blocks.append(vals[q:q + 3 * n].reshape(3, nk, nj, ni))
        q += 3 * n
    if q != vals.size:
        raise ValueError(f"unexpected Plot3D size: {vals.size - q} values left over")
    return blocks


def extract(p3d, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    blocks = read_plot3d(p3d)
    wall = blocks[0][:2, 0, 0, :].T           # (x, y) along i at k = 1, j = 1
    if np.allclose(wall[0], wall[-1]):        # O-grid: first and last points coincide
        wall = wall[:-1]

    i_le = wall[:, 0].argmin()
    i_te = np.linalg.norm(wall - wall[i_le], axis=1).argmax()
    print(f"{len(wall)} wall points")
    print(f"axial chord   {np.ptp(wall[:, 0]) * 1e3:.2f} mm (published 36.97 mm)")
    print(f"true chord    {np.linalg.norm(wall[i_te] - wall[i_le]) * 1e3:.2f} mm (published 67.65 mm)")

    np.savetxt(out / "ls89_profile.dat", wall, fmt="%.8e",
               header="VKI LS-89 blade wall, x y [m], closed loop (from pavanakumar/LS89, block 1, j=1)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 6))
    for b in blocks:                          # block outlines, for a visual sanity check
        for line in (b[:2, 0, 0, :], b[:2, 0, -1, :], b[:2, 0, :, 0], b[:2, 0, :, -1]):
            ax.plot(*line, lw=0.3, c="0.6")
    ax.fill(*wall.T, c="C0", alpha=0.6)
    ax.set_aspect("equal")
    ax.set_title("LS-89 profile and mesh block outlines")
    fig.savefig(out / "ls89_check.png", dpi=150)
    return wall


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("p3d", help="LS89.p3d file")
    ap.add_argument("out_dir", help="output directory for ls89_profile.dat")
    a = ap.parse_args()
    extract(a.p3d, a.out_dir)
