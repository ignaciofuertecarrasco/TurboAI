"""Plot a cascade mesh: full domain plus close-ups of the leading and trailing edges.

Usage::

    python -m turboai.mesh.plot_mesh mesh.msh mesh.png [--profile data/geometry/ls89_profile.dat]
"""
from __future__ import annotations

import argparse

import matplotlib
import meshio
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from turboai.config import PROFILE  # noqa: E402


def edges_on_z0(mesh):
    """Edges of the 2D faces lying on the z = 0 plane of the extruded mesh."""
    P = mesh.points
    segs = []
    for block in mesh.cells:
        if block.type not in ("quad", "triangle"):
            continue
        for cell in block.data:
            if np.all(np.abs(P[cell, 2]) < 1e-9):
                xy = P[cell, :2]
                segs.extend([[xy[k], xy[(k + 1) % len(cell)]] for k in range(len(cell))])
    return np.array(segs)


def plot(msh, out, profile=PROFILE):
    S = edges_on_z0(meshio.read(msh))
    prof = np.loadtxt(profile)
    le, te = prof[prof[:, 0].argmin()], prof[prof[:, 0].argmax()]
    fig, axs = plt.subplots(1, 3, figsize=(16, 6))
    views = [(None, "Full domain"), ((le, 0.004), "Leading edge"), ((te, 0.0015), "Trailing edge")]
    for ax, (view, title) in zip(axs, views):
        ax.add_collection(LineCollection(S, lw=0.15 if view is None else 0.3, colors="k"))
        if view is None:
            ax.set_xlim(S[..., 0].min(), S[..., 0].max())
            ax.set_ylim(S[..., 1].min(), S[..., 1].max())
        else:
            c, r = view
            ax.set_xlim(c[0] - r, c[0] + r)
            ax.set_ylim(c[1] - r, c[1] + r)
        ax.set_aspect("equal")
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, dpi=170)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("msh")
    ap.add_argument("out")
    ap.add_argument("--profile", default=str(PROFILE))
    a = ap.parse_args()
    plot(a.msh, a.out, a.profile)
