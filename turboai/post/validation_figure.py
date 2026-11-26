"""Validation figure and table: isentropic Mach number, VKI experiment vs CFD on two meshes.

Reads results/validation/<POINT>_<mesh>_wall.csv and _scalars.json (written by
turboai.cfd.validation) and writes results/validation/validation.png.

Usage::

    python -m turboai.post.validation_figure
"""
from __future__ import annotations

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from turboai.config import AXIAL_CHORD, LS89_EXP, RESULTS  # noqa: E402

OUT = RESULTS / "validation"
CASES = {"MUR43": "M2is = 0.84 (subsonic exit)", "MUR47": "M2is = 1.02 (transonic, shock on the suction side)"}
MESHES = (("coarse", "--", 1.4, "CFD coarse mesh (41k cells)"), ("fine", "-", 2.0, "CFD fine mesh (106k cells)"))


def side_curves(csv):
    """Isentropic Mach on each side, sorted by normalised axial position x / c_ax."""
    w = np.genfromtxt(csv, delimiter=",", names=True)
    xn = (w["x"] - w["x"].min()) / np.ptp(w["x"])
    out = {}
    for flag, name in ((1, "SS"), (0, "PS")):
        k = w["is_suction"] == flag
        o = np.argsort(xn[k])
        out[name] = (xn[k][o], w["Mis"][k][o])
    return out


def main():
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    rows = []
    for ax, (case, subtitle) in zip(axs, CASES.items()):
        for mesh, ls, lw, label in MESHES:
            f = OUT / f"{case}_{mesh}_wall.csv"
            if not f.exists():
                continue
            curves = side_curves(f)
            ax.plot(*curves["SS"], ls=ls, lw=lw, c="C0", label=label)
            ax.plot(*curves["PS"], ls=ls, lw=lw, c="C3")
            sc = json.loads((OUT / f"{case}_{mesh}_scalars.json").read_text())
            rows.append((case, mesh, sc["zeta"] * 100, sc["alpha2_deg"], sc["mdot_per_m"], sc["iteration"]))
        exp_file = LS89_EXP / case.lower() / "pressureDistribution.dat"
        if exp_file.exists():
            exp = np.loadtxt(exp_file, skiprows=2)   # x [mm], ..., isentropic Mach in column 4
            ax.plot(exp[:, 0] / (AXIAL_CHORD * 1e3), exp[:, 4], "ko", mfc="w", ms=5.5,
                    label="Experiment (VKI, Arts et al. 1990)")
        ax.axhline(1.0, c="0.6", lw=0.8, ls=":")
        ax.set_title(f"{case}: {subtitle}", fontsize=11)
        ax.set_xlabel("x / c_ax")
        ax.set_xlim(0, 1)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("Isentropic Mach number")
    axs[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("OpenFOAM validation on the VKI LS-89 turbine vane (blue: suction side, red: pressure side)")
    fig.tight_layout()
    fig.savefig(OUT / "validation.png", dpi=170)
    print(f"{'case':6} {'mesh':6} {'zeta %':>7} {'alpha2':>7} {'mdot':>7} {'iters':>6}")
    for r in rows:
        print(f"{r[0]:6} {r[1]:6} {r[2]:7.2f} {r[3]:7.2f} {r[4]:7.3f} {r[5]:6.0f}")


if __name__ == "__main__":
    main()
