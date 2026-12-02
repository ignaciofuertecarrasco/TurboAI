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


def transition_figure():
    """Fully turbulent (k-omega SST) against transitional (gamma-Re_theta) on the fine mesh, with the experiment."""
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw=dict(width_ratios=[1, 1, 0.8]))
    styles = (("fine", "-", 2.0, "k-omega SST (fully turbulent)"),
              ("fine_lm", "--", 1.6, "gamma-Re_theta (transition), not converged"))
    for ax, (case, subtitle) in zip(axs[:2], CASES.items()):
        for tag, ls, lw, label in styles:
            f = OUT / f"{case}_{tag}_wall.csv"
            if f.exists():
                c = side_curves(f)
                ax.plot(*c["SS"], ls=ls, lw=lw, c="C0", label=label)
                ax.plot(*c["PS"], ls=ls, lw=lw, c="C3")
        exp = np.loadtxt(LS89_EXP / case.lower() / "pressureDistribution.dat", skiprows=2)
        ax.plot(exp[:, 0] / (AXIAL_CHORD * 1e3), exp[:, 4], "ko", mfc="w", ms=5.5, label="experiment (VKI)")
        ax.set(title=f"{case}: {subtitle}", xlabel="x / c_ax", xlim=(0, 1))
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("isentropic Mach number")
    axs[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    # zoom on the rear suction side of MUR47, where the shock is
    ax = axs[2]
    for tag, ls, lw, _label in styles:
        c = side_curves(OUT / f"MUR47_{tag}_wall.csv")
        ax.plot(*c["SS"], ls=ls, lw=lw, c="C0")
    exp = np.loadtxt(LS89_EXP / "mur47" / "pressureDistribution.dat", skiprows=2)
    ax.plot(exp[:, 0] / (AXIAL_CHORD * 1e3), exp[:, 4], "ko", mfc="w", ms=6)
    ax.set(xlim=(0.55, 1.0), ylim=(0.85, 1.25), xlabel="x / c_ax", title="MUR47, rear suction side (zoom)")
    ax.axhline(1.0, c="0.6", lw=0.8, ls=":")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "validation_transition.png", dpi=170)
    plt.close(fig)


def mesh_study_figure():
    """Integral quantities against the cell size on three meshes, with the extrapolated value (results/validation/gci.json)."""
    from turboai.cfd.gci import CELLS, QUANTITIES
    g = json.loads((OUT / "gci.json").read_text())
    fig, axs = plt.subplots(2, 3, figsize=(14, 6.4))
    h = np.array([CELLS[m] for m in ("xfine", "fine", "coarse")]) ** -0.5 * 1e3
    for row, point in zip(axs, ("MUR43", "MUR47")):
        for ax, (q, (name, scale, unit)) in zip(row, QUANTITIES.items()):
            r = g[point][q]
            ax.plot(h, np.array(r["phi"]) * scale, "o-", c="C0", ms=6)
            ax.set_xticks([0, *h], ["0\n(exact)", *(f"{x:.1f}\n{m}" for x, m in zip(h, ("xfine", "fine", "coarse")))],
                          fontsize=8)
            if r["convergence"] == "monotonic":
                ax.plot([0], [r["phi_ext"] * scale], "s", c="C3", ms=6, label="Richardson extrapolation")
                ax.legend(frameon=False, fontsize=8, loc="best")
            ax.set(xlim=(-0.2, h.max() * 1.15), title=f"{point}: {name} ({r['convergence']})", xlabel="cell size h = N$^{-1/2}$ [x1000]",
                   ylabel=f"{name} [{unit}]")
            ax.margins(y=0.25)
            ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "mesh_study.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    import sys
    if "transition" in sys.argv:
        transition_figure()
    elif "mesh" in sys.argv:
        mesh_study_figure()
    else:
        main()
