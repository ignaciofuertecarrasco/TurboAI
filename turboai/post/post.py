"""Post-processing of a cascade case: blade loading, loss, exit angle, blade force.

The OpenFOAM results are read with PyVista (VTK). Everything is evaluated at cell or face
centres of the last time step written.

Quantities (per unit span):

* Isentropic Mach number on the blade, Mis = f(p_wall / P01).
* Exit flow angle alpha2 = atan(<Uy> / <Ux>), mass-averaged over the outlet plane.
* Total-pressure loss coefficient zeta = (P01 - P02) / (P01 - p2), with P02 mass-averaged and
  p2 area-averaged over the outlet plane (about two axial chords downstream of the TE, so the
  loss includes most of the wake mixing).
* Zweifel coefficient Zw = |F_y| / ((P01 - p2) c_ax): tangential blade force relative to the
  ideal force of a rectangular loading diagram; a common measure of how hard a blade works.
* Mass-flow balance between inlet and outlet, used as a convergence check.

Files written to <case>/results/:

* ``wall.csv``: x, y, is_suction, s, p, Mis along the blade surface
* ``scalars.json``: integral quantities and convergence indicators
* ``mis.png``: isentropic Mach plot, with the experiment if given
* ``fields.npz`` (``export_fields``): cell-centre fields for the graph neural network

Usage::

    python -m turboai.post.post <case_dir> [experiment.dat]
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from turboai.config import GAMMA as G, R_GAS as R, SPAN_2D
from turboai.flow import isentropic_mach


def read_case(case: Path):
    """Return the multiblock VTK data set of the latest time step and its time value."""
    import pyvista as pv
    (case / "case.foam").touch()                  # empty file used by the OpenFOAM reader
    reader = pv.OpenFOAMReader(str(case / "case.foam"))
    reader.set_active_time_value(reader.time_values[-1])
    reader.cell_to_point_creation = False          # keep the raw cell values
    return reader.read(), reader.time_values[-1]


def _patch(mesh, name):
    return mesh["boundary"][name]


def _increasing_in_x(seg):
    o = np.argsort(seg[:, 0])
    return seg[o, 0], seg[o, 1]


def blade_distribution(mesh, P0, profile_xy):
    """Wall pressure and isentropic Mach on both blade sides, and the pressure force on the blade.

    profile_xy is a densely resampled outline of the blade; it is used to orient the face
    normals, to compute the surface coordinate s and to tell the two sides apart.
    """
    from matplotlib.path import Path as MPath
    from scipy.spatial import cKDTree
    wall = _patch(mesh, "blade").compute_cell_sizes(length=False, area=True, volume=False)
    wall = wall.compute_normals(cell_normals=True, point_normals=False,
                                auto_orient_normals=False, consistent_normals=False)
    c = wall.cell_centers().points
    n = np.asarray(wall.cell_data["Normals"])
    A = np.asarray(wall["Area"])
    p = np.asarray(wall.cell_data["p"])

    # orient every normal from the fluid into the blade: a point slightly along n must be inside
    inside = MPath(profile_xy).contains_points(c[:, :2] + 1e-5 * n[:, :2])
    n[~inside] *= -1
    force = (p[:, None] * n * A[:, None]).sum(0)   # pressure force on the blade [N] (span = mesh depth)

    # surface coordinate from the LE, by projection onto the dense outline
    i_le = profile_xy[:, 0].argmin()
    prof = np.roll(profile_xy, -i_le, axis=0)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]
    _, j = cKDTree(prof).query(c[:, :2])
    s = arc[j]

    # the suction side is the convex one; in this frame it has the lower y at mid-axial-chord
    i_te = np.linalg.norm(prof - prof[0], axis=1).argmax()
    side = np.where(j <= i_te, "A", "B")
    x_mid = 0.5 * (prof[:, 0].min() + prof[:, 0].max())
    y_a = np.interp(x_mid, *_increasing_in_x(prof[:i_te + 1]))
    y_b = np.interp(x_mid, *_increasing_in_x(prof[i_te:][::-1]))
    on_a = side == "A"
    side = np.where(side == ("A" if y_a < y_b else "B"), "SS", "PS")
    # distance from the LE along each side: branch A runs LE -> TE in the outline order and branch B
    # runs TE -> LE, so on B the distance is measured the other way round. Signed: positive on the
    # suction side, negative on the pressure side (rows go from the PS trailing edge round to the SS one).
    perimeter = arc[-1] + np.linalg.norm(prof[-1] - prof[0])
    s_le = np.where(on_a, s, perimeter - s)
    s_signed = np.where(side == "SS", s_le, -s_le)
    order = np.argsort(s_signed)
    dist = dict(x=c[order, 0], y=c[order, 1], side=side[order], s=s_signed[order], p=p[order],
                Mis=isentropic_mach(p[order], P0))
    # wall temperature, convective heat flux and y+ in the same order (aero-thermal runs)
    for k in ("T", "wallHeatFlux", "yPlus"):
        if k in wall.cell_data:
            dist[k] = np.asarray(wall.cell_data[k])[order]
    return dist, force


def outlet_averages(mesh, P0, dz=SPAN_2D):
    """Mass-averaged exit state on the outlet patch (a plane x = const with normal +x)."""
    o = _patch(mesh, "outlet").compute_cell_sizes(length=False, area=True, volume=False)
    p = np.asarray(o.cell_data["p"])
    T = np.asarray(o.cell_data["T"])
    U = np.asarray(o.cell_data["U"])
    A = np.asarray(o["Area"])
    rho = p / (R * T)
    mdot_face = rho * U[:, 0] * A
    mdot = mdot_face.sum()
    w = mdot_face / mdot
    M = np.linalg.norm(U, axis=1) / np.sqrt(G * R * T)
    p0 = p * (1 + 0.5 * (G - 1) * M ** 2) ** (G / (G - 1))
    P02 = (w * p0).sum()
    p2 = (A * p).sum() / A.sum()
    Ux, Uy = (w * U[:, 0]).sum(), (w * U[:, 1]).sum()
    return dict(mdot_per_m=mdot / dz, P02=P02, p2=p2, alpha2_deg=math.degrees(math.atan2(Uy, Ux)),
                zeta=(P0 - P02) / (P0 - p2), M2is_actual=float(isentropic_mach(p2, P0)))


def convergence(case: Path):
    """Inlet/outlet mass-flow imbalance at the end of the run and the drift over the last 10 %."""
    def history(name):
        # a restarted run writes into a new folder named by its start time, or adds a
        # surfaceFieldValue_<time>.dat beside an existing file; use the newest one
        files = sorted((case / "postProcessing" / name).glob("*/surfaceFieldValue*.dat"),
                       key=lambda f: f.stat().st_mtime)
        if not files:
            return None
        rows = [line.split() for line in files[-1].read_text().splitlines() if line and not line.startswith("#")]
        return np.array([[float(v) for v in r] for r in rows])

    fin, fout = history("flowRates"), history("flowRatesOut")
    out = {}
    if fin is not None and fout is not None:
        n = min(len(fin), len(fout))
        imbalance = (fin[:n, 1] + fout[:n, 1]) / np.abs(fout[:n, 1])   # inflow is negative
        out["mass_imbalance"] = float(imbalance[-1])
        k = max(n // 10, 2)
        out["mdot_drift_last10pct"] = float(np.ptp(fout[n - k:n, 1]) / abs(fout[n - 1, 1]))
    return out


def plot_mis(wall, out_png, exp=None, title=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x0, cax = wall["x"].min(), np.ptp(wall["x"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for side, colour, label in (("SS", "C0", "CFD suction side"), ("PS", "C3", "CFD pressure side")):
        k = wall["side"] == side
        o = np.argsort(wall["x"][k])
        ax.plot((wall["x"][k][o] - x0) / cax, wall["Mis"][k][o], c=colour, lw=1.8, label=label)
    if exp is not None:   # VKI file: x [mm] in column 0, isentropic Mach in column 4
        ax.plot(exp[:, 0] / (1000 * cax), exp[:, 4], "ko", mfc="w", ms=5, label="Experiment (VKI, Arts et al. 1990)")
    ax.set_xlabel("x / c_ax")
    ax.set_ylabel("Isentropic Mach number")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, None)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def postprocess(case, profile_dat, exp_file=None, dz=SPAN_2D):
    """Full post-processing of one case. Returns (scalars, wall distribution)."""
    from turboai.mesh.cascade_mesh import resample_profile
    case = Path(case).expanduser()
    par = json.loads((case / "params.json").read_text())
    P0 = par["P0"]
    mesh, t = read_case(case)
    prof = resample_profile(np.loadtxt(profile_dat), n=2000)
    wall, force = blade_distribution(mesh, P0, prof)
    out = outlet_averages(mesh, P0, dz)
    cax = np.ptp(prof[:, 0])
    scalars = dict(iteration=float(t), **out, Fx_per_m=force[0] / dz, Fy_per_m=force[1] / dz,
                   zweifel=abs(force[1] / dz) / ((P0 - out["p2"]) * cax), **convergence(case),
                   inputs={k: par[k] for k in ("P0", "T0", "p_out", "alpha_in_deg", "Tu", "M2is")})
    res = case / "results"
    res.mkdir(exist_ok=True)
    np.savetxt(res / "wall.csv", np.c_[wall["x"], wall["y"], wall["side"] == "SS", wall["s"], wall["p"], wall["Mis"]],
               delimiter=",", header="x,y,is_suction,s,p,Mis", comments="", fmt="%.8g")
    (res / "scalars.json").write_text(json.dumps(scalars, indent=2))
    exp = np.loadtxt(exp_file, skiprows=2) if exp_file else None
    plot_mis(wall, res / "mis.png", exp,
             title=f"{case.name}: M2is={par['M2is']:.3f}, zeta={scalars['zeta'] * 100:.2f}%, "
                   f"alpha2={scalars['alpha2_deg']:.2f} deg")
    return scalars, wall


def order_outline(pts):
    """Order scattered wall points into a closed outline by walking to the nearest unvisited point.

    The wall face centres come in OpenFOAM patch order, not along the surface; a polygon built
    from them directly is self-intersecting and its inside/outside test is meaningless.
    """
    n = len(pts)
    visited = np.zeros(n, bool)
    order = [int(pts[:, 0].argmin())]
    visited[order[0]] = True
    for _ in range(n - 1):
        d = np.linalg.norm(pts - pts[order[-1]], axis=1)
        d[visited] = np.inf
        nxt = int(d.argmin())
        order.append(nxt)
        visited[nxt] = True
    return pts[order]


def export_fields(case, out_name="fields.npz"):
    """Save the cell-centre fields of the whole domain and the blade wall points (float32).

    This is the input of the graph neural network (turboai_shape.meshgraphnet): one file per case
    with x, y, p, T, Ux, Uy, Mach, nut and the wall face centres.
    """
    case = Path(case).expanduser()
    mesh, t = read_case(case)
    vol = mesh["internalMesh"]
    centres = vol.cell_centers().points
    f = {k: np.asarray(vol.cell_data[k]) for k in ("p", "T", "U", "nut") if k in vol.cell_data}
    U = f.pop("U")
    mach = np.linalg.norm(U, axis=1) / np.sqrt(G * R * f["T"])
    wall = order_outline(_patch(mesh, "blade").cell_centers().points[:, :2])
    np.savez_compressed(case / "results" / out_name, xy=centres[:, :2].astype(np.float32),
                        Ux=U[:, 0].astype(np.float32), Uy=U[:, 1].astype(np.float32),
                        Mach=mach.astype(np.float32), **{k: v.astype(np.float32) for k, v in f.items()},
                        blade_xy=wall.astype(np.float32), iteration=float(t))


if __name__ == "__main__":
    from turboai.config import PROFILE
    sc, _ = postprocess(sys.argv[1], PROFILE, sys.argv[2] if len(sys.argv) > 2 else None)
    print(json.dumps(sc, indent=2))
