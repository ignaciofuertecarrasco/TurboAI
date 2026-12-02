"""Validation against the VKI LS-89 experiments (Arts, Lambert de Rouvroit & Rutherford, 1990).

Two measured operating points are reproduced on three meshes (coarse, fine, xfine: enough for a
grid convergence index, see turboai.cfd.gci), with the k-omega SST model and, as a check of the
boundary-layer state, with the gamma-Re_theta transition model (``--transition``, results suffixed ``_lm``):

=======  ===========  =========  ======  ==========================================
Point    P0 [bar]     T0 [K]     M2is    Character
=======  ===========  =========  ======  ==========================================
MUR43    1.435        420        0.84    subsonic exit
MUR47    1.596        420        1.02    transonic exit, shock on the suction side
=======  ===========  =========  ======  ==========================================

Both use an inlet turbulence intensity of 1 %. (The FST.dat files of the public data set list
P0 as 1.435e6; the correct value is 1.435 bar.)

Usage::

    python -m turboai.cfd.validation MUR43 --mesh fine --np 6     # one point
    python -m turboai.cfd.validation MUR47 --mesh fine --transition # with the transition model
    python -m turboai.cfd.validation all --np 6                   # full matrix + figure
"""
from __future__ import annotations

import argparse
import json
import shutil
import time

from turboai.cfd.case import CaseParams, build_case, run_case
from turboai.config import LS89_EXP, PROFILE, RESULTS, RUNS
from turboai.flow import p_out_from_M2is
from turboai.mesh.cascade_mesh import PRESETS, build as build_mesh

POINTS = {
    "MUR43": dict(P0=1.435e5, T0=420.0, M2is=0.840, Tu=0.01),
    "MUR47": dict(P0=1.596e5, T0=420.0, M2is=1.020, Tu=0.01),
}


def mesh_file(preset: str):
    """Build the LS-89 mesh for a preset once and cache it under RUNS/meshes."""
    msh = RUNS / "meshes" / f"ls89_{preset}.msh"
    if not msh.exists():
        build_mesh(PROFILE, msh, **PRESETS[preset])
    return msh


def run_validation_point(point, preset="fine", nproc=6, iters=4000, res_tol=2e-5, transition=False):
    """Mesh, run and post-process one experimental point; copy the results to results/validation."""
    from turboai.post.post import postprocess
    op = POINTS[point]
    params = CaseParams(P0=op["P0"], T0=op["T0"], p_out=float(p_out_from_M2is(op["P0"], op["M2is"])),
                        Tu=op["Tu"], n_iter=iters, write_interval=max(iters // 4, 10), nproc=nproc,
                        res_tol=res_tol, transition=transition)
    tag = f"{point}_{preset}" + ("_lm" if transition else "")
    case = build_case(RUNS / f"{tag}_val", mesh_file(preset), params)
    t0 = time.time()
    run_case(case, nproc)
    exp = LS89_EXP / point.lower() / "pressureDistribution.dat"
    scalars, _ = postprocess(case, PROFILE, exp if exp.exists() else None)
    out = RESULTS / "validation"
    out.mkdir(parents=True, exist_ok=True)
    for f in ("mis.png", "scalars.json", "wall.csv"):
        shutil.copy(case / "results" / f, out / f"{tag}_{f}")
    print(f"{tag}: {time.time() - t0:.0f} s, iterations {scalars['iteration']:.0f}, "
          f"zeta {scalars['zeta'] * 100:.2f} %, alpha2 {scalars['alpha2_deg']:.2f} deg, "
          f"mdot {scalars['mdot_per_m']:.3f} kg/s/m")
    return scalars


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="LS-89 validation runs.")
    ap.add_argument("point", choices=[*POINTS, "all"])
    ap.add_argument("--mesh", choices=list(PRESETS), default="fine")
    ap.add_argument("--np", type=int, default=6, help="MPI processes")
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--res-tol", type=float, default=2e-5)
    ap.add_argument("--transition", action="store_true", help="gamma-Re_theta transition model (kOmegaSSTLM)")
    a = ap.parse_args()
    if a.point == "all":
        summary = {f"{p}_{m}": run_validation_point(p, m, a.np, a.iters, a.res_tol)
                   for p in POINTS for m in ("coarse", "fine")}
        from turboai.post.validation_figure import main as figure
        figure()
    else:
        summary = run_validation_point(a.point, a.mesh, a.np, a.iters, a.res_tol, a.transition)
    print(json.dumps(summary, indent=1, default=float))
