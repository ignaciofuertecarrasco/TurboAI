"""Run a single operating point of the baseline LS-89 cascade and print a JSON summary.

Used interactively and by the MCP server to check surrogate predictions against CFD.

Usage::

    python -m turboai.cfd.run_point --P0 1.6e5 --T0 420 --M2is 0.9 --alpha 5 --np 4

The last line of the output is ``RESULT_JSON {...}`` so that other programs can parse it.
"""
from __future__ import annotations

import argparse
import json
import time

from turboai.cfd.case import CaseParams, build_case, run_case
from turboai.config import PROFILE, RESULTS, RUNS
from turboai.flow import p_out_from_M2is


def run_point(P0, T0, M2is, alpha, name=None, nproc=4, mesh="coarse", iters=3000):
    from turboai.dataset.phase1_campaign import base_mesh
    from turboai.post.post import export_fields, postprocess
    name = name or f"pt_P{P0 / 1e5:.3f}_T{T0:.0f}_M{M2is:.3f}_a{alpha:+.1f}"
    case = RUNS / "points" / name
    t0 = time.time()
    params = CaseParams(P0=P0, T0=T0, p_out=float(p_out_from_M2is(P0, M2is)), alpha_in_deg=alpha,
                        n_iter=iters, write_interval=iters, nproc=nproc)
    build_case(case, None, params, mesh_from=base_mesh(mesh))
    run_case(case, nproc)
    scalars, _ = postprocess(case, PROFILE)
    export_fields(case)
    # copy the light-weight results next to the code
    pub = RESULTS / "points" / name
    pub.mkdir(parents=True, exist_ok=True)
    for f in ("scalars.json", "wall.csv", "mis.png"):
        (pub / f).write_bytes((case / "results" / f).read_bytes())
    scalars.update(case_dir=str(case), published=str(pub), wall_time_s=round(time.time() - t0, 1))
    return scalars


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run one LS-89 operating point.")
    ap.add_argument("--P0", type=float, required=True, help="inlet total pressure [Pa]")
    ap.add_argument("--T0", type=float, required=True, help="inlet total temperature [K]")
    ap.add_argument("--M2is", type=float, required=True, help="exit isentropic Mach number")
    ap.add_argument("--alpha", type=float, default=0.0, help="inlet flow angle [deg]")
    ap.add_argument("--name")
    ap.add_argument("--np", type=int, default=4)
    ap.add_argument("--mesh", default="coarse")
    ap.add_argument("--iters", type=int, default=3000)
    a = ap.parse_args()
    res = run_point(a.P0, a.T0, a.M2is, a.alpha, a.name, a.np, a.mesh, a.iters)
    print("RESULT_JSON " + json.dumps(res))
