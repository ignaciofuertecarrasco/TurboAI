"""Phase 1 data set: fixed LS-89 geometry, varying operating conditions.

Inputs and ranges:

==============  =====================  ==========================================
P0              1.2 - 1.8 bar          inlet total pressure
T0              380 - 460 K            inlet total temperature
M2is            0.70 - 1.05            exit isentropic Mach (sets the outlet static pressure)
alpha_in_deg    -10 to +10 deg         inlet flow angle (incidence; LS-89 design = 0)
==============  =====================  ==========================================

Sampling: the training set is a scrambled Sobol sequence (2^m points, low discrepancy, evenly
covers the 4-D box); the test set is an independent Latin hypercube drawn with another seed, so
test points are never copies of training points.

Every case reuses one converted base mesh, runs on one core, and the cases run in parallel in a
process pool. A finished case is detected by its results/scalars.json, so an interrupted
campaign can be restarted and will skip what is already done.

Usage::

    python -m turboai.dataset.phase1_campaign plan    --name bc_v1 --m 7 --n-test 24
    python -m turboai.dataset.phase1_campaign run     --name bc_v1 --workers 6
    python -m turboai.dataset.phase1_campaign collect --name bc_v1
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from turboai.config import DATA, PROFILE, RUNS
from turboai.flow import p_out_from_M2is

BOUNDS = {"P0": (1.2e5, 1.8e5), "T0": (380.0, 460.0), "M2is": (0.70, 1.05), "alpha_in_deg": (-10.0, 10.0)}
N_STATIONS = 120          # x / c_ax stations per blade side used to store the Mis curves
SCALAR_KEYS = ["zeta", "alpha2_deg", "mdot_per_m", "zweifel", "M2is_actual", "mass_imbalance"]


def dataset_dir(name):
    return RUNS / "datasets" / name


# planning -----------------------------------------------------------------------------------------
def plan(name, m=7, n_test=24, seed=0):
    from scipy.stats import qmc
    keys = list(BOUNDS)
    lo = np.array([BOUNDS[k][0] for k in keys])
    hi = np.array([BOUNDS[k][1] for k in keys])
    train = qmc.scale(qmc.Sobol(len(keys), scramble=True, seed=seed).random_base2(m), lo, hi)
    test = qmc.scale(qmc.LatinHypercube(len(keys), seed=seed + 1000).random(n_test), lo, hi)
    rows = [dict(id=f"tr{i:04d}", split="train", **dict(zip(keys, map(float, r)))) for i, r in enumerate(train)]
    rows += [dict(id=f"te{i:04d}", split="test", **dict(zip(keys, map(float, r)))) for i, r in enumerate(test)]
    d = dataset_dir(name)
    d.mkdir(parents=True, exist_ok=True)
    (d / "plan.json").write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} cases planned -> {d / 'plan.json'}")
    return rows


# execution -----------------------------------------------------------------------------------------
def base_mesh(preset="coarse") -> Path:
    """Case directory holding the converted LS-89 mesh with cyclic patches (built on first use)."""
    from turboai.cfd.case import CaseParams, build_case
    from turboai.cfd.validation import mesh_file
    base = RUNS / "meshes" / f"base_{preset}"
    if not (base / "constant/polyMesh/owner").exists():
        build_case(base, mesh_file(preset), CaseParams())
    return base


def run_one(row, ds_dir: str, base: str, iters: int):
    """Build, run and post-process one case. Errors are written to <case>/FAILED, never raised."""
    from turboai.cfd.case import CaseParams, build_case, run_case
    from turboai.post.post import export_fields, postprocess
    case = Path(ds_dir) / "cases" / row["id"]
    if (case / "results" / "scalars.json").exists():
        return row["id"], "skipped", 0.0
    t0 = time.time()
    try:
        params = CaseParams(P0=row["P0"], T0=row["T0"], p_out=float(p_out_from_M2is(row["P0"], row["M2is"])),
                            alpha_in_deg=row["alpha_in_deg"], n_iter=iters, write_interval=iters)
        build_case(case, None, params, mesh_from=Path(base))
        run_case(case, nproc=1)
        postprocess(case, PROFILE)
        export_fields(case)
        return row["id"], "ok", time.time() - t0
    except Exception as e:  # noqa: BLE001  - one failed case must not stop the campaign
        case.mkdir(parents=True, exist_ok=True)
        (case / "FAILED").write_text(traceback.format_exc())
        return row["id"], f"failed: {e}", time.time() - t0


def run(name, workers=6, iters=3000, only=None):
    d = dataset_dir(name)
    rows = json.loads((d / "plan.json").read_text())
    if only:
        rows = [r for r in rows if r["split"] == only]
    base = base_mesh("coarse")
    print(f"running {len(rows)} cases with {workers} workers, at most {iters} iterations each", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_one, r, str(d), str(base), iters) for r in rows]
        for k, f in enumerate(as_completed(futures), 1):
            cid, status, dt = f.result()
            print(f"[{k:4d}/{len(rows)}] {cid} {status} ({dt:.0f}s)  elapsed {(time.time() - t0) / 60:.1f} min",
                  flush=True)


# collection ------------------------------------------------------------------------------------------
def wall_curves(res_dir, x_stations, filename="wall.csv"):
    """Interpolate the wall isentropic Mach of a case onto fixed x / c_ax stations (SS, PS)."""
    w = np.genfromtxt(Path(res_dir) / filename, delimiter=",", names=True)
    xn = (w["x"] - w["x"].min()) / np.ptp(w["x"])
    curves = []
    for flag in (1, 0):
        k = w["is_suction"] == flag
        o = np.argsort(xn[k])
        curves.append(np.interp(x_stations, xn[k][o], w["Mis"][k][o]))
    return curves


def collect(name):
    """Gather the finished cases into one compressed .npz (plus a CSV of the scalars).

    Arrays: X (inputs), Y (scalars, see Y_names), Mis_SS / Mis_PS (N x 120), x_stations, ids, split.
    The file is copied to data/datasets/ in the repository.
    """
    d = dataset_dir(name)
    rows = json.loads((d / "plan.json").read_text())
    xs = np.linspace(0.0, 1.0, N_STATIONS)
    X, S, MS, MP, ids, split = [], [], [], [], [], []
    for r in rows:
        res = d / "cases" / r["id"] / "results"
        if not (res / "scalars.json").exists():
            continue
        sc = json.loads((res / "scalars.json").read_text())
        ss, ps = wall_curves(res, xs)
        X.append([r[k] for k in BOUNDS])
        S.append([sc.get(k, np.nan) for k in SCALAR_KEYS])
        MS.append(ss)
        MP.append(ps)
        ids.append(r["id"])
        split.append(r["split"])
    out = d / f"{name}.npz"
    np.savez_compressed(out, X=np.array(X), X_names=np.array(list(BOUNDS)), Y=np.array(S),
                        Y_names=np.array(SCALAR_KEYS), Mis_SS=np.array(MS), Mis_PS=np.array(MP),
                        x_stations=xs, ids=np.array(ids), split=np.array(split))
    with open(d / f"{name}_scalars.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["id", "split", *BOUNDS, *SCALAR_KEYS])
        for i in range(len(ids)):
            wr.writerow([ids[i], split[i], *X[i], *S[i]])
    print(f"{len(ids)} cases collected -> {out}")
    dst = DATA / "datasets"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(out, dst)
    shutil.copy(d / f"{name}_scalars.csv", dst)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Phase 1 CFD campaign (operating conditions).")
    ap.add_argument("cmd", choices=["plan", "run", "collect", "base"])
    ap.add_argument("--name", default="bc_v1")
    ap.add_argument("--m", type=int, default=7, help="training set size = 2^m")
    ap.add_argument("--n-test", type=int, default=24)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--only", choices=["train", "test"])
    a = ap.parse_args()
    if a.cmd == "plan":
        plan(a.name, a.m, a.n_test)
    elif a.cmd == "run":
        run(a.name, a.workers, a.iters, a.only)
    elif a.cmd == "collect":
        collect(a.name)
    else:
        print(base_mesh("coarse"))
