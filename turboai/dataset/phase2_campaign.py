"""Phase 2 data set: blade shape and operating point both vary.

Inputs (8):

* the six shape parameters a1, a2, a3, b1, b2, dstagger of turboai.geometry.parametric;
* M2is in [0.70, 1.05] and the inlet flow angle in [-10, +10] deg.

P0 = 1.435 bar and T0 = 420 K are fixed (the MUR43 values): phase 1 showed that, once the exit
Mach number is fixed, the Reynolds number and T0 have almost no influence on loss, exit angle or
loading over this range.

Splits:

* ``train``: scrambled Sobol, 2^m points;
* ``test``: independent Latin hypercube (unseen shapes from the same family);
* ``ood``: out-of-family blades, i.e. family shapes plus a local Gaussian bump on one side that
  the six parameters cannot describe (see ``plan-ood``).

Every case gets its own blade, its own gmsh mesh and its own OpenFOAM case (single core).

Usage::

    python -m turboai.dataset.phase2_campaign plan     --name geo_v1 --m 7 --n-test 32
    python -m turboai.dataset.phase2_campaign plan-ood --name geo_v1
    python -m turboai.dataset.phase2_campaign plan-augmented --name geo_v2     # training blades with deviations
    python -m turboai.dataset.phase2_campaign plan-defects --name defect_v1   # single-defect study
    python -m turboai.dataset.phase2_campaign run      --name geo_v1 --workers 6
    python -m turboai.dataset.phase2_campaign collect  --name geo_v1
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from turboai.config import DATA, PROFILE
from turboai.dataset.phase1_campaign import N_STATIONS, SCALAR_KEYS, dataset_dir, wall_curves
from turboai.flow import p_out_from_M2is
from turboai.geometry.parametric import PARAMS, Ls89Family

OP_BOUNDS = {"M2is": (0.70, 1.05), "alpha_in_deg": (-10.0, 10.0)}
P0_FIXED, T0_FIXED = 1.435e5, 420.0
KEYS = list(PARAMS) + list(OP_BOUNDS)                 # column order of the input matrix X
GEO_KEYS = ["geo_throat_mm", "geo_min_thickness_mm", "geo_axial_chord_mm"]


def _bounds():
    lo = [PARAMS[k][0] for k in PARAMS] + [v[0] for v in OP_BOUNDS.values()]
    hi = [PARAMS[k][1] for k in PARAMS] + [v[1] for v in OP_BOUNDS.values()]
    return np.array(lo), np.array(hi)


def _row(case_id, split, p, check, bumps=None):
    row = dict(id=case_id, split=split, **p, **{f"geo_{k}": v for k, v in check.items() if k != "valid"})
    if bumps:
        row["bumps"] = bumps
    return row


# planning -----------------------------------------------------------------------------------------
def _write_plan(d: Path, rows: list, force: bool = False):
    """Write <d>/plan.json, refusing to change or drop a planned case that has already been run.

    Appending cases or re-planning identically is allowed. Anything else would leave case results on
    disk that no longer correspond to their plan, so it needs ``force`` (or a new data-set name).
    """
    f = d / "plan.json"
    if f.exists() and not force:
        new = {r["id"]: r for r in rows}
        stale = [r["id"] for r in json.loads(f.read_text())
                 if (d / "cases" / r["id"]).exists() and new.get(r["id"]) != r]
        if stale:
            raise SystemExit(f"refusing to overwrite {f}: {len(stale)} existing cases would no longer match "
                             f"their plan (e.g. {', '.join(stale[:3])}). Use another --name, or --force.")
    d.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(rows, indent=1))


def plan(name, m=7, n_test=32, seed=0, force=False):
    from scipy.stats import qmc
    lo, hi = _bounds()
    fam = Ls89Family(PROFILE)
    train = qmc.scale(qmc.Sobol(len(KEYS), scramble=True, seed=seed).random_base2(m), lo, hi)
    test = qmc.scale(qmc.LatinHypercube(len(KEYS), seed=seed + 1000).random(n_test), lo, hi)
    rows, n_invalid = [], 0
    for split, pts in (("train", train), ("test", test)):
        for i, r in enumerate(pts):
            p = dict(zip(KEYS, map(float, r)))
            check = fam.check(fam.make({k: p[k] for k in PARAMS}))
            if not check["valid"]:
                n_invalid += 1
                continue
            rows.append(_row(f"{split[:2]}{i:04d}", split, p, check))
    d = dataset_dir(name)
    if (d / "plan.json").exists():    # keep the out-of-family rows appended by plan_ood (re-planning is idempotent)
        rows += [r for r in json.loads((d / "plan.json").read_text()) if r["split"] == "ood"]
    _write_plan(d, rows, force)
    print(f"{len(rows)} cases planned ({n_invalid} invalid geometries skipped) -> {d / 'plan.json'}")
    return rows


def plan_ood(name, n=16, seed=7, force=False):
    """Append ``n`` out-of-family cases to an existing plan.

    The family part is drawn from the central 70 % of each range; the bump is placed on the upper
    or lower side at s0 in [0.2, 0.8] with a width of 4-10 % and an amplitude of 0.4-1.0 % of the
    chord (0.3-0.7 mm), positive or negative. Typical of a manufacturing deviation or a dent.
    """
    d = dataset_dir(name)
    rows = [r for r in json.loads((d / "plan.json").read_text()) if r["split"] != "ood"]
    fam = Ls89Family(PROFILE)
    rng = np.random.default_rng(seed)
    lo, hi = _bounds()
    k = tries = 0
    while k < n and tries < 20 * n:
        tries += 1
        p = dict(zip(KEYS, map(float, lo + (hi - lo) * (0.15 + 0.7 * rng.random(len(KEYS))))))
        bump = {"side": str(rng.choice(["upper", "lower"])), "s0": float(rng.uniform(0.2, 0.8)),
                "w": float(rng.uniform(0.04, 0.10)), "amp": float(rng.choice([-1, 1]) * rng.uniform(0.004, 0.010))}
        check = fam.check(fam.make({q: p[q] for q in PARAMS}, [bump]))
        if not check["valid"]:
            continue
        rows.append(_row(f"od{k:04d}", "ood", p, check, [bump]))
        k += 1
    _write_plan(d, rows, force)
    print(f"{k} out-of-family cases appended -> {d / 'plan.json'}")


def plan_augmented(name="geo_v2", m=7, seed=11, force=False):
    """Training blades WITH local deviations: family shape + one random bump or dent each.

    This is the data a geometry-aware model can learn deviations from (as-manufactured or scanned
    blades in practice). Family parameters and operating point come from a Sobol sequence with a new
    seed; the deviation has a random side, position s0 in [0.05, 0.95], width w in [0.03, 0.10] and
    amplitude 0.2-1.0 % of the chord with random sign. All cases are 'train': the test, out-of-family
    and defect blades of the other data sets remain unseen.

    Each case draws from its own random stream (seeded with (seed, i)), so a change in the validity
    of one draw, for example after a change of the geometry code, cannot shift the deviations of all
    the following cases.
    """
    from scipy.stats import qmc
    lo, hi = _bounds()
    fam = Ls89Family(PROFILE)
    pts = qmc.scale(qmc.Sobol(len(KEYS), scramble=True, seed=seed).random_base2(m), lo, hi)
    rows = []
    for i, r in enumerate(pts):
        p = dict(zip(KEYS, map(float, r)))
        rng = np.random.default_rng([seed, i])
        for _ in range(20):                       # redraw the deviation until the blade is valid
            bump = {"side": str(rng.choice(["upper", "lower"])), "s0": float(rng.uniform(0.05, 0.95)),
                    "w": float(rng.uniform(0.03, 0.10)), "amp": float(rng.choice([-1, 1]) * rng.uniform(0.002, 0.010))}
            check = fam.check(fam.make({q: p[q] for q in PARAMS}, [bump]))
            if check["valid"]:
                rows.append(_row(f"ag{i:04d}", "train", p, check, [bump]))
                break
    d = dataset_dir(name)
    _write_plan(d, rows, force)
    print(f"{len(rows)} augmented training cases planned -> {d / 'plan.json'}")


def plan_defects(name="defect_v1", M2is=0.90, alpha=0.0, n_pos=12, width=0.05, amp=0.006, force=False,
                 mesh="coarse", ids=None):
    """Surface-defect study on the baseline blade at one operating point.

    A local bump (amp > 0, protrusion such as a deposit) or dent (amp < 0, such as erosion or
    foreign-object damage) of ``amp`` chord (0.006 c = 0.4 mm) and Gaussian width ``width`` (in
    normalised arc length) is placed at ``n_pos`` positions along each side. Together with the
    undamaged blade, the results map how much each location of the surface matters for the
    performance: a damage-tolerance map of the vane.

    ``mesh`` selects the mesh preset (``fine`` re-runs cases on the validation fine mesh, to check that
    the map is mesh-independent) and ``ids`` keeps only the listed cases.
    """
    fam = Ls89Family(PROFILE)
    base = {k: 0.0 for k in PARAMS}
    op = {"M2is": M2is, "alpha_in_deg": alpha}
    rows = [_row("baseline", "defect", {**base, **op}, fam.check(fam.make(base)))]
    for side in ("upper", "lower"):
        for sign, tag in ((1, "p"), (-1, "m")):
            for s0 in np.linspace(0.06, 0.94, n_pos):
                bump = {"side": side, "s0": float(s0), "w": width, "amp": sign * amp}
                check = fam.check(fam.make(base, [bump]))
                if check["valid"]:
                    rows.append(_row(f"{side[0]}{tag}{s0:.2f}".replace(".", ""), "defect", {**base, **op},
                                     check, [bump]))
    if ids:
        rows = [r for r in rows if r["id"] in ids]
    if mesh != "coarse":
        rows = [{**r, "mesh": mesh} for r in rows]
    d = dataset_dir(name)
    _write_plan(d, rows, force)
    print(f"{len(rows)} defect cases planned -> {d / 'plan.json'}")


BLIND_DEFECTS = [   # (side, s0, w, amp): positions, widths and amplitudes not on the defect_v1 grid
    ("lower", 0.50, 0.05, 0.006), ("lower", 0.58, 0.05, 0.006), ("lower", 0.66, 0.05, 0.006),
    ("lower", 0.62, 0.03, 0.006), ("lower", 0.62, 0.08, 0.006), ("lower", 0.62, 0.05, 0.003),
    ("lower", 0.58, 0.05, -0.006), ("upper", 0.40, 0.05, 0.006),
]


def plan_blind(name="defect_blind", M2is=0.90, alpha=0.0, force=False):
    """Blind test of the damage-tolerance predictions: defects off the grid of ``plan_defects``.

    Positions between the grid points, narrower and wider defects, a smaller amplitude (0.2 mm) and a
    dent, all on the baseline blade at the operating point of the defect campaign. The intact blade is
    included so that changes can be computed on the same mesh family.
    """
    fam = Ls89Family(PROFILE)
    base = {k: 0.0 for k in PARAMS}
    op = {"M2is": M2is, "alpha_in_deg": alpha}
    rows = [_row("baseline", "defect", {**base, **op}, fam.check(fam.make(base)))]
    for k, (side, s0, w, amp) in enumerate(BLIND_DEFECTS):
        bump = {"side": side, "s0": s0, "w": w, "amp": amp}
        check = fam.check(fam.make(base, [bump]))
        if check["valid"]:
            rows.append(_row(f"bl{k:02d}", "defect", {**base, **op}, check, [bump]))
    d = dataset_dir(name)
    _write_plan(d, rows, force)
    print(f"{len(rows)} blind-test cases planned -> {d / 'plan.json'}")


MESH_SCALES = (0.94, 0.97, 1.00, 1.03, 1.06)


def plan_mesh_noise(name="mesh_noise", M2is=0.90, alpha=0.0, force=False):
    """The same blade on slightly different meshes: how much do the results scatter?

    Every blade of a shape data set gets its own unstructured mesh, so its discretisation error differs
    a little from that of its neighbours: to a surrogate this looks like noise. Here the intact LS-89 is
    meshed with every target cell size scaled by the factors in MESH_SCALES (same first cell height and
    boundary-layer block) and run twice: with the usual stopping criterion, and fully converged (4000
    iterations, no residual control; run with ``--iters 4000``). The scatter of the second group is the
    remeshing noise alone; the first adds the iterative error of the data sets.
    """
    fam = Ls89Family(PROFILE)
    base = {k: 0.0 for k in PARAMS}
    op = {"M2is": M2is, "alpha_in_deg": alpha}
    check = fam.check(fam.make(base))
    rows = []
    for k, f in enumerate(MESH_SCALES):
        rows.append({**_row(f"ms{k}s", "noise", {**base, **op}, check), "mesh_scale": f})
        rows.append({**_row(f"ms{k}c", "noise", {**base, **op}, check), "mesh_scale": f, "res_tol": 1e-12})
    d = dataset_dir(name)
    _write_plan(d, rows, force)
    print(f"{len(rows)} mesh-noise cases planned -> {d / 'plan.json'}")


# execution -----------------------------------------------------------------------------------------
def run_one(row, ds_dir: str, iters: int = 3000):
    """Blade -> mesh -> CFD -> post-processing for one planned case (errors go to <case>/FAILED)."""
    from turboai.cfd.case import CaseParams, InvalidMeshError, build_case, run_case
    from turboai.mesh.cascade_mesh import BL_FALLBACK, PRESETS, build as build_mesh
    from turboai.post.post import export_fields, postprocess
    case = Path(ds_dir) / "cases" / row["id"]
    if (case / "results" / "scalars.json").exists():
        return row["id"], "skipped", 0.0
    t0 = time.time()
    try:
        geo = Path(ds_dir) / "geometry"            # kept outside the case: build_case wipes the case dir
        geo.mkdir(parents=True, exist_ok=True)
        xy = Ls89Family(PROFILE).make({k: row[k] for k in PARAMS}, row.get("bumps"))
        prof = geo / f"{row['id']}_profile.dat"
        np.savetxt(prof, xy)
        msh = geo / f"{row['id']}.msh"
        params = CaseParams(P0=P0_FIXED, T0=T0_FIXED, p_out=float(p_out_from_M2is(P0_FIXED, row["M2is"])),
                            alpha_in_deg=row["alpha_in_deg"], n_iter=iters, write_interval=iters,
                            res_tol=row.get("res_tol", 2e-5))
        mesh_kw = dict(PRESETS[row.get("mesh", "coarse")])
        if "mesh_scale" in row:                     # scale every target cell size (mesh-noise study)
            mesh_kw.update({k: v * row["mesh_scale"] for k, v in mesh_kw.items() if k.startswith("h_")})
        # Mesh and convert; a mesh rejected by gmsh or by checkMesh is rebuilt with a thinner
        # boundary-layer block (strongly curved local deviations near the leading edge need it).
        mesh_info = None
        for factor in BL_FALLBACK:
            try:
                build_mesh(xy, msh, bl_factors=(factor,), **mesh_kw)
                build_case(case, msh, params)
                mesh_info = {"bl_factor": factor}
                break
            except Exception as err:  # noqa: BLE001  - gmsh failure or InvalidMeshError
                print(f"{row['id']}: mesh rejected with boundary-layer factor {factor} ({err})", flush=True)
        if mesh_info is None:
            raise InvalidMeshError("no valid mesh for any boundary-layer thickness")
        run_case(case, nproc=1)
        postprocess(case, prof)
        export_fields(case)
        shutil.copy(prof, case / "results" / "profile.dat")
        if mesh_info["bl_factor"] != 1.0:                 # record a mesh fallback in the results
            sc_file = case / "results" / "scalars.json"
            sc_file.write_text(json.dumps({**json.loads(sc_file.read_text()), "mesh_bl_factor": mesh_info["bl_factor"]},
                                          indent=2))
        msh.unlink(missing_ok=True)               # the polyMesh is kept; the .msh is not needed
        return row["id"], "ok", time.time() - t0
    except Exception as e:  # noqa: BLE001
        case.mkdir(parents=True, exist_ok=True)
        (case / "FAILED").write_text(traceback.format_exc())
        return row["id"], f"failed: {e}", time.time() - t0


def run(name, workers=6, iters=3000, only=None):
    d = dataset_dir(name)
    rows = json.loads((d / "plan.json").read_text())
    if only:
        rows = [r for r in rows if r["split"] == only]
    print(f"running {len(rows)} cases with {workers} workers, at most {iters} iterations each", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_one, r, str(d), iters) for r in rows]
        for k, f in enumerate(as_completed(futures), 1):
            cid, status, dt = f.result()
            print(f"[{k:4d}/{len(rows)}] {cid} {status} ({dt:.0f}s)  elapsed {(time.time() - t0) / 60:.1f} min",
                  flush=True)


# collection ------------------------------------------------------------------------------------------
def collect(name):
    """Gather finished cases into <name>.npz and copy the blade outlines to <name>_profiles/.

    Arrays: X (8 inputs, see X_names), G (throat, min thickness, axial chord), Y (scalars),
    Mis_SS / Mis_PS (N x 120), x_stations, ids, split ('train', 'test' or 'ood').
    """
    d = dataset_dir(name)
    rows = json.loads((d / "plan.json").read_text())
    xs = np.linspace(0.0, 1.0, N_STATIONS)
    X, G, S, MS, MP, ids, split = [], [], [], [], [], [], []
    for r in rows:
        res = d / "cases" / r["id"] / "results"
        if not (res / "scalars.json").exists():
            continue
        sc = json.loads((res / "scalars.json").read_text())
        ss, ps = wall_curves(res, xs)
        X.append([r[k] for k in KEYS])
        G.append([r[k] for k in GEO_KEYS])
        S.append([sc.get(k, np.nan) for k in SCALAR_KEYS])
        MS.append(ss)
        MP.append(ps)
        ids.append(r["id"])
        split.append(r["split"])
    out = d / f"{name}.npz"
    np.savez_compressed(out, X=np.array(X), X_names=np.array(KEYS), G=np.array(G), G_names=np.array(GEO_KEYS),
                        Y=np.array(S), Y_names=np.array(SCALAR_KEYS), Mis_SS=np.array(MS), Mis_PS=np.array(MP),
                        x_stations=xs, ids=np.array(ids), split=np.array(split))
    print(f"{len(ids)}/{len(rows)} cases collected -> {out}")
    dst = DATA / "datasets"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(out, dst)
    profiles = dst / f"{name}_profiles"
    profiles.mkdir(exist_ok=True)
    for i in ids:
        shutil.copy(d / "geometry" / f"{i}_profile.dat", profiles / f"{i}.dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Phase 2 CFD campaign (blade shape + operating point).")
    ap.add_argument("cmd", choices=["plan", "plan-ood", "plan-augmented", "plan-defects", "plan-blind",
                                    "plan-mesh-noise", "run", "collect", "one"])
    ap.add_argument("--name", help="data set (default: geo_v2 for plan-augmented, defect_v1 for "
                                   "plan-defects, geo_v1 otherwise)")
    ap.add_argument("--force", action="store_true", help="allow a plan to change cases already run")
    ap.add_argument("--m", type=int, default=7, help="training set size = 2^m")
    ap.add_argument("--n-test", type=int, default=32)
    ap.add_argument("--n-ood", type=int, default=16)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--only", choices=["train", "test", "ood", "defect"])
    ap.add_argument("--id", help="with 'one': run this single planned case")
    ap.add_argument("--mesh", default="coarse", choices=["coarse", "fine"], help="plan-defects: mesh preset")
    ap.add_argument("--ids", nargs="*", help="plan-defects: keep only these cases")
    a = ap.parse_args()
    a.name = a.name or {"plan-augmented": "geo_v2", "plan-defects": "defect_v1",
                        "plan-blind": "defect_blind", "plan-mesh-noise": "mesh_noise"}.get(a.cmd, "geo_v1")
    if a.cmd == "plan":
        plan(a.name, a.m, a.n_test, force=a.force)
    elif a.cmd == "plan-ood":
        plan_ood(a.name, a.n_ood, force=a.force)
    elif a.cmd == "plan-augmented":
        plan_augmented(a.name, a.m, force=a.force)
    elif a.cmd == "plan-defects":
        plan_defects(a.name, force=a.force, mesh=a.mesh, ids=a.ids)
    elif a.cmd == "plan-blind":
        plan_blind(a.name, force=a.force)
    elif a.cmd == "plan-mesh-noise":
        plan_mesh_noise(a.name, force=a.force)
    elif a.cmd == "run":
        run(a.name, a.workers, a.iters, a.only)
    elif a.cmd == "collect":
        collect(a.name)
    else:
        d = dataset_dir(a.name)
        row = next(r for r in json.loads((d / "plan.json").read_text()) if r["id"] == a.id)
        print(run_one(row, str(d), a.iters))
