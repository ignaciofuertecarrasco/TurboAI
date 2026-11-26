"""Integrity audit of every CFD case of the data sets.

For each finished case it checks that

* the mesh passed OpenFOAM's checkMesh ("Mesh OK."). Phase 1 cases copy one converted base mesh
  (``<runs>/meshes/base_coarse``), whose checkMesh log is used for all of them;
* the final solver stage ended normally;
* the run converged: number of iterations (3000 = iteration limit), inlet-outlet mass imbalance and
  mass-flow drift over the last 10 % of the iterations;
* the operating point is the requested one (exit isentropic Mach number).

It also lists cases with a FAILED marker. Nothing is modified.

Usage::

    python -m turboai.dataset.audit                  # all data sets
    python -m turboai.dataset.audit geo_v2 defect_v1 # selected data sets

Writes ``results/verification/audit.json``.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from turboai.config import RESULTS, RUNS

DATASETS = ("bc_v1", "geo_v1", "geo_v2", "defect_v1")
ITER_LIMIT = 3000


def _mesh_ok(case) -> bool | None:
    log = case / "log.checkMesh"
    return ("Mesh OK." in log.read_text()) if log.exists() else None


def _ended(case) -> bool:
    log = case / "log.solver"
    return log.exists() and any(line.strip() == "End" for line in log.read_text(errors="ignore").splitlines()[-30:])


def audit(name: str) -> dict:
    d = RUNS / "datasets" / name / "cases"
    plan = json.loads((RUNS / "datasets" / name / "plan.json").read_text())
    records, failed, missing = [], [], []
    shared_mesh = None
    for row in plan:
        case = d / row["id"]
        sc = case / "results" / "scalars.json"
        if (case / "FAILED").exists():
            failed.append(row["id"])
            continue
        if not sc.exists():
            missing.append(row["id"])
            continue
        s = json.loads(sc.read_text())
        mesh = _mesh_ok(case)
        if mesh is None and shared_mesh is None:      # phase 1: every case copies the converted base mesh
            shared_mesh = _mesh_ok(RUNS / "meshes" / "base_coarse")
        records.append({"id": row["id"], "mesh_ok": mesh if mesh is not None else shared_mesh,
                        "ended": _ended(case), "iterations": s["iteration"],
                        "mass_imbalance": s.get("mass_imbalance"), "mdot_drift": s.get("mdot_drift_last10pct"),
                        "dM2is": s["M2is_actual"] - s["inputs"]["M2is"], "zeta": s["zeta"]})
    it = np.array([r["iterations"] for r in records])
    imb = np.abs([r["mass_imbalance"] for r in records])
    drift = np.abs([r["mdot_drift"] for r in records])
    return {"n_planned": len(plan), "n_done": len(records), "failed": failed, "missing": missing,
            "mesh_not_ok": [r["id"] for r in records if r["mesh_ok"] is False],
            "mesh_unchecked": [r["id"] for r in records if r["mesh_ok"] is None],
            "not_ended": [r["id"] for r in records if not r["ended"]],
            "at_iteration_limit": [r["id"] for r in records if r["iterations"] >= ITER_LIMIT],
            "mass_imbalance_max": float(imb.max()), "mass_imbalance_median": float(np.median(imb)),
            "mdot_drift_max": float(drift.max()), "mdot_drift_median": float(np.median(drift)),
            "iterations_median": float(np.median(it)),
            "dM2is_max": float(np.abs([r["dM2is"] for r in records]).max())}


def main():
    names = sys.argv[1:] or DATASETS
    report = {}
    for name in names:
        if not (RUNS / "datasets" / name / "plan.json").exists():
            continue
        a = report[name] = audit(name)
        flags = {k: len(a[k]) for k in ("failed", "missing", "mesh_not_ok", "mesh_unchecked", "not_ended",
                                         "at_iteration_limit")}
        print(f"{name:10s} {a['n_done']:4d}/{a['n_planned']:<4d} {flags}  imbalance max {a['mass_imbalance_max']:.1e}"
              f"  drift median {a['mdot_drift_median']:.1e} max {a['mdot_drift_max']:.1e}")
    out = RESULTS / "verification"
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
