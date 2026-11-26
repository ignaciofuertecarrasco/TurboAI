"""Iterative convergence error of the data-set runs.

The CFD runs of the data sets stop when the initial residuals of p, U and e fall below 2e-5 (or after
3000 iterations). A residual measures how well the discrete equations are satisfied at one iteration;
it does not say how far an integral quantity, such as the mass flow, still is from its converged value.
This module measures that distance directly: it copies finished cases, continues each one from its
last iteration with the residual control switched off, and compares the scalars and the blade loading
before and after.

Usage::

    python -m turboai.cfd.iterative_error --name geo_v1 --ids te0000 te0005 --iters 4000
    python -m turboai.cfd.iterative_error --name geo_v1 --sample 8      # a spread of test cases

Results go to ``results/verification/iterative_error.json``.
"""
from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from turboai.config import PROFILE, RESULTS, RUNS
from turboai.cfd.case import _ended, _set_entry, sh

XS = np.linspace(0, 1, 120)


def continue_case(src: Path, dst: Path, iters: int) -> Path:
    """Copy case ``src`` to ``dst`` and continue it to ``iters`` iterations without residual control."""
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("results", "processor*", "*.msh"))
    ctrl = dst / "system" / "controlDict"
    ctrl.write_text(_set_entry(_set_entry(ctrl.read_text(), "endTime", str(iters)), "writeInterval", str(iters)))
    fvs = dst / "system" / "fvSolution"
    fvs.write_text(fvs.read_text().replace("residualControl {", "residualControl_off {"))
    rc = sh("rhoSimpleFoam", dst, "log.solver.continued", check=False)
    if rc != 0 or not _ended(dst / "log.solver.continued"):
        raise RuntimeError(f"continuation of {src.name} failed, see {dst / 'log.solver.continued'}")
    return dst


def compare(name: str, case_id: str, iters: int) -> dict:
    """Continue one case and return the change of every output."""
    from turboai.dataset.phase1_campaign import wall_curves
    from turboai.post.post import postprocess
    src = RUNS / "datasets" / name / "cases" / case_id
    dst = RUNS / "checks" / "iterative" / name / case_id
    before = json.loads((src / "results" / "scalars.json").read_text())
    mis_before = np.concatenate(wall_curves(src / "results", XS))
    continue_case(src, dst, iters)
    profile = src / "results" / "profile.dat"
    after, _ = postprocess(dst, profile if profile.exists() else PROFILE)
    mis_after = np.concatenate(wall_curves(dst / "results", XS))
    return {"id": case_id, "M2is": before["inputs"]["M2is"], "iterations_before": before["iteration"],
            "iterations_after": after["iteration"],
            "d_mdot_rel": (after["mdot_per_m"] - before["mdot_per_m"]) / after["mdot_per_m"],
            "d_zeta_pp": (after["zeta"] - before["zeta"]) * 100,
            "d_alpha2_deg": after["alpha2_deg"] - before["alpha2_deg"],
            "d_mis_mae": float(np.abs(mis_after - mis_before).mean()),
            "d_mis_max": float(np.abs(mis_after - mis_before).max()),
            "mdot_drift_before": before.get("mdot_drift_last10pct"),
            "mdot_drift_after": after.get("mdot_drift_last10pct")}


def sample_ids(name: str, n: int) -> list[str]:
    """``n`` test cases of a data set, evenly spread in exit Mach number."""
    plan = [r for r in json.loads((RUNS / "datasets" / name / "plan.json").read_text()) if r["split"] == "test"]
    plan.sort(key=lambda r: r["M2is"])
    return [plan[int(i)]["id"] for i in np.linspace(0, len(plan) - 1, n).round()]


def main():
    ap = argparse.ArgumentParser(description="Iterative convergence error: continue finished cases.")
    ap.add_argument("--name", default="geo_v1")
    ap.add_argument("--ids", nargs="*", default=[])
    ap.add_argument("--sample", type=int, default=0, help="pick this many test cases spread in M2is")
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    ids = a.ids or sample_ids(a.name, a.sample)
    with ProcessPoolExecutor(a.workers) as pool:
        records = list(pool.map(compare, [a.name] * len(ids), ids, [a.iters] * len(ids)))
    keys = ("d_mdot_rel", "d_zeta_pp", "d_alpha2_deg", "d_mis_mae")
    summary = {k: {"mean_abs": float(np.mean([abs(r[k]) for r in records])),
                   "max_abs": float(np.max([abs(r[k]) for r in records]))} for k in keys}
    out = RESULTS / "verification"
    out.mkdir(parents=True, exist_ok=True)
    (out / "iterative_error.json").write_text(json.dumps({"name": a.name, "iters": a.iters, "summary": summary,
                                                          "cases": records}, indent=1))
    for r in records:
        print(f"{r['id']}  M2is={r['M2is']:.3f}  it {r['iterations_before']:.0f}->{r['iterations_after']:.0f}  "
              f"dmdot={r['d_mdot_rel'] * 100:+.3f} %  dzeta={r['d_zeta_pp']:+.4f} pp  "
              f"dalpha2={r['d_alpha2_deg']:+.4f} deg  dMis(mean)={r['d_mis_mae']:.5f}")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
