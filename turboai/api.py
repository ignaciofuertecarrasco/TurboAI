"""High-level Python API: one call from blade shape and operating point to CFD results.

This is the entry point used by programs that drive the solver chain without knowing its
internals (the Tesseract component in the companion repository, scripts, notebooks):

* :func:`simulate` builds the blade from the six family parameters (and optional local bumps),
  meshes the periodic passage with gmsh, runs OpenFOAM's rhoSimpleFoam and returns the integral
  quantities and the wall distributions;
* :func:`aerothermal` runs the adiabatic + isothermal pair on the same mesh and returns the hot-gas
  boundary-condition table (p, T_aw, h on the wall faces) for a thermal analysis of the metal.

Both work in a scratch directory and return plain Python/NumPy objects. The OpenFOAM environment
must be loaded (``scripts/ofenv.sh``, or the Tesseract image).
"""
from __future__ import annotations

import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from turboai.cfd.case import CaseParams, InvalidMeshError, build_case, run_case
from turboai.config import PROFILE
from turboai.flow import p_out_from_M2is
from turboai.geometry.parametric import PARAMS, Ls89Family


def _geometry(work: Path, shape: dict | None, bumps: list | None, mesh: str):
    from turboai.mesh.cascade_mesh import BL_FALLBACK, PRESETS, build as build_mesh
    fam = Ls89Family(PROFILE)
    xy = fam.make({k: v for k, v in (shape or {}).items() if k in PARAMS}, bumps)
    chk = fam.check(xy)
    if not chk["valid"]:
        raise ValueError(f"invalid blade: {chk}")
    prof = work / "profile.dat"
    np.savetxt(prof, xy)
    msh = work / "mesh.msh"
    mesh_case = work / "mesh_case"
    for factor in BL_FALLBACK:
        try:
            build_mesh(xy, msh, bl_factors=(factor,), **PRESETS[mesh])
            build_case(mesh_case, msh, CaseParams())
            return prof, mesh_case, chk
        except Exception:  # noqa: BLE001 - gmsh failure or InvalidMeshError: retry with a thinner layer
            continue
    raise InvalidMeshError("no valid mesh for this blade")


def _run(case_dir: str, prof: str, mesh_case: str, params: dict):
    from turboai.post.post import postprocess
    case = build_case(Path(case_dir), None, CaseParams(**params), mesh_from=Path(mesh_case))
    run_case(case, nproc=params.get("nproc", 1))
    scalars, wall = postprocess(case, prof)
    return scalars, {k: np.asarray(v) for k, v in wall.items()}


def simulate(P0=1.6e5, T0=420.0, M2is=0.9, alpha=0.0, shape=None, bumps=None, Tu=0.01, wall_T=0.0,
             viscous_work=False, mesh="coarse", iters=3000, nproc=1, work_dir=None) -> dict:
    """Run one cascade case. Returns ``{"scalars": {...}, "wall": {...}, "geometry": {...}}``."""
    with tempfile.TemporaryDirectory(prefix="turboai_", dir=work_dir) as tmp:
        work = Path(tmp)
        prof, mesh_case, chk = _geometry(work, shape, bumps, mesh)
        params = dict(P0=P0, T0=T0, p_out=float(p_out_from_M2is(P0, M2is)), alpha_in_deg=alpha, Tu=Tu,
                      wall_T=wall_T, viscous_work=viscous_work, n_iter=iters, write_interval=iters, nproc=nproc)
        scalars, wall = _run(str(work / "case"), str(prof), str(mesh_case), params)
        wall["side"] = (wall["side"] == "SS").astype(int)
        return dict(scalars=scalars, wall=wall, geometry=chk)


def aerothermal(P0=10e5, T0=1600.0, M2is=0.9, alpha=0.0, shape=None, bumps=None, wall_T=1100.0, Tu=0.01,
                mesh="coarse", iters=3000, work_dir=None) -> dict:
    """Hot-gas boundary conditions from an adiabatic and an isothermal run (in parallel, same mesh).

    Returns the wall table x, y, p, T_aw, q (at ``wall_T``), h = q / (T_aw - wall_T), the main-stream
    mass flow per unit span and the scalars of the adiabatic run. The viscous work is always included
    in the energy equation (it sets the recovery temperature).
    """
    with tempfile.TemporaryDirectory(prefix="turboai_ht_", dir=work_dir) as tmp:
        work = Path(tmp)
        prof, mesh_case, chk = _geometry(work, shape, bumps, mesh)
        base = dict(P0=P0, T0=T0, p_out=float(p_out_from_M2is(P0, M2is)), alpha_in_deg=alpha, Tu=Tu,
                    viscous_work=True, n_iter=iters, write_interval=iters)
        with ProcessPoolExecutor(max_workers=2) as ex:
            f_ad = ex.submit(_run, str(work / "adiabatic"), str(prof), str(mesh_case), {**base, "wall_T": 0.0})
            f_iso = ex.submit(_run, str(work / "isothermal"), str(prof), str(mesh_case), {**base, "wall_T": wall_T})
            (sc_ad, ad), (_, iso) = f_ad.result(), f_iso.result()
        q = -iso["wallHeatFlux"]                       # into the metal
        h = q / (ad["T"] - wall_T)
        return dict(x=ad["x"], y=ad["y"], s=ad["s"], side=(ad["side"] == "SS").astype(int), p=ad["p"], Mis=ad["Mis"],
                    T_aw=ad["T"], q=q, h=h, mdot_per_m=float(sc_ad["mdot_per_m"]), scalars=sc_ad, geometry=chk)
