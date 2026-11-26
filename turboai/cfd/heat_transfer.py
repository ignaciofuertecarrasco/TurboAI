"""Aero-thermal boundary conditions for the blade: adiabatic wall temperature and heat transfer coefficient.

The external heat load on a turbine vane is usually handed to the thermal (FEA) analysis as two
surface fields: the adiabatic wall temperature T_aw and the heat transfer coefficient h, so that the
heat flux into the metal at any wall temperature is

    q = h (T_aw - T_w).

Both come from CFD with the classical two-run method (with the viscous work added to the solver's
energy equation, see turboai.cfd.case; without it the recovery temperature is badly underpredicted):

1. an **adiabatic** run gives T_aw directly (the wall temperature when no heat crosses the wall);
2. an **isothermal** run at a wall temperature T_w gives the wall heat flux q, hence
   h = q / (T_aw - T_w).

A second isothermal run at a different T_w checks the assumption behind the method, that h does not
depend on the wall temperature (it does, weakly, through the gas properties near the wall).

The gas model is the one of the aerodynamic cases (perfect gas, constant cp, Sutherland viscosity,
Pr = 0.71, turbulent Prandtl number 0.85). At engine temperatures cp of real air is ~15 % higher
than the constant value used; this changes h by a few per cent and is accepted for this work.

Checks written to ``summary.json``:

* stagnation-point heat transfer against the Froessling correlation for a cylinder of the
  leading-edge diameter, Nu_D = 1.14 Re_D^0.5 Pr^0.4;
* recovery factor r = (T_aw - T) / (T0 - T) on the pressure side against the turbulent value Pr^(1/3);
* wall y+ (the heat flux needs y+ ~ 1).

Usage::

    python -m turboai.cfd.heat_transfer run --name engine --P0 10e5 --T0 1600 --M2is 0.9 --Tw 1100 900
    python -m turboai.cfd.heat_transfer run --name engine_fine --mesh fine ...   # mesh check

Results go to ``results/aerothermal/<name>/``: ``htc.csv`` (the boundary-condition table for the
thermal analysis), ``summary.json`` and ``htc.png``.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from turboai.config import GAMMA as G, PROFILE, R_GAS as R, RESULTS, RUNS

PR = 0.71


def sutherland(T):
    """Dynamic viscosity of air [Pa s] (same constants as the CFD)."""
    return 1.458e-6 * T ** 1.5 / (T + 110.4)


def _run_one(case_name, P0, T0, M2is, wall_T, mesh, iters, Tu, viscous_work=True):
    from turboai.cfd.case import CaseParams, build_case, run_case
    from turboai.dataset.phase1_campaign import base_mesh
    from turboai.flow import p_out_from_M2is
    from turboai.post.post import postprocess
    case = RUNS / "aerothermal" / case_name
    if (case / "results" / "scalars.json").exists():
        return case_name, "skipped", 0.0
    t0 = time.time()
    params = CaseParams(P0=P0, T0=T0, p_out=float(p_out_from_M2is(P0, M2is)), wall_T=wall_T, Tu=Tu,
                        n_iter=iters, write_interval=iters, viscous_work=viscous_work)
    build_case(case, None, params, mesh_from=base_mesh(mesh))
    run_case(case, nproc=1)
    postprocess(case, PROFILE)
    return case_name, "ok", time.time() - t0


def leading_edge_diameter(profile, n_fit=15):
    """Diameter of the circle fitted (least squares) through the points closest to the leading edge."""
    from turboai.mesh.cascade_mesh import resample_profile
    pts = resample_profile(profile, n=2000)
    i = pts[:, 0].argmin()
    idx = (np.arange(-n_fit, n_fit + 1) + i) % len(pts)
    x, y = pts[idx, 0], pts[idx, 1]
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]
    (xc, yc, c), *_ = np.linalg.lstsq(A, x ** 2 + y ** 2, rcond=None)
    return 2 * np.sqrt(c + xc ** 2 + yc ** 2)


def _inlet_state(mesh):
    inlet = mesh["boundary"]["inlet"]
    p = np.asarray(inlet.cell_data["p"]).mean()
    T = np.asarray(inlet.cell_data["T"]).mean()
    U = np.linalg.norm(np.asarray(inlet.cell_data["U"]), axis=1).mean()
    return p, T, U


def analyse(name, P0, T0, wall_T):
    """Combine the adiabatic and isothermal runs into the boundary-condition table."""
    from turboai.mesh.cascade_mesh import resample_profile
    from turboai.post.post import blade_distribution, read_case
    prof_raw = np.loadtxt(PROFILE)
    prof = resample_profile(prof_raw, n=2000)
    runs = {}
    for tag in ["adiabatic"] + [f"Tw{int(t)}" for t in wall_T]:
        mesh, _ = read_case(RUNS / "aerothermal" / f"{name}_{tag}")
        runs[tag] = (mesh, blade_distribution(mesh, P0, prof)[0])
    mesh_ad, ad = runs["adiabatic"]
    T_aw = ad["T"]
    out = dict(x=ad["x"], y=ad["y"], is_suction=(ad["side"] == "SS").astype(int), s=ad["s"], p=ad["p"],
               Mis=ad["Mis"], T_aw=T_aw)
    summary = dict(name=name, P0=P0, T0=T0, wall_T=list(wall_T), n_faces=int(len(T_aw)))
    q_adiabatic = np.abs(ad.get("wallHeatFlux", np.zeros(1))).max()
    for t in wall_T:
        mesh, d = runs[f"Tw{int(t)}"]
        assert np.allclose(d["x"], ad["x"]) and np.allclose(d["y"], ad["y"]), "runs must share the mesh"
        # OpenFOAM's wallHeatFlux is positive for heat leaving the wall into the fluid;
        # q below is the heat flux INTO the metal
        q = -d["wallHeatFlux"]
        h = q / (T_aw - t)
        out[f"q_Tw{int(t)}"] = q
        out[f"h_Tw{int(t)}"] = h
        summary[f"Tw{int(t)}"] = dict(
            yplus_max=float(d["yPlus"].max()), yplus_mean=float(d["yPlus"].mean()),
            h_mean_SS=float(h[d["side"] == "SS"].mean()), h_mean_PS=float(h[d["side"] == "PS"].mean()),
            q_total_W_per_m=float(np.trapezoid(q, d["s"])))      # rows are ordered by s
    summary["max_abs_heat_flux_adiabatic_run"] = float(q_adiabatic)

    # stagnation point against Froessling (laminar cylinder stagnation line)
    t_ref = wall_T[0]
    h_ref = out[f"h_Tw{int(t_ref)}"]
    p_in, T_in, U_in = _inlet_state(mesh_ad)
    D = leading_edge_diameter(prof_raw)
    rho_in = p_in / (R * T_in)
    T_film = 0.5 * (T0 + t_ref)
    mu, k_gas = sutherland(T_film), sutherland(T_film) * G * R / (G - 1) / PR
    Re_D = rho_in * U_in * D / sutherland(T_in)
    h_froessling = 1.14 * Re_D ** 0.5 * PR ** 0.4 * k_gas / D
    # stagnation point: highest wall pressure (not the highest T_aw: with the viscous work T_aw can
    # slightly exceed T0 in the trailing-edge base region)
    i_stag = int(np.argmax(out["p"]))
    h_stag = float(h_ref[max(i_stag - 2, 0):i_stag + 3].mean())
    summary["stagnation"] = dict(x=float(out["x"][i_stag]), y=float(out["y"][i_stag]), D_le=float(D),
                                 Re_D=float(Re_D), h_cfd=h_stag, h_froessling=float(h_froessling),
                                 ratio=h_stag / float(h_froessling), mu_film=float(mu))
    # recovery factor on the rear pressure side, where the boundary layer is turbulent
    T_static = T0 / (1 + 0.5 * (G - 1) * out["Mis"] ** 2)
    ps_rear = (out["is_suction"] == 0) & (out["Mis"] > 0.5)
    r = (T_aw[ps_rear] - T_static[ps_rear]) / (T0 - T_static[ps_rear])
    summary["recovery_factor_PS_rear"] = dict(cfd=float(np.median(r)), turbulent=PR ** (1 / 3),
                                              laminar=PR ** 0.5)
    if len(wall_T) > 1:
        h1, h2 = out[f"h_Tw{int(wall_T[0])}"], out[f"h_Tw{int(wall_T[1])}"]
        summary["h_change_between_wall_temperatures"] = float(np.median(np.abs(h2 - h1) / np.abs(h1)))

    dest = RESULTS / "aerothermal" / name
    dest.mkdir(parents=True, exist_ok=True)
    cols = list(out)
    np.savetxt(dest / "htc.csv", np.column_stack([out[c] for c in cols]), delimiter=",",
               header=",".join(cols), comments="", fmt="%.8g")
    (dest / "summary.json").write_text(json.dumps(summary, indent=2))
    # integral quantities of the adiabatic run (mass flow, loss), needed to size the coolant flow
    (dest / "scalars.json").write_bytes((RUNS / "aerothermal" / f"{name}_adiabatic" / "results" / "scalars.json").read_bytes())
    plot(out, summary, wall_T, dest / "htc.png")
    return summary


def plot(out, summary, wall_T, png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s_mm = out["s"] * 1e3
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for t, ls in zip(wall_T, ("-", "--", ":")):
        ax[0].plot(s_mm, out[f"h_Tw{int(t)}"] / 1e3, ls, lw=1.6, label=f"isothermal run, T_w = {t:.0f} K")
    st = summary["stagnation"]
    ax[0].axhline(st["h_froessling"] / 1e3, c="k", lw=0.8, ls="-.", label="Froessling, stagnation line")
    ax[0].set_xlabel("surface distance from the leading edge s [mm]  (PS < 0 < SS)")
    ax[0].set_ylabel("heat transfer coefficient h [kW/(m² K)]")
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].grid(alpha=0.3)
    ax[1].plot(s_mm, out["T_aw"], c="C3", lw=1.6)
    ax[1].axhline(summary["T0"], c="k", lw=0.8, ls="--", label="inlet total temperature")
    ax[1].set_xlabel("s [mm]")
    ax[1].set_ylabel("adiabatic wall temperature T_aw [K]")
    ax[1].legend(frameon=False, fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.suptitle(f"{summary['name']}: P0 = {summary['P0'] / 1e5:.1f} bar, T0 = {summary['T0']:.0f} K")
    fig.tight_layout()
    fig.savefig(png, dpi=150)
    plt.close(fig)


def compare(names, labels, png):
    """Adiabatic wall temperature and recovery factor of several runs (e.g. with and without viscous work)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, label in zip(names, labels):
        d = RESULTS / "aerothermal" / name
        tab = np.genfromtxt(d / "htc.csv", delimiter=",", names=True)
        T0 = json.loads((d / "summary.json").read_text())["T0"]
        T = T0 / (1 + 0.5 * (G - 1) * tab["Mis"] ** 2)
        r = np.where(tab["Mis"] > 0.3, (tab["T_aw"] - T) / np.maximum(T0 - T, 1e-9), np.nan)
        ax[0].plot(tab["s"] * 1e3, tab["T_aw"], lw=1.5, label=label)
        ax[1].plot(tab["s"] * 1e3, r, lw=1.5, label=label)
    ax[1].axhline(PR ** (1 / 3), c="k", ls="--", lw=0.8, label="turbulent theory, Pr$^{1/3}$")
    ax[1].axhline(PR ** 0.5, c="k", ls=":", lw=0.8, label="laminar theory, Pr$^{1/2}$")
    ax[0].set_ylabel("adiabatic wall temperature [K]")
    ax[1].set_ylabel("recovery factor r = (T_aw - T) / (T0 - T)")
    ax[1].set_ylim(0, 1.1)
    for a in ax:
        a.set_xlabel("s [mm]  (PS < 0 < SS)")
        a.grid(alpha=0.3)
        a.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(png, dpi=150)
    plt.close(fig)


def run(name, P0, T0, M2is, wall_T, mesh="coarse", iters=3000, workers=3, Tu=0.01, viscous_work=True):
    jobs = [(f"{name}_adiabatic", 0.0)] + [(f"{name}_Tw{int(t)}", t) for t in wall_T]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_run_one, cn, P0, T0, M2is, tw, mesh, iters, Tu, viscous_work) for cn, tw in jobs]
        for f in futures:
            print(*f.result(), flush=True)
    return analyse(name, P0, T0, wall_T)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Adiabatic wall temperature and HTC on the blade from CFD.")
    ap.add_argument("cmd", choices=["run", "analyse", "compare"])
    ap.add_argument("--name", default="engine")
    ap.add_argument("--P0", type=float, default=10e5)
    ap.add_argument("--T0", type=float, default=1600.0)
    ap.add_argument("--M2is", type=float, default=0.9)
    ap.add_argument("--Tw", type=float, nargs="+", default=[1100.0, 900.0])
    ap.add_argument("--Tu", type=float, default=0.01)
    ap.add_argument("--mesh", default="coarse", choices=["coarse", "fine"])
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--no-viscous-work", action="store_true",
                    help="solver energy equation as distributed (without the viscous work), for comparison")
    a = ap.parse_args()
    if a.cmd == "compare":
        compare(["engine_novw", "engine"], ["solver as distributed", "with the viscous work (viscousWork fvOption)"],
                RESULTS / "aerothermal" / "viscous_work.png")
        raise SystemExit
    if a.cmd == "run":
        res = run(a.name, a.P0, a.T0, a.M2is, a.Tw, a.mesh, a.iters, a.workers, a.Tu, not a.no_viscous_work)
    else:
        res = analyse(a.name, a.P0, a.T0, a.Tw)
    print(json.dumps(res, indent=2))
