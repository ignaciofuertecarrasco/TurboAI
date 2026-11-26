"""Solution verification of the CFD: discretisation error and iterative error.

Validation (CFD versus experiment) asks whether the equations are the right ones. Verification asks
whether they are solved accurately enough. Two numerical errors are quantified here:

* **discretisation error**, from the coarse and fine validation meshes, with Richardson extrapolation
  and Roache's Grid Convergence Index (GCI). For a scheme of order p and two meshes with refinement
  ratio r, the fine-mesh value phi_1 and the coarse-mesh value phi_2 give

      phi_extrapolated = phi_1 + (phi_1 - phi_2) / (r^p - 1)
      GCI_fine         = F_s |phi_2 - phi_1| / (r^p - 1)        (F_s = 3 with two meshes)

  For a 2D mesh r = (N_fine / N_coarse)^(1/2). The meshes here are not a systematic refinement of one
  another (unstructured, with a slightly different boundary layer), so the GCI is an indication of
  the size of the error, not a rigorous bound;
* **iterative error**, from cases continued far beyond the stopping criterion
  (turboai.cfd.iterative_error); here only the figure of one case is drawn;
* **remeshing noise**: the scatter of the results of one blade over slightly different meshes
  (data set ``mesh_noise``), which a surrogate trained on blades that each have their own mesh sees
  as noise;
* **mesh dependence of the defect effects**: the changes caused by selected defects on the coarse and
  on the fine mesh (data set ``defect_fine``).

Usage::

    python -m turboai.post.verification          # writes results/verification/gci.json and the figure
"""
from __future__ import annotations

import json
import re

import numpy as np

from turboai.config import RESULTS, RUNS

QUANTITIES = {"zeta": ("loss coefficient", 100.0, "pp"), "alpha2_deg": ("exit angle", 1.0, "deg"),
              "mdot_per_m": ("mass flow", 1.0, "kg/s/m")}
CELLS = {"coarse": 40947, "fine": 105526}      # from checkMesh of the validation meshes


def gci(p=2.0, safety=3.0):
    """GCI of the integral quantities at the two validation points (formal order p = 2)."""
    r = (CELLS["fine"] / CELLS["coarse"]) ** 0.5
    out = {"refinement_ratio": r, "order": p, "safety_factor": safety, "points": {}}
    for point in ("MUR43", "MUR47"):
        coarse = json.loads((RESULTS / "validation" / f"{point}_coarse_scalars.json").read_text())
        fine = json.loads((RESULTS / "validation" / f"{point}_fine_scalars.json").read_text())
        res = {}
        for q, (_, scale, unit) in QUANTITIES.items():
            phi1, phi2 = fine[q] * scale, coarse[q] * scale
            e = phi2 - phi1
            res[q] = {"fine": phi1, "coarse": phi2, "unit": unit,
                      "extrapolated": phi1 - e / (r ** p - 1),
                      "gci_abs": safety * abs(e) / (r ** p - 1),
                      "gci_rel": safety * abs(e) / (r ** p - 1) / abs(phi1)}
        out["points"][point] = res
    return out


def _history(case, name):
    """Concatenated history of a function object over all the restarts of a case."""
    rows = []
    for f in sorted((case / "postProcessing" / name).glob("*/*.dat"), key=lambda f: float(f.parent.name)):
        lines = f.read_text().splitlines()
        header = [h for h in lines if h.startswith("# Time")]
        cols = re.split(r"\s+", header[-1].lstrip("# ").strip()) if header else None
        data = [line.split() for line in lines if line and not line.startswith("#")]
        rows.append((cols, data))
    return rows


def convergence_figure(name="geo_v1", case_id="te0005", out=None):
    """Residuals and mass flow of one case: the original run and its continuation."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cont = RUNS / "checks" / "iterative" / name / case_id
    orig = RUNS / "datasets" / name / "cases" / case_id
    stop = json.loads((orig / "results" / "scalars.json").read_text())["iteration"]
    fig, (ax_r, ax_m) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for cols, data in _history(cont, "residuals"):
        if not data or cols is None:
            continue
        t = np.array([float(r[0]) for r in data])
        for field, colour in (("p", "C0"), ("Ux", "C1"), ("e", "C2")):
            key = f"{field}_initial"
            if key in cols:
                j = cols.index(key)
                vals = np.array([float(r[j]) if r[j] not in ("N/A",) else np.nan for r in data])
                ax_r.semilogy(t, vals, c=colour, lw=0.8, label=field if t[0] > 300 and t[0] < stop else None)
    ax_r.axhline(2e-5, c="k", ls="--", lw=1)
    ax_r.text(t.max() * 0.02 + 10, 2.6e-5, "stopping criterion 2e-5", fontsize=9)
    ax_r.set_ylabel("initial residual")
    ax_r.legend(frameon=False, ncol=3)
    t_all, m_all = [], []
    for _, data in _history(cont, "flowRatesOut"):
        t_all += [float(r[0]) for r in data]
        m_all += [float(r[1]) for r in data]
    t_all, m_all = np.array(t_all), np.abs(np.array(m_all))
    keep = t_all > 300
    final = m_all[np.argmax(t_all)]
    ax_m.plot(t_all[keep], (m_all[keep] / final - 1) * 100, c="C3", lw=1.2)
    ax_m.set_ylim(-0.1, 0.25)
    ax_m.set_ylabel("outlet mass flow\nminus final value [%]")
    ax_m.set_xlabel("iteration")
    for ax in (ax_r, ax_m):
        ax.axvline(stop, c="0.4", ls=":", lw=1.2)
        ax.grid(alpha=0.3)
    ax_m.text(stop + 30, 0.18, f"data-set run stops\n(iteration {stop:.0f})", fontsize=9)
    fig.suptitle(f"Iterative convergence of a test case ({case_id}): residuals versus an integral quantity")
    fig.tight_layout()
    out = out or RESULTS / "report" / "iterative_convergence.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


def _scalars(name):
    d = RUNS / "datasets" / name / "cases"
    plan = json.loads((RUNS / "datasets" / name / "plan.json").read_text())
    out = {}
    for r in plan:
        f = d / r["id"] / "results" / "scalars.json"
        if f.exists():
            out[r["id"]] = {**json.loads(f.read_text()), "row": r}
    return out


def defect_mesh_check(coarse="defect_v1", fine="defect_fine"):
    """Loss, exit-angle and mass-flow changes of selected defects on the coarse and on the fine mesh."""
    c, f = _scalars(coarse), _scalars(fine)
    if "baseline" not in f or "baseline" not in c:
        return None
    rows = []
    for cid in f:
        if cid == "baseline" or cid not in c:
            continue
        rows.append({"id": cid,
                     "dzeta_coarse_pp": (c[cid]["zeta"] - c["baseline"]["zeta"]) * 100,
                     "dzeta_fine_pp": (f[cid]["zeta"] - f["baseline"]["zeta"]) * 100,
                     "dmdot_coarse_pct": (c[cid]["mdot_per_m"] / c["baseline"]["mdot_per_m"] - 1) * 100,
                     "dmdot_fine_pct": (f[cid]["mdot_per_m"] / f["baseline"]["mdot_per_m"] - 1) * 100,
                     "dalpha2_coarse_deg": c[cid]["alpha2_deg"] - c["baseline"]["alpha2_deg"],
                     "dalpha2_fine_deg": f[cid]["alpha2_deg"] - f["baseline"]["alpha2_deg"]})
    return {"baseline_zeta_coarse_pct": c["baseline"]["zeta"] * 100, "baseline_zeta_fine_pct": f["baseline"]["zeta"] * 100,
            "defects": rows}


def mesh_noise(name="mesh_noise"):
    """Scatter of the results of one blade over slightly different meshes (see phase2_campaign)."""
    sc = _scalars(name)
    if not sc:
        return None
    out = {}
    for tag, label in (("s", "usual_stopping"), ("c", "fully_converged")):
        group = [v for k, v in sc.items() if k.endswith(tag)]
        if len(group) < 2:
            continue
        z = np.array([g["zeta"] * 100 for g in group])
        m = np.array([g["mdot_per_m"] for g in group])
        a = np.array([g["alpha2_deg"] for g in group])
        out[label] = {"n": len(group), "zeta_mean_pct": float(z.mean()), "zeta_std_pp": float(z.std(ddof=1)),
                      "mdot_std_rel_pct": float(m.std(ddof=1) / m.mean() * 100), "alpha2_std_deg": float(a.std(ddof=1)),
                      "per_case": {k: [v["row"]["mesh_scale"], v["zeta"] * 100, v["mdot_per_m"], v["alpha2_deg"],
                                       v["iteration"]] for k, v in sc.items() if k.endswith(tag)}}
    return out


def main():
    res = gci()
    d = RESULTS / "verification"
    d.mkdir(parents=True, exist_ok=True)
    (d / "gci.json").write_text(json.dumps(res, indent=1))
    print(f"refinement ratio r = {res['refinement_ratio']:.3f}")
    for point, qs in res["points"].items():
        for q, v in qs.items():
            print(f"{point} {q:11s} coarse {v['coarse']:.4f} fine {v['fine']:.4f} extrapolated {v['extrapolated']:.4f}"
                  f"  GCI {v['gci_abs']:.4f} {v['unit']} ({v['gci_rel'] * 100:.2f} %)")
    if (RUNS / "checks" / "iterative").exists():
        convergence_figure()
    for key, fn in (("defect_mesh_check", defect_mesh_check), ("mesh_noise", mesh_noise)):
        res = fn()
        if res is not None:
            (d / f"{key}.json").write_text(json.dumps(res, indent=1))
            print(key, json.dumps({k: v for k, v in res.items() if k not in ("defects",)}, indent=1)[:1500])
            for r in res.get("defects", []):
                print(f"  {r['id']}: dzeta coarse {r['dzeta_coarse_pp']:+.3f} fine {r['dzeta_fine_pp']:+.3f} pp, "
                      f"dmdot coarse {r['dmdot_coarse_pct']:+.3f} fine {r['dmdot_fine_pct']:+.3f} %")


if __name__ == "__main__":
    main()
