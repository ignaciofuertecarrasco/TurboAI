"""Discretisation error of the validation runs: grid convergence index on three meshes.

Procedure of Celik et al. (2008), "Procedure for estimation and reporting of uncertainty due to
discretization in CFD applications", J. Fluids Eng. 130, 078001 (the ASME JFE editorial policy):

* representative cell size h = (A / N)^(1/2) in 2D (A the domain area, N the number of cells);
* refinement ratios r21 = h2 / h1 and r32 = h3 / h2 (1 = finest);
* apparent order p from the three solutions, solved by fixed-point iteration when r21 != r32;
* extrapolated value phi_ext = (r21^p phi1 - phi2) / (r21^p - 1);
* fine-grid convergence index GCI = 1.25 |(phi1 - phi2) / phi1| / (r21^p - 1).

Oscillatory convergence (the two differences of opposite sign) is reported as such; the GCI then uses
p = 2, the formal order of the scheme, and a factor of safety of 3, as recommended for that case.

    python -m turboai.cfd.gci          # needs results/validation/<point>_{coarse,fine,xfine}_scalars.json
"""
from __future__ import annotations

import json
import math

from turboai.config import RESULTS

CELLS = {"coarse": 40_947, "fine": 105_526, "xfine": 249_354}
QUANTITIES = {"zeta": ("loss coefficient", 100.0, "%"), "alpha2_deg": ("exit flow angle", 1.0, "deg"),
              "mdot_per_m": ("mass flow", 1.0, "kg/(s m)")}


def apparent_order(e21, e32, r21, r32, iters=100):
    """Apparent order of convergence p (Celik et al. 2008, eqs. 3a-3c)."""
    s = math.copysign(1.0, e32 / e21)
    p = 2.0
    for _ in range(iters):
        q = math.log((r21 ** p - s) / (r32 ** p - s))
        p_new = abs(math.log(abs(e32 / e21)) + q) / math.log(r21)
        if abs(p_new - p) < 1e-10:
            break
        p = p_new
    return p


def gci(phi1, phi2, phi3, n1, n2, n3):
    """Three solutions phi1 (finest) .. phi3 (coarsest) on n1 > n2 > n3 cells. Returns a dict."""
    r21, r32 = math.sqrt(n1 / n2), math.sqrt(n2 / n3)
    e21, e32 = phi2 - phi1, phi3 - phi2
    out = dict(phi=[phi1, phi2, phi3], r21=r21, r32=r32)
    if e21 == 0 or e32 == 0:
        return {**out, "convergence": "converged", "p": float("nan"), "phi_ext": phi1, "gci_fine": 0.0}
    monotonic = e32 / e21 > 0
    if monotonic:
        p, fs = apparent_order(e21, e32, r21, r32), 1.25
    else:
        p, fs = 2.0, 3.0
    phi_ext = (r21 ** p * phi1 - phi2) / (r21 ** p - 1)
    ea = abs((phi1 - phi2) / phi1)
    return {**out, "convergence": "monotonic" if monotonic else "oscillatory", "p": p, "phi_ext": phi_ext,
            "rel_error_fine": ea, "gci_fine": fs * ea / (r21 ** p - 1)}


def main():
    val = RESULTS / "validation"
    out = {}
    for point in ("MUR43", "MUR47"):
        s = {m: json.loads((val / f"{point}_{m}_scalars.json").read_text()) for m in ("xfine", "fine", "coarse")}
        out[point] = {}
        for q, (name, scale, unit) in QUANTITIES.items():
            g = gci(*(s[m][q] for m in ("xfine", "fine", "coarse")), *(CELLS[m] for m in ("xfine", "fine", "coarse")))
            out[point][q] = g
            print(f"{point} {name:16s} {' / '.join(f'{v * scale:.4f}' for v in g['phi'])} {unit}  "
                  f"{g['convergence']:11s} p = {g['p']:.2f}  extrapolated {g['phi_ext'] * scale:.4f}  "
                  f"GCI {100 * g.get('gci_fine', 0):.2f} %")
    (val / "gci.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
