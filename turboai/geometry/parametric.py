"""Six-parameter shape family built around the LS-89 profile.

The baseline blade is decomposed into a mean (camber) line and a half-thickness distribution.
Both sides are paired by normalised arc length s in [0, 1] from leading edge (LE) to trailing
edge (TE); this works for the LS-89 pressure side, which hooks back near the LE and is
therefore not a single-valued function of x.

Shape parameters (all applied in the chord frame, unit chord, LE at the origin):

==========  =================================================================================
``a1-a3``   camber-line perturbation  dC(s) = sum_i a_i B_i^4(s)  (Bernstein polynomials;
            the end points are fixed). a1 acts near the LE (inlet metal angle), a2 at
            mid-chord (loading position), a3 near the TE (exit metal angle).
``b1, b2``  thickness scaling  H(s) = H0(s) [1 + b1 B_1^3(s) + b2 B_2^3(s)]  (front / rear).
            The LE and TE radii are untouched because B_1^3 and B_2^3 vanish at both ends.
``dstagger``  rigid rotation of the blade about its LE [deg].
==========  =================================================================================

All parameters equal to zero reproduce the original blade. The chord and the pitch are kept
constant, so the solidity does not change.

Example::

    fam = Ls89Family("data/geometry/ls89_profile.dat")
    xy = fam.make({"a2": 0.01, "b1": -0.1})     # closed profile, metres, cascade frame
    fam.check(xy)                               # validity and throat / thickness
"""
from __future__ import annotations

import math
from math import comb

import numpy as np

from turboai.config import PITCH

PARAMS = {  # name: (lower bound, upper bound, meaning)
    "a1": (-0.03, 0.03, "camber Bernstein coefficient near the LE [chord]"),
    "a2": (-0.03, 0.03, "camber Bernstein coefficient at mid-chord [chord]"),
    "a3": (-0.03, 0.03, "camber Bernstein coefficient near the TE [chord]"),
    "b1": (-0.25, 0.25, "thickness factor, front part"),
    "b2": (-0.25, 0.25, "thickness factor, rear part"),
    "dstagger": (-2.0, 2.0, "stagger rotation about the LE [deg]"),
}


END_TAPER = 0.02   # width (in s) over which a local deviation fades out at the LE and TE


def bernstein(i, n, x):
    return comb(n, i) * x ** i * (1 - x) ** (n - i)


def end_taper(s, width=END_TAPER):
    """Weight that is 1 along a side and falls to 0, with zero slope, at the LE (s=0) and TE (s=1).

    The two sides of the blade share their LE and TE points. A deviation applied to one side only
    must therefore vanish there, and vanish smoothly, or it opens a step (or a kink) in the outline.
    A Gaussian bump centred at s0 = 0.06 with width 0.05 still has 24 % of its amplitude at s = 0:
    without this weight it left a 0.09 mm step at the leading edge, on which the boundary-layer mesh
    folded. With width = 0.02 the weight is above 0.98 for 0.04 < s < 0.96, so bumps away from the
    ends are unchanged (by less than 1 micrometre for every case of the data sets).
    """
    if width <= 0:
        return np.ones_like(s)
    return (1 - np.exp(-(s / width) ** 2)) * (1 - np.exp(-((1 - s) / width) ** 2))


class Ls89Family:
    def __init__(self, profile_dat, pitch=PITCH, n=400):
        from turboai.mesh.cascade_mesh import resample_profile
        P = resample_profile(np.loadtxt(profile_dat), n=2000)
        self.pitch = pitch
        i_le = int(P[:, 0].argmin())
        i_te = int(np.linalg.norm(P - P[i_le], axis=1).argmax())
        self.le, self.te = P[i_le].copy(), P[i_te].copy()
        chord_vec = self.te - self.le
        self.chord = float(np.linalg.norm(chord_vec))
        self.angle = math.atan2(chord_vec[1], chord_vec[0])

        Q = self._to_chord(P)
        m = len(Q)
        side_a = Q[[(i_le + k) % m for k in range((i_te - i_le) % m + 1)]]
        side_b = Q[[(i_le - k) % m for k in range((i_le - i_te) % m + 1)]]
        upper, lower = (side_a, side_b) if side_a[:, 1].mean() > side_b[:, 1].mean() else (side_b, side_a)

        # cosine spacing in s clusters the stations at the LE and TE
        self.s = 0.5 * (1 - np.cos(np.linspace(0, math.pi, n)))
        self.upper0 = _resample_by_arc_length(upper, self.s)
        self.lower0 = _resample_by_arc_length(lower, self.s)
        self.camber0 = 0.5 * (self.upper0 + self.lower0)
        self.half_thickness0 = 0.5 * (self.upper0 - self.lower0)   # vector, not just a length

    # coordinate frames ----------------------------------------------------------------------
    def _to_chord(self, P):
        c, s = math.cos(-self.angle), math.sin(-self.angle)
        d = (P - self.le) / self.chord
        return np.c_[c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]]

    def _to_cascade(self, Q, dstagger_deg=0.0):
        a = self.angle + math.radians(dstagger_deg)
        c, s = math.cos(a), math.sin(a)
        return self.le + self.chord * np.c_[c * Q[:, 0] - s * Q[:, 1], s * Q[:, 0] + c * Q[:, 1]]

    # construction ---------------------------------------------------------------------------
    def make(self, p: dict | None = None, bumps: list | None = None) -> np.ndarray:
        """Build a blade. Returns an open loop LE -> upper side -> TE -> lower side (metres).

        ``bumps`` adds local deformations that lie *outside* the family: a list of
        dict(side='upper'|'lower', s0, w, amp) giving a Gaussian bump amp * exp(-((s - s0)/w)^2)
        (chord units) on one side only, faded out at the LE and TE by :func:`end_taper`. These
        shapes cannot be reproduced by the six parameters and are used to test whether a model
        really reads the geometry.
        """
        p = {k: 0.0 for k in PARAMS} | (p or {})
        s = self.s
        dcamber = sum(p[f"a{i}"] * bernstein(i, 4, s) for i in (1, 2, 3))
        camber = self.camber0 + np.c_[np.zeros_like(s), dcamber]
        scale = 1 + p["b1"] * bernstein(1, 3, s) + p["b2"] * bernstein(2, 3, s)
        upper = camber + self.half_thickness0 * scale[:, None]
        lower = camber - self.half_thickness0 * scale[:, None]
        for b in bumps or []:
            g = b["amp"] * np.exp(-((s - b["s0"]) / b["w"]) ** 2) * end_taper(s)
            if b["side"] == "upper":
                upper = upper + np.c_[np.zeros_like(s), g]
            else:
                lower = lower - np.c_[np.zeros_like(s), g]
        loop = np.vstack([upper, lower[::-1][1:-1]])
        return self._to_cascade(loop, p["dstagger"])

    def check(self, xy: np.ndarray) -> dict:
        """Geometric validity and key dimensions of a blade produced by :meth:`make`.

        A blade is valid if its outline does not self-intersect, its minimum thickness (away from
        the LE/TE) stays above 0.1 mm and it does not overlap the neighbouring blade. The throat is
        estimated as the minimum distance from the rear part of this blade to the next blade.
        """
        from matplotlib.path import Path as MPath
        no_crossing = _no_self_intersection(xy)
        half = len(self.s)
        Q = self._to_chord(xy)
        upper = Q[:half]
        lower = np.vstack([Q[:1], Q[half:][::-1], Q[half - 1:half]])
        mid = (self.s > 0.05) & (self.s < 0.95)
        t_min = float(np.linalg.norm(upper[mid] - lower[mid], axis=1).min()) * self.chord
        neighbour = xy + [0, self.pitch]
        rear = xy[np.linalg.norm(xy - self.le, axis=1) > 0.6 * self.chord]
        throat = float(np.linalg.norm(rear[:, None, :] - neighbour[None, :, :], axis=2).min())
        overlap = MPath(neighbour).contains_points(xy).any()
        return {"valid": bool(no_crossing and t_min > 1e-4 and not overlap),
                "throat_mm": throat * 1e3, "min_thickness_mm": t_min * 1e3,
                "axial_chord_mm": float(np.ptp(xy[:, 0]) * 1e3)}

    def sample(self, n, seed=0):
        """n parameter sets from a scrambled Sobol sequence over the bounds in PARAMS."""
        from scipy.stats import qmc
        lo = np.array([v[0] for v in PARAMS.values()])
        hi = np.array([v[1] for v in PARAMS.values()])
        U = qmc.scale(qmc.Sobol(len(PARAMS), scramble=True, seed=seed).random(n), lo, hi)
        return [dict(zip(PARAMS, u)) for u in U]

    def fit(self, xy, robust_scale=2e-4):
        """Family member closest to an arbitrary outline, for example a measured (scanned) blade.

        Minimises the distance from every point of ``xy`` to the outline of the candidate family member.
        A local deviation must not drag the whole fit towards it, so the loss is robust: a soft-L1 fit
        first, then a Cauchy fit in which residuals much larger than ``robust_scale`` chords (0.014 mm)
        have almost no weight. On the out-of-family blades (bumps of 0.3-0.7 mm) the fitted nominal
        outline is within 0.013 mm of the true one on average (0.05 mm at worst). The candidate outline
        is densified ten times, so the point-to-outline distance is accurate to about 0.01 mm.
        Returns (params, rms distance in m).
        """
        from scipy.optimize import least_squares
        from scipy.spatial import cKDTree
        names = list(PARAMS)
        half_range = np.array([PARAMS[k][1] for k in names])

        def distances(z):
            cand = self.make(dict(zip(names, z * half_range)))
            loop = np.vstack([cand, cand[:1]])
            t = np.linspace(0, 1, 10, endpoint=False)
            dense = (loop[:-1, None, :] * (1 - t[None, :, None]) + loop[1:, None, :] * t[None, :, None]).reshape(-1, 2)
            return cKDTree(dense).query(xy)[0] / self.chord

        z = np.zeros(len(names))
        for loss, scale in (("soft_l1", 5 * robust_scale), ("cauchy", robust_scale)):
            z = least_squares(distances, z, loss=loss, f_scale=scale, bounds=(-1.5, 1.5), diff_step=1e-3).x
        params = dict(zip(names, (z * half_range).tolist()))
        return params, float(np.sqrt(np.mean(distances(z) ** 2)) * self.chord)


def _resample_by_arc_length(seg, s):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))]
    d /= d[-1]
    return np.c_[np.interp(s, d, seg[:, 0]), np.interp(s, d, seg[:, 1])]


def _cross(u, v):
    u, v = np.atleast_2d(u), np.atleast_2d(v)
    return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]


def _no_self_intersection(xy, stride=3):
    """Brute-force segment intersection test on a decimated outline (fast enough for ~800 points)."""
    P = xy[::stride]
    m = len(P)
    A, B = P, np.roll(P, -1, axis=0)
    for i in range(m):
        a, b = A[i], B[i]
        j = np.arange(i + 2, m - (1 if i == 0 else 0))   # skip the segment and its neighbours
        if len(j) == 0:
            continue
        c, d = A[j], B[j]
        o1, o2 = np.sign(_cross(b - a, c - a)), np.sign(_cross(b - a, d - a))
        o3, o4 = np.sign(_cross(d - c, a - c)), np.sign(_cross(d - c, b - c))
        if np.any((o1 * o2 < 0) & (o3 * o4 < 0)):
            return False
    return True


def plot_family(profile_dat, out_png, n=32, seed=1):
    """Figure: baseline reconstruction and a Sobol sample of the family."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fam = Ls89Family(profile_dat)
    base = fam.make()
    raw = np.loadtxt(profile_dat)
    fig, axs = plt.subplots(1, 2, figsize=(12, 6.6))
    axs[0].plot(*raw.T * 1e3, "k.", ms=2, label="LS-89 original points")
    axs[0].plot(*base.T * 1e3, "C0-", lw=1, label="Reconstruction (all parameters = 0)")
    axs[0].set_title("Camber + thickness decomposition")
    axs[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    n_valid = 0
    for p in fam.sample(n, seed=seed):
        xy = fam.make(p)
        ok = fam.check(xy)["valid"]
        n_valid += ok
        loop = np.vstack([xy, xy[:1]]) * 1e3
        axs[1].plot(*loop.T, lw=0.7, alpha=0.8, c="C0" if ok else "C3")
    axs[1].plot(*np.vstack([base, base[:1]]).T * 1e3, "k-", lw=2)
    axs[1].set_title(f"{n} Sobol samples of the 6-parameter family ({n_valid} valid)")
    for ax in axs:
        ax.set_aspect("equal")
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    return fam.check(base)


if __name__ == "__main__":
    from turboai.config import PROFILE, RESULTS
    print("baseline:", plot_family(PROFILE, RESULTS / "geometry_family.png"))
