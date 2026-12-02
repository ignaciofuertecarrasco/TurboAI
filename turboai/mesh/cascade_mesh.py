"""Periodic 2D cascade mesh generation with gmsh.

The computational domain is one blade passage:

* inlet at x = x_in and outlet at x = x_out (straight lines),
* lower and upper periodic boundaries that follow the mid-passage line (the camber line shifted
  by half a pitch), so that the blade sits in the middle of the channel,
* the blade itself, wrapped in a structured layer of quadrilaterals (the boundary layer).

The upper periodic curve is declared an exact translation of the lower one by one pitch, which
makes the two boundary meshes node-to-node identical. OpenFOAM can then couple them with a
conformal ``cyclic`` patch. The 2D surface mesh is extruded one cell in z because OpenFOAM is
always three-dimensional (the front and back faces become ``empty``).

Usage::

    python -m turboai.mesh.cascade_mesh data/geometry/ls89_profile.dat mesh.msh --preset coarse
"""
from __future__ import annotations

import argparse
from pathlib import Path

import gmsh
import numpy as np

from turboai.config import PITCH, SPAN_2D

# Mesh presets. 'fine' (~106k cells) is used for the validation and the mesh study; 'coarse'
# (~41k cells) for the data sets. Lengths in metres; y1 is the first-cell height at the wall.
PRESETS = {
    "fine": {},
    "coarse": dict(y1=3e-6, growth=1.22, bl_thick=1.0e-3, h_wall=4.5e-4, h_le=1.3e-4, h_te=7e-5,
                   h_far=2.6e-3, h_wake=9e-4),
    # every size of "fine" divided by about 1.6 (the coarse-to-fine ratio), for the grid convergence study
    "xfine": dict(y1=1.3e-6, growth=1.10, bl_thick=1.2e-3, h_wall=1.55e-4, h_le=5e-5, h_te=2.5e-5,
                  h_far=9.4e-4, h_wake=3.1e-4),
}


# geometry helpers ---------------------------------------------------------------------------
def resample_profile(pts, n=600, cluster=6.0):
    """Fit a periodic cubic spline through the raw profile and resample it with n points.

    Points are distributed by arc length with extra density where the curvature is high
    (leading and trailing edges): the local weight is 1 + cluster * sqrt(kappa / kappa_max).
    """
    from scipy.interpolate import splev, splprep
    P = np.vstack([pts, pts[:1]])
    tck, _ = splprep([P[:, 0], P[:, 1]], s=0, per=True)
    u = np.linspace(0, 1, 20001)[:-1]
    dx, dy = splev(u, tck, der=1)
    ddx, ddy = splev(u, tck, der=2)
    kappa = np.abs(dx * ddy - dy * ddx) / (dx ** 2 + dy ** 2) ** 1.5
    w = np.hypot(dx, dy) * (1 + cluster * np.sqrt(kappa / kappa.max()))
    cw = np.r_[0, np.cumsum(w[:-1])]
    cw /= cw[-1] + w[-1] / cw.size
    ui = np.interp(np.linspace(0, 1, n, endpoint=False), cw, u)
    x, y = splev(ui, tck)
    return np.c_[x, y]


def split_profile(pts):
    """Split a closed profile into its two sides, both ordered from LE to TE.

    The LE is the point with minimum x; the TE is the point farthest from the LE (this is more
    robust than max x for a staggered blade with a round trailing edge).
    """
    n = len(pts)
    i_le = int(pts[:, 0].argmin())
    i_te = int(np.linalg.norm(pts - pts[i_le], axis=1).argmax())
    side_a = pts[[(i_le + k) % n for k in range(((i_te - i_le) % n) + 1)]]
    side_b = pts[[(i_le - k) % n for k in range(((i_le - i_te) % n) + 1)]]
    return side_a, side_b, i_le, i_te


def camber_line(a, b, n=80):
    """Approximate camber line: midpoints of the two sides evaluated at the same x."""
    xs = np.linspace(max(a[0, 0], b[0, 0]), min(a[-1, 0], b[-1, 0]), n)
    ya = np.interp(xs, *_increasing_in_x(a))
    yb = np.interp(xs, *_increasing_in_x(b))
    return np.c_[xs, 0.5 * (ya + yb)]


def _increasing_in_x(s):
    keep = np.r_[True, np.diff(s[:, 0]) > 0]
    return s[keep, 0], s[keep, 1]


def periodic_line(pts, pitch, x_in, x_out, n_cam=7):
    """Control points of the B-spline used as the periodic boundary.

    Inside the passage the line follows the camber line shifted by half a pitch. Upstream it is
    a straight axial segment (the LS-89 inlet flow is axial) and downstream it is also axial, as
    in the reference VKI mesh; the wake simply crosses the periodic boundary, which a cyclic
    patch handles without trouble.
    """
    a, b, *_ = split_profile(pts)
    cam = camber_line(a, b, n=200)
    x0, x1 = cam[0, 0], cam[-1, 0]
    cax = x1 - x0
    xs = np.linspace(x0 + 0.15 * cax, x1 - 0.02 * cax, n_cam)
    mid = np.c_[xs, np.interp(xs, cam[:, 0], cam[:, 1]) + 0.5 * pitch]
    y_in, y_out = mid[0, 1], mid[-1, 1]
    upstream = np.array([[x_in, y_in], [0.5 * (x_in + x0), y_in], [x0 - 0.1 * cax, y_in]])
    downstream = np.array([[x1 + 0.15 * cax, y_out], [0.5 * (x1 + x_out), y_out], [x_out, y_out]])
    return np.vstack([upstream, mid, downstream])


# mesh ---------------------------------------------------------------------------------------
def _threshold(field, size_min, size_max, dist_min, dist_max):
    """gmsh Threshold field: size_min below dist_min, size_max beyond dist_max, linear between."""
    f = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(f, "InField", field)
    gmsh.model.mesh.field.setNumber(f, "SizeMin", size_min)
    gmsh.model.mesh.field.setNumber(f, "SizeMax", size_max)
    gmsh.model.mesh.field.setNumber(f, "DistMin", dist_min)
    gmsh.model.mesh.field.setNumber(f, "DistMax", dist_max)
    return f


BL_FALLBACK = (1.0, 0.7, 0.5)   # boundary-layer block thickness factors tried in turn


def build(profile, out, return_info=False, bl_factors=BL_FALLBACK, **kw):
    """Mesh one cascade passage and write a gmsh 2.2 .msh file. Returns the number of cells.

    Strongly curved local features (for example a dent right at the leading edge) can make the
    structured boundary-layer block collide with itself, and gmsh then fails to recover the wall
    edges. In that case the mesh is rebuilt with a thinner block (factors in BL_FALLBACK); the
    first-cell height and growth ratio, which set the near-wall resolution, are unchanged. With
    ``return_info=True`` the function returns (n_cells, {"bl_factor": f}) so callers can record it.
    ``bl_factors`` sets the sequence of factors tried (a single factor disables the fallback).

    Keyword arguments are those of ``_build_once`` (geometry, first-cell height, sizes).
    """
    bl_thick = kw.pop("bl_thick", 1.2e-3)
    for k, factor in enumerate(bl_factors):
        try:
            n = _build_once(profile, out, bl_thick=bl_thick * factor, **kw)
            return (n, {"bl_factor": factor}) if return_info else n
        except Exception:  # noqa: BLE001  - gmsh raises a bare Exception
            if gmsh.isInitialized():
                gmsh.finalize()
            if k == len(bl_factors) - 1:
                raise
            print(f"meshing failed, retrying with the boundary-layer block scaled by {bl_factors[k + 1]:.1f}")


def _build_once(profile, out, pitch=PITCH, x_in=-0.055, x_out=0.11, y1=2e-6, growth=1.15, bl_thick=1.2e-3,
                h_wall=2.5e-4, h_le=8e-5, h_te=4e-5, h_far=1.5e-3, h_wake=5e-4, dz=SPAN_2D,
                exit_angle_deg=74.0, gui=False):
    """Build the mesh once.

    profile    path to an (N, 2) text file or an (N, 2) array, closed blade outline [m]
    y1         first-cell height at the wall (2-3 micrometres gives y+ ~ 1 at these conditions)
    growth     geometric growth ratio of the boundary-layer cells
    bl_thick   total thickness of the structured boundary-layer block
    h_*        target cell sizes: wall, LE, TE, far field and wake
    """
    raw = profile if isinstance(profile, np.ndarray) else np.loadtxt(profile)
    pts = resample_profile(raw)
    a, b, _, _ = split_profile(pts)
    per = periodic_line(pts, pitch, x_in, x_out)
    # place the periodic lines so that the blade lies between (per - pitch) and per
    if np.interp(pts[:, 0].mean(), per[:, 0], per[:, 1]) < pts[:, 1].mean():
        per[:, 1] += pitch

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1)
    gmsh.model.add("cascade")
    geo = gmsh.model.geo

    def add_points(arr, h):
        return [geo.addPoint(x, y, 0, h) for x, y in arr]

    # blade: two splines from LE to TE that share their end points
    p_le = geo.addPoint(*a[0], 0, h_le)
    p_te = geo.addPoint(*a[-1], 0, h_te)
    c_a = geo.addSpline([p_le] + add_points(a[1:-1], h_wall) + [p_te])
    c_b = geo.addSpline([p_le] + add_points(b[1:-1], h_wall) + [p_te])
    blade_loop = geo.addCurveLoop([c_a, -c_b])

    # outer boundary: lower periodic, outlet, upper periodic, inlet
    up_pts = add_points(per, h_far)
    lo_pts = add_points(per - [0, pitch], h_far)
    c_up, c_lo = geo.addBSpline(up_pts), geo.addBSpline(lo_pts)
    c_in = geo.addLine(lo_pts[0], up_pts[0])
    c_out = geo.addLine(lo_pts[-1], up_pts[-1])
    outer = geo.addCurveLoop([c_lo, c_out, -c_up, -c_in])
    surf = geo.addPlaneSurface([outer, blade_loop])
    geo.synchronize()

    # periodicity: the upper curve is the lower one translated by +pitch in y (4x4 affine matrix)
    T = [1, 0, 0, 0, 0, 1, 0, pitch, 0, 0, 1, 0, 0, 0, 0, 1]
    gmsh.model.mesh.setPeriodic(1, [c_up], [c_lo], T)

    # structured boundary layer around the blade
    fld = gmsh.model.mesh.field
    f_bl = fld.add("BoundaryLayer")
    fld.setNumbers(f_bl, "CurvesList", [c_a, c_b])
    fld.setNumber(f_bl, "Size", y1)
    fld.setNumber(f_bl, "Ratio", growth)
    fld.setNumber(f_bl, "Thickness", bl_thick)
    fld.setNumber(f_bl, "Quads", 1)
    fld.setAsBoundaryLayer(f_bl)

    # size grading away from the wall
    f_wall = fld.add("Distance")
    fld.setNumbers(f_wall, "CurvesList", [c_a, c_b])
    fld.setNumber(f_wall, "Sampling", 400)
    f_t_wall = _threshold(f_wall, h_wall, h_far, bl_thick, 0.025)

    # wake refinement along the exit flow direction
    te = a[-1]
    d = np.array([np.cos(np.radians(exit_angle_deg)), np.sin(np.radians(exit_angle_deg))])
    wake_pts = [geo.addPoint(*(te + s * d), 0) for s in np.linspace(0, 0.06, 40)]
    geo.synchronize()
    f_wake = fld.add("Distance")
    fld.setNumbers(f_wake, "PointsList", wake_pts)
    f_t_wake = _threshold(f_wake, h_wake, h_far, 0.002, 0.012)

    # extra refinement at the LE and TE, where the curvature and the pressure gradients peak
    f_edges = fld.add("Distance")
    fld.setNumbers(f_edges, "PointsList", [p_le, p_te])
    f_t_edges = _threshold(f_edges, h_te, h_far, 6e-4, 0.012)

    f_min = fld.add("Min")
    fld.setNumbers(f_min, "FieldsList", [f_t_wall, f_t_wake, f_t_edges])
    fld.setAsBackgroundMesh(f_min)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 1)
    gmsh.option.setNumber("Mesh.Algorithm", 6)               # Frontal-Delaunay
    gmsh.option.setNumber("Mesh.RecombineAll", 1)            # triangles -> quadrilaterals
    gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)  # Blossom
    gmsh.option.setNumber("Mesh.Smoothing", 5)

    # one cell in z
    ext = geo.extrude([(2, surf)], 0, 0, dz, numElements=[1], recombine=True)
    geo.synchronize()
    top, vol, lateral = ext[0], ext[1], ext[2:]
    # lateral surfaces come in curve-loop order: outer loop first, then the blade loop.
    # The *_raw patches become cyclic later (turboai.cfd.case, createPatch).
    names = ["periodic_lower_raw", "outlet", "periodic_upper_raw", "inlet", "blade", "blade"]
    groups = {}
    for (_, tag), name in zip(lateral, names):
        groups.setdefault(name, []).append(tag)
    for name, tags in groups.items():
        gmsh.model.addPhysicalGroup(2, tags, name=name)
    gmsh.model.addPhysicalGroup(2, [surf, top[1]], name="frontAndBack")
    gmsh.model.addPhysicalGroup(3, [vol[1]], name="fluid")

    gmsh.model.mesh.generate(3)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)        # format read by gmshToFoam
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    gmsh.write(str(out))
    n_cells = sum(len(t) for t in gmsh.model.mesh.getElements(3)[1])
    print(f"cells={n_cells}  -> {out}")
    if gui:
        gmsh.fltk.run()
    gmsh.finalize()
    return n_cells


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate a periodic cascade mesh with gmsh.")
    ap.add_argument("profile", help="blade profile, two columns x y [m]")
    ap.add_argument("out", help="output .msh file")
    ap.add_argument("--preset", choices=list(PRESETS), default="fine")
    ap.add_argument("--pitch", type=float, default=PITCH)
    ap.add_argument("--gui", action="store_true", help="open the gmsh GUI after meshing")
    a = ap.parse_args()
    build(a.profile, a.out, pitch=a.pitch, gui=a.gui, **PRESETS[a.preset])
