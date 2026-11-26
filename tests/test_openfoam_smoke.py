"""End-to-end smoke test: mesh, a short OpenFOAM run and the post-processing (about 2 minutes)."""
import pytest

pytestmark = pytest.mark.openfoam


def test_short_run(tmp_path):
    from turboai.cfd.case import CaseParams, build_case, run_case
    from turboai.config import PROFILE
    from turboai.mesh.cascade_mesh import PRESETS, build
    from turboai.post.post import postprocess
    msh = tmp_path / "mesh.msh"
    build(PROFILE, msh, **PRESETS["coarse"])
    case = build_case(tmp_path / "case", msh, CaseParams(n_iter=400, write_interval=400))
    run_case(case, nproc=1)
    scalars, wall = postprocess(case, PROFILE)
    assert 0.5 < scalars["M2is_actual"] < 1.0
    assert abs(scalars["mass_imbalance"]) < 0.05
    assert len(wall["Mis"]) > 500
