import numpy as np
import pytest

from turboai.config import AXIAL_CHORD, PITCH, PROFILE
from turboai.geometry.parametric import Ls89Family, end_taper


@pytest.fixture(scope="module")
def family():
    return Ls89Family(PROFILE)


def test_profile_dimensions():
    xy = np.loadtxt(PROFILE)
    assert np.isclose(np.ptp(xy[:, 0]), AXIAL_CHORD, rtol=2e-3)


def test_nominal_member_is_the_ls89(family):
    xy = family.make()
    chk = family.check(xy)
    assert chk["valid"]
    assert np.isclose(chk["axial_chord_mm"], AXIAL_CHORD * 1e3, rtol=5e-3)
    assert 14.0 < chk["throat_mm"] < 15.5            # published throat 14.93 mm


def test_end_taper_vanishes_smoothly():
    s = np.array([0.0, 1.0])
    assert np.allclose(end_taper(s), 0.0)
    mid = np.linspace(0.04, 0.96, 50)
    assert end_taper(mid).min() > 0.98


def test_bump_changes_only_one_side(family):
    base = family.make()
    bumped = family.make(bumps=[dict(side="upper", s0=0.5, w=0.05, amp=0.006)])
    n = len(family.s)
    assert np.abs(bumped[n:] - base[n:]).max() < 1e-12          # other side untouched
    assert 0.3e-3 < np.abs(bumped[:n] - base[:n]).max() < 0.5e-3   # 0.006 chord = 0.41 mm


def test_family_samples_are_valid(family):
    ok = [family.check(family.make(p))["valid"] for p in family.sample(16, seed=3)]
    assert sum(ok) >= 14
    assert PITCH > 0
