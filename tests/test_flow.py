import numpy as np

from turboai.flow import T_ratio, isentropic_mach, p_out_from_M2is, p_ratio, reynolds2


def test_isentropic_round_trip():
    M = np.linspace(0.05, 1.5, 30)
    P0 = 1.4e5
    assert np.allclose(isentropic_mach(P0 * p_ratio(M), P0), M, rtol=1e-12)


def test_sonic_ratios():
    assert np.isclose(p_ratio(1.0), 0.528282, rtol=1e-5)
    assert np.isclose(T_ratio(1.0), 1 / 1.2)


def test_mur43_reynolds_number():
    # VKI MUR43: P0 = 1.435 bar, T0 = 420 K, M2is = 0.84 -> Re2 ~ 1e6
    p_out = p_out_from_M2is(1.435e5, 0.84)
    assert 0.6 < p_out / 1.435e5 < 0.65
    assert 0.8e6 < reynolds2(1.435e5, 420.0, 0.84) < 1.2e6
