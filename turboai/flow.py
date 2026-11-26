"""Compressible-flow relations used throughout the project (perfect gas, isentropic flow).

All functions accept scalars or NumPy arrays.
"""
from __future__ import annotations

import numpy as np

from turboai.config import CHORD, GAMMA, R_GAS


def p_ratio(M, g=GAMMA):
    """Static-to-total pressure ratio p/P0 of an isentropic flow at Mach number M."""
    return (1 + 0.5 * (g - 1) * np.asarray(M) ** 2) ** (-g / (g - 1))


def T_ratio(M, g=GAMMA):
    """Static-to-total temperature ratio T/T0 at Mach number M."""
    return 1.0 / (1 + 0.5 * (g - 1) * np.asarray(M) ** 2)


def isentropic_mach(p, P0, g=GAMMA):
    """Isentropic Mach number: the Mach number an isentropic expansion from P0 to p would reach.

    On a blade surface this is the standard way of presenting the loading, because it only needs
    the wall static pressure (what an experiment measures) and the inlet total pressure.
    """
    r = np.asarray(P0) / np.asarray(p)
    return np.sqrt(np.maximum(2 / (g - 1) * (r ** ((g - 1) / g) - 1), 0.0))


def p_out_from_M2is(P0, M2is, g=GAMMA):
    """Outlet static pressure that gives the requested exit isentropic Mach number."""
    return P0 * p_ratio(M2is, g)


def sutherland(T):
    """Dynamic viscosity of air [Pa s] (Sutherland's law, same constants as the CFD set-up)."""
    T = np.asarray(T)
    return 1.458e-6 * T ** 1.5 / (T + 110.4)


def reynolds2(P0, T0, M2is, chord=CHORD, g=GAMMA):
    """Exit Reynolds number based on the isentropic exit state and the true chord.

    This is how the LS-89 test conditions are quoted (Re2 ~ 1e6 for MUR43).
    """
    T2 = T0 * T_ratio(M2is, g)
    p2 = P0 * p_ratio(M2is, g)
    rho2 = p2 / (R_GAS * T2)
    V2 = M2is * np.sqrt(g * R_GAS * T2)
    return rho2 * V2 * chord / sutherland(T2)
