import re

from turboai.cfd.case import TEMPLATES, CaseParams, _fill


def _render(p):
    tok = p.tokens()
    return {k: _fill(v, tok) for k, v in TEMPLATES.items()}


def test_templates_fully_substituted():
    for text in _render(CaseParams()).values():
        assert not re.search(r"@[A-Z0-9_]+@", text)


def test_adiabatic_wall_by_default():
    files = _render(CaseParams())
    assert "blade  { type zeroGradient; }" in files["0/T"]
    assert "viscousWork" not in files["system/fvOptions"]
    assert "turboaiFvOptions" not in files["system/controlDict"]


def test_isothermal_wall_and_viscous_work():
    files = _render(CaseParams(T0=1600.0, wall_T=1100.0, viscous_work=True))
    assert "type fixedValue; value uniform 1100;" in files["0/T"]
    assert "type viscousWork" in files["system/fvOptions"]
    assert "libs (turboaiFvOptions);" in files["system/controlDict"]
    # the start-up temperature clip must stay above the inlet total temperature
    assert "max             2400;" in files["system/fvOptions"]


def test_outlet_pressure_sets_the_exit_mach():
    p = CaseParams(P0=1.6e5, p_out=0.5 * 1.6e5)
    assert 1.0 < p.M2is < 1.1
