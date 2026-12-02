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


def test_transition_model_adds_its_two_fields(tmp_path):
    from turboai.cfd.case import TRANSITION_FIELDS, CaseParams, retheta_t
    t = CaseParams(transition=True).tokens()
    assert t["RAS_MODEL"] == "kOmegaSSTLM" and "ReThetat" in t["TR_SOL"]
    assert CaseParams().tokens()["TR_DIV"] == ""
    assert abs(retheta_t(0.01) - 584.3) < 0.1            # Langtry-Menter correlation at Tu = 1 %
    assert set(TRANSITION_FIELDS) == {"0/gammaInt", "0/ReThetat"}


def test_grid_convergence_index_recovers_a_known_order():
    from turboai.cfd.gci import gci
    n = [249_354, 105_526, 40_947]
    phi = [4.5 + 3e3 * (1 / x) ** (1.7 / 2) for x in n]   # exact solution 4.5, order 1.7
    g = gci(*phi, *n)
    assert g["convergence"] == "monotonic"
    assert abs(g["p"] - 1.7) < 1e-6 and abs(g["phi_ext"] - 4.5) < 1e-6
