"""OpenFOAM case set-up and execution for a 2D compressible cascade.

Solver and models
-----------------
* ``rhoSimpleFoam``: steady, pressure-based, compressible solver (SIMPLE family). The
  ``consistent`` (SIMPLEC) and ``transonic`` options are enabled: with ``transonic`` the
  pressure equation includes the compressibility term, which is needed for exit Mach numbers
  close to and above one.
* Energy equation written for the sensible internal energy e (``hePsiThermo``), with kinetic
  energy (Ekp) terms. This is the formulation of OpenFOAM's transonic ``squareBend`` tutorial;
  it conserves total temperature in this case to better than 0.1 K.
* Turbulence: k-omega SST (Menter), with the wall resolved down to y+ ~ 1 (low-Re wall
  functions only switch on if y+ is larger).
* Gas: air as a perfect gas, constant cp, Sutherland viscosity.
* Viscous work: the energy equation of rhoSimpleFoam is written in total-energy form (it transports
  e + K + p/rho) without the work of the viscous stresses, div(tau & U). The pressure field and the
  loss hardly change, but the boundary layer loses its viscous heating and the adiabatic wall
  temperature comes out much lower than the recovery temperature. With ``viscous_work=True`` the term is added by the project's
  fvOption ``viscousWork`` (repository openfoam-viscous-work, built by scripts/build_openfoam_libs.sh).
  It is required for heat transfer (turboai.cfd.heat_transfer); the aerodynamic data sets were
  computed without it.

Boundary conditions
-------------------
* inlet: total pressure P0, total temperature T0 and the flow direction (which sets the
  incidence); turbulence from an intensity Tu and a mixing length.
* outlet: static pressure p_out (this sets the exit isentropic Mach number).
* blade: no-slip wall, adiabatic by default or isothermal at ``wall_T`` (aero-thermal runs, see
  turboai.cfd.heat_transfer).
* periodic boundaries: translational ``cyclic`` patches (one pitch apart).

Usage::

    p = CaseParams(P0=1.435e5, T0=420.0, p_out=0.63 * 1.435e5)
    build_case("~/turboai-runs/test", "mesh.msh", p)
    run_case("~/turboai-runs/test", nproc=4)

The OpenFOAM environment must be loaded (see scripts/ofenv.sh).
"""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from turboai.config import GAMMA, PITCH, R_GAS
from turboai.flow import isentropic_mach


@dataclass
class CaseParams:
    P0: float = 1.435e5          # inlet total pressure [Pa]
    T0: float = 420.0            # inlet total temperature [K]
    p_out: float = 0.63 * 1.435e5  # outlet static pressure [Pa]
    alpha_in_deg: float = 0.0    # inlet flow angle from the axial direction [deg] (LS-89 design: 0)
    Tu: float = 0.01             # inlet turbulence intensity [-]
    lmix: float = 1.0e-3         # inlet turbulent mixing length [m]
    pitch: float = PITCH         # cascade pitch [m]
    n_iter: int = 4000           # maximum number of SIMPLE iterations
    write_interval: int = 500
    relax: float = 0.7           # under-relaxation of U, e, k and omega
    res_tol: float = 2e-5        # convergence: initial residuals of p, U and e below this value
    nproc: int = 1
    wall_T: float = 0.0          # blade wall temperature [K]; 0 means an adiabatic wall
    viscous_work: bool = False   # add the viscous work div(tau & U) to the energy equation (see below)
    transition: bool = False     # Langtry-Menter gamma-Re_theta transition model (kOmegaSSTLM) instead of kOmegaSST

    @property
    def M2is(self) -> float:
        return float(isentropic_mach(self.p_out, self.P0))

    def tokens(self) -> dict:
        """Values substituted into the @TOKEN@ placeholders of the templates."""
        g = GAMMA
        T_out = self.T0 / (1 + 0.5 * (g - 1) * self.M2is ** 2)
        U_ref = 0.2 * math.sqrt(g * R_GAS * self.T0)          # typical inlet velocity (M ~ 0.2)
        k_in = 1.5 * (self.Tu * U_ref) ** 2
        omega_in = math.sqrt(k_in) / (0.09 ** 0.25 * self.lmix)
        a = math.radians(self.alpha_in_deg)
        return {
            "P0": f"{self.P0:.6g}", "T0": f"{self.T0:.6g}", "P_OUT": f"{self.p_out:.6g}",
            # initial field: halfway between inlet and outlet states
            "P_INIT": f"{0.5 * (self.P0 + self.p_out):.6g}", "T_INIT": f"{0.5 * (self.T0 + T_out):.6g}",
            "U_INIT": f"{0.5 * U_ref:.4g}", "DIR_X": f"{math.cos(a):.8f}", "DIR_Y": f"{math.sin(a):.8f}",
            "K_IN": f"{k_in:.6g}", "OMEGA_IN": f"{omega_in:.6g}", "TU": f"{self.Tu:.4g}", "LMIX": f"{self.lmix:.4g}",
            "N_ITER": str(self.n_iter), "WRITE_INT": str(self.write_interval), "RELAX": f"{self.relax:g}",
            "RES_TOL": f"{self.res_tol:g}", "NPROC": str(self.nproc), "PITCH": f"{self.pitch:.8g}",
            "BLADE_T": (f"type fixedValue; value uniform {self.wall_T:.6g};" if self.wall_T > 0
                        else "type zeroGradient;"),
            # temperature clip of the start-up transient, well above the inlet total temperature
            "T_MAX": f"{max(800.0, 1.5 * self.T0):.6g}",
            "LIBS": "libs (turboaiFvOptions);" if self.viscous_work else "",
            "VISCOUS_WORK": "viscousWork { type viscousWork; active yes; }" if self.viscous_work else "",
            # transition model: two more transported fields (intermittency and transition-onset Reynolds number)
            "RAS_MODEL": "kOmegaSSTLM" if self.transition else "kOmegaSST",
            "TR_DIV": ("div(phi,ReThetat) $turbulence;\n    div(phi,gammaInt) $turbulence;"
                       if self.transition else ""),
            "TR_SOL": "|ReThetat|gammaInt" if self.transition else "",
            "TR_RELAX": f"ReThetat {self.relax:g}; gammaInt {self.relax:g};" if self.transition else "",
            "RETHETA_IN": f"{retheta_t(self.Tu):.6g}",
        }


# dictionary templates -------------------------------------------------------------------------
_HEADER = """/*--------------------------------*- C++ -*----------------------------------*\\
  2D turbine cascade - generated by turboai.cfd.case
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    version     2.0;
    format      ascii;
    class       {cls};
    object      {obj};
}}

"""

_PERIODIC = """    periodic_lower { type cyclic; }
    periodic_upper { type cyclic; }
    frontAndBack   { type empty; }
"""


def _field(obj, cls, dims, internal, inlet, outlet, blade):
    return _HEADER.format(cls=cls, obj=obj) + f"""dimensions      {dims};
internalField   uniform {internal};
boundaryField
{{
    inlet  {{ {inlet} }}
    outlet {{ {outlet} }}
    blade  {{ {blade} }}
{_PERIODIC}}}
"""


TEMPLATES = {
    # initial and boundary conditions -----------------------------------------------------------
    "0/p": _field("p", "volScalarField", "[1 -1 -2 0 0 0 0]", "@P_INIT@",
                  "type totalPressure; p0 uniform @P0@; gamma 1.4; value uniform @P0@;",
                  "type fixedValue; value uniform @P_OUT@;",
                  "type zeroGradient;"),
    "0/T": _field("T", "volScalarField", "[0 0 0 1 0 0 0]", "@T_INIT@",
                  "type totalTemperature; T0 uniform @T0@; gamma 1.4; value uniform @T0@;",
                  "type inletOutlet; inletValue uniform @T_INIT@; value uniform @T_INIT@;",
                  "@BLADE_T@"),
    "0/U": _field("U", "volVectorField", "[0 1 -1 0 0 0 0]", "(@U_INIT@ 0 0)",
                  "type pressureDirectedInletOutletVelocity; inletDirection uniform (@DIR_X@ @DIR_Y@ 0); "
                  "value uniform (@U_INIT@ 0 0);",
                  "type inletOutlet; inletValue uniform (0 0 0); value uniform (@U_INIT@ 0 0);",
                  "type noSlip;"),
    "0/k": _field("k", "volScalarField", "[0 2 -2 0 0 0 0]", "@K_IN@",
                  "type turbulentIntensityKineticEnergyInlet; intensity @TU@; value uniform @K_IN@;",
                  "type inletOutlet; inletValue uniform @K_IN@; value uniform @K_IN@;",
                  "type kqRWallFunction; value uniform 1e-10;"),
    "0/omega": _field("omega", "volScalarField", "[0 0 -1 0 0 0 0]", "@OMEGA_IN@",
                      "type turbulentMixingLengthFrequencyInlet; mixingLength @LMIX@; value uniform @OMEGA_IN@;",
                      "type inletOutlet; inletValue uniform @OMEGA_IN@; value uniform @OMEGA_IN@;",
                      "type omegaWallFunction; value uniform @OMEGA_IN@;"),
    "0/nut": _field("nut", "volScalarField", "[0 2 -1 0 0 0 0]", "0",
                    "type calculated; value uniform 0;", "type calculated; value uniform 0;",
                    "type nutLowReWallFunction; value uniform 0;"),
    "0/alphat": _field("alphat", "volScalarField", "[1 -1 -1 0 0 0 0]", "0",
                       "type calculated; value uniform 0;", "type calculated; value uniform 0;",
                       "type compressible::alphatWallFunction; Prt 0.85; value uniform 0;"),

    # physical properties --------------------------------------------------------------------------
    "constant/thermophysicalProperties": _HEADER.format(cls="dictionary", obj="thermophysicalProperties") + """thermoType
{
    type            hePsiThermo;
    mixture         pureMixture;
    transport       sutherland;
    thermo          hConst;
    equationOfState perfectGas;
    specie          specie;
    energy          sensibleInternalEnergy;
}
mixture
{
    specie          { molWeight 28.9647; }
    thermodynamics  { Cp 1004.5; Hf 0; }
    transport       { As 1.458e-06; Ts 110.4; Pr 0.71; }
}
""",
    "constant/turbulenceProperties": _HEADER.format(cls="dictionary", obj="turbulenceProperties") + """simulationType RAS;
RAS { RASModel @RAS_MODEL@; turbulence on; printCoeffs off; }
""",

    # run control, with mass-flow monitors at inlet and outlet ------------------------------------------
    "system/controlDict": _HEADER.format(cls="dictionary", obj="controlDict") + """application     rhoSimpleFoam;
@LIBS@
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         @N_ITER@;
deltaT          1;
writeControl    timeStep;
writeInterval   @WRITE_INT@;
purgeWrite      2;
writeFormat     binary;
writePrecision  8;
timeFormat      general;
timePrecision   8;
runTimeModifiable yes;

functions
{
    flowRates
    {
        type            surfaceFieldValue;
        libs            (fieldFunctionObjects);
        writeControl    timeStep;
        writeInterval   10;
        log             false;
        regionType      patch;
        name            inlet;
        operation       sum;
        writeFields     false;
        fields          (phi);
    }
    flowRatesOut
    {
        $flowRates;
        name            outlet;
    }
    residuals
    {
        type            solverInfo;
        libs            (utilityFunctionObjects);
        fields          (p U e k omega);
    }
    MachNo { type MachNo; libs (fieldFunctionObjects); writeControl writeTime; }
    yPlus  { type yPlus;  libs (fieldFunctionObjects); writeControl writeTime; }
    // convective heat flux on the blade (zero, up to round-off, on an adiabatic wall)
    wallHeatFlux { type wallHeatFlux; libs (fieldFunctionObjects); patches (blade); writeControl writeTime; }
}
""",

    # discretisation: second-order bounded upwinding for momentum and energy --------------------
    "system/fvSchemes": _HEADER.format(cls="dictionary", obj="fvSchemes") + """ddtSchemes      { default steadyState; }
gradSchemes     { default Gauss linear; limited cellLimited Gauss linear 1; grad(U) $limited; grad(e) $limited; }
divSchemes
{
    default         none;
    div(phi,U)      bounded Gauss linearUpwind limited;
    div(phi,e)      bounded Gauss linearUpwind limited;
    div(phi,Ekp)    bounded Gauss linearUpwind limited;
    div(phid,p)     Gauss limitedLinear 1;
    div((phi|interpolate(rho)),p) Gauss limitedLinear 1;
    turbulence      bounded Gauss upwind;
    div(phi,k)      $turbulence;
    div(phi,omega)  $turbulence;
    @TR_DIV@
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;
    div(tauU)       Gauss linear;
}
laplacianSchemes     { default Gauss linear limited corrected 0.5; }
interpolationSchemes { default linear; }
snGradSchemes        { default limited corrected 0.5; }
wallDist             { method meshWave; }
""",
    "system/fvSolution": _HEADER.format(cls="dictionary", obj="fvSolution") + """solvers
{
    p               { solver GAMG; smoother GaussSeidel; tolerance 1e-9; relTol 0.05; nCellsInCoarsestLevel 20; }
    "(U|e|k|omega@TR_SOL@)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-10; relTol 0.1; }
}
SIMPLE
{
    nNonOrthogonalCorrectors 0;
    pMinFactor      0.2;
    pMaxFactor      1.5;
    transonic       yes;
    consistent      yes;
    residualControl { p @RES_TOL@; U @RES_TOL@; e @RES_TOL@; "(k|omega)" 1e-3; }
}
relaxationFactors
{
    fields    { p 1; }
    equations { p 1; U @RELAX@; e @RELAX@; k @RELAX@; omega @RELAX@; @TR_RELAX@ }
}
""",
    # safety net during the first iterations of transonic cases
    "system/fvOptions": _HEADER.format(cls="dictionary", obj="fvOptions") + """limitT
{
    type            limitTemperature;
    active          yes;
    selectionMode   all;
    min             150;
    max             @T_MAX@;
}
@VISCOUS_WORK@
""",
    "system/decomposeParDict": _HEADER.format(cls="dictionary", obj="decomposeParDict") + """numberOfSubdomains @NPROC@;
method          scotch;
""",
    # turn the two raw periodic patches written by gmsh into a cyclic pair
    "system/createPatchDict": _HEADER.format(cls="dictionary", obj="createPatchDict") + """pointSync false;
patches
(
    {
        name periodic_lower;
        patchInfo { type cyclic; neighbourPatch periodic_upper; transform translational; separationVector (0 @PITCH@ 0); matchTolerance 1e-3; }
        constructFrom patches;
        patches (periodic_lower_raw);
    }
    {
        name periodic_upper;
        patchInfo { type cyclic; neighbourPatch periodic_lower; transform translational; separationVector (0 -@PITCH@ 0); matchTolerance 1e-3; }
        constructFrom patches;
        patches (periodic_upper_raw);
    }
);
""",
}


# Langtry-Menter transition model: intermittency (1 in the free stream) and the transition-onset momentum-thickness
# Reynolds number, set at the inlet from the free-stream turbulence intensity
TRANSITION_FIELDS = {
    "0/gammaInt": _field("gammaInt", "volScalarField", "[0 0 0 0 0 0 0]", "1",
                         "type fixedValue; value uniform 1;", "type inletOutlet; inletValue uniform 1; value uniform 1;",
                         "type zeroGradient;"),
    "0/ReThetat": _field("ReThetat", "volScalarField", "[0 0 0 0 0 0 0]", "@RETHETA_IN@",
                         "type fixedValue; value uniform @RETHETA_IN@;",
                         "type inletOutlet; inletValue uniform @RETHETA_IN@; value uniform @RETHETA_IN@;",
                         "type zeroGradient;"),
}


def retheta_t(Tu: float) -> float:
    """Free-stream transition-onset Reynolds number from the turbulence intensity (Langtry and Menter 2009, zero
    pressure gradient): 1173.51 - 589.428 Tu + 0.2196 / Tu^2 for Tu <= 1.3 %, 331.5 (Tu - 0.5658)^-0.671 above."""
    tu = max(100.0 * Tu, 0.027)                         # in percent; the correlation is bounded below
    return 1173.51 - 589.428 * tu + 0.2196 / tu ** 2 if tu <= 1.3 else 331.5 * (tu - 0.5658) ** -0.671


# helpers ------------------------------------------------------------------------------------------
def _fill(text: str, tokens: dict) -> str:
    return re.sub(r"@([A-Z0-9_]+)@", lambda m: tokens[m.group(1)], text)


def sh(cmd: str, cwd: Path, log: str | None = None, check: bool = True) -> int:
    """Run a shell command in ``cwd``, optionally redirecting its output to ``cwd/log``."""
    options = {"shell": True, "cwd": cwd, "stderr": subprocess.STDOUT, "executable": "/bin/bash"}
    if log:
        with open(cwd / log, "w") as fh:
            rc = subprocess.call(cmd, stdout=fh, **options)
    else:
        rc = subprocess.call(cmd, stdout=subprocess.DEVNULL, **options)
    if check and rc != 0:
        raise RuntimeError(f"'{cmd}' failed (rc={rc}) in {cwd}" + (f", see {log}" if log else ""))
    return rc


def _fix_boundary_types(case: Path):
    """gmshToFoam writes every patch as a generic 'patch'; set the wall and the 2D 'empty' faces."""
    bfile = case / "constant/polyMesh/boundary"
    txt = bfile.read_text()

    def set_type(name, typ):
        nonlocal txt
        txt = re.sub(rf"({name}\s*\{{[^}}]*?type\s+)\w+;", rf"\g<1>{typ};", txt, flags=re.S)
        if typ == "wall":
            txt = re.sub(rf"({name}\s*\{{[^}}]*?)physicalType\s+\w+;", r"\1", txt, flags=re.S)

    set_type("frontAndBack", "empty")
    set_type("blade", "wall")
    bfile.write_text(txt)


def _set_entry(text: str, key: str, value: str) -> str:
    return re.sub(rf"(^{key}\s+)[^;]+;", rf"\g<1>{value};", text, count=1, flags=re.M)


# public API ---------------------------------------------------------------------------------------
def build_case(case_dir, msh: str | Path | None, params: CaseParams, mesh_from: Path | None = None) -> Path:
    """Write a complete case directory (any existing one is replaced).

    The mesh comes either from a gmsh file ``msh`` (converted with gmshToFoam, then the cyclic
    patches are created and the mesh is checked), or is copied from ``mesh_from``, a case whose
    ``constant/polyMesh`` is already converted. The second option lets a data set with a fixed
    geometry convert the mesh once and reuse it for every case.
    """
    case = Path(case_dir).expanduser()
    if case.exists():
        shutil.rmtree(case)
    tokens = params.tokens()
    for rel, text in TEMPLATES.items():
        f = case / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(_fill(text, tokens))
    if params.transition:
        for rel, text in TRANSITION_FIELDS.items():
            (case / rel).write_text(_fill(text, tokens))
    if mesh_from is not None:
        shutil.copytree(Path(mesh_from) / "constant/polyMesh", case / "constant/polyMesh")
    else:
        shutil.copy(msh, case / "mesh.msh")
        sh("gmshToFoam mesh.msh", case, "log.gmshToFoam")
        _fix_boundary_types(case)
        sh("createPatch -overwrite", case, "log.createPatch")
        sh("checkMesh", case, "log.checkMesh", check=False)
        if not mesh_ok(case):
            raise InvalidMeshError(f"checkMesh failed for {case}, see log.checkMesh")
    (case / "params.json").write_text(json.dumps({**asdict(params), "M2is": params.M2is}, indent=2))
    return case


class InvalidMeshError(RuntimeError):
    """The converted mesh failed OpenFOAM's checkMesh (inverted, open or badly distorted cells)."""


def mesh_ok(case) -> bool:
    """True if checkMesh reported 'Mesh OK.' for the case."""
    log = Path(case) / "log.checkMesh"
    return log.exists() and "Mesh OK." in log.read_text()


def run_case(case_dir, nproc: int = 1, startup_iters: int = 300) -> Path:
    """Run the solver in two stages.

    1. ``startup_iters`` iterations with first-order upwind convection and strong under-relaxation
       (0.3), without convergence control. This carries the uniform initial field through the
       violent first transient (the shock system forming) without negative temperatures.
    2. The final second-order set-up until the residuals reach ``res_tol`` or ``n_iter`` is hit.

    If the start-up stage crashes (a floating-point exception in the first transient), it is repeated
    once with stronger under-relaxation (0.15). If the final stage does not end normally, a
    RuntimeError is raised: the latest fields on disk would otherwise be those of the start-up stage
    and the post-processing would silently report them.

    Logs: ``log.solver.stage1`` (``log.solver.stage1.retry``) and ``log.solver``.
    """
    case = Path(case_dir).expanduser()
    sysd = case / "system"
    final = {f: (sysd / f).read_text() for f in ("fvSchemes", "fvSolution", "controlDict")}
    solver = f"mpirun -np {nproc} rhoSimpleFoam -parallel" if nproc > 1 else "rhoSimpleFoam"
    if nproc > 1:
        sh("decomposePar -force", case, "log.decomposePar")
    if startup_iters > 0:
        (sysd / "fvSchemes").write_text(
            final["fvSchemes"].replace("bounded Gauss linearUpwind limited", "bounded Gauss upwind"))
        (sysd / "controlDict").write_text(
            _set_entry(_set_entry(final["controlDict"], "endTime", str(startup_iters)),
                       "writeInterval", str(startup_iters)))
        for relax, log in ((0.3, "log.solver.stage1"), (0.15, "log.solver.stage1.retry")):
            (sysd / "fvSolution").write_text(
                re.sub(r"(U|e|k|omega|ReThetat|gammaInt) [0-9.]+;", rf"\g<1> {relax};", final["fvSolution"])
                .replace("residualControl {", "residualControl_off {"))
            if sh(solver, case, log, check=False) == 0:
                break
        for f, txt in final.items():
            (sysd / f).write_text(txt)
    rc = sh(solver, case, "log.solver", check=False)
    if rc != 0 or not _ended(case / "log.solver"):
        raise RuntimeError(f"rhoSimpleFoam did not finish (rc={rc}), see {case / 'log.solver'}")
    if nproc > 1:
        sh("reconstructPar -latestTime", case, "log.reconstructPar")
    return case


def _ended(log: Path) -> bool:
    """True if an OpenFOAM log reports a normal end of run."""
    return log.exists() and any(line.strip() == "End" for line in log.read_text().splitlines()[-30:])
