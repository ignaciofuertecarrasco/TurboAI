<!-- header:start -->
<p align="center">
  <img src="assets/banner.png" alt="TurboAI" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ignaciofuertecarrasco/TurboAI/actions/workflows/ci.yml"><img src="https://github.com/ignaciofuertecarrasco/TurboAI/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/OpenFOAM-v2606-0b5394" alt="OpenFOAM v2606">
  <img src="https://img.shields.io/badge/gmsh-4.x-6a737d" alt="gmsh 4.x">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-16a34a" alt="license MIT"></a>
</p>

<p align="center">
  <sub>Part of <a href="https://ignaciofuertecarrasco.github.io/cax-portfolio/"><b>One turbine vane, the whole CAX chain</b></a>: twelve small open-source projects around one public turbine benchmark</sub><br>
  <sub><b>CFD</b> · <a href="https://github.com/ignaciofuertecarrasco/openfoam-viscous-work">viscous work</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-surrogates">surrogates</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-shape-ml">shape ML</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-damage">damage</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-agent">agent</a> · <a href="https://github.com/ignaciofuertecarrasco/vane-thermomech">CAD → FEA → CAM</a> · <a href="https://github.com/ignaciofuertecarrasco/cax-components">components</a> · <a href="https://github.com/ignaciofuertecarrasco/vane-incidence">incidence</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-neural-operator">neural operator</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-multifidelity">multi-fidelity</a> · <a href="https://github.com/ignaciofuertecarrasco/turboai-agent-eval">agent evaluation</a></sub>
</p>
<!-- header:end -->

**OpenFOAM CFD of a transonic turbine vane, compared with wind-tunnel data, checked for numerical error and wrapped
in a small Python API. It produced the 500+ simulations used by the other projects in this series, all on a
laptop CPU.**

<!-- glance:start -->
## At a glance

| **Mach 0.84 · 1.02** | **513** | **0.05 pp** | **4 %** |
|:-:|:-:|:-:|:-:|
| validated against the VKI wind tunnel; three-mesh GCI | simulations, each audited for mesh, convergence and mass balance | iterative error of the loss; remeshing noise 0.06 pp | stagnation heat transfer vs the Frössling correlation |
<!-- glance:end -->


![Transonic flow through the LS-89 cascade](results/media/01_hero_mach.png)

The **VKI LS-89** is a high-pressure turbine nozzle guide vane with a public experimental database. This
repository contains the pieces I needed to simulate it many times without babysitting each run:

```
blade outline ─► 6-parameter shape family ─► gmsh periodic mesh (y+ ≈ 1) ─► OpenFOAM RANS (k-ω SST)
      ─► loss, exit angle, mass flow, loading, fields ─► validation, verification ─► data sets
      ─► aero-thermal boundary conditions (T_aw, h) for FEA, including viscous heating
```

## Highlights

| | |
|---|---|
| **Validation** | `rhoSimpleFoam` + k-ω SST against the VKI measurements at exit Mach 0.84 (subsonic) and 1.02 (transonic, shock on the suction side); a γ-Re_θ transition model tried on both points (`--transition`) |
| **Verification** | grid convergence index on three meshes (41k, 106k, 249k cells; `turboai.cfd.gci`), iterative error (loss changes by 0.05 % points when runs are continued to 4000 iterations), remeshing noise (0.06 % points), every case audited for mesh validity, convergence and mass conservation (imbalance < 2·10⁻⁵) |
| **Viscous heating** | the energy equation of `rhoSimpleFoam` does not include the work of the viscous stresses. It hardly changes the aerodynamics, but for wall temperatures it does: with the term added through a small fvOption ([openfoam-viscous-work](https://github.com/ignaciofuertecarrasco/openfoam-viscous-work)) the recovery factor goes from 0.35 to 0.884 (theory 0.892) and the heat load into the vane rises by 26 % |
| **Aero-thermal boundary conditions** | adiabatic wall temperature and heat transfer coefficient at engine conditions (10 bar, 1600 K) from two CFD runs; stagnation value within 4 % of the Frössling correlation, within 2 % on a finer mesh |
| **Campaigns** | parametric blades, local deviations, resumable parallel campaigns: 513 simulations in five data sets |
| **Software** | Python package, one-call API, unit tests and an end-to-end OpenFOAM smoke test, CI in the official OpenFOAM container |

## CFD against the wind tunnel

![validation](results/validation/validation.png)

**How good is the mesh?** Three meshes, refined by about 1.6 each time, give the grid convergence index of
Celik et al. (2008):

![three-mesh study](results/validation/mesh_study.png)

* Exit angle and mass flow converge monotonically; their discretisation uncertainty is negligible (0.02°, 0.15 %).
* At Mach 1.02 the loss converges: the fine and extra-fine meshes agree to 0.01 points.
* At Mach 0.84 it oscillates (4.72 / 4.60 / 4.71 %): the fine-mesh value carries a band of about ±0.1 points, of
  the order of the remeshing noise.
* The coarse mesh used for the data sets overestimates the loss by 0.13 to 0.22 points at these two points
  (0.13 to 0.47 points over the whole operating range,
  [turboai-multifidelity](https://github.com/ignaciofuertecarrasco/turboai-multifidelity)), eight times cheaper per
  run.

**Why is the transonic shock off?** The fully turbulent model places the suction-side shock of MUR47 at about 96 %
of the axial chord; the measurements put it near 90 %. With the γ-Re_θ transition model the shock moves to about
90 %, which supports a laminar boundary layer as the cause, but those runs do not converge (a laminar separation
near the trailing edge keeps the steady solver oscillating), so they are a pointer, not a result:

![transition model](results/validation/validation_transition.png)

## Heat transfer and viscous heating

![viscous work](results/aerothermal/viscous_work.png)

With the default energy equation (blue) the boundary layer recovers about a third of its kinetic energy and the
adiabatic wall temperature on the suction side is up to 150 K lower; with viscous heating included (orange) the
recovery factor is close to the turbulent value Pr^(1/3). The resulting hot-gas table is the thermal load of the cooled-vane FEA in
[vane-thermomech](https://github.com/ignaciofuertecarrasco/vane-thermomech).

## A blade family for design and learning

![geometry family](results/geometry_family.png)

Six parameters (three camber and two thickness modes, a stagger change) reproduce the LS-89 exactly at zero and
generate valid blades around it; local bumps and dents can be added on top. Every blade gets its own mesh.

## Tools

OpenFOAM v2606 · gmsh · NumPy / SciPy · PyVista · matplotlib · pytest · GitHub Actions

## Data and references

Geometry and measurements: T. Arts, M. Lambert de Rouvroit and A. W. Rutherford, *Aero-thermal investigation of a
highly loaded transonic linear turbine guide vane cascade*, VKI TN-174, 1990, via the public mesh and data at
https://github.com/pavanakumar/LS89 (downloaded by `scripts/reproduce.sh`; only the extracted blade outline is included here).

## Quick start

```python
from turboai import api

r = api.simulate(P0=1.6e5, T0=420, M2is=0.9, shape={"b1": 0.1})    # scalars + wall distributions (~3 min)
bc = api.aerothermal(P0=10e5, T0=1600, M2is=0.9, wall_T=1100)      # hot-gas table for a thermal FEA
```

```bash
bash scripts/ofenv.sh python -m turboai.cfd.run_point --P0 1.6e5 --T0 420 --M2is 0.9 --alpha 5
bash scripts/ofenv.sh python -m turboai.cfd.heat_transfer run --name engine --P0 10e5 --T0 1600 --Tw 1100 900
```

### Reproduce everything

Ubuntu 24.04 (native or WSL2), no GPU needed:

```bash
sudo bash scripts/install_wsl.sh $USER                       # OpenFOAM + Python environment
bash scripts/ofenv.sh bash scripts/build_openfoam_libs.sh    # compile the viscousWork fvOption
bash scripts/ofenv.sh pytest -q                              # unit tests + OpenFOAM smoke test (~2 min)
bash scripts/reproduce.sh                                    # every stage, in order (about a day on 8 cores)
bash scripts/reproduce.sh validation aerothermal             # or selected stages
```

## Repository layout

| path | contents |
|---|---|
| `turboai/geometry` | LS-89 extraction, six-parameter shape family, local deviations, robust fit of the nominal shape |
| `turboai/mesh` | gmsh periodic cascade mesher (structured boundary layer) |
| `turboai/cfd` | OpenFOAM case templates, two-stage solver run, validation, iterative-error check, aero-thermal boundary conditions |
| `turboai/post` | loading, loss, exit angle, blade force, field export, verification (GCI, remeshing noise) |
| `turboai/dataset` | sampling plans, parallel resumable CFD campaigns, data audit |
| `turboai/api.py` | one call from blade shape and operating point to CFD results or to the hot-gas table |
| `scripts` | installation, environment wrapper, fvOption build, full reproduction |
| `tests` | unit tests and an end-to-end OpenFOAM smoke test |

<!-- footer:start -->
## The series

| # | Project | Question |
|:-:|---|---|
| 1 | **TurboAI** (this one) | OpenFOAM CFD of a transonic vane, checked against the wind tunnel, with a Python API |
| 2 | [openfoam-viscous-work](https://github.com/ignaciofuertecarrasco/openfoam-viscous-work) | Viscous heating in the rhoSimpleFoam energy equation, added as an fvOption |
| 3 | [turboai-surrogates](https://github.com/ignaciofuertecarrasco/turboai-surrogates) | How few CFD runs does a millisecond surrogate need? |
| 4 | [turboai-shape-ml](https://github.com/ignaciofuertecarrasco/turboai-shape-ml) | Gaussian processes or a graph network over blade shape? Design checked by CFD |
| 5 | [turboai-damage](https://github.com/ignaciofuertecarrasco/turboai-damage) | Where does a 0.4 mm defect hurt, and can a model tell without CFD? |
| 6 | [turboai-agent](https://github.com/ignaciofuertecarrasco/turboai-agent) | The toolbox as typed tools for an LLM agent (MCP) |
| 7 | [vane-thermomech](https://github.com/ignaciofuertecarrasco/vane-thermomech) | CAD → mesh → thermal, static and modal FEA of the cooled vane, CAM, ML data set |
| 8 | [cax-components](https://github.com/ignaciofuertecarrasco/cax-components) | CFD, FEA and a differentiable surrogate as Tesseract components |
| 9 | [vane-incidence](https://github.com/ignaciofuertecarrasco/vane-incidence) | What ±20° of off-design incidence does to loss, heat transfer and metal temperature |
| 10 | [turboai-neural-operator](https://github.com/ignaciofuertecarrasco/turboai-neural-operator) | Can a neural operator learn the whole flow field from the blade geometry alone? |
| 11 | [turboai-multifidelity](https://github.com/ignaciofuertecarrasco/turboai-multifidelity) | Many coarse-mesh runs and a few fine-mesh runs: how few fine runs are enough? |
| 12 | [turboai-agent-eval](https://github.com/ignaciofuertecarrasco/turboai-agent-eval) | How well do small local LLMs use simulation tools, and what does a harness add? |

Overview page: https://ignaciofuertecarrasco.github.io/cax-portfolio/

## License

MIT, see [LICENSE](LICENSE). The LS-89 geometry and measurements are from T. Arts et al., VKI TN-174 (1990).
<!-- footer:end -->
