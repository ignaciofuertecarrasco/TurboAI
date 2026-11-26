"""Project-wide paths and constants.

Two locations matter:

* ``ROOT``: the repository (code, light-weight data, published results). It is resolved from
  the location of this file, so the package works from any checkout. Override with the
  ``TURBOAI_ROOT`` environment variable if needed.
* ``RUNS``: the working directory for OpenFOAM cases. Cases write many small files, so this
  should live on a fast native file system (inside WSL: ``~/turboai-runs``, not ``/mnt/c``).
  Override with ``TURBOAI_RUNS``.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("TURBOAI_ROOT", Path(__file__).resolve().parents[1]))
RUNS = Path(os.environ.get("TURBOAI_RUNS", "~/turboai-runs")).expanduser()

DATA = ROOT / "data"
RESULTS = ROOT / "results"
EXTERNAL = ROOT / "external"

# Blade profile extracted from the public LS-89 mesh (see turboai.geometry.extract_ls89)
PROFILE = DATA / "geometry" / "ls89_profile.dat"
if not PROFILE.exists():     # installed package (wheel, container): use the copy shipped with the code
    PROFILE = Path(__file__).resolve().parent / "data" / "ls89_profile.dat"
# VKI experimental data (Arts et al. 1990) shipped with the public LS-89 repository
LS89_EXP = EXTERNAL / "LS89" / "data"

# VKI LS-89 cascade geometry (Arts, Lambert de Rouvroit & Rutherford, VKI TN-174, 1990)
PITCH = 0.0575          # blade spacing [m]
AXIAL_CHORD = 0.03697   # [m]
CHORD = 0.067647        # true chord [m]
THROAT = 0.01493        # [m]
SPAN_2D = 1.0e-3        # thickness of the one-cell-deep 2D mesh [m]

# Working fluid: dry air as a calorically perfect gas with Sutherland viscosity
GAMMA = 1.4
R_GAS = 287.05          # [J/(kg K)]
CP = GAMMA * R_GAS / (GAMMA - 1)   # 1004.7 [J/(kg K)]
