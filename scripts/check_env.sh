#!/usr/bin/env bash
# Print the versions of the main tools (run through scripts/ofenv.sh).
echo "OpenFOAM $WM_PROJECT_VERSION: $(command -v rhoSimpleFoam)"
echo "CPU cores: $(nproc)"; free -g | head -2
python - <<'PY'
import importlib
for name in ("numpy", "scipy", "sklearn", "torch", "gmsh", "pyvista", "meshio", "torch_geometric", "physicsnemo"):
    try:
        m = importlib.import_module(name)
        print(f"{name:16s} {getattr(m, '__version__', 'ok')}")
    except Exception as e:  # noqa: BLE001
        print(f"{name:16s} NOT AVAILABLE ({e.__class__.__name__})")
PY
