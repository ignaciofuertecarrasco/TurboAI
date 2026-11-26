"""Shared fixtures. Tests marked ``openfoam`` need an OpenFOAM installation (scripts/ofenv.sh)."""
import shutil

import pytest


def pytest_collection_modifyitems(config, items):
    if shutil.which("rhoSimpleFoam"):
        return
    skip = pytest.mark.skip(reason="OpenFOAM not available (load it with scripts/ofenv.sh)")
    for item in items:
        if "openfoam" in item.keywords:
            item.add_marker(skip)
