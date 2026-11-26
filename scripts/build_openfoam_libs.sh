#!/usr/bin/env bash
# Compile the viscousWork fvOption (repository openfoam-viscous-work) into $FOAM_USER_LIBBIN.
#   bash scripts/ofenv.sh bash scripts/build_openfoam_libs.sh
# The source is expected next to this repository; override with VISCOUS_WORK_SRC, or it is cloned.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
SRC=${VISCOUS_WORK_SRC:-../openfoam-viscous-work}
if [ ! -d "$SRC/turboaiFvOptions" ]; then
    git clone --depth 1 https://github.com/ignaciofuertecarrasco/openfoam-viscous-work "$SRC"
fi
(cd "$SRC/turboaiFvOptions" && wmake libso)
