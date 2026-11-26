#!/usr/bin/env bash
# Run a command with OpenFOAM and the project's Python environment loaded.
#
#   bash scripts/ofenv.sh <command> [args...]
#   bash scripts/ofenv.sh python -m turboai.cfd.validation MUR43 --mesh coarse
#
# From Windows, through WSL:
#   wsl -d Ubuntu-24.04 --exec bash /mnt/c/<path-to-repo>/scripts/ofenv.sh <command> [args...]
# (use --exec, not "--": with "--" the login shell expands $VARIABLES before this script runs;
#  from Git Bash also set MSYS_NO_PATHCONV=1 so that /mnt/... paths are not rewritten).
#
# Environment variables: TURBOAI_VENV (default ~/venv-turboai), TURBOAI_RUNS (default ~/turboai-runs).

args=("$@")
# OpenFOAM's bashrc parses the positional parameters; clear them so they are not interpreted twice
set --

OF_BASHRC=$(ls -d /usr/lib/openfoam/openfoam*/etc/bashrc 2>/dev/null | sort -V | tail -1)
if [ -z "$OF_BASHRC" ]; then
    echo "OpenFOAM not found under /usr/lib/openfoam (see scripts/install_wsl.sh)" >&2
    exit 1
fi
# shellcheck disable=SC1090
source "$OF_BASHRC"
# shellcheck disable=SC1091
source "${TURBOAI_VENV:-$HOME/venv-turboai}/bin/activate"

TURBOAI_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export TURBOAI_ROOT
export TURBOAI_RUNS=${TURBOAI_RUNS:-$HOME/turboai-runs}
export PYTHONPATH=$TURBOAI_ROOT${PYTHONPATH:+:$PYTHONPATH}
cd "$TURBOAI_ROOT" || exit 1
exec "${args[@]}"
