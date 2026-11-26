#!/usr/bin/env bash
# Install everything the project needs on Ubuntu 24.04 (native or WSL2):
#   system packages, OpenFOAM (openfoam.com, latest packaged version) and a Python virtual
#   environment with the CFD set-up and post-processing stack. The companion machine-learning
#   repositories install their own packages into the same environment.
#
#   sudo bash scripts/install_wsl.sh ignaciofuertecarrasco
#
# The Python part runs as ignaciofuertecarrasco; the venv is created in ~ignaciofuertecarrasco/venv-turboai.
set -euo pipefail
USER_NAME="${1:?usage: sudo bash scripts/install_wsl.sh ignaciofuertecarrasco}"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y curl ca-certificates git build-essential python3-venv python3-pip python3-dev \
    libglu1-mesa libxcursor1 libxinerama1 libxft2 libxrender1 libxi6 libgl1

# OpenFOAM (ESI-OpenCFD release) from the official Debian repository
curl -s https://dl.openfoam.com/add-debian-repo.sh | bash
apt-get update
PKG=$(apt-cache search --names-only '^openfoam[0-9]+-default$' | awk '{print $1}' | sort -V | tail -1)
echo "installing $PKG"
apt-get install -y "$PKG"

sudo -u "$USER_NAME" bash <<PY
set -e
python3 -m venv ~/venv-turboai
source ~/venv-turboai/bin/activate
pip install -q --upgrade pip wheel
# CPU-only PyTorch first, so that the companion repositories do not pull the CUDA build
pip install -q torch --index-url https://download.pytorch.org/whl/cpu
pip install -q -e "$HERE[dev]"
mkdir -p ~/turboai-runs
PY
echo "done: OpenFOAM ($PKG) and ~$USER_NAME/venv-turboai"
