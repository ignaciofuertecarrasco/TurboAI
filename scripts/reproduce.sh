#!/usr/bin/env bash
# Reproduce the CFD of this repository, stage by stage. Run inside Ubuntu/WSL from the repository root:
#
#   bash scripts/reproduce.sh                 # all stages, in order
#   bash scripts/reproduce.sh validation      # one or more named stages
#
# Stages and indicative cost on an 8-core laptop CPU:
#   geometry      LS-89 profile from the public mesh, shape family                 < 1 min
#   validation    MUR43/MUR47 on coarse and fine meshes + figure                   ~ 40 min
#   aerothermal   hot-gas boundary conditions (T_aw, h) at engine conditions,      ~ 1 h
#                 with and without the viscousWork fvOption; coarse and fine mesh
#   campaigns     the CFD data sets used by the machine-learning repositories:      ~ 10 h
#                 bc_v1 (152 operating points), geo_v1 (176 blades),
#                 geo_v2 (128 blades with local deviations), defect_v1 (49 defects),
#                 defect_blind (8 off-grid defects)
#   verification  data audit, iterative error, GCI, remeshing noise,                ~ 4 h
#                 defect effects on the fine mesh
#
# The models trained on these data sets live in the companion repositories turboai-surrogates,
# turboai-shape-ml and turboai-damage. Each CFD campaign is resumable: re-running a stage skips the
# finished cases.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
RUN="bash scripts/ofenv.sh"
WORKERS=${WORKERS:-6}

geometry() {
    [ -d external/LS89 ] || git clone --depth 1 https://github.com/pavanakumar/LS89 external/LS89
    $RUN python -m turboai.geometry.extract_ls89 external/LS89/LS89.p3d data/geometry
    $RUN python -m turboai.geometry.parametric
}
validation() {
    $RUN python -m turboai.cfd.validation all --np "$WORKERS"
    $RUN python -m turboai.post.validation_figure
}
aerothermal() {
    $RUN bash scripts/build_openfoam_libs.sh
    $RUN python -m turboai.cfd.heat_transfer run --name engine --P0 10e5 --T0 1600 --M2is 0.9 --Tw 1100 900
    $RUN python -m turboai.cfd.heat_transfer run --name engine_fine --mesh fine --P0 10e5 --T0 1600 --M2is 0.9 \
        --Tw 1100 900 --iters 4000
    $RUN python -m turboai.cfd.heat_transfer run --name engine_novw --no-viscous-work --P0 10e5 --T0 1600 \
        --M2is 0.9 --Tw 1100 900
    $RUN python -m turboai.cfd.heat_transfer compare
}
campaigns() {
    $RUN python -m turboai.dataset.phase1_campaign plan --name bc_v1 --m 7 --n-test 24
    $RUN python -m turboai.dataset.phase1_campaign run --name bc_v1 --workers "$WORKERS"
    $RUN python -m turboai.dataset.phase1_campaign collect --name bc_v1
    $RUN python -m turboai.dataset.phase2_campaign plan --name geo_v1 --m 7 --n-test 32
    $RUN python -m turboai.dataset.phase2_campaign plan-ood --name geo_v1
    $RUN python -m turboai.dataset.phase2_campaign run --name geo_v1 --workers "$WORKERS"
    $RUN python -m turboai.dataset.phase2_campaign collect --name geo_v1
    $RUN python -m turboai.dataset.phase2_campaign plan-augmented --name geo_v2
    $RUN python -m turboai.dataset.phase2_campaign run --name geo_v2 --workers "$WORKERS"
    $RUN python -m turboai.dataset.phase2_campaign plan-defects --name defect_v1
    $RUN python -m turboai.dataset.phase2_campaign run --name defect_v1 --workers "$WORKERS"
    $RUN python -m turboai.dataset.phase2_campaign plan-blind --name defect_blind
    $RUN python -m turboai.dataset.phase2_campaign run --name defect_blind --workers "$WORKERS"
}
verification() {
    $RUN python -m turboai.dataset.audit
    $RUN python -m turboai.cfd.iterative_error --name geo_v1 --sample 6 --iters 4000 --workers "$WORKERS"
    $RUN python -m turboai.dataset.phase2_campaign plan-mesh-noise
    $RUN python -m turboai.dataset.phase2_campaign run --name mesh_noise --workers "$WORKERS" --iters 4000
    $RUN python -m turboai.dataset.phase2_campaign plan-defects --name defect_fine --mesh fine \
        --ids baseline lp062 lm062 lp038 up094 up046
    $RUN python -m turboai.dataset.phase2_campaign run --name defect_fine --workers "$WORKERS" --iters 4000
    $RUN python -m turboai.post.verification
}

stages=("$@")
[ ${#stages[@]} -gt 0 ] || stages=(geometry validation aerothermal campaigns verification)
for s in "${stages[@]}"; do
    echo "=== $s ==="
    "$s"
done
