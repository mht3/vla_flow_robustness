#!/usr/bin/env bash
# Reproduce the paper figures: GPU measurements -> compact data -> PDFs. Run inside tmux (~2 h on an RTX 5090).
#   ./reproduce.sh            all stages
#   ./reproduce.sh figures    CPU only, from existing results/
set -euo pipefail
cd "$(dirname "$0")"
export MUJOCO_GL=${MUJOCO_GL:-egl} PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
R=results
m() { echo "[$(date '+%F %T')] $*"; python -m "vla_flow_robustness.scripts.$@"; }

if [ "${1:-all}" = all ]; then
  m setup_libero
  m run_patch_jacobian --out $R/patches                  # the patch directions every later stage perturbs along
  m run_clouds --out $R/perturbation_scale --set perturbation_scale --draws 1024
  m run_clouds --out $R/fields --set showcase --draws 256
  m run_fields --out $R/fields
  m run_calibration --out $R/calibration                 # clean draws that fix the region A
  m run_flow_steps --out $R/flow_steps --all
  m run_apriori --out $R/apriori --clean $R/flow_steps/clean.npz                # row 0: a priori, never VLM(o')
  m run_curvature --out $R/curvature --clean $R/flow_steps/clean.npz            # M_*: Hessian responses, a priori
  m run_operator_norms --out $R/operator_norms --clean $R/flow_steps/clean.npz --exact --per-step
  m run_context_error --out $R/context_error --clean $R/flow_steps/clean.npz    # e_c, a posteriori; true-Delta c curve
  m run_flow_residuals --out $R/flow_residuals --clean $R/flow_steps/clean.npz
  m run_state_gain --out $R/state_gain --clean $R/flow_steps/clean.npz
fi
m collect_figure_data --results $R --out data/figures
m make_figures --data data/figures --out figures
