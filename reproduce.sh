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
  m run_clouds --out $R/dose --set dose --draws 1024
  m run_clouds --out $R/fields --set showcase --draws 256
  m run_fields --out $R/fields
  m run_calibration --out $R/calibration                 # clean draws that fix the region A
  m run_flow_steps --out $R/flow_steps --all
fi
m collect_figure_data --results $R --out data/figures
m make_figures --data data/figures --out figures
