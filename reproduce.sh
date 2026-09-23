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
  # THREE invocations, not one: --exact writes exact_norms.npz and RETURNS, so it never produces norms.npz (which
  # alone carries a = ||J^z_k|| and b = ||J^c_k||) nor step_norms.npz. collect_figure_data gates the whole bound on
  # norms.npz existing -- without it every condition gets B = null -- and only reads exact_norms.npz when norms.npz
  # is already there. A single `--exact --per-step` line reproduces no bound at all.
  m run_operator_norms --out $R/operator_norms --clean $R/flow_steps/clean.npz              # norms.npz: a, b, tau, sigma
  m run_operator_norms --out $R/operator_norms --clean $R/flow_steps/clean.npz --per-step   # step_norms.npz
  # --n here must be >= the draw count of run_direction_gap's M_dir (--n below), because collect_figure_data swaps
  # exact_norms' tau/sigma into the norms dict and then cuts every array to M_dir's draws: a smaller --n raises.
  m run_operator_norms --out $R/operator_norms --clean $R/flow_steps/clean.npz --exact --n 16 --batch 10  # exact_norms.npz
  m run_context_error --out $R/context_error --clean $R/flow_steps/clean.npz    # e_c, a posteriori; true-Delta c curve
  m run_flow_steps --out $R/flow_steps_full --set main6 --full-state   # delta_k on all 32 channels, for the gap
  # The joint directional constant M_dir of eq. 38. Without it collect_figure_data reports no B at all and every
  # bound curve comes out empty, so this is a required stage, not an extra.
  m run_direction_gap --out $R/direction_gap_apriori --full $R/flow_steps_full \
    --sizes-from $R/flow_steps/conditions.json \
    --families brightness noise contrast zoom gaussian_blur saturation
  # T2, the backbone term, in the two forms the paper reports side by side. Eq. 41 as printed charges the VLM
  # remainder e_c the worst-case context gain sigma = 0.537 when its gain through the chain is ~3e-4, which is
  # what takes B / W2 from ~1 to 1903; run_context_direction propagates e_c-hat through the same clean jvp chain
  # as the first-order term instead. collect_figure_data reads it from $R/context_direction by default and
  # reports it as bound.B_directional BESIDE bound.B, so this stage changes no headline number.
  m run_context_direction --out $R/context_direction --clean $R/flow_steps/clean.npz \
    --directions $R/patches/directions.npz
  # The composite reformulation (frame_analysis/composite): one directional curvature constant for the whole map
  # o -> executed chunk, which needs neither Delta c nor sigma nor the quadratic envelope. Reported separately.
  m run_composite --out $R/composite --clean $R/flow_steps/clean.npz
fi
m collect_figure_data --results $R --out data/figures
m make_figures --data data/figures --out figures
m make_tables --data data/figures --out tables
