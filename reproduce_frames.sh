#!/usr/bin/env bash
# Every measurement on several study frames with one checkpoint, then per-frame figures. Run inside tmux.
#   ./reproduce_frames.sh [checkpoint] [frame ...]
# Results: results/<model>/<frame>/..., data/figures/<model>/<frame>/, figures/<model>/<frame>/.
# The cheap stages run on every frame first; the per-step bound (~2.5 h per frame on an RTX 5090 with the
# common-scale rays), its a-priori row (~40 min) and the residual split (~2.7 h) last.
set -euo pipefail
cd "$(dirname "$0")"
export MUJOCO_GL=${MUJOCO_GL:-egl} PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
CKPT=${1:-lerobot/pi05_libero_finetuned}
shift || true
FRAMES=${*:-object_t5_step40 object_t5_pregrasp object_t2_step25 spatial_t0_step20 spatial_t2_pregrasp}
MODEL=$(basename "$CKPT")
m() { echo "[$(date '+%F %T')] $*"; python -m "vla_flow_robustness.scripts.$@"; }

for F in $FRAMES; do
  R=results/$MODEL/$F
  A="--checkpoint $CKPT --frame $F"
  m run_patch_jacobian --out $R/patches $A
  m run_clouds --out $R/perturbation_scale --set perturbation_scale --draws 1024 --directions $R/patches/directions.npz $A
  m run_clouds --out $R/fields --set showcase --draws 256 --directions $R/patches/directions.npz $A
  m run_fields --out $R/fields $A
  m run_calibration --out $R/calibration $A
done
for F in $FRAMES; do
  R=results/$MODEL/$F
  m run_flow_steps --out $R/flow_steps --all --directions $R/patches/directions.npz --checkpoint $CKPT --frame $F
  D="--directions $R/patches/directions.npz --checkpoint $CKPT --frame $F"
  m run_apriori --out $R/apriori --clean $R/flow_steps/clean.npz $D          # row 0: a priori, never VLM(o')
  m run_curvature --out $R/curvature --clean $R/flow_steps/clean.npz $D      # M_*: Hessian responses, a priori
  m run_operator_norms --out $R/operator_norms --clean $R/flow_steps/clean.npz --exact --checkpoint $CKPT --frame $F
  m run_context_error --out $R/context_error --clean $R/flow_steps/clean.npz $D   # e_c, a posteriori; true-Delta c curve
  m run_flow_steps --out $R/flow_steps_full --set main6 --full-state --checkpoint $CKPT --frame $F
  m run_direction_gap --out $R/direction_gap_apriori --full $R/flow_steps_full \
    --sizes-from $R/flow_steps/conditions.json --checkpoint $CKPT --frame $F \
    --families brightness noise contrast zoom gaussian_blur saturation
  m collect_figure_data --results $R --out data/figures/$MODEL/$F
  m make_figures --data data/figures/$MODEL/$F --out figures/$MODEL/$F
  m make_tables --data data/figures/$MODEL/$F --out tables/$MODEL/$F
done
echo "[$(date '+%F %T')] ALL FRAMES DONE"
