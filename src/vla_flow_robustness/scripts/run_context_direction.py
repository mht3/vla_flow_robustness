"""The direction-aware backbone term: propagate the VLM remainder instead of charging it a worst-case gain (GPU).

    python -m vla_flow_robustness.scripts.run_context_direction --out results/<model>/<frame>/context_direction \
        --clean results/<model>/<frame>/flow_steps_full/clean.npz --frame spatial_t0_step20

Theorem 1's second term (eq. 41) currently reads

    T2 = (1/2) M^VLM_{v_o} ||Delta o||^2 (E ||sum_l S T_{N,l+1} J^c_l||_op^2)^(1/2),

which is direction-aware in the CONSTANT (eq. 36 keeps v_o deliberately, "to get a tighter bound") and then
direction-BLIND in how the remainder travels: the operator norm charges e_c the gain of the worst context
direction. That is the same step draft 15 removed from the flow term by going directional, left in place here.

The remainder's direction is known a priori. From eq. 42,

    e_c = Delta c - J_VLM Delta o = int_0^1 (1-s) grad^2 VLM(o + s Delta o)[Delta o, Delta o] ds,

whose leading term e_c-hat = (1/2) grad^2 VLM(o)[Delta o, Delta o] is a VECTOR needing only o and Delta o. So

    T2_dir = (E ||sum_l S T_{N,l+1} J^c_l e_c-hat||^2)^(1/2)

propagates it through the same clean jvp chain that produces row 0, making T2 structurally identical to T1.

STATUS: T2_dir is a leading-order PREDICTION, not a bound. It uses grad^2 VLM at s = 0, while e_c is the integral
over the segment; closing that needs a third-derivative constant on ||e_c - e_c-hat||. T2 as printed remains the
valid bound. Both are reported so the gap between them is visible.

Along a ray the image direction is fixed, so grad^2 VLM(o)[Delta o, Delta o] = theta^2 grad^2 VLM(o)[u, u] and the
chain is linear: the propagation is computed ONCE per family at the unit direction and scaled by theta^2 / 2. The
patch directions (frame_analysis/conditions.direction_condition) are fixed directions too, so --directions brings
them in on the same terms; the npz key is then the qualified family name ("patch_worst"), while a ray keeps the
bare one ("brightness" -> the "ray_brightness" family), which is what collect_figure_data.context_direction_rows
matches on.

The 8-bit operator families (FLOW_STEP_LEVELS: brightness, noise, wrist_yaw as image operators) CANNOT be covered
here at all. A smaller level does not shorten their Delta o along a fixed direction, it turns the direction as the
rounding threshold sweeps the histogram (perturbations/image_direction says so), so there is no one unit direction
to propagate and no theta^2 scaling. A directional T2 for them needs one vlm_curvature + one apriori_run per
CONDITION, at its own (o' - o) / ||o' - o||, which is ~33 conditions per frame rather than 8 directions.

Writes families.npz (per family, the propagated executed-chunk norm per draw at the unit direction) and
families.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.apriori import apriori_run
from ..frame_analysis.clouds import frame_context
from ..frame_analysis.conditions import MAIN_SCALE_FAMILIES, direction_condition, ray_condition
from ..frame_analysis.curvature import vlm_curvature
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.observe import frame_rays
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from ..perturbations.patch_direction import load_directions
from ..robustness_bound.flow_deviation import rms
from ..robustness_bound.transport import N_EXEC
from .run_apriori import unit_direction
from .runs import start_run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--clean", type=Path, required=True, help="clean.npz of a finished run_flow_steps")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--families", nargs="*", default=list(MAIN_SCALE_FAMILIES))
    ap.add_argument("--patches", nargs="*", default=["worst", "random"],
                    help="patch directions to cover as well; needs --directions. Pass none to skip them.")
    ap.add_argument("--directions", type=Path,
                    help="the patch directions of run_patch_jacobian (directions.npz); without it the patch "
                         "families are skipped and only the rays are covered")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--frame", default="spatial_t0_step20")
    args = ap.parse_args()
    if args.n % args.batch:
        raise SystemExit("--n must be a multiple of --batch")

    exact_numerics()
    args.out.mkdir(parents=True, exist_ok=True)
    start_run(args.out, n=args.n, batch=args.batch, checkpoint=args.checkpoint, frame=args.frame,
              clean=str(args.clean))
    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(args.frame))
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    c = frame_context(policy, o, args.batch)
    with torch.no_grad():
        c1 = policy.context(o)
    rays = frame_rays(policy, scene, clean)
    z = torch.as_tensor(np.load(args.clean)["z"][:, : args.n], device=policy.device)

    directions = load_directions(args.directions) if args.directions and args.directions.exists() else None
    if args.patches and directions is None:
        print(f"patch families skipped: no {args.directions}", flush=True)
    work = [(f, ray_condition(f, 1.0)) for f in args.families]
    if directions is not None:
        work += [(f"patch_{w}", direction_condition(w, 1.0)) for w in args.patches]

    out, meta = {}, {}
    for family, cond in work:
        u = unit_direction(o, cond, directions, rays)
        if u is None:
            print(f"{family:<16} skipped: no unit direction", flush=True)
            continue
        vlm = vlm_curvature(policy, o, u, c1)                 # grad^2 VLM(o)[u, u] at the unit direction
        # through the same chain as row 0. apriori_run keeps all 50 chunk actions; S is the first N_EXEC of them,
        # and a norm over the whole chunk over-states T2 about 2.6x on spatial_t0_step20
        propagated = apriori_run(policy, c, vlm["response"], z)[:, :, :N_EXEC]
        # ||S sum_l T_{k,l+1} J^c_l H_u|| at EVERY flow step, per draw: the per-step bound needs the whole
        # trajectory, not just the endpoint. Scale by theta^2 / 2 to get the term at size theta.
        steps = np.linalg.norm(propagated.reshape(propagated.shape[0], args.n, -1), axis=2)
        out[family] = steps.astype(np.float32)                       # [N+1, draws]
        meta[family] = {"M_VLM": vlm["M_VLM"], "M_VLM_max": vlm["M_VLM_max"],
                        "propagated_rms": float(rms(propagated[-1])),
                        "propagated_median": float(np.median(steps[-1]))}
        print(f"{family:<16} M_VLM {vlm['M_VLM']:10.4g}   ||sum S T J^c H_u|| rms {meta[family]['propagated_rms']:.5g}",
              flush=True)
    np.savez(args.out / "families.npz", **out)
    (args.out / "families.json").write_text(json.dumps(meta, indent=1))
    scene.close()


if __name__ == "__main__":
    main()
