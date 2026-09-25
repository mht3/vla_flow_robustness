"""Executed-action shift against the measured context change, at matched ||Delta c||_F across families (GPU).

    python -m vla_flow_robustness.scripts.run_context_shift \
        --out results/pi05_libero_finetuned/spatial_t0_step20/context_shift --frame spatial_t0_step20

The question: does the size of the context change, ||Delta c||_F with Delta c = VLM(o') - VLM(o), predict how far the
executed-action distribution moves? If equal-sized context changes from different image directions move the actions
by very different amounts, a bound that is uniform over a ball of context changes has to cover the largest of them.

Three stages, all fresh on this frame:

1. calibration: along each family's ray, ||Delta c||_F at --ladder sizes of ||Delta o|| (one backbone forward each).
2. targets: --targets log-spaced ||Delta c||_F values shared by every family (frame_analysis/context_shift), and per
   family the ||Delta o|| that reaches each one.
3. sampling: at each (family, target), shared-noise clouds of --draws executed chunks (noise seed 0, the same z_0 as
   the clean cloud). Recorded are the paired RMS (E ||a' - a||^2)^(1/2), the empirical W2 by optimal assignment, the
   measured ||Delta c||_F, ||Delta c||_F / ||c||_F and ||Delta c||_op (largest per-layer spectral norm), the
   achieved ||Delta o|| (with a "clipped" flag where the clip to [-1, 1] shortened it by more than 5%), and the
   full transport split of robustness_bound.transport, whose `repaired` is the share of draws the optimal
   assignment re-pairs. The paired RMS is one coupling's cost, so it upper-bounds W2 by construction; `repaired`
   says whether any re-pairing of these draws beats it. A control per family at ||Delta o|| = 1e-4 measures the float32 floor of the paired shift,
   and a second clean cloud (seed 1) gives the unpaired clean-vs-clean W2.

Delta c is measured from contexts built at the sampling batch, clean and perturbed alike, so both sides of the
difference share one kernel path. The ladder uses batch-1 contexts, and it only picks ||Delta o||.

Writes calibration.json, targets.json, conditions.jsonl (one row per condition), clouds/<id>.npz (executed chunks
[draws, 70]) and summary.json. A rerun resumes: finished conditions are skipped.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.clouds import frame_context, image_change, image_norm, solve
from ..frame_analysis.conditions import CONTROL_NORM, MAIN_SCALE_FAMILIES
from ..frame_analysis.context import context_change, layers
from ..frame_analysis.context_shift import common_targets, invert
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.observe import frame_rays
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from ..perturbations.image_direction import apply_image_direction
from ..robustness_bound.transport import executed, transport, w2
from .runs import start_run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--families", nargs="*", default=list(MAIN_SCALE_FAMILIES))
    ap.add_argument("--draws", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--targets", type=int, default=30, help="matched ||Delta c||_F values per family")
    ap.add_argument("--dc-min", type=float, default=0.1,
                    help="smallest ||Delta c||_F. The measured Delta c has a float32 floor of ~0.012 on this frame "
                         "(the 1e-4 controls), ~12%% of 0.1, and there the action shift nears its own floor too")
    ap.add_argument("--at", type=float, nargs="*", default=None,
                    help="explicit matched ||Delta c||_F targets instead of --targets log-spaced ones (the cross-frame "
                         "table samples each frame at a few shared levels)")
    ap.add_argument("--ladder", type=int, default=60, help="calibration sizes per family, log-spaced")
    ap.add_argument("--ladder-range", type=float, nargs=2, default=(1e-3, 500.0))
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--frame", default="spatial_t0_step20")
    args = ap.parse_args()

    exact_numerics()
    start_run(args.out, draws=args.draws, batch=args.batch, targets=args.targets, dc_min=args.dc_min,
              ladder=args.ladder, ladder_range=list(args.ladder_range), families=args.families, at=args.at,
              checkpoint=args.checkpoint, frame=args.frame)
    (args.out / "clouds").mkdir(exist_ok=True)
    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(args.frame))
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    o_norm = image_norm(o)
    rays = frame_rays(policy, scene, clean)

    # 1. calibration ladder: ||Delta c||_F along each ray, batch-1 contexts
    cal_path = args.out / "calibration.json"
    if cal_path.exists():
        calibration = json.loads(cal_path.read_text())
    else:
        sizes = np.geomspace(*args.ladder_range, args.ladder)
        with torch.no_grad():
            kv1 = layers(frame_context(policy, o, 1))
            calibration = {}
            for f in args.families:
                dc = [context_change(kv1, layers(frame_context(policy, apply_image_direction(o, rays[f], float(s)),
                                                               1)))["fro"] for s in sizes]
                calibration[f] = {"du_level": sizes.tolist(), "dc_fro": dc}
                print(f"calibration {f:<14} ||Delta c||_F {dc[0]:.3g} .. max {max(dc):.4g}", flush=True)
        cal_path.write_text(json.dumps(calibration, indent=1))

    # 2. matched targets
    ladders = {f: (calibration[f]["du_level"], calibration[f]["dc_fro"]) for f in args.families}
    targets = np.asarray(args.at, dtype=np.float64) if args.at else common_targets(ladders, args.targets, args.dc_min)
    plan = []
    for f in args.families:
        for k, t in enumerate(targets):
            level = invert(*ladders[f], t)
            if level is None:
                raise SystemExit(f"{f}: no ||Delta o|| on the ladder reaches ||Delta c||_F = {t:.4g}")
            plan.append({"id": f"cs_{f}_{k:02d}", "family": f, "k": k, "target_dc": float(t), "level": level,
                         "control": False})
        plan.append({"id": f"cs_{f}_control", "family": f, "k": -1, "target_dc": None, "level": CONTROL_NORM,
                     "control": True})
    (args.out / "targets.json").write_text(json.dumps({"targets": targets.tolist(), "plan": plan}, indent=1))
    print(f"{len(targets)} matched ||Delta c||_F targets {targets[0]:.3g} .. {targets[-1]:.4g}; "
          f"{len(plan)} conditions", flush=True)

    # 3. shared-noise clouds
    z0 = policy.noise(args.draws, 0)
    c = frame_context(policy, o, args.batch)
    kv = layers(c)                      # batch row 0 of the sampling-batch clean context
    a = executed(solve(policy, o, z0, args.batch, c))
    summary_path = args.out / "summary.json"
    if not summary_path.exists():
        a1 = executed(solve(policy, o, policy.noise(args.draws, 1), args.batch, c))
        np.savez_compressed(args.out / "clouds" / "clean_seed1.npz", a=a1.astype(np.float32))
        summary_path.write_text(json.dumps({"draws": args.draws, "clean_vs_clean_unpaired_w2": w2(a, a1),
                                            "context_fro": float(sum((m**2).sum() for p in kv for m in p) ** 0.5)},
                                           indent=1))
    np.savez_compressed(args.out / "clouds" / "clean.npz", a=a.astype(np.float32))
    del c
    torch.cuda.empty_cache()

    log = args.out / "conditions.jsonl"
    done = set()
    if log.exists():                    # a run killed mid-write leaves a torn last line: drop it and redo that one
        good = []
        for line in log.read_text().splitlines():
            try:
                done.add(json.loads(line)["id"])
                good.append(line)
            except (json.JSONDecodeError, KeyError):
                print(f"dropping a torn line of {log.name}", flush=True)
        log.write_text("".join(g + "\n" for g in good))
    for cond in plan:
        if cond["id"] in done:
            continue
        start = time.time()
        o_prime = apply_image_direction(o, rays[cond["family"]], cond["level"])
        c_prime = frame_context(policy, o_prime, args.batch)
        a_prime = executed(solve(policy, o_prime, z0, args.batch, c_prime))
        dc = context_change(kv, layers(c_prime))
        del c_prime
        du = image_change(o, o_prime)
        t = transport(a, a_prime)
        row = {**cond, "du_norm": du, "du_rel": du / o_norm, "clipped": du < 0.95 * cond["level"],
               "dc_fro": dc["fro"], "dc_fro_rel": dc["fro_rel"], "dc_op": dc["op"],
               "dc_vs_target": None if cond["control"] else dc["fro"] / cond["target_dc"],
               "paired_rms": float(t["C"]), "w2": float(t["W2"]), "mean_shift": t["mean"], "shape_w2": t["D"],
               "coupling_excess": t["E"], "repaired": t["repaired"]}
        np.savez_compressed(args.out / "clouds" / f"{cond['id']}.npz", a=a_prime.astype(np.float32))
        with log.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"{cond['id']:<28} ||Delta o|| {du:9.4g}  ||Delta c||_F {dc['fro']:9.4g} (target "
              f"{cond['target_dc'] or 0:9.4g})  op {dc['op']:8.4g}  W2 {row['w2']:.4g}  paired {row['paired_rms']:.4g}"
              f"  repaired {row['repaired']:.2f}  ({time.time() - start:.1f} s)", flush=True)
    scene.close()


if __name__ == "__main__":
    main()
