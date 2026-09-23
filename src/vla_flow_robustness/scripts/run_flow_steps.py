"""Per-step measurement of the bound at the study frame (GPU, float32, about 90 s per condition).

    python -m vla_flow_robustness.scripts.run_flow_steps --out results/flow_steps          # the flow_steps figure's 6
    python -m vla_flow_robustness.scripts.run_flow_steps --out results/flow_steps --all    # every FLOW_STEPS condition

Shared noise: the first --n draws of the seed-2 stream generated at 1024 draws. Writes clean.npz (z, v; all 32 action
dims, the input of every perturbed run) and <id>.npz per condition (z_prime, v_prime, delta_hat_1..3 of
frame_analysis/flow_steps; the 7 real action dims), plus conditions.json with ||Delta o|| (du_norm), ||Delta o|| / ||o||
(du_rel) and the context change (dc_fro, dc_fro_rel, dc_op; frame_analysis/context). Patch-direction conditions need
--directions (scripts/run_patch_jacobian), read when the first of them runs, and are skipped until it exists; their
entries record its sha1. The figure's conditions run first; a rerun completes the run.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.clouds import frame_context, image_change, image_norm
from ..frame_analysis.conditions import FLOW_STEP_PICKS, FLOW_STEPS, SETS, coarse
from ..frame_analysis.context import context_change, layers
from ..frame_analysis.flow_steps import clean_trajectory, perturbed_run, perturbed_states
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.observe import frame_rays, observe_condition
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from ..perturbations.patch_direction import load_directions
from .runs import start_run

NOISE_SEED, NOISE_DRAWS = 2, 1024


def done(entry, cond, out, key=None):
    """A condition is finished if its stored entry holds the same definition and its npz has every row.

    A stored entry whose npz is missing means the condition was recorded and its output later removed, so it is not
    finished and the run redoes it rather than failing on the absent file.
    """
    same = entry is not None and json.loads(json.dumps(cond)).items() <= entry.items()
    path = out / f"{cond['id']}.npz"
    return same and path.exists() and (key or "delta_hat_1") in np.load(path).files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--all", action="store_true", help="every condition, not only the figure's")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--directions", type=Path, default=Path("results/patches/directions.npz"))
    ap.add_argument("--coarse", action="store_true", help="rays and patch directions at the 1-2-5 sizes only")
    ap.add_argument("--full-state", action="store_true",
                    help="store z_prime on all 32 state channels and skip the first-order rows: what the "
                         "directional curvature of eq. 38 needs (delta_k is the FULL flow state there). "
                         "About a quarter the cost per condition; write it to its own --out.")
    ap.add_argument("--set", choices=sorted(SETS), help="a named condition set instead (e.g. another scene of the task)")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--frame", default="object_t5_step40", help="a study frame in frame_analysis/frames")
    args = ap.parse_args()
    if args.n > NOISE_DRAWS or args.n % args.batch:
        raise SystemExit(f"--n must be at most {NOISE_DRAWS} and a multiple of --batch")

    exact_numerics()
    start_run(args.out, n=args.n, batch=args.batch, checkpoint=args.checkpoint, frame=args.frame)
    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(args.frame))
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    o_norm = image_norm(o)
    c = frame_context(policy, o, args.batch)
    c_layers = layers(c)
    directions, rays = None, frame_rays(policy, scene, clean)

    path = args.out / "clean.npz"
    if not path.exists():
        z, v = clean_trajectory(policy, c, policy.noise(NOISE_DRAWS, NOISE_SEED)[: args.n])
        np.savez(path, z=z.cpu().numpy(), v=v.cpu().numpy())
    clean_run = np.load(path)
    z, v = (torch.as_tensor(clean_run[k], device=policy.device) for k in ("z", "v"))

    meta_path = args.out / "conditions.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    picks = {cid for ids in FLOW_STEP_PICKS.values() for cid in ids}
    conditions = SETS[args.set] if args.set else coarse(FLOW_STEPS) if args.coarse else FLOW_STEPS
    for cond in sorted(conditions, key=lambda c: c["id"] not in picks):
        if (done(meta.get(cond["id"]), cond, args.out, "z_prime" if args.full_state else None)
                or not (args.all or args.set or cond["id"] in picks)):
            continue
        if cond["op"] == "direction":
            if not args.directions.exists():
                print(f"{cond['id']:<20} skipped: no {args.directions}", flush=True)
                continue
            if directions is None:        # loaded at the first patch condition, the last in the run
                directions = load_directions(args.directions)
                sha1 = hashlib.sha1(args.directions.read_bytes()).hexdigest()
            cond = {**cond, "directions_sha1": sha1}
        o_prime = observe_condition(policy, scene, clean, cond, directions, rays)
        du = image_change(o, o_prime)
        if du == 0:                     # below the uint8 step the perturbation leaves o unchanged: o' is o
            print(f"{cond['id']:<20} skipped: ||Delta o|| = 0, the level is below the image quantisation", flush=True)
            continue
        c_prime = frame_context(policy, o_prime, args.batch)
        if args.full_state:
            np.savez(args.out / f"{cond['id']}.npz", z_prime=perturbed_states(policy, c, c_prime, z))
        else:
            np.savez(args.out / f"{cond['id']}.npz", **perturbed_run(policy, c, c_prime, z, v))
        dc = context_change(c_layers, layers(c_prime))
        meta[cond["id"]] = {**cond, "du_norm": du, "du_rel": du / o_norm,
                            "dc_fro": dc["fro"], "dc_fro_rel": dc["fro_rel"], "dc_op": dc["op"]}
        meta_path.write_text(json.dumps(meta, indent=1))
        print(f"{cond['id']:<20} ||Delta o|| {du:8.2f}  ||Delta c||_F {dc['fro']:9.2f}", flush=True)
    scene.close()


if __name__ == "__main__":
    main()
