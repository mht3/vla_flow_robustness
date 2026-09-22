"""Shared-noise action clouds at the study frame (GPU, float32).

    python -m vla_flow_robustness.scripts.run_clouds --out results/perturbation_scale --set perturbation_scale --draws 1024
    python -m vla_flow_robustness.scripts.run_clouds --out results/fields --set showcase --draws 256

Writes clouds/{clean_s0,clean_s1,<id>}.npz (final states z_N [n, 50, 7]); conditions.jsonl with, per condition,
||Delta o|| (du_norm), ||Delta o|| / ||o|| (du_rel), and the context change Delta c = VLM(o') - VLM(o) as its
Frobenius norm (dc_fro), dc_fro / ||c||_F (dc_fro_rel) and its largest per-layer spectral norm (dc_op), plus the
patch (camera, row, col, size) a direction acts on; and inputs/<id>_{agentview,wrist}.png, the policy's 224 x 224
inputs in display orientation. Clean and every condition
use noise seed 0, so rows are shared-noise pairs; clean_s1 (seed 1) gives the unpaired floor. Patch-direction
conditions need --directions (scripts/run_patch_jacobian) and are skipped until it exists. Finished outputs are
skipped, so a rerun completes a run.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..frame_analysis.clouds import frame_context, image_change, image_norm, solve
from ..frame_analysis.conditions import FIELD_SHOWCASE, PERTURBATION_SCALE
from ..frame_analysis.context import context_change, layers
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.observe import observe_condition
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from ..perturbations.camera import CAMERA_NAMES
from ..perturbations.patch_direction import load_directions
from .runs import start_run

SETS = {"perturbation_scale": PERTURBATION_SCALE, "showcase": FIELD_SHOWCASE}


def display_image(img):
    """A policy image [3, H, W] in [-1, 1] -> uint8 [H, W, 3] upright (the tensor is the upright view mirrored)."""
    rgb = ((img.permute(1, 2, 0).float().cpu().numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
    return np.ascontiguousarray(rgb[:, ::-1])


def save_inputs(o, out, stem):
    for cam, slot in zip(CAMERA_NAMES, o.cameras, strict=True):
        Image.fromarray(display_image(o.images[slot][0])).save(out / "inputs" / f"{stem}_{cam}.png")


def cloud_and_context(policy, o, z0, batch):
    """The cloud of o and c = VLM(o) as layers(); the batched context is freed on return."""
    c = frame_context(policy, o, batch)
    return solve(policy, o, z0, batch, c), layers(c)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--set", choices=SETS, default="perturbation_scale")
    ap.add_argument("--ids", default=None, help="comma list restricting the set")
    ap.add_argument("--draws", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--directions", type=Path, default=Path("results/patches/directions.npz"))
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--frame", default="object_t5_step40", help="a study frame in frame_analysis/frames")
    args = ap.parse_args()

    exact_numerics()
    start_run(args.out, draws=args.draws, batch=args.batch, checkpoint=args.checkpoint, frame=args.frame)
    (args.out / "clouds").mkdir(exist_ok=True)
    (args.out / "inputs").mkdir(exist_ok=True)
    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(args.frame))
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    o_norm = image_norm(o)
    save_inputs(o, args.out, "clean")
    z0 = policy.noise(args.draws, 0)
    directions = load_directions(args.directions) if args.directions.exists() else None

    c = frame_context(policy, o, args.batch)
    kv = layers(c)
    for name, seed in (("clean_s0", 0), ("clean_s1", 1)):
        path = args.out / "clouds" / f"{name}.npz"
        if not path.exists():
            np.savez_compressed(path, z=solve(policy, o, policy.noise(args.draws, seed), args.batch, c))
    del c

    log = args.out / "conditions.jsonl"
    done = {json.loads(line)["id"] for line in log.read_text().splitlines()} if log.exists() else set()
    wanted = set(args.ids.split(",")) if args.ids else None
    for cond in SETS[args.set]:
        if cond["id"] in done or (wanted and cond["id"] not in wanted):
            continue
        if cond["op"] == "direction" and directions is None:
            print(f"{cond['id']:<28} skipped: no {args.directions}", flush=True)
            continue
        o_prime = observe_condition(policy, scene, clean, cond, directions)
        z, kv_prime = cloud_and_context(policy, o_prime, z0, args.batch)
        np.savez_compressed(args.out / "clouds" / f"{cond['id']}.npz", z=z)
        save_inputs(o_prime, args.out, cond["id"])
        du = image_change(o, o_prime)
        dc = context_change(kv, kv_prime)
        row = {**cond, "du_norm": du, "du_rel": du / o_norm,
               "dc_fro": dc["fro"], "dc_fro_rel": dc["fro_rel"], "dc_op": dc["op"]}
        if cond["op"] == "direction":
            d = directions[cond["direction"]]
            row["patch"] = {"camera": d["camera"], "row": d["row"], "col": d["col"], "size": int(d["v"].shape[-1])}
        with log.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"{cond['id']:<28} ||Delta o|| {du:8.2f} ({du / o_norm:.2e} rel)  ||Delta c||_F {dc['fro']:9.2f}  "
              f"||Delta c||_op {dc['op']:8.2f}", flush=True)
    scene.close()


if __name__ == "__main__":
    main()
