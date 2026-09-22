"""The a-priori first-order term of the bound at a study frame (GPU, float32; about 40 s per computed row).

    python -m vla_flow_robustness.scripts.run_apriori --out results/apriori --clean results/flow_steps/clean.npz

Section 4.2 of the paper: the context displacement is estimated as Delta c-hat = J_VLM Delta o from the clean
observation and the known image change, and row 0 of the first-order trajectory (frame_analysis/apriori) runs along
the clean flow states. This script never evaluates the backbone at the perturbed observation: o' enters only through
the image difference o' - o, so everything it writes is available before the perturbed observation is passed
through the model (tests/test_apriori.py holds it to that).

Row 0 is linear in Delta o, so a ray or a patch direction is computed once, for its unit direction u, and each of
its sizes s is that row times s for as long as the clip leaves o + s u alone ("scaled": true in conditions.json).
Sizes the clip shortens, and the 8-bit operators, are computed from their own o' - o. That is about 60 computed
rows per frame rather than 179.

It reuses the clean trajectory of a finished run_flow_steps, so its draws pair with every other run. Writes <id>.npz
per condition (delta_hat_prior, the 7 real action dims; forcing_norm, ||J^c_k Delta c-hat|| per step for the
first --envelope-draws draws, which the nonlinear slack needs) and conditions.json with ||Delta o|| and ||Delta c-hat||_F
on the valid prefix tokens. A rerun completes an unfinished run.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.apriori import apriori_run, context_tangent, forcing_norms, image_tangent
from ..frame_analysis.clouds import frame_context, image_change, image_norm
from ..frame_analysis.conditions import FLOW_STEPS, SETS, coarse
from ..frame_analysis.context import layers
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.observe import frame_rays, observe_condition
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from ..perturbations.patch_direction import load_directions, patch_view
from .runs import start_run


def done(entry, cond, out):
    same = entry is not None and json.loads(json.dumps(cond)).items() <= entry.items()
    return same and (out / f"{cond['id']}.npz").exists()


def tangent_norm(c1, dc_hat):
    """||Delta c-hat||_F over the valid prefix tokens, the norm frame_analysis/context reports for Delta c."""
    return float(sum((m.double() ** 2).sum() for pair in layers(c1.with_tensors(dc_hat)) for m in pair) ** 0.5)


def unit_direction(o, cond, directions, rays):
    """The unit direction u a ray or a patch condition scales, one image per camera slot of o; None for the 8-bit
    operators, which are not a direction times a size."""
    if cond["op"] == "ray":
        return tuple(rays[cond["ray"]][slot] for slot in o.cameras)
    if cond["op"] == "direction":
        d = directions[cond["direction"]]
        images = {slot: torch.zeros_like(o.images[slot]) for slot in o.cameras}
        patch_view(images[d["camera"]], d).copy_(torch.as_tensor(d["v"], dtype=o.images[d["camera"]].dtype))
        return tuple(images[slot] for slot in o.cameras)
    return None


def unclipped(o, u, size):
    """Whether o + size * u stays inside [-1, 1], so the clip is idle and o' - o is size * u."""
    return all(bool(((o.images[slot] + size * du).abs() <= 1).all()) for slot, du in zip(o.cameras, u, strict=True))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--clean", type=Path, required=True, help="clean.npz of a finished run_flow_steps")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--envelope-draws", type=int, default=64, help="draws the forcing norms of the slack are kept for")
    ap.add_argument("--directions", type=Path, default=Path("results/patches/directions.npz"))
    ap.add_argument("--coarse", action="store_true", help="rays and patch directions at the 1-2-5 sizes only")
    ap.add_argument("--set", choices=sorted(SETS), help="a named condition set instead (e.g. the extra rays)")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--frame", default="object_t5_step40", help="a study frame in frame_analysis/frames")
    args = ap.parse_args()

    exact_numerics()
    start_run(args.out, n=args.n, batch=args.batch, checkpoint=args.checkpoint, frame=args.frame, clean=args.clean,
              envelope_draws=args.envelope_draws)
    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(args.frame))
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    o_norm = image_norm(o)
    c = frame_context(policy, o, args.batch)
    with torch.no_grad():
        c1 = policy.context(o)                      # batch 1, the layout Delta c-hat is measured in
    directions, rays = None, frame_rays(policy, scene, clean)

    stored = np.load(args.clean)["z"]
    if stored.shape[1] < args.n:
        raise SystemExit(f"{args.clean} holds {stored.shape[1]} draws, fewer than --n {args.n}")
    z = torch.as_tensor(stored[:, : args.n], device=policy.device)

    def row(tangent):
        """Row 0, ||Delta c-hat||_F and the per-step forcing norms ||J^c_k Delta c-hat|| of one image tangent."""
        dc_hat = context_tangent(policy, o, tangent)
        norm = tangent_norm(c1, dc_hat)
        if not math.isfinite(norm) or norm == 0:
            raise SystemExit(f"Delta c-hat has norm {norm}: the tangent is zero or the jvp failed")
        return apriori_run(policy, c, dc_hat, z), norm, forcing_norms(policy, c, dc_hat, z[:, : args.envelope_draws])[0]

    units = {}                                      # direction -> (its row, its ||Delta c-hat||_F), computed once
    meta_path = args.out / "conditions.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    for cond in SETS[args.set] if args.set else coarse(FLOW_STEPS) if args.coarse else FLOW_STEPS:
        if done(meta.get(cond["id"]), cond, args.out):
            continue
        if cond["op"] == "direction":
            if not args.directions.exists():
                print(f"{cond['id']:<22} skipped: no {args.directions}", flush=True)
                continue
            if directions is None:
                directions = load_directions(args.directions)
                sha1 = hashlib.sha1(args.directions.read_bytes()).hexdigest()
            cond = {**cond, "directions_sha1": sha1}
        o_prime = observe_condition(policy, scene, clean, cond, directions, rays)      # the image o', never VLM(o')
        du = image_change(o, o_prime)
        if du == 0:
            print(f"{cond['id']:<22} skipped: ||Delta o|| = 0, the level is below the image quantisation", flush=True)
            continue
        u = unit_direction(o, cond, directions, rays)
        tangent = image_tangent(o, o_prime)
        scaled = u is not None and unclipped(o, u, cond["level"]) and float(torch.sqrt(sum(
            ((dt - cond["level"] * du_) ** 2).sum() for dt, du_ in zip(tangent, u, strict=True)))) <= 2e-5
        if scaled:                              # o' - o is level * u up to the rounding of the addition
            key = (cond["op"], cond.get("ray", cond.get("direction")))
            if key not in units:
                units[key] = row(u)
            delta_hat, dc_fro, forcing = (cond["level"] * x for x in units[key])
        else:
            delta_hat, dc_fro, forcing = row(tangent)
        np.savez(args.out / f"{cond['id']}.npz", delta_hat_prior=delta_hat.astype(np.float32),
                 forcing_norm=forcing.astype(np.float32))
        meta[cond["id"]] = {**cond, "du_norm": du, "du_rel": du / o_norm, "dc_hat_fro": dc_fro, "scaled": scaled}
        meta_path.write_text(json.dumps(meta, indent=1))
        print(f"{cond['id']:<22} ||Delta o|| {du:9.3f}  ||Delta c-hat||_F {dc_fro:10.3f}"
              f"{'  (scaled)' if scaled else ''}", flush=True)
    scene.close()


if __name__ == "__main__":
    main()
