"""The three-way split of the one-step residual at a study frame (GPU, float32, about 2 min per condition).

    python -m vla_flow_robustness.scripts.run_flow_residuals --out results/flow_residuals \
        --clean results/flow_steps/clean.npz

Measures e^zz_k, e^cc_k and e^zc_k of the paper's eqs. 67-69 (frame_analysis/flow_residuals) per flow step and
draw, together with the one-step residual e_k they sum to. It reuses the clean trajectory of a finished
run_flow_steps rather than sampling again, and writes <id>.npz per condition plus conditions.json with ||Delta o||
and the context-change norms, the way run_flow_steps does. A rerun completes an unfinished run.

Each check can be switched off: --no-state drops e^zz, --no-cross drops e^zc, --no-context drops e^cc. All are on by
default; every stored row records which were enabled, and collect_figure_data refuses to mix rows that disagree,
so a partial run can never be read as a whole one. Only e^zz and e^zc need the perturbed-state evaluations, so
--no-state --no-cross reduces the pass to the context term alone at about a third of the cost.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.clouds import frame_context, image_change, image_norm
from ..frame_analysis.conditions import RESIDUAL_CONDITIONS, SETS
from ..frame_analysis.context import context_change, layers
from ..frame_analysis.flow_residuals import residual_run
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.observe import frame_rays, observe_condition
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from ..perturbations.patch_direction import load_directions
from .runs import start_run

CHECKS = ("state", "context", "cross")          # e^zz, e^cc, e^zc


def enabled_checks(args):
    return tuple(name for name in CHECKS if getattr(args, name))


def done(entry, cond, checks, out):
    """Finished when the stored entry holds the same definition and checks, and its npz is present."""
    same = entry is not None and json.loads(json.dumps(cond)).items() <= entry.items()
    return same and entry.get("checks") == list(checks) and (out / f"{cond['id']}.npz").exists()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--clean", type=Path, required=True, help="clean.npz of a finished run_flow_steps")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--directions", type=Path, default=Path("results/patches/directions.npz"))
    ap.add_argument("--set", choices=sorted(SETS), help="a named condition set instead (e.g. another scene of the task)")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--frame", default="object_t5_step40", help="a study frame in frame_analysis/frames")
    ap.add_argument("--rays", action="store_true",
                    help="keep the ray conditions of --set instead of dropping them. The rays are the ONLY "
                         "conditions run_direction_gap gives a joint curvature constant M_flow to, so without "
                         "this flag no condition anywhere carries both a measured e_k and the constant that "
                         "eqs. 47-49 claim bounds it, and the claim cannot be checked against a measurement.")
    for name in CHECKS:
        ap.add_argument(f"--no-{name}", dest=name, action="store_false", help=f"skip the {name} residual")
    args = ap.parse_args()
    checks = enabled_checks(args)
    if not checks:
        raise SystemExit("every check is switched off; nothing to measure")

    exact_numerics()
    start_run(args.out, n=args.n, batch=args.batch, checkpoint=args.checkpoint, frame=args.frame,
              clean=args.clean, checks=checks)
    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(args.frame))
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    o_norm = image_norm(o)
    c = frame_context(policy, o, args.batch)
    c_layers = layers(c)
    directions, rays = None, frame_rays(policy, scene, clean)

    stored = np.load(args.clean)
    if stored["z"].shape[1] < args.n:
        raise SystemExit(f"{args.clean} holds {stored['z'].shape[1]} draws, fewer than --n {args.n}")
    z, v = (torch.as_tensor(stored[k][:, : args.n], device=policy.device) for k in ("z", "v"))
    print(f"checks {', '.join(checks)}  draws {args.n}", flush=True)

    meta_path = args.out / "conditions.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if args.set:
        wanted = [c for c in SETS[args.set] if not c.get("control") and (args.rays or c["op"] != "ray")]
    else:
        wanted = RESIDUAL_CONDITIONS
    for cond in wanted:
        if done(meta.get(cond["id"]), cond, checks, args.out):
            continue
        if cond["op"] == "direction":
            if not args.directions.exists():
                print(f"{cond['id']:<20} skipped: no {args.directions}", flush=True)
                continue
            if directions is None:
                directions = load_directions(args.directions)
                sha1 = hashlib.sha1(args.directions.read_bytes()).hexdigest()
            cond = {**cond, "directions_sha1": sha1}
        o_prime = observe_condition(policy, scene, clean, cond, directions, rays)
        du = image_change(o, o_prime)
        if du == 0:
            print(f"{cond['id']:<20} skipped: ||Delta o|| = 0, the level is below the image quantisation", flush=True)
            continue
        c_prime = frame_context(policy, o_prime, args.batch)
        run = residual_run(policy, c, c_prime, z, v, checks)
        if len(checks) == 3 and not meta:        # prove e^zz + e^cc + e^zc = e_k once, on the first condition
            gap = np.abs(run["e_zz"] + run["e_cc"] + run["e_zc"] - run["e_k"]).max()
            scale = np.abs(run["e_k"]).max()
            print(f"identity check: max |sum - e_k| = {gap:.3e} against |e_k| <= {scale:.3e}", flush=True)
            if gap > 1e-4 * max(scale, 1e-12):
                raise SystemExit("the three residuals do not sum to e_k; the split is wrong")
        np.savez(args.out / f"{cond['id']}.npz", **run)          # the 7-dim terms and the full-state norms
        dc = context_change(c_layers, layers(c_prime))
        meta[cond["id"]] = {**cond, "checks": list(checks), "du_norm": du, "du_rel": du / o_norm,
                            "dc_fro": dc["fro"], "dc_fro_rel": dc["fro_rel"], "dc_op": dc["op"]}
        meta_path.write_text(json.dumps(meta, indent=1))
        print(f"{cond['id']:<20} ||Delta o|| {du:8.2f}  ||Delta c||_F {dc['fro']:9.2f}", flush=True)
    scene.close()


if __name__ == "__main__":
    main()
