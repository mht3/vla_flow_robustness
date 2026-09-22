"""How much of the context change the backbone's linearization misses, at a study frame (GPU, about 2 s per condition).

    python -m vla_flow_robustness.scripts.run_context_error --out results/context_error

The a-posteriori quantities of the paper's eqs. 62-63: the exact Delta c = VLM(o') - VLM(o), the estimate
Delta c-hat = J_VLM Delta o of frame_analysis/apriori, and the residual e_c = Delta c - Delta c-hat, as Frobenius
norms over the valid prefix tokens, with the cosine between Delta c and Delta c-hat. This script evaluates VLM(o'),
so nothing it writes is a priori; it shares no file with run_apriori. Writes context_error.json, one entry per
condition; a rerun completes it.

With --clean (the clean.npz of run_flow_steps) it also writes forcing/<condition>.npz: ||J^c_k Delta c|| and the
full-state ||delta_hat_k|| of row 1 (the first-order trajectory driven by the exact Delta c), [N, draws] and
[N+1, draws] for the first --draws draws (those of run_operator_norms), what the envelope of the bound carries when
Delta c is known exactly. That is the "bound with true Delta c" of the figures; a triangle bound
||J^c_k Delta c-hat|| + ||J^c_k|| ||e_c|| would charge e_c the worst-case gain the counterfactual is meant to remove.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.apriori import context_tangent, forcing_norms, image_tangent
from ..frame_analysis.clouds import frame_context, image_change
from ..frame_analysis.conditions import FLOW_STEPS, SETS, coarse
from ..frame_analysis.context import layers
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.observe import frame_rays, observe_condition
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from ..perturbations.patch_direction import load_directions
from .runs import start_run


def flat(pairs):
    """The (K_l, V_l) matrices of frame_analysis/context.layers as one float64 vector."""
    return torch.cat([m.flatten() for pair in pairs for m in pair])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--directions", type=Path, default=Path("results/patches/directions.npz"))
    ap.add_argument("--coarse", action="store_true", help="rays and patch directions at the 1-2-5 sizes only")
    ap.add_argument("--set", choices=sorted(SETS), help="a named condition set instead (e.g. another scene of the task)")
    ap.add_argument("--clean", type=Path, help="clean.npz of run_flow_steps: also write the exact context forcing")
    ap.add_argument("--draws", type=int, default=64, help="draws of the forcing, the first ones (run_operator_norms)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--frame", default="object_t5_step40", help="a study frame in frame_analysis/frames")
    args = ap.parse_args()

    exact_numerics()
    start_run(args.out, checkpoint=args.checkpoint, frame=args.frame)
    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(args.frame))
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    c1 = frame_context(policy, o, 1)                # the attention kernel and batch of context_tangent
    c_flat = flat(layers(c1))
    directions, rays = None, frame_rays(policy, scene, clean)
    forcing = args.out / "forcing"
    if args.clean is not None:
        forcing.mkdir(exist_ok=True)
        z = torch.as_tensor(np.load(args.clean)["z"][:, : args.draws], device=policy.device)
        c_batch = frame_context(policy, o, args.batch)

    path = args.out / "context_error.json"
    rows = json.loads(path.read_text()) if path.exists() else {}
    for cond in SETS[args.set] if args.set else coarse(FLOW_STEPS) if args.coarse else FLOW_STEPS:
        if (json.loads(json.dumps(cond)).items() <= rows.get(cond["id"], {}).items()
                and (args.clean is None or ((forcing / f"{cond['id']}.npz").exists()
                                            and "first_order_norm" in np.load(forcing / f"{cond['id']}.npz").files))):
            continue
        if cond["op"] == "direction":
            if not args.directions.exists():
                continue
            if directions is None:
                directions = load_directions(args.directions)
                sha1 = hashlib.sha1(args.directions.read_bytes()).hexdigest()
            cond = {**cond, "directions_sha1": sha1}
        o_prime = observe_condition(policy, scene, clean, cond, directions, rays)
        du = image_change(o, o_prime)
        if du == 0:
            continue
        c_prime = frame_context(policy, o_prime, 1)
        dc = flat(layers(c_prime)) - c_flat
        if args.clean is not None:
            g, first = forcing_norms(policy, c_batch, c1.change(c_prime), z)
            np.savez(forcing / f"{cond['id']}.npz", forcing_norm=g, first_order_norm=first)
        dc_hat = flat(layers(c1.with_tensors(context_tangent(policy, o, image_tangent(o, o_prime)))))
        e_c = dc - dc_hat
        rows[cond["id"]] = {**cond, "du_norm": du, "dc_fro": float(dc.norm()), "dc_hat_fro": float(dc_hat.norm()),
                            "e_c_fro": float(e_c.norm()), "cos": float(dc @ dc_hat / (dc.norm() * dc_hat.norm()))}
        path.write_text(json.dumps(rows, indent=1))
        r = rows[cond["id"]]
        print(f"{cond['id']:<22} ||Delta o|| {du:9.3f}  ||e_c|| / ||Delta c|| {r['e_c_fro'] / r['dc_fro']:7.4f}"
              f"  cos {r['cos']:.4f}", flush=True)
    scene.close()


if __name__ == "__main__":
    main()
