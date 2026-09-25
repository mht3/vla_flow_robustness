"""Theorem 1's curvature, worst case over the flow-state deviation delta_k with the context change KNOWN (GPU).

    python -m vla_flow_robustness.scripts.run_context_worst_delta \
        --out results/pi05_libero_finetuned/spatial_t0_step20/context_worst_delta \
        --bound results/pi05_libero_finetuned/spatial_t0_step20/context_bound \
        --predicted results/pi05_libero_finetuned/spatial_t0_step20/context_curvature_5pt

The one-step residual of Theorem 1 is bounded by grad^2 u[x, x] at x = [delta_k; Delta c]. By blocks,

    ||grad^2 u[x, x]|| <= A_k + 2 B_k ||delta_k|| + C_k ||delta_k||^2,
    A_k = sup_s ||H_cc[Delta c, Delta c]||      at (z_k, c + s Delta c), s on S_GRID  (directional: Delta c is known)
    B_k = ||Delta c|| ||H_zc[., Delta c-hat]||_op  at the clean point            (worst case over delta_k)
    C_k = ||H_zz||_op                            at the clean point            (worst case over delta_k; once)

so no direction of delta_k is used at all -- neither realized nor predicted. make_context_bound runs the envelope
r_{k+1} = ||J^z_k|| r_k + ||J^c_k Delta c|| + (h/2)(A_k + 2 B_k r_k + C_k r_k^2) and T3 with it, on the predicted run's
clean norms and drive (the same 16 draws). A_k is on those 16 draws; B_k, the costly one, on the first --b-draws of
them (power iteration on L^T L, forward-over-reverse at batch --b-batch), and enters as its per-step max over them;
C_k is on all 16. All are power iterations from below except A_k, which is the directional probe. The contexts, z_0 and
batches are run_context_bound's; ||Delta c||_F must reproduce its value to 1e-4, and at flow step 0, where the
predicted segment is [0; Delta c] at z_0, A_0 / ||Delta c||^2 must reproduce the predicted run's M_0 to 1e-3.

Writes C.npz, <id>.npz (A [N, draws], B [N, b_draws]) and conditions.jsonl. A rerun resumes.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.clouds import frame_context
from ..frame_analysis.context import context_change, layers
from ..frame_analysis.curvature import (
    joint_flow_curvature,
    masked_context,
    mixed_block_norm,
    row_norm,
    state_block_curvature,
)
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.observe import frame_rays
from ..models import exact_numerics, load_policy
from ..perturbations.image_direction import apply_image_direction
from .run_context_bound import sample_chunks, savez_atomic
from .runs import start_run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bound", type=Path, required=True, help="run_context_bound's folder: its plan and layout")
    ap.add_argument("--predicted", type=Path, required=True, help="run_context_curvature's default (16 draws) folder")
    ap.add_argument("--draws", type=int, default=16)
    ap.add_argument("--b-draws", type=int, default=4)
    ap.add_argument("--b-batch", type=int, default=4, help="batch of the forward-over-reverse probes")
    ap.add_argument("--b-iters", type=int, default=8)
    ap.add_argument("--first", type=int, nargs="*", default=(), help="grid indices k to run first")
    ap.add_argument("--only", nargs="*", default=None, help="run only these condition ids (a timing probe)")
    args = ap.parse_args()
    run = json.loads((args.bound / "run.json").read_text())
    matched = Path(run["matched"])
    batch = int(run["batch"])
    matched_run = json.loads((matched / "run.json").read_text())
    matched_draws, matched_batch = int(matched_run["draws"]), int(matched_run["batch"])
    if args.draws % batch or args.b_draws % args.b_batch or args.b_draws > args.draws:
        raise SystemExit("--draws must be a multiple of the batch, --b-draws of --b-batch and at most --draws")
    plan = [p for p in json.loads((matched / "targets.json").read_text())["plan"] if not p["control"]]
    if args.only is not None:
        plan = [p for p in plan if p["id"] in args.only]
    plan.sort(key=lambda p: p["k"] not in args.first)
    bounds = {json.loads(line)["id"]: json.loads(line)
              for line in (args.bound / "conditions.jsonl").read_text().splitlines()}

    exact_numerics()
    start_run(args.out, bound=str(args.bound.resolve()), predicted=str(args.predicted.resolve()), draws=args.draws,
              b_draws=args.b_draws, b_batch=args.b_batch, b_iters=args.b_iters, checkpoint=run["checkpoint"],
              frame=run["frame"])
    policy = load_policy(run["checkpoint"])
    scene = FrameScene(StudyFrame.load(run["frame"]))
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    rays = frame_rays(policy, scene, clean)
    scene.close()

    c = frame_context(policy, o, batch)                             # the directional probe, as in the other runs
    cb = frame_context(policy, o, args.b_batch)                     # the forward-over-reverse probes
    cm = frame_context(policy, o, matched_batch)                    # Delta c on the matched run's kernel path
    kv_m = layers(cm)
    z = sample_chunks(policy, c, policy.noise(matched_draws, 0)[: args.draws], batch)

    c_path = args.out / "C.npz"
    if not c_path.exists():
        start = time.time()
        savez_atomic(c_path, C=state_block_curvature(policy, cb, z).astype(np.float64))
        torch.cuda.empty_cache()
        print(f"||H_zz||_op on {args.draws} draws ({time.time() - start:.0f} s)", flush=True)
    C = np.load(c_path)["C"]
    print(f"||H_zz||_op per step, median over draws: {np.round(np.median(C, 1), 4).tolist()}", flush=True)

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
        ref = bounds[cond["id"]]
        o_prime = apply_image_direction(o, rays[cond["family"]], cond["level"])
        cm_prime = frame_context(policy, o_prime, matched_batch)
        dc = tuple(t[:1].contiguous() for t in cm.change(cm_prime))
        dc_fro = context_change(kv_m, layers(cm_prime))["fro"]
        del cm_prime
        if abs(dc_fro / ref["dc_fro"] - 1) > 1e-4:
            raise SystemExit(f"{cond['id']}: ||Delta c||_F {dc_fro:.8g} does not reproduce {ref['dc_fro']:.8g}")
        rho = float(row_norm(masked_context(c, dc))[0])                  # ||Delta c|| on the valid tokens
        a_unit = joint_flow_curvature(policy, c, z, torch.zeros_like(z), dc)          # along [0; Delta c-hat]
        m0 = np.load(args.predicted / f"{cond['id']}.npz")["M_profile"].max(0)[0, : args.draws]
        k0_gap = float(np.max(np.abs(a_unit[0] / m0 - 1)))
        if k0_gap > 1e-3:
            raise SystemExit(f"{cond['id']}: at k = 0 A / ||Delta c||^2 differs from the predicted M_0 by {k0_gap:.3g}")
        b_unit = mixed_block_norm(policy, cb, z[:, : args.b_draws], dc, iters=args.b_iters)
        A, B = a_unit * rho**2, b_unit * rho
        savez_atomic(args.out / f"{cond['id']}.npz", A=A.astype(np.float64), B=B.astype(np.float64))
        row = {"id": cond["id"], "family": cond["family"], "k": cond["k"], "dc_fro": dc_fro, "rho_masked": rho,
               "k0_gap": k0_gap, "A_median": float(np.median(A)), "B_median": float(np.median(B)),
               "seconds": round(time.time() - start, 1)}
        with log.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"{cond['id']:<26} ||dc||_F {dc_fro:9.4g} (masked {rho:9.4g})  A {row['A_median']:.3g}  "
              f"B {row['B_median']:.3g}  ({row['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
