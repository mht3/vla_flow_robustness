"""The inputs of make_context_mass for run_object_patch_examples' object patch, at every level run_object_patch_bound
bounded (GPU, about 1 minute per level).

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MUJOCO_GL=egl \
        python -m vla_flow_robustness.scripts.run_object_patch_mass \
        --results results/pi05_libero_finetuned/spatial_t0_step20

Per level:
  a        executed chunks on run_context_shift's 512 seed-0 draws and run_context_mass's 1536 seed-4 draws, contexts at
           the matched batch, stacked seed 0 then seed 4 as the pooled clean sample is, so row i of both shares its
           flow noise;
  delta    Theorem 1's executed first-order displacement per draw on the T1 draws (run_context_translation's chain),
           whose mean is Corollary 1's translation m.
Gates against the bound run: ||Delta c||_F, T1 = rms(delta) and the W2 of the seed-0 chunks must reproduce it to 1e-4.
Writes <results>/<examples run>/mass/<id>.npz (a [2048, 70], delta [128, 70]) and conditions.jsonl; a rerun resumes.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.apriori import apriori_run
from ..frame_analysis.clouds import frame_context, solve
from ..frame_analysis.context import context_change, layers
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from ..perturbations.image_direction import apply_image_direction
from ..perturbations.object_patch import noise_direction
from ..robustness_bound.flow_deviation import rms
from ..robustness_bound.transport import N_EXEC, executed, transport
from .make_context_mass import jsonl
from .run_context_bound import sample_chunks, savez_atomic
from .run_object_patch_examples import open_frame, out_name
from .runs import start_run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="the frame's results folder")
    ap.add_argument("--size", type=int, default=28, help="the examples run's patch side in pixels")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    args = ap.parse_args()
    patch_dir = args.results / out_name(args.size)
    out = patch_dir / "mass"
    shift_run = json.loads((args.results / "context_shift" / "run.json").read_text())
    bound_run = json.loads((args.results / "context_bound" / "run.json").read_text())
    mass_run = json.loads((args.results / "context_mass" / "run.json").read_text())
    patch_run = json.loads((patch_dir / "run.json").read_text())
    batch, t1_draws, zbatch = int(shift_run["batch"]), int(bound_run["t1_draws"]), int(bound_run["batch"])
    if not int(bound_run["t1_batch"]) == batch == int(mass_run["batch"]):
        raise SystemExit("the T1 chain and the seed-4 clouds must run on the matched batch's context")
    bound = {r["id"]: r for r in jsonl(patch_dir / "bound" / "conditions.jsonl")}
    if int(json.loads((patch_dir / "bound" / "run.json").read_text())["t1_draws"]) != t1_draws:
        raise SystemExit("the bound run's T1 is not on run_context_bound's draws")
    examples = json.loads((patch_dir / "examples.json").read_text())
    exact_numerics()
    start_run(out, w2_draws=shift_run["draws"], mass_draws=mass_run["draws"], mass_seed=mass_run["noise_seed"],
              t1_draws=t1_draws, frame=shift_run["frame"], target=patch_run["target"], checkpoint=args.checkpoint)
    log = out / "conditions.jsonl"
    done = {r["id"] for r in jsonl(log)}
    todo = [cid for cid in sorted(bound, key=lambda c: bound[c]["target_dc"]) if cid not in done]
    if not todo:
        return

    policy = load_policy(args.checkpoint)
    o, slot, _, _ = open_frame(policy, shift_run["frame"], patch_run["target"], patch_run["camera"])
    u = noise_direction(o, slot, np.load(patch_dir / "patch.npz")["region"], int(patch_run["noise_seed"]))
    with torch.no_grad():
        z0 = policy.noise(int(shift_run["draws"]), 0)
        z4 = policy.noise(int(mass_run["draws"]), int(mass_run["noise_seed"]))
        c = frame_context(policy, o, batch)
        kv = layers(c)
        cz = frame_context(policy, o, zbatch)
        z = sample_chunks(policy, cz, z0[:t1_draws], zbatch)            # run_context_bound's clean trajectories
        del cz
    a_clean = np.load(args.results / "context_shift" / "clouds" / "clean.npz")["a"].astype(np.float64)
    for cid in todo:
        ref = bound[cid]
        o_prime = apply_image_direction(o, u, examples[cid]["level"])
        with torch.no_grad():
            c_prime = frame_context(policy, o_prime, batch)
            dc_fro = context_change(kv, layers(c_prime))["fro"]
            dc = tuple(t[:1].contiguous() for t in c.change(c_prime))
            a0 = executed(solve(policy, o_prime, z0, batch, c_prime))
            a4 = executed(solve(policy, o_prime, z4, batch, c_prime))
            del c_prime
        first = apriori_run(policy, c, dc, z)                               # numpy [N+1, draws, chunk, 7]
        delta = first[-1][:, :N_EXEC].reshape(first.shape[1], -1).astype(np.float64)       # [draws, 70]
        gaps = {"dc_fro": dc_fro / ref["dc_fro"] - 1, "T1": rms(delta) / ref["T1"] - 1,
                "w2": float(transport(a_clean, a0)["W2"]) / ref["w2"] - 1}
        if max(abs(v) for v in gaps.values()) > 1e-4:
            raise SystemExit(f"{cid}: does not reproduce the bound run: {gaps}")
        savez_atomic(out / f"{cid}.npz", a=np.vstack([a0, a4]).astype(np.float32), delta=delta.astype(np.float32))
        row = {"id": cid, "k": ref["k"], "dc_fro": dc_fro, "T1": rms(delta),
               "m_norm": float(np.linalg.norm(delta.mean(0))),
               "reproduction_gap": max(abs(v) for v in gaps.values())}
        with log.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"{cid}  ||Delta c||_F {dc_fro:.1f}  T1 {row['T1']:.4g}  ||m|| {row['m_norm']:.4g}  reproduction "
              f"{row['reproduction_gap']:.2g}", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
