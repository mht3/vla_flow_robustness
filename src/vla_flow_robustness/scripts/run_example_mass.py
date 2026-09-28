"""The inputs of make_context_mass for an examples run already bounded by run_example_bound (GPU, about 1 minute per
input).

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MUJOCO_GL=egl \
        python -m vla_flow_robustness.scripts.run_example_mass \
        --results results/pi05_libero_finetuned/spatial_t0_step20 --examples context_object_patch_ops_28x28_edge \
        --first global_brightness_dc500

Per input of the examples run (run_example_bound.inputs: the saved perturbed image, or o + level u), in --first order
and then the rest:
  a        executed chunks on run_context_shift's 512 seed-0 draws and run_context_mass's 1536 seed-4 draws, contexts at
           the matched batch, stacked seed 0 then seed 4 as the pooled clean sample is, so row i of both shares its
           flow noise;
  delta    Theorem 1's executed first-order displacement per draw on the T1 draws (run_context_translation's chain),
           whose mean is Corollary 1's translation m.
Gates against the input's run_example_bound row: ||Delta c||_F, T1 = rms(delta) and the W2 of the seed-0 chunks must
reproduce it to 1e-4. Writes <examples run>/mass/<id>.npz (a [2048, 70], delta [128, 70]) and conditions.jsonl; a
rerun resumes.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.apriori import apriori_run
from ..frame_analysis.clouds import frame_context, solve
from ..frame_analysis.context import context_change, layers
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from ..robustness_bound.flow_deviation import rms
from ..robustness_bound.transport import N_EXEC, executed, transport
from .make_context_mass import jsonl
from .run_context_bound import sample_chunks, savez_atomic
from .run_example_bound import inputs
from .run_object_patch_examples import camera_slot
from .runs import start_run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="the frame's results folder")
    ap.add_argument("--examples", required=True, help="the examples run's folder inside --results")
    ap.add_argument("--first", nargs="*", default=(), help="input ids to run before the rest")
    ap.add_argument("--only", nargs="*", default=None, help="run only these input ids")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    args = ap.parse_args()
    folder = args.results / args.examples
    out = folder / "mass"
    shift_run = json.loads((args.results / "context_shift" / "run.json").read_text())
    bound_run = json.loads((args.results / "context_bound" / "run.json").read_text())
    mass_run = json.loads((args.results / "context_mass" / "run.json").read_text())
    run = json.loads((folder / "run.json").read_text())
    batch, t1_draws, zbatch = int(shift_run["batch"]), int(bound_run["t1_draws"]), int(bound_run["batch"])
    if not int(bound_run["t1_batch"]) == batch == int(mass_run["batch"]):
        raise SystemExit("the T1 chain and the seed-4 clouds must run on the matched batch's context")
    if int(json.loads((folder / "bound" / "run.json").read_text())["t1_draws"]) != t1_draws:
        raise SystemExit("the bound run's T1 is not on run_context_bound's draws")
    bound = {r["id"]: r for r in jsonl(folder / "bound" / "conditions.jsonl")}
    examples = json.loads((folder / "examples.json").read_text())
    exact_numerics()
    start_run(out, w2_draws=shift_run["draws"], mass_draws=mass_run["draws"], mass_seed=mass_run["noise_seed"],
              t1_draws=t1_draws, frame=shift_run["frame"], examples=args.examples, checkpoint=args.checkpoint)
    log = out / "conditions.jsonl"
    done = {r["id"] for r in jsonl(log)}
    wanted = [c for c in bound if c in examples and (args.only is None or c in args.only)]
    todo = [c for c in sorted(wanted, key=lambda c: c not in args.first) if c not in done]
    if not todo:
        return

    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(shift_run["frame"]))
    o = policy.observe(scene.batch(scene.render()))
    scene.close()
    slot = camera_slot(o, run["camera"])
    perturbed = inputs(folder, run, o, slot, examples)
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
        o_prime = perturbed(cid)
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
        row = {"id": cid, "family": ref.get("family"), "target_dc": ref["target_dc"], "dc_fro": dc_fro,
               "T1": rms(delta), "m_norm": float(np.linalg.norm(delta.mean(0))),
               "reproduction_gap": max(abs(v) for v in gaps.values())}
        with log.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"{cid}  ||Delta c||_F {dc_fro:.1f}  T1 {row['T1']:.4g}  ||m|| {row['m_norm']:.4g}  reproduction "
              f"{row['reproduction_gap']:.2g}", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
