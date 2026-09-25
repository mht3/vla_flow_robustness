"""More executed chunks at run_context_shift's matched ||Delta c||_F points, for the Monte Carlo Q(A_τ) (GPU).

    python -m vla_flow_robustness.scripts.run_context_mass \
        --out results/pi05_libero_finetuned/spatial_t0_step20/context_mass \
        --matched results/pi05_libero_finetuned/spatial_t0_step20/context_shift --frame spatial_t0_step20

Per condition of the --matched run's plan (controls excepted) --draws executed chunks from noise seed 4, a stream no
other run uses (run_context_shift draws seeds 0 and 1, run_flow_steps 2, run_calibration 3), and the same number of
clean chunks from that seed once. Together with the matched run's own clouds (seed 0) they make the perturbed sample
Q(A_τ) is counted on and the clean sample Theorem 2's margins are read from: 512 + 1536 = 2048 of each by default.

Delta c comes from contexts at the matched run's batch, and ||Delta c||_F must reproduce the matched value to 1e-3,
so both clouds of a condition are drawn under one context change.

Writes clouds/clean.npz, clouds/<id>.npz (executed chunks [draws, 70]) and conditions.jsonl. A rerun resumes.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.clouds import frame_context, solve
from ..frame_analysis.context import context_change, layers
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.observe import frame_rays
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from ..perturbations.image_direction import apply_image_direction
from ..robustness_bound.transport import executed
from .runs import start_run

NOISE_SEED = 4


def savez_atomic(path, **arrays):
    """A kill mid-write leaves a .tmp file, never a torn cloud that resume would then skip."""
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--matched", type=Path, required=True, help="the run_context_shift folder whose plan this extends")
    ap.add_argument("--draws", type=int, default=1536)
    ap.add_argument("--first", type=int, nargs="*", default=(),
                    help="grid indices k to run first (the table's and the overlap figure's points)")
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--frame", default="spatial_t0_step20")
    args = ap.parse_args()

    run = json.loads((args.matched / "run.json").read_text())
    batch = int(run["batch"])
    plan = [c for c in json.loads((args.matched / "targets.json").read_text())["plan"] if not c["control"]]
    plan.sort(key=lambda c: c["k"] not in args.first)                     # stable: plan order otherwise
    measured = {json.loads(line)["id"]: json.loads(line) for line in
                (args.matched / "conditions.jsonl").read_text().splitlines()}

    exact_numerics()
    start_run(args.out, draws=args.draws, noise_seed=NOISE_SEED, batch=batch, matched=str(args.matched.resolve()),
              checkpoint=args.checkpoint, frame=args.frame)
    (args.out / "clouds").mkdir(exist_ok=True)
    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(args.frame))
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    rays = frame_rays(policy, scene, clean)

    z0 = policy.noise(args.draws, NOISE_SEED)
    c = frame_context(policy, o, batch)
    kv = layers(c)
    # the pooled clean sample is one P only if this process reproduces the matched run's seed-0 clean chunks
    first = executed(solve(policy, o, policy.noise(512, 0)[:batch], batch, c))
    gap = float(np.abs(first - np.load(args.matched / "clouds" / "clean.npz")["a"][:batch]).max())
    if gap > 1e-3:
        raise SystemExit(f"the seed-0 clean chunks differ from the matched run's by {gap:.3g}")
    print(f"seed-0 clean chunks reproduce the matched run's to {gap:.3g}", flush=True)
    if not (args.out / "clouds" / "clean.npz").exists():
        a = executed(solve(policy, o, z0, batch, c))
        savez_atomic(args.out / "clouds" / "clean.npz", a=a.astype(np.float32))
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
        c_prime = frame_context(policy, o_prime, batch)
        dc_fro = context_change(kv, layers(c_prime))["fro"]
        ref = measured[cond["id"]]["dc_fro"]
        if abs(dc_fro / ref - 1) > 1e-3:
            raise SystemExit(f"{cond['id']}: ||Delta c||_F {dc_fro:.6g} does not reproduce the matched {ref:.6g}")
        a_prime = executed(solve(policy, o_prime, z0, batch, c_prime))
        del c_prime
        savez_atomic(args.out / "clouds" / f"{cond['id']}.npz", a=a_prime.astype(np.float32))
        with log.open("a") as fh:
            fh.write(json.dumps({"id": cond["id"], "family": cond["family"], "k": cond["k"], "dc_fro": dc_fro,
                                 "dc_fro_matched": ref, "draws": args.draws,
                                 "seconds": round(time.time() - start, 1)}) + "\n")
        print(f"{cond['id']:<26} ||dc||_F {dc_fro:9.4g} (matched {ref:9.4g})  {args.draws} draws  "
              f"({time.time() - start:.1f} s)", flush=True)
    scene.close()


if __name__ == "__main__":
    main()
