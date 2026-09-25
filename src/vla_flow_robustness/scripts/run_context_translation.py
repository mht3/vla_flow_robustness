"""Theorem 1's predicted translation at run_context_bound's points: the per-draw first-order displacement (GPU).

    python -m vla_flow_robustness.scripts.run_context_translation \
        --out results/pi05_libero_finetuned/spatial_t0_step20/context_translation \
        --bound results/pi05_libero_finetuned/spatial_t0_step20/context_bound

Corollary 1 (probability bound after translation) reads Theorem 2 at the translated clean samples a + m with the
residual budget b, where

    delta(z_0) = sum_l S T_{N,l+1} J^c_l Delta c        the executed first-order displacement of one draw,
    m = E[delta],   b = (E ||delta||^2 - ||m||^2)^(1/2) + T3,

and T1 = (E ||delta||^2)^(1/2), T3 are run_context_bound's (known Delta c). run_context_bound keeps only T1; this run
repeats the same chain on the same draws (its z_0, contexts and batches, read from its run.json) and keeps delta
itself, [draws, 70] per condition, so m and the residual come from the draws T1 is estimated on. The recomputed T1
and ||Delta c||_F must reproduce run_context_bound's to 1e-4 (the gap is recorded; the same kernels give 0).

Writes delta/<id>.npz and conditions.jsonl (T1, ||m||, the residual RMS). A rerun resumes.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..frame_analysis.apriori import apriori_run
from ..frame_analysis.clouds import frame_context
from ..frame_analysis.context import context_change, layers
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.observe import frame_rays
from ..models import exact_numerics, load_policy
from ..perturbations.image_direction import apply_image_direction
from ..robustness_bound.flow_deviation import rms
from ..robustness_bound.transport import N_EXEC
from .run_context_bound import sample_chunks, savez_atomic
from .runs import start_run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bound", type=Path, required=True, help="the run_context_bound folder whose T1 chain to repeat")
    ap.add_argument("--first", type=int, nargs="*", default=(), help="grid indices k to run first")
    args = ap.parse_args()
    run = json.loads((args.bound / "run.json").read_text())
    matched = Path(run["matched"])
    t1_draws, batch, t1_batch = int(run["t1_draws"]), int(run["batch"]), int(run["t1_batch"])
    matched_run = json.loads((matched / "run.json").read_text())
    matched_draws, matched_batch = int(matched_run["draws"]), int(matched_run["batch"])
    plan = [p for p in json.loads((matched / "targets.json").read_text())["plan"] if not p["control"]]
    plan.sort(key=lambda p: p["k"] not in args.first)
    bounds = {json.loads(line)["id"]: json.loads(line) for line in (args.bound / "conditions.jsonl").read_text().splitlines()}

    exact_numerics()
    start_run(args.out, bound=str(args.bound.resolve()), t1_draws=t1_draws, checkpoint=run["checkpoint"],
              frame=run["frame"])
    (args.out / "delta").mkdir(exist_ok=True)
    policy = load_policy(run["checkpoint"])
    scene = FrameScene(StudyFrame.load(run["frame"]))
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    rays = frame_rays(policy, scene, clean)
    scene.close()

    # run_context_bound's layout: clean trajectories from the batch-`batch` context, Delta c from contexts at the
    # matched batch, the T1 chain on the t1-batch context
    c = frame_context(policy, o, batch)
    cm = frame_context(policy, o, matched_batch)
    ct = cm if t1_batch == matched_batch else frame_context(policy, o, t1_batch)
    kv_m = layers(cm)
    z0 = policy.noise(matched_draws, 0)[:t1_draws]
    z = sample_chunks(policy, c, z0, batch)
    del c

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
        cm_prime = frame_context(policy, o_prime, matched_batch)
        dc = tuple(t[:1].contiguous() for t in cm.change(cm_prime))
        dc_fro = context_change(kv_m, layers(cm_prime))["fro"]
        del cm_prime
        first = apriori_run(policy, ct, dc, z)                          # numpy [N+1, draws, chunk, 7]
        delta = first[-1][:, :N_EXEC].reshape(first.shape[1], -1).astype(np.float64)       # [draws, 70]
        t1 = rms(delta)
        ref = bounds[cond["id"]]["T1_known"]
        gap = max(abs(t1 / ref - 1), abs(dc_fro / bounds[cond["id"]]["dc_fro"] - 1))
        if gap > 1e-4:
            raise SystemExit(f"{cond['id']}: T1 {t1:.8g} / ||Delta c||_F {dc_fro:.8g} do not reproduce "
                             f"run_context_bound's {ref:.8g} / {bounds[cond['id']]['dc_fro']:.8g}")
        m = delta.mean(0)
        savez_atomic(args.out / "delta" / f"{cond['id']}.npz", delta=delta.astype(np.float32))
        row = {"id": cond["id"], "family": cond["family"], "k": cond["k"], "dc_fro": dc_fro, "T1": t1,
               "m_norm": float(np.linalg.norm(m)), "residual_rms_sample": rms(delta - m), "reproduction_gap": gap,
               "seconds": round(time.time() - start, 1)}
        with log.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"{cond['id']:<26} ||dc||_F {dc_fro:9.4g}  T1 {t1:.4g}  ||m|| {row['m_norm']:.4g}  residual "
              f"{row['residual_rms_sample']:.4g}  ({row['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
