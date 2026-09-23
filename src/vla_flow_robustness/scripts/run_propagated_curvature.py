"""The backbone remainder carried through the sampler with its direction, per condition (GPU).

    python -m vla_flow_robustness.scripts.run_propagated_curvature --out results/<model>/<frame>/vlm_propagated \
        --full results/<model>/<frame>/flow_steps_full --sizes-from results/<model>/<frame>/flow_steps/conditions.json \
        --frame spatial_t0_step20

Eq. 41's T2 charges the backbone remainder e_c = Delta c - J_VLM Delta o the gain sigma of the WORST context
direction, and eq. 40 charges it ||J^c_k|| at every step. On spatial_t0_step20 the real remainder sees a gain of
order 1e-4 on the executed chunk against sigma = 0.54, which is what takes B from ~1x to ~2000x the measured shift
and makes the envelope diverge. This stage measures the remainder's own gain instead: for every ray condition of --sizes-from and
every point s of the segment o + s Delta o it carries H(s) = grad^2 VLM(o + s Delta o)[v_o, v_o] through the clean
first-order chain (curvature.propagated_vlm_curvature), on the executed chunk (for T2) and on the full flow state
(for the envelope). collect_figure_data turns the max over s into bound.B_propagated.

Only the rays are covered. The patch directions would need --directions, and the 8-bit operator families would
need their own per-condition direction (o' - o) / ||o' - o||, which propagated_vlm_curvature accepts as is, but
neither is wired in yet.

Writes <id>.npz (propagated_vlm_curvature's arrays, all at the unit direction) and conditions.json. A rerun completes
an unfinished run. Cost per condition is |S| backbone curvature ladders plus |S| chains. s = 0 is computed once per
ray, at the exact unit direction u, and shared by every size where o' - o is level * u (the clip idle), as
run_curvature does.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..frame_analysis.apriori import image_tangent
from ..frame_analysis.clouds import frame_context, image_change, image_norm
from ..frame_analysis.conditions import MAIN_SCALE_FAMILIES, ray_condition
from ..frame_analysis.curvature import S_GRID, propagated_vlm_curvature
from ..frame_analysis.frame import FrameScene, StudyFrame
from ..frame_analysis.observe import frame_rays, observe_condition
from ..models import DEFAULT_CHECKPOINT, exact_numerics, load_policy
from .run_apriori import unclipped
from .runs import start_run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--full", type=Path, required=True,
                    help="a finished run_flow_steps --full-state: its clean.npz holds the FULL 50 x 32 flow state")
    ap.add_argument("--sizes-from", type=Path, required=True,
                    help="a run_flow_steps conditions.json: run the ray conditions it holds for --families")
    ap.add_argument("--families", nargs="*", default=list(MAIN_SCALE_FAMILIES))
    ap.add_argument("--min-level", type=float, default=0.01)
    ap.add_argument("--max-level", type=float, default=250.0)
    ap.add_argument("--only", nargs="*", default=None, help="run only these condition ids")
    ap.add_argument("--n", type=int, default=16,
                    help="draws; must match run_direction_gap's, since collect_figure_data pairs them per draw")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--frame", default="spatial_t0_step20")
    args = ap.parse_args()
    if args.n % args.batch:
        raise SystemExit("--n must be a multiple of --batch")

    exact_numerics()
    start_run(args.out, n=args.n, batch=args.batch, checkpoint=args.checkpoint, frame=args.frame,
              full=str(Path(args.full).resolve()), s_grid=list(S_GRID))
    policy = load_policy(args.checkpoint)
    scene = FrameScene(StudyFrame.load(args.frame))
    clean = scene.render()
    o = policy.observe(scene.batch(clean))
    o_norm = image_norm(o)
    c = frame_context(policy, o, args.batch)
    with torch.no_grad():
        c1 = policy.context(o)
    rays = frame_rays(policy, scene, clean)

    stored = np.load(args.full / "clean.npz")["z"]
    if stored.shape[1] < args.n or stored.shape[-1] != 32:
        raise SystemExit(f"{args.full}/clean.npz must hold >= {args.n} draws of the full 32-channel state")
    z = torch.as_tensor(stored[:, : args.n], device=policy.device)

    src = json.loads(args.sizes_from.read_text())
    wanted = sorted((ray_condition(m["ray"], m["level"]) for m in src.values()
                     if m.get("op") == "ray" and not m.get("control") and m["ray"] in args.families
                     and args.min_level * (1 - 1e-9) <= m["level"] <= args.max_level),
                    key=lambda cond: (cond["ray"], cond["level"]))
    if args.only is not None:
        wanted = [cond for cond in wanted if cond["id"] in args.only]
    meta_path = args.out / "conditions.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    print(f"{len(wanted)} conditions, s grid {list(S_GRID)}", flush=True)

    at_clean = {}               # s = 0 of a ray at its exact unit direction, shared by the sizes o' - o = level * u
    for cond in wanted:
        cid = cond["id"]
        if cid in meta and (args.out / f"{cid}.npz").exists():
            continue
        start = time.time()
        o_prime = observe_condition(policy, scene, clean, cond, None, rays)
        du = image_change(o, o_prime)
        if du == 0:
            print(f"{cid:<24} skipped: ||Delta o|| = 0, the level is below the image quantisation", flush=True)
            continue
        tangent = image_tangent(o, o_prime)
        u = tuple(rays[cond["ray"]][slot] for slot in o.cameras)
        scaled = unclipped(o, u, cond["level"]) and float(torch.sqrt(sum(
            ((t - cond["level"] * d) ** 2).sum() for t, d in zip(tangent, u, strict=True)))) <= 2e-5
        if scaled:                                  # s = 0 at u itself, the rest of the segment at this size
            if cond["ray"] not in at_clean:
                at_clean[cond["ray"]] = propagated_vlm_curvature(policy, o, u, c, c1, z, (0.0,))
            rest = propagated_vlm_curvature(policy, o, tangent, c, c1, z, S_GRID[1:])
            got = {k: np.concatenate([at_clean[cond["ray"]][k], rest[k]]) for k in rest}
        else:
            got = propagated_vlm_curvature(policy, o, tangent, c, c1, z, S_GRID)
        np.savez(args.out / f"{cid}.npz", **got)
        meta[cid] = {**cond, "du_norm": du, "du_rel": du / o_norm, "scaled": scaled}
        meta_path.write_text(json.dumps(meta, indent=1))
        top = got["executed"][:, -1].max(0)         # per draw, max over s, at the endpoint
        print(f"{cid:<24} ||Delta o|| {meta[cid]['du_norm']:9.3f}  M_VLM(s) {np.round(got['M_VLM'], 4).tolist()}  "
              f"||S L_N H||: s=0 {np.median(got['executed'][0, -1]):.4g}  max_s {np.median(top):.4g}  "
              f"({time.time() - start:.0f} s)", flush=True)
    scene.close()


if __name__ == "__main__":
    main()
