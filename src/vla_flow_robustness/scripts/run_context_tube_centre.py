"""The tube constant at its centre, for the points where the tube search is skipped (CPU, seconds). A draft shortcut.

    python -m vla_flow_robustness.scripts.run_context_tube_centre \
        --out results/pi05_libero_finetuned/spatial_t0_step20/context_tube \
        --bound results/pi05_libero_finetuned/spatial_t0_step20/context_bound \
        --predicted results/pi05_libero_finetuned/spatial_t0_step20/context_curvature_5pt --below-k 20

At radius 0 the tube IS the predicted segment, so its value at the centre d = delta-hat_k is run_context_curvature's
directional constant times ||w-hat_k||^2 = ||delta-hat_k||^2 + ||Delta c||^2, read here from that run's saved
M_profile and first_norm on its first --draws draws. M-bar_k is taken as that centre value (max over s): an exact value
at an admissible point of the tube, so still a lower estimate of its sup, only not searched. The radii follow eq. 40.
A pilot search raised T3 by at most 1% below ||Delta c||_F ~ 91 (0.1-0.3% below 33), under the noise of an 8-draw
expectation. Rows carry "searched": false. Writes <id>.npz and rows into --out/conditions.jsonl for every plan
condition with k < --below-k that is not there yet; run_context_tube then skips them and searches the rest.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .run_context_bound import savez_atomic


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bound", type=Path, required=True)
    ap.add_argument("--predicted", type=Path, required=True)
    ap.add_argument("--draws", type=int, default=8)
    ap.add_argument("--below-k", type=int, default=20)
    args = ap.parse_args()
    run = json.loads((args.bound / "run.json").read_text())
    plan = [p for p in json.loads((Path(run["matched"]) / "targets.json").read_text())["plan"] if not p["control"]]
    bounds = {json.loads(line)["id"]: json.loads(line) for line in (args.bound / "conditions.jsonl").read_text().splitlines()}
    pred = {json.loads(line)["id"]: json.loads(line) for line in
            (args.predicted / "conditions.jsonl").read_text().splitlines()}
    norms = {k: v.astype(np.float64)[..., : args.draws] for k, v in np.load(args.predicted / "norms.npz").items()}
    h = 1.0 / norms["a"].shape[0]
    args.out.mkdir(parents=True, exist_ok=True)
    log = args.out / "conditions.jsonl"
    done = {json.loads(line)["id"] for line in log.read_text().splitlines()} if log.exists() else set()
    n = 0
    for cond in plan:
        if cond["k"] >= args.below_k or cond["id"] in done:
            continue
        p = np.load(args.predicted / f"{cond['id']}.npz")
        rho = pred[cond["id"]]["dc_fro"]
        profile = p["M_profile"][:, :, : args.draws] * (p["first_norm"][:-1, : args.draws] ** 2 + rho**2)   # [S, N, D]
        m_bar = profile.max(0)
        r = [np.zeros(args.draws)]
        for k in range(len(m_bar)):
            r.append(norms["a"][k] * r[-1] + h / 2 * m_bar[k])                              # eq. 40
        t3 = float(h / 2 * np.sqrt(np.mean(np.sum(norms["tau"] * m_bar, axis=0) ** 2)))
        s_grid = np.linspace(0, 1, profile.shape[0])
        savez_atomic(args.out / f"{cond['id']}.npz", M_bar=m_bar, M_pred=m_bar, r=np.array(r), profile=profile,
                     gain=np.ones_like(m_bar), winner=np.zeros_like(m_bar), s_best=s_grid[profile.argmax(0)])
        t1 = bounds[cond["id"]]["T1_known"]
        row = {"id": cond["id"], "family": cond["family"], "k": cond["k"], "dc_fro": rho, "rho_masked": rho,
               "T1": t1, "T3": t3, "B": t1 + t3, "diverged": False, "T3_centre": t3, "gain_max": 1.0,
               "gain_median": 1.0, "winner_share": [1.0, 0.0, 0.0, 0.0], "r_N": float(np.sqrt(np.mean(r[-1] ** 2))),
               "k0_gap": 0.0, "seconds": 0.0, "searched": False}
        with log.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        n += 1
    print(f"{n} conditions below k = {args.below_k} written at the tube's centre ({args.draws} draws)")


if __name__ == "__main__":
    main()
