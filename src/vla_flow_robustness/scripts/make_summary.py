"""Cross-frame summary figures from the per-frame compact data (CPU).

    python -m vla_flow_robustness.scripts.make_summary --data data/figures/pi05_libero_finetuned \
        --out figures/pi05_libero_finetuned/summary

Uses every frame folder under --data that has the needed files (--frames restricts and orders them).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ..plotting import state_gain, summary_frames


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", default=None, help="comma list of frame folders")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frames = args.frames.split(",") if args.frames else sorted(p.name for p in args.data.iterdir() if p.is_dir())

    def have(name):
        return [f for f in frames if (args.data / f / name).exists()]

    if fs := have("flow_steps.json"):
        loaded = {f: json.loads((args.data / f / "flow_steps.json").read_text())["conditions"] for f in fs}
        summary_frames.first_order_validation(loaded, fs, args.out)
        gains = {f: np.load(args.data / f / "state_gain.npz")["norm"] for f in fs
                 if (args.data / f / "state_gain.npz").exists()}
        summary_frames.tables(loaded, gains, fs, args.out)
    if fs := have("perturbation_scale.json"):
        summary_frames.perturbation_scale_observation({f: json.loads((args.data / f / "perturbation_scale.json").read_text()) for f in fs}, fs,
                                        args.out)
    gains = {f: np.load(args.data / f / "state_gain.npz")["norm"] for f in frames
             if (args.data / f / "state_gain.npz").exists()}
    if gains:
        state_gain.plot(gains, frames, args.out)

    if fs := have("patch_heatmaps.npz"):
        summary_frames.patch_scores({f: dict(np.load(args.data / f / "patch_heatmaps.npz")) for f in fs}, fs,
                                    args.out)


if __name__ == "__main__":
    main()
