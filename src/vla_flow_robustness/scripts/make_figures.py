"""Compact figure data -> the paper figures, PDF plus a PNG preview (CPU, a few seconds).

    python -m vla_flow_robustness.scripts.make_figures --data data/figures --out figures
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ..plotting import (
    camera_inputs,
    cloud_geometry,
    dose_first_order,
    dose_response,
    dose_response_context,
    dose_response_observation,
    flow_fields,
    flow_steps,
    patch_heatmaps,
    probability_mass,
    residual_channels,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/figures"))
    ap.add_argument("--out", type=Path, default=Path("figures"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    dose = json.loads((args.data / "dose.json").read_text())
    dose_response.plot(dose, args.out)
    dose_response_context.plot(dose, args.out)
    dose_response_observation.plot(dose, args.out)
    camera_inputs.plot(dose, args.data / "camera_inputs", args.out)
    cloud_geometry.plot(dict(np.load(args.data / "dose_clouds.npz")), args.out)
    flow_fields.plot(dict(np.load(args.data / "flow_fields.npz")), args.out)
    steps = json.loads((args.data / "flow_steps.json").read_text())
    mass = json.loads((args.data / "probability_mass.json").read_text())
    flow_steps.plot(steps, args.out)
    residual_channels.plot(steps, args.out)
    dose_first_order.plot(steps, mass["R"], args.out)
    probability_mass.plot(mass, args.out)
    patch_heatmaps.plot(dict(np.load(args.data / "patch_heatmaps.npz")), args.out)


if __name__ == "__main__":
    main()
