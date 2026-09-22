"""Compact figure data -> the paper figures, PDF plus a PNG preview (CPU, a few seconds). The five figures of the
main body go to --out (the region figure once per clean coverage), every other figure to --out/appendix.

    python -m vla_flow_robustness.scripts.make_figures --data data/figures --out figures
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ..plotting import (
    bound_flow_steps,
    cloud_geometry,
    first_order_ablation,
    flow_fields,
    flow_steps,
    patch_heatmaps,
    perturbation_examples,
    perturbation_scaling,
    perturbation_scaling_context,
    probability_mass,
    region_plane,
)
from ..plotting.style import APPENDIX_SCALE


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/figures"))
    ap.add_argument("--out", type=Path, default=Path("figures"))
    args = ap.parse_args()
    appendix = args.out / "appendix"
    appendix.mkdir(parents=True, exist_ok=True)

    steps_doc = json.loads((args.data / "flow_steps.json").read_text())
    steps, floor = steps_doc["conditions"], steps_doc.get("floor", float("nan"))
    mass = json.loads((args.data / "probability_mass.json").read_text())

    # the main body, on the paper's six families (style.MAIN_SCALE: brightness, pixel noise, contrast, zoom, Gaussian
    # blur, wrist yaw): the shift and its W2 bound, the bound along the flow, the region bound, and what each
    # linearization leaves out
    perturbation_scaling.plot_observation(steps, floor, args.out)
    perturbation_scaling.plot_observation(steps, floor, args.out, prediction=True)   # where the terms of order 2 set in
    bound_flow_steps.plot(steps, args.out)
    for q in mass["coverages"]:                 # one region figure per clean coverage: the sets nest
        probability_mass.plot(mass, steps, args.out, coverage=f"{q:g}")
    first_order_ablation.plot(steps, steps_doc.get("floors", {}), args.out)

    # the appendix: the same figures on the other families (the two patch directions, hue, saturation), and the
    # 8-bit operators in their physical units
    perturbation_scaling.plot_observation(steps, floor, appendix, families=APPENDIX_SCALE,
                                          name="perturbation_scaling_observation_appendix")
    bound_flow_steps.plot(steps, appendix, families=APPENDIX_SCALE, name="bound_flow_steps_appendix")
    probability_mass.plot(mass, steps, appendix, coverage="0.95", families=APPENDIX_SCALE,
                          name="probability_mass_appendix_0.95")
    first_order_ablation.plot(steps, steps_doc.get("floors", {}), appendix, families=APPENDIX_SCALE,
                              name="first_order_ablation_appendix")
    perturbation_scaling.plot(steps, floor, appendix)

    perturbation_scaling_context.plot(steps, floor, appendix)
    if (path := args.data / "input_examples.npz").exists():
        images = dict(np.load(path))
        meta = json.loads((args.data / "input_examples.json").read_text())
        perturbation_examples.plot(images, meta, args.out, families=perturbation_examples.MAIN_ROWS)
        perturbation_examples.plot(images, meta, appendix, families=perturbation_examples.APPENDIX_ROWS,
                                   name="perturbation_examples_appendix")
    region_plane.plot(dict(np.load(args.data / "region_plane.npz")), appendix)
    perturbation_scaling.plot_ratio(steps, appendix)                         # bound / W2: where each diverges
    flow_steps.plot(steps, appendix)
    cloud_geometry.plot(dict(np.load(args.data / "perturbation_scale_clouds.npz")), appendix)
    flow_fields.plot(dict(np.load(args.data / "flow_fields.npz")), appendix)
    patch_heatmaps.plot(dict(np.load(args.data / "patch_heatmaps.npz")), appendix)


if __name__ == "__main__":
    main()
