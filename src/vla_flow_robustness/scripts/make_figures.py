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
    direction_gap,
    first_order_ablation,
    patch_heatmaps,
    perturbation_examples,
    perturbation_grid,
    perturbation_scaling,
    probability_mass,
    region_overlap,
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
    # The per-family float32 floors, i.e. what the run can actually resolve along each direction. Until now
    # they reached only first_order_ablation, so every ||Delta o|| figure drew the UNPAIRED W2(P, P) baseline
    # (0.379, above 223 of 284 conditions) as if it were the resolution limit, and none drew the ~5e-6 floor
    # that is.
    floors = steps_doc.get("floors", {})
    mass = json.loads((args.data / "probability_mass.json").read_text())

    # the main body, on the paper's six families (style.MAIN_SCALE: brightness, pixel noise, contrast, zoom, Gaussian
    # blur, wrist yaw): the shift and its W2 bound, the bound along the flow, the region bound, and what each
    # linearization leaves out
    perturbation_scaling.plot_observation(steps, floor, args.out, floors=floors)
    perturbation_scaling.plot_observation(steps, floor, args.out, prediction=True, floors=floors)   # where the terms of order 2 set in
    # the same panels on a linear y axis: the log axis flatters a bound that is quadratic in ||Delta o||
    perturbation_scaling.plot_observation(steps, floor, args.out, logy=False, floors=floors,
                                          name="perturbation_scaling_observation_linear")
    bound_flow_steps.plot(steps, args.out, floors=floors)
    for q in mass["coverages"]:                 # one region figure per clean coverage: the sets nest
        probability_mass.plot(mass, steps, args.out, coverage=f"{q:g}")
    probability_mass.plot_measured_budget(mass, steps, args.out)   # Theorem 2 at a budget the measurement gives
    for q in mass["coverages"]:                                    # the same quantity drawn in action space
        if not (path := args.data / f"region_overlap_{q:g}.npz").exists():
            continue
        ov, tag = dict(np.load(path)), "" if q == 0.95 else f"_{q:g}"
        # two subsets, two jobs: the shift is only visible at the large sizes, and Theorem 2 only returns
        # something at the small ones
        region_overlap.plot(ov, mass, args.out, name=f"region_overlap{tag}",
                            ids=("ray_brightness_20", "ray_brightness_100", "ray_brightness_200"))
        region_overlap.plot(ov, mass, args.out, certificate=True, name=f"region_overlap_true{tag}",
                            ids=("ray_brightness_5", "ray_brightness_20", "ray_brightness_50"))
    first_order_ablation.plot(steps, floors, args.out)
    perturbation_scaling.plot_ratio(steps, args.out)      # B / W2 with the ratio-1 and ratio-10 reference lines
    if (path := args.data / "direction_gap.json").exists():        # the directional-vs-worst-case curvature gap
        gap = json.loads(path.read_text())["families"]
        direction_gap.plot(gap, args.out)
        direction_gap.plot(gap, args.out, name="direction_gap_ratio", ratio=True)

    # the appendix: the same figures on the other families (the two patch directions, hue, saturation), and the
    # 8-bit operators in their physical units
    perturbation_scaling.plot_observation(steps, floor, appendix, families=APPENDIX_SCALE, floors=floors,
                                          name="perturbation_scaling_observation_appendix")
    bound_flow_steps.plot(steps, appendix, families=APPENDIX_SCALE, name="bound_flow_steps_appendix", floors=floors)
    probability_mass.plot(mass, steps, appendix, coverage="0.95", families=APPENDIX_SCALE,
                          name="probability_mass_appendix_0.95")
    first_order_ablation.plot(steps, floors, appendix, families=APPENDIX_SCALE,
                              name="first_order_ablation_appendix")
    if (path := args.data / "input_examples.npz").exists():
        images = dict(np.load(path))
        meta = json.loads((args.data / "input_examples.json").read_text())
        perturbation_examples.plot(images, meta, args.out, families=perturbation_examples.MAIN_ROWS)
        perturbation_examples.plot(images, meta, appendix, families=perturbation_examples.APPENDIX_ROWS,
                                   name="perturbation_examples_appendix")
    cloud_geometry.plot(dict(np.load(args.data / "perturbation_scale_clouds.npz")), appendix)
    patch_heatmaps.plot(dict(np.load(args.data / "patch_heatmaps.npz")), appendix)
    if (path := args.data / "perturbation_grid.npz").exists():     # what each class looks like at two magnitudes
        perturbation_grid.plot_all(dict(np.load(path)),
                                   json.loads((args.data / "perturbation_grid.json").read_text()), args.out)


if __name__ == "__main__":
    main()
