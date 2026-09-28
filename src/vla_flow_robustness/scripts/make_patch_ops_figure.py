"""The object-patch operators and the global shifts at one ||Delta c||_F, across tasks (CPU, seconds): a row per task,
its clean input and then each operator's input, from run_object_patch_ops_examples' saved runs. With several --level,
one figure with a row per level in each task (perturbation_grid.plot_patch_ops_levels).

    python -m vla_flow_robustness.scripts.make_patch_ops_figure --fig figures/pi05_libero_finetuned --level 250 500

Per task (TASKS: the frame, the camera and the suite and object of the row label) the inputs are the ones behind that
run's
context_example_object_patch_ops_28x28_edge[_<camera>].pdf at the --level row, except where SWAPS takes an operator's
input from another run of the same frame and camera (its own patch, drawn in its own place; the clean image, which
must be the same, keeps the main run's patch). Every close-up is --zoom times the whole image (a square of 224 / zoom
pixels) centred on its own patch, so the patch is the same size and in the same place in every panel. Writes
<fig>/context_example_object_patch_ops_28x28_edge_tasks_dc<level>[_<level>...].pdf.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ..plotting import perturbation_grid
from .run_object_patch_ops_examples import DEFAULT_OPS, out_name

RESULTS = Path("results/pi05_libero_finetuned")
# the tasks of make_patch_ops_table: Object Task 1 at env step 10, Object Task 5 (tomato sauce) dropped
TASKS = (("spatial_t0_step20", "wrist", ("Spatial", "Bowl")), ("object_t1_step10", "wrist", ("Object", "Cream Cheese")))
SIZE, PLACEMENT = 28, "edge"
# frame -> {operator: (run, its example prefix)}: spatial's noise from run_object_patch_examples' patch on the bowl's
# centre (the whole-token block holding the most of it), not the edge patch
SWAPS = {"spatial_t0_step20": {"noise": ("context_object_patch_noise_28x28", "object_patch_noise")}}


def example(run, key):
    """(meta, displayed image) of one saved input of a run."""
    return json.loads((run / "examples.json").read_text()).get(key), np.load(run / "examples.npz").get(key)


def load(results, frame, camera, level):
    """(images, regions) of one task in display coordinates, as run_object_patch_ops_examples.replot reads it:
    images["clean"] and images[<op>] at `level`, and regions["clean"] and regions[<op>] the patch each one is drawn
    with. Prints each input's ||Delta c||_F and ||Delta o||."""
    run = results / frame / out_name(SIZE, PLACEMENT, camera)
    patch, clean = np.load(run / "patch.npz"), np.load(run / "examples.npz")["clean"]
    images, regions = {"clean": clean}, {"clean": patch["region"][:, ::-1]}
    for op in DEFAULT_OPS:
        source, prefix = SWAPS.get(frame, {}).get(op, (run.name, op))
        m, image = example(results / frame / source, f"{prefix}_dc{level:g}")
        if m is None:
            raise SystemExit(f"{results / frame / source}: {prefix} has no input at ||Delta c||_F = {level:g}")
        images[op] = image
        regions[op] = np.load(results / frame / source / "patch.npz")["region"][:, ::-1]
        if source != run.name and not np.array_equal(np.load(results / frame / source / "examples.npz")["clean"], clean):
            raise SystemExit(f"{source}'s clean input is not {run.name}'s")
        print(f"{frame:<20} {camera:<10} {op:<18} ||Delta c||_F {m['dc_fro']:6.1f}  ||Delta o|| {m['du_norm']:7.3g}  "
              f"({source})", flush=True)
    return images, regions


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fig", type=Path, required=True)
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--level", type=float, nargs="+", default=[500.0],
                    help="the target ||Delta c||_F shown; several: one figure with a row per level in each task")
    ap.add_argument("--zoom", type=float, default=2.5, help="the close-ups' magnification of the whole image")
    ap.add_argument("--name", default=None, help="the figure's file name (default from the level)")
    args = ap.parse_args()
    levels = sorted(args.level)
    name = args.name or (f"context_example_{out_name(SIZE, PLACEMENT)[8:]}_tasks_dc"
                         + "_".join(f"{v:g}" for v in levels))
    args.fig.mkdir(parents=True, exist_ok=True)
    if len(levels) == 1:                             # a row per task: the object's words on lines of their own
        tasks = [("\n".join([suite, *thing.split()]), *load(args.results, frame, camera, levels[0]))
                 for frame, camera, (suite, thing) in TASKS]
        perturbation_grid.plot_patch_ops_tasks(tasks, DEFAULT_OPS, args.fig, name, zoom=args.zoom)
    else:
        tasks = []
        for frame, camera, (suite, thing) in TASKS:
            loaded = {v: load(args.results, frame, camera, v) for v in levels}
            images = {"clean": loaded[levels[0]][0]["clean"],
                      **{op: {v: loaded[v][0][op] for v in levels} for op in DEFAULT_OPS}}
            tasks.append((f"{suite}\n{thing}", images, loaded[levels[0]][1]))
        perturbation_grid.plot_patch_ops_levels(tasks, DEFAULT_OPS, levels, args.fig, name, zoom=args.zoom)
    print(f"wrote {args.fig / name}.pdf", flush=True)


if __name__ == "__main__":
    main()
