"""Theorem 1 against the measured W2 and the paired RMS at every ALL_LEVELS ||Delta c||_F, one figure per task of
make_patch_ops_table, on linear axes (CPU, seconds).

    python -m vla_flow_robustness.scripts.make_patch_ops_levels --frame spatial_t0_step20

A panel per ROWS operator of make_patch_ops_table, read from the same runs as its table (on Spatial Task 0 the patch
noise is the CENTRED bowl patch, the other patch operators the edge patch), every panel on the action-shift range
[0, Y_MAX of the task]; a level not bounded yet is left out.
Writes <fig>/patch_ops_levels_theorem1.pdf, <fig> by default figures/pi05_libero_finetuned/<frame>.
"""

import argparse
from pathlib import Path

from ..plotting import context_bound
from .make_patch_ops_table import ALL_LEVELS, RESULTS, ROWS, TASKS, results

# per task, the one action-shift range of its panels (the author's choice); a larger bound runs off the top
Y_MAX = {"spatial_t0_step20": 3.0, "object_t1_step10": 3.0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frame", required=True, choices=[frame for frame, _, _ in TASKS])
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--fig", type=Path, default=None)
    args = ap.parse_args()
    fig = args.fig or Path("figures/pi05_libero_finetuned") / args.frame
    rows = results(args.results)
    panels = [(name, [rows[(args.frame, op, lv)] for lv in ALL_LEVELS if (args.frame, op, lv) in rows])
              for op, name in ROWS]
    for (title, rs), (op, _) in zip(panels, ROWS, strict=True):
        missing = [lv for lv in ALL_LEVELS if (args.frame, op, lv) not in rows]
        print(f"{title}: {len(rs)} of {len(ALL_LEVELS)} levels" + (f" (missing {missing})" if missing else ""))
    fig.mkdir(parents=True, exist_ok=True)
    context_bound.plot_levels(panels, fig, "patch_ops_levels_theorem1", dc_max=max(ALL_LEVELS),
                              y_max=Y_MAX.get(args.frame, 3.0))
    print(f"wrote {fig / 'patch_ops_levels_theorem1'}.pdf")


if __name__ == "__main__":
    main()
