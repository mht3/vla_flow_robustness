"""The curvature ablation as a table: Theorem 1 under each curvature constant against the measured W2, at every one
of run_context_shift's 30 matched ||Delta c||_F (not only the 20 PLOT_LEVELS the figures draw), for the six image
families of one frame (CPU, about a minute).

    python -m vla_flow_robustness.scripts.make_curvature_ablation_table --out tables/pi05_libero_finetuned

make_patch_ops_table's all-levels layout (tex_levels) with a block per curvature constant in place of a task: the
measured W2 and B = T1 + T3, T3's constant being the tube search (Theorem 1, run_context_tube), the actual direction
(the oracle, run_context_bound), the worst case over delta_k (run_context_worst_delta) or the worst direction (the
ball), all in Theorem 1's recursion (make_context_bound.use_estimates). Three significant figures (the level headers
two), a value from 10^4 up as a power of ten, $\\infty$ where the recursion diverged, -- where not computed. Writes
<out>/curvature_ablation_all.{tex,md,csv}.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ..plotting.style import MAIN_SCALE
from .make_context_bound import (
    PREDICTED_RUN,
    TUBE_RUN,
    WORST_DELTA_RUN,
    rows_of,
    use_estimates,
    use_predicted_curvature,
)
from .make_patch_ops_table import sig2, tex_levels

FAMILY = {"ray_brightness": "Brightness", "ray_noise": "Pixel noise", "ray_contrast": "Contrast", "ray_zoom": "Zoom",
          "ray_gaussian_blur": "Gaussian blur", "ray_saturation": "Saturation"}
CONSTANTS = (("B_known", "diverged_known", "Tube curvature (Theorem 1)"),        # (row key, diverged key, block title)
             ("B_realized", "diverged_realized", "Actual-direction curvature (oracle)"),
             ("B_worst_delta", "diverged_worst_delta", "Unrestricted state-direction curvature"),
             ("B_worst", "diverged_worst", "Unrestricted joint-direction curvature"))


def sig3(v):
    """Three significant figures in plain decimals, trailing zeros kept: 0.0000342, 0.100, 2.80, 560."""
    if v == 0:
        return "0"
    d = 2 - int(np.floor(np.log10(abs(v))))
    d = 2 - int(np.floor(np.log10(abs(round(v, d)))))          # 0.09996 rounds to 0.100: one digit fewer
    return f"{round(v, d):.{max(d, 0)}f}"


def number(v, tex=True):
    """Three significant figures, from 10^4 up as a power of ten."""
    if abs(v) < 1e4:
        return sig3(v)
    mantissa, e = f"{v:.2e}".split("e")                             # the carry (9.995e4 -> 1.00e5) done by format
    return rf"${mantissa}\times10^{{{int(e)}}}$" if tex else f"{mantissa}e{int(e)}"


def bound_text(r, key, dead, tex=True):
    if r is None or r.get(key) is None and not r.get(dead):
        return "--"
    return (r"$\infty$" if tex else "inf") if r.get(dead) else number(r[key], tex)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--results", type=Path, default=Path("results/pi05_libero_finetuned/spatial_t0_step20"))
    args = ap.parse_args()
    folder = args.results
    rows, _ = rows_of(folder, every=True)
    rows = use_estimates(use_predicted_curvature(rows, folder, TUBE_RUN), folder, folder / "context_ball" / "ball.npz",
                         PREDICTED_RUN, WORST_DELTA_RUN, TUBE_RUN, "context_bound")
    targets = json.loads((folder / "context_shift" / "targets.json").read_text())["targets"]
    at = {(r["family"], r["k"]): r for r in rows}
    ks = range(len(targets))
    missing = [(f, k) for f in MAIN_SCALE for k in ks if (f, k) not in at]
    if missing:
        print(f"{len(missing)} (family, level) cells have no row: {missing[:6]} ...")

    def pairs(key, dead, tex=True):
        return [(FAMILY[f], [("--" if at.get((f, k)) is None else number(at[(f, k)]["w2"], tex),
                              bound_text(at.get((f, k)), key, dead, tex)) for k in ks]) for f in MAIN_SCALE]

    heads = [sig2(t) for t in targets]
    blocks = [(label, pairs(key, dead)) for key, dead, label in CONSTANTS]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "curvature_ablation_all.tex").write_text(tex_levels(heads, blocks, width="2.0cm"))
    md = []
    for key, dead, label in CONSTANTS:
        md += [f"**{label}** (W₂ / Thm 1)", "", "| family | " + " | ".join(heads) + " |",
               "|---" + "|---:" * len(heads) + "|"]
        md += ["| " + " | ".join([name] + [f"{w} / {b}" for w, b in texts]) + " |"
               for name, texts in pairs(key, dead, tex=False)]
        md.append("")
    (args.out / "curvature_ablation_all.md").write_text("\n".join(md))
    csv = ["family,k,target_dc,dc_fro,w2," + ",".join(key for key, _, _ in CONSTANTS)]
    for f in MAIN_SCALE:
        for k in ks:
            r = at.get((f, k))
            if r is not None:
                csv.append(",".join([f.removeprefix("ray_"), str(k), f"{targets[k]:.6g}", f"{r['dc_fro']:.6g}",
                                     f"{r['w2']:.6g}"] + ["inf" if r.get(dead) else "" if r.get(key) is None
                                                          else f"{r[key]:.6g}" for key, dead, _ in CONSTANTS]))
    (args.out / "curvature_ablation_all.csv").write_text("\n".join(csv) + "\n")
    print("\n".join(md))
    print(f"{len(rows)} conditions; wrote {args.out}/curvature_ablation_all.{{tex,md,csv}}")


if __name__ == "__main__":
    main()
