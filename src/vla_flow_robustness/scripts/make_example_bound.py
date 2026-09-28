"""run_example_bound's results for several examples runs of one frame -> Theorem 1 against the measured W2, a figure
and a table (CPU, seconds).

    python -m vla_flow_robustness.scripts.make_example_bound --results results/pi05_libero_finetuned/spatial_t0_step20 \
        --fig figures/pi05_libero_finetuned/spatial_t0_step20 --table tables/pi05_libero_finetuned/spatial_t0_step20 \
        --examples context_object_patch_noise_28x28 context_camera_rays_wrist

One panel per perturbation (the object patch of run_object_patch_examples; each ray family of
run_camera_ray_examples), in --examples order. Writes <fig>/example_bound_<camera>.pdf and
<table>/example_bound_<camera>.{md,tex,csv}, one table per frame: a row per perturbation and ||Delta c||_F with the
measured W2, Theorem 1's B and B / W2; the csv adds ||Delta o||, T1, T3 and the checks against the measured delta_k
(inside the tube and the largest ||delta_k - delta-hat_k|| / r_k; the largest M_real / M-bar; T3 with M-bar floored).
"""

import argparse
import json
from pathlib import Path

from ..plotting import example_bound
from ..plotting.style import FAMILY_COLOR, MAGENTA
from .make_context_mass import jsonl
from .make_context_shift import sig3


def panels_of(results, examples):
    """[(title, colour, rows)] in --examples order, and the camera they share."""
    panels, cameras = [], set()
    for folder in examples:
        run = json.loads((results / folder / "run.json").read_text())
        cameras.add(run["camera"])
        rows = jsonl(results / folder / "bound" / "conditions.jsonl")
        if folder.startswith("context_object_patch_noise_"):
            size = folder.rsplit("_", 1)[-1].replace("x", r"$\times$")
            panels.append((f"object patch noise ({size})", MAGENTA, rows))
            continue
        for family in dict.fromkeys(r["family"] for r in rows):
            panels.append((f"{family} ({run['camera']} only)", FAMILY_COLOR[f"ray_{family}"],
                           [r for r in rows if r["family"] == family]))
    if len(cameras) != 1:
        raise SystemExit(f"the examples runs perturb different cameras: {sorted(cameras)}")
    return panels, cameras.pop()


def write_table(panels, out, camera, frame):
    """One row per perturbation and ||Delta c||_F: the measured W2 against Theorem 1's B, in markdown and TeX; the csv
    adds ||Delta o||, T1, T3 and the checks against the measured delta_k."""
    md = [f"**{frame}, {camera} camera**", "", "| perturbation | ‖Δc‖_F | measured W₂ | Theorem 1 B | B / W₂ |",
          "|---|---:|---:|---:|---:|"]
    tex = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
           r"Perturbation & $\|\Delta c\|_F$ & measured $W_2$ & Theorem 1 $B$ & $B / W_2$ \\", r"\midrule"]
    csv = ["perturbation,dc_fro,du_norm,w2,T1,T3,B,B_over_w2,inside,err_over_r_max,real_over_bar_max,T3_floor"]
    for i, (title, _, rows) in enumerate(panels):
        name = title.replace(r"$\times$", "×")
        if i:
            tex.append(r"\addlinespace[3pt]")
        for r in sorted(rows, key=lambda r: r["dc_fro"]):
            b = r["B"]
            cells = [name, sig3(r["dc_fro"]), sig3(r["w2"]), "diverged" if b is None else sig3(b),
                     "--" if b is None else f"{b / r['w2']:.2f}"]
            md.append("| " + " | ".join(cells) + " |")
            tex.append(" & ".join([title] + cells[1:]) + r" \\")
            csv.append(",".join("" if v is None else str(v) for v in (
                name, r["dc_fro"], r["du_norm"], r["w2"], r["T1"], r["T3"], b, None if b is None else b / r["w2"],
                r["inside"], r["err_over_r_max"], r["real_over_bar_max"], r["T3_floor"])))
    tex += [r"\bottomrule", r"\end{tabular}"]
    out.mkdir(parents=True, exist_ok=True)
    (out / f"example_bound_{camera}.md").write_text("\n".join(md) + "\n")
    (out / f"example_bound_{camera}.tex").write_text("\n".join(tex) + "\n")
    (out / f"example_bound_{camera}.csv").write_text("\n".join(csv) + "\n")
    return md


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="the frame's results folder")
    ap.add_argument("--fig", type=Path, required=True)
    ap.add_argument("--table", type=Path, required=True)
    ap.add_argument("--examples", nargs="+", required=True, help="examples run folders inside --results")
    args = ap.parse_args()
    panels, camera = panels_of(args.results, args.examples)
    frame = json.loads((args.results / "context_shift" / "run.json").read_text())["frame"]
    print("\n".join(write_table(panels, args.table, camera, frame)))
    args.fig.mkdir(parents=True, exist_ok=True)
    example_bound.plot(panels, args.fig, f"example_bound_{camera}")
    print(f"wrote {args.fig / f'example_bound_{camera}'}.pdf and {args.table / f'example_bound_{camera}'}.md")


if __name__ == "__main__":
    main()
