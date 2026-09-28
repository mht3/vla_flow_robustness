"""The measured W2 against Theorem 1's bound for the object-patch operators and the global shifts, one column block per
task (CPU, seconds): run_example_bound's results on run_object_patch_ops_examples' inputs.

    python -m vla_flow_robustness.scripts.make_patch_ops_table --out tables/pi05_libero_finetuned

Per task (TASKS: the frame, its heading, and per row the run it is read from) and row (ROWS: the operator), the
measured W2 of the executed chunk and Theorem 1's B = T1 + T3 at each LEVELS target ||Delta c||_F, two significant
figures (the Monte Carlo estimates carry about two to three); a cell not yet bounded (or out of the operator's reach)
is "--". Brightness and contrast act on the whole camera image. The patch operators act on a 28 x 28 patch on the
object's edge (run_object_patch_ops_examples --placement edge), except Spatial Task 0's patch noise: there the patch
is CENTRED on the bowl (run_object_patch_examples: the whole tokens holding the most of it). Writes
<out>/patch_ops_theorem1.{tex,md,csv}; the csv adds the run each cell is read from, ||Delta c||_F as measured at
batch 32, ||Delta o||, T1, T3, B / W2 and the checks against the measured delta_k. And the same at every ALL_LEVELS
target, <out>/patch_ops_theorem1_all.{tex,md}: a pair of rows per perturbation (W2, Theorem 1), a column per level and
a block per task (its csv holds every bounded input, at any level).
"""

import argparse
import math
from pathlib import Path

from .make_context_mass import jsonl

RESULTS = Path("results/pi05_libero_finetuned")
# Object Task 1 is read at env step 10, the one frame of its episode whose clean flow contracts (max ||J^z_k|| 1.16,
# as Spatial Task 0's 1.08; steps 0, 20, 25, 30, 40 reach 3-4 at the late flow steps and the tube's T3 runs away);
# the step-25 and step-40 results stay in object_t1_step25/ and object_t1_step40/. Object Task 5 (tomato
# sauce, agent view) is dropped from the paper (B 4x to 1500x its W2); its results stay in object_t5_pregrasp/.
EDGE = "context_object_patch_ops_28x28_edge"
PATCH_OPS = ("noise", "blur", "saturation", "warp")
TASKS = (("spatial_t0_step20", "LIBERO Spatial: Black Bowl",
          {**dict.fromkeys(("global_brightness", "global_contrast", *PATCH_OPS), EDGE),
           "noise": "context_object_patch_noise_28x28"}),
         ("object_t1_step10", "LIBERO Object: Cream Cheese", dict.fromkeys(("global_brightness", "global_contrast",
                                                                             *PATCH_OPS), EDGE)))
ROWS = (("global_brightness", "Brightness"), ("global_contrast", "Contrast"), ("noise", "Patch noise"),
        ("blur", "Patch blur"), ("saturation", "Patch saturation"), ("warp", "Patch warp"))
LEVELS = (100, 250, 500)
ALL_LEVELS = (1, 5, 10, 25, 50, 100, 150, 250, 375, 500)      # the long table and make_patch_ops_levels' figure


def results(root=RESULTS):
    """{(frame, operator, level): run_example_bound row} of every table cell bounded so far, each read from the run
    its task names for that row (a run_object_patch_examples run holds patch noise only)."""
    out = {}
    for frame, _, sources in TASKS:
        for op, folder in sources.items():
            for r in jsonl(root / frame / folder / "bound" / "conditions.jsonl"):
                family = r.get("family", folder)                    # run_object_patch_bound's rows have none
                if family == op or (op == "noise" and family == folder):
                    out[(frame, op, round(r["target_dc"]))] = {**r, "source": folder}
    return out


def sig2(v):
    """Two significant figures in plain decimals, trailing zeros kept: 0.041, 0.20, 1.6, 19, 2300."""
    if v == 0:
        return "0"
    d = 1 - int(math.floor(math.log10(abs(v))))
    d = 1 - int(math.floor(math.log10(abs(round(v, d)))))          # 0.0996 rounds to 0.10: one digit fewer
    return f"{round(v, d):.{max(d, 0)}f}"


def cells(row):
    """(measured W2, Theorem 1) as table text: "--" where not bounded (or the envelope diverged)."""
    if row is None:
        return "--", "--"
    return sig2(row["w2"]), "--" if row["B"] is None else sig2(row["B"])


def tex(rows, cell=None, metrics=(r"$W_2$", r"\textbf{Thm. 1}")):
    """The paper layout: a row per perturbation and, per task and level, a pair of columns headed `metrics` whose texts
    are `cell(row)` (by default the measured W2 and Theorem 1), the second in bold where it is a number."""
    cell = cell or cells
    pairs = [(frame, lv) for frame, _, _ in TASKS for lv in LEVELS]
    span = 2 * len(LEVELS)
    lines = [r"\begin{tabular}{l" + " cc" * len(pairs) + "}", r"\toprule", "&",
             "\n&\n".join(f"\\multicolumn{{{span}}}{{c}}{{\\textbf{{{title}}}}}" for _, title, _ in TASKS), r"\\"]
    lines += [f"\\cmidrule(lr){{{2 + i * span}-{1 + (i + 1) * span}}}" for i in range(len(TASKS))]
    level = [r"$\|\Delta c\|_F = " + f"{lv}$" if i == 0 else f"${lv}$" for i, (_, lv) in enumerate(pairs)]  # named once
    lines += ["", "&", "\n&\n".join(f"\\multicolumn{{2}}{{c}}{{{text}}}" for text in level), r"\\"]
    lines += [f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(pairs))]
    lines += ["", r"\textbf{Perturbation}"] + [f"& {metrics[0]} & {metrics[1]}" for _ in pairs] + [r"\\", r"\midrule", ""]
    for op, name in ROWS:
        lines.append(name)
        for frame, lv in pairs:
            lines.append(pair(*cell(rows.get((frame, op, lv)))))
        lines += [r"\\", ""]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def markdown(rows):
    head = ["perturbation"] + [f"{title.split('LIBERO ')[-1]} · {lv}: {q}" for _, title, _ in TASKS for lv in LEVELS
                               for q in ("W₂", "Thm 1")]
    md = ["| " + " | ".join(head) + " |", "|---" + "|---:" * (len(head) - 1) + "|"]
    for op, name in ROWS:
        md.append("| " + " | ".join([name] + [c for frame, _, _ in TASKS for lv in LEVELS
                                              for c in cells(rows.get((frame, op, lv)))]) + " |")
    return "\n".join(md) + "\n"


def pair(first, second):
    """One level's two cells of the paper layout, the second bold where it is a number."""
    return f"& {first} & " + (second if second == "--" else f"\\textbf{{{second}}}")


def tex_levels(heads, blocks, width="1.35cm"):
    """The all-levels layout: a column per level (`heads`, their texts) under one ||Delta c||_F spanner and, per block
    (title, [(name, [(W2 text, bound text) per level])]), a pair of rows per perturbation, the measured W2 and the bold
    Theorem 1; scaled down to the line width if wider. `width` is a level column's (a bold 0.00068 needs 1.35cm)."""
    n = len(heads)
    lines = [r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%", r"\setlength{\tabcolsep}{2.5pt}%",
             r"\begin{tabular}{", "    l", "    l |", f"    *{{{n}}}{{C{{{width}}}}}", "}", r"\toprule", "", "&",
             f"& \\multicolumn{{{n}}}{{c}}{{$\\|\\Delta c\\|_F$}} \\\\", f"\\cmidrule(lr){{3-{2 + n}}}", "",
             r"\textbf{Action Shift}", r"& \textbf{Metric}"]
    lines += [f"& \\multicolumn{{1}}{{c}}{{{h}}}" for h in heads]
    lines[-1] += r" \\"
    for title, perturbations in blocks:
        lines += [r"\midrule", f"\\multicolumn{{{2 + n}}}{{l}}{{\\textbf{{{title}}}}} \\\\", r"\addlinespace[2pt]", ""]
        for i, (name, texts) in enumerate(perturbations):
            w2, bound = zip(*texts, strict=True)
            lines += [f"\\multirow{{2}}{{*}}{{{name}}}", r"& $W_2$", "& " + " & ".join(w2) + r" \\",
                      r"& \textbf{Thm.~1}", "& " + " & ".join(f"\\textbf{{{c}}}" for c in bound) + r" \\"]
            if i < len(perturbations) - 1:
                lines.append(r"\addlinespace[2pt]")
            lines.append("")
    lines += [r"\bottomrule", r"\end{tabular}}"]
    return "\n".join(lines) + "\n"


def tex_all(rows):
    """Every ALL_LEVELS target in tex_levels' layout, a block per task."""
    return tex_levels([str(lv) for lv in ALL_LEVELS],
                      [(title, [(name, [cells(rows.get((frame, op, lv))) for lv in ALL_LEVELS]) for op, name in ROWS])
                       for frame, title, _ in TASKS])


def markdown_all(rows):
    """Every ALL_LEVELS target, a table per task: a row per perturbation, W2 / Theorem 1 per level."""
    md = []
    for frame, title, _ in TASKS:
        md += [f"**{title}** (W₂ / Thm 1)", "", "| perturbation | " + " | ".join(map(str, ALL_LEVELS)) + " |",
               "|---" + "|---:" * len(ALL_LEVELS) + "|"]
        md += ["| " + " | ".join([name] + [" / ".join(cells(rows.get((frame, op, lv)))) for lv in ALL_LEVELS]) + " |"
               for op, name in ROWS]
        md.append("")
    return "\n".join(md)


def csv(rows):
    keys = ("source", "dc_fro", "du_norm", "w2", "T1", "T3", "B", "inside", "err_over_r_max", "real_over_bar_max",
            "T3_floor")
    lines = ["task,operator,target_dc," + ",".join(keys) + ",B_over_w2"]
    for (frame, op, lv), r in sorted(rows.items()):
        ratio = None if r["B"] is None else r["B"] / r["w2"]
        lines.append(",".join([frame, op, str(lv)] + ["" if r.get(k) is None else str(r[k]) for k in keys]
                              + ["" if ratio is None else str(ratio)]))
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--results", type=Path, default=RESULTS)
    args = ap.parse_args()
    rows = results(args.results)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "patch_ops_theorem1.tex").write_text(tex(rows))
    (args.out / "patch_ops_theorem1.md").write_text(markdown(rows))
    (args.out / "patch_ops_theorem1.csv").write_text(csv({k: r for k, r in rows.items() if k[2] in LEVELS}))
    (args.out / "patch_ops_theorem1_all.tex").write_text(tex_all(rows))
    (args.out / "patch_ops_theorem1_all.md").write_text(markdown_all(rows))
    (args.out / "patch_ops_theorem1_all.csv").write_text(csv(rows))          # every bounded input, any level
    print(markdown(rows))
    print(markdown_all(rows))
    print(f"{sum(k[2] in LEVELS for k in rows)} of {len(TASKS) * len(ROWS) * len(LEVELS)} cells, "
          f"{sum(k[2] in ALL_LEVELS for k in rows)} of {len(TASKS) * len(ROWS) * len(ALL_LEVELS)} at every level; "
          f"wrote {args.out}/patch_ops_theorem1{{,_all}}.{{tex,md,csv}}", flush=True)


if __name__ == "__main__":
    main()
