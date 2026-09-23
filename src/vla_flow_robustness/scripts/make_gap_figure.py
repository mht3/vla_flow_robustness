"""Assemble B under the directional and the worst-case curvature constant, and draw the gap (CPU, seconds).

    python -m vla_flow_robustness.scripts.make_gap_figure --results results/<model>/<frame> \
        --steps data/figures/<model>/<frame>/flow_steps.json --out figures/<model>/<frame>

Reads the two constants of scripts/run_direction_gap (M_dir, M_ball), the operator norms, the a priori forcing
norms and the backbone curvature already on disk, and evaluates the same Theorem 1 (eq. 41) with each. The
first-order term and the measured W2 come from the existing flow_steps.json and are identical for both curves, so
every difference between them is the flow-curvature constant.

Note the two sides of one expectation are sampled differently, as elsewhere in the repo: the first-order term is a
512-draw rms, the slack terms a 64-draw one. Recorded in the output json.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ..plotting import direction_gap
from ..robustness_bound.flow_deviation import context_slack, envelope, flow_slack


def slice_draws(arrays, n):
    """Every array cut to the first `n` draws (their last axis).

    The constants and the operator norms come from separate runs at different draw counts, but both take the first
    --n draws of the same fixed seed-2 noise stream, so the first n of each are the SAME z_0 vectors and slicing
    aligns them exactly. Anything else would pair a constant with another draw's trajectory.
    """
    return {k: v[..., :n] for k, v in arrays.items()}


def load_norms(path):
    d = np.load(path)
    return {k: d[k] for k in ("a", "b", "tau", "sigma")}


def build_record(cid, m_flow, norms, step_norms, forcing_norm, first_order_norm, curv_entry, h, ec=None):
    """The record flow_deviation.envelope / flow_slack / context_slack consume, for one constant.

    `ec` is run_context_direction's propagated VLM remainder at the UNIT direction, [N+1, draws]; the chain is
    linear and a ray's direction is fixed, so this condition's term is theta^2 / 2 times it. With it, T2 is the
    directional form; without it, eq. 41's operator norm.
    """
    rec = {"du_norm": curv_entry["du_norm"], "h": h, "norms": norms, "step_norms": step_norms,
           "forcing_norm": forcing_norm, "first_order_norm": first_order_norm,
           "dc_hat_norm": curv_entry["dc_hat_norm"],
           "constants": {"M_flow": m_flow,
                         "M_VLM": max(curv_entry["M_VLM"], curv_entry["M_VLM_max"])}}
    if ec is not None:
        rec["ec_propagated"] = 0.5 * curv_entry["du_norm"] ** 2 * np.asarray(ec, dtype=np.float64)
    return rec


HEAD = ("family", "|Do|", "W2", "B_dir", "B_dir/W2", "B_ball", "B_ball/W2", "ball/dir", "r_N/rho_c")
# r_N/rho_c: the envelope against the context magnitude. Eq. 52 normalises the constant at the REALIZED
# direction weights (~100% context) but multiplies by the ENVELOPE magnitudes, so the joint and per-block
# forms only agree while this is well under 1. Above ~0.3 the r^2 term dominates and the joint form charges
# M_cc where the per-block form charges M_zz -- four orders of magnitude less. Treat those rows as suspect.


def table_rows(out):
    """One row per condition: the plotted directional bound beside the worst-case one that is off the figure."""
    def num(v, fmt):
        return "diverged" if v is None or not np.isfinite(v) else format(v, fmt)

    rows = []
    for fam, conds in out.items():
        for r in conds:
            b, d, w = r["B_ball"], r["B_dir"], r["w2"]
            ratio = None if (b is None or d in (None, 0)) else b / d
            rows.append([direction_gap.PANEL.get(fam, fam), f"{r['du_norm']:.4g}", f"{w:.3e}",
                         num(d, ".3e"), num(None if d is None else d / w, ".4g"),
                         num(b, ".3e"), num(None if b is None else b / w, ".3g"),
                         num(ratio, ".3g"), num(r.get("r_over_rho"), ".3g")])
    return rows


LATEX_ORDER = ("ray_brightness", "ray_contrast", "ray_zoom", "ray_saturation", "ray_noise", "ray_gaussian_blur")


def write_latex(out, path, size=0.01, tol=0.2):
    """A booktabs table of the smallest measured size, ordered by how tight the directional bound is.

    `size` picks the row per family (the achieved ||Delta o|| differs from the nominal by up to ~1%, hence `tol`).
    """
    rows = []
    for fam in LATEX_ORDER:
        for r in out.get(fam, []):
            if abs(r["du_norm"] - size) / size < tol:
                rows.append((fam, r))
                break
    rows.sort(key=lambda fr: fr[1]["B_dir"] / fr[1]["w2"])

    def sci(v, d=2):
        m, e = f"{v:.{d}e}".split("e")
        return f"${m}\\times 10^{{{int(e)}}}$"

    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Directional versus worst-case curvature at $\|\Delta\bm{o}\|_2 \approx "
        + f"{size:g}" + r"$ on \texttt{spatial\_t0\_step20}. "
        r"$B_{\mathrm{dir}}$ uses the directional constant $M_{k,\bm{v}_k}$ of \eqref{eq:flow-curvature} along "
        r"the perturbation's own joint direction; $B_{\mathrm{ball}}$ replaces it by the supremum over all unit "
        r"joint directions. Both share the same first-order and backbone terms, so every difference is the "
        r"flow-curvature constant. $B_{\mathrm{ball}}$ is a power-iteration estimate approached from below, so "
        r"the true worst case is at least this loose.}",
        r"\label{tab:direction-gap}",
        r"\begin{tabular}{lccccr}", r"\toprule",
        r"Perturbation & $W_2$ & $B_{\mathrm{dir}}$ & $B_{\mathrm{dir}}/W_2$ & "
        r"$B_{\mathrm{ball}}/W_2$ & ratio \\", r"\midrule",
    ]
    for fam, r in rows:
        name = direction_gap.PANEL.get(fam, fam)
        lines.append(f"{name} & {sci(r['w2'])} & {sci(r['B_dir'])} & "
                     f"{r['B_dir'] / r['w2']:.2f} & {r['B_ball'] / r['w2']:.0f} & "
                     f"${r['B_ball'] / r['B_dir']:.0f}\\times$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (path / "direction_gap_table.tex").write_text("\n".join(lines) + "\n")
    return "\n".join(lines)


def write_table(out, path, M_ball):
    lines = [f"# worst-case ball constant M_ball: median {np.median(M_ball):.6g}, max {M_ball.max():.6g}",
             "# B_dir is the curve in direction_gap_observation; B_ball is off the figure's scale.",
             ",".join(HEAD)]
    lines += [",".join(r) for r in table_rows(out)]
    (path / "direction_gap_table.csv").write_text("\n".join(lines) + "\n")


def render_table(out):
    rows = [list(HEAD), *table_rows(out)]
    w = [max(len(r[i]) for r in rows) for i in range(len(HEAD))]
    sep = "  ".join("-" * x for x in w)
    body = ["  ".join(c.rjust(x) for c, x in zip(r, w, strict=True)) for r in rows]
    return "\n".join([body[0], sep, *body[1:]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="results/<model>/<frame>")
    ap.add_argument("--steps", type=Path, required=True, help="the frame's flow_steps.json (figure data)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gap", default="direction_gap_apriori", help="subdirectory of --results holding the constants")
    ap.add_argument("--refined", action="store_true", help="the refined envelope instead of eq. 40 as printed")
    ap.add_argument("--directional-t2", action="store_true",
                    help="OPT-IN. Replace T2's operator norm by the gain along a restricted direction set "
                         "(run_context_direction). Off by default: eq. 41 as printed is the valid bound.")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    gap_dir = args.results / args.gap
    gap_meta = json.loads((gap_dir / "conditions.json").read_text())
    curv = json.loads((args.results / "curvature" / "conditions.json").read_text())
    norms = load_norms(args.results / "operator_norms" / "norms.npz")
    sn = np.load(args.results / "operator_norms" / "step_norms.npz")
    step_norms = {"tau": sn["tau"], "sigma": sn["sigma"]}
    steps_doc = json.loads(args.steps.read_text())["conditions"]
    M_ball = np.load(gap_dir / "ball.npz")["M_ball"]
    ecp = args.results / "context_direction" / "families.npz"
    ec_rows = ({f"ray_{k}": v for k, v in np.load(ecp).items()}
               if args.directional_t2 and ecp.exists() else {})
    N = norms["a"].shape[0]
    h = 1.0 / N
    n_draws = M_ball.shape[1]                       # the constants set the draw count; the norms are cut to it
    if n_draws > norms["a"].shape[1]:
        raise SystemExit(f"the constants hold {n_draws} draws but the operator norms only {norms['a'].shape[1]}")
    norms, step_norms = slice_draws(norms, n_draws), slice_draws(step_norms, n_draws)

    out, skipped = {}, []
    for cid in sorted(gap_meta):
        ref, entry = steps_doc.get(cid), curv.get(cid)
        if ref is None or entry is None or not (args.results / "apriori" / f"{cid}.npz").exists():
            skipped.append(cid)
            continue
        forcing_norm = np.load(args.results / "apriori" / f"{cid}.npz")["forcing_norm"][..., :n_draws]
        first_order_norm = np.load(args.results / "curvature" / f"{cid}.npz")["first_order_norm"][..., :n_draws]
        M_dir = np.load(gap_dir / f"{cid}.npz")["M_dir"]

        row = {"du_norm": ref["du_norm"], "w2": ref["w2"],
               "first_order": ref["rows"]["0"]["endpoint"]["first_order"]}
        ec = ec_rows.get(ref["family"])
        if ec is not None:
            ec = ec[..., :n_draws]
        for key, M in (("B_dir", M_dir), ("B_ball", M_ball)):
            rec = build_record(cid, M, norms, step_norms, forcing_norm, first_order_norm, entry, h, ec)
            B = row["first_order"] + context_slack(rec, refined=args.refined) + flow_slack(rec, refined=args.refined)
            row[key] = None if not np.isfinite(B) else float(B)
            row[f"{key}_flow_term"] = float(flow_slack(rec, refined=args.refined)) if np.isfinite(
                flow_slack(rec, refined=args.refined)) else None
        row["M_dir_median"] = float(np.median(M_dir))
        row["M_dir_max"] = float(M_dir.max())
        # r_N / rho_c says whether the r^2 term of eq. 52 is doing any work. The joint constant is normalised at
        # the REALIZED direction weights (here ~100% context) but multiplied by the ENVELOPE magnitudes, so the
        # two only part company once r_k approaches rho_c. Far below 1 means both formulations agree.
        rec = build_record(cid, M_dir, norms, step_norms, forcing_norm, first_order_norm, entry, h, ec)
        r, rho = envelope(rec, refined=args.refined)
        with np.errstate(invalid="ignore"):
            r_N = float(np.median(r[-1]))
        row["r_over_rho"] = None if not np.isfinite(r_N) else r_N / rho
        row["rho_c"] = float(rho)
        out.setdefault(ref["family"], []).append(row)

    for fam in out:
        out[fam].sort(key=lambda r: r["du_norm"])

    doc = {"envelope": "refined" if args.refined else "eq40",
           "M_ball": {"median": float(np.median(M_ball)), "max": float(M_ball.max())},
           "T2": "restricted direction set" if ec_rows else "operator norm (eq. 41 as printed)",
           "draws": {"first_order": "512 (flow_steps)", "slack": int(n_draws)},
           "skipped": skipped, "families": out}
    (args.out / "direction_gap.json").write_text(json.dumps(doc, indent=1))
    direction_gap.plot(out, args.out)
    direction_gap.plot(out, args.out, name="direction_gap_ratio", ratio=True)
    write_table(out, args.out, M_ball)
    latex = write_latex(out, args.out)

    print(f"M_ball median {np.median(M_ball):.4g}  max {M_ball.max():.4g}   (once per frame)")
    print(render_table(out))
    print("\n" + latex)
    if skipped:
        print(f"\nskipped (no reference data): {skipped}")


if __name__ == "__main__":
    main()
