"""The budget table: one perturbation ray, and what Theorem 2 certifies under each assumption (CPU, instant).

    python -m vla_flow_robustness.scripts.make_tables --data data/figures/<model>/<frame> --out tables/<model>/<frame>

Theorem 2 turns any upper bound on W2(P, Q) into a lower bound on Q(A_τ). The bound it returns is only as good as
the budget it is handed, and this frame offers three, which say quite different things:

    B            Theorem 1's a priori bound. The only one that needs no perturbed model evaluation, and the only
                 one that is a certificate before the perturbation happens. On this frame it is vacuous above
                 ||Delta o|| ~ 1.
    paired RMS   the cost of the shared-noise coupling of P and Q. One coupling's cost always upper-bounds W2,
                 so this estimates a valid budget, with no curvature constant and no linearization behind it.
    W2-hat       the empirical optimal-assignment value. On this frame the assignment re-pairs no draw in 263 of
                 284 conditions and differs by at most 6.3e-5 where it does, so it coincides with the paired RMS
                 and inherits its reading; the two columns are kept side by side to show that, not because they
                 carry different information.

Both measured columns are point estimates of a population quantity, not one-sided confidence bounds on it, so the
Theorem 2 columns they feed are lower bounds up to that sampling error. Writes <family>_<coverage>.tex (booktabs)
and the same numbers as .json.
"""

import argparse
import json
from pathlib import Path

import numpy as np

HEADER = (r"\begin{tabular}{rrrr rrrr}" "\n" r"\toprule" "\n"
          r"& \multicolumn{3}{c}{$W_2$ budget} & & \multicolumn{3}{c}{Theorem 2 lower bound on $Q(A_\tau)$} \\" "\n"
          r"\cmidrule(lr){2-4}\cmidrule(lr){6-8}" "\n"
          r"$\|\Delta o\|_2$ & $B$ & paired RMS & $\hat W_2$ & $\hat Q(A_\tau)$ "
          r"& at $B$ & at paired RMS & at $\hat W_2$ \\" "\n" r"\midrule")
FOOTER = r"\bottomrule" "\n" r"\end{tabular}"


def fmt(x, spec="{:.3g}", dash="--"):
    """A number, or a dash where the quantity does not exist (no curvature constant, or a diverged envelope)."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return dash
    return spec.format(x)


def rows_for(mass, family, coverage, only_with_bound):
    rows = [r for r in mass["regions"][coverage]["rows"] if r["family"] == family]
    if only_with_bound:
        rows = [r for r in rows if r.get("B") is not None]
    return sorted(rows, key=lambda r: r["du_norm"])


def table(rows, coverage, p_a):
    body = []
    for r in rows:
        body.append(" & ".join([
            fmt(r["du_norm"], "{:.4g}"), fmt(r["B"]), fmt(r["paired_rms"]), fmt(r["w2"]),
            fmt(100 * r["Q"], "{:.1f}"), fmt(None if r["B"] is None else 100 * r["bound"], "{:.1f}"),
            fmt(100 * r["bound_at_paired_rms"], "{:.1f}"), fmt(100 * r["bound_at_w2"], "{:.1f}"),
        ]) + r" \\")
    return "\n".join([HEADER, *body, FOOTER,
                      f"% clean P(A_τ) = {100 * p_a:.1f}%, coverage {coverage}; masses in percent"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--family", default="ray_brightness")
    ap.add_argument("--coverage", default="0.95")
    ap.add_argument("--all-sizes", action="store_true",
                    help="every size drawn, not only those carrying an a priori B (which is the only column that "
                         "needs a curvature constant; the measured budgets exist at every size)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    mass = json.loads((args.data / "probability_mass.json").read_text())
    steps = json.loads((args.data / "flow_steps.json").read_text())["conditions"]
    region = mass["regions"][args.coverage]
    rows = rows_for(mass, args.family, args.coverage, not args.all_sizes)
    if not rows:
        raise SystemExit(f"no rows for {args.family} at coverage {args.coverage}")
    for r in rows:                                   # the paired RMS lives in flow_steps, the masses in the region
        r["paired_rms"] = steps[r["id"]]["paired_rms"]

    stem = f"{args.family}_{args.coverage}"
    (args.out / f"{stem}.tex").write_text(table(rows, args.coverage, region["P_A"]) + "\n")
    (args.out / f"{stem}.json").write_text(json.dumps(
        {"family": args.family, "coverage": float(args.coverage), "P_A": region["P_A"], "n": mass["n"],
         "rows": [{k: r.get(k) for k in ("id", "du_norm", "B", "paired_rms", "w2", "Q", "Q_cp", "bound",
                                         "bound_at_paired_rms", "bound_at_w2")} for r in rows]}, indent=1))
    print(table(rows, args.coverage, region["P_A"]))
    print(f"\n-> {args.out / f'{stem}.tex'}")


if __name__ == "__main__":
    main()
