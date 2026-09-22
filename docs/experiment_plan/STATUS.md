# Status, 2026-09-21 (night run) — read this section first

## 21-22 Sep, overnight queue (tmux session `curv`, windows 0-2)

1. Window 0: `frames_v2b.sh` — the (D) constants with the valid-token normalisation and the true-Δc forcing for
   `object_t5_step40` (coarse) and `spatial_t0_step20` (full sizes), common families. Then `collect_figure_data` +
   `make_figures` on every frame with a-priori data, and `make_summary`.
2. Window 1: `residuals_v2.sh` — `run_flow_residuals` on object_t2_step25 with full-state norms (the unbiased eq. 56
   refutation check; the 7-dim run is kept as `flow_residuals_v1_7dim`).
3. Window 2: `extra_overnight.sh` — five extra rays (contrast, hue, saturation, zoom, Gaussian blur σ = 1 px; the
   "extra" set of `frame_analysis/conditions.py`, coarse sizes) end to end on object_t2_step25 then
   spatial_t0_step20: `run_flow_steps`, `run_apriori`, `run_curvature`, `run_context_error --clean`, collect, figures
   (`appendix/perturbation_scaling_extra`, `appendix/probability_mass_extra_0.95`). No scene-light or unsharpening
   family (dropped on request).

## 21 Sep, late: paper draft 14 restores Section 3.3 — the code follows it

Draft 14 prints the a priori theorem (Theorem 1, eq. 47) with Assumption 1 (uniform operator-norm curvature bounds
M_zz, M_zc, M_cc, M_VLM, eqs. 36–40), ρ_c (eq. 44) and the envelope (eq. 46); the probability bound is now Theorem 2
(eq. 53, sample form eq. 60), the a posteriori ratios eq. 56, e_c eq. 63, φ_k eq. 64, the residual split eqs. 67–69.
The code's three terms are eq. 47's. The envelope carries the known first-order trajectory exactly
(r_k = ‖δ̂_k‖ + q_k, the operator norms on the unknown error only; never above eq. 46's r_k), which the author
confirmed is the correct r_k under the assumptions — eq. 46 in the paper should be updated to it; eq. 46's form is
kept as `envelope(refined=False)` and reported as `B_eq46` beside `B` (the difference is < 15 % on object_t2_step25). M_* are curvature (second-derivative, Hessian operator-norm) constants, not Lipschitz constants of the
maps; the old L_* were residual ratios of eq. 56 maxed over draws, steps and scenes. Section numbers below refer to
draft 13 where they say 3.3 for the region (3.4 in draft 14) and "Theorem 1" for the probability bound (Theorem 2).

## 21 Sep, evening: computed curvature constants, sublevel-set regions (paper draft 13 numbering)

**What changed (code).** Every L_* constant and the calibration-scene machinery are gone. The a priori bound now
uses operator-norm curvature constants M_zz, M_zc, M_cc, M_VLM **computed** as Hessian responses of the policy
(`frame_analysis/curvature.py`, `scripts/run_curvature.py`): nested `torch.func.jvp` on the action expert (checked
against central differences to < 5 %), a central difference of the backbone's jvp on an ε ladder for M_VLM. Flavour
(D): at the clean point along the directions the perturbation takes a priori (u = Δo/‖Δo‖, Δĉ, row 0's δ̂_k), per
flow step and draw, inside the expectation; flavour (U) `--uniform`: the sup over directions by a higher-order power
method (from below). The envelope carries ‖δ̂_k‖ exactly and applies ‖J^z_k‖ only to the error q_k
(`flow_deviation.envelope`). The region A_c is a sublevel set of −log p of a Gaussian (Ledoit–Wolf) fitted to the
clean calibration draws, at coverage 0.7 / 0.8 / 0.95 (nested); d(a) is the exact ellipsoid distance; Theorem 1 is
eq. 47 solved exactly (equal to the fractional knapsack by LP duality, tested). Figures: `probability_mass_{0.7,0.8,0.95}`,
`appendix/region_pc_plane`; Markov/budget figures dropped. A committee of three reviewers accepted the design
(spec in `docs/superpowers/specs/2026-09-21-curvature-constants-design.md`) with the conditions now in the code's
docstrings: (D) is an assumed local curvature checked a posteriori, never certified.

**object_t2_step25, flavour (D), against the old empirical constants** (B / W₂; old in parentheses):
brightness 1.03 (1.14) at ‖Δo‖ = 0.01, 1.28 (1.9) at 0.05, 1.57 (3.2) at 0.1, 2.4 (7.9) at 0.2, 8 (62) at 0.5;
noise 1.9 (5.5) at 0.01, 11 (456) at 0.05; random patch 2.0 (10) at 0.001, 21 (4100) at 0.005; worst patch 2.8
(64) at 0.001; wrist yaw 27 (3.1) at 0.01 — worse, because the ε ladder of M_VLM does not converge along the yaw and
patch directions (the backbone's directional curvature keeps growing toward the clean point: 255 at ε = 0.1, 81 at
ε = 1, 14 at ε = 4 for the yaw) and the ladder maximum is used.

**The ε ladder converges at the clean point.** Extended to ε = 0.001: the yaw plateaus at 262 for ε ≤ 0.03 (255 at
0.1, 81 at 1, 14 at 4), the worst patch at 3900, brightness at 0.058 everywhere. So M_VLM(u) is well defined and the
ladder maximum is it within 3–7 %; what decays is the *average* curvature over larger segments. The default ladder is
now 0.01–3. The a posteriori 2‖e_c‖/‖Δo‖² agrees with it to a few percent on every ray (yaw 256–270 at 0.02–0.2,
noise 4.27–4.39 vs 4.31, brightness 0.057–0.066 vs 0.058), which is why the refutation test carries a 10 % tolerance
(`flow_deviation.TOLERANCE`, recorded in `flow_steps.json`): with it no ray is refuted; the patches are (×4–45 on the
worst patch from ‖Δo‖ = 0.01, with the 7-dim caveat until `run_flow_residuals` is rerun — it now stores full-state
norms, and legacy ratios do not draw a point hollow).

**The bound with the true Δc is tight over three decades.** Its ratio to W₂: wrist yaw 1.00–1.4 up to ‖Δo‖ = 10,
noise 1.01–1.55 up to 5, brightness 1.01–2.4 up to 1, patches 1.0–1.5 to 0.005 (random) / 0.002 (worst). So the flow
side (computed M_zz, M_zc, M_cc per draw and step, the envelope carrying ‖δ̂_k‖ exactly) is now characterised; the
whole a priori gap is the backbone term ε_c·σ. Decomposition (brightness 0.2, noise 0.05, yaw 0.05, worst patch
0.005): the flow term is entirely M_zz (M_zz = 0 shrinks it 60–1000×, heavy-tailed: median 0.01–2 per step, 83–87 at
steps 7–8 on draws 16/17), but it only matters once the context term has inflated the envelope.

**The σ mismatch, measured.** `scratchpad/propagated_diag.py` propagates the clean-point Hessian response
ê_c = ½∇²VLM(o)[Δo,Δo] through the exact clean maps Σ_ℓ S T_{N,ℓ+1} J^c_ℓ (one a priori jvp chain, the row-0 machinery
with ê_c as the tangent). At ‖Δo‖ = 1 it is 900–27,000× smaller than ε_c·rms(σ) — and it predicts the *measured*
effect of e_c (row 1 − row 0) to within 20 % on four of five directions (brightness 7.0e-6 vs 8.5e-6, noise 4.6e-4
vs 5.0e-4, yaw 1.18e-3 vs 1.23e-3, worst patch 0.64 vs 0.60; random patch 0.05 vs 0.20). The looseness is the split
‖e_c‖·‖Σ S T J^c‖ of eq. 33, not the constant. Replacing it by ‖Σ S T J^c ê_c‖ keeps eq. 34's first term and stays a
priori but turns the term into a leading-order prediction (a bound would need a third-derivative constant): the
author's call. Three reviewers named it the most paper-faithful next step.

**The region** (updated 22 Sep, 00:30: the density is now a kernel density estimate on the PC plane, so the sets are
level sets of the data — the Gaussian ellipse in sd-scaled axes drew as a circle, which the author flagged; Theorem
2 at the true W₂ is unchanged to two digits: 0.92 / 0.80 / 0.72 at coverage 0.95 for brightness 1 / 10 / random
patch 1). A Gaussian −log p sublevel set in the full 70-D chunk is a poor region for a W₂ budget: the smallest
eigenvalue (6e-6, near-deterministic coordinates) sets the Euclidean margin at 0.006–0.012, so Theorem 1 is empty
at W₂ ≈ 0.02 where Q(A_c) is still 0.95 (the old ball gave 0.80 there). The region is therefore −log p of the
Gaussian of the leading two principal components (`collect_figure_data.REGION_PCS`, a cylinder over the PC-plane
ellipse; margin exact; with k = 2 the `region_pc_plane` figure draws the sets themselves). Theorem 1 at the true W₂
then reads 0.93 / 0.82 / 0.75 for brightness 1 / brightness 10 / random patch 1 at coverage 0.95 (k = 5: 0.93 / 0.76
/ 0.65; k = 70: 0.81 / 0 / 0). Chosen after measuring; the paper must say so.

---


## 21 Sep, midday: paper figures on one frame, and why the W₂ bound goes vacuous

**Frames.** `spatial_t0_step20` is the paper frame (the theory holds best at small ‖Δo‖); `object_t2_step25` is the
comparison frame. Both are complete in `figures/pi05_libero_finetuned/<frame>/`: five main figures
(`perturbation_scaling_observation`, `perturbation_scaling`, `bound_flow_steps`, `probability_mass`,
`first_order_ablation`) and the appendix, including `probability_mass_markov` and `perturbation_examples`. The other
three frames are rendered with the current code but lack the per-step norms and exact forcing.

**Added today.**
- Per-step bound B_k: the theorem on the flow stopped at step k (`operator_norms.step_norms`, `run_operator_norms
  --per-step`); B_N equals the endpoint B exactly.
- Patch sizes ‖Δo‖ = 0.001–0.005: the only sizes where the W₂ bound is finite for the patches (worst 6.4× W₂,
  random 3.3× on the paper frame).
- "Our bound with true Δc" now uses the exact forcing ‖J^c_k Δc‖ (`run_context_error --clean`). The earlier curve
  reused the forcing of Δĉ, which is not a valid bound; a triangle bound ‖J^c Δĉ‖ + ‖J^c‖‖e_c‖ is valid but charges
  e_c the worst-case gain and was 5–4000× looser.
- Markov comparison: `region.markov_mass_bound`; Theorem 1 ≥ Markov at all 1440 (region, condition, budget) pairs.
- `run_input_examples` + `perturbation_examples`: the input at five sizes per class.

**Checks.** W₂ bound ≥ paired RMS at 180/180 (paper frame) and 106/106 (comparison frame). True-Δc bound ≥ W₂
everywhere except one point 0.12% below at the float32 floor. Paper frame, true-Δc bound / W₂ at small ‖Δo‖: 1.01
brightness, 1.03 noise, 1.11 wrist yaw, 1.09 worst patch, 1.01 random patch.

**Why the W₂ bound goes vacuous long before the Clean Noise Baseline** (committee, reviewer 3 leading; all five
agree). It is looseness, not a bug: B was rebuilt independently and matches to 3 significant figures, and it is never
below W₂. The backbone term (L_VLM/2)‖Δo‖² is charged through the worst-case operator norms ‖J^c_k‖ and σ, which are
400–1400× the gain along the perturbation's own direction; it grows as ‖Δo‖² while W₂ grows as ‖Δo‖, and once it feeds
the quadratic envelope the flow term diverges. L_zz only turns a large B into infinity: setting L_zz = 0 does not move
the range where B stays within 10× of W₂, setting L_VLM = 0 extends it 20–60×. Options, for the author:
1. Constants per trajectory inside the expectation (the TODO in `flow_slack`): valid and cheap; extends where B is
   finite (brightness 5 → 20, wrist yaw 0.5 → 3, worst patch 0.014 → 0.1), not where it is within 10× of W₂.
2. A directional backbone constant, 2‖Σ S T J^c e_c‖ / ‖Δo‖², measured the same empirical way: recovers most of the
   true-Δc curve, but changes the definition of a constant in Theorem 1 (the W₂ bound).
3. Document the 64-draw expectation of the slack against the 512-draw first-order term.

**Caption material.** object_t2 ablation: rows coincide because one draw (n_eff_resid ≈ 1) in a state-nonlinear
regime carries the rms error; the per-draw median is small and falls with ‖Δo‖. Paired RMS coincides with W₂ on
the page. The three 8-bit panels of `perturbation_scaling` show almost no bound: the smallest 8-bit change is
‖Δo‖ ≈ 4–10, where it has diverged. Ablation points within 2× the float32 floor are omitted.

---


## 21 Sep, overnight: the a-priori theorem, validated on one frame

**What ran.** `spatial_t0_step20` first, as the validation frame: operator norms, the a-priori row with forcing
norms, the 29-size common grid (0.01 … 100, plus 200 and 500), context error. Then the other frames on the coarse
1-2-5 grid until the 6 h GPU budget (hard stop 07:50; `/tmp/claude-1000/stage3.log`), then
`/tmp/claude-1000/finalize.sh` recollects and re-renders every frame. A frame the budget cut mid-stage mixes
`estimated` and `exact` contexts and `make_figures` refuses it on purpose; finish its `run_apriori` and re-render.

**How the night ended (07:54).** GPU stopped at the 07:50 budget; nothing failed. Figures for all five frames are in
`figures/pi05_libero_finetuned/<frame>/` (4 main + 13 in `appendix/`), the cross-frame summary and the two tables in
`figures/pi05_libero_finetuned/summary/`, the data behind them in `data/figures/pi05_libero_finetuned/`.

| frame | grid | a-priori conditions | B ≥ paired RMS | B / W₂, brightness ‖Δo‖ = 0.05 | same, no context error | max L_zz |
|---|---|---|---|---|---|---|
| `spatial_t0_step20` | full, 29 sizes | 174 | 174 | 2.3 | 1.00 | 76 |
| `object_t2_step25` | coarse 1-2-5 | 100 | 100 | 2.4 | 1.8 | 331 |
| `object_t5_step40` | coarse 1-2-5 | 100 | 100 | 8.9 | 6.7 | 573 |
| `object_t5_pregrasp` | earlier 8-bit grid (+5 rays) | 0 | – | – | – | – |
| `spatial_t2_pregrasp` | earlier 8-bit grid | 0 | – | – | – | – |

The two pre-grasp frames have no operator norms and no a-priori run, so their figures show the first-order term with
the exact Δc and no bound. To finish one (about 2 h of GPU each): the four lines of `/tmp/claude-1000/stage3.sh`
(`run_flow_steps --coarse`, `run_operator_norms`, `run_apriori --coarse`, `run_context_error --coarse`), then
`collect_figure_data` and `make_figures`. In every frame the first-order term itself is within 3% of W₂ at
‖Δo‖ = 0.05 along brightness; what differs is L_zz, which follows the n_eff ordering of the frames.

Tests: 86 CPU tests pass, ruff clean, and the GPU test `tests/test_vlm_jvp.py` passes. It first failed at 12%: all of
that sat in the 407 padded prompt tokens, which the action expert masks (zeroing their tangent changes the flow's
forcing by exactly 0); on the 561 valid tokens the jvp matches a Richardson central difference to 0.3%. The test now
compares valid tokens, as `frame_analysis/context.layers` does.

**What the theorem gives with empirical constants** (brightness direction, `spatial_t0_step20`):

| ‖Δo‖ | W₂ | first-order | backbone-curvature term | flow term | B / W₂ | B with no context error / W₂ |
|---|---|---|---|---|---|---|
| 0.05 | 6.9e-5 | 6.7e-5 | 8.8e-5 | 1.1e-6 | 2.3 | 1.00 |
| 0.2 | 2.7e-4 | 2.7e-4 | 1.4e-3 | 1.0e-4 | 6.6 | 1.02 |
| 1 | 1.4e-3 | 1.3e-3 | 3.5e-2 | 9.9e-2 | 100 | 1.10 |
| 5 | 6.9e-3 | 6.7e-3 | 0.91 | diverges | ∞ | 1.63 |

The other directions at ‖Δo‖ = 0.05: B / W₂ is 22 (pixel noise), 20 (wrist yaw), ∞ (random patch); with no context
error 1.03, 1.11, 2.0. The first-order term itself stays within a few percent of W₂ in all of them.

1. **The context estimate is the whole story.** With no error in Δĉ the bound tracks W₂ within 1.0–1.6× out to
   ‖Δo‖ ≈ 5. A priori, the backbone term overtakes the first-order term at ‖Δo‖ ≈ 0.04: it multiplies ‖e_c‖ by the
   worst-case context gain ‖Σ S T J^c‖₂ ≈ 0.57, while the brightness direction's own gain is ≈ 3e-4.
2. **The envelope r_k diverges** once L_zz r h/2 ≈ 1: the recursion is quadratic, and the max-over-draws L_zz (≈ 76;
   its 99th percentile is ≈ 1.7) gets it there early. `B_q99` is stored beside `B`.
3. With constants taken only from strictly smaller perturbations of the same family (never a condition's own
   residual), B ≥ paired RMS at 174 of 174 conditions of the full 29-size grid.
4. Constants (after the 04:45 fix of `run_context_error`, below): L_VLM 0.12 (brightness direction), 14 (noise),
   23 (wrist yaw), 1,800 (random patch), 19,600 (worst patch), each flat across ‖Δo‖ within its family; L_zc ≈ 2e-3;
   L_cc ≈ 1e-5. **They are per family**, which the Taylor argument permits (it needs the segment only).

**Committee votes on the night's work:** correctness PROCEED (transcription of the theorem and the jvp/vjp
transposes verified; no dealbreaker). Figures: three plot-only dealbreakers, all fixed (no "bound" label on a curve
without slack; the physical-unit figure draws the first-order term and says where B is off scale; off-scale
families are named). Can-wait list, for the author: a 2 × 5 per-family layout of the common-scale figure once the
29-size data is in; full-state (50 × 32) norms for the flow constants at the next `run_flow_residuals`; constants
per trajectory inside the expectation; 64 vs 512 draws under one expectation; slack at k < N.

**Bug found by the committee and fixed at 03:05.** `run_context_error` evaluated VLM(o′) outside the math attention
kernel that `context_tangent` and `run_flow_steps` use; the kernel mismatch put a floor of ≈ 77 on ‖e_c‖, so L_VLM was
only measurable at large ‖Δo‖ and came out 5–7× too small for the patches. Both contexts now go through
`frame_context`; ‖Δc‖ agrees with `run_flow_steps` to five digits and the e_c floor is ≈ 0.008. The table above and the figures are from after the fix (brightness L_VLM went 0.05 → 0.12). Stale files are kept in the session scratchpad, not in `results/`.

**One draw sets max L_zz.** Draw 292 of 512 gives the largest e^zz ratio in every condition inspected (flow steps 8–9;
75–130 against a 99th percentile of 1–2). It is a real trajectory, not float noise. The uniform-constant theorem is
therefore set by a 0.2% event, which is why B diverges early; constants per trajectory inside the expectation
would cure it (CPU only, but a change to the theorem's statement, so left to the author).

**For the paper text:** see "Remarks on the theory of Section 3.3" in ALIGNMENT.md.

---


Written at the end of the session that set up the experiment plan, reviewed it, and fixed what the review found.
The three specs and the six review documents beside this file hold the detail; this is what changed and what is open.

## The scientific position

The bound paper's message is unchanged and is not up for revision. The one result that looked like it threatened
the message does not:

- The first-order term converges to the measured deviation as ‖Δo‖ → 0 at **every** frame. Measured by the median
  of the per-draw ratios (`rel_median`), the error falls with log-log slope ≈ 1 to 0.01 on brightness and 1e-3 on
  the patch families. At ‖Δo‖ = 0 it is exactly zero, structurally.
- What differs between frames is the **radius** of the linear neighbourhood, and a clean-side measurement predicts
  it: `n_eff` of the endpoint gain ‖Π T_{N,0} w‖. What separates the frames is the *concentration* of that gain, not
  its size — the Π-scoped medians sit within a factor of 2 of each other (0.0054 to 0.0112 across all five) while
  their `n_eff` spans 1 to 407. The same Jacobian products carry both the prediction and its quadratic remainder, so
  a frame whose gain rests on a few draws has a first-order rms that does too.

Measured across all five frames (16 random tangents, 512 draws, clean side only, ~9 min/frame):

| frame | median n_eff of the gain | range over tangents | n_eff of the prediction |
|---|---|---|---|
| `object_t5_pregrasp` | 1 | [1, 3] | 2.6 |
| `spatial_t2_pregrasp` | 2 | [1, 3] | 2.3 |
| `object_t5_step40` | 4 | [1, 81] | 2.5 |
| `object_t2_step25` | 347 | [15, 398] | 25.3 |
| `spatial_t0_step20` | 407 | [373, 423] | 507.6 |

The left column uses only the clean observation; the right is how concentrated the first-order prediction turned out
to be. The ranking matches over three orders of magnitude, so the gain is an a-priori check on whether the bound's
rms will summarise its cloud at a given frame. The range matters as well as the median: `spatial_t0_step20` is
uniformly well conditioned while `object_t2_step25` varies by a factor of 25 with the direction probed. Both frames
where it fails hardest are two steps before the gripper closes.

- The concentration is real but is an **estimator** property, not a defect of the bound: `n_eff_true` (the measured
  deviation) stays near 500 on the same draws. Two draws own ~99.8% of the squared error, and they diverge only in
  the last two Euler steps.

Two claims made earlier in the session were **withdrawn** after measurement:

- "The accumulated residual is not second order (slope 1.16)" — an artifact of fitting across the breakdown point.
  In-regime the slope is ≈ 2, as the theory says. Do not put the 1.16 number in the paper.
- "The linearization fails at some frames because their action distribution is multimodal" — the bound is a coupling
  bound; P and Q are arbitrary and modality is irrelevant to it. The test that appeared to support multimodality was
  a false positive (Sarle's coefficient fires on platykurtic data).

## What changed in the code

- `robustness_bound/flow_deviation.py`: `n_eff`, `rms_interval`, `prediction_error` (with `rel`, `rel_median`,
  `corr`, `n_eff`, `n_eff_true`, `n_eff_resid`) and `residual_channels`. `bound()` now documents that it is an
  a-posteriori quantity, because its residual needs the perturbed trajectory.
- `frame_analysis/state_gain.py` + `scripts/run_state_gain.py`: the a-priori gain of the clean state Jacobians,
  measured in the executed coordinates Π, 16 random tangents, reusing a finished `flow_steps/clean.npz`.
- `plotting/summary_frames.first_order_validation`, `plotting/state_gain.py`, `plotting/residual_channels.py`.
- `plotting/style.save` now pads the cropped box out to exactly `TEXTW`, so every figure prints at the same font
  size. Previously they ranged 4.83–5.50 in and were rescaled by different factors at `\textwidth`.
- `tests/test_flow_diagnostics.py`, 9 tests.

## Perturbation grids: do not extend them downward again

Brightness, pixel noise and wrist yaw act on **uint8** pixels. Below θ ≈ 0.01 a smaller level does not shrink ‖Δo‖
along a fixed direction — it turns the direction as the rounding threshold sweeps the histogram, and at brightness
×1.002 the image is bitwise unchanged (‖Δo‖ = 0). The floors are brightness 0.02, noise 0.005, wrist yaw 0.05, and
`run_flow_steps` now refuses a condition whose ‖Δo‖ is 0.

The **patch directions perturb in the float domain** and already reach ‖Δo‖/‖o‖ ≈ 5e-5, three decades below
brightness ×1.05. They are the sweep that probes the linear regime, and they were on disk before any of this.

## The committee's standing "do not do" list

Carried from the local-neighbourhood review, which was right:

1. No further `flow_steps` conditions — no new doses, no new frames, no new families. The answer does not change.
2. No dose below the uint8 floor for brightness / noise / wrist yaw.
3. ~~Skip the e^zz / e^zc split.~~ **OVERRULED, and the review was wrong.** Its premise was that the state pair is
   the smaller channel, which came from `spatial_t0_step20` alone (state/context 0.28-0.82 there). Across all five
   frames the ratio reaches **5.7**, so the state pair frequently dominates. The split was built and run; see
   "The three-way residual split" below. The lesson is the mirror of the one at the end of this list: a
   recommendation to *skip* a measurement the theory section promises deserves more scrutiny than one to skip a
   nice-to-have.
4. No more tangents or frames for `state_gain` beyond one run at 16 tangents. It is an explanatory figure.

The pattern worth remembering: both excursions this session were attempts to move a number by collecting more data,
when the number was wrong because of **how it was computed**. Before the next GPU job, ask whether the statistic is
the problem.

## The three-way residual split (eqs. 46-48)

Built and run at the user's direction after the review advised against it. `frame_analysis/flow_residuals.py` +
`scripts/run_flow_residuals.py`, ~98 s per condition, 1.5 h per frame, reusing the clean trajectory of
`run_flow_steps`. The three terms reduce to velocity differences, so only **v(z'_k | c)** -- the perturbed state
under the clean context -- is an evaluation no earlier run had. The run proves the identity on its first condition
and aborts if it fails; measured gaps are 4e-9 to 8e-8 against scales of 1e-2 to 1.

The result the two-way split could not show, at `object_t5_step40`, k = N:

| condition | e^zz (state) | e^cc (context) | e^zc (mixed) |
|---|---|---|---|
| brightness ×1.05 | **1.28e-02** | 1.17e-04 | 1.84e-04 |
| brightness ×1.4 | **7.32e-02** | 1.13e-02 | 1.58e-02 |
| noise 0.05 | 1.76e-02 | **2.73e-02** | 6.75e-03 |
| wrist yaw 2° | 5.51e-01 | 4.53e-01 | 3.81e-01 |

That single frame suggested the dominant channel depends on the family. **It does not** -- across all five frames
and every level, state curvature dominates for every family, and only the margin differs:

| family | state wins | context wins | mixed wins | median e^zz / e^cc | state overtakes at |
|---|---|---|---|---|---|
| brightness | 31 | 13 | 1 | 6.41 | k = 8 |
| noise | 32 | 17 | 1 | 3.33 | k = 9 |
| wrist_yaw | 42 | 23 | 5 | 1.53 | k = 10 |
| patch_worst | 42 | 13 | 0 | 16.66 | k = 8 |
| patch_random | 40 | 15 | 0 | 11.97 | k = 9 |

So the residual is overwhelmingly **state curvature**, born in the last two or three Euler steps. The old two-way
split lumped e^zz with e^zc and could not say this. The context channel still tracks the total through k ~ 6, which
is why the accumulated view in `residual_channels` looks context-dominated: it is, early, and then it is not.

This was the third single-frame reading this session to point the wrong way, after the slope-1.16 claim and the
review's "the state pair is the smaller channel". Treat any number from one frame as a hypothesis.

## Renaming and figure changes, later the same day

"dose" is gone from the repo at the user's request: `results/*/perturbation_scale/`, `perturbation_scale.json`, and
the figures `perturbation_scaling`, `perturbation_scaling_observation`, `perturbation_scaling_context`. The old
`dose_first_order` became `first_order_ablation` (appendix: rows 1-3 of the first-order trajectory).

`perturbation_scaling` is the main figure and carries exactly four series -- W2, paired RMS, the first-order term
and the clean-vs-clean floor -- all read from `flow_steps.json` so no panel mixes draw counts.
`perturbation_scaling_observation` adds the bound against ‖Δo‖ with every family on one axis; it shows that at equal
‖Δo‖ the wrist yaw moves the actions one to two decades more than brightness, so where the perturbation lands
matters more than its size. `probability_mass` went from five series to three.

**The floor is on the W2 figures only.** Finite-sample OT noise between two clean samples is 0.379 at 512 draws,
comparable to real shifts at small perturbations, so it belongs there. It is deliberately absent from the per-step
figures: those plot shared-noise differences that are exact by construction (Δc = 0 gives δ ≡ 0), so their true
floor is float32 roundoff at ~1e-7, six decades below anything plotted. A clean-vs-clean *paired* line there would
be 0.672 -- the width of the action cloud, larger than genuine measured shifts -- and would wrongly suggest the
measurements are noise.

## Figure review outcome

Final scores from the presentation review (accuracy / paper-worthiness / clarity / efficiency / clean-code, bar 4):

| figure | score | note |
|---|---|---|
| `residual_channels` | 5 / 4 / 4 / 4 / 4 | clears |
| `summary_state_gain` | 5 / 5 / 4 / 3 / 4 | efficiency fixed by narrowing to 0.62 × TEXTW |
| `summary_first_order_validation` | 4 / 5 / 4 / 4 / 3 | clean-code fixed by the guide anchor below |

Every defect that review named has been fixed and the figures regenerated. The one that mattered: the slope-1 guide
was anchoring on the `axhline` artist, whose `get_xdata()` is `[0, 1]` in **axes fraction**, so the point (1, 1) won
`min()` for every family whose data starts above x = 1 and the guide floated decades away from the curve. Checking
the data minima did not catch it, because the bug was in which artists were scanned, not in the data.

**Caption requirement, non-negotiable.** In `summary_first_order_validation` the solid curves are the *median* of the
per-draw ratios and the dotted ones the *ratio of rms*. The rms is the quantity the bound is built from; the median
is not. The caption must say so, or the figure reads as validating the bound when what it shows is that the typical
draw converges while the bound's own statistic need not. That is the stronger and more honest claim, but only if
stated. The docstring now carries this; the LaTeX caption must too.

## Open decisions

- The `figures/final` vs `figures/appendix` split. The presentation review recommends four main-body slots: the
  bound itself, `summary_first_order_validation`, `summary_state_gain` (as a matched pair with the former), and one
  existing result figure. Not yet implemented — `make_figures` still writes one flat directory.
- The downstream-success experiment. The pre-check found the linearity radius varies as much *within* a task as
  between tasks (the two `object_t5` frames span brightness 98-132 and the whole patch range 0.17-1.82), so a
  task-level success rate correlated against it is confounded. Two designs are on the table: the weaker but clean
  claim that tasks differ in the level at which they fail, or perturbing only from the study frame onward so each
  measured frame is paired with its own outcome. The second tests the mechanism; neither is built.
- The `vla_flow` conda env is **incomplete** (33 packages, no torch, no scipy), so the environment the README
  specifies is not the one that produced these numbers. `jlens` has the full GPU stack and `certificate` serves the
  CPU stages. Rebuild `vla_flow` per the README before the numbers are final.
