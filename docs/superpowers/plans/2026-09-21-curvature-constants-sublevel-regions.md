# Curvature constants, sublevel-set regions, Theorem 1 — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Replace the empirical Lipschitz-style constants L_* by computed Hessian curvature constants M_* (operator
norms), rebuild the a priori W₂ bound on them, replace the ball region by sublevel sets of a Gaussian −log p with the
exact Theorem 1 (Eq. 47), and re-render every figure — object_t2_step25 first.

**Architecture:** `robustness_bound/` holds the CPU theorem (envelope, bound, region, Theorem 1); `frame_analysis/
curvature.py` computes Hessian responses on the policy (nested `torch.func.jvp` on the action expert, central
differences of the VLM jvp for the backbone); `scripts/run_curvature.py` writes `results/<frame>/curvature/`;
`collect_figure_data` assembles B from `apriori/`, `operator_norms/`, `curvature/`; `plotting/` renders three
`probability_mass_<q>` figures and the PC-plane region figure.

**Tech Stack:** Python 3.12, numpy, scipy, torch 2.7 (`torch.func.jvp`), matplotlib, pytest. GPU runs in tmux
(session `curv`), conda env `vla_flow`.

**Spec:** `docs/superpowers/specs/2026-09-21-curvature-constants-design.md` plus the committee conditions below.

**Paper draft 14** (received during execution) restores Section 3.3: Theorem 1 = eq. 47 with the envelope eq. 46,
the probability bound is Theorem 2 (eq. 53); the code follows draft 14 (see STATUS.md, 21 Sep late).

## Global Constraints

- No `L_*` names, no calibration scenes, no `violations` against calibrated constants anywhere after Task 7.
- Constants are named `M_zz, M_zc, M_cc, M_VLM`; every norm on a map is a spectral/operator norm; vectors are ℓ2 of
  the vectorized object (documented once in `flow_deviation.py`).
- (D) constants are labelled "assumed local curvature, validated a posteriori"; (U) "power-iteration estimate (from
  below)". Nothing is called certified.
- "Theorem 1" is the probabilistic bound (Eq. 40/47); the W₂ bound is "the a priori bound".
- All norms of flow states in the envelope are over the FULL state (50 × 32); the executed chunk enters only through S.
- GPU jobs run inside tmux session `curv`; float32, `exact_numerics()`.
- Do not commit unless the user asks (the repo has unrelated uncommitted work).

---

### Task 1: Region — Gaussian sublevel sets, exact margin, Theorem 1 (Eq. 47)

**Files:** rewrite `src/vla_flow_robustness/robustness_bound/region.py`; rewrite `tests/test_region.py`.

**Interfaces (produces):**
```python
def fit_density(samples) -> dict          # {"mu", "cov", "evals", "evecs", "shrinkage"}  (Ledoit-Wolf shrunk covariance)
def nll(density, a) -> np.ndarray         # f(a) = 1/2 (a-mu)^T cov^{-1} (a-mu), [M]
def level(density, held_out, coverage) -> float   # c: empirical quantile of f on held_out
def margin(density, c, a) -> np.ndarray   # d(a): exact distance to {f = c} for f(a) <= c, 0 outside
def mass_bound(d, B) -> float | np.ndarray   # Theorem 1, Eq. 47, exact max over lambda in {0} u {1/d_i^2}
def transport_curve(d), outside_mass(theta, B), budget(d, coverage), markov_mass_bound(d, B)   # kept for tests/appendix code paths
```

- [x] Step 1: tests — duality (`mass_bound == 1 - outside_mass(transport_curve)` on random margins incl. zeros, B in
  {0, 1e-3, 0.3, 1, 5}); limits (B = 0 → fraction with d > 0; huge B → 0; all-zero d → 0; vectorised B); margin equals
  a brute-force SLSQP minimum over the boundary in 3-D from many starts and is never above it; ball special case
  (`cov = I`, c = R²/2) gives `max(R − ‖a‖, 0)`; levels nest and cover their quantile; Theorem 1 ≥ Markov on a grid;
  `budget` inverts `mass_bound`.
- [x] Step 2: run, expect failures. Step 3: implement (docstring: Section 3.3, Theorem 1, the kink argument, the
  fallback lower bound `sqrt(λ_min)(ρ − r)` when the bisection root is not certified on the boundary). Step 4: green.

### Task 2: The theorem on the CPU — envelope carrying ‖δ̂_k‖ exactly, M_* constants

**Files:** modify `robustness_bound/flow_deviation.py`; rewrite `tests/test_slack.py`.

**Interfaces:** `CONSTANTS = ("M_zz","M_zc","M_cc","M_VLM")`; a record = `{du_norm, dc_hat_norm, h,
first_order_norm [N+1, draws] (full-state ‖δ̂_k‖), norms {a,b,tau,sigma}, step_norms, constants {M_zz|M_zc|M_cc:
scalar | [N] | [N, draws], M_VLM: float}}`; `envelope(record) -> (r, q, rho_c)`; `context_slack`, `flow_slack`
unchanged signatures; `curvature_ratios(...) -> {"M_zz", "M_zc", "M_cc"}` (Eq. 43); `violations(ratios, constants)`.

- [x] Step 1: tests — zero constants ⇒ q = 0, r = ‖δ̂‖, slack 0; the recursion by hand on a 3-step 2-draw record
  (`q_{k+1} = a q_k + b ε_c + (h/2)(M_zz r² + 2 M_zc r ρ + M_cc ρ²)`, `r_k = ‖δ̂_k‖ + q_k`, `context_slack = ε_c rms σ`,
  `flow_slack = (h/2) rms Σ τ_l curve(r_l)`); per-step-and-draw constants used at their own index; ratios and
  violations counting.
- [x] Step 2-4: implement (a norms table in the module docstring: which are operator norms, which ℓ2 of vectorized
  objects, which are exact and which from below), green.

### Task 3: Hessian responses on the policy — `frame_analysis/curvature.py`

**Files:** create `frame_analysis/curvature.py`; create `tests/test_curvature.py` (gpu, sim, slow).

**Interfaces:**
```python
hessian_response(policy, c, z, k, dz=None, dc=None, dz2=None, dc2=None) -> [B, chunk, 32]   # ∇²u[(dz,dc),(dz2,dc2)], nested jvp, sign of u = -v
directional_flow_constants(policy, c, z, dc_hat, batch) -> {"M_zz","M_zc","M_cc": [N, draws], "first_order_norm": [N+1, draws]}
vlm_curvature(policy, o, u, c1, eps_ladder=(0.25, 0.5, 1, 2)) -> {"M_VLM", "eps", "ladder", "gap", "response"}   # central difference of context_tangent, Richardson-checked
uniform_flow_constants(policy, c, z, batch, iters, inner, seed) -> {"M_zz","M_cc","M_zc": [N, draws]}   # (U), higher-order power method (Task 8)
```
- [x] Step 1: GPU test — nested jvp vs central difference (rel < 5 %), (D) constants scale free in the tangent, shapes.
- [x] Step 2-3: implement; run the test in tmux until green.

### Task 4: `scripts/run_curvature.py`

- [x] Modelled on `run_apriori.py` (reuse `unit_direction`, `unclipped`, the `scaled` logic): per direction once,
  `context_tangent` → `directional_flow_constants` + `vlm_curvature`; writes `<id>.npz` (`M_zz, M_zc, M_cc,
  first_order_norm, vlm_response_i`) and `conditions.json` (`du_norm, dc_hat_norm, M_VLM, vlm_eps, vlm_ladder,
  vlm_gap, scaled`); `--common` (rays + patch directions), `--coarse`, `--n 64`, `--batch 16`.
- [x] Smoke run on object_t2_step25 `--common` in tmux; add the stage to `reproduce.sh` / `reproduce_frames.sh`.

### Task 5: `collect_figure_data.py`

- [x] Delete `curvature_constants`, `violations`, `constants_at`, `calibrated_constants`, `enclosed_until`,
  `check_scenes`, `--calibration-scenes`, `BUDGET_*`, `REGION_ALPHA`; `REGION_COVERAGES = (0.7, 0.8, 0.95)`.
- [x] `regions_from(calib, clean)`: density on the first half, levels on the second half, membership / P̂ / margins on
  the clean flow-steps draws; `shadow_ellipse(density, c, U)`; tests in `tests/test_collect_regions.py` (nesting,
  margins zero outside, shadow contains every inside sample's projection).
- [x] Bound record from `curvature/` (+ `apriori/`, `operator_norms/`); violations from `context_error.json`
  (M_VLM) and residual runs (flow); `probability_mass.json` with `regions[str(q)]` rows `{Q, Q_cp, bound, bound_lo,
  bound_hi, bound_exact_context, bound_at_paired_rms}`; `region_plane.npz`.
- [x] Fix `tests/test_collect_prior.py`; run the collector on object_t2_step25.

### Task 6: Plotting

- [x] `probability_mass.plot(mass, steps, out, coverage, name)` for each coverage; legend "Theorem 1 at the a priori
  bound B" / "… at the bound with the true Δc"; drop `plot_budget`, `markov`, `plot_regions`.
- [x] New `plotting/region_plane.py` (samples coloured by smallest containing set; shadow ellipses; caption text in
  the docstring says membership is 70-D). `make_figures`: three coverages + region plane; drop markov/budget figures.
- [x] `style.py` labels (M not L, Theorem 1), `perturbation_scaling` "all M = 0" label. Render object_t2_step25 and
  look at the PNGs.

### Task 7: Remove every L-trace; README

- [x] grep `L_zz|L_VLM|L_cc|L_zc|calibrat|Lipschitz|Theorem 2|m_out|enclosed` in `src tests README.md reproduce*.sh
  docs/experiment_plan/STATUS.md` (STATUS: add a dated section, do not rewrite history); README notation/figure/stage
  tables; `pytest -m "not gpu and not sim"` green; `ruff check` clean.

### Task 8: object_t2_step25 tightness, (U), iterate

- [x] Table per family and size: W₂, first-order, slacks, B, B/W₂, true-Δc B/W₂, violations. Compare to the saved
  old numbers (copy old `flow_steps.json` to the scratchpad first).
- [x] (U) screen with the (D) M_VLM and σ; run `uniform_flow_constants` at 16 draws for the reference numbers.
- [x] `run_flow_residuals --common` on the rays (a posteriori Eq. 43 check of (D)).
- [x] Report; decide with the user on the propagated-response variant (needs the author).

### Task 9: All frames

- [ ] `run_curvature` on the other two frames with a-priori data (tmux, in progress), collect, figures, summary;
  check every PNG. The two pre-grasp frames have no a-priori run and keep their prediction-only figures.
- [ ] `run_flow_residuals` with full-state norms on object_t2_step25 (queued): the unbiased eq. 56 refutation check.
- [ ] Author decisions: the propagated Hessian response for the context term (candidate 2); whether to state the
  refined envelope (`B_refined`, < 15 % gain, so probably not).
