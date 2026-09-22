# Design: curvature constants (no Lipschitz constants), sublevel-set regions, closed-form probabilistic bound

Repo: `/home/mht/research/vla/pi05_vla_analysis/vla_flow_robustness`. Paper: the PDF
`empirical_and_theoretical_scratch_work/_ICLR_27__..._(13).pdf` (17 pages; read with the `pages` parameter).

## What the paper now says (facts the design rests on)

- Eq. 16-17: Hessian response `∇²f(x)[v,w]` and the exact integral remainder
  `f(x+Δx) = f(x) + J Δx + ∫₀¹ (1-s) ∇²f(x+sΔx)[Δx,Δx] ds`.
- Eq. 19-23, 30: `δ_{k+1} = J^z_k δ_k + J^c_k Δc + e_k`, `δ_k = Σ_ℓ T_{k,ℓ+1} J^c_ℓ Δc + Σ_ℓ T_{k,ℓ+1} e_ℓ`.
- Eq. 31-34: `W₂(P_k,Q_k) ≤ (E‖Σ T J^c Δc‖²)^{1/2} + (E‖Σ T e_ℓ‖²)^{1/2}`.
- Section 4.2 (p. 7-8): a priori uses `Δĉ = J_VLM Δo` (Eq. 41) "together with the nonlinear slack terms derived in
  Section 3". The theorem with the constants is referenced as "Theorem ??" and is **not printed in this build**. Its
  constants are named there: "uniform operator-norm curvature bounds M_zz, M_zc, M_cc, and M_VLM over the complete
  local neighborhoods ... bound second-order variation over arbitrary perturbation directions and arbitrary admissible
  points within those neighborhoods and therefore cannot in general be identified from a finite collection of realized
  perturbation trajectories." Eq. 43 gives the a posteriori curvature scales
  `2‖e^zz_k‖/(h‖δ_k‖²)`, `‖e^zc_k‖/(h‖δ_k‖‖Δc‖)`, `2‖e^cc_k‖/(h‖Δc‖²)`, `2‖Δc − J_VLM Δo‖/‖Δo‖²`.
- Section 3.3: `A_c = {a : f(a) ≤ c}` (sublevel set of e.g. `f = −log p`), `d(a) = inf_{ã∉A_c} ‖a−ã‖`, any lower bound
  on d is admissible. **Theorem 1**: `Q(A_c) ≥ sup_{λ≥0} { E_{a∼P}[min{1, λ d(a)²}] − λ B² }`. Eq. 45-47: Monte
  Carlo estimates and the sample version `max_λ (1/M) Σ min{1, λ d_i²} − λ B²`.
- The user's instructions: drop all Lipschitz constants, compute curvature constants (uniform directional curvature
  constants, operator norms not Frobenius), sublevel sets of a negative log density for A at 70/80/95 % clean
  coverage, the accurate Theorem 1, sanity plot of clean samples with the sublevel sets in PC1-PC2, object_t2_step25
  first, iterate if the bound is not tight.

## What the code has today (and what goes)

`robustness_bound/flow_deviation.py` implements exactly the Taylor structure above, but its constants `L_zz, L_zc,
L_cc, L_VLM` are **empirical residual ratios** (Eq. 43 quantities) maxed over draws, flow steps and "calibration
scenes" (other frames of the task), i.e. Lipschitz constants of the Jacobians estimated from realized trajectories.
Envelope: `r_{k+1} = ‖J^z_k‖ r_k + ‖J^c_k Δĉ‖ + ‖J^c_k‖ (L_VLM/2)‖Δo‖² + (h/2)(L_zz r_k² + 2 L_zc r_k ρ_c + L_cc ρ_c²)`,
`ρ_c = ‖Δĉ‖ + (L_VLM/2)‖Δo‖²`; bound
`B = rms(S δ̂_N) + (L_VLM/2)‖Δo‖² rms(σ) + (h/2) rms(Σ_ℓ τ_ℓ (L_zz r_ℓ² + 2 L_zc r_ℓ ρ_c + L_cc ρ_c²))` with
`σ = ‖Σ S T_{N,ℓ+1} J^c_ℓ‖₂`, `τ_ℓ = ‖S T_{N,ℓ+1}‖₂` per draw (exact SVD of the 70-row maps; `operator_norms.py`).
On object_t2_step25 this B is ≥ W₂ everywhere but vacuous early: brightness B/W₂ = 1.13 (‖Δo‖ = 0.01), 1.9 (0.05),
8 (0.2), ∞ (≥ 20); noise and wrist yaw B/W₂ ≈ 5 and 3 already at 0.01 (context slack > first-order term); the
quadratic envelope diverges (`inf`) once `L_zz r h/2 ~ 1`. Max-over-draws L_zz = 2474 while its 99th percentile ≈ 2:
one draw sets the constant.

Region: `region.py` uses a **ball** `A = {‖a − ā‖ ≤ R}` and the fractional-knapsack `1 − m_out(B)` (which equals
Theorem 1 by LP duality — see D4).

## Decisions for the committee (vote each: ACCEPT / REJECT with a one-line reason)

### D1. The a priori theorem as implemented (reconstructed; the PDF's Theorem ?? is missing)

Hypotheses (operator norms; `‖·‖` on vectors is ℓ2 of the vectorized object, on maps the spectral norm):
`‖∇²VLM(o)[v,v]‖ ≤ M_VLM ‖v‖²`, `‖∇²_zz u_{t_k}[v,v]‖ ≤ M_zz ‖v‖²`, `‖∇²_zc u_{t_k}[v,w]‖ ≤ M_zc ‖v‖‖w‖`,
`‖∇²_cc u_{t_k}[w,w]‖ ≤ M_cc ‖w‖²` on the neighbourhoods the segments `o + sΔo`, `(z_k + sδ_k, c + sΔc)` lie in.
Since `ψ_k = z + h u`, the Taylor remainders give `‖e_c‖ ≤ ε_c := (M_VLM/2)‖Δo‖²`,
`‖e_k‖ ≤ (h/2)(M_zz‖δ_k‖² + 2 M_zc‖δ_k‖‖Δc‖ + M_cc‖Δc‖²)`, `‖Δc‖ ≤ ρ_c := ‖Δĉ‖ + ε_c`.
Write `δ_k = δ̂_k + ε_k` with `δ̂` the a priori row 0 (`δ̂_{k+1} = J^z_k δ̂_k + J^c_k Δĉ`). Then
`ε_{k+1} = J^z_k ε_k + J^c_k e_c + e_k`, `ε_0 = 0`, so per draw
`q_{k+1} = ‖J^z_k‖ q_k + ‖J^c_k‖ ε_c + (h/2)(M_zz r_k² + 2 M_zc r_k ρ_c + M_cc ρ_c²)`, `r_k := ‖δ̂_k‖ + q_k`, `q_0 = 0`,
and
`W₂(P,Q) ≤ rms(S δ̂_N) + ε_c rms(σ) + (h/2) rms(Σ_ℓ τ_ℓ (M_zz r_ℓ² + 2 M_zc r_ℓ ρ_c + M_cc ρ_ℓ²))`.
**Change vs today:** the envelope carries the known first-order trajectory `‖δ̂_k‖` per draw exactly and applies the
operator norms `‖J^z_k‖` only to the unknown part `ε_k` (today `r` itself is propagated through `‖J^z_k‖`, which
overestimates even the first-order part). Strictly valid (‖δ_k‖ ≤ ‖δ̂_k‖ + ‖ε_k‖), a priori, and the constants are
allowed to depend on the draw `z_0` (the expectation is over z_0; a per-trajectory constant inside it is valid).
The same theorem at flow step k (S on the executed coordinates of z_k) is kept (`bound_flow_steps` figure).
The "true Δc" curve: same with `e_c = 0`, `Δĉ → Δc` (row 1), for the paper's dotted line.

### D2. The constants are computed second derivatives, not residual ratios

Implementation: Hessian responses by autodiff, `∇²f(x)[v,w] = d/dε J_f(x+εv) w |₀`, as nested `torch.func.jvp`
(forward-over-forward), with a central-difference cross-check `[J(x+εv)w − J(x−εv)w]/(2ε)` in a GPU test.
Two flavours, both stored, both reported on object_t2_step25:

- **(U) uniform over directions** — the theorem's constants as the paper states them, estimated at the clean points
  by a higher-order power method: `sup_{‖v‖=1} ‖H[v,v]‖` (symmetric ⇒ the diagonal attains the operator norm),
  alternating `y ← H[v,v]/‖·‖`, `v ← top |eigen|vector of Σ_i y_i H_i` (power iteration on the HVP); for the mixed
  M_zc, alternating over (v, w, y). Like the existing power iteration for σ, τ, this approaches the norm from below,
  which is documented. Cost: ~1-2 h per frame at 64 draws.
- **(D) directional along the a priori known directions** — `M_VLM(u)` with `u = Δo/‖Δo‖`; per draw i and step k,
  `M_zz = ‖∇²_zz u[v̂,v̂]‖` with `v̂ = δ̂^i_k/‖δ̂^i_k‖` (row 0, a priori), `M_cc = ‖∇²_cc u[ŵ,ŵ]‖` with `ŵ = Δĉ/‖Δĉ‖`,
  `M_zc = ‖∇²_zc u[v̂,ŵ]‖`, all at the clean point `(z^i_k, c)`. These are the second derivatives along the segment's
  direction at its start; the theorem's "uniform over the neighbourhood" hypothesis is then that the curvature
  along the segment does not exceed its value at the clean point in that direction. This hypothesis is checked
  **a posteriori** with the paper's Eq. 43 ratios (which are segment averages of the same directional curvature):
  a condition where a ratio exceeds its (D) constant is reported (a `violations` table) and its bound is drawn
  hollow. Row 0, and so (D), is the same for every size of a ray or patch direction (direction fixed) — computed
  once per direction, like row 0 today. Cost: minutes per frame.
  Optional diagnostic (not a priori, since it evaluates the model at `o + sΔo`): the same along a grid s ∈ (0, 1].

Everything is named `M_*`; all L_* names, the calibration-scene machinery (`calibrated_constants`, `constants_at`,
`check_scenes`, `enclosed_until`, `--calibration-scenes`) and `violations` against calibrated L's are deleted.
`curvature_ratios` (Eq. 43) stays as the a posteriori diagnostic and feeds the (D) check.

### D3. Norms

M_* are operator norms of the Hessian bilinear maps (sup over unit directions of the ℓ2 norm of the response);
`‖J^z_k‖, ‖J^c_k‖, τ_ℓ, σ` spectral norms (exact SVD of the 70-row maps where they end in S, power iteration
otherwise); `‖Δo‖, ‖Δc‖, ‖Δĉ‖, ‖δ_k‖` are ℓ2 norms of the vectorized objects (Eq. 12 "vectorized forms"), which
for the K/V tensors coincide numerically with the Frobenius norm; the code stops calling them "Frobenius" in the
bound (`dc_norm`), the data keys `dc_fro` are kept for backward compatibility of stored runs. Every operator norm is
listed in one docstring table (`flow_deviation.py`).

### D4. Region and Theorem 1

- `f(a) = −log p(a)` with p a Gaussian fitted to the first half of the clean calibration draws (mean, Ledoit-Wolf
  shrunk covariance; 70 dims, 2048 draws); `c` = empirical quantile of f on the second half at coverage
  q ∈ {0.7, 0.8, 0.95} (nested by construction). `d(a)`: the exact Euclidean distance from an interior a to the
  ellipsoid `{f = c}` (one eigendecomposition; per sample a 1-D monotone root find), 0 outside.
  The ball is kept as the special case `Σ = I` for regression tests only.
- Theorem 1 exactly as Eq. 47: `max_{λ≥0} (1/M)Σ min{1, λ d_i²} − λB²`, solved exactly (concave, piecewise linear
  in λ; the maximum is at λ = 0 or a breakpoint 1/d_i²). A test asserts it equals the fractional-knapsack value
  (LP strong duality) on random instances, so the old numbers are reproduced in the ball case.
- `markov_mass_bound`, `transport_budget`, DKW band: removed from the figures (not in the paper); `B_max(q)`
  removed. (Keep? — vote.)

### D5. Figures

- `probability_mass_{0.7,0.8,0.95}`: Q(A_c) Monte Carlo, Theorem 1 at B and at the true-Δc bound, P̂(A_c), one
  figure per coverage (same layout as today).
- New sanity figure `region_pc_plane`: the clean calibration samples on the PC1-PC2 plane of the clean cloud,
  coloured by the smallest sublevel set they belong to (70 / 80 / 95 / outside), with the three sets drawn as the
  orthogonal shadows of the ellipsoids on the plane (nested). Per frame.
- Every other figure re-rendered with the new B (all five frames).

### D6. Order of work

1. CPU: region + Theorem 1 + tests; flow_deviation rewrite + tests (theorem on toy recursions).
2. GPU (tmux): `run_curvature` on object_t2_step25: (D) for every direction, then (U) at 64 draws. Compare with
   Eq. 43 ratios from the stored residual runs (a posteriori check).
3. Collect + figures for object_t2_step25; report B/W₂ per family and size for (U) and (D). If neither is tight,
   iterate (candidates, in order of faithfulness: per-step segment sup; the propagated directional backbone term
   `‖Σ S T J^c ∇²VLM[u,u]‖` instead of `M_VLM σ`, which changes a constant's definition and needs the author).
4. All frames; summary.
