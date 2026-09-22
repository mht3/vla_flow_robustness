# Paper ↔ code alignment, draft (9) of the paper

Numbering of draft (9): Theorem 1 is the a-priori W₂ bound (eq. 49), Theorem 2 the probability bound
Q(A) ≥ 1 − m*_out(B) (eq. 56). Sec. 4.2 states that the empirical curvature ratios (eq. 61) are a-posteriori
diagnostics only, not the guarantee: the code's B with those constants is that diagnostic instantiation.

Each statement of the paper's Sections 3.4 and 4 against the code that produces it. Status: **OK** the code does what
the paper says; **FIXED** it did not and now does; **PARTIAL** in part; **GAP** it does not, with what closing it
costs. Revised after a three-member committee review (alignment, correctness, figures); what each found is in
`committee_*_round*.md` of the session scratchpad.

## Section 3.4 — the probabilistic bound

| paper | code | status |
|---|---|---|
| Theorem 2, `Q(A) ≥ 1 − m*_out(B)`, eq. 39–40 | `robustness_bound/region.transport_mass_bound` | **FIXED** — the code held a Wasserstein–Markov placeholder `max_ε [P(A_−ε) − B²/ε²]` and an envelope bound the draft no longer has. Both are gone. |
| Algorithm 3, greedy transport of the smallest margins | `region.transport_curve` + `region.outside_mass` | **FIXED** — sorted once per region, then every budget is one inverse lookup of the partial-sum map θ(j) (Chen, Kuhn & Wiesemann 2022, Thm 1 and the right-inverse argument after their Thm 2). Checked against a line-for-line Algorithm 3 to 1e-12, against the Blanchet–Murthy dual `inf_λ λB² + E(1 − λd²)₊`, against the Markov bound it must dominate, and by the committee on 4,000 adversarial inputs (4e-15) and an LP (3e-16). |
| margin `d(a)`, eq. 38; samples outside A leave for free | `region.transport_curve`; a non-finite distance raises | OK |
| actions in the policy's normalized units, eq. 34 | flow states `z` are the policy's normalized actions; `transport.executed` is S | OK |
| — (not in the paper) | `region.transport_budget`: `B_max(q) = θ((1−q)M)^½` (CKW Thm 2); figure `robustness_margin` | **NEW**, appendix. Ask the author whether "margin" may name it: the paper's margin is `d(a)`. |
| — (not in the paper) | `transport_mass_bound(..., alpha=)`, stored as `bound_dkw` | **NEW, optional**, off every figure (ε = 0.054 at 512 draws). DKW covers the *margins* for the population, given a valid B. It says nothing about whether B bounds W₂. |

**The theorem is a population statement and B is not yet a bound.** Without the slack of Section 3.3 `B = first-order term`, and on disk that term is *below* the measured W₂ in 104 of
275 conditions; with it, B rests on empirical constants. So no figure may call `1 − m_out(B)` a certificate: `style.region_label` says "Theorem 2 at the first-order term (a prediction)" while
the slacks are zero, and `style.bound_label` names the dashed curve the same way.

## Section 4.2 — the Wasserstein-2 comparison

| paper | code | status |
|---|---|---|
| "the a priori analysis uses only the clean observation, the known image perturbation, and quantities computed along the clean flow trajectory"; `Δĉ = J_VLM Δo`, eq. 43 | `frame_analysis/apriori.py`, `scripts/run_apriori.py` → row 0 (`delta_hat_prior`) | **FIXED; GPU run in progress.** The code's first-order term (row 1) used the **exact** `Δc = VLM(o′) − VLM(o)`, which needs the perturbed forward pass. Row 0 is one forward-mode jvp through the backbone at the clean o; the stage never forms a context of o′ (tested). The collector uses row 0 only from a run whose `run.json` and per-condition ‖Δo‖ and directions file match, records `bound.context`, and `style.bound_label` refuses to draw a figure that mixes the two. |
| Section 3.3, the a-priori Wasserstein-2 theorem: first-order term + (L_VLM/2)‖Δo‖² (E‖Σ S T J^c‖²)^½ + (h/2)(E(Σ ‖S T‖(L_zz r² + 2L_zc r ρ_c + L_cc ρ_c²))²)^½, envelope r_k, ρ_c | `flow_deviation.envelope`, `context_slack`, `flow_slack` (hand-checked in `tests/test_slack.py`); clean-side norms ‖J^z_k‖, ‖J^c_k‖, ‖S T_{N,ℓ+1}‖, ‖Σ S T J^c‖ by power iteration with jvp/vjp, `frame_analysis/operator_norms.py`, `scripts/run_operator_norms.py` (checked against dense SVDs); ‖J^c_k Δĉ‖ per step from `run_apriori` | **IMPLEMENTED, with three TODOs the code states.** (1) The constants are **empirical**: `collect_figure_data.curvature_constants` takes, per family (the Taylor bounds use the Jacobians' variation along the clean-to-perturbed segment only), the largest ratio of the paper's last paragraph met by any evaluated condition no larger than the one bounded; `B_q99` uses the 99th percentile over draws and steps instead. They are a-posteriori diagnostics, so B is a bound *under empirical constants*, never a certificate, and every legend says so. (2) Power iteration estimates norms from below, on 64 of the 512 draws. (3) The slack is computed at the endpoint k = N only. `B_exact_context` is the same bound with no error in the context estimate (row 1, measured ‖Δc‖, no backbone term). |
| M shared-noise draws; paired RMS, eq. 44 | `run_flow_steps` (512 draws, seed 2); `paired_rms` of each condition | OK |
| `W₂(P,Q)` by optimal assignment | `transport.w2` | OK |
| "the additional slack introduced by the shared-noise coupling" (last sentence of 4.2) | `coupling_excess = (RMS² − W₂²)^½` per condition | **FIXED.** Measured: paired RMS / W₂ − 1 ≤ 1.3e-2 over 275 conditions, median 0. The coupling costs nothing here. |
| clean-vs-clean estimate from independent clean sample sets | `collect_figure_data.clean_floor` | **FIXED** — it was measured at 1024 draws under 512-draw curves. Labelled "clean vs clean, independent draws", not "floor": 117 of 275 measured W₂ values lie below it, because shared noise resolves far beneath the noise of an unpaired comparison. |
| bound, paired RMS and W₂ "as the perturbation magnitude increases", with "the same brightness, pixel-noise, and wrist-camera perturbations" | `plotting/perturbation_scaling.py`, 1×3, the 8-bit operators in physical units | **FIXED** — was five series; now W₂, paired RMS, the dashed term, clean vs clean. |
| — the author's request of 20 Sep: every family at the same sizes ‖Δo‖ from 0.01 up | `conditions.RAYS`, `perturbations/image_direction.py`, `plotting/scale_axes.py` | **FIXED; GPU run in progress.** One direction per family at the frame (the secant to a reference level), scaled in float space to ‖Δo‖ = 0.01 … 500. This overrides the "no new conditions" rule of STATUS.md, at the author's request. Cost: ~2.6 h per frame for `run_flow_steps`, ~35 min for `run_apriori`. `run_flow_residuals` is **not** run on the rays. What the ray is per family (measured): brightness, the operator itself (cos 0.998 under halving the level); noise, one realisation (the 8-bit operator redraws its pattern at every level, cos 0.00); wrist yaw, a secant of a 0.2° rotation (cos 0.87–0.92), not its tangent. |
| "repeat this comparison across the Euler steps" | `plotting/flow_steps.py` (appendix) | **FIXED** — it drew the residual. Now W₂(P_k,Q_k), paired RMS and the recorded B_k per step, B_k from row 0 where it exists. |
| — the float32 resolution of the measurement | `conditions.CONTROLS`, `floors` and `resolved` in `flow_steps.json` | **NEW.** At ‖Δo‖ = 0.01 the brightness shift is 1.6e-5 action units and the measured error turns *up*: VLM(o′) carries roundoff comparable to the true Δc there. One control per family at ‖Δo‖ = 1e-4 measures that floor; points within ten floors are hollow. Row 0, a jvp, has no such floor. |

## Section 4.3 — the probabilistic experiment

| paper | code | status |
|---|---|---|
| R chosen from clean samples so A holds a specified fraction of P | `region.clean_region`: a distribution-free tolerance rank on held-out halves | OK, with a note for the text: the rank is conservative, so nominal 0.80 / 0.90 / 0.95 / 0.99 give `P̂(A)` = 0.856 / 0.940 / 0.967 / 0.992. Legends print `P̂(A)` beside the nominal value. |
| "several region sizes corresponding to different clean coverage levels" | `REGION_COVERAGES`; `probability_mass_regions` draws each region's map against its own measured Q(A) | **FIXED** |
| `P̂(A)`, `Q̂(A)`, eq. 46 | collector; Clopper–Pearson on `Q̂` kept in the data | OK |
| lower bound from the clean distribution and the a-priori B | `transport_mass_bound(r_clean, R, B)`, with the map at the ends of B's bootstrap interval and at the paired RMS | **FIXED** (Theorem 2); a priori once row 0 is run; a *bound* once B is. |
| the red note: two regions A1 ⊂ A2 and four numbers | any two of the four regions | OK as data |

## Section 4.4 — the a-posteriori analysis

| paper | code | status |
|---|---|---|
| `e_c = Δc − Δĉ`, eq. 48–49 | `scripts/run_context_error.py` → ‖Δc‖, ‖Δĉ‖, ‖e_c‖, cos | **FIXED; GPU run in progress** (~4 min per frame) |
| exact forcing `φ_k`, eq. 50 | `flow_deviation.forcing` from the stored `v_prime` | OK |
| `φ_k = J^c J_VLM Δo + J^c e_c + e^cc`, eq. 51 | accumulated along the flow by the row differences 0 → 1 → 2 | **FIXED with row 0**, in accumulated form. The one-step form is a GAP (one more jvp per step); nothing in Section 4 needs it. |
| the O(·) scalings after eq. 47 | `first_order_ablation`, `summary_first_order_validation` on the common axis | **PARTIAL** — slopes are visible on the rays; no figure fits them. |
| `e^zz, e^cc, e^zc`, eq. 53–55, `e_k` their sum | `frame_analysis/flow_residuals.py`. The sum is an algebraic identity of the code, so its 4e-7 agreement is a float check. The independent check: `e_0` of the residual stage equals `δ_1 − δ̂_1` of `run_flow_steps` to float32 roundoff in all 275 conditions (committee A). | OK |
| "propagate each residual through the remaining clean-point state Jacobians" | `residual_channels`: backbone linearization, context curvature, state pair — each **is** its propagated sum `Σ T e` | **PARTIAL.** Three channels, exact. Splitting the propagated state pair into zz and zc needs one more accumulated jvp per step (a rerun of the residual stage, ~+25%). The local split cannot stand in for it: the paper's own last paragraph says a large local residual need not matter at the endpoint. |
| the red note: row 0 against row 1, "how much more accurate would our bound be" | `first_order_ablation`, rows 0–3 as relative errors | **FIXED.** First numbers (32 draws): at ‖Δo‖ = 10 the a-priori row errs by 0.59–0.93 on the noise and yaw rays where the exact-Δc row errs by 0.11–0.25. The backbone's linearization is the dominant error. |

## Sections 4.1 and 5.4

| paper | code | status |
|---|---|---|
| Figures 1–3, the perturbed camera inputs | `camera_inputs_{brightness,noise,patch_*}` | **GAP:** no wrist-yaw version (a one-line CPU change, the PNGs are on disk), no pictures of the rays, and the brightness ×2.2 and noise 0.6 inputs were never rendered since the caps changed (`run_clouds`, ~2 min per frame). The draft's figures still show ×3 and 0.8. |
| which checkpoint | every result on disk is `lerobot/pi05_libero_finetuned`; the README says so | **ASK THE AUTHOR**: the README also says `models/pi05_libero_expert_050000` is "the checkpoint behind every number in the paper". |
| 5.4, downstream success | no script in this repo | **GAP, design only.** |

## For the paper text

- Eq. 31–33 bound the full state z_k; the experiments measure the executed chunk. Put S into them, or say once that
  the bound is applied to S z_N (S has norm 1, so every inequality survives).
- Say how R is chosen (a tolerance rank on held-out clean draws) and that nominal coverage is a lower confidence
  bound, not P(A).
- M is used for the camera count (eq. 9) and for the sample size (eq. 42).
- Π is the set of couplings in eq. 30 and 37; the code now writes S for the selector everywhere.
- A is a closed ball, so `A^c` is open and the infimum in eq. 38 is not attained: the worst case is a supremum no Q
  reaches. The bound is unaffected; the proof sketch should name the coupling and its disintegration.
- The a-priori term costs one jvp through the backbone plus N through the action expert, per perturbation direction,
  and then scales linearly in ‖Δo‖ for free. Worth saying in 4.2.

## Remarks on the theory of Section 3.3 (checked 21 Sep)

The derivation is consistent: the integral form of e_k, the one-step bound, the context radius ρ_c, the induction
for r_k and the three terms of the theorem follow, and the code's e^zz, e^cc, e^zc satisfy the same three
inequalities term by term (e^zz ≤ (h/2)L_zz‖δ‖², e^zc ≤ hL_zc‖δ‖‖Δc‖, e^cc ≤ (h/2)L_cc‖Δc‖²), which is what makes the
empirical ratios of the last paragraph the right diagnostics. Points for the text:

- **Uniform constants over p₀-almost every z₀ are a strong assumption here.** The data shows a few draws meeting
  local gains 15–45× the typical one in the last flow steps. The theorem holds unchanged with constants L(z₀) per
  trajectory inside the expectations, which is weaker to assume and tighter.
- **The second term is loose by construction for benign directions.** It multiplies ‖e_c‖ by the worst-case context
  gain ‖Σ S T J^c‖₂ (≈ 0.56 at `spatial_t0_step20`), while the brightness direction's actual gain is ≈ 3e-4 per unit
  of context. A directional version would need e_c's direction, which is not known a priori.
- The constants need only hold along the clean-to-perturbed segments, which the assumption already says; stating
  that they may be taken per perturbation direction makes the bound far less conservative (at `spatial_t0_step20`, L_VLM is ≈ 19,600 along the
  worst patch direction, 1,800 along the random patch, 23 along wrist yaw, 14 along pixel noise and 0.12 along
  brightness: five orders of magnitude). Each is flat across ‖Δo‖ within its family, i.e. e_c really is quadratic
  in ‖Δo‖ where it is resolved.
- "may are often unavailable" (typo). "throughout the local regime" after the envelope recursion can go: the
  theorem's hypothesis is what supplies the neighbourhoods.
- The state norm in r_k and the L's is over the full flow state (50 × 32), the first term over S z_N. The empirical
  flow constants here use the 50 × 7 real action coordinates that were stored; the padded coordinates are missing
  from numerator and denominator alike.
