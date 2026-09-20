# Review 1 — Accuracy and theoretical correctness

Reviewer lens: accuracy / theoretical correctness. Everything below was checked against
`/home/mht/research/vla/pi05_vla_analysis/vla_flow_robustness` source and against the stored
`data/figures/pi05_libero_finetuned/<frame>/flow_steps.json` and
`results/pi05_libero_finetuned/<frame>/flow_steps/*.npz` (5 frames × 53 conditions, 512 draws), not taken on
the specs' word. Where I reproduce a spec's number I say so; where I disagree I show the computation.

**Headline: the plan does not pass.** Not because of the two acknowledged theory gaps — those are handled
honestly — but because of two *measurement* facts that none of the three specs knows about, and which
invalidate several of the proposed findings. They are in §B.1 and §B.2 and they are the most important part
of this review.

---

## A. Adjudication of claims 1–10

### Claim 1 — Grönwall slack, κ = 6.216 calibrated as q0.90 on one held-out frame; 92.9 % coverage, median ρ = 13.5

**Verdict: arithmetic CORRECT and exactly reproducible; framing PARTIALLY HONEST; "one frame" is NOT enough;
and yes, the design as written risks implying a certificate.**

I reimplemented the recipe from the spec
(`spec_w2_prob.md:274` — `S_0=0, S_{k+1}=g_k S_k + κ(D_k+F_k)²`, `F_k=(D_{k+1}−g_k D_k)_+`, `g_k≡1`) and got:

```
kappa q0.75 = 2.146   q0.90 = 6.2165   q0.95 = 9.42   max = 15.41   (object_t2_step25, 53 conditions)
held-out n = 212, slack coverage (S >= measured residual) = 92.9 %
median rho = 13.48, p90 = 184.1, max = 5463, min = 0.799
median rho of today's a-posteriori B = 2.23
```

Every number the spec quotes (κ = 6.216, 92.9 %, median ρ = 13.5, a-posteriori median ≈ 2.0) reproduces. That
is creditable and unusual; the spec did the work it says it did.

Four problems.

**(1a) The bound is violated on a held-out condition and the spec does not say so.** `min ρ = 0.799` at
`spatial_t2_pregrasp / patch_random_0.01` (W₂ = 0.1195, D = 0.0544, residual = 0.1198, B = 0.0954). `B ≥ W₂`
holds in 211/212 = 99.5 %, not 100 %. A reader who sees "coverage 93 %" will assume the missing 7 % is slack
headroom being eaten, not the bound itself failing. **The paper must report the `B ≥ W₂` rate, not only the
slack-coverage rate, and must name the violating condition.** (It sits below that frame's sampling floor, which
is a mitigation, not an excuse — say both.)

**(1b) One held-out frame is emphatically not enough, and the spec's own Table 3 would show it.** I ran the
leave-one-frame-out rotation the spec defers to the appendix:

| calibration frame | κ | held-out coverage | median ρ |
|---|---|---|---|
| object_t2_step25 (the spec's choice) | 6.216 | 92.9 % | 13.5 |
| object_t5_pregrasp | 6.120 | 92.9 % | 10.5 |
| object_t5_step40 | 6.553 | 93.4 % | 11.5 |
| **spatial_t0_step20** | **0.755** | **56.1 %** | **2.5** |
| spatial_t2_pregrasp | 3.896 | 87.7 % | 6.1 |

κ swings by a factor of 8.7 and coverage from 56 % to 93 % depending on which frame is held out. The spec
picked one of the three frames that give ≈ 93 %. There is no way to know from the spec that this was not
selection; there is also no evidence it was. Either way, **quoting 92.9 % in a main-paper caption (F2) and a
main-paper table (Table 1) while the 56 % is in an appendix table is an honesty failure.** The number in the
main paper must be the LOFO range, i.e. "56–93 % depending on the calibration frame".

**(1c) Pooled coverage hides a systematic pattern.** Stratifying the 212 held-out conditions by first-order
magnitude tercile:

```
smallest-D tercile: coverage  78.9 %   median rho   2.6
middle tercile    : coverage 100.0 %   median rho  13.6
largest-D tercile : coverage 100.0 %   median rho  83.6
by family: patch_random 79.5 %, patch_worst 88.6 %, brightness 96.9 %, noise 100 %, wrist_yaw 100 %
```

This is structurally guaranteed by the model: `S ∝ κ D²` while the measured residual grows like `D^1.16`
(claim 2), so the required κ *decreases* with dose; the q0.90 is set by the small-dose conditions and the slack
becomes absurd at large dose. So the envelope fails exactly where it would matter (small perturbations, where a
user would want a usable guarantee) and is 80× loose where nobody needs it. **Coverage must be reported
stratified by dose and by family, with the worst stratum named.**

**(1d) "Calibrated, not certified" is the right phrase but the surrounding apparatus undercuts it.** In favour
of the spec: `§1.2` is a genuinely good May/May-not-claim table; `slack.py`'s docstring
(`spec_w2_prob.md:268–283`) says "NEITHER hypothesis is proved here"; `§7` check 7 explicitly refuses to
*assert* `S ≥ residual`. That is all correct. Against: the phrase "certified-style" appears in the F3 caption
and in Table 2's title ("the certified-style consistency frontier"). "Certified-style" is not a hedge; it is a
claim laundered through a suffix. Delete it (fix #12).

### Claim 2 — the accumulated residual is "not second order" (median slope 1.16, range 0.82–2.37)

**Verdict: the ESTIMATOR reproduces exactly; the CONCLUSION is NOT WARRANTED and should not go in §4.2 as
written. As stated it is very likely an artifact, and I can show what of.**

The spec's numbers reproduce to three digits: over the 25 (frame × family) cells, `d log(residual_N) /
d log(D_N)` has median 1.163, range [0.82, 2.37]. I also checked it against `‖Δc‖_F` directly (median 1.157)
and confirmed `D ~ ‖Δc‖_F` has slope ≈ 0.95, so the two regressions agree and the choice of x-axis is not the
issue. The arithmetic is fine.

The inference is not. Three things are wrong with reading 1.16 as "the residual is not second order".

**(2a) At 23 of 25 cells the dose grid never enters the regime in which "second order" is a meaningful
statement.** Applying the *context spec's own* pre-registered fit-window rule (`spec_aposteriori_context.md:162`:
fit only where the relative residual ≤ 0.10, and only with ≥ 4 points) to this quantity:

```
cells with >= 4 doses at residual/D <= 0.10 :  2 of 25
  spatial_t0_step20 / patch_random  n=5/11  slope = 1.86
  spatial_t0_step20 / patch_worst   n=5/11  slope = 2.03
IN-REGIME slope: median 1.95, range [1.86, 2.03]
```

Where the expansion is valid, the slope is 2, exactly as theory says. Everywhere else the smallest available
dose already has residual/D between 0.14 and 2.2 — i.e. the "first-order term" is not first order there at all.
Regressing across that boundary and reporting a median is a category error: it averages the pre- and
post-breakdown regimes. **The honest finding is the opposite of the one proposed**, and it is a better finding:
*the second-order law holds where it is testable, and the measured dose grid leaves that regime at a
frame-dependent point that we can name* — which is precisely the flow spec's θ\*, and it reconciles the two
specs instead of putting them in contradiction (see B.4).

**(2b) The residual at small dose is dominated by ~2 initial-noise draws out of 512** (see §B.1). Trimming the
5 largest-‖δ̂_N‖ draws at `object_t5_step40` moves residual/D at the smallest patch_random dose from 0.140 to
0.0030 and the slope from 1.21 to 1.76. The reported exponent is a statistic of a handful of draws.

**(2c) The derived consequence is logically fine but rests on (2a).** "If the residual grows like D^1.16 then a
κD² envelope fitted at small D is loose at large D" is valid. But since the 1.16 does not survive (2a), the
argument it is meant to license ("Gap 1 needs a real theorem rather than a tighter fit") has to be rebuilt on
the regime statement instead. That rebuild is easy and, I think, stronger: a quadratic envelope is loose not
because the residual is sub-quadratic but because on 3 of 5 frames the *entire measured dose range is
post-breakdown*, so nothing on the grid constrains the quadratic constant where it is valid.

**Required**: drop §2.2.3 and the F6(a) "median 1.16 vs slopes 1 and 2" framing. Replace with: per-cell
in-regime fits with the pre-registered window, the count of cells with no in-regime points, and an explicit
statement that the grid must be extended downward (fix #4).

### Claim 3 — headline B uses the exact Δc, justified by "a named perturbation of a known frame"

**Verdict: the threat model is COHERENT as a scope statement and INCOHERENT as an a-priori certificate. The
framing does not survive the cost objection, and the spec's own §1.2 quietly concedes the point without
following it to its conclusion.**

The spec is candid (`spec_w2_prob.md:66–69`: "B as measured here is a-priori **with respect to the flow**, not
with respect to the VLM"). Good. But then `§1.2` lists as a *may claim*: "B is computable from the clean
trajectory, the clean-side Jacobians and Δc, with no perturbed rollout. The firewall check of §7.4 is the
evidence." Three problems:

- "with no perturbed rollout" is true and irrelevant. The expensive, semantically decisive part of a VLA
  forward pass at a new observation is the VLM prefix, which is exactly what computing Δc = VLM(o′) − VLM(o)
  requires. Cost check from the specs' own numbers: prefix forward ≈ 0.3 s
  (`spec_aposteriori_context.md:114`); the row-1 chain is N = 10 jvps through the action expert ≈ 20
  forward-equivalents (`spec_aposteriori_flow.md:616–618`). The perturbed sampler is 1 prefix + 10 expert
  forwards. **Computing B costs roughly twice what simply running the perturbed sampler costs.** A certificate
  that is more expensive than the measurement it replaces has no operational standing.
- Its only surviving justification would be "it holds for the whole distribution, not one sample" — but B̂ is
  itself an empirical rms over 512 shared-noise draws with no concentration correction (§B.3). So it is also a
  Monte-Carlo estimate, and on the primary frame an estimate with n_eff ≈ 2 (§B.1).
- §7.4 does not exist. The firewall check is §3.3 / §7 item 4. Minor, but it is the citation backing the most
  load-bearing "may claim" in the spec.

It *is* legitimate to isolate the flow-side linearization by feeding it exact Δc — as a scientific ablation.
It is not legitimate to call the result a-priori without a qualifier every single time.

**Required**: either (a) make Δĉ = J_VLM Δo the headline and exact Δc the ablation — the spec already
commits to computing Δĉ for every condition (`§2.4`), so this is a relabelling, not new work; or (b) keep
exact Δc and rename the object throughout from "a-priori bound B" to "flow-linearization predictor B", with
"a-priori" reserved for the Δĉ variant. I prefer (a). Either way the §1.2 bullet must be rewritten to
"computable without running the perturbed *sampler*; it does require one VLM evaluation at o′" (fix #5).

### Claim 4 — `Π(δ̂² − δ̂¹)` is exactly `Π Σ_ℓ T_{k,ℓ+1} e^cc_ℓ` at every k, on data already on disk

**Verdict: CORRECT. Verified algebraically from source.**

From `frame_analysis/flow_steps.py:60`,
`d1 = d1 + dt * policy.velocity_jvp(c, zb[k], d1, k, dc)[1]`, and the jvp returns the directional derivative of
`v` at `(z_k, c)` along `(dz, dc) = (d1, Δc)`, so

  d1_{k+1} = (I + dt ∂v/∂z) d1_k + dt (∂v/∂c) Δc = J^z_k d1_k + J^c_k Δc.  ✓ (README row 1, `README.md:158`)

From `flow_steps.py:58`, `d2 = d2 + dt * velocity_jvp(c, zb[k], d2, k)[1] + dt * (vp − vb[k])` with `vp` the
primal of `velocity_jvp(c_prime, zb[k], d3, k)` (`flow_steps.py:56`), i.e. `vp = v(z_k | c′)`. So

  d2_{k+1} = J^z_k d2_k + φ_k, with φ_k = dt(v(z_k|c′) − v(z_k|c)).  ✓ (README row 2, `README.md:159`;
  `flow_deviation.forcing`, `flow_deviation.py:32`)

Subtracting, with d1_0 = d2_0 = 0:

  (d2 − d1)_{k+1} = J^z_k (d2 − d1)_k + (φ_k − J^c_k Δc) = J^z_k (d2 − d1)_k + e^cc_k
  ⇒ d2_k − d1_k = Σ_{ℓ<k} T_{k,ℓ+1} e^cc_ℓ, exactly, every k.

Base case checks too: at k = 0 the code (`flow_steps.py:52–54`) sets `d2 = dt*(vp − vb[0]) = φ_0` and
`d1 = J^c_0 Δc` (since d1 = 0 going in), so d2_1 − d1_1 = e^cc_0 = T_{1,1} e^cc_0. ✓

Π commutes with the identity because the recursion runs in full 50 × 32 and storage truncates at the boundary
(`flow_steps.py:64`, `[..., :ACTION_DIM]`), and `transport.executed` (`transport.py:13`) is a linear coordinate
selection. So Π(stored d2 − stored d1) = Π(full d2 − full d1). ✓

The claim is exact and free, and both a-posteriori specs are right to build on it. It is the single best
structural insight in the package.

### Claim 5 — rows 2→3 and 3→δ are accumulated surrogates, not e^zc / e^zz; only the SUM is exact

**Verdict: CORRECT, both halves. Verified.**

From `flow_steps.py:56–57`, `vp, jv = policy.velocity_jvp(c_prime, zb[k], d3, k)` and
`d3 = d3 + dt*jv + dt*(vp − vb[k])`, so `jv = ∂v/∂z(z_k, c′) d3` and

  d3_{k+1} = (I + dt ∂v/∂z|_{(z_k,c′)}) d3_k + φ_k = J^{z′}_k d3_k + φ_k.  ✓ (README row 3, `README.md:160`)

Note `J^{z′}_k` is the state Jacobian at the **clean** state under c′ — the flow spec says exactly this
(`spec_aposteriori_flow.md:93–94`) and it matters. Then

  (d3 − d2)_{k+1} = J^{z′}_k d3_k − J^z_k d2_k = J^z_k (d3 − d2)_k + [J^{z′}_k − J^z_k] d3_k.  ✓

matching `spec_aposteriori_flow.md:95–96` verbatim, including the point that the drive is evaluated on the
row-3 surrogate trajectory d3 and not on δ. And:

  E^zz_N + E^zc_N = (δ_N − δ̂¹_N) − (δ̂²_N − δ̂¹_N) = δ_N − δ̂²_N,  exact.  ✓

The spec is right that the nested rows are a *trajectory-level accumulated* ablation while eqs. 46–48 are a
*per-step exact* decomposition, and right to spend an appendix figure (A3) on the difference. This is a
correction to the README's own framing ("What remains is state nonlinearity", `README.md:163`) and should be
propagated back into the README (fix #14).

### Claim 6 — the single missing model evaluation is v(z′_k | c), for k = 1..N−1 only

**Verdict: the "k = 1..N−1 only" part is CORRECT. The "single missing evaluation" headline is WRONG by the
spec's own ledger — internally inconsistent, though the cost model is right.**

Term by term against eqs. 46–48 (`spec_aposteriori_flow.md:49–51`) and what `perturbed_run` stores
(`flow_steps.py:43`, keys `z_prime, v_prime, delta_hat_1..3`, all `[..., :ACTION_DIM]` = 7 dims):

| needed | on disk? |
|---|---|
| `v(z_k\|c)` | yes, `clean.npz:v`, full 32 dims ✓ |
| `v(z_k\|c′)` | **7 dims only** (`v_prime`). Needed in full dims for a propagated `e^cc`. NOT recoverable. |
| `v(z′_k\|c′)` | not stored; recovered as a by-product of re-stepping z′ ✓ |
| `v(z′_k\|c)` | not stored, not recoverable — the genuinely new one ✓ |
| `(∂v/∂z)δ_k`, `(∂v/∂c)Δc` | jvps at a point the pass visits ✓ |

So **two** full-dimension velocity evaluations are missing from disk, not one. `spec_aposteriori_flow.md:71–74`
("One extra velocity evaluation per step closes the system… Everything else is either on disk, or a jvp at a
point the pass already visits, or a by-product of stepping the perturbed trajectory") contradicts its own
ledger line 63 ("stored **only in 7 dims** as `v_prime`; must be recomputed (1 forward/step)") and its own
§2.5, which correctly lists **three** forwards per step. Presentational, but it is the sentence a reader will
quote.

The k-range is right: at k = 0, `z′_0 = z_0` (`flow_steps.py:47`, `y = zb[0]`), so `e^zz_0 = e^zc_0 = 0` and
`e_0 = e^cc_0` identically. ✓

The cost arithmetic is, to its credit, exactly right — I checked it: 9 steps × 13 forward-equivalents + 3 at
k = 0 = 120 fwd-eq/condition (`spec_aposteriori_flow.md:625`); and the footprint sweep is
Σ_{k=0}^{9}(9−k) × 3 − 2×9 = 135 − 18 = **117 jvps** (`spec_aposteriori_flow.md:168`). Both numbers are
derived correctly and account for the vanishing k = 0 terms. This spec's costing is the most trustworthy of
the three.

**Required**: rewrite `spec_aposteriori_flow.md:71–75` to "two velocity evaluations per step are not on disk:
`v(z′_k|c)`, which no run has ever computed, and `v(z_k|c′)` in full dimensions, which exists on disk only as
the 7-dim `v_prime`" (fix #13).

### Claim 7 — the orthogonal split γ² + σ² = (‖e_c‖/‖Δc‖)²

**Verdict: algebra CORRECT. The stated Frobenius caveat is INADEQUATE — but the inadequacy is about
interpretation, not about the identity.**

With Δc = a·Δĉ/‖Δĉ‖ + w, w ⊥ Δĉ, a = ⟨Δc, Δĉ⟩/‖Δĉ‖:

  e_c = Δc − Δĉ = (a − ‖Δĉ‖)·Δĉ/‖Δĉ‖ + w,  and w ⊥ Δĉ
  ⇒ ‖e_c‖² = (a − ‖Δĉ‖)² + ‖w‖²
  ⇒ γ² + σ² = (‖e_c‖/‖Δc‖)² with γ = |a − ‖Δĉ‖|/‖Δc‖, σ = ‖w‖/‖Δc‖.  ✓

Matches `spec_aposteriori_context.md:104–105` and `:338–342` exactly, and the degenerate check
(e_c = 0 ⇒ cos = 1, γ = σ = 0) follows. The identity is valid in *any* inner-product structure on the
flattened context, so structuring c as 18 layers × {K, V} × 561 tokens × 256 is no obstacle to the split
itself.

Where it is inadequate:

- **The inner product is a modelling choice, not a canonical one.** Flat Frobenius weights every layer, every
  token and K and V equally. Nothing makes that the right metric: the flow sees c only through J^c_k, and
  `dose_response_context` already uses a *different* norm (`dc_op` = max over layers of the spectral norm,
  `README.md:117`). The paper will be mixing two incompatible norms of the same object on facing pages. The
  caveat must say: γ, σ and r₁% are defined in the flat-Frobenius geometry and would change under any
  reweighting.
- **r₁% is defined in the wrong units for its stated purpose.** `spec_aposteriori_context.md:39–41` says r₁%
  "is the perturbation budget inside which the a-priori certificate built on Δĉ is quantitatively honest, and
  it is the quantity a threat model can be stated against." That is false as written: the certificate's
  requirement is on `‖Π Σ_k T_{N,k+1} J^c_k e_c‖` in *action* units, not on `‖e_c‖_F/‖Δc‖_F`. A 1 % context
  error can be a 30 % action error if J^c is aligned with the residual direction — the spec's own F2(b)
  (`:600–603`) is the figure that would detect this, and it correctly identifies the question. So the spec has
  the right measurement and the wrong headline definition.
  **Required**: define the headline radius in action units, `r₁%^flow = max{‖Δo‖ : rms‖Π δ̂^e_N‖ / rms‖Π δ̂^ĉ_N‖
  ≤ 0.01}`, and keep the context-space r₁% as the secondary. T1 and A3 change x-quantity, not layout (fix #6).
- One notation nit: `r2 = 1 − ‖e_c‖²/‖Δc‖²` (`:103`) is called R² and will be negative whenever
  ‖e_c‖ > ‖Δc‖, which the data says happens at every dose on two frames. Rename it or clamp it and say so.

### Claim 8 — both a-posteriori specs claim ownership of e^cc

**Verdict: the two DERIVATIONS AGREE EXACTLY; the OWNERSHIP CONFLICT IS REAL and must be resolved by fiat.
The flow spec should own the array; the context spec should own only the finer split of the forcing.**

Definitions:
- flow (`spec_aposteriori_flow.md:50`): `e^cc_k = dt[v(z_k|c′) − v(z_k|c) − (∂v/∂c)(z_k,c)Δc] = φ_k − J^c_k Δc`.
- context (`spec_aposteriori_context.md:743–745`): `e^cc_k = φ_k − J^c_k Δc = φ_k − J^c_k Δĉ − J^c_k e_c`.

Identical, sign included, because `J^c_k Δĉ + J^c_k e_c = J^c_k Δc` by linearity of J^c_k and `e_c = Δc − Δĉ`.
No reconciliation is needed on the mathematics. Good.

The conflict is operational and each spec asserts the opposite:
`spec_aposteriori_context.md:284` stores `pi_e_cc` and calls it "**the sibling's array**", then hands it over
(`:727–730`); `spec_aposteriori_flow.md:588` says "**`e^cc_k` and `E^cc_k` are ours**… They must not re-measure
context curvature." Both specs' GPU passes compute `J^c_k Δc` independently (flow: `j_dc`, §3.3; context:
`pi_g_hat + pi_g_err`, §2.3 calls 3 and 4), and the W2 spec adds a **third** independent computation of the
same array (`drive_norm`, `spec_w2_prob.md:124`). That is three GPU computations of one quantity.

**Resolution (fix #7).** (i) The flow stage owns `e^cc_k`, `E^cc_k` and `j_dc = J^c_k Δc`, because it needs
`J^c_k Δc` for `one_step_residual` regardless and its endpoint accumulation is free from rows 1–2 (claim 4).
(ii) The context stage computes only `g^ĉ_k = J^c_k Δĉ` and derives `g^e_k = j_dc − g^ĉ_k` — which is exactly
what the flow spec itself proposes (`:592–594`) and saves one jvp per step. (iii) The W2 spec drops
`drive_norm` from its rerun entirely and reads `F_k = rms‖Π j_dc_k‖` from the flow stage. (iv) The
context spec's audit S5 (`:713`) survives: `δ̂^ĉ_N + δ̂^e_N = δ̂¹_N` still needs its two chains, and those are
genuinely distinct from `j_dc`. (v) One consequence: the two stages compute `Π e^cc` by different orderings
(flow in full 32 dims then truncate; context as `Π φ − Π g^ĉ − Π g^e` in 7 dims), so they will NOT agree
bitwise. The flow spec's S2 tolerance of 1e-4 relative (`:560`) is the right one; the context spec's S10
comparison should state the same tolerance.

### Claim 9 — is the a-priori/a-posteriori firewall genuine?

**Verdict: the context spec's version is GENUINE and correctly qualified. The W2 spec's version is NOT — two
a-priori quantities depend on the perturbed pass, and the proposed test cannot detect either.**

**The W2 spec's `collect_apriori` test (`spec_w2_prob.md:247–255`) is insufficient on three counts.**

1. *It only instruments `numpy.load`.* Step 3 asserts "by `unittest.mock.patch` on `numpy.load`, that no path
   containing `aposteriori` was opened". `apriori/conditions.json` is read with `json.load`/`open`, not
   `numpy.load`, so the test is blind to it.
2. *`apriori/conditions.json` is itself a-posteriori.* The spec's own schema (`spec_w2_prob.md:187–188`) puts
   `dc_fro, dc_fro_rel, dc_op` in it. Every one of those requires `c′ = VLM(o′)`. The context spec spots this
   exactly (`spec_aposteriori_context.md:239–242`: "`conditions.json` is **already a-posteriori**… The firewall
   cannot be drawn at that file") and the W2 spec does not. Since B̂ is driven by Δc, the *content* of the
   a-priori tree is downstream of the perturbed VLM pass; a directory rename does not change that.
3. *κ is fitted to a-posteriori data.* `S` depends on κ, which is a q0.90 of the measured residual on a held-out
   frame. The spec discloses this once (`:96–97`, "The measured residual crosses the line once, as κ's
   calibration target") and I credit that. But it means B is a conformal-style calibrated object whose validity
   needs an exchangeability assumption across frames, families and doses — and §A.1b/§A.1c show that assumption
   is empirically false (κ varies 8.7× across frames; coverage varies 79→100 % across dose terciles). The
   firewall as drawn tells the reader nothing about this, which is the dependency that actually matters.

So: the a-priori path *does* run without the perturbed *sampler* arrays — that much the test establishes, and
it is worth having. It does not establish that B is a-priori. **Rename the test
`test_apriori_runs_without_perturbed_sampler_arrays`, instrument `builtins.open` as well as `numpy.load`, move
`dc_fro/dc_op` out of `apriori/conditions.json` into a third header-marked `given/` tree, and add a header key
`{"kind": "apriori_given_dc", "requires": ["one VLM evaluation at o'", "kappa calibrated on <frame>"]}` to
`apriori.json`** (fix #8).

**The context spec's firewall is correct and better argued.** `Δĉ` is a-priori *given Δo* (`:225–227`); `e_c`
is a-posteriori (`:228–230`); the wrist_yaw qualification (Δo only exists after a re-render, so the threat
model must be stated over Δo, not over the yaw angle, `:234–238`) is exactly right and is a subtlety the W2
spec misses. The directory-boundary construction with disjoint writer functions (`:257–259`) is enforceable by
reading, which is the right level of guarantee. Adopt this spec's convention verbatim across all three, as the
flow spec already offers to do (`spec_aposteriori_flow.md:189–191`).

### Claim 10 — building Experiment II around "where the bound bites", given eq. 44 is vacuous in 39–48/53

**Verdict: SOUND IN PRINCIPLE, but the specific figure design is not, and the proposed main-paper slot is not
earned. Reporting the non-vacuity frontier is honest science; making a 2×3 main-paper figure whose headline
series is identically zero in ~45 of 53 conditions is not.**

First, the mathematics of `wasserstein_mass_bound` (`region.py:39–47`) is **correct**: for the optimal coupling,
Q(A) ≥ P(a ∈ A_{−ε}) − P(‖a−a′‖ > ε) ≥ P(A_{−ε}) − W₂²/ε², and the implementation's observation that the count
drops only at ε = R − r_(i) where it is still i/n is right, so the max over that finite set is the max. ✓

Second, the vacuity is worse than the spec says with the *a-priori* B, and I measured it. `B < R` is a
*necessary* condition for `Q_B(A) > 0`:

```
frame                   R       B_aposteriori < R   B_apriori < R
object_t2_step25      0.3463        31/53               18/53
object_t5_pregrasp    0.4117        11/53               10/53
object_t5_step40      0.4771        21/53               14/53
spatial_t0_step20     0.6350        28/53               15/53
spatial_t2_pregrasp   1.6088        14/53               10/53
```

The actual non-vacuous counts will be strictly lower than the right-hand column. The spec anticipates this
("it will become *more* vacuous", `spec_w2_prob.md:450`) and still puts F3 in the main paper.

Third — and this is the point the paper must make — **most of the vacuity is caused by the placeholder slack,
not by the policy or the perturbation.** Median ρ = 13.5 means B is 13.5× the actual W₂. With the true W₂ the
bound would bite over most of the grid. So a figure of Q_B(A) is a figure of κ, not of pi0.5. Presenting it as
a result about the policy would be misleading.

**Required (fix #9)**: keep the frontier analysis, demote the display. F3 becomes a measurement figure — Q(A),
its Clopper–Pearson lower bound and the clean P(A) reference — with the a-priori and a-posteriori
non-vacuity frontiers marked as two vertical rules per panel. The Q_B(A) *curve* moves to the appendix. Table 2
keeps the frontier as a number. And §5.1 must contain the sentence "the bound is vacuous over most of the dose
range primarily because the placeholder slack inflates B by a median factor of 13.5, not because the action
distribution has moved out of A."

---

## B. Errors, overclaims and honesty problems not on the list

### B.1 (CRITICAL) At three of five frames, B̂_N and the residual are statistics of 2–3 specific initial-noise draws

This is the most important finding in the review and no spec mentions it.

I computed the effective sample size `n_eff = (Σ_j s_j)² / Σ_j s_j²` with `s_j = ‖Π x_j‖²` over the 512 draws,
from `results/pi05_libero_finetuned/<frame>/flow_steps/<id>.npz`:

```
frame/condition                  quantity        top-1 draw share   n_eff (of 512)
object_t5_step40/brightness_0.4  D = Pi d1_N          55.6 %            2.5
object_t5_step40/brightness_0.4  delta_N               0.6 %          409.6
object_t5_step40/brightness_0.4  residual             62.9 %            2.0
object_t5_step40/noise_0.1       D = Pi d1_N          62.1 %            2.1
spatial_t2_pregrasp/noise_0.1    D = Pi d1_N          57.1 %            2.5
spatial_t0_step20/noise_0.1      D = Pi d1_N           0.3 %          507.1
```

Per Euler step, at `object_t5_step40 / brightness_0.4`:

```
 k= 1..7   rms grows smoothly,  n_eff = 511   max/rms = 1.06 .. 1.26
 k= 8      rms=0.2568           n_eff = 477   max/rms = 1.81
 k= 9      rms=0.3081           n_eff = 116   max/rms = 5.26
 k=10      rms=0.7896           n_eff =   2.5 max/rms = 16.86
```

And the offending draws are the **same ones at every dose and every family**: draws 59 and 320 are in the
top-3 for all 53 conditions at `object_t5_step40`; draws 111, 214, 437 for all 53 at `spatial_t2_pregrasp`.

Reading:

- The pathology belongs to the **linearized** recursion, not to the policy: the true δ_N has n_eff = 410–509 at
  the same conditions. A handful of initial noises z_0 land where J^z_9 has very large gain, and δ̂ — which
  applies that Jacobian to a finite displacement — explodes while δ, which traverses the actual nonlinear map,
  does not. This is also why D_N/δ_N ≈ 2.2 at the endpoint while D_9/δ_9 ≈ 1.0.
- **Consequences for the plan.** `B̂_N`, `B`, `ρ`, the residual, the slack coverage, κ, the log-log slopes, and
  every "share" in the flow spec's T1 are, on three of five frames, determined by 2–3 draws out of 512. The
  spec's Table 1, F1, F2 and F5 all plot these with no uncertainty of any kind.
- **This is also a genuinely good paper finding** if handled honestly and it is currently nobody's: *the Euler
  linearization of a flow-matching sampler fails on a heavy-tailed set of initial noises concentrated at the
  final denoising step, and because W₂ is a second-moment functional, the bound must pay for that tail rather
  than for typical behaviour.* That is non-obvious, it explains why ρ is what it is, and it is exactly the
  mechanism a real Gap-1 theorem would have to confront. It deserves a main-paper panel.

**Required (fix #1)**: every reported rms must carry (a) its bootstrap 95 % CI over draws and (b) its `n_eff`;
no figure may plot an endpoint rms without an error bar; the primary-frame Table 1 row must print n_eff. Add a
per-step `n_eff` and `max/rms` panel (it is free, CPU, from arrays on disk). And the choice of `object_t5_step40`
as the primary frame must be revisited or explicitly defended, since it is one of the pathological ones and
`spatial_t0_step20` is clean.

### B.2 (CRITICAL) The endpoint is dominated by the final Euler step, and no spec says so

From the same data, at `object_t5_step40` row 1, residual at k = 9 vs k = 10:

```
brightness_0.05   res_9=0.0086 -> res_10=0.0758  (x 8.8)   D_9=0.047 -> D_10=0.094 (x2.0)  true_10=0.050
patch_random_0.01 res_9=0.0000 -> res_10=0.0002  (x102 )   D_9=0.0013-> D_10=0.0016(x1.3)  true_10=0.0016
wrist_yaw_0.2     res_9=0.621  -> res_10=2.693   (x 4.3)   D_9=0.839 -> D_10=2.755 (x3.3)  true_10=1.195
```

Typical ratio 4–10×, up to 102×, across all 53 conditions. Meanwhile the true deviation grows smoothly
(δ_9 → δ_10 is ≈ ×1.1). So the accumulated residual and the first-order term are *both* born almost entirely
in the last Euler step, while the quantity they are approximating is not.

This makes several planned analyses misdescribed:
- The flow spec's F1 ("where along the flow is the error born") will answer "at k = 9→10" for every condition,
  and its row-2 amplification panel will be dominated by one step. That is a fine answer, but the figure is
  designed as if the answer would be distributed.
- The W2 spec's Grönwall recursion `S_{k+1} = g_k S_k + κ(D_k+F_k)²` with a single κ cannot represent a
  residual that is ~0 for k ≤ 8 and explodes at k = 9. That is precisely why the required κ has a 100× spread.
- The "order" analysis of claim 2 is really the order of the terminal step's residual.

**Required (fix #2)**: a diagnostic — free, CPU, from disk — of per-step residual share and per-step `n_eff`,
run before any figure is committed; and a decision, stated in the paper, on whether the final Euler step is
treated separately. If it is the story, it should be the story.

### B.3 B̂ is a plug-in Monte-Carlo estimate, and the conditional theorem is stated as if it were not

`spec_w2_prob.md:48–49`: "*if* S ≥ the true residual term, then W₂(P,Q) ≤ B = B̂ + S by Minkowski". The
antecedent named as unproven is only the slack. But `B̂ = (E‖Πδ̂_N‖²)^{1/2}` is estimated by an empirical rms
over 512 draws (`flow_deviation.rms`, `flow_deviation.py:26`), with no finite-sample correction, and the same
is true of `S` (via D_k and F_k) and of `P(A_{−ε})` inside `wasserstein_mass_bound` (`region.py:39`). Note the
plan is *inconsistently* rigorous here: it applies a Clopper–Pearson lower bound to the Monte-Carlo estimate of
Q(A) (`Q_cp` in `region.json`) while using a plug-in for the two quantities on the bound side of the same
inequality. Combined with B.1 (n_eff ≈ 2), the Monte-Carlo gap is not a technicality.

**Required (fix #3)**: state the conditional theorem with both antecedents ("if S ≥ the residual term **and**
the empirical second moments are replaced by one-sided upper confidence bounds"), and implement the upper
bound — a one-sided bootstrap or empirical-Bernstein UCB on `E‖Πδ̂_N‖²`, which is a ~10-line CPU addition and
turns the weakest link in the chain into the strongest.

### B.4 The three specs make contradictory pre-registered predictions, and one caption is written to an unmeasured result

`spec_aposteriori_flow.md:441` pre-writes the F2 caption: "**All three enter at slope 2 as eqs. 46–48
predict**". `spec_w2_prob.md:110–114` reports that the sum of exactly those three terms has median slope 1.16.
`spec_aposteriori_context.md:710` (S2) pre-registers a *pass criterion* of slope ∈ [1.7, 2.3]. These cannot all
be right. My §A.2 analysis reconciles them (all three are correct inside the linear regime, which 23 of 25
cells never enter), but the plan as written would produce a paper that asserts slope 2 in one caption and
slope 1.16 in another section.

Separately: writing a caption that states a result before the measurement exists is a pre-registration
violation. The flow spec is otherwise scrupulous about this (its §5.0 "today vs after the run" discipline is
exemplary), which makes the lapse conspicuous.

**Required (fix #4)**: one shared regime definition and one shared fit-window rule, implemented once in
`frame_analysis/scaling.py` (the context spec already offers to share it, `:736–738`), used by all three
sections; every slope caption written conditionally until the fit runs.

### B.5 The context spec's stand-in is a different quantity from the one it stands in for

`spec_aposteriori_context.md:534–543` uses `Π(δ̂¹−δ̂²)_N` as the "honest stand-in" for `‖e_c‖` and for
`‖e_c‖_F/‖Δc‖_F`, on the grounds that both are second-order in ‖Δo‖ "with the same predicted slope 2". But
`Π(δ̂¹−δ̂²) = −Π Σ T e^cc` is the *context-curvature* term, which is a different term of eq. 44 from
`J^c e_c`; the spec itself says so (`:537`: "a different object from `e_c`") and its S10 correctly refuses to
assert that their ratio is 1 (`:717`). Given §B.1 and §A.2, the shared "slope 2" premise is not established
for either. So the stand-in is defensible only as a *layout placeholder*, not as a quantitative one, and F1(a)
and F1(b) rendered from it will produce numbers (r₁%, the fitted slope) that will move materially when the real
measurement lands. The `style.stamp` mechanism says so — good — but T1 printing stand-in values in parentheses
(`:626`) invites them into the prose.

**Required (fix #10)**: the stand-in may set axes and layout; it may not produce a *numeric* r₁%, slope or
table cell. Those print `--` until measured.

### B.6 Smaller items

- `spec_w2_prob.md:51` cites "§7.4" for the firewall check; there is no §7.4 (it is §3.3 / §7 item 4).
- `spec_w2_prob.md:289`: `forcing_from_first_order` defines `F_k = (D_{k+1} − g_k D_k)_+` and the docstring says
  "(gain model exact)". It is exact only if the Minkowski inequality `D_{k+1} ≤ g_k D_k + F_k` is tight, i.e.
  only if `J^z_k δ̂_k` and `J^c_k Δc` are parallel in every draw. They are not. So today's estimated F
  *under*-estimates the true forcing, meaning today's S is systematically low and today's coverage numbers are
  optimistic relative to what the measured F will give. The docstring should say "a lower bound on F_k", and
  the spec should say which direction the numbers will move after the rerun.
- `spec_w2_prob.md:345`: the state_gain docstring correctly notes an RMS gain under-estimates `‖J^z_k‖_op`. Good
  — but then `g_iso` used in a Grönwall recursion makes S an under-estimate too, compounding with the previous
  item. Both directions should be stated together in one sentence, not in two separate module docstrings.
- `region.py:47`: `wasserstein_mass_bound` returns `max(0.0, ...)` with `.max(initial=0.0)` — correct, but when
  `len(i) == 0` (no clean draw inside A) it returns 0 by the `initial`. Fine, but the `B == 0` early return
  above it returns `len(i)/len(r)` which would be 0 too; consistent. No bug, noted for completeness.
- `spec_aposteriori_context.md:78` computes `dim(c) = 2 × 18 × 561 × 256 = 5 170 176`. Correct arithmetic. But
  it assumes `num_key_value_heads = 1`; the spec says it checked. S9 (`:718`) asserts the layout at runtime,
  which is the right safeguard.
- The flow spec's T1 non-orthogonality column (`spec_aposteriori_flow.md:460–462`) — reporting `Σ‖·‖/‖total‖`
  so the reader can see how much the shares over-count — is exactly the right instinct and should be copied
  into any other table that reports shares of a non-orthogonal decomposition (i.e. A4, and the context spec's
  T1).

---

## B′. The new 1.5 h/frame constraint and the 512 → 256 draw trade

I measured this rather than estimating it. Bootstrap (400 resamples) relative standard error of
`rms‖Π x_N‖`, at n = 512 and n = 256, from the arrays on disk:

| frame / condition | quantity | rms | relSE @512 | relSE @256 |
|---|---|---|---|---|
| spatial_t0_step20 / brightness_0.4 | E^cc = δ̂²−δ̂¹ | 0.1078 | 0.26 % | 0.39 % |
| spatial_t0_step20 / brightness_0.4 | E^zc surrogate | 0.0500 | 1.13 % | 1.55 % |
| spatial_t0_step20 / brightness_0.4 | E^zz surrogate | 0.0270 | 1.61 % | 2.38 % |
| spatial_t0_step20 / noise_0.1 | total δ−δ̂¹ | 0.4571 | 0.26 % | 0.37 % |
| spatial_t0_step20 / patch_worst_0.5 | E^zz surrogate | 0.0024 | 5.38 % | 7.62 % |
| **object_t5_step40** / brightness_0.4 | E^cc | 0.3366 | **42.6 %** | **55.8 %** |
| **object_t5_step40** / brightness_0.4 | total | 0.7300 | **39.1 %** | **52.1 %** |
| **object_t5_step40** / noise_0.1 | E^cc | 2.0769 | **35.9 %** | **56.3 %** |

**1. Is 256 sufficient?** There are two regimes and the honest answer differs between them.

- *Well-behaved frames* (`spatial_t0_step20`, n_eff ≈ 505): 256 is amply sufficient. relSE ≤ 2.4 % on every
  reported rms except one near-zero surrogate (7.6 %). Propagating to a log–log OLS over m ≈ 8–11 doses
  spanning ≈ 0.6–1.5 decades, slope SE ≈ (relSE/ln 10)/(sd(log₁₀x)·√m) ≈ **0.01–0.02** — utterly negligible
  against a predicted exponent of 2 and a ±0.3 tolerance band. Dominance shares are *paired* ratios on the
  same draws, so they are far better conditioned than the marginals; their CI must be bootstrapped on the
  ratio, not propagated from the two rms values (which would grossly overstate it). **No claim is lost.**
- *Heavy-tailed frames* (`object_t5_step40`, `object_t2_step25`, `spatial_t2_pregrasp`; n_eff ≈ 2–3): neither
  256 nor 512 is sufficient, and this is the key point — **more draws do not fix an n_eff of 2.** Going
  512 → 256 raises relSE from ~40 % to ~55 %, i.e. it makes an already-unusable estimator ~1.4× worse. The
  claims that become unsupportable at 256 on these frames are exactly the ones already unsupportable at 512:
  endpoint magnitudes, the dominance shares, and the slopes. The correct response is B.1's fix (report n_eff
  and CIs, add a trimmed/robust companion statistic, and reconsider the primary frame), not more draws.
- **θ\* is the one genuine casualty of halving.** The breakdown dose is read off a *local* two-point log–log
  slope with a ±0.3 tolerance (`spec_aposteriori_flow.md:259`). For adjacent doses spaced Δlog₁₀x ≈ 0.3, the
  local-slope SE is ≈ √2·relSE/(ln10·Δlog₁₀x). At relSE = 2 % (256, clean frame) that is **0.04** — fine. At
  relSE = 3.5 % it is 0.07 — fine. But θ\* also feeds T1's entire operating point, so it needs an explicit CI
  and the `local_slope(window=3)` form (already in the spec, `:256`) rather than the two-point form
  (`spec_aposteriori_context.md:422`). The two specs currently disagree on this estimator; pick the
  3-point window.

**Net: 256 is accuracy-acceptable for the new a-posteriori stages, conditional on fixes #1 and #15 below.**

**2. Does S2 survive at 256?** Yes, and it remains the load-bearing check — but only under a condition that
must be asserted, not assumed. S2 (`spec_aposteriori_flow.md:560`) compares `Π E^cc_k` from the new pass
against `Π(δ̂²_k − δ̂¹_k)` from disk. This is a **draw-wise algebraic identity**, not a statistical one: it
holds for each draw j separately. So:

> **S2 remains valid iff draw index j of the new 256-draw pass is bitwise the same z₀ as draw index j of the
> stored 512-draw run, for every j < 256** — i.e. the noise stream is generated once from seed 2 at the full
> shape and *truncated to a prefix*, never regenerated at n = 256, and the batching (`clouds.chunks`, used by
> `flow_steps.py:45`) iterates z₀ in order with `c.batch | n`, so 256 = 16 batches of 16 is a strict prefix of
> the 512-draw batching.

Three things must be added:
- The run must **assert** the prefix property, not assume it: S9's bitwise check of the recomputed `Π z′_k`
  against `z_prime[:, :256]` already does this if it is run at n = 256 — make that explicit, and run it on the
  first condition of every frame as the spec already plans (`:308`).
- The comparison must be `stored[:, :256]` vs `new[:, :256]`, sliced on the draw axis after loading.
- **S2's tolerance must be restated per draw, not on the rms.** Given B.1 this is not pedantry: at
  `object_t5_step40`, draw 59 is inside the first 256 but draw **320 is not**, and draw 320 carries ~30 % of
  `E‖Πδ̂_N‖²`. An rms-level S2 at 256 would compare a statistic missing its largest contributor against one
  that has it, and could pass while individual draws diverge, or fail for reasons unrelated to correctness.
  The criterion must be `max_j max_k ‖Π(E^cc_k[j] − (δ̂²−δ̂¹)_k[j])‖ / rms_j‖Π(δ̂²−δ̂¹)_k‖ ≤ 1e-4`.

**3. Does mixing 512 and 256 across the paper create an attackable inconsistency?** Yes, and B.1 makes it
concrete rather than theoretical. Draw 320 at `object_t5_step40` is in the top-3 for all 53 conditions and lies
outside the first 256. So a 256-draw `Π E^cc_N` and a 512-draw `Π δ̂¹_N` are not estimates on comparable
samples: any share, ratio or reconstruction check that mixes them is biased by a specific excluded draw, and
the flow spec's T1 shares would not sum correctly against the 512-draw total.

Disclosure and design requirements:
- **Any quantities that appear inside one ratio, share, reconstruction identity or table row must be computed
  on the same draw set.** This is free to satisfy: recompute the certificate-side reference quantities
  (`Π δ̂¹_N`, `Π δ_N`, paired RMS, row surrogates) on the first 256 draws from arrays already on disk, CPU,
  seconds. Report both the 512-draw certificate numbers and the 256-draw decomposition numbers, never mixed.
- W₂ and Q(A) stay at their existing draw counts (they are not part of any decomposition identity) but the
  caption must name n for every series, and `flow_residuals.json` / `context_linearization.json` must carry
  `n` and `n_source` per field.
- The paper must state, once, in §5.3: "the residual decomposition is measured on the first 256 of the same
  512-draw shared-noise stream; all ratios and shares are computed on that common subsample, and the
  certificate quantities in §4.2 are reported at the full 512 draws."
- Add `n_eff` to every row of both json files. With B.1 in hand, `n_eff` is a more informative disclosure than
  `n`.

**4. Fitting the 1.5 h/frame budget.** Flow stage 2.3 h → ≈ 1.2 h at n = 256 (the O(N²) footprint sweep is
already at 128 and is only ~0.2 h/frame; keep it there). Context forcing phase 1.5 h → ≈ 0.75 h. The W2 spec's
10.7 h (≈ 2.1 h/frame) is a *different* problem: as written (`spec_w2_prob.md:368`) it reruns
`run_flow_steps` entirely, which **regenerates `z_prime` and `delta_hat_1..3` — the certificate's own 512-draw
inputs.** Under the new constraint that certificate quantities come from existing results, that rerun is
prohibited as designed. It must be split into an additive stage that writes only the new keys
(`delta_hat_1_hat`, `drive_hat_norm`) and never touches the existing arrays; and `drive_norm` should be dropped
entirely and read from the flow stage's `j_dc` (fix #7). That additive stage is ≈ 0.6 h/frame.

Sharing `J^c_k Δc` once instead of three times (fix #7) saves ≈ 10 jvps/condition in two of the three stages
— on the order of 0.3 h/frame — and removes the risk of three subtly different versions of the same array.

---

## C. Scores

Pass bar: 4.5 on accuracy, paper-worthiness, clarity, clean-code fit; 4.0 on efficiency.

### `spec_w2_prob.md` (Experiments I & II)

| criterion | score | one-line justification |
|---|---|---|
| accuracy | **2.5** | Every quoted number reproduces exactly, but the §2.2.3 "not second order" finding is an artifact of fitting across the breakdown boundary and of ~2 outlier draws, the `B ≥ W₂` violation and the 56 %-coverage LOFO frame go unreported, and the firewall test does not establish what §1.2 cites it for. |
| paper-worthiness | 3.5 | Q1–Q3 and F1/F2 are the right experiments and would make a strong §4; Experiment II's headline series is vacuous in ~45/53 conditions and does not earn a main-paper figure. |
| clarity | 4.5 | The explicit May-claim / May-not-claim table and the "one honesty item" paragraph are model practice; the §7.4 miscite and the F/gain under-estimate directions split across two docstrings are the only lapses. |
| efficiency | 3.0 | A 10.7 h rerun that regenerates the certificate's own arrays to add two rows, plus a third independent computation of `J^c_k Δc`; ≈ 2.1 h/frame, over the new budget. |
| clean-code fit | 4.5 | The `MODELS` seam, `slack_model`/`gain.mode` provenance in every row, and the three-collector split are exactly right for this repo's idiom. |

### `spec_aposteriori_context.md` (eqs. 41–45)

| criterion | score | one-line justification |
|---|---|---|
| accuracy | **3.8** | The γ/σ algebra is correct and verified, the firewall reasoning is the most rigorous of the three (it alone spots that `conditions.json` is already a-posteriori and that Δo for wrist_yaw needs a render), but r₁% is defined in a norm that does not carry its stated meaning, the stand-in is a different term of eq. 44 than the one it stands in for, and S2's [1.7, 2.3] pass band will fail on 23/25 cells. |
| paper-worthiness | 4.3 | F1/F2/T1 answer a question no one has measured, and F2(b) (does the flow amplify the VLM's linearization error?) is the non-obvious result of the package. |
| clarity | 4.7 | The `placeholder`/`series`/`stamp` mechanism and the per-figure "Today / After the run" lines are the best-engineered part of the whole plan. |
| efficiency | 3.8 | 7.4 h is honest and the two-phase split is smart (9 GPU-minutes unlock four figures), but the forcing phase sits exactly at the 1.5 h/frame ceiling and duplicates `J^c_k Δc`. |
| clean-code fit | 4.7 | Changes no existing measurement, disjoint writer functions enforcing the firewall by construction, CPU tests specified down to the identity each checks. |

### `spec_aposteriori_flow.md` (eqs. 46–48)

| criterion | score | one-line justification |
|---|---|---|
| accuracy | **3.8** | Claims 4, 5 and the k-range of 6 verify exactly against source, and the cost arithmetic (120 fwd-eq, 117 footprint jvps) is derived correctly including the vanishing k = 0 terms — but §2.2's "one extra evaluation closes the system" contradicts its own ledger, and F2's caption asserts "slope 2" as a result before measuring it. |
| paper-worthiness | 4.3 | The rows-vs-split correction (A3) genuinely fixes a misreading the README invites, and F2 is the right headline for §5.3. |
| clarity | 4.6 | Excellent; the `source`-field branching rule and the "what fusing would have bought" paragraph are the kind of reasoning a reviewer wants to see. |
| efficiency | 3.2 | 12.6 h and 2.3 h/frame, over budget by 50 %; 18 GB of arrays; third copy of `J^c_k Δc`; the `E^cc` redundancy (deliberate, 15 % of the pass) is well justified and I would keep it. |
| clean-code fit | 4.6 | Mirrors `perturbed_run` line for line, separate resumable tree, S9 bitwise consistency check that genuinely licenses the design choice it defends. |

### Combined plan

| criterion | score | one-line justification |
|---|---|---|
| **accuracy** | **3.0** | FAILS the 4.5 bar: two measurement pathologies (n_eff ≈ 2, terminal-step domination) invalidate several proposed findings, the three specs pre-register contradictory exponents, and the a-priori framing does not survive the cost objection. |
| paper-worthiness | 4.0 | Below bar but recoverable; §4.2 and §5.3 are strong, §5.1–5.2 are not, and the best available finding (B.1) is currently in no spec. |
| clarity | 4.5 | At bar. Three well-written specs with explicit handoffs; the disagreements between them are visible rather than hidden, which is what made this review possible. |
| **efficiency** | **3.3** | FAILS the 4.0 bar: ~30.7 GPU-hours total, two stages over the 1.5 h/frame ceiling, one prohibited rerun of certificate inputs, and one array computed three times. |
| clean-code fit | 4.6 | Passes. Seams, provenance fields, one-way dependencies and per-stage resumability are all right for this repo. |

---

## D. MANDATORY FIXES

Numbered in priority order. 1–5 are blocking.

**1. (BLOCKING) Report Monte-Carlo uncertainty and `n_eff` on every rms.** Add to
`robustness_bound/flow_deviation.py`:
```python
def rms_ci(x, resamples=1000, alpha=0.05, seed=0):
    """rms over draws with a bootstrap (1-alpha) interval and n_eff = (sum s)^2 / sum s^2, s_j = ||x_j||^2."""
```
Every endpoint and per-step rms written to `apriori.json`, `aposteriori.json`, `flow_residuals.json`,
`context_linearization.json` and `region.json` gains `{value, ci_lo, ci_hi, n_eff}`. No figure may plot an
endpoint rms without its interval. Table 1 prints `n_eff` for the primary frame. Add one free CPU panel
(per-step `n_eff` and `max_j‖Πx_j‖/rms`) to the appendix.

**2. (BLOCKING) Run the two diagnostics of §B.1/§B.2 before committing any figure, and fold the result into the
paper.** Both are free CPU from `results/.../flow_steps/*.npz`:
 (a) per-condition top-draw share, `n_eff`, and the identity of the dominant draw indices, per frame;
 (b) per-step share of the endpoint residual and of D, i.e. the k = 9 → 10 jump.
Then decide and state: is the primary frame still `object_t5_step40` (n_eff ≈ 2.5) or `spatial_t0_step20`
(n_eff ≈ 507)? If the former, the heavy tail must be a named finding with its own panel, not a silent
property of every number in the paper.

**3. (BLOCKING) State the conditional theorem with both antecedents, and implement a one-sided UCB on the
second moments.** `spec_w2_prob.md:48–49` becomes: "*if* S ≥ the true residual term **and** the empirical
second moments `E‖Πδ̂_N‖²`, `E‖Πδ̂_k‖²` are replaced by one-sided (1−α) upper confidence bounds, then
W₂(P,Q) ≤ B." Add `flow_deviation.rms_ucb(x, alpha)` (bootstrap or empirical-Bernstein) and use it for every
quantity on the bound side; keep the plug-in for the *measured* comparison series and label the two
differently in the legend. Apply the same to `P(A_{−ε})` inside `region.wasserstein_mass_bound` so the mass
bound is not half-rigorous.

**4. (BLOCKING) One shared regime definition and fit-window rule across all three sections; delete the
"residual is not second order" finding.** Implement once in `frame_analysis/scaling.py` (shared, as the
context spec already offers): fit window = doses with relative residual ≤ 0.10 and no clipping, ≥ 4 points,
fixed in advance; `local_slope(window=3)`, not two-point. Replace `spec_w2_prob.md:110–114` and the F6(a)
framing with: per-cell in-regime slopes (I measure 1.86 and 2.03, median 1.95, on the 2 of 25 cells that have
an in-regime window), the count of cells with **no** in-regime points (23 of 25), and the conclusion that the
measured dose grid is post-breakdown almost everywhere. Delete the pre-written "All three enter at slope 2"
from `spec_aposteriori_flow.md:441` and rewrite it conditionally. Extend the dose grids downward by 1–2
decades for at least brightness, noise and wrist_yaw on the two cleanest frames, or drop every slope claim.

**5. (BLOCKING) Fix the a-priori framing.** Either (a) make `Δĉ = J_VLM Δo` the headline B and exact-Δc the
ablation — a relabelling, since the rerun computes Δĉ anyway; or (b) keep exact Δc and rename the object
"flow-linearization predictor", reserving "a-priori" for the Δĉ variant. Rewrite the §1.2 bullet to
"computable without running the perturbed *sampler*; it does require one VLM evaluation at o′, so it is not
cheaper than the measurement it replaces." Fix the §7.4 citation. Delete "certified-style" everywhere.

**6.** Define the headline linearity radius in action units:
`r₁%^flow = max{‖Δo‖ : rms‖Π δ̂^e_N‖ / rms‖Π δ̂^ĉ_N‖ ≤ 0.01}`. Keep the context-space `r₁%` as secondary and
say in T1's caption that the two differ because J^c is not an isometry in the flat-Frobenius geometry. Add one
sentence to `linearization_norms`' docstring: γ, σ, R² and r₁% are defined in the flat-Frobenius inner product
on the concatenated (K, V) prefix and are not invariant under reweighting of layers, tokens or K vs V. Rename
`r2` or clamp it (it is negative on two frames).

**7.** Resolve the `e^cc` ownership and compute `J^c_k Δc` **once**. Flow stage owns `e^cc_k`, `E^cc_k`,
`j_dc`. Context stage computes only `g^ĉ_k = J^c_k Δĉ` and derives `g^e_k = j_dc − g^ĉ_k`. W2 spec drops
`drive_norm` and reads `F_k = rms‖Π j_dc_k‖` from the flow stage. The context spec's `pi_e_cc` key is deleted
(it keeps `pi_g_hat`; `pi_g_err` becomes derived). Both specs record the shared definition
`e^cc_k = φ_k − J^c_k Δc` in one docstring, and S2's tolerance (1e-4 relative) is the agreed one for the
cross-check.

**8.** Repair the firewall. Rename the test `test_apriori_runs_without_perturbed_sampler_arrays`; instrument
`builtins.open` as well as `numpy.load`; move `dc_fro`, `dc_fro_rel`, `dc_op` out of `apriori/conditions.json`
into a third `given/` tree with header `{"kind": "given_dc"}`; give `apriori.json` a header
`{"kind": "apriori_given_dc", "requires": ["one VLM evaluation at o'", "kappa calibrated on <frame>"]}`.
Adopt the context spec's directory-boundary + disjoint-writer convention verbatim in all three stages, as the
flow spec already offers.

**9.** Demote Experiment II's display. F3 becomes a measurement figure (Q(A), Clopper–Pearson lower bound,
clean P(A)) with the a-priori and a-posteriori non-vacuity frontiers as two vertical rules per panel; the
Q_B(A) curve moves to the appendix; Table 2 keeps the frontier as a number. §5.1 must contain: "the bound is
vacuous over most of the dose range primarily because the placeholder slack inflates B by a median factor of
13.5, not because the action distribution has left A."

**10.** Stand-ins set layout, never numbers. The context spec's `surrogate.*` may fix axes, ticks and legend,
but must not produce a numeric r₁%, fitted slope or table cell; those print `--` with the `style.pending`
mark until measured. Adopt the flow spec's stronger `fig.text` provisional stamp (`:383–385`) in both specs so
a provisional PDF cannot be pasted into the paper.

**11.** Report `B ≥ W₂` rate alongside slack coverage; name `spatial_t2_pregrasp / patch_random_0.01`
(ρ = 0.799) as the violation; report coverage stratified by dose tercile (78.9 / 100 / 100 %) and by family
(79.5–100 %); and put the leave-one-frame-out range (κ ∈ [0.755, 6.553], coverage ∈ [56.1 %, 93.4 %]) in the
**main-paper** caption of F2 and in Table 1, not only in appendix Table 3.

**12.** Delete the words "certified-style" (F3 caption, Table 2 title) and "certificate" outside §4.1's
conditional statement. Every caption mentioning B carries the existing mandated clause, which is good, plus
"and B̂ is an empirical second moment over n draws, not an upper bound on it" once per figure that plots B.

**13.** Rewrite `spec_aposteriori_flow.md:71–75`: "two velocity evaluations per step are not available on
disk: `v(z′_k|c)`, which no run has ever computed, and `v(z_k|c′)` in full dimensions, which exists on disk
only as the 7-dim `v_prime`." Keep the (correct) cost table unchanged.

**14.** Propagate claim 5 back into `README.md:162–163`. The current sentence "The gap between rows 2 and 3 is
the context's effect on the state sensitivity. What remains is state nonlinearity" is the misreading the flow
spec's A3 exists to correct. It should read that rows 2→3 and 3→δ are *accumulated surrogates* whose drives
are `[J^{z′}_k − J^z_k] δ̂³_k` and the remainder, and that only rows 1→2 is exactly a propagated residual term.

**15. (from the new constraint)** Adopt n = 256 for the new a-posteriori stages, with these conditions:
 (a) the 256 draws are the **first 256 of the same seed-2 stream**, generated at the full shape and truncated
     to a prefix — never regenerated at n = 256; `run.json` records `n`, `n_source_run`, `prefix_of = 512`;
 (b) S9's bitwise check of the recomputed `Π z′_k` against `z_prime[:, :256]` runs on the first condition of
     every frame and fails the run loudly;
 (c) S2 is restated per draw:
     `max_j max_k ‖Π(E^cc_k[j] − (δ̂²−δ̂¹)_k[j])‖ / rms_j‖Π(δ̂²−δ̂¹)_k‖ ≤ 1e-4`, not on the rms — because at
     `object_t5_step40` draw 320 carries ~30 % of the endpoint second moment and is outside the first 256;
 (d) **every quantity inside one ratio, share, reconstruction identity or table row is computed on the same
     draw set.** Recompute the certificate-side reference series (`Π δ̂¹_N`, `Π δ_N`, paired RMS, row
     surrogates) on the first 256 draws from arrays already on disk — free, CPU, seconds — and use those
     inside T1, A4 and every `source`-flagged ratio; keep the 512-draw values for §4.2's certificate numbers
     and never mix them in one expression;
 (e) dominance-share CIs are bootstrapped **on the ratio**, not propagated from the two marginals;
 (f) θ\* uses `local_slope(window=3)` in both specs and carries a bootstrap CI;
 (g) `n`, `n_source` and `n_eff` appear per field in both json files and `n` appears in every caption;
 (h) §5.3 states once: "the residual decomposition is measured on the first 256 of the same 512-draw
     shared-noise stream; all ratios and shares are computed on that common subsample, and the certificate
     quantities of §4.2 are reported at the full 512 draws."

**16. (from the new constraint)** The W2 spec's full `run_flow_steps` rerun is **prohibited** as designed: it
regenerates `z_prime` and `delta_hat_1..3`, the certificate's 512-draw inputs. Split it into an additive stage
that writes only `delta_hat_1_hat` and `drive_hat_norm` into `apriori/<id>.npz` and never opens the existing
keys, and drop `drive_norm` in favour of the flow stage's `j_dc` (fix #7). Budget after fixes 7, 15 and 16:
flow ≈ 1.2 h/frame, context forcing ≈ 0.75 h/frame, W2 additive ≈ 0.6 h/frame — all inside 1.5 h/frame, total
≈ 12.8 GPU-hours instead of ≈ 30.7.

---

## E. Recommended final main-paper figure/table set, and the permitted claim

### Figures (6) and tables (2)

1. **`camera_inputs` (merged, 4 rows)** — unchanged from the W2 spec's triage. The reader must see what a dose
   looks like, especially for the two patch families.
2. **`dose_response_observation`** — unchanged. The headline measurement on one physically meaningful axis.
3. **F1 `bound_dose`** (W2 spec, §4.2) — the a-priori/flow-linearization B against the measured shift, **with
   bootstrap intervals on every series** (fix #1) and the floor drawn. This is the paper's central figure.
4. **NEW: `linearization_tail`** (from fixes #1/#2, free CPU) — 1 × 3: (a) per-step `n_eff` of `Π δ̂_k` and of
   the residual, showing the collapse from 511 to 2.5 between k = 8 and k = 10; (b) the per-step share of the
   endpoint residual; (c) the empirical distribution of `‖Πδ̂_N‖` against `‖Πδ_N‖` on one condition, log axes,
   with the dominant draws marked. This is the finding that explains every other number in §4 and it is
   currently in no spec. It replaces F2 `summary_bound_ratio` in the main body; F2 moves to the appendix,
   where it is still the right cross-frame generality check.
5. **F2(flow) `flow_residual_scaling`** (flow spec, §5.3) — the headline of §5.3, with the regime rule of
   fix #4 applied, the in-regime slopes reported with CIs, and the out-of-regime doses drawn but excluded
   from the fits (open markers).
6. **F1(context) `context_linearization`** (context spec, §5.3) — the VLM linearization law, its size and its
   character, with the action-unit `r₁%^flow` of fix #6 as the headline radius.

**Table 1 `bound_quality`** (W2 spec) — one row per frame plus a pooled row, with the added columns required
by fix #11: `B ≥ W₂` rate, slack coverage by dose tercile, `n_eff`, and the LOFO κ range in the footnote.

**Table 2 `residual_dominance`** (flow spec T1) — with the non-orthogonality (`Σ‖·‖/‖total‖`) column kept,
the context-map column from the sibling, and every cell computed on the common 256-draw subsample (fix #15d).

Cut from the main body: `flow_steps` (trim to appendix as the flow spec proposes), F3 `region_mass` (demoted
per fix #9), Table 2 `deployment_frontier` (fold its one useful number into Table 1's footnote), and
`context_forcing` T1 (appendix; its ten columns do not survive the r₁% redefinition without rework).
Experiment III stays design-only; F8 is main-paper only if the rollouts run, exactly as the W2 spec says —
that judgement is right.

### The exact hedging sentence I would accept in the headline bound figure's caption

Appended to the F1 `bound_dose` caption, to be used verbatim:

> B is not a certificate. Its slack S is an empirical envelope with a single constant κ fitted as the 0.90
> quantile of the values required on one held-out frame; κ varies by a factor of 8.7 across the five choices of
> calibration frame, S covers the measured residual in 56–93 % of held-out conditions depending on that choice
> (79 % in the smallest-dose tercile), and B fails to exceed the measured W₂ in one of 212 held-out conditions.
> B̂ and S are empirical second moments over 512 shared-noise draws rather than upper bounds on them, and on
> this frame their effective sample size is about 2. The inequality W₂ ≤ B̂ + S is a theorem only conditional on
> a slack bound we do not prove here.

If the plan's authors want a shorter sentence, this is the shortest I will accept:

> B is a calibrated envelope, not a certificate: its slack is fitted, not proved, its coverage is 56–93 %
> depending on which frame calibrates it, it is violated in 1 of 212 held-out conditions, and both B̂ and S are
> Monte-Carlo estimates of second moments rather than bounds on them.

Anything shorter than that drops a fact a reviewer will find, and a reviewer who finds it after publication
costs the paper more than the two lines cost now.
