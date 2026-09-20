# A-posteriori error analysis, part 1: image → context → forcing (§4.4 eqs. 41–44, §5.3)

Owner: context agent. Sibling agent owns the flow-side residual split `e_k = e^zz_k + e^cc_k + e^zc_k`
(eqs. 46–48); §8 states the interface.

Repo: `vla_flow_robustness`, py312, ruff line-length 120. Nothing below changes an existing measurement,
an existing figure, or `models/pi05.py`.

**Two operating constraints, built into the design rather than bolted on.**

1. A full overnight GPU rerun is approved, so the measurement is designed for what it should be, not for
   what is cheap: stage B runs at the **full 512 shared-noise draws**, draw-for-draw paired with the arrays
   `run_flow_steps` already stores. §9 reports the runtime honestly (≈ 1.5 h per frame, ≈ 7.4 h for five)
   and names the one lever if the window is contended.
2. Every figure in §5 must render **today**, from `results/` as it stands, and the *same plotting modules
   must regenerate them unchanged* once the overnight run lands. This is achieved by keeping all branching
   in the **data layer**: `collect_figure_data` always writes the same schema, filling not-yet-measured
   fields with `null` and naming each stand-in in a `"placeholder"` block; the plotting modules contain one
   permanent rule — *plot a series if its field is non-null, otherwise fall back to the field named in
   `placeholder`, otherwise mark the panel pending* — and stamp the figure from the `placeholder` block.
   After the run the block is empty, the fallbacks are never taken, and no plotting code is edited. Each
   figure in §5 carries an explicit **Today / After the run** line.

---

## 1. Scientific questions

The paper's certificate replaces the true context displacement `Δc = VLM(o') − VLM(o)` by its first-order
estimate `Δĉ = J_VLM Δo` (eq. 41). Nothing in the repo has ever evaluated `Δĉ`, so the error of that
replacement, `e_c = Δc − Δĉ` (eq. 42), is unmeasured. §5.3 answers four questions.

| # | question | paper location | headline statistic |
|---|---|---|---|
| Q1 | How much of the true context displacement does the VLM linearization miss? | §4.4 (42), §5.3 | `‖e_c‖_F / ‖Δc‖_F` per condition |
| Q2 | Is the miss a magnitude error or a direction error? | §4.4 (42) | the orthogonal split `γ` (gain) and `σ` (direction), `γ² + σ² = (‖e_c‖/‖Δc‖)²` |
| Q3 | Over what perturbation sizes is the linearization trustworthy, and does it fail the way theory says (`O(‖Δo‖²)`)? | §5.3 | the log-log slope of `‖e_c‖` vs `‖Δo‖`, and the **1% linearity radius** `r₁% = max{‖Δo‖ : ‖e_c‖/‖Δc‖ ≤ 0.01}` |
| Q4 | Does that context-space error matter once it is pushed through the flow, i.e. how do the three terms of `φ_k = J^c_k J_VLM Δo + J^c_k e_c + e^cc_k` (eq. 44) compare per Euler step and at the endpoint after `Π`? | §4.4 (43)–(44), §5.3 | `rms‖Π δ̂^e_N‖ / rms‖Π δ̂^1_N‖` vs `‖e_c‖_F/‖Δc‖_F` |

`r₁%` is the number §5.3 exists to produce: it is the perturbation budget inside which the a-priori
certificate built on `Δĉ` is quantitatively honest, and it is the quantity a threat model can be stated
against. Expect small errors and a clean quadratic law — the interest is in how far the law reaches, and
in Q4's comparison of the context-space and flow-space relative errors (does the flow amplify the VLM's
linearization error, or damp it?).

Scope: the five existing study frames, the five existing families, the existing dose grids in
`frame_analysis/conditions.py` (`FLOW_STEPS`: 8 brightness + 9 noise + 14 wrist_yaw + 11 patch_worst +
11 patch_random = 53 conditions per frame, 265 total). No new conditions, no new frames, no new doses.

---

## 2. Measurements

### 2.1 Feasibility of `Δĉ = J_VLM Δo` — nothing has to be added to `models/pi05.py`

Checked against the source:

* `Policy.context(obs)` is **not** wrapped in `torch.no_grad` (`frame_context` in `frame_analysis/clouds.py`
  is the no-grad wrapper), and it already forces eager attention in the language model
  (`_attn_implementation = "eager"`), so it is differentiable as written.
* `Context.tensors` already returns the prefix as a flat tuple `(K_1, V_1, …, K_L, V_L)` — a valid
  `torch.func.jvp` output pytree — and `Context.with_tensors` already accepts a tuple in that layout, which
  is what the downstream context tangent needs.
* `frame_analysis/patch_jacobian.py::executed_map` already calls `policy.context` **inside** a traced
  `torch.func.vjp`/`jvp` under `sdpa_kernel(SDPBackend.MATH)`, and `run_patch_jacobian`'s `validation.json`
  shows that path agrees with central differences. So forward-mode through the SigLIP tower + the 18 Gemma
  prefix layers + the `DynamicCache` construction is already known to work. The only reason `Δĉ` has never
  been measured is that `executed_map` composes the VLM with the whole sampler and returns `Π z_N`,
  throwing `c` away.
* `Policy.velocity_jvp(c, z, dz, k, dc)` already takes a context tangent in `Context.tensors` layout — the
  exact primitive eq. (44) needs. No change.

**Conclusion: one forward-mode JVP of `policy.context` along the image tangent `Δo` yields the full `Δĉ`
in one pass; the only new code is a jvp target that returns `.tensors`, in a new module.** `pi05.py` is
untouched.

Size of `c`: PaliGemma text config is 18 layers, `num_key_value_heads = 1`, `head_dim = 2048/8 = 256`, over
561 valid prefix tokens (256 agentview image tokens + 256 wrist image tokens + 49 language tokens; asserted
at runtime, see S9). So `dim(c) = 2 × 18 × 561 × 256 = 5 170 176`, i.e. **20.7 MB per condition in float32**
for `Δĉ` and the same again for `e_c`.

### 2.2 Stage A (new GPU) — context-space: `Δĉ`, `e_c`, alignment

Per condition, inside one process that already holds `c`:

1. `o' = observe_condition(...)` (identical call and identical `directions.npz` as `run_flow_steps`, so the
   perturbation is bit-for-bit the one already measured).
2. `Δo = o' − o` on the camera slots, **the achieved displacement after any clip**. This matters: for
   brightness ≥ ~1.2 and for patch norms past `unclipped_norm` (3.8 random, 5.9 worst) the applied `Δo` is
   not the nominal direction. Taking the JVP along the achieved `Δo` means `e_c` is purely the VLM's
   second-order term; the clip's and the renderer's own nonlinearity in the dose parameter never enters.
   This is why every x-axis in §5 is `‖Δo‖` (`du_norm`, already stored) and never the family dose.
3. `Δĉ = context_tangent(policy, o, Δo)` — one prefix JVP, batch 1.
4. `c' = frame_context(policy, o', batch)`, `Δc = c.change(c')`, `e_c = Δc − Δĉ` (broadcast `Δĉ` to the
   context batch).
5. CPU float64 reduction on the valid tokens of batch row 0, reusing `frame_analysis/context.py::layers`.

**What is stored instead of the full tensors.** Storing `Δĉ` and `e_c` for the grid would be
`2 × 265 × 20.7 MB = 5.5 GB` of arrays that no figure reads. Every question in §1 is a question about
*sizes and alignment* of `Δc` and `e_c`, and all of them are computed inside the run at full float64
precision from the full tensors; the flow-side use (stage B) consumes the tensors in the same process and
never needs them on disk. So we store the reduction (~10 KB per condition):

* global: `‖Δc‖_F`, `‖Δĉ‖_F`, `‖e_c‖_F`, `⟨Δc, Δĉ⟩`, and the derived `cos`, `R² = 1 − ‖e_c‖²/‖Δc‖²`,
  gain `a = ⟨Δc, Δĉ⟩/‖Δĉ‖`, and the orthogonal split `γ = |a − ‖Δĉ‖|/‖Δc‖`, `σ = ‖w‖/‖Δc‖` where
  `Δc = a Δĉ/‖Δĉ‖ + w`, `w ⟂ Δĉ`. Exactly `γ² + σ² = (‖e_c‖/‖Δc‖)²`.
* per layer `[18, 2]` (K and V): Frobenius norms of `Δc`, `Δĉ`, `e_c`, and the per-layer spectral norms
  (the `op` norm `dose_response_context` already uses).
* per prefix token `[561]`: `‖Δc(token)‖`, `‖e_c(token)‖` summed over layers and K/V. Token 0–255 map to
  the agentview 16×16 SigLIP grid, 256–511 to the wrist grid — this is what makes the appendix
  token-locality figure possible at no extra cost.
* a `--save-tangent` flag (mirroring `run_patch_jacobian --save-jacobian`) writes the full `Δĉ` and `e_c`
  for named conditions, for diagnostics only. Off by default.

Cost: `c'` prefix forward ≈ 0.3 s, prefix JVP ≈ 1.0 s (forward mode ≈ 3× a forward; no graph retained, peak
≈ 3–4 GB, well inside the 5090 alongside two batch-16 contexts at 331 MB each), CPU reduction ≈ 0.2 s,
MuJoCo re-render for `wrist_yaw` ≈ 0.05 s. **≈ 1.5–2 s per condition; ≈ 2 min per frame; ≈ 8 min for all
265 conditions.** Stage A alone is essentially free.

### 2.3 Stage B (new GPU) — the forcing decomposition (eq. 44)

Eq. (44) is a per-step identity, and its terms are *linear in the context tangent*. Let
`L_k(·) = Σ_{ℓ<k} T_{k,ℓ+1} J^c_ℓ (·)` be the row-1 propagation operator of `flow_deviation`. Then
`L_N(Δc) = delta_hat_1[-1]`, already stored, and `L_N(Δĉ) + L_N(e_c) = L_N(Δc)` exactly.

Per condition, at the stored clean states `z_k` from `<R>/flow_steps/clean.npz`, over **all n = 512 draws**
of the same seed-2 shared-noise stream (so every new array is paired draw-for-draw with the stored ones,
with no slicing), four `velocity_jvp` calls per Euler step per batch of 16:

| call | tangents | gives |
|---|---|---|
| 1 | `dz = δ̂^ĉ_k`, `dc = Δĉ` | the a-priori first-order trajectory `δ̂^ĉ_{k+1} = J^z_k δ̂^ĉ_k + J^c_k Δĉ` |
| 2 | `dz = δ̂^e_k`, `dc = e_c` | the residual-driven trajectory `δ̂^e_{k+1} = J^z_k δ̂^e_k + J^c_k e_c` |
| 3 | `dz = 0`, `dc = Δĉ` | the one-step forcing `g^ĉ_k = J^c_k Δĉ = dt · dv` |
| 4 | `dz = 0`, `dc = e_c` | the one-step forcing `g^e_k = J^c_k e_c` |

Then, free on the CPU: `J^c_k Δc = g^ĉ_k + g^e_k`; `φ_k` from the stored `v_prime`
(`flow_deviation.forcing(v, v_prime, dt)`, no GPU); and the exact second-order forcing residual
`e^cc_k = φ_k − g^ĉ_k − g^e_k`, **which is the sibling agent's term** (§8). Calls 1 and 2 are what make
`δ̂^ĉ` a genuinely a-priori object — it is computed directly, never derived by subtracting the
a-posteriori `delta_hat_1` — and their sum against the stored `delta_hat_1` is a free per-condition audit of
both the plumbing and the firewall (S5).

Everything is `Π`-projected (`transport.executed`: first 10 chunk steps × 7 real dims → 70) *before* it
leaves the GPU stage, because every use of these arrays in the paper is through `Π`.

Cost, calibrated against `run_flow_steps` (512 draws, batch 16, 10 steps, 2 velocities + 3 jvps per
batch-step ≈ 90 s/condition ⇒ ≈ 0.030 s per velocity-equivalent per batch of 16): 4 jvps ≈ 10
velocity-equivalents ⇒ **0.30 s per batch-step; 32 batches × 10 steps ≈ 96 s per condition.**

Why the full 512 draws: every reported quantity is a *ratio* of paired rms values, and running on exactly
the stored draw set makes each ratio a paired statistic on identical `z_k` trajectories, removes any
slicing caveat for the sibling agent (§8), and makes the linearity audit S5 an all-draw identity rather
than a spot check. `collect_figure_data` still reports a 1000-resample bootstrap CI on every ratio.
**The one lever** if the overnight window is contended: `--n 256` halves stage B (≈ 3.7 h for five frames)
and changes nothing in the figures except the width of the CI band in F2(b); `--n 128` quarters it. The
draw count is recorded in `run.json` and printed in every caption's source data.

### 2.4 Scaling-law estimation (Q3)

For each (frame, family):

* **Fit window, fixed in advance, not chosen after looking:** the doses with (i) `‖e_c‖_F/‖Δc‖_F ≤ 0.10`
  and (ii) no clipping (`‖Δo‖_achieved ≥ 0.98 · ‖Δo‖_nominal` for patch directions; brightness factor ≤ 1.2;
  and for every family `du_norm` must be monotone in the dose). Fit only if ≥ 4 such doses exist.
* **Statistic:** OLS of `log ‖e_c‖_F` on `log ‖Δo‖` over that window; report slope, its standard error and a
  small-sample 95% t-interval, plus R² of the fit. The prediction is slope 2.
* **Controls:** the same fit for `log ‖Δc‖_F` on `log ‖Δo‖` (prediction: slope 1) and for
  `log rms‖Π δ̂^e_N‖` on `log ‖Δo‖` (prediction: slope 2, since propagation is linear). A control slope that
  is not 1 means the dose grid has left the regime where `Δc` itself is first order in `Δo`, and the `e_c`
  slope must not be read as a second-order law there.
* **Where the law breaks:** also report the *local* slope, the two-point log-log finite difference between
  consecutive doses, across the whole grid. Departure from 2 at a given `‖Δo‖` is the signal that linearity
  has broken down, and the local-slope curve locates the onset instead of averaging over it. `r₁%` is read
  off by log-log interpolation between the two doses bracketing `‖e_c‖/‖Δc‖ = 0.01`.
* **`wrist_yaw` caveat, stated in the caption:** a physical yaw makes `Δo(θ)` a curved function of `θ`, but
  because the JVP is taken along the achieved `Δo` the measured `e_c` is still purely the VLM's second-order
  term in `Δo`, so slope 2 against `‖Δo‖` is the right prediction for this family too.

### 2.5 What is free (CPU, existing arrays) vs new GPU

Throughout, `<R> = results/<model>/<frame>` and `<D> = data/figures/<model>/<frame>`, the layout
`reproduce_frames.sh` already uses.

| quantity | source | cost |
|---|---|---|
| `φ_k` (exact context forcing, eq. 43) | `<R>/flow_steps/<id>.npz:v_prime` + `clean.npz:v`, via `flow_deviation.forcing` | free, CPU |
| `Π δ_k`, `Π δ̂^1_k = L_k(Δc)`, `Π δ̂^2_k`, `W₂`, `ρ`, `B` | stored `z_prime`, `delta_hat_1..3`; already in `<D>/flow_steps.json` | free, CPU |
| `‖Δc‖_F`, `‖Δc‖_F/‖c‖_F`, `‖Δc‖_op`, `‖Δo‖`, `‖Δo‖/‖o‖` | `<R>/flow_steps/conditions.json` | free, CPU |
| `e^cc_k = φ_k − J^c_k Δc` | CPU arithmetic, once stage B exists | free, CPU |
| **`Δĉ`, `e_c`, all context norms and alignments** | **stage A (`--phase context`)** | **new GPU, ≈ 2 s/condition** |
| **`J^c_k Δĉ`, `J^c_k e_c`, `δ̂^ĉ_k`, `δ̂^e_k`** | **stage B (`--phase forcing`)** | **new GPU, ≈ 96 s/condition** |

No existing GPU run is repeated. Total new GPU: **≈ 1.5 h per frame, ≈ 7.4 h for all five frames.**

### 2.6 Stage name, phasing, and where it goes in `reproduce_frames.sh`

The stage is called **`context_linearization`**: script
`scripts/run_context_linearization.py`, output `<R>/context_linear/`, compact data
`<D>/context_linearization.json`. It is **its own stage** in `reproduce_frames.sh`, placed in the second
loop immediately after `run_flow_steps` (it reads that run's `clean.npz`, `v_prime` and `delta_hat_1`) and
before `collect_figure_data`, and it gets its own row in the README reproduce table.

It is split into two resumable phases, because their costs differ by a factor of fifty and their scientific
payloads are separable:

```bash
m run_context_linearization --out $R/context_linear --flow-steps $R/flow_steps --all \
      --phase context $A                                        # ≈ 2 min per frame
m run_context_linearization --out $R/context_linear --flow-steps $R/flow_steps --all \
      --phase forcing $A                                        # ≈ 1.5 h per frame (the overnight cost)
```

`--phase context` is stage A: it measures `Δĉ`, `e_c` and every context-space quantity, and it alone turns
F1, A1, A2, A3 and eight of T1's ten columns from placeholder into real — **nine minutes of GPU for all
five frames**, runnable at any time, independent of the overnight window. `--phase forcing` is stage B, the
part that needs the flow. `--phase all` runs both. Both phases resume like `run_flow_steps` (a `done()`
guard per condition and per phase), so an interrupted overnight run continues where it stopped.

---

## 3. Data schema, and where the a-priori / a-posteriori line falls

### 3.1 The line

**A-priori** (computable from `o`, the model, and a *disclosed* `Δo`, without ever evaluating the model at
`o'`): `o`, `Δo`, `c = VLM(o)`, `J_VLM`, `Δĉ`, `z_k`, `v_k`, `J^z_k`, `J^c_k`, `T_{k,j}`, `J^c_k Δĉ`,
`δ̂^ĉ_k`, and the certificate built from them.

**A-posteriori** (requires the perturbed forward pass): `o'`, `c'`, `Δc`, **`e_c`**, `z'_k`, `v'_k`, `φ_k`,
`J^c_k e_c`, `δ̂^e_k`, `e^cc_k`, `e_k`, `δ_k`, `W₂`, `ρ`.

Two honest qualifications, to be stated in the paper and carried in the code docstrings:

1. `Δĉ` is a-priori *given `Δo`*. For brightness, pixel noise and the patch directions, `Δo` is an analytic
   function of `o` and the dose, so `Δĉ` is computable with no oracle at all. For `wrist_yaw`, `Δo` is
   obtained only by re-rendering the scene — a-priori under a threat model that discloses the perturbation
   set, but not from `o` alone. The certificate's threat model must therefore be stated over `Δo`, not over
   the yaw angle.
2. `<R>/flow_steps/conditions.json` is **already a-posteriori** (it records `dc_fro`, `dc_fro_rel`,
   `dc_op`, all of which need `c'`). The firewall cannot be drawn at that file; it is drawn at the
   directory level below.

### 3.2 Files

```
<R>/context_linear/                        # R = results/<model>/<frame>
  run.json          start_run(n=512, batch=16, checkpoint, frame,
                    flow_steps_run=<path>, flow_steps_run_sha1=<sha1 of its run.json>,
                    directions_sha1=<sha1 of directions.npz>)   # refuses to resume with different ones
  prior.json        A-PRIORI scalars, per condition id
  prior/<id>.npz    A-PRIORI arrays
  post.json         A-POSTERIORI scalars, per condition id
  post/<id>.npz     A-POSTERIORI arrays
  validation.json   the sanity checks of §7
```

The firewall is a **directory boundary**, not a naming convention: a certificate evaluator may read
`prior/` and must not read `post/`. `run_context_linearization.py` writes the two trees with separate
writer functions that take disjoint inputs, so the separation is checkable by reading ~20 lines.

`prior/<id>.npz` (`n = 512`, `N = 10`, `L = 18`, `Π`-projected to 70). The `dc_hat_*` keys are written by
`--phase context`, the `pi_*` keys by `--phase forcing`:

| key | shape, dtype | meaning |
|---|---|---|
| `dc_hat_fro` | `()` f64 | `‖Δĉ‖_F` |
| `dc_hat_layer` | `[18, 2]` f64 | `‖ΔK̂_l‖_F`, `‖ΔV̂_l‖_F` |
| `dc_hat_layer_op` | `[18, 2]` f64 | per-layer spectral norms of `Δĉ` |
| `dc_hat_token` | `[561]` f64 | per-token norm of `Δĉ` |
| `pi_g_hat` | `[10, 512, 70]` f32 | `Π J^c_k Δĉ` |
| `pi_delta_hat_prior` | `[11, 512, 70]` f32 | `Π δ̂^ĉ_k` (`δ̂^ĉ_0 = 0`) |
| `du_norm`, `du_rel`, `du_clip_ratio` | `()` f64 | achieved `‖Δo‖`, `‖Δo‖/‖o‖`, achieved/nominal |

`post/<id>.npz`:

| key | shape, dtype | meaning |
|---|---|---|
| `dc_fro`, `dc_fro_rel`, `dc_op` | `()` f64 | recomputed, must match `conditions.json` (S7) |
| `dc_layer`, `dc_layer_op`, `dc_token` | `[18,2]`, `[18,2]`, `[561]` f64 | `Δc` profiles |
| `ec_fro`, `ec_layer`, `ec_layer_op`, `ec_token` | as above | `e_c` profiles |
| `dot`, `cos`, `gain`, `r2`, `gamma`, `sigma` | `()` f64 | alignment of §2.2 |
| `pi_g_err` | `[10, 512, 70]` f32 | `Π J^c_k e_c` |
| `pi_delta_hat_err` | `[11, 512, 70]` f32 | `Π δ̂^e_k` |
| `pi_e_cc` | `[10, 512, 70]` f32 | `Π e^cc_k = Π φ_k − Π g^ĉ_k − Π g^e_k`, CPU-assembled from the stored `v_prime` — **the sibling's array** |
| `linearity_rel` | `()` f64 | `‖Π(δ̂^ĉ_N + δ̂^e_N) − Π δ̂^1_N‖ / ‖Π δ̂^1_N‖` (S5) |

Per condition ≈ 7.4 MB ⇒ ≈ 390 MB per frame, **≈ 2.0 GB for all five**, the same order as the 2.0 GB
`results/<model>/<frame>/flow_steps` already occupies. (At `--n 256` it halves.)

Compact figure data, written by `collect_figure_data`:

```
<D>/context_linearization.json                       # D = data/figures/<model>/<frame>
  {"n": 512, "source": {"context_phase": true|false, "forcing_phase": true|false},
   "placeholder": {<field>: {"stands_in": <field actually plotted>, "why": <one line>}},
   "rows": {<condition id>: {
        family, theta, du_norm, du_rel, du_clip_ratio, clipped,
        dc_fro, dc_op, dc_hat_fro, ec_fro, ec_rel, cos, r2, gain, gamma, sigma, ec_op,
        steps: [{k, phi, g_hat, g_err, g_dc, e_cc}, ...],        # rms over draws, per Euler step
        endpoint: {delta_hat_prior, delta_hat_err, delta_hat_1, ratio, ratio_ci},
        surrogate: {ec_rel_flow, ec_abs_flow}}},                 # the row-1 minus row-2 gap, always real
   "fits": {<family>: {slope, se, ci, r2, n_points, window, excluded,
                       control_dc_slope, control_endpoint_slope, r_1pct,
                       local_slope: [[du_norm, slope], ...]}}}
<D>/context_profiles.npz
  "<id>/ec_token", "<id>/dc_token", "<id>/ec_layer", "<id>/dc_layer", ...   # only the conditions the
  appendix figures show, ≈ 60 KB per frame
```

Every field is always present; a not-yet-measured one is `null`, and the `placeholder` block names what
stands in for it. `surrogate.ec_rel_flow = rms‖Π(δ̂^1_N − δ̂^2_N)‖ / rms‖Π δ̂^1_N‖` and
`surrogate.ec_abs_flow = rms‖Π(δ̂^1_N − δ̂^2_N)‖` are computed from arrays that **already exist today** and
are kept after the run as an independent cross-check (see §5.0).

Note the compact data deliberately *merges* prior and post (a figure is allowed to compare them); the
firewall lives in `results/`, where the certificate pipeline reads.

---

## 4. Code changes

Module docstrings state the identity implemented, functions stay short, numpy on the CPU side, `torch.func`
on the GPU side — matching `frame_analysis/flow_steps.py` and `patch_jacobian.py`.

### 4.1 `frame_analysis/context.py` — extend (3-line refactor + one reduction)

```python
def tensor_layers(tensors, pad):
    """The (K_l, V_l) pairs of a tuple in Context.tensors layout, on the valid tokens of batch row 0, as
    float64 CPU matrices [valid tokens, kv heads * head_dim]."""

def layers(c):
    """The frame context as tensor_layers(c.tensors, c.pad)."""      # unchanged behaviour, now one line

def linearization_norms(dc, dc_hat):
    """||Delta c||, ||Delta c-hat||, ||e_c|| and their alignment, between two tensor_layers() lists.

    Writing Delta c = a Delta c-hat / ||Delta c-hat|| + w with w orthogonal to Delta c-hat,
    ||e_c||^2 = (a - ||Delta c-hat||)^2 + ||w||^2, so the relative residual splits in quadrature into a
    gain error gamma = |a - ||Delta c-hat|||/||Delta c|| and a direction error sigma = ||w||/||Delta c||.
    Returns the global scalars and the per-layer (Frobenius and spectral) and per-token profiles.
    """
```

`context_change` is untouched, so `run_flow_steps` and `run_clouds` keep their current outputs bit for bit.

### 4.2 `frame_analysis/context_linearization.py` — new (GPU)

```python
"""Eq. 41-42: Delta c-hat = J_VLM Delta o, the first-order context displacement, and the VLM linearization
residual e_c = Delta c - Delta c-hat.

Delta c-hat is one forward-mode JVP of c = VLM(o) along the image tangent Delta o, taken along the
*achieved* Delta o = o' - o (after any clip), so e_c is the VLM's own second-order term and neither the
clip nor the renderer's curvature in the dose parameter enters it. Delta c-hat needs only o and Delta o
and is therefore an a-priori quantity; e_c needs c' = VLM(o') and is a-posteriori.
"""

def image_tangent(o, o_prime):
    """Delta o over the camera slots, [cameras, 3, 224, 224], as patch_jacobian tangents are laid out."""

def context_tangent(policy, o, tangent, batch=1):
    """Delta c-hat in the layout of Context.tensors, broadcast to `batch` rows, by one JVP of Policy.context."""

def residual_tangent(dc, dc_hat):
    """e_c = Delta c - Delta c-hat, tuple-wise in the Context.tensors layout."""

def context_central_difference(policy, o, tangent, eps):
    """(VLM(o + eps t) - VLM(o - eps t)) / (2 eps) in the Context.tensors layout, for validation."""
```

Sketch of the only nontrivial one (reuses `patch_jacobian.camera_images`, so the slot plumbing has exactly
one implementation):

```python
def context_tangent(policy, o, tangent, batch=1):
    def f(*cams):
        images = list(o.images)
        for slot, x in zip(o.cameras, cams, strict=True):
            images[slot] = x
        return policy.context(replace(o, images=tuple(images))).tensors

    with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
        _, dc = torch.func.jvp(f, camera_images(o), tuple(t[None] for t in tangent))
    return tuple(t.detach().expand(batch, *t.shape[1:]).contiguous() for t in dc)
```

### 4.3 `frame_analysis/context_forcing.py` — new (GPU)

```python
"""Eq. 44: phi_k = J^c_k J_VLM Delta o + J^c_k e_c + e^cc_k, the exact decomposition of the context forcing.

At the clean states z_k of the stored flow-steps run, four torch.func.jvp calls per Euler step give the two
first-order terms of eq. 44 both as one-step forcings J^c_k Delta c-hat and J^c_k e_c and as the
trajectories they drive, delta-hat^c-hat_{k+1} = J^z_k delta-hat^c-hat_k + J^c_k Delta c-hat and likewise
for e_c. The third term e^cc_k = phi_k - J^c_k Delta c is then CPU arithmetic against the stored v'_k.
Propagation is linear, so delta-hat^c-hat_N + delta-hat^e_N = delta_hat_1[-1]; the run checks it.
"""

@torch.no_grad()
def forcing_terms(policy, c, z, dc_hat, dc_err):
    """Pi-projected terms of eq. 44 for the z.shape[1] stored draws, float32 on the CPU:
    g_hat, g_err [N, n, 70] and delta_hat_prior, delta_hat_err [N+1, n, 70]."""

def second_order_forcing(pi_phi, pi_g_hat, pi_g_err):
    """Pi e^cc_k = Pi phi_k - Pi J^c_k Delta c-hat - Pi J^c_k e_c (numpy, CPU)."""
```

`forcing_terms` mirrors `flow_steps.perturbed_run` exactly: `sdpa_kernel(SDPBackend.MATH)`, batching by
`c.batch` via `clouds.chunks`, `[..., :N_EXEC, :ACTION_DIM]` flattened by `transport.executed` on the way
out.

### 4.4 `frame_analysis/scaling.py` — new (numpy, CPU; shared with the sibling)

```python
"""Log-log power-law fits: the local regime predicts ||e_c|| = O(||Delta o||^2), so slope 2."""

def log_log_slope(x, y, alpha=0.05):
    """OLS of log y on log x: slope, intercept, standard error, a small-sample t interval and R^2."""

def local_slope(x, y):
    """The two-point log-log slope between consecutive doses, which locates where a power law breaks."""

def threshold_crossing(x, y, level):
    """The x where y first crosses `level`, by log-log interpolation between the bracketing points."""
```

### 4.5 `scripts/run_context_linearization.py` — new (the single new GPU stage)

```
python -m vla_flow_robustness.scripts.run_context_linearization \
    --out $R/context_linear --flow-steps $R/flow_steps --frame <frame> --checkpoint <ckpt> \
    --phase {context,forcing,all} [--all] [--n 512] [--validate] [--save-tangent <id>,...]
```

Structure follows `run_flow_steps.py` line for line: `exact_numerics()`, `start_run(...)` (records `n`,
`batch`, `checkpoint`, `frame`, the source flow-steps run and its `run.json` sha1, and the
`directions.npz` sha1), `FrameScene` + `StudyFrame.load`, `frame_context` once for `c`, a resumable loop
over `FLOW_STEPS` with a per-phase `done()` guard, and `print` of one line per condition. It loads
`clean.npz` and, per condition, `<id>.npz` from the flow-steps run (for `v_prime`, `delta_hat_1`), and
refuses to run if the condition is missing there — the two runs are always paired.

The two phases (§2.6) are two functions with disjoint outputs, and `--phase forcing` requires the context
phase to have written `prior/<id>.npz` first (it needs `Δĉ` and `e_c`, which it recomputes in-process
rather than reading back, so the full tensors still never touch disk):

```python
def context_phase(policy, scene, clean, cond, c, c_layers, directions, out):
    """Delta c-hat, e_c and their norms for one condition: the prior/ and post/ scalars (eqs. 41-42)."""

def forcing_phase(policy, c, z, v_prime, dc_hat, dc_err, out):
    """The Pi-projected terms of eq. 44 for one condition: the prior/ and post/ arrays."""
```

### 4.6 `scripts/collect_figure_data.py` — one new collector

```python
def collect_context_linearization(run, out):
    """context_linearization.json: per condition the context-space norms and alignments, the per-step rms of
    the three terms of eq. 44 and the endpoint ratios with a bootstrap CI; per family the log-log fits, the
    control slopes and the 1% linearity radius. context_profiles.npz: the per-layer and per-token profiles
    the appendix figures draw.

    Always writes the same schema. Fields whose phase of run/context_linear has not run are null, and the
    "placeholder" block names what stands in for each of them (see the spec's 5.0); the flow-side surrogate
    rms||Pi(delta_hat_1 - delta_hat_2)||, which needs only the flow-steps run, is always filled.
    """
```

Called from `collect_figure_data.main()` for the one frame it is pointed at, exactly like
`collect_flow_steps`, and tolerant of a missing `<R>/context_linear` (it then writes the all-placeholder
version from `<R>/flow_steps` alone, which is what makes the figures render today).

### 4.7 `plotting/style.py` — three helpers, no palette change

```python
def appendix(out):
    """The appendix figure directory, created on demand."""

def pending(ax, what):
    """Mark an axis whose series are not measured yet: keep the frame, labels and grid, print `what`."""

def stamp(fig, placeholder):
    """A figure-level note naming every series that is standing in for one not yet measured; a no-op once
    the placeholder block is empty, so the same module renders the final figure unchanged."""
```

`pending` and `stamp` are permanent, data-driven, and used identically by all seven figure modules, so
"placeholder today, real tomorrow" costs three lines per module and no edit later.

### 4.8 New plotting modules and `make_figures` / `make_summary`

`plotting/context_linearization.py` (F1), `plotting/context_forcing.py` (F2),
`plotting/context_layers.py` (A1), `plotting/context_tokens.py` (A2),
`plotting/context_forcing_steps.py` (A4) and `plotting/context_table.py` (T1, writes
`context_linearization.tex`). Each exposes `plot(data, out)` (`write(data, out)` for the table) and saves
through `style.save` / `style.appendix`. `make_figures.main` gains the corresponding calls, guarded by
`if (args.data / "context_linearization.json").exists()` like its existing stages.

A3 is cross-frame, so it follows the repo's existing cross-frame convention instead of the one-module-per-
figure rule: a new `summary_frames.context_linearization(data, frames, out)` in
`plotting/summary_frames.py` (reusing its `FRAME_MARKERS`, `FRAME_STYLES` and `frame_label`), called from
`scripts/make_summary.py` under `if fs := have("context_linearization.json")`.

Every one of these modules implements the same three-line series rule and nothing else about placeholders:

```python
y, note = series(row, "ec_rel", data["placeholder"])   # the real field, or its stand-in, or None
if y is None:
    style.pending(ax, note)                            # e.g. "run_context_linearization --phase context"
```

with `series` a six-line helper in `plotting/style.py`. `reproduce_frames.sh` gains the
`context_linearization` stage of §2.6.

### 4.9 Tests

`tests/test_context_linearization.py` (CPU, no GPU): `linearization_norms` against a small hand-built
`layers()`-shaped pair, including `γ² + σ² = (‖e_c‖/‖Δc‖)²` and `e_c = 0 ⇒ cos = 1, γ = σ = 0`;
`second_order_forcing` against `flow_deviation.first_order_trajectory` driven by an explicit split of a
random tangent (the linearity identity in pure numpy); `log_log_slope` on `y = 3 x²` recovering slope 2
exactly; `threshold_crossing` on a monotone toy curve. `tests/gpu/test_context_tangent.py` (skips without
CUDA): `context_tangent` against `context_central_difference` on one small tangent, and homogeneity (S6).

---

## 5. Figure and table specs

### 5.0 How every figure renders today and regenerates unchanged tomorrow

One stand-in carries almost all of it. `run_flow_steps` already stores `delta_hat_1` (driven by
`J^c_k Δc`) and `delta_hat_2` (driven by the exact `φ_k`); the README already names their gap "the error
of linearizing the context". Exactly,

```
Π δ̂^1_N − Π δ̂^2_N = − Π Σ_ℓ T_{N,ℓ+1} e^cc_ℓ ,
```

the propagated *second-order* context term — a different object from `e_c`, but of the same order in
`‖Δo‖`, with the same predicted slope 2, on the same conditions and the same 512 draws. It is therefore an
honest stand-in for `‖e_c‖` (absolute, `surrogate.ec_abs_flow`) and for `‖e_c‖_F/‖Δc‖_F` (relative,
`surrogate.ec_rel_flow`), and it is measured **today**, at every dose of every family, on **all five
frames**: `results/pi05_libero_finetuned/<frame>/flow_steps` is already complete for all 5 x 53
conditions, so every figure below has its full complement of points from the first render.

Rules, all implemented once (§4.7–4.8) and never edited again:

* **Series rule.** Plot `row[field]` if non-null; else plot the field named in `placeholder[field]` with
  the second (open-marker, dashed) style; else `style.pending(ax, …)`.
* **Stamp.** `style.stamp(fig, placeholder)` prints, in `MUTED` 6 pt under the axes, one line per stand-in:
  *"placeholder: ‖e_c‖_F stood in by rms‖Π(δ̂¹−δ̂²)_N‖ (second-order context term, action units) — run
  `run_context_linearization --phase context`"*. Empty block ⇒ no stamp, no style change.
* **Nothing is silently fabricated.** A quantity with no honest stand-in (`σ`, `γ`, the per-layer and
  per-token profiles) is left pending rather than invented; the pending panel still shows its axes, ticks,
  labels and grid, so the figure's layout is final today.
* **After the run the surrogate is kept**, as an independent check: `ec_rel_flow` and the measured
  `rms‖Π δ̂^e_N‖/rms‖Π δ̂^1_N‖` are two different second-order quantities that should agree in slope, and
  §7 S10 records their ratio.

Checked on disk: all five frames already have a complete 53-condition `flow_steps` run under
`results/pi05_libero_finetuned/`, so nothing in §5 is blocked on a missing frame — the only gaps are the
quantities this spec introduces.

Global: matplotlib, `style.use_style(7.5, 0.7)`, `TEXTW = 5.5`, PDF + PNG via `style.save`, one module per
figure, `FAMILY_COLOR`/`FAMILY_MARKER`/`FAMILY_LABEL` unchanged, recessive grid
(`ax.grid(alpha=0.6, color=GRID, lw=0.5)`), no dual y-axis, legend wherever ≥ 2 series, no per-point
annotation. **`wrist_yaw` (`#1baf7a`) always carries marker `^` and its legend label `wrist camera yaw`;
it is never identified by colour alone, including in single-series panels, where the marker plus a panel
title carries it.** Family series: `color=FAMILY_COLOR[f]`, `marker=FAMILY_MARKER[f]`, `ms=2.8`, `lw=1.3`.
Second style per family: same colour and marker, `mfc="white"`, `lw=1.0`, `ls=(0, (3, 1.6))`. Guides:
`color=FAINT, lw=1.0, ls=(0, (1, 1.2))`. x ticks throughout: `(0.01, 0.1, 1, 10, 100)` with
`minorticks_off()`, labels at 6.5 pt, matching `dose_first_order.py`.

### F1 — `context_linearization` (main)

* Module `plotting/context_linearization.py`; size `(TEXTW, 1.95)`; `1 × 3`, `wspace=0.30`, no shared y.
* Panel (a) — **the law.** x `‖Δo‖` (log), y `‖e_c‖_F` (log). Five family series. One `FAINT` dotted guide
  of slope 2 anchored at the smallest-dose point of `brightness`.
* Panel (b) — **the size.** x `‖Δo‖` (log), y `‖e_c‖_F / ‖Δc‖_F` (log). Five family series. `FAINT` dotted
  horizontal line at `0.01`; the per-family `r₁%` marked by a short `FAINT` vertical tick on the axis.
* Panel (c) — **the kind.** x `‖Δo‖` (log), y (log) `σ` (direction error, solid) and `γ` (gain error,
  dashed second style), five families each. In-panel 2-entry legend in `MUTED` at 6.3 pt for the two styles.
* Legend: shared, below the row, `ncol=4`, 6.5 pt, 7 entries — the five `FAMILY_LABEL`s plus
  `slope 2 (quadratic) guide` and `1% of ‖Δc‖_F`.
* Caption: *The VLM linearization residual `e_c = Δc − J_VLM Δo` grows quadratically in `‖Δo‖` and stays
  below 1% of `‖Δc‖_F` up to `‖Δo‖ = r₁%`, and what it misses is a direction error rather than a gain
  error.*
* **Today:** (a) and (b) render with all five families from the stand-in `surrogate.ec_abs_flow` /
  `ec_rel_flow` (the measured row-1 minus row-2 gap), in the open-marker style, with the stamp; the slope-2
  guide, the 1% line, the `r₁%` ticks and the fit all run on the stand-in, so the whole code path including
  `scaling.log_log_slope` is exercised. (c) is pending (`σ`, `γ` have no honest stand-in).
  **After `--phase context` (2 min/frame):** all three panels real, stamp gone, no code change.

### F2 — `context_forcing` (main)

* Module `plotting/context_forcing.py`; size `(TEXTW, 2.05)`; `1 × 2`, `wspace=0.30`.
* Panel (a) — **endpoint.** x `‖Δo‖` (log), y (log, action units) `(E‖Π δ̂^ĉ_N‖²)^{1/2}` solid per family
  and `(E‖Π δ̂^e_N‖²)^{1/2}` in the second style per family, plus the measured `W₂` as `INK` dots
  (`ms=2.8`, `zorder=4`) for scale — the same visual grammar as `dose_first_order`.
* Panel (b) — **does the flow amplify it?** x `‖Δo‖` (log), y (log) the flow-side relative contribution
  `rms‖Π δ̂^e_N‖ / rms‖Π δ̂^1_N‖` (solid, with a bootstrap CI band at `alpha=0.18` in the family colour)
  and the context-side `‖e_c‖_F/‖Δc‖_F` (second style, same colour). Coincidence of the two means the flow
  transports the linearization error without amplifying it.
* Legend: shared, below the row, `ncol=4`: five `FAMILY_LABEL`s, `a-priori first order Π δ̂^ĉ_N`,
  `contribution of e_c`, `measured W₂`; panel (b) adds a 2-entry in-panel style legend (`flow side` /
  `context side`).
* Caption: *Pushed through the flow, the context linearization error contributes `Π δ̂^e_N`, two to three
  decades below the a-priori first-order endpoint `Π δ̂^ĉ_N`, and its relative size tracks
  `‖e_c‖_F/‖Δc‖_F` — the Euler recursion neither amplifies nor damps it.*
* **Today:** (a) renders fully — `Π δ̂^ĉ_N` stood in by the stored `Π δ̂^1_N` (they differ by `Π δ̂^e_N`,
  which the panel is about to show is 2–3 decades smaller), `Π δ̂^e_N` stood in by
  `rms‖Π(δ̂¹−δ̂²)_N‖`, and `W₂` real. (b) renders its flow-side series from the same stand-in; its
  context-side series (`‖e_c‖_F/‖Δc‖_F`) is pending, so the panel shows one family set instead of two.
  **After `--phase forcing`:** both panels real, both series in (b) present, stamp gone.

### T1 — `context_linearization.tex` (main)

* Module `plotting/context_table.py`; `booktabs`, one row per family, on the primary frame
  `object_t5_step40`, with the four other frames' min–max in the caption.
* Columns: family | `r₁%` (in `‖Δo‖`) | `‖Δo‖/‖o‖` at `r₁%` | `‖Δc‖_F` at `r₁%` | `‖e_c‖_F/‖Δc‖_F` at the
  largest dose | `σ` at the largest dose | `γ` at the largest dose | fitted slope of `‖e_c‖` vs `‖Δo‖`
  [95% CI] | control slope of `‖Δc‖` | `rms‖Π δ̂^e_N‖ / rms‖Π δ̂^1_N‖` at the largest dose.
* Caption: *Per family, the 1% linearity radius of the VLM first-order model, the measured quadratic slope
  and the share of the first-order endpoint prediction that the linearization misses.*
* **Today:** `‖Δc‖_F`, `‖Δo‖/‖o‖` and the control slope are real; `r₁%`, the `‖e_c‖` slope and the endpoint
  ratio are computed from the stand-in and printed in parentheses with a table note; `σ` and `γ` print
  `--`. Rule: a null cell prints `--`, a stand-in cell prints `(value)`. **After `--phase context`:** eight
  of ten columns real; **after `--phase forcing`:** all ten.

### A1 — `appendix/context_layers`

* Module `plotting/context_layers.py`; `(TEXTW, 2.0)`; `1 × 2`, `wspace=0.28`.
* (a) x layer index `1..18` (linear, ticks `1, 6, 12, 18`), y (log) `‖ΔK_l‖_F` solid and `‖ΔV_l‖_F` second
  style, five families at their `r₁%` dose. (b) same x, y (log) the per-layer relative residual
  `‖e_c,l‖_F/‖Δc,l‖_F`, five families, three doses of `patch_worst` added as increasingly opaque lines.
* Legend below, `ncol=3`. Caption: *The context displacement and its linearization residual across the 18
  prefix layers: the residual concentrates in the deeper layers, where the prefix is most nonlinear in the
  pixels.*
* **Today:** both panels pending (no per-layer quantity exists in `results/` — `conditions.json` keeps only
  the global `dc_fro` and the max-over-layers `dc_op`); axes, ticks, labels and layout are final.
  **After `--phase context`:** real.

### A2 — `appendix/context_tokens`

* Module `plotting/context_tokens.py`; `(TEXTW, 2.45)`; `2 × 3` `imshow` grid, rows = camera (agentview,
  wrist), columns = three conditions at matched `‖Δo‖` (`brightness`, `noise`, `patch_worst`); one shared
  horizontal colorbar below, sequential colormap **reused from `plotting/patch_heatmaps.py`** (no new
  colour is introduced). Each panel is the 16×16 SigLIP token grid of `‖e_c(token)‖/‖Δc(token)‖`, with the
  perturbed patch outlined in the `patch_worst` column exactly as `patch_heatmaps` outlines it, and the same
  left–right mirroring convention documented in `perturbations/patch_direction.py`.
* Single series per panel, so no legend; column titles carry the family, row labels the camera.
* Caption: *Where the linearization fails: the residual is spread uniformly for a global perturbation and
  sharply localized on and around the perturbed patch for a single-token one.*
* **Today:** the six panels render the **clean camera inputs** already in `<D>/camera_inputs/` at low
  opacity with the pending mark and the patch outline in place, so the layout, the mirroring convention and
  the colorbar are settled. **After `--phase context`:** the per-token residual grids replace them.

### A3 — `summary/context_linearization` (appendix)

* Module `plotting/summary_frames.py::context_linearization`; `(TEXTW, 2.6)`; `2 × 3`, one panel per study frame, sixth axis
  `axis("off")` carrying the legend (the `dose_first_order` pattern). x `‖Δo‖` (log), y
  `‖e_c‖_F/‖Δc‖_F` (log), shared y, five family series per panel, `FAINT` dotted 1% line.
* Caption: *The same picture at all five study frames: the 1% linearity radius varies by less than a factor
  of two across frames and task suites.*
* Drawn by `scripts/make_summary.py` into `figures/<model>/summary/appendix/` (§4.8).
* **Today:** all five panels render from the stand-in (every frame has a complete flow-steps run), so the
  cross-frame consistency message is already visible. **After `--phase context` on all five frames
  (9 min):** all five real.

### A4 — `appendix/context_forcing_steps`

* Module `plotting/context_forcing_steps.py`; `(TEXTW, 2.6)`; `2 × 3`, one panel per family at its `r₁%`
  dose, sixth axis off carrying the legend. x flow step `k` (linear, ticks `1, 4, 7, 10`), y (log, action
  units) four series in the family colour: `rms‖Π φ_k‖` (`INK`, solid, `lw=1.8`), `rms‖Π J^c_k Δĉ‖`
  (family colour, dashed), `rms‖Π J^c_k e_c‖` (family colour, open marker), `rms‖Π e^cc_k‖` (family colour,
  dotted). Each panel is titled with `FAMILY_LABEL` and its dose, so `wrist_yaw` is named in text.
* Caption: *The exact decomposition of the context forcing (eq. 44) per Euler step: the first-order term
  `J^c_k J_VLM Δo` accounts for the forcing to within the two second-order terms at every step.*
* **Today:** the `rms‖Π φ_k‖` series is **already real** in every panel (it is the `forcing` field of
  `step_statistics`, in `<D>/flow_steps.json`); the other three series are pending, so each panel shows one
  real curve plus the pending mark. **After `--phase forcing`:** all four series real in all five panels.

---

## 6. Main paper vs `figures/appendix/`

| figure | placement | reasoning |
|---|---|---|
| F1 `context_linearization` | **main, §5.3** | It is the whole of eqs. 41–42 in one row: the quadratic law, its size relative to `‖Δc‖`, and its character. Without it §4.4's replacement of `Δc` by `Δĉ` is unjustified. |
| F2 `context_forcing` | **main, §5.3** | Eq. 44 is a claim about the *flow*, not about the VLM; F1 alone would leave open whether a 1% context error becomes a 30% action error. Panel (b) is the non-obvious result. |
| T1 `context_linearization.tex` | **main, §5.3** | `r₁%` and the fitted slopes are numbers a reader will quote; putting them in a table saves a third figure. |
| A1 `context_layers` | appendix | A mechanism question (which layers), not a claim the theorem needs. |
| A2 `context_tokens` | appendix | Visually the most striking, but it explains *where* rather than *how much*; §5.3 has no room and the patch story already has `patch_heatmaps` in the main text. |
| A3 `summary/context_linearization` | appendix | Generalization across frames; one sentence in §5.3 ("consistent across all five frames, Fig. A3") carries it. It also lives in the cross-frame summary folder, where the other per-frame generalization figures already are. |
| A4 `context_forcing_steps` | appendix | Per-step detail behind F2(a)'s endpoint; the endpoint is what the bound uses. |

§5.3 is one subsection: it carries **two figures and one table**, roughly two thirds of a column of figure
area, leaving room for the sibling agent's flow-residual figure in the same subsection or the next. The
four appendix figures are all CPU-only replots of arrays the same run already wrote, so the split costs
nothing. All seven render today (§5.0), so the paper's §5.3 layout, captions and cross-references can be
written and typeset before the overnight run lands; only the numbers change.

---

## 7. Sanity checks (`validation.json`, plus the tests of §4.9)

| id | check | pass criterion |
|---|---|---|
| S1 | **Zero perturbation.** A `null` condition with `Δo = 0` is added to the run: `Δĉ`, `Δc`, `e_c`, `φ_k`, `g^ĉ_k`, `g^e_k`, `δ̂^ĉ_k`, `δ̂^e_k`, `e^cc_k` are all identically zero. | bitwise `0.0` everywhere (a JVP along a zero tangent is exactly zero; any nonzero value means state leaked between conditions) |
| S2 | **`Δĉ → Δc` as `‖Δo‖ → 0`, with the right slope.** Per family, `‖e_c‖_F/‖Δc‖_F` decreases monotonically over the fit window and the fitted slope of `‖e_c‖` vs `‖Δo‖` lies in `[1.7, 2.3]`; the control slope of `‖Δc‖` vs `‖Δo‖` lies in `[0.9, 1.1]`. | recorded per family; a failure is reported, not silently fitted around |
| S3 | **`φ_k` from stored `v_prime` matches a fresh evaluation.** For three conditions, recompute `φ_k = dt(v(z_k\|c') − v(z_k\|c))` on 16 draws on the GPU and compare with `flow_deviation.forcing(v, v_prime, dt)` read from `<R>/flow_steps`. | relative error `< 1e-6`; exactly `0` is expected, since the README guarantees bitwise-reproducible float32 runs. This simultaneously proves our `c'` is the one `run_flow_steps` used (same render, same seed, same clip) |
| S4 | **Forward mode vs central differences through the VLM.** `‖(c(o+εΔo) − c(o−εΔo))/(2ε) − Δĉ‖_F / ‖Δĉ‖_F` for `ε ∈ {0.1, 0.04, 0.02, 0.01}`, plain and Richardson-extrapolated, on three conditions — the same protocol as `run_patch_jacobian.validate`. | Richardson value `≤ 1e-3` and decreasing with `ε` |
| S5 | **Linearity of the propagation.** `‖Π(δ̂^ĉ_N + δ̂^e_N) − Π δ̂^1_N‖ / ‖Π δ̂^1_N‖`, computed for **every** condition (free, since calls 1 and 2 of §2.3 are run separately). | `< 1e-5`; this is the audit that `Δĉ` was propagated a-priori and never derived from the a-posteriori `delta_hat_1` |
| S6 | **Homogeneity.** `‖Δĉ(2Δo) − 2Δĉ(Δo)‖/‖Δĉ(Δo)‖` on one condition. | `< 1e-6` (catches a mis-plumbed tangent, e.g. the wrong camera slot) |
| S7 | **Agreement with existing data.** `dc_fro`, `dc_fro_rel`, `dc_op` recomputed here vs `<R>/flow_steps/conditions.json`. | relative difference `< 1e-12` (same float64 reduction on the same tensors) |
| S8 | **Clip guard.** Per condition, `du_clip_ratio = ‖Δo‖_achieved / ‖Δo‖_nominal`; conditions with ratio `< 0.98` are marked and excluded from every slope fit, and drawn with an open marker in F1. | recorded; the fit window in `context_linearization.json` names the excluded ids |
| S10 | **Surrogate agreement.** After the run, the stand-in of §5.0 and the real measurement are two distinct second-order quantities: record `rms‖Π(δ̂¹−δ̂²)_N‖ / rms‖Π δ̂^e_N‖` and the difference of their fitted slopes, per family. | both slopes in `[1.7, 2.3]`; the ratio is *not* expected to be 1 (they are different terms of eq. 44) and is reported, not asserted. A ratio far from `O(1)` means one of the two second-order channels dominates, which is itself a §5.3 sentence. |
| S9 | **Prefix layout.** `pad[0].sum() == 2 * 256 + n_text` and `len(layers(c)) == 18`, asserted before any per-token reduction. | assertion, so A2's token→grid mapping can never silently mis-map |

---

## 8. Handoff to the sibling flow-residual agent (eqs. 46–48)

**What I hand them.**

* `<R>/context_linear/post/<id>.npz:pi_e_cc`, shape `[10, 512, 70]` float32: `Π e^cc_k`, the pure-context
  second-order term of eq. 44, which is one of the three pieces of their
  `e_k = e^zz_k + e^cc_k + e^zc_k`. **Draw index `j` is draw `j` of the seed-2 stream at the full 512
  draws**, so it aligns row-for-row with their `z_prime` and `delta_hat_1..3` with no slicing.
* `<R>/context_linear/post/<id>.npz:pi_g_err` and `prior/<id>.npz:pi_g_hat`: their sum is
  `Π J^c_k Δc`, the exact one-step context forcing at the clean point, which they need to isolate `e^cc_k`
  from `e_k` without re-running a JVP.
* `<D>/context_linearization.json`, keyed by the **same condition ids** as `<D>/flow_steps.json`, so their
  plotting code joins on `id` with no new bookkeeping. Its
  `fits.<family>.r_1pct` is the dose marker I suggest both of us annotate.
* `frame_analysis/scaling.py` (`log_log_slope`, `local_slope`, `threshold_crossing`) — they will want the
  same slope machinery for `e^zz` (expected slope 2 in `‖δ‖`) and `e^zc`; using one implementation keeps the
  two subsections' numbers comparable.
* `style.appendix(out)`.

**What I need from them.**

1. A one-line agreement on the sign and definition of `e^cc_k` — mine is
   `e^cc_k = φ_k − J^c_k Δc = φ_k − J^c_k Δĉ − J^c_k e_c`, i.e. the part of the exact context forcing that no
   linear model of `c` explains, with the clean flow state held fixed (eq. 43's definition of `φ_k`). If
   their eq. 46 splits `e_k` with a different convention for the cross term `e^zc_k`, the residual
   `e_k − e^zz_k − e^cc_k` must be theirs, not mine.
2. Confirmation that they will also `Π`-project before storage and stay on the 512-draw seed-2 stream. If
   the overnight window forces me to `--n 256` (§2.3), `pi_e_cc` is the first 256 draws and their
   comparisons slice `[:, :256]`; `run.json` records `n`, so their collector should read it rather than
   assume.
3. Their opinion on `style.pending` / `style.stamp` (§4.7): if they adopt the same two helpers, both
   subsections' figures render today under one convention and neither of us edits plotting code after the
   overnight run.
4. Figure-name disjointness: my figures are `context_*`, theirs `flow_residual_*` (or whatever they pick).
   **A4 `context_forcing_steps` is mine** (it is eq. 44, per step); their per-step split of `e_k` (eq. 46) is
   theirs even though `Π e^cc_k` appears in both — we cite each other rather than duplicate the panel.
5. No changes to `frame_analysis/context.py::context_change`, `robustness_bound/flow_deviation.py` or
   `plotting/style.py`'s palette, all of which we both read.

**Shared, unchanged, read-only for both of us:** `<R>/flow_steps/{clean.npz, <id>.npz, conditions.json}`, `robustness_bound.flow_deviation.{rms, forcing, first_order_trajectory,
step_statistics}`, `robustness_bound.transport.executed`, `frame_analysis.conditions.FLOW_STEPS`.

---

## 9. Cost

New GPU stage, `run_context_linearization`, on an RTX 5090, float32, deterministic kernels:

| item | per condition | per frame (53 conditions) | all 5 frames (265) |
|---|---|---|---|
| `--phase context` (stage A): `c'` forward + prefix JVP + float64 reduction | ≈ 2 s | ≈ 2 min | ≈ 9 min |
| `--phase forcing` (stage B): 4 `velocity_jvp` × 10 steps × 32 batches of 16, `n = 512` | ≈ 96 s | ≈ 85 min | ≈ 7.1 h |
| model load, scene setup, `clean.npz` read | — | ≈ 1.5 min | ≈ 8 min |
| **total new GPU** | **≈ 98 s** | **≈ 1.5 h** | **≈ 7.4 h** |
| `--validate` (S3, S4, S6, on three conditions) | — | ≈ 1.5 min | ≈ 8 min |

The lever, if the overnight window is contended: `--n 256` ⇒ ≈ 3.7 h, `--n 128` ⇒ ≈ 1.9 h for five frames,
affecting only the CI band width in F2(b). The context phase (9 min for all five frames) is independent of
the window and should be run first, since it alone makes F1, A1, A2, A3 and most of T1 real.

Context for the overnight plan: all five frames already have a complete 53-condition `flow_steps` run
(checked on disk under `results/pi05_libero_finetuned/`), so **the night only has to carry this new
stage**: ≈ 7.4 h at `--n 512`, or ≈ 3.7 h at `--n 256`. It is resumable per condition and independent
across frames, and if `run_flow_steps` is rerun for other reasons this stage simply follows it in the same
loop.

Free (CPU): `φ_k`, `Π δ_k`, `Π δ̂^1_k`, `Π δ̂^2_k`, `W₂`, `e^cc_k`, every norm of `Δc` already in
`conditions.json`, the §5.0 stand-in, `collect_context_linearization` (≈ 15 s per frame), all seven figures
and the table (seconds). Everything in §5 renders today at zero GPU cost.

Storage: ≈ 7.4 MB per condition ⇒ ≈ 390 MB per frame, **≈ 2.0 GB total** in `<R>/context_linear/` (the
same order as the 2.0 GB `flow_steps` already holds), plus ≈ 60 KB of compact data per frame. The full
`Δĉ`/`e_c` tensors (5.5 GB for the grid) are never written unless `--save-tangent` names a condition.

Peak VRAM: ≈ 4 GB for the prefix JVP (forward mode retains no graph, unlike `run_patch_jacobian`'s 24 GB
reverse-mode pass), plus two batch-16 contexts at 331 MB each — comfortably inside the existing budget, so
stage A and stage B share one process and one model load.

**Why a separate stage rather than an extension of `run_flow_steps`:** folding these four JVPs into
`perturbed_run` would invalidate 2.0 GB of existing bit-reproducible results and couple a 7-hour
measurement to a 6-hour one that is already validated. As its own resumable stage it touches no existing
output, can be interrupted and continued, and its cheap phase can be run at any time — the main-paper
frame `object_t5_step40` becomes fully real in **2 minutes (context phase) + 85 minutes (forcing phase)**
on top of results that already exist.
