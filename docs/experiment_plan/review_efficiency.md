# Review 3 — efficiency and clean-code standards

Reviewer 3 of 3. Lens: reconcile three overlapping GPU plans into one, and check the proposed code against the
repo it lands in (`/home/mht/research/vla/pi05_vla_analysis/vla_flow_robustness`, core = 2 239 lines across
`robustness_bound` / `frame_analysis` / `plotting` / `scripts`).

**Binding constraint: ~7.5 h total new GPU for all five frames (~1.5 h/frame for all new work combined).**
The reconciled plan below meets it at **7.43 h** with no measurement dropped, at the full 512 draws, with
`results/flow_steps/` untouched byte for byte.

Everything is checked against the source, not against the specs' description of the source. Load-bearing facts
verified on disk:

* `perturbed_run` (`frame_analysis/flow_steps.py:35-65`) truncates every stored array with `[..., :ACTION_DIM]`
  to `[·, n, 50, 7]`. One condition is **38 708 476 B** — exactly `(11+10+11+11+11) × 512 × 50 × 7 × 4`. The flow
  spec's account of the truncation is correct.
* `scripts/runs.py::start_run` stringifies its params and **`raise SystemExit` on any mismatch**. The five
  existing `flow_steps/run.json` hold exactly `{n, batch, checkpoint, frame}`.
* `run_flow_steps.py:67` draws `policy.noise(NOISE_DRAWS=1024, NOISE_SEED=2)[:args.n]` — so the first 256 of the
  stored 512 *are* the first 256 of the 1024 stream. Pairing at any prefix length is available.
* Five frames × 2.0 GB of `flow_steps/` exist (10 GB, ≈ 6.7 h of sunk GPU). Disk: **2.0 TB free** of 3.7 TB.
* `collect_figure_data.py` reads every stored array through `transport.executed(...)`. **No consumer anywhere
  reads the 50×7 arrays at anything but Π = 10×7.**
* `tests/` has no `tests/gpu/`. GPU tests live at top level with markers (`tests/test_context_jvp.py`).
* `tests/test_context_jvp.py` already exists and already validates the **velocity** context JVP by Richardson
  extrapolation. Both a-posteriori specs propose a file that sounds like it and is not it.
* `collect_flow_steps` already refuses to merge rows with a mismatched `directions_sha1` (`raise SystemExit` on
  `stale`) — the precedent for the provenance guardrail of §B.5.

**Cost calibration, re-derived rather than taken on trust.** `run_flow_steps` ≈ 90 s/condition at n = 512,
batch 16, N = 10 ⇒ 320 batch-steps ⇒ 0.281 s/batch-step. `perturbed_run` does 3 jvp + 1 forward per batch-step;
at jvp ≈ 2× forward that is 7 forward-equivalents ⇒ **1 fwd-eq ≈ 0.040 s per batch of 16 ⇒ 1.29 s per condition
at 512 draws.** This reproduces the flow spec's calibration exactly and the context spec's to 25 %.

---

## A. The deduplicated quantity → stage → consumer table

Three new GPU stages. **Δc-hat, `J^c_k Δc` and every velocity evaluation are produced exactly once.**

| # | quantity | produced by | consumed by |
|---|---|---|---|
| 1 | `z_k`, `v_k` (full 32 dims) | **existing** `flow_steps/clean.npz` | every stage; never recomputed |
| 2 | `z'_k`, `v'_k` (7 d), `δ̂^{1,2,3}_k` | **existing** `flow_steps/<id>.npz` | W2 rows 4/7; flow §2.3 free `E^cc` + row surrogates; context §5.0 stand-in |
| 3 | `du_norm`, `du_rel`, `dc_fro`, `dc_op` | **existing** `flow_steps/conditions.json` | every x-axis |
| 4 | `ĝ_k` (isotropic clean-side state gain) | **S1** `run_state_gain` | `slack.gronwall`; W2 F1/F5, Table 3 |
| 5 | `Δĉ = J_VLM Δo`, `e_c`, layer/token profiles, `γ`, `σ`, `du_clip_ratio` | **S2** `run_context_linearization` | context F1/A1/A2/A3/T1; W2's `dc_hat_fro` |
| 6 | `J^z_k δ_k` (`j_delta`) | **S3** jvp `(dz=δ_k, dc=0)` | flow `e^zz`, `one_step_residual` |
| 7 | `J^c_k Δc` (`j_dc`) | **S3** jvp `(dz=0, dc=Δc)` | flow `e^cc`; **W2's `F_k`** — kills W2's +25 % rerun; context's `g_err` by difference |
| 8 | `J^c_k Δĉ` (`g_hat`) | **S3** jvp `(dz=0, dc=Δĉ)` | context F2/A4; **W2's `drive_hat_norm`** |
| 9 | `J^c_k e_c` (`g_err`) | **CPU**, `= j_dc − g_hat` | context F2/A4 — *context's jvp call 4, deleted* |
| 10 | `Π δ̂^ĉ_k` (a-priori first-order trajectory) | **S3** jvp `(dz=δ̂^ĉ_k, dc=0)` + row 8 | context F2(a); **W2's `delta_hat_1_hat`** |
| 11 | `Π δ̂^e_k` | **CPU**, `= Π δ̂^1_k − Π δ̂^ĉ_k` | context F2 — *context's jvp call 2, deleted* |
| 12 | `v(z'_k\|c')` | **S3** forward | advances `z'`; `e^zc` |
| 13 | `v(z'_k\|c)` | **S3** forward — *the one evaluation no stored run holds* | `e^zz`, `e^zc` |
| 14 | `v(z_k\|c')` | **NOT COMPUTED** — §B.2 shows it is unnecessary | — |
| 15 | `e^zz_k` | **S3**, from rows 1/6/13 | flow F1/F2/T1 |
| 16 | `Π e^cc_k` | **CPU**, `= Π φ_k − Π j_dc` (`φ_k` free from stored `v_prime`) | flow F1/F2/T1; context A4 — *one forward/step saved* |
| 17 | `Π e^zc_k` | **CPU**, `= Π e_k − Π e^zz_k − Π e^cc_k` | flow A1; context cites |
| 18 | `E^zz_k` | **S3** jvp `(dz=E^zz_k, dc=0)` | flow F1/F2/T1 |
| 19 | `E^cc_k` | **CPU**, `= Π(δ̂²_k − δ̂¹_k)` (flow §2.3, exact, **all 53 doses**) | flow F1/F2/T1/A3 — *flow's accumulation jvp deleted* |
| 20 | `E^zc_k` | **CPU**, `= Π(δ_k − δ̂¹_k) − E^cc_k − E^zz_k` (exact) | flow F1/F2/T1 — *flow's accumulation jvp deleted* |
| 21 | `E^cc`, `E^zc` **measured copies** | **S3**, audit conditions only (6/frame) | checks S2/S3 — the only reason those jvps survive |
| 22 | `Π T_{N,k+1} e^a_k` (footprints) | **S3**, 5 picks × primary frame | flow F1 row 2, A1 |
| 23 | `W₂`, per-step `W₂`, split-half floor | **CPU** `transport` | W2 F1/F2/F5; flow F2; context F2(a) |
| 24 | region A, `Q`, `Q_cp`, `Q_B`, `Q_B̂` | **CPU** `region` | W2 F3/F4, Tables 1/2 |
| 25 | `κ` | **CPU** `fit_slack` | `slack`, W2 F1/F2/F5/F6, Tables 1/3 |

**Rows 9, 11, 14, 16, 17, 19, 20 are the deduplication** — quantities three teams each budgeted GPU for and which
are exact CPU subtractions of things another team already computes, or (row 14) are not needed at all. Together
they delete **7.1 h + 4.4 h + 1 forward per step**.

### Verdict: the W2 team's `run_flow_steps` rerun is **not needed. Delete it. −10.7 h.**

Its two new outputs are rows 7 and 8/10 above, produced by S3 at zero marginal cost. **Experiments I and II
therefore need ZERO new GPU** — they run off the existing 512-draw `flow_steps/` results, at full precision, for
free. Three further reasons it must not happen:

1. It adds `dc_hat_mode` to `run.json`. `start_run` compares the full dict and `raise SystemExit` on mismatch,
   so **all five existing `flow_steps/` runs become un-resumable the moment the flag lands** — the only recovery
   is `rm -rf`. The repo's own convention rejects this plan.
2. It regenerates the directory the draft's numbers are cited from, risking the README's headline guarantee
   ("a rerun reproduces its outputs bit for bit") for zero new measurement.
3. It was 10.7 h — 85 % of the entire new budget — for two arrays that fall out of a 155 s/condition stage.

The W2 spec's §8 justification, "neither can be obtained from stored arrays", is true and beside the point.
Neither can be obtained from *stored* arrays; both come free from the *other teams' new stages*, which the spec's
own §2.6 interface section should have caught.

---

## B. THE reconciled GPU plan

### B.0 Headline

| | | |
|---|---|---|
| three specs as written | 30.9 h | 2.0 + 18 GB |
| **reconciled, full 512 draws, thinned S3 grid** | **7.43 h** | **1.5 GB** |
| reconciled, full 53-dose grid, if batching ≥ 2× | 7.54 h | 3.2 GB |
| reconciled, thinned grid **and** batching 2× | 4.66 h | 1.5 GB |

**Meets 7.5 h.** No draw halving. No measurement dropped. `results/flow_steps/` untouched.

### B.1 Can the two a-posteriori stages fuse? Yes — and the fusion is free

Answering the coordinator's dominant question directly, before anything else.

The flow team's argument against fusing was about **not rewriting `results/flow_steps/`**, the certificate's
input. It does not carry over to fusing the two *new* stages with each other: neither owns any existing bytes,
both are a-posteriori, both walk the same clean Euler trajectory over the same conditions with the same
`clean.npz`, and both issue `velocity_jvp` calls at the identical primal `(z_k, c)`. The four reasons in flow
§2.4 — firewall, cheaper, resumability, provable consistency — all survive fusion intact, because the fused stage
is *still* a separate tree from `flow_steps/`.

The fusion is better than free. Written out per Euler step:

```
flow stage alone:      J^zδ,  J^cΔc,  E^zz,  E^cc,  E^zc           5 jvp + 3 fwd = 13 fwd-eq
                                      └─free from δ̂²−δ̂¹─┘ └─free by subtraction─┘
context forcing alone: δ̂^ĉ,  J^cΔĉ,  δ̂^e,  J^c e_c                4 jvp        =  8 fwd-eq
                                     └─free from δ̂¹─┘  └─free = j_dc − g_hat─┘
                                                         separate total = 21 fwd-eq = 271 s/condition

FUSED:                 J^zδ,  J^cΔc,  J^cΔĉ,  δ̂^ĉ,  E^zz          5 jvp + 2 fwd = 12 fwd-eq = 155 s/condition
```

**The context team's entire 7.1-hour forcing phase becomes free**, by trading it against the flow team's two
provably-redundant accumulation jvps. 21 fwd-eq → 12, a **43 % cut with nothing lost**. (The coordinator's
estimate was separate ≈ 251 s / fused 125–180 s; the real accounting is 271 s → 155 s, at the good end.)

### B.2 Per-step evaluation accounting, deduplicated

**Primals visited per step k.** `torch.func.jvp` returns `(primal_out, tangent_out)`, so any jvp at `(z_k, c)`
yields `v(z_k|c)` free — and it is on disk anyway as `clean.npz:v`. So `(z_k, c)` costs no forward.

| primal | needed for | forwards |
|---|---|---|
| `(z_k, c)` | every jvp below | **0** — free with any jvp, and on disk |
| `(z'_k, c')` | advances `z'_{k+1}`; enters `e^zc` | **1** |
| `(z'_k, c)` | *the one evaluation no stored run holds*; `e^zz`, `e^zc` | **1** |
| ~~`(z_k, c')`~~ | ~~full-dim `v'_k` for `e^cc`, `e^zc`~~ | **0 — eliminated, see below** |

**Eliminating the third forward.** Both specs budget `v(z_k|c')` in full 32 dims, because `e^cc` and `e^zc` are
*propagated* and propagation needs full dims. But accumulate **`E^zz`** instead of `E^zc` and the need vanishes:

* `e^zz_k = dt[v(z'_k|c) − v_k] − J^z_k δ_k` uses only `(z'_k, c)` and `(z_k, c)`. So `E^zz` is accumulable.
* `E^cc` is free from disk at **all 53 doses** (flow §2.3: `Π(δ̂²_k − δ̂¹_k)`, exact).
* `E^zc = Π(δ_k − δ̂¹_k) − E^cc_k − E^zz_k`, exact, free.
* The *local* terms are only ever reported after Π: `Π e^cc_k = Π φ_k − Π j_dc` with `Π φ_k` free from the stored
  7-dim `v_prime`; `Π e^zc_k = Π e_k − Π e^zz_k − Π e^cc_k`, free.

Neither spec noticed this, because each needed only one of the two accumulations and neither checked whether the
*other* could be the one computed. **−1 forward/step, and `v(z_k|c')` is never evaluated.**

**Tangent passes, all at the shared primal `(z_k, c)`** — this shared primal is what makes §E's benchmark work:

| id | tangent `(dz, dc)` | gives | consumers | flag |
|---|---|---|---|---|
| T1 | `(δ_k, 0)` | `J^z_k δ_k` (`j_delta`) | `e^zz`, `one_step_residual` | `--residual-split` |
| T2 | `(0, Δc)` | `J^c_k Δc` (`j_dc`) | `e^cc`; **W2's `F_k`**; `g_err` by difference | `--forcing-magnitude` |
| T3 | `(0, Δĉ)` | `J^c_k Δĉ` (`g_hat`) | context F2/A4; **W2's `F̂_k`** | `--context-forcing` |
| T4 | `(δ̂^ĉ_k, 0)` | propagates `δ̂^ĉ` (+T3) | context F2(a); **W2's `delta_hat_1_hat`** | `--context-forcing` |
| T5 | `(E^zz_k, 0)` | accumulates `E^zz` | flow F1/F2/T1 | `--accumulate` |
| T6 | `(E^cc_k, 0)` | measured `E^cc` — **audit conditions only** | check S2 | `--audit` |
| T7 | `(E^zc_k, 0)` | measured `E^zc` — **audit conditions only** | check S3 | `--audit` |

**Floor argument.** T1 and T2 are each required by an identity nothing else supplies. Exactly two context-tangent
jvps are required to separate `J^c_kΔc` from `J^c_kΔĉ` (T2, T3); the third, `J^c_k e_c`, is their difference.
Exactly one of `{E^zz, E^zc}` must be accumulated; the other two follow. T4 must be direct, because `δ̂^ĉ` is
a-priori and deriving it from the a-posteriori `δ̂¹` would break the firewall. **5 jvps + 2 forwards = 12 fwd-eq
is the floor for the full union.** There is no further lever that does not delete a measurement.

**Per condition:** 12 fwd-eq × 10 steps × 1.29 s = **155 s** (audit conditions, +T6/T7: 16 fwd-eq = **206 s**).

### B.3 The fused stage

**Name:** `run_flow_residuals`. **Script:** `src/vla_flow_robustness/scripts/run_flow_residuals.py`.
**Module:** `src/vla_flow_robustness/frame_analysis/flow_residuals.py` (~110 lines).
**Output:** `results/<model>/<frame>/flow_residuals/`.

```bash
python -m vla_flow_robustness.scripts.run_flow_residuals \
    --out $R/flow_residuals --source $R/flow_steps --context $R/context_linear \
    --frame <frame> --checkpoint <ckpt> --all --directions $R/patches/directions.npz \
    [--grid thinned|full]              # default: thinned (conditions.FLOW_RESIDUALS)
    [--no-residual-split]              # drops T1 and the (z'_k,c) forward   -3 fwd-eq/step
    [--no-forcing-magnitude]           # drops T2                            -2
    [--no-context-forcing]             # drops T3, T4                        -4
    [--no-accumulate]                  # drops T5                            -2
    [--audit zero,picks|none|all]      # T6, T7 on the named ids     default: zero,picks
    [--footprints picks|none|<ids>]    # the O(N^2) sweep            default: picks, primary frame
```

**All checks default on**; every `--no-*` is opt-out, so the plain invocation computes everything in one
traversal. The flags form a small dependency DAG which the script resolves and prints at start-up together with
the resulting fwd-eq/step, e.g.

```
enabled: residual_split forcing_magnitude context_forcing accumulate | audit=zero,picks footprints=picks
grid=thinned_v1 (30 conditions, sha1 4f2a9c1e) n=512 batch=16 -> 12 fwd-eq/step, est. 155 s/condition
```

`--no-forcing-magnitude` together with `--residual-split` is a hard error (`e^cc` needs `j_dc`); the script says
so by name rather than producing a silently incomplete tree.

**Outputs, and which consumer reads which key** (all Π-projected to 70 before leaving the GPU, §D):

| file / key | shape | written by flag | read by |
|---|---|---|---|
| `prior/<id>.npz : pi_g_hat` | `[10,512,70]` | `context-forcing` | context F2/A4; W2 `apriori.json:forcing_hat` |
| `prior/<id>.npz : pi_delta_hat_prior` | `[11,512,70]` | `context-forcing` | context F2(a); W2 `apriori.json:first_order_hat` |
| `post/<id>.npz : j_dc` | `[10,512,70]` | `forcing-magnitude` | flow `e^cc`; **W2 `apriori.json:forcing`**; context `g_err` |
| `post/<id>.npz : j_delta` | `[10,512,70]` | `residual-split` | flow `one_step_residual` |
| `post/<id>.npz : e_zz` | `[10,512,70]` | `residual-split` | flow F1/F2/T1/A1 |
| `post/<id>.npz : E_zz` | `[11,512,70]` | `accumulate` | flow F1/F2/T1 |
| `post/<id>.npz : E_cc_meas, E_zc_meas` | `[11,512,70]` | `audit` | checks S2, S3 only |
| `post/<id>.npz : p_zz, p_cc, p_zc` | `[10,128,70]` | `footprints` | flow F1 row 2, A1 |
| `conditions.json` | — | always | provenance, §B.5 |
| `validation.json` | — | always | §G |

Derived on the CPU at collect time, never stored: `g_err = j_dc − g_hat`; `Π δ̂^e = Π δ̂¹ − Π δ̂^ĉ`;
`Π e^cc = Π φ − Π j_dc`; `Π e^zc = Π e − Π e^zz − Π e^cc`; `E^cc = Π(δ̂²−δ̂¹)`;
`E^zc = Π(δ−δ̂¹) − E^cc − E^zz`.

### B.4 The remaining lever: thin the dose grid. **Confirmed — do not halve the draws**

Fusion alone gives 54 × 155 s ≈ 2.43 h/frame, still 1.6× over budget. One lever is needed. I confirm the
coordinator's ruling and overturn the draw-halving option, with reasoning.

**Why halving is not the right lever, even though its precision cost is small.** Every reported quantity is
`rms(x)` over draws. For 70-dimensional deviations the relative standard error of `√(mean‖x‖²)` is
≈ CV(‖x‖²)/√(2n) with CV ≈ √(2/70) ≈ 0.17, i.e. **0.53 % at n = 512 and 0.75 % at n = 256** — negligible either
way. So halving is cheap in *precision*. It is expensive in *consistency*:

* Every a-posteriori number in the plan is a **ratio against a stored 512-draw quantity** (`E^cc` from
  `δ̂²−δ̂¹`; the row-1 total from `δ−δ̂¹`; `W₂`). Rows 19 and 20 of table A *derive* `E^cc` and `E^zc` by
  subtracting a new array from a stored one. At n = 256 every stored array must be sliced `[:, :256]`, which
  changes the published `E^cc` and total series away from the 512-draw values already computed and quoted, and
  puts two draw counts in one panel of flow F2.
* On S2: pairing **does survive**, because `run_flow_steps` draws `policy.noise(1024, 2)[:512]`, so the first 256
  of the stored 512 are the first 256 of the same seed-2 stream. If halving were ever adopted it must take the
  **first 256 of the seed-2 stream** and slice the stored arrays identically — confirming the coordinator's
  specification. But S2 would then be a 256-draw check of a 512-draw array's prefix: weaker, and needing a
  caveat in every caption.
* Thinning, by contrast, degrades only the *density of the dose axis*, and the quantities at stake (a log-log
  slope, a breakdown dose, dominance shares) are per-family fits **across** doses. Nothing on any single
  condition loses precision.

**Verdict: thin, keep 512.** If a further 1.3× is ever needed, halving is the correct next lever and is nearly
free in precision — but it is not needed now.

**The thinned grid** (`conditions.FLOW_RESIDUAL_LEVELS`, new; `FLOW_STEP_LEVELS` and `PATCH_NORMS` untouched):

| family | today | **thinned** | dropped | small-dose pts |
|---|---|---|---|---|
| brightness | 8 | `[0.05, 0.1, 0.2, 0.4, 0.8, 2.0]` | 0.15, 1.5 | 4 (≤0.4) |
| noise | 9 | `[0.01, 0.02, 0.05, 0.1, 0.4, 0.8]` | 0.03, 0.15, 0.2 | 4 (≤0.1) |
| wrist_yaw | 14 | `[0.05, 0.1, 0.2, 0.5, 2.0, 20.0]` | 8 levels | 4 (≤0.5) |
| patch_worst | 11 | `[0.01, 0.05, 0.2, 0.5, 2.0, 20.0]` | 5 levels | 4 (≤0.5) |
| patch_random | 11 | `[0.01, 0.05, 0.5, 2.0, 20.0]` | 6 levels | 3 (≤0.5) |
| | 53 | **29** + `RESIDUAL_ZERO` = **30** | | |

Constraints checked, one by one:

* **Nothing on disk becomes unplottable.** All six `FLOW_STEP_PICKS` survive (`brightness_0.4`, `brightness_2`,
  `noise_0.05`, `noise_0.4`, `wrist_yaw_0.2`, `wrist_yaw_2`), and all five `RESIDUAL_PICKS` survive
  (`brightness_0.4`, `noise_0.1`, `wrist_yaw_0.5`, `patch_worst_0.5`, `patch_random_0.5`). The existing
  `flow_steps` figure and every W2 figure read the untouched 53-dose `flow_steps/` tree and are unaffected.
* **≥ 4 points below the expected breakdown** in every family but `patch_random` (3). Flow S4 asserts the slope
  on the three smallest doses of each family, so 3 is the hard floor and only the control family sits on it —
  acceptable, since `patch_random` exists to be *compared against* `patch_worst`, not to carry a slope claim.
  Note it in T1's caption.
* **Full range retained.** Every family keeps its smallest and largest dose, so the log-log lever arm — the
  dominant term in an OLS slope's standard error — is unchanged. Only interior points go.
* **Clip guard intact.** `patch_worst` keeps 2.0 (unclipped; onset 5.9) and 20 (clipped, achieves ≈ 15);
  `patch_random` keeps 2.0 (onset 3.8) and 20. S8 has both sides in both families.

**What the thinning costs, stated plainly.** The OLS slope standard error scales as `σ / (√n · sd(log x))`. With
the x-range held fixed, dropping interior points costs `√(14/6) = 1.53×` on `wrist_yaw`'s slope SE and
`√(8/6) = 1.15×` on `brightness`'s — against a predicted slope of 2 and a ±0.3 acceptance band, affordable.
The real cost is **θ\* resolution**: the breakdown dose is now located to the nearest surviving dose, i.e.
±0.3 decade for brightness/noise and ±0.5 decade at the top of `wrist_yaw`/patch. **Mandatory: flow T1's θ\*
column reports the bracketing doses, not a point value.**

Two things the thinning does **not** touch, and this is why it is the right lever:

1. **S2 (`run_context_linearization`) runs the FULL 53-condition grid** at 2 s/condition. So context F1, A1, A2,
   A3 and `r₁%` keep full dose density for free. `r₁%` is a *crossing*, read by log-log interpolation between
   bracketing doses, and it is unaffected in every way.
2. **`E^cc` and the row-1 total remain available at all 53 doses** from disk (table A rows 2, 19). So flow F2's
   `cc` series and its total curve are drawn at full density, and only the measured `zz`/`zc` split is at 6
   points. That asymmetry is visible in the figure and honest.

### B.5 The provenance guardrail

Every partially-computed run must be impossible to compare silently against a full-grid number.

**Keys**, written in three places:

* `flow_residuals/run.json` (via `start_run`, so a resume with different ones is refused):
  `n`, `batch`, `checkpoint`, `frame`, `noise_seed`, `noise_draws`, `source`, `source_sha1` (of
  `flow_steps/clean.npz`), `context`, `context_sha1`, `checks` (the resolved enabled set, sorted, comma-joined),
  `grid` (`"thinned_v1"`), `grid_sha1` (sha1 of the sorted condition-id list), `footprint_draws`,
  `kind: "a_posteriori"`.
* `flow_residuals/conditions.json`, keyed by condition id — mirroring `run_flow_steps`'s existing
  `conditions.json` — each entry carrying `checks`, `grid`, `grid_sha1`, `n`, `audit: true|false`,
  `footprints: true|false`. A condition run under a different flag set is a *different row*, not an update.
* every row of `data/figures/<…>/flow_residuals.json`: `checks`, `grid`, `grid_sha1`, `n`, plus the flow spec's
  per-term `source: "measured" | "surrogate"`.

**The collector refuses rather than merges.** `collect_flow_residuals` groups rows by
`(checks, grid_sha1, n, noise_seed)` and, if more than one group is present under one `--results`,
`raise SystemExit` naming the offending condition ids and the first differing key. This is exactly the pattern
`collect_flow_steps` already uses for `directions_sha1` (`raise SystemExit(f"{...} used another {directions}; delete them from {run} and rerun")`) — reuse the wording so the failure reads like the repo.

`make_summary` and `make_tables` apply the same rule across frames: **refuse to pool frames whose `grid_sha1`
differs.** Without this, a re-run of one frame at `--grid full` would silently contribute more points to a
cross-frame median than the other four.

### B.6 Final stage list and hours

| # | stage | script | scope | per cond | **per frame** |
|---|---|---|---|---|---|
| S1 | `run_state_gain` | `scripts/run_state_gain.py` | clean-side, per frame | — | **1.5 min** |
| S2 | `run_context_linearization` | `scripts/run_context_linearization.py` | **all 53** conditions | 2 s | **2 min** |
| S3 | `run_flow_residuals` (fused) | `scripts/run_flow_residuals.py` | 24 non-audit cond | 155 s | 62.0 min |
| S3 | …audit conditions (`zero` + 5 picks) | same | 6 cond | 206 s | 20.6 min |
| S3 | …model load + `clean.npz` | same | — | — | 1.5 min |
| | | | | **all new work** | **1.50 h/frame** |

| | hours |
|---|---|
| five frames × 1.40 h (S3) | 7.00 |
| S1 + S2, five frames | 0.28 |
| footprints: 5 picks × primary frame at `n_f = 128`, + 1 at `n_f = 512` for S8 | 0.15 |
| **TOTAL NEW GPU** | **7.43 h** ✓ |

**Meets the 7.5 h target at the full 512 draws, with the full 53-dose grid preserved for every quantity that can
be had free, and `results/flow_steps/` untouched.**

**Stage list WITH the batching win** (§E). Batching accelerates the 10 jvp-derived fwd-eq of the 12, not the 2
forwards:

| batching speedup | thinned grid | **full 53-dose grid** |
|---|---|---|
| 1.0× (no win) | **7.43 h** ✓ | 12.60 h ✗ |
| 1.5× | 5.66 h | 9.23 h ✗ |
| 1.75× | 5.09 h | 8.26 h ✗ |
| **2.0×** | 4.66 h | **7.54 h** ✓ (within 0.04 h of target) |
| 2.5× | 4.06 h | 6.53 h ✓ |

**Decision rule, to be executed the evening of the night:** run the benchmark; if it returns **≥ 2.0× bitwise**,
launch with `--grid full` and keep all 53 doses (7.5 h, no thinning, nothing traded at all). Otherwise launch
`--grid thinned` (7.4 h). Either way the night fits. The benchmark is therefore not a rescue — it is a chance to
*buy the dose grid back*, which is the more valuable outcome and the reason to run it.

### B.7 Night split

**One night, ≈ 7.4 h.** Order chosen so that value per elapsed hour is monotone decreasing:

```
 0:00  run_context_linearization --all, five frames          9 min   context F1 real; T1 8/10 cols real
 0:09  run_state_gain, five frames                            8 min   measured g_k; "unit" leaves every W2 caption
 0:17  run_flow_residuals  object_t5_step40                   1.5 h   ALL main-body figures real on the primary frame
       (RESIDUAL_ZERO and the 5 picks FIRST) + footprints
 1:47  run_flow_residuals  object_t2_step25                   1.4 h   the kappa calibration frame -> Table 3
 3:11  run_flow_residuals  object_t5_pregrasp                 1.4 h
 4:35  run_flow_residuals  spatial_t0_step20                  1.4 h
 5:59  run_flow_residuals  spatial_t2_pregrasp                1.4 h
 7:25  done
```

Rationale: S2 is nine minutes and turns a **main-paper figure** (context F1) from surrogate to real — nothing
else has that ratio. S1 is eight minutes and removes `gain.mode = "unit"` from every W2 caption's provenance.
Then the primary frame, because **every single-frame main-body display in all three specs is on
`object_t5_step40`**. Within it, `RESIDUAL_ZERO` and the 5 picks first, so checks S5, S6, S9 and S2 fire on real
data within 20 minutes: a mis-plumbed tangent costs 20 minutes, not a night. Frames 2–5 buy only the cross-frame
median [range] in Table 1, T1 and A3; the stage is resumable per condition, so a short night still advances
every figure.

**If it must be cut short:** everything after 1:47 is cross-frame generality. The paper's argument is complete
at 1:47.

### B.8 `reproduce_frames.sh` after the change

Three blocks instead of two, because `fit_slack` is cross-frame and cannot live in a per-frame loop.

```bash
for F in $FRAMES; do                                   # cheap loop, unchanged except the two new lines
  R=results/$MODEL/$F ; A="--checkpoint $CKPT --frame $F"
  m run_patch_jacobian --out $R/patches $A
  m run_clouds  --out $R/dose   --set dose     --draws 1024 --directions $R/patches/directions.npz $A
  m run_clouds  --out $R/fields --set showcase --draws 256  --directions $R/patches/directions.npz $A
  m run_fields      --out $R/fields $A
  m run_calibration --out $R/calibration $A
  m run_state_gain  --out $R/state_gain --flow-steps $R/flow_steps $A                    # NEW  ~1.5 min
  m run_context_linearization --out $R/context_linear --flow-steps $R/flow_steps --all \
        --directions $R/patches/directions.npz $A                                        # NEW  ~2 min
done
for F in $FRAMES; do                                   # expensive loop
  R=results/$MODEL/$F ; A="--checkpoint $CKPT --frame $F"
  m run_flow_steps --out $R/flow_steps --all --directions $R/patches/directions.npz $A  # UNCHANGED, resumes no-op
  m run_flow_residuals --out $R/flow_residuals --source $R/flow_steps \
        --context $R/context_linear --all --directions $R/patches/directions.npz $A      # NEW  ~1.4 h
  m collect_figure_data --results $R --out data/figures/$MODEL/$F
done
m fit_slack --data data/figures/$MODEL --frame object_t2_step25 --quantile 0.9           # NEW  seconds
for F in $FRAMES; do                                   # re-collect with the fitted kappa, then draw
  m collect_figure_data --results results/$MODEL/$F --out data/figures/$MODEL/$F
  m make_figures --data data/figures/$MODEL/$F --out figures/$MODEL/$F
done
m make_summary --data data/figures/$MODEL --out figures/$MODEL/summary                    # NEW in this script
m make_tables  --data data/figures/$MODEL --out figures/$MODEL/tables                     # NEW
```

`run_flow_steps` stays in the loop and is a **no-op on every existing frame** — the visible proof that the
firewall held. The README stage table gains three rows and **no existing row's timing changes**.

---

## C. Final `results/<model>/<frame>/` layout, and the rewrite-vs-preserve verdict

### Verdict: **the flow team wins on the rerun; the W2 team wins on the firewall principle; neither wins on the directory split.**

The W2 team is right that the a-priori path must be *provably* independent of the perturbed arrays. It is wrong
that this requires moving bytes. The decisive observation neither spec makes: **`flow_steps/<id>.npz` already
mixes a-priori and a-posteriori arrays inside one file** (`delta_hat_1` is a-priori, `z_prime` is not), and
`clean.npz` is a-priori while `conditions.json` is a-posteriori (`dc_fro` needs `c'` — the context spec's §3.1
qualification 2 gets this exactly right). A directory split therefore *cannot* be clean without rewriting 10 GB,
and rewriting 10 GB buys a property a 20-line collector already has.

**The firewall belongs at the collector, not the filesystem.** `collect_apriori` reads a declared, disjoint set
of paths; `tests/test_firewall.py` patches `numpy.load` and asserts no other path was opened. That test is in the
W2 spec already (its step 3) and works verbatim against the layout below. Keep the test, delete the migration.

```
results/<model>/<frame>/
  patches/  dose/  fields/  calibration/          UNCHANGED
  flow_steps/                                     UNCHANGED, BYTE FOR BYTE
    run.json          {n, batch, checkpoint, frame}   <- no new keys, ever
    clean.npz         z [N+1,n,50,32], v [N,n,50,32]  (a-priori)
    conditions.json   du_norm, du_rel, dc_fro, dc_fro_rel, dc_op, directions_sha1  (a-posteriori)
    <id>.npz          z_prime, v_prime, delta_hat_1..3  [.,n,50,7]     (all 53 doses, 512 draws)
  state_gain/                                     NEW · S1 · a-priori
    run.json, gain.npz    g_iso [N], g_delta [N], probes, seed
  context_linear/                                 NEW · S2 · all 53 doses
    run.json, validation.json
    prior/<id>.npz    dc_hat_fro, dc_hat_layer [18,2], dc_hat_layer_op, dc_hat_token [561],
                      du_norm, du_rel, du_clip_ratio          (a-priori given disclosed Delta o)
    post/<id>.npz     dc_*, ec_* profiles, dot, cos, gain, r2, gamma, sigma   (a-posteriori)
  flow_residuals/                                 NEW · S3 · the fused stage · thinned grid
    run.json          + checks, grid, grid_sha1, source_sha1, context_sha1  (B.5)
    conditions.json   per-id provenance                                      (B.5)
    validation.json   S1..S9 of section G
    prior/<id>.npz    pi_g_hat [10,512,70], pi_delta_hat_prior [11,512,70]   (a-priori)
    post/<id>.npz     e_zz, j_delta, j_dc [10,512,70]; E_zz [11,512,70];
                      E_cc_meas, E_zc_meas [11,512,70]   (audit ids only)
                      p_zz, p_cc, p_zc [10,128,70]       (footprint ids only)
```

Everything is **additive**. Not one existing byte moves. `results/` grows 15 GB → 16.5 GB.

One honesty item for `flow_residuals/prior/`'s module docstring, which neither spec states: `pi_g_hat` and
`pi_delta_hat_prior` are a-priori *quantities* produced by a process that also holds `c'`. The firewall is a
statement about what the **certificate collector reads**, not about which process computed the bytes. Write that
sentence down rather than let the `prior/` directory name imply more than it earns.

**`scripts/split_flow_steps.py`: rejected outright.** See §H.2.

---

## D. Storage arithmetic

### The specs' claims, checked

**Context spec, ≈ 2.0 GB — correct.** `pi_g_hat`/`pi_g_err`/`pi_e_cc` at `[10,512,70]` f32 = 1.434 MB each,
`pi_delta_hat_prior`/`pi_delta_hat_err` at `[11,512,70]` = 1.577 MB each ⇒ 7.46 MB/condition × 265 = **1.98 GB**.
Right to three figures.

**Flow spec, ≈ 18 GB — right total, two wrong components.** `e_*`/`j_*` at `[10,512,50,7]` = 7.168 MB; `E_*` at
`[11,512,50,7]` = 7.885 MB ⇒ `3×7.168 + 3×7.885 + 2×7.168 = 59.5 MB`, not "8 arrays × 57 MB". Footprints at
`[10,128,50,7]` are **1.79 MB each, 5.4 MB for three** — the spec says "≈ 11 MB", a 2× overstatement. Net
64.9 MB × 270 = **17.5 GB**. The errors partially cancel; 18 GB is close enough to act on.

**Disk is not the constraint:** 2.0 TB free, `results/` currently 15 GB. 20 GB would have fit. The reduction
below is justified on cleanliness and backup cost, not on running out of space — say so rather than manufacture
an urgency.

### Required reduction: **Π-project at the GPU boundary**

The flow spec's §3.3 defends storing 350 coordinates with "Π-selection deferred to analysis time exactly as
`perturbed_run` does". False analogy: I checked every consumer, and `collect_figure_data.py` reads **every**
stored array through `transport.executed(...)`, while `flow_residuals.json` stores nothing but rms scalars. The
existing `flow_steps/` stores 5× more than anything reads — but that is sunk. The context spec already
Π-projects before storage (§2.3); adopt its convention in the fused stage.

Per condition, `[·, 512, 70]` f32, after the eliminations of §B.2 (`e_cc`, `e_zc`, `E_cc`, `E_zc` are all derived
on the CPU and never written):

| array | shape | MB |
|---|---|---|
| `e_zz`, `j_delta`, `j_dc` | `[10,512,70]` | 3 × 1.434 = 4.30 |
| `E_zz` | `[11,512,70]` | 1.577 |
| `pi_g_hat` | `[10,512,70]` | 1.434 |
| `pi_delta_hat_prior` | `[11,512,70]` | 1.577 |
| | **per condition** | **8.89 MB** |
| `E_cc_meas`, `E_zc_meas` (audit only, 6 cond/frame) | `[11,512,70]` | +3.15 |
| `p_zz/cc/zc` (footprints, 5 cond total) | `[10,128,70]` | +1.07 |

30 cond × 5 frames × 8.89 MB + 30 audit × 3.15 MB + 5 × 1.07 MB = **1.44 GB**, plus `context_linear/` at
~10 KB × 265 ≈ 3 MB and `state_gain/` at a few KB.

| | proposed | **reconciled** |
|---|---|---|
| new storage | 19.5 GB | **1.45 GB** (3.2 GB at `--grid full`) |
| `results/` total | 34.5 GB | **16.5 GB** |

A **13× reduction**, and not one figure loses a point. The new tree is now smaller than one frame's
`flow_steps/`, so it can be copied, checksummed and backed up like the rest.

The `--save-tangent` escape hatch for the full 20.7 MB `Δĉ`/`e_c` tensors is good (it mirrors
`run_patch_jacobian --save-jacobian`). Keep it, default off.

---

## E. The batching benchmark

**Now load-bearing, and its prize has changed:** it is no longer a rescue from a 2-night run, it is the chance to
**buy back the full 53-dose grid**. At ≥ 2.0× bitwise the untinned grid fits in 7.54 h and nothing is traded at
all. Run it.

All five jvps of §B.2 share the primal `(z_k, c)` and differ only in the tangent. Batch 16 is far below saturation
for the action expert with a cached prefix on a 32 GB 5090; the prefix at batch 80 costs 5 × 331 MB = 1.7 GB,
doubled by forward mode to ≈ 3.4 GB.

```python
# scratch, ~15 lines, run once the evening of the night; do not commit as a stage
B, K = 16, 4
policy = load_policy(CKPT); exact_numerics()
o = policy.observe(scene.batch(scene.render())); c = frame_context(policy, o, B)
z = torch.as_tensor(np.load(R / "flow_steps/clean.npz")["z"][K, :B], device=policy.device)
dzs = [0.01 * policy.noise(B, s) for s in range(5)]          # 5 state tangents, same primal

def timed(f, reps=5):
    for _ in range(2): f()                                    # warm-up
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(reps): f()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / reps

with sdpa_kernel(SDPBackend.MATH):
    ref     = policy.velocity_jvp(c, z, dzs[0], K)[1]
    serial  = timed(lambda: [policy.velocity_jvp(c, z, dz, K)[1] for dz in dzs])
    c5      = frame_context(policy, o, 5 * B)
    z5, d5  = z.repeat(5, 1, 1), torch.cat(dzs)
    stacked = timed(lambda: policy.velocity_jvp(c5, z5, d5, K)[1])
    bitwise = torch.equal(policy.velocity_jvp(c5, z5, d5, K)[1][:B], ref)
print(f"{serial/stacked:.2f}x  bitwise={bitwise}  peak={torch.cuda.max_memory_allocated()/2**30:.1f} GiB")
```

**Acceptance criteria, in priority order:**

1. **`bitwise == True` is mandatory, not a nicety.** If stacking changes one bit, the batch dimension has entered
   a reduction order, which breaks both the README's bit-for-bit guarantee *and* check S9 (the recomputed
   `Π z'_k` must equal the stored `z_prime` bitwise — the one argument that licenses a separate stage over a
   fused rerun). **Not bitwise ⇒ do not batch.** Neither spec states this and it is the criterion that matters.
2. **≥ 2.0× ⇒ launch `--grid full`** (7.54 h, all 53 doses, nothing thinned).
   **< 2.0× ⇒ launch `--grid thinned`** (7.43 h). Either way the night fits; do not let the benchmark block it.
3. Peak ≤ 20 GiB, leaving headroom for the two batch-16 contexts and the CPU transfers.

Do **not** extend the benchmark to the two context-tangent jvps in the first pass — those need the context
*tangent* replicated as well as the primal, and the complexity is not worth it until criterion 1 is known to
hold. If the state-tangent result is bitwise and ≥ 2×, a second five-minute run can test them.

---

## F. Code-standards review

Against the repo's actual conventions: one module per figure; module docstrings stating the identity implemented;
short numpy functions on the CPU side and `torch.func` on the GPU side; ruff line-length 120 with
`["E","F","W","I","B","UP"]` (`E501`, `E741` ignored); no classes unless needed; scripts record parameters in
`run.json` and refuse to resume with different ones; resumable runs; README kept in sync.

### F.1 Collisions between the specs (the ones no single reviewer could see)

| collision | ruling |
|---|---|
| **`plotting/context_linearization.py` proposed by W2 (F7) *and* context (F1)** — same filename; W2's F7 is literally panel (b) of context's F1 | **Delete W2's F7.** W2's appendix cites context F1. −1 module, −1 figure. |
| **`frame_analysis/context_jvp.py` (W2 §4.6) vs `frame_analysis/context_linearization.py` (context §4.2)** — same `context_tangent(policy, o, tangent)` | **Delete W2's.** Context's is source-verified, handles the achieved-Δo decision and the clip guard. |
| **`local_slope` in `flow_deviation.py` (flow §4.1) vs `scaling.py` (context §4.4)** — different signatures, and each spec's §8 demands the other adopt theirs | **Neither.** New `robustness_bound/scaling.py` (§F.2). |
| **`style.pending(ax, what)` (context §4.7) vs `style.pending(ax, text=…)` (flow §4.6)** | One signature: `pending(ax, text)`. |
| **Two placeholder mechanisms:** context's `"placeholder": {field: {stands_in, why}}` + `style.series` + `style.stamp`, vs flow's per-term `"source": "measured"\|"surrogate"` + `style.PROVISIONAL` | **Adopt the flow spec's `source` field everywhere.** One key instead of a nested block, and the figure rule is one line. Delete `style.series`, `style.stamp`, the `placeholder` block. |
| **Three homes for LaTeX tables:** `scripts/make_tables.py` (W2), `plotting/context_table.py` (context), `plotting/residual_dominance.py::table` (flow) | **One home: `scripts/make_tables.py`.** `plotting/` stays figures-only, per the README's "one module per paper figure". |
| **`e^cc_k` ownership** | Flow §8 claims it; context §7 S10 keeps a cross-check. Flow owns it; context A4 plots it citing `flow_residuals.json` and re-measures nothing. |
| **Two a-posteriori GPU stages walking the same trajectory** | **Fused** (§B.1). `frame_analysis/context_forcing.py` is deleted; its four functions move into `flow_residuals.py`. |

### F.2 Module-by-module judgement

**`robustness_bound/slack.py` (new, W2 §4.1) — ACCEPT with two fixes.** Right package, docstring states the
identity and names the unproved hypotheses, short numpy functions, no classes. Fixes:
* **`kappa` as a bare float will not let the real theorem drop in.** Any real slack theorem needs more than
  `(D, F, g, κ)` — a Lipschitz constant for `∂v/∂z`, an operator-norm bound, likely the dose itself. Change to
  `f(first_order, forcing, gain, **params)` with a `slack_params` **dict** in every stored row. Five lines;
  without it the seam is decorative. (§H.1)
* **Drop `forcing_from_first_order`.** `(D_{k+1} − g_k D_k)_+` dies the week S3 lands (table A row 7 makes `F_k`
  measured). A public API function for a one-week stand-in is over-engineering; inline the two-line clamp in the
  collector and delete it with `forcing.mode = "estimated"`.
* `KAPPA = 6.216` as a module constant **and** `data/slack_calibration.json` as a file is two sources of truth.
  The constant is a documented fallback; the collector reads the file and stamps `kappa_source` on every row. A
  row with `slack_model` and no `kappa_source` is a bug.

**`robustness_bound/scaling.py` (new, mine) — the fix for the `local_slope` collision.** Four short numpy
functions: `log_log_slope`, `local_slope`, `threshold_crossing`, `breakdown`. Log-log power-law fitting is not
flow-deviation algebra (that module's docstring is "How a context change propagates through the N Euler steps")
and not `frame_analysis/` (GPU measurements at one frame). Both teams import the one implementation, so `θ*` is
defined identically for all four channels — exactly what flow §8 item 2 asks for. One README line.

**`robustness_bound/flow_deviation.py` growth — ACCEPT, trimmed.** Gains `residual_split`, `split_statistics`,
W2's `first_order_magnitude`; `local_slope`/`breakdown` go to `scaling.py`. 81 → ~110 lines, all the same
`[k, draw, …]` algebra, all CPU numpy reference. Proportionate.

**`bound` → `posterior_bound` rename — ACCEPT.** Four call sites (`collect_figure_data.py:103`,
`tests/migration/test_bound_numbers.py`, the README notation table's `bound` cell, the docstring). The ambiguity
it removes is real once `slack.apriori_bound` exists. Land it in the same commit; no alias.

**`robustness_bound/region.py` edits (W2 §4.3) — ACCEPT with the same `**params` fix.** `MASS_BOUNDS` with one
entry plus a pass-through `mass_bound` is thin, but it is a declared seam and mirrors `slack.MODELS`, so one
pattern twice beats two patterns. Same defect: a real probabilistic theorem needs more than `(r_clean, R, B)`.
`mass_bound(…, model=MASS_MODEL, **params)`; `mass_model` + `mass_params` on the **row**.
`regions(calib, coverages, alpha)` is a 3-line loop and earns its place as the home of the held-out `P(A)`.

**`robustness_bound/transport.py` edits (`w2_trajectory`, `split_half_floor`) — ACCEPT.** Two short numpy
functions in exactly the right module. 2 900 `linear_sum_assignment` calls at 512×512 in 1–2 min is plausible.

**`frame_analysis/state_gain.py` (new) — ACCEPT.** Clean-side, per-frame, 1.5 min. Correctly *not* fused into the
per-condition loop: `ĝ_k` does not depend on the condition, and folding a per-frame quantity into a per-condition
stage would be worse code for no saving. Its docstring's honesty ("an RMS gain under-estimates `‖J^z_k‖_op`, so
it calibrates, not certifies") is the standard the rest should meet.

**`frame_analysis/context_linearization.py` (new, context §4.2) — ACCEPT.** Reuses
`patch_jacobian.camera_images` so the slot plumbing has one implementation; the achieved-Δo decision is right and
well argued; the central-difference fallback is the same protocol `run_patch_jacobian.validate` already uses.
Absorbs W2's `context_jvp.py`. Runs the **full 53-dose grid** at 2 s/condition.

**`frame_analysis/flow_residuals.py` (new, fused) — ACCEPT, enlarged.** Absorbs
`frame_analysis/context_forcing.py` entirely. Mirrors `perturbed_run` line for line (same `chunks`/batch
assertion, `sdpa_kernel(SDPBackend.MATH)`, `{key: np.ndarray}` return) — but Π-projects before the CPU transfer
(§D), which `perturbed_run` does not, and the docstring must say why the two differ. ~110 lines rather than the
spec's 70, driven mostly by the flag DAG. This is the largest new module in the plan and it is the right one to
be largest. `propagate(policy, c, z, x, k0, k1)` stays and is shared.

**`frame_analysis/conditions.py` growth — ACCEPT with one naming fix and one addition.** `RESIDUAL_ZERO` =
`brightness_0` with `o' == o` bitwise is genuinely good (it makes S5 structural, not hopeful). Add
`FLOW_RESIDUAL_LEVELS` (§B.4) and `FLOW_RESIDUALS`; leave `FLOW_STEP_LEVELS` and `PATCH_NORMS` untouched. **Fix:**
`RESIDUAL_PICKS` is a dict of **strings** while the existing `FLOW_STEP_PICKS` is a dict of **lists** — a
plotting module iterating `PICKS.items()` will silently iterate characters. Make it a dict of lists, or rename it
`RESIDUAL_PICK`.

**`plotting/style.py` growth — CUT HARD.** `style.py` is 33 lines of pure house style: palette, `use_style`,
`save`. Adding a placeholder-provenance state machine (`series`, `stamp`, a nested `{stands_in, why}` contract
that 15 modules must honour) is a category error — that is data provenance, not style — and the mechanism exists
to solve a problem that lasts one night.
* **Keep** `appendix(out)` (3 lines, permanent; `figures/<…>/appendix/` is a real new destination).
* **Keep** `pending(ax, text)` (4 lines, one signature, permanent — a figure module running before its data
  exists is a real state here).
* **Keep** `PROVISIONAL = " (surrogate)"`. The flow spec's reasoning — text not alpha, because fading would push
  `wrist_yaw`'s aqua below its already-flagged 2.74:1 contrast — is correct and survives greyscale.
* **Cut** `stamp(fig, placeholder)`, `series(row, field, placeholder)`, and the json `placeholder` block. The
  three-line `fig.text(...)` provisional stamp stays, written literally in each module.

### F.3 Scripts

| script | verdict |
|---|---|
| `scripts/run_state_gain.py` | ACCEPT |
| `scripts/run_context_linearization.py` | ACCEPT — **drop `--phase`** (the forcing phase is fused away) and **drop `--n`** (§F.4). Full 53-dose grid. |
| `scripts/run_flow_residuals.py` | ACCEPT, now the fused stage with the flag DAG of §B.3. `--source` opens `flow_steps/` read-only and must refuse if `--out` resolves inside `--source`. |
| `scripts/fit_slack.py` | ACCEPT |
| `scripts/make_tables.py` | ACCEPT — the single home for every `.tex` |
| `scripts/collect_apriori.py`, `collect_aposteriori.py`, `collect_region.py` | **REJECT as scripts, ACCEPT as functions.** Both a-posteriori specs add their collectors *inside* `collect_figure_data.py`; three standalone scripts alongside would leave five collectors in one file and three in their own, with three `main()`s, three argparse blocks and three README rows. The firewall test patches `numpy.load` and calls the entry point — it works identically on `collect_figure_data.collect_apriori(...)`. **−3 scripts.** `collect_figure_data.py` goes 140 → ~300 lines, which is fine. |
| `scripts/split_flow_steps.py` | **REJECT.** §H.2 |
| `scripts/run_success.py` | Design-only this session. Correctly scoped out, 6.7 h on a later night. |

### F.4 Convention breaks to fix

1. **`--n` cannot be a runtime lever.** Both a-posteriori specs advertise `--n 256` as "the lever if the window is
   contended". `start_run` records `n` and `raise SystemExit` on mismatch, so it cannot be applied to a resumed
   run without a new `--out`, which splits the tree and breaks the draw-for-draw pairing the design rests on.
   **Hardcode `n = 512`, delete the flag.** The lever is the dose grid (§B.4), which is resumable and
   provenance-stamped. This also deletes the caveat in context §8 item 2.
2. **`--phase` disappears** with the fusion; the cross-stage dependency is recorded as `source_sha1` /
   `context_sha1` in `flow_residuals/run.json`, the pattern `run_flow_steps` already uses for `directions_sha1`.
3. **`tests/gpu/`** — both a-posteriori specs propose a directory that does not exist. GPU tests live at top
   level with markers. §G.
4. **Ruff**: nothing proposed obviously exceeds 120; `E501` is ignored anyway. `B` is clean. `quadratic(…)` with
   two unused args is a smell but not a lint failure and is acceptable in a dispatch table.

### F.5 Final module count

| | proposed across the three specs | killed | **final** |
|---|---|---|---|
| `src/**` non-plotting | 8 | 3 (`context_jvp`, `context_forcing`, `frame_analysis/scaling`) | **5** |
| `scripts/` | 10 (+1 design-only) | 4 (`split_flow_steps`, 3 collectors) | **5** (+1 design-only) |
| `plotting/` | 18 | 3 (`context_linearization` dup, `context_table`, `flow_residual_checks`) | **15** |
| | **36** | **10** | **25** |

New src: `robustness_bound/slack.py`, `robustness_bound/scaling.py`, `frame_analysis/state_gain.py`,
`frame_analysis/context_linearization.py`, `frame_analysis/flow_residuals.py`.
New scripts: `run_state_gain.py`, `run_context_linearization.py`, `run_flow_residuals.py`, `fit_slack.py`,
`make_tables.py`.
New plotting: `bound_dose`, `bound_ratio`, `region_mass`, `region_size`, `bound_steps`, `slack_calibration`,
`context_linearization`, `context_forcing`, `context_layers`, `context_tokens`, `context_forcing_steps`,
`flow_residual_steps`, `flow_residual_scaling`, `flow_residual_rows`, `residual_dominance`.
Edited: `flow_deviation.py`, `region.py`, `transport.py`, `context.py`, `conditions.py`, `style.py`,
`collect_figure_data.py`, `make_figures.py`, `make_summary.py`, `summary_frames.py`, `reproduce_frames.sh`,
`reproduce.sh`, `README.md`.

**Is 25 proportionate to a 2 239-line, ~38-module core? At the very edge, and only after the cuts.** 36 would not
have been. 15 new plotting modules against 13 existing is +115 % for a paper whose main body holds six figures —
justified only because `plotting/` is by design one thin module per figure and each is 50–90 lines. The five new
src modules and five new scripts are clearly proportionate; the plotting growth is the part to watch.

### F.6 The over-budget nobody could see alone

Summing the three specs' main-body claims: `camera_inputs` (merged), `dose_response_observation`, `flow_steps`
(trimmed), W2 F1 `bound_dose`, W2 F2 `summary_bound_ratio`, W2 F3 `region_mass`, context F1
`context_linearization`, context F2 `context_forcing`, flow F1 `flow_residual_steps`, flow F2
`flow_residual_scaling` = **10 main-body figures**, plus Table 1, Table 2, context T1, flow T1 = **4 tables**. The
W2 spec's own §6 states the budget as **6 figures + 2 tables**. The three specs collectively over-budget the main
body by **67 %**.

Reviewers 1 and 2's call, not mine, but no individual spec could see it. My recommendation, on the principle "one
main-body figure per scientific claim":

* **Main (6):** `camera_inputs` (merged), `dose_response_observation`, `bound_dose`, `region_mass`,
  `flow_residual_scaling`, `context_linearization`.
* **Main (2 tables):** Table 1 `bound_quality`, flow T1 `residual_dominance`.
* **To appendix:** `summary_bound_ratio` (its two numbers go into Table 1), `flow_steps` (its story is now split
  between `bound_dose` and `flow_residual_scaling`), `context_forcing` (its panel-(b) result becomes one column
  of T1), `flow_residual_steps` (row 2's amplification is an appendix question), Table 2, context T1, Table 3.

No GPU changes either way — pure placement — so it does not gate the night.

---

## G. Test plan

**The rule.** A check that compares two *implementations*, or asserts an algebraic identity on synthetic data, is
a **pytest test**. A check that validates one GPU run against another run's *stored bytes*, or guards a run's
assumptions at start-up, is a **run-time assertion** writing `validation.json`. That is the repo's existing line:
`run_patch_jacobian` writes `validation.json`; `tests/test_patch_jacobian.py` holds the CPU algebra.

Of the ~27 proposed checks (W2's 8, context's S1–S10, flow's S1–S9), **11 are pytest tests and 16 are run-time.**

### pytest tests — new files (6)

| file | checks | marks |
|---|---|---|
| `tests/test_slack.py` | W2-2 (Δc = 0 ⇒ `S ≡ 0`, `B ≡ 0` for **every** entry of `MODELS`), W2-5 (`S_k` non-decreasing in κ and each `F_k`; `B_k ≥ B̂_k`; `B_k ≥ S_k`) | none |
| `tests/test_scaling.py` | context-4.9 (`log_log_slope` on `y = 3x²` recovers 2 exactly; `threshold_crossing` on a monotone toy), flow-4.7 (`local_slope` on exact power laws; `breakdown` on a synthetic knee) | none |
| `tests/test_flow_residuals.py` | flow-S1 (the three-way split reconstructs `one_step_residual` on a synthetic quadratic map), flow-S7 (`propagate` vs dense `jacobian_products` on a 4-dim toy, 1e-12), context-4.9 (`second_order_forcing` against `first_order_trajectory` on an explicit split of a random tangent) | none; **plus** one `@pytest.mark.gpu` case (n = 16, one condition, S1/S2/S5/S6) in the **same file**, following `test_patch_jacobian.py` |
| `tests/test_context_tangent.py` | context-S4 (forward mode vs Richardson central difference through the **VLM prefix**), context-S6 (homogeneity `‖Δĉ(2Δo) − 2Δĉ(Δo)‖ < 1e-6`) | `gpu, sim, slow` |
| `tests/test_firewall.py` | W2-4: copy a frame's `results/` to tmp, `shutil.rmtree` every `post/` tree and `flow_steps/<id>.npz`, run `collect_figure_data.collect_apriori`, assert `apriori.json` is written with the full condition list and finite `B`, and assert by `unittest.mock.patch("numpy.load")` that no opened path matched `**/post/**` or `flow_steps/*.npz`. **Plus** verify `results/flow_steps.sha256` (§H.2). | none |
| `tests/test_style.py` | W2-8: every family series in every new plotting module passes `FAMILY_MARKER` **and** `FAMILY_LABEL` to its legend entry, by inspecting the returned `Line2D` handles — so `wrist_yaw` is never colour-only | none |

**Name note:** `tests/test_context_tangent.py`, *not* `test_context_linearization.py` or `tests/gpu/…`, because
`tests/test_context_jvp.py` already exists and already validates the **velocity** context JVP by Richardson
extrapolation. The new file validates the **VLM prefix** JVP. Say the difference in the docstring's first line or
the next reader will assume one supersedes the other.

**There is no `tests/gpu/` directory.** `conftest.py::pytest_collection_modifyitems` keys off markers, not paths.

### pytest tests — extend existing files (4)

* `tests/test_transport.py` ← W2-1 (`w2 ≤ paired_rms` as a numpy property on random clouds, endpoint and per
  step), `split_half_floor`.
* `tests/test_region.py` ← W2-3 (calibration on held-out draws inside the binomial 99.7 % interval),
  `mass_bound` dispatch round-trip and `mass_params` provenance.
* `tests/test_context_norms.py` ← `linearization_norms`: `γ² + σ² = (‖e_c‖/‖Δc‖)²` exactly, and
  `e_c = 0 ⇒ cos = 1, γ = σ = 0`.
* `tests/test_flow_deviation.py` ← `residual_split`, `split_statistics`, `first_order_magnitude`.

### Run-time assertions → `validation.json`, NOT pytest (16)

**Asserted, fail the run loudly** — these guard the night:

* **flow-S9** (recomputed `Π z'_k` equals stored `z_prime` **bitwise**) — first condition of each frame, before
  any other work. The single most important assertion in the plan: it is the only thing licensing a separate
  stage over a fused rerun, and it is what makes the batching decision of §E safe.
* **flow-S5, S6** (`RESIDUAL_ZERO` returns exactly `0.0`; `e^zz_0 = e^zc_0 = 0`) — first condition of each frame.
* **context-S9** (`pad[0].sum() == 2·256 + n_text`, `len(layers(c)) == 18`) — before any per-token reduction, so
  A2's token→grid mapping can never silently mis-map.
* **context-S7** (`dc_fro`, `dc_fro_rel`, `dc_op` recomputed vs `flow_steps/conditions.json`, rel < 1e-12) — also
  the proof that our `c'` is the one `run_flow_steps` used.
* **context-S1** (zero-perturbation JVP bitwise 0); **context-S3** (`φ_k` from stored `v_prime` vs a fresh
  evaluation, rel < 1e-6).
* **flow-S2, S3** on the 6 audit conditions per frame (`Π E^cc_meas` vs the stored `δ̂²−δ̂¹`, ≤ 1e-4;
  `Σ E^a_N` vs the row-1 accumulated residual, ≤ 1e-4). Recorded wherever free, asserted on the audit set.
* **context-S5** is now *tautological* — table A row 11 defines `δ̂^e` by that very subtraction. **Replace it**
  with the non-trivial version: `‖Π(g_hat + g_err) − Π j_dc‖ / ‖Π j_dc‖ < 1e-5`, which genuinely checks that the
  two context tangents decompose. Neither spec would have caught this, because it only becomes vacuous after the
  deduplication.

**Recorded, never asserted** — a failure here is a result, not a bug, and both specs get this right:

* **flow-S4** (slope 2 ± 0.25 at the three smallest doses) — S4 failing at large dose *is* the paper's finding.
* **flow-S8** (`n_f = 128` vs 512 within 5 %) — a design justification, recorded once on the primary frame.
* **context-S2** (per-family slope in [1.7, 2.3]; control slope in [0.9, 1.1]) — reported, not fitted around.
* **context-S8** (`du_clip_ratio`; clipped conditions excluded from fits, open markers in F1).
* **context-S10** (surrogate vs measured second-order channels; the ratio is *not* expected to be 1).
* **W2-7** (slack coverage). The reasoning — "asserting it would turn a calibrated envelope into a claimed
  certificate" — is exactly right and is the single best judgement call in the three specs. Keep verbatim.

**Deleted:** W2-6 (the bit-identical migration check), with `split_flow_steps.py`.

**Deleted as a figure:** flow A2 `flow_residual_checks`. An ICLR appendix figure whose content is "our code is
correct to 1e-5" is weak; the spec itself concedes all three panels are blank today; `validation.json` plus three
numbers in one appendix sentence carries it. −1 module.

---

## H. Seam review and migration safety

### H.1 Do the two seams actually let the real theorem drop in without touching figure code?

**As specified: no, both fail — for the same reason.** Both dispatch on a model *name* but hard-code the model's
*parameters* as one scalar (`kappa`) or as none at all.

* `slack.MODELS["gronwall"](first_order, forcing, gain, kappa)` — a real Grönwall theorem needs a Lipschitz
  constant for `∂v/∂z`, an operator-norm bound on `J^z_k`, and very likely `‖Δc‖`. It cannot be expressed as one
  `kappa`, so dropping it in changes the signature, which changes `apriori_bound`, which changes every caller.
* `region.MASS_BOUNDS["wasserstein_markov"](r_clean, R, B)` — a real probabilistic theorem will want the clean
  sample, a confidence level and a dose. Same failure.

**Fix (mandatory, ~10 lines total):** every model takes `**params`; the stored row carries `slack_model` +
`slack_params` (a dict) and `mass_model` + `mass_params`. Then a theorem with three constants drops in as one
`MODELS` entry and one `params` dict, and no figure module is edited.

**Is the stored provenance enough for a self-describing re-plot? As specified, no.** Both specs put
`slack_model`, `kappa` and `mass_model` in the **file header** only. Table 3 explicitly compares
`model ∈ {gronwall, quadratic} × q ∈ {0.75, 0.90, 0.95} × gain ∈ {unit, measured}` — six variants in one table,
which a header-level `slack_model` cannot describe. **Mandatory: `slack_model`, `slack_params`, `kappa_source`,
`gain_mode`, `forcing_mode` go on the ROW**, likewise `mass_model` and `mass_params` on every `region.json` row.
The header keeps the same keys as defaults. Cost: ~40 bytes per row. With that, the W2 spec's stated design goal
— "the real theorem drops in as one entry of `MODELS` with the same signature; every figure and every stored row
records `slack_model`, so captions stay true" — is achieved rather than asserted.

This is the same discipline as §B.5's `checks`/`grid_sha1` guardrail, applied to the theory seam instead of the
measurement grid. One convention, used twice.

### H.2 Migration risk: `scripts/split_flow_steps.py`

**Rejected. Do not write it.**

At stake: **10 GB across 5 frames and 265 conditions, ≈ 6.7 h of GPU, bit-reproducible, cited in the draft, not
in git, and the input to every number in §4 and §5.** What it buys: a directory rename.

It has no safe form that is also useful. If it copies (leaving `flow_steps/` intact) it costs +10 GB and creates
two trees that can drift — defeating the purpose. If it moves, a bug or a `--out` typo loses irreplaceable
results. And §C shows the split is not even achievable cleanly, because `<id>.npz` mixes a-priori `delta_hat_1`
with a-posteriori `z_prime` inside one file and `conditions.json` is a-posteriori throughout.

**Required safety, which I impose regardless** (2 minutes, and it protects 6.7 h against any future stage written
to the wrong `--out`):

1. Before the night:
   `sha256sum results/*/*/flow_steps/*.npz results/*/*/flow_steps/*.json > results/flow_steps.sha256`.
2. `tests/test_firewall.py` re-verifies that manifest and fails on drift. It runs on every `pytest tests/`.
3. `run_flow_residuals --source` opens `flow_steps/` read-only and **refuses if `--out` resolves inside
   `--source`** (one `Path.resolve()` comparison). Same for `run_context_linearization` and `run_state_gain`.
4. No new key is ever added to `flow_steps/run.json`.

### H.3 A third seam the specs did not notice

The context spec's two-phase design (`--phase context` then `--phase forcing` into the **same** `--out`) is safe
only because `phase` is deliberately kept out of `start_run`'s params — but `--n` **is** in them, so a
`--phase context` run recorded at `n = 512` makes the advertised `--phase forcing --n 256` lever a `SystemExit`.
The fusion of §B removes the problem entirely: `--phase` is gone, `--n` is gone, and the two stages have separate
`--out` trees with separate `run.json`s linked by `context_sha1`.

---

## I. Scores

Pass bar: 4.5/5 on accuracy, paper-worthiness, clarity, clean-code fit; 4.0 on efficiency.

### `spec_w2_prob.md`

| criterion | score | one line |
|---|---|---|
| accuracy | **4.5** | Every claim grounded in numbers recomputed from the existing 265 conditions during the design pass; the "residual grows with slope ≈ 1.16, not 2" finding is the strongest single result in the three specs. |
| paper-worthiness | **4.5** | §1.2's explicit may-claim / may-not-claim table is exactly the discipline ICLR needs for a placeholder theorem, and Table 3's leave-one-frame-out is the honest error bar. |
| clarity | **5.0** | The best-written of the three: every figure carries a today/after line, a caption and a reason for its placement. |
| efficiency | **1.5** ✗ | Budgets 10.7 h — 85 % of the entire new GPU envelope — for two outputs that cost **zero** marginal GPU in the other teams' stages. With Experiments I and II needing no new GPU at all, essentially the whole ask is waste. |
| clean-code fit | **3.5** ✗ | `slack.py` is well built, but rewriting `flow_steps/`, adding a key to a live `run.json` (which `start_run` forbids), `split_flow_steps.py`, and a `context_linearization` figure duplicating the sibling's break repo conventions or sibling scope. |

### `spec_aposteriori_context.md`

| criterion | score | one line |
|---|---|---|
| accuracy | **4.5** | Feasibility verified against the actual source (`Policy.context` is not `no_grad`, `Context.tensors` is a valid pytree, `executed_map` is the precedent); the achieved-Δo decision is exactly right and the γ/σ quadrature split is correct. |
| paper-worthiness | **4.5** | `r₁%` is a quotable number a threat model can be stated against, and §5.0's flow-side stand-in is an honest, clearly-labelled way to typeset §5.3 before the night. |
| clarity | **4.5** | Very good; docked only because the placeholder mechanism is specified in three places (§2, §4.7, §5.0) and in two forms. |
| efficiency | **3.0** ✗ | Two of its four per-step jvps are provably free — call 2 from `Π δ̂¹` already on disk, call 4 from the sibling's `j_dc`, which the sibling **explicitly offered** in their §8 item 2 and this spec did not take. That is 50 % of a 7.1 h phase, and it also budgets a third forward (`v(z_k\|c')`) that the accumulation swap of §B.2 removes. |
| clean-code fit | **4.0** ✗ | Good module placement and docstrings, but `plotting/context_table.py` puts a `.tex` writer in the figures package, `tests/gpu/` is a directory that does not exist, `style.stamp`/`series` put provenance logic in `style.py`, and the `--n` lever is forbidden by `start_run`. |

### `spec_aposteriori_flow.md`

| criterion | score | one line |
|---|---|---|
| accuracy | **4.5** | §2.3's free-`E^cc` identity is the best insight in the three specs, and the "nested rows are accumulated surrogates, not per-step terms" correction is important and right; docked for the footprint cost being 5× understated (+1.1 h claimed, +5.6 h real on the stated full-grid scope) and its storage 2× overstated. |
| paper-worthiness | **4.5** | F2 renders complete today and is a real headline; T1's `Σ‖·‖/‖total‖` cancellation column, publishing the over-counting of a non-orthogonal decomposition, is unusually honest. |
| clarity | **4.5** | Excellent, and the only spec whose cost table states its calibration so a reviewer can check it — which is how I found the footprint error. |
| efficiency | **3.5** ✗ | The firewall/separate-stage decision is right and saves 5.5 h over fusing into `perturbed_run`, but it keeps `E^zz` and `E^cc` accumulation jvps that are algebraically free from its own §2.3 identity plus S3, budgets footprints on the full grid when 5 conditions of one frame feed every panel that reads them, and rejects fusion with the *sibling* stage using an argument that was only ever about `flow_steps/`. |
| clean-code fit | **4.0** ✗ | `flow_deviation.py` is the wrong home for `local_slope`/`breakdown`; `flow_residual_checks.py` is a test dressed as a figure; `tests/gpu/`; `RESIDUAL_PICKS` has a different shape from the `FLOW_STEP_PICKS` it echoes; `style.pending` collides with the sibling's. |

### The combined reconciled plan (§A–§H)

| criterion | score | one line |
|---|---|---|
| accuracy | **4.5** ✓ | Every measurement in all three specs survives at the full 512 draws; only the *producer* of seven quantities moves, each by an exact identity with a check attached, and the one real trade (dose density on the fused stage alone) is quantified in §B.4 and confined to the measured `zz`/`zc` split. |
| paper-worthiness | **4.0** ✗ | The measurements are all there, but the three specs collectively claim **10 main-body figures and 4 tables against a stated 6 + 2 budget** (§F.6), and that is unresolved. Reviewers 1 and 2 must cut ~4; no GPU depends on it. |
| clarity | **4.5** ✓ | One stage list, one directory layout, one placeholder mechanism, one provenance convention, one home for LaTeX tables, one decision rule for the night. |
| efficiency | **4.5** ✓ | 30.9 h → **7.43 h**, 19.5 GB → 1.45 GB, zero duplicated GPU work, nothing existing rewritten, and the 512-draw precision of every certificate number preserved for free. |
| clean-code fit | **4.5** ✓ | 25 new modules instead of 36, with 10 killed as duplicated, misplaced or one-night scaffolding; `flow_steps/` untouched byte for byte; every new stage obeys `start_run` as written; provenance on the row so a partial run can never be pooled with a full one. |

**Summary:** all three specs pass accuracy, paper-worthiness and clarity individually; **all three fail efficiency
and clean-code fit**, for non-overlapping reasons. The reconciled plan clears every bar except paper-worthiness,
which is blocked on a main-body figure cut that is reviewers 1 and 2's to make and that gates no GPU time.

---

## J. MANDATORY FIXES

1. **Delete the `run_flow_steps` rerun and every flag it would add.** `F_k` comes from `flow_residuals/post/j_dc`;
   `Δĉ`, `delta_hat_1_hat`, `drive_hat_norm` come from `context_linear/` + `flow_residuals/prior/`. No key is ever
   added to `flow_steps/run.json`. **Experiments I and II then need ZERO new GPU. −10.7 h.**
2. **Delete `scripts/split_flow_steps.py` and the a-priori/a-posteriori rewrite of `flow_steps/`.** New stages are
   additive siblings (§C). Before the night write `results/flow_steps.sha256` and have `tests/test_firewall.py`
   verify it; every new runner refuses an `--out` that resolves inside its `--source`.
3. **Fuse `--phase forcing` and `run_flow_residuals` into one stage, one traversal** (§B.1–B.3), with the
   deduplicated per-step union **5 jvps + 2 forwards = 12 fwd-eq**, against 21 for the two separate stages.
   **−7.1 h.**
4. **Accumulate `E^zz`, not `E^zc`** — this eliminates the `v(z_k|c')` forward entirely (§B.2). `E^cc` is free from
   `Π(δ̂²−δ̂¹)` at all 53 doses; `E^zc = Π(δ−δ̂¹) − E^cc − E^zz`; `Π e^cc = Π φ − Π j_dc`;
   `Π e^zc = Π e − Π e^zz − Π e^cc`. **−1 forward/step.**
5. **Compute by CPU subtraction, never on the GPU:** `J^c_k e_c = j_dc − g_hat`; `Π δ̂^e = Π δ̂¹ − Π δ̂^ĉ`.
   Replace the now-tautological context-S5 with `‖Π(g_hat + g_err) − Π j_dc‖/‖Π j_dc‖ < 1e-5`.
6. **Flag per check, all default on** (§B.3): `--no-residual-split`, `--no-forcing-magnitude`,
   `--no-context-forcing`, `--no-accumulate`, `--audit`, `--footprints`, `--grid`. The script resolves the
   dependency DAG, prints the enabled set and the resulting fwd-eq/step at start-up, and errors by name on
   `--no-forcing-magnitude` with `--residual-split` on.
7. **Provenance on every row, and the collector refuses to mix** (§B.5). `checks`, `grid`, `grid_sha1`, `n`,
   `noise_seed`, `audit`, `footprints` in `run.json`, in `flow_residuals/conditions.json` per id, and in every
   row of `flow_residuals.json`. `collect_flow_residuals` groups by `(checks, grid_sha1, n, noise_seed)` and
   `raise SystemExit` on more than one group, naming the ids and the differing key — the wording of
   `collect_flow_steps`'s existing `stale` check. `make_summary`/`make_tables` refuse to pool frames with
   differing `grid_sha1`.
8. **Thin the dose grid on the fused stage only, to 29 + `RESIDUAL_ZERO` = 30/frame** (§B.4 table).
   `FLOW_STEP_LEVELS`, `PATCH_NORMS` and the 53-dose `flow_steps/` tree are untouched, so Experiments I and II
   and the 2 s/condition context stage keep full dose density. **Do not halve the draws** — keep n = 512;
   halving would force every stored 512-draw array to be sliced and put two draw counts in one panel.
   Flow T1's `θ*` column reports **bracketing doses**, not a point value.
9. **Π-project every new array before it leaves the GPU stage** — `[·, 512, 70]`, not `[·, 512, 50, 7]`. No
   consumer reads anything but `executed(...)`. **19.5 GB → 1.45 GB.** State in the docstring why this differs
   from `perturbed_run`.
10. **Footprints on 5 conditions of the primary frame only** (`--footprints picks`), plus one at `n_f = 512` for
    S8. The flow spec's "+1.1 h" for the full grid is a **5× arithmetic error** — the true full-grid cost is
    +5.6 h, and 9 min buys every panel that reads them.
11. **Hardcode `n = 512`; delete the `--n` lever and `--phase` from both new stages.** `start_run` records `n`
    and `raise SystemExit` on mismatch, so the advertised `--n 256` fallback cannot be applied to a resumed run;
    and the design is draw-for-draw paired with the stored 512. The dose grid is the lever instead.
12. **Run the batching benchmark the evening of the night (§E), with `torch.equal` bitwise agreement as a hard
    gate.** A non-bitwise speedup breaks check S9 and the README's bit-for-bit guarantee and must be refused.
    **≥ 2.0× ⇒ launch `--grid full` and keep all 53 doses (7.54 h); otherwise `--grid thinned` (7.43 h).** Either
    way the night fits — the benchmark's prize is buying the dose grid back, not rescuing the schedule.
13. **Make both theory seams parametric and put provenance on the row** (§H.1).
    `MODELS[...](first_order, forcing, gain, **params)` and `MASS_BOUNDS[...](r_clean, R, B, **params)`; every row
    carries `slack_model`, `slack_params`, `kappa_source`, `gain_mode`, `forcing_mode`, `mass_model`,
    `mass_params`. Drop `slack.forcing_from_first_order`; `slack.KAPPA` is a documented fallback and
    `data/slack_calibration.json` is the source of truth.
14. **One placeholder mechanism: the flow spec's per-term `"source": "measured" | "surrogate"` plus
    `style.PROVISIONAL`.** Delete the context spec's `"placeholder"` block, `style.stamp` and `style.series`.
    `style.py` gains exactly three things: `PROVISIONAL`, `pending(ax, text)`, `appendix(out)`.
15. **Resolve the module collisions** (§F.1): delete `frame_analysis/context_jvp.py`; delete W2's
    `plotting/context_linearization.py`; delete `frame_analysis/context_forcing.py`; move
    `local_slope`/`breakdown`/`log_log_slope`/`threshold_crossing` into one new `robustness_bound/scaling.py`
    imported by both teams; delete `plotting/context_table.py` and `residual_dominance.table` in favour of a
    single `scripts/make_tables.py`; delete `plotting/flow_residual_checks.py` in favour of `validation.json`
    plus one appendix sentence.
16. **Collectors are functions in `collect_figure_data.py`, not three new scripts.** The firewall test calls the
    function directly. **−3 scripts.**
17. **Tests at the top level with markers; there is no `tests/gpu/`.** Add `test_slack.py`, `test_scaling.py`,
    `test_flow_residuals.py`, `test_firewall.py`, `test_style.py`, `test_context_tangent.py`; extend
    `test_transport.py`, `test_region.py`, `test_context_norms.py`, `test_flow_deviation.py`. Name the new VLM-JVP
    test `test_context_tangent.py` and say in its first docstring line how it differs from the existing
    `test_context_jvp.py`.
18. **Rename `flow_deviation.bound` → `posterior_bound`** in the same commit as `slack.apriori_bound`, updating
    `collect_figure_data.py:103`, `tests/migration/test_bound_numbers.py` and the README notation table. No alias.
19. **Fix `RESIDUAL_PICKS` to a dict of lists** (matching `FLOW_STEP_PICKS`) or rename it `RESIDUAL_PICK`; a
    plotting module iterating `PICKS.items()` on a dict of strings will silently iterate characters.
20. **Run order inside the night** (§B.7): `run_context_linearization` (9 min) → `run_state_gain` (8 min) →
    `run_flow_residuals` on `object_t5_step40` with `RESIDUAL_ZERO` and the 5 picks first, so S5, S6, S9 and S2
    fire on real data within 20 minutes → `object_t2_step25` (the κ frame) → the rest. Every main-body figure is
    real at 1:47.
21. **README sync in the same commit as the code:** three new rows in the reproduce stage table, the
    `bound` → `posterior_bound` cell in the notation table, the new `results/<model>/<frame>/` subdirectories, the
    thinned-grid constant and why it differs from `FLOW_STEP_LEVELS`, and one line recording that
    `run_flow_steps`'s timing and outputs are **unchanged** — the visible evidence that the firewall held.
22. **Resolve the main-body over-budget (§F.6) before drafting captions.** 10 figures + 4 tables against a stated
    6 + 2. Reviewers 1 and 2 own the cut; my recommendation is in §F.6. No GPU depends on it, so it does not gate
    the night — but every caption written before the cut will be rewritten after it.
