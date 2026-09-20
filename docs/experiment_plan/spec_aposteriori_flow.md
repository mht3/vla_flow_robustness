# A-posteriori error analysis, part 2: the three-way per-step residual split inside the flow

Spec for §4.4 (eqs. 46–48) and §5.3 of the ICLR 2027 submission. Design only; no production code here.
Repo: `vla_flow_robustness`, py312, ruff line-length 120. Sibling agent owns the image → context half
(`Δĉ = J_VLM Δo`, `e_c = Δc − Δĉ`); this spec owns everything downstream of `Δc` inside the Euler sampler.

Conventions used throughout. `ψ_k(z | c) = z + dt·v(z, k; c)` with `dt = −1/N`, `N = 10` (the checkpoint's reversed-time
velocity, `models/pi05.py` docstring). `J^z_k = I + dt·∂v/∂z`, `J^c_k = dt·∂v/∂c`, both at the clean point `(z_k, c)`.
`Π` = `transport.executed`: first 10 actions × 7 real dims = 70 coordinates. `rms(·)` = `flow_deviation.rms`,
`(E‖·‖²)^{1/2}` over draws. `T_{N,k+1} = J^z_{N−1} ⋯ J^z_{k+1}`, `T_{N,N} = I`.

---

## 1. Scientific questions, mapped to paper sections

The certificate of §4 replaces the true recursion `δ_{k+1} = J^z_k δ_k + J^c_k Δc + e_k` by its linear part. §4.4
splits `e_k` into three named mechanisms and §5.3 measures them. Four questions, in the order a reader meets them:

| # | question | where | what answers it |
|---|---|---|---|
| Q1 | Is the split of eqs. 46–48 exact and measurable on the real policy? | §4.4 | identity `e^zz_k + e^cc_k + e^zc_k = e_k` reconstructed against the tested `one_step_residual`, §7 S1–S3 |
| Q2 | Where along the flow is the linearization error *born*, and does it survive to the executed chunk? | §5.3 | Fig. `flow_residual_steps`: per-step `‖Π T_{N,k+1} e^·_k‖` and the endpoint/local amplification |
| Q3 | Over what dose range is each term's predicted order actually observed, and where does it break? | §5.3 (headline) | Fig. `flow_residual_scaling`: log–log slope per term + the breakdown dose `θ*` |
| Q4 | Across 5 families × 5 frames, is the error born in the context map, in context curvature, in state curvature, or in the interaction? | §5.3 | Tab. `residual_dominance` (main) + `residual_dominance` bars (appendix) |

Q4's first column is the sibling's; §8 fixes the interface. The paper's claim that §5.3 must support:
*the certificate's linearization is trustworthy below a dose that we can name per family, and the term that ends it is
the context map, not the flow's own curvature* (or the converse — the measurement decides).

---

## 2. Term by term: what is already stored, what needs new model evaluations

### 2.1 What `run_flow_steps` leaves on disk

Per frame, `results/flow_steps/`:

* `clean.npz` — `z [N+1, n, 50, 32]`, `v [N, n, 50, 32]`. **All 32 action dims.** Free, and bitwise the same clean
  trajectory every perturbed run was measured against.
* `<id>.npz` — `z_prime`, `v_prime`, `delta_hat_1..3`, each `[·, n, 50, 7]`. **Truncated to `ACTION_DIM = 7`**
  (`flow_steps.perturbed_run`, `[..., :ACTION_DIM]`). This truncation is the decisive constraint: a 7-dim vector
  cannot be fed to `velocity_jvp` as a tangent and cannot be stepped through `J^z_k`. Anything that must be
  *propagated* has to be recomputed on the GPU in full 50 × 32; only *reported* quantities may live in 7 dims.
* `conditions.json` — `du_norm`, `du_rel`, `dc_fro`, `dc_fro_rel`, `dc_op` per condition.

In ψ-level form, with `δ_k = z'_k − z_k` and the identity `J^z_k δ_k = δ_k + dt·(∂v/∂z)δ_k`:

```
e^zz_k = dt [ v(z'_k | c)  − v(z_k | c)  − (∂v/∂z)(z_k,c) δ_k ]
e^cc_k = dt [ v(z_k  | c') − v(z_k | c)  − (∂v/∂c)(z_k,c) Δc ]
e^zc_k = dt [ v(z'_k | c') − v(z'_k | c) − v(z_k | c') + v(z_k | c) ]
```

Summing gives `dt[v(z'_k|c') − v(z_k|c)] − dt(∂v/∂z)δ_k − dt(∂v/∂c)Δc = δ_{k+1} − J^z_k δ_k − J^c_k Δc = e_k`, exactly
(the `δ_k` terms cancel against `J^z_k δ_k`). The split is therefore exact, not asymptotic, and needs four velocity
evaluations and two directional derivatives per step.

### 2.2 The ledger

| ingredient | status | note |
|---|---|---|
| `v(z_k \| c)` = `v_k` | **stored, full 32 dims** | `clean.npz` |
| `v(z_k \| c')` = `v'_k` | stored **only in 7 dims** as `v_prime` | free for `φ_k` reporting; must be recomputed (1 forward/step) to enter a full-dim residual that will be propagated |
| `v(z'_k \| c')` | **not stored** | computed and discarded inside `policy.step(c_prime, y, k)`; recovered free in any pass that re-runs the perturbed trajectory |
| `v(z'_k \| c)` | **not stored, not computable from disk** | *the* missing evaluation: perturbed state under the **clean** context |
| `(∂v/∂z)(z_k,c) δ_k` | **not stored** | 1 jvp, tangent `(0, δ_k)`; `δ_k` needs full dims ⇒ GPU |
| `(∂v/∂c)(z_k,c) Δc` | **not stored** | 1 jvp, tangent `(dc, 0)`; `velocity_jvp` already supports it with `dz = 0` |
| `φ_k = dt(v'_k − v_k)` | **free, 7 dims** | `flow_deviation.forcing` |
| `Π Σ_{ℓ<k} T_{k,ℓ+1} e^cc_ℓ` | **free, 7 dims, all 53 conditions × 5 frames** | see 2.3 |

**Conclusion.** One extra velocity evaluation per step closes the system: `v(z'_k | c)`, the checkpoint's velocity at
the **perturbed state under the clean context**, for `k = 1 … N−1` only (at `k = 0`, `z'_0 = z_0`, so `e^zz_0 = e^zc_0 = 0`
identically and `e_0 = e^cc_0`). Everything else is either on disk, or a jvp at a point the pass already visits, or a
by-product of stepping the perturbed trajectory. Cost of that one evaluation: 9 forwards per condition per draw-batch,
≈ 3.6 s per condition at 512 draws — 4 % of the pass. The pass is expensive for the *other* reasons (§9), not for it.

### 2.3 The free result: `E^cc` is already measured

Rows 1 and 2 of the README's nested ablation differ in exactly one substitution, `J^c_k Δc → φ_k`, and
`φ_k = J^c_k Δc + e^cc_k` by definition of `e^cc`. Subtracting the two recursions:

```
(δ̂²−δ̂¹)_{k+1} = J^z_k (δ̂²−δ̂¹)_k + e^cc_k ,   (δ̂²−δ̂¹)_0 = 0
⇒  Π(δ̂²_k − δ̂¹_k) = Π Σ_{ℓ<k} T_{k,ℓ+1} e^cc_ℓ  =:  Π E^cc_k       (exact, every k, every condition)
```

So **the endpoint attribution of context curvature already exists**, for all 53 `FLOW_STEPS` conditions × 5 frames, at
zero GPU cost, in `delta_hat_2 − delta_hat_1`. This is the single most valuable fact in this spec: the term shared with
the sibling agent is the one that needs no new compute, and it doubles as an end-to-end validation of the new pass (§7 S2).

The other two gaps are **not** equal to the corresponding propagated terms, and the spec must say so plainly:

* rows 2 → 3 substitute `J^z_k → J^{z'}_k` (the state Jacobian at the **clean state under `c'`**; see
  `perturbed_run`, `velocity_jvp(c_prime, zb[k], d3, k)`). Their difference obeys
  `(δ̂³−δ̂²)_{k+1} = J^z_k(δ̂³−δ̂²)_k + [J^{z'}_k − J^z_k] δ̂³_k`. The drive is a *first-order* mixed term
  `≈ ∂²ψ/∂z∂c (Δc, δ̂³_k)` evaluated on the row-3 surrogate trajectory, not on `δ_k`, and it drops the higher-order part
  of `e^zc`. It is a surrogate for `E^zc`, never equal to it.
* what remains, `δ_N − δ̂³_N`, is state nonlinearity *plus* everything the two surrogates missed — a surrogate for `E^zz`.

The nested rows are therefore an **accumulated, trajectory-level** ablation; eqs. 46–48 are a **per-step, exact**
decomposition. They agree on one term and only approximately on the other two. Appendix figure
`flow_residual_rows` shows exactly this, and it is worth a figure because a reader who knows the README will
otherwise assume rows 1/2/3 already answer §4.4.

Also free from disk: `φ_k`, `δ_k`, the row-1 accumulated residual `Π(δ_N − δ̂¹_N)`, `W₂`, and all dose norms.
Local (un-propagated) `e^cc_k` is **not** free: recovering it from `E^cc` needs `J^z_k E^cc_k`, and `Π` does not
commute with `J^z_k`, so the 7-dim stored arrays cannot supply it.

### 2.4 Decision: its own stage, on the full grid, not fused into `perturbed_run`

The GPU rerun is approved, so this is decided on correctness and risk, not on saving hours. The grid is **not**
thinned: all 53 `FLOW_STEPS` conditions, all 5 frames, `n = 512` draws — the same grid the certificate already uses.

Fusing into `perturbed_run` costs, per step, 8 jvps + 2 forwards ≈ 18 forward-equivalents against today's 7 (it must
keep rows 1–3, and splitting the combined `(dc, d1)` jvp into `(dc, 0)` and `(0, d1)` adds one more): **≈ 3.4 h/frame,
≈ 17 h for 5 frames.** A separate stage costs 13 forward-equivalents per step: **≈ 2.3 h/frame, ≈ 11.5 h** (§9).

**Decision: a new stage `run_flow_residuals`, writing `results/flow_residuals/`, with `results/flow_steps/` left
untouched.** Four reasons, in order of weight:

1. **Firewall.** `results/flow_steps/` is the certificate's input: `B`, `ρ` and `probability_mass.json` are computed
   from it and its numbers are in the draft. A fused rerun regenerates exactly those files. Even a bit-identical
   rewrite puts the paper's a-priori numbers behind an a-posteriori job; the sibling's firewall exists to prevent that
   coupling. A separate tree makes the dependency one-way by construction.
2. **It is cheaper for a strictly larger output** (11.5 h vs 17 h), because rows 1–3 stay on disk instead of being
   recomputed — 6 of the 18 fused forward-equivalents per step are rows we already trust.
3. **Resumability and blast radius.** The residual stage can be killed, restarted, or re-run with different
   `--footprint-draws` overnight without any risk to the certificate run's `done()` bookkeeping.
4. **Consistency is provable, not assumed.** The separate pass re-derives `z'_k` from the same `clean.npz`, the same
   `c'` and the same deterministic float32 kernels, and check **S9** asserts the recomputed `Π z'_k` equals the stored
   `z_prime` **bitwise**. That removes the only real argument for fusing.

What fusing would have bought: `v(z_k | c')` in full dims for free (it is the primal return of the existing row-3 jvp),
worth 1 forward per step ≈ 8 % of the pass. Not worth items 1, 3 and 4. Record it in the module docstring: if
`run_flow_steps` is ever re-run for an unrelated reason, widening `v_prime` to 32 dims there would let the residual
stage drop one forward per step.

**`reproduce_frames.sh` / `reproduce.sh` get one new stage**, placed after `run_flow_steps` (it reads that run's
`clean.npz`) and before `collect_figure_data`:

```
| per-step residual split e^zz/e^cc/e^zc, 512 pairs, every condition
| run_flow_residuals --out results/flow_residuals --source results/flow_steps --all   | ~140 min/frame |
```

The README stage table gains the same row; the existing `run_flow_steps` row and its ~80 min/frame timing are
unchanged, which is itself a sign the firewall holds.

### 2.5 Per-step work of the new pass

At the clean point `(z_k, c)`, five jvps and three forwards:

```
fwd  v(z'_k | c')    advances z'_{k+1}  and enters e^zc
fwd  v(z'_k | c)     NEW               enters e^zz and e^zc
fwd  v(z_k  | c')    full-dim v'_k      enters e^cc and e^zc          (7-dim copy already on disk)
jvp  (0, δ_k)   at (c, z_k)             J^z_k δ_k    → e^zz, and the `one_step_residual` cross-check
jvp  (dc, 0)    at (c, z_k)             J^c_k Δc     → e^cc, and the sibling's forcing split
jvp  (0, E^zz_k), (0, E^cc_k), (0, E^zc_k) at (c, z_k)    the three accumulations E^a_{k+1} = J^z_k E^a_k + e^a_k
```

The three accumulation jvps give every `E^a_k` in **one forward sweep**, `O(N)` not `O(N²)`, and `Σ_a E^a_N` must equal
the row-1 accumulated residual. `E^cc` is redundant with 2.3 — keep it anyway: 15 % of the pass buys the strongest
check available (S2, against 53 conditions computed months earlier by different code).

Per-step **endpoint footprints** `Π T_{N,k+1} e^a_k` (each residual propagated on its own, needed for Q2) are the
`O(N²)` part: 117 jvps per condition. They run on the full grid too, but at `--footprint-draws 128` (the first 128 of
the same seed-2 stream), because only their rms enters a figure and S8 shows 128 draws are enough; the flag accepts
512 for +2.5 h (§9). This is a draw count for one auxiliary array, not a thinning of the condition grid.

Nothing is added to `models/pi05.py`: `velocity`, `velocity_jvp(c, z, dz, k, dc)` (with `dz = 0`) and `step` already
cover every call above. No dense Jacobian is ever formed; `jacobian_products` stays a CPU unit-test reference only.

---

## 3. Data schema

### 3.1 Firewall

Every quantity in this spec is **a-posteriori**: each needs `o'`, hence `c'` and `z'_k`. None of them may enter `B`,
`ρ`, `probability_mass.json`, or any certificate figure. Conforming to the sibling's firewall:

* new GPU outputs live in their own tree `results/flow_residuals/<frame>/`, never inside `results/flow_steps/`;
* new compact output is its own file `data/figures/flow_residuals.json`, never merged into `flow_steps.json`;
* every file carries a header `{"kind": "a_posteriori", "provenance": {...}}`;
* `collect_figure_data.collect_flow_residuals` reads `flow_steps.json` (for the free `E^cc` and the row-1 residual) but
  never writes to it — the dependency is one-way, a-priori → a-posteriori.

If the sibling's firewall names a different directory or header key, adopt theirs verbatim; the only contract this spec
needs is *one tree, one json, one `kind` marker, one-way dependency*.

### 3.2 `results/flow_residuals/<frame>/run.json`

`start_run`-style refusal-on-mismatch record: `n`, `batch`, `footprint_draws`, `checkpoint`, `frame`, `noise_seed`,
`noise_draws`, `source` (path to the `results/flow_steps/<frame>` run it reuses `clean.npz` from), `source_sha1` of
`clean.npz`, `kind: "a_posteriori"`.

### 3.3 `results/flow_residuals/<frame>/<id>.npz`

float32, Π-selection deferred to analysis time exactly as `perturbed_run` does (store `[·, n, 50, 7]`, let
`transport.executed` take the first 10 × 7 at collect time).

| key | shape | meaning |
|---|---|---|
| `e_zz`, `e_cc`, `e_zc` | `[N, n, 50, 7]` | eqs. 46–48, per Euler step |
| `E_zz`, `E_cc`, `E_zc` | `[N+1, n, 50, 7]` | `E^a_k = Σ_{ℓ<k} T_{k,ℓ+1} e^a_ℓ`; `E^a_N` is the endpoint attribution |
| `j_delta` | `[N, n, 50, 7]` | `J^z_k δ_k` — feeds the tested `one_step_residual` |
| `j_dc` | `[N, n, 50, 7]` | `J^c_k Δc` — feeds `one_step_residual` **and the sibling's forcing split** |
| `p_zz`, `p_cc`, `p_zc` | `[N, n_f, 50, 7]` | `Π T_{N,k+1} e^a_k`, the endpoint footprint of a single step, on the first `n_f = footprint_draws` draws |

Size: 8 arrays × `[10, 512, 50, 7]` float32 ≈ 57 MB/condition plus ≈ 11 MB of footprints at `n_f = 128`;
54 conditions × 5 frames ≈ **18 GB**. `results/` is not in git; `np.savez` (uncompressed, as `run_flow_steps` uses)
keeps the writes off the critical path.

### 3.4 `data/figures/flow_residuals.json`

```jsonc
{"kind": "a_posteriori",
 "provenance": {"checkpoint": …, "n": 512, "footprint_draws": 128, "noise_seed": 2, "flow_steps_run": …,
                "flow_residuals_run": null},          // null until the overnight stage has landed
 "source": {"zz": "surrogate", "cc": "measured", "zc": "surrogate", "total": "measured",
            "footprint": null, "context_map": null},  // per term, per frame; see 5.0
 "frames": {"<frame>": {"<condition id>": {
   "family": "noise", "theta": 0.1, "du_norm": …, "dc_fro": …, "dc_op": …, "w2": …,
   "local":      [{"k": 0, "e_zz": …, "e_cc": …, "e_zc": …, "e_total": …, "phi": …, "delta": …, "j_dc": …}, …],
   "propagated": [{"k": 0, "p_zz": …, "p_cc": …, "p_zc": …, "p_total": …}, …],   // [] until the run lands
   "endpoint":   {"E_zz": …, "E_cc": …, "E_zc": …, "E_total": …,
                  "row1_residual": …, "E_cc_free": …},                          // E_cc_free from δ̂²−δ̂¹
   "checks":     {"reconstruct_rel": …, "E_cc_rel": …, "accumulate_rel": …, "z_prime_bitwise": …}}}},
 "scaling": {"<family>": {"<term>": {"slope": [...], "theta_star": …, "dc_star": …}}}}
```

All values are `rms` over draws (scalars). `scaling` is computed once at collect time by the estimator of §5 so that
figure modules stay plotting-only, matching the repo's split. `local` is `[]` and the `checks` are `null` before the
run lands; `endpoint` is always populated (§5.0).

---

## 4. Code changes

### 4.1 `robustness_bound/flow_deviation.py` — **grows, by about 30 lines**

It is already the module docstring'd home of this identity family and the tested numpy reference; the new functions are
the same algebra on the same `[k, draw, …]` layout. The GPU measurement does **not** go here — that is what
`frame_analysis/` is for. Add to the docstring the three-line statement of eqs. 46–48 and the fact that
`δ̂² − δ̂¹ = Σ T e^cc`, then:

```python
def residual_split(e_zz, e_cc, e_zc):
    """e_k = e^zz_k + e^cc_k + e^zc_k (eqs. 46-48); the reference the GPU pass is checked against."""

def split_statistics(local, propagated=None):
    """Per step k, as rms over draws: each term, their sum, and (when given) its endpoint footprint
    Pi T_{N,k+1} e^a_k and the amplification ||Pi T e^a_k|| / ||Pi e^a_k||."""

def local_slope(x, y, window=3):
    """Centred log-log least-squares slope at each point of a monotone dose grid (d log y / d log x)."""

def breakdown(x, y, target=2.0, tol=0.3, floor=0.0):
    """The largest dose whose leading run of local slopes stays within `tol` of `target`, ignoring y <= floor."""
```

### 4.2 `frame_analysis/flow_residuals.py` — **new, GPU, ~70 lines**

Module docstring states the identity implemented, the reversed-time convention, and the single extra evaluation.

```python
@torch.no_grad()
def residual_step(policy, c, c_prime, z_k, z_prime_k, v_k, dc, k):
    """e^zz_k, e^cc_k, e^zc_k and J^z_k delta_k, J^c_k Delta c at one Euler step, full 32 action dims.

    Three velocity evaluations (v(z'|c'), v(z'|c) -- the only one no stored run holds -- and v(z|c')) and two
    torch.func.jvp calls at the clean point (z_k, c). Returns v(z'_k|c') as well, which steps z' on."""

@torch.no_grad()
def residual_run(policy, c, c_prime, z, v, *, footprint=False):
    """Every step's residual split, the accumulations E^a_k = J^z_k E^a_k + e^a_k, and with `footprint`
    the per-step endpoint images Pi T_{N,k+1} e^a_k (an O(N^2) sweep of jvps). Same batching contract,
    dtype and CPU/numpy return convention as frame_analysis/flow_steps.perturbed_run."""

@torch.no_grad()
def propagate(policy, c, z, x, k0, k1):
    """T_{k1,k0} x by repeated jvp at the clean states, never a dense Jacobian. Shared with the context agent."""
```

`residual_run` mirrors `perturbed_run` line for line: same `chunks`/`batch` assertion, `sdpa_kernel(SDPBackend.MATH)`,
`[..., :ACTION_DIM]` truncation at the boundary, `{key: np.ndarray}` return.

### 4.3 `frame_analysis/conditions.py` — grows

```python
# The residual split runs the whole FLOW_STEPS grid, plus one null condition whose perturbed observation is the
# clean one: o' == o bitwise, so every residual must come back exactly 0 (check S5).
RESIDUAL_ZERO = flow_step_condition("brightness", 0.0)
FLOW_RESIDUALS = [RESIDUAL_ZERO, *FLOW_STEPS]                  # 54 conditions, ids shared with FLOW_STEPS
RESIDUAL_PICKS = {"brightness": "brightness_0.4", "noise": "noise_0.1", "wrist_yaw": "wrist_yaw_0.5",
                  "patch_worst": "patch_worst_0.5", "patch_random": "patch_random_0.5"}   # the figures' columns
```

Every id but the null one is already in `FLOW_STEPS`, so every condition's `delta_hat_1..3` are on disk and checks
S2/S3 cover the whole grid. `FLOW_STEP_LEVELS` and `PATCH_NORMS` are untouched.

### 4.4 `scripts/run_flow_residuals.py` — new runner

Same shape as `run_flow_steps`: `--out results/flow_residuals`, `--source results/flow_steps` (reads `clean.npz` and
`run.json`, refuses on a checkpoint/frame/seed mismatch), `--n 512`, `--batch 16`, `--footprint-draws 128`,
`--frame`, `--all`, `--directions`, resumable via a `done()` on the npz keys. It never recomputes the clean
trajectory, and it asserts S9 on the first condition of each frame before doing any other work.

### 4.5 `scripts/collect_figure_data.py` — grows by one collector

```python
def collect_flow_residuals(flow_steps_run, residual_run, out):
    """flow_residuals.json from whatever exists: the free endpoint attribution E^cc = Pi(delta_hat_2 - delta_hat_1)
    and the row surrogates always, the measured per-step split and footprints when the residual run is present.
    Each term carries a `source` of "measured" or "surrogate" so the figures need no knowledge of which ran."""
```

It takes `residual_run=None` without complaint, fills `endpoint.E_zz`/`E_zc` from the row surrogates
(`Π(δ_N − δ̂³_N)` and `Π(δ̂³_N − δ̂²_N)`) with `source: "surrogate"`, and overwrites them with the measured values and
`source: "measured"` the moment the run exists. `main()` calls it unconditionally, so `data/figures/` is never missing
the file.

### 4.6 `plotting/` — one module per figure, plus two helpers in `style.py`

New modules: `flow_residual_steps.py`, `flow_residual_scaling.py`, `residual_dominance.py` (main table + appendix
bars), `flow_residual_rows.py`, `flow_residual_checks.py`. `scripts/make_figures.py` grows the calls and an
`out / "appendix"` destination. `style.py` grows exactly two things, used by every module above:

```python
PROVISIONAL = " (surrogate)"          # appended to a legend label when a series' source is not "measured"

def pending(ax, text="awaiting results/flow_residuals"):
    """An axes that has no data yet: keep the frame and the labels, stamp the reason in MUTED at the centre."""
```

No alpha fade and no hatch: fading a line would push `wrist_yaw`'s aqua further below its already-flagged 2.74:1
contrast. Provisionality is carried by **text** — the legend suffix and a `fig.text` stamp — which is legible in every
colour and survives greyscale printing.

### 4.7 Tests

`tests/test_flow_residuals.py` (CPU, no GPU): the split identity on a synthetic quadratic map, `local_slope` on exact
power laws, `breakdown` on a synthetic knee, and `propagate` against dense `jacobian_products` on a 4-dim toy system.
`tests/gpu/test_flow_residuals_gpu.py`: one condition, `n = 16`, S1/S2/S5/S6 of §7.

---

## 5. Figure and table specs

House style throughout: `use_style()`, `TEXTW = 5.5`, `save(fig, out, name)` (PDF + PNG), recessive `GRID` grid at
`alpha=0.6, lw=0.5–0.6`, `tick_params(length=2, width=0.5)`, legend whenever ≥ 2 series, **no dual y-axis anywhere**
(the amplification in F1 is a second *row*, not a twin axis — that is the tempting violation), no per-point numbers.

Within a family's colour the three terms are separated by **line style + marker only**:

```python
TERM_STYLE = {"zz": dict(lw=1.6, ls="-",           marker="o", ms=2.6, mew=0.8),
              "cc": dict(lw=1.2, ls=(0, (4, 1.6)), marker="s", ms=2.6, mfc="white", mew=0.8),
              "zc": dict(lw=1.0, ls=(0, (1, 1.2)), marker="^", ms=2.2, mfc="white", mew=0.7)}
TERM_LABEL = {"zz": r"$e^{zz}$ state curvature", "cc": r"$e^{cc}$ context curvature",
              "zc": r"$e^{zc}$ interaction"}
TOTAL_STYLE = dict(color=INK, lw=1.0)            # e_k, the sum
```

`FAMILY_COLOR` / `FAMILY_MARKER` / `FAMILY_LABEL` are imported from `style.py` unchanged; no new hue is defined. Where
a family is a panel (F1, F2, A1, A3) its identity is carried by a panel **title/annotation text**, so `wrist_yaw`'s
aqua is never the sole cue; where families are points in one panel (A2), each carries `FAMILY_MARKER` and a legend
entry with `FAMILY_LABEL`.

### 5.0 Rendering today and after the overnight run, with one set of modules

Requirement (a) every figure renders today, (b) the same modules regenerate the finals unchanged. The mechanism is
that **no figure module ever branches on "before or after the run": it branches on the `source` field of
`flow_residuals.json`, which is data.** Three rules:

1. A series whose `source` is `"surrogate"` is drawn with the same colour, line style and marker as the measured one,
   and its legend label gets `style.PROVISIONAL` appended. When the run lands, the collector flips `source` to
   `"measured"`, the suffix disappears, and the module is untouched.
2. A panel whose data are `[]` or `null` calls `style.pending(ax)`: the axes, its labels and its ticks are drawn, the
   centre carries the reason. When the data arrive the branch is simply not taken.
3. Any figure with at least one surrogate or pending element stamps
   `fig.text(0.995, 0.005, "provisional — awaiting results/flow_residuals", ha="right", va="bottom", color=MUTED,
   fontsize=5.5)`, so a provisional PDF can never be pasted into the paper by accident. The stamp is emitted by a
   shared helper called from each module with the boolean the module already computed.

What is real today comes entirely from §2.3: for every condition of the full grid and every frame,

* `Π E^cc_k` and `Π E^cc_N` are **exact and final** — `Π(δ̂²_k − δ̂¹_k)`;
* the total `Π(δ_N − δ̂¹_N)` is **exact and final**;
* therefore `Π E^zz_N + Π E^zc_N = Π(δ_N − δ̂²_N)` is **exact and final as a sum** — only its split is provisional;
* the split uses the row surrogates `E^zz ≈ Π(δ_N − δ̂³_N)`, `E^zc ≈ Π(δ̂³_N − δ̂²_N)` (§2.3: accumulated surrogates,
  not the propagated terms). These two series carry the suffix until the run lands.

Nothing that is only local (per-step `e^a_k`), no footprint `Π T_{N,k+1} e^a_k`, no amplification and no numerical
check exists today; those panels are `pending`. This is an honest division: the free data already answer "how much"
at the endpoint for context curvature, and cannot answer "where along the flow" or "which of state curvature and
interaction" for anything.

### F1 `flow_residual_steps` — main

* module `plotting/flow_residual_steps.py`, `def plot(residuals, frame, out)`
* figsize `(TEXTW, 3.1)`, `subplots(2, 3, sharex=True, gridspec_kw=dict(hspace=0.28, wspace=0.28))`
* columns: `brightness_0.4`, `noise_0.1`, `wrist_yaw_0.5` (three of the five `RESIDUAL_PICKS`, on the primary frame
  `object_t5_step40`); the patch families get the same treatment in appendix A1
* x (both rows): flow step `k`, linear, ticks `[0, 3, 6, 9]`, label `flow step $k$` on row 2 only
* row 1 y: log, `rms ‖Π E^·_k‖` — each term accumulated and propagated to step `k`, label `accumulated (action units)`;
  four series — `zz`, `cc`, `zc` in `FAMILY_COLOR[family]` with `TERM_STYLE`, and the total `Π(δ_k − δ̂¹_k)` in
  `TOTAL_STYLE`
* row 2 y: log, amplification `‖Π T_{N,k+1} e^·_k‖ / ‖Π e^·_k‖` — how much of the residual born at step `k` survives to
  the executed chunk, label `endpoint / local`; same four series; `axhline(1, color=INK, lw=0.8)` marks "survives
  unchanged"
* each row's meaning is fixed and never switches with data availability
* per-panel annotation top-left, `fontsize=6.6`: `flow_steps.level_label(c)` (imported, not re-implemented)
* legend: below the centre column, `ncol=4, fontsize=6.7, handlelength=2.4`, handles drawn in `MUTED`, labels
  `TERM_LABEL` + `$e_k$ total`
* caption: "Where the linearization error is born and whether it survives: each residual term of eqs. 46–48
  accumulated along the flow and propagated to the executed chunk (top), and the factor by which propagation
  amplifies or contracts the residual born at a single step (bottom); the largest local residuals are not the ones
  that reach the action."
* **today vs after the run:** row 1 renders **in full today** — `cc` and the total are exact and final (§5.0), `zz`
  and `zc` are the row surrogates and carry `style.PROVISIONAL` in the legend; row 2 is `style.pending` because it
  needs the per-step footprints. After the run, `source` flips to `"measured"` for `zz`/`zc` and `propagated` is
  non-empty, so row 2 fills. No axis, scale, style, series or legend definition changes.

### F2 `flow_residual_scaling` — main, the headline

* module `plotting/flow_residual_scaling.py`, `def plot(residuals, frame, out)`
* figsize `(TEXTW, 3.6)`, `subplots(2, 5, sharex="col", sharey="row", gridspec_kw=dict(wspace=0.14, hspace=0.45))`
* one column per family, in `FAMILY_LABEL` order; column title = `FAMILY_LABEL[family]`, `fontsize=6.5, pad=2`
* x (both rows): `‖Δc‖_F` (`dc_fro`), log, `minorticks_off()`, four decade ticks per column, label
  `$\|\Delta c\|_F$` on row 2 only, `fontsize=7`
* row 1 y: log, shared, `rms ‖Π E^·_N‖` (endpoint attribution), label `action units`; series `zz`/`cc`/`zc` in the
  family colour with `TERM_STYLE`, plus the total row-1 accumulated residual `Π(δ_N − δ̂¹_N)` in `TOTAL_STYLE`
  (free data), plus a slope-2 guide segment anchored at the smallest dose in `FAINT, lw=1.0, ls=(0,(1,1.2))`
* row 2 y: **linear**, shared, `0 … 3`, ticks `[0, 1, 2, 3]`, local log–log slope from
  `flow_deviation.local_slope`; `axhline(2, color=INK, lw=0.8)` and `axhspan(1.7, 2.3, color=GRID, alpha=0.5)`;
  each term's breakdown dose `dc_star` marked by a short vertical tick at the top spine in that term's line style
* legend: `fig.legend` lower centre, 5 entries (three terms, total, slope-2 guide) in `MUTED`, `ncol=5, fontsize=6.2`
* caption: "The quadratic regime and where it ends: each term's endpoint contribution against the context change
  (top) and its local log–log slope (bottom). All three enter at slope 2 as eqs. 46–48 predict; the dose at which a
  term leaves the 2 ± 0.3 band is the dose above which the certificate's linearization stops being trustworthy for
  that channel."
* **today vs after the run:** **renders complete today**, all ten panels, from free data alone: `cc` and the total are
  exact and final, `zz` and `zc` are the row surrogates with `style.PROVISIONAL` suffixes, and
  `local_slope`/`breakdown` run on whatever series they are given. This is the headline figure and it can be drafted,
  captioned and sized against real axes now; the overnight run replaces two of four series in place. Expect the
  surrogate `zz`/`zc` slopes to be *close* to the measured ones at small dose (both are `O(θ²)`) and to diverge past
  the knee — the figure will show that as a change in where the vertical `dc_star` ticks sit, which is itself worth
  checking against the provisional PDF.

### T1 `residual_dominance` — main table

* module `plotting/residual_dominance.py`, `def table(residuals, context_map, frames, out)` → `out/residual_dominance.tex`
  (booktabs, `\small`, single column)
* rows: the five families, plus an `all` row (median over the 25 family × frame cells)
* columns: family | `θ*` in the family's own dose units | `‖Δc‖_F` at `θ*` | share of the endpoint error at `θ*`, as
  median [min–max] over the five frames, for **context map** (sibling), `e^cc`, `e^zz`, `e^zc` | `Σ‖·‖ / ‖total‖` |
  `ρ` at `θ*`
* shares are norm shares `‖ΠE^a_N‖ / Σ_b ‖ΠE^b_N‖` of a decomposition whose parts are **not orthogonal**; the
  `Σ‖·‖/‖total‖` column reports the cancellation (≥ 1, = 1 iff the parts are aligned) so the reader can see how much
  the shares over-count. Say this in the caption; do not hide it.
* caption: "At the edge of the certified regime: where the deviation of the executed chunk is born, per perturbation
  family, as the share of the endpoint error contributed by the image → context map, by context curvature, by state
  curvature and by their interaction, at each family's breakdown dose `θ*`, median [range] over five study frames."
* operating point `θ*` = `min` over the four terms of their breakdown doses, from F2's estimator — the dose at which
  the *first* channel leaves its predicted order, which is precisely where the certificate's linearization first fails.
* **today vs after the run:** the table **typesets today** with every row present: `θ*`, `‖Δc‖_F`, `e^cc` and the
  totals are final; `e^zz` and `e^zc` shares come from the row surrogates and their cells are footnoted `†`
  (`\footnotesize † surrogate from the nested ablation, pending the residual run`); the **context-map column and the
  cancellation column are `--`** until the sibling's `context_map.json` and the measured terms exist. The column
  layout, the `\footnotesize` rules and the caption do not change; the `†` marks and the `--` disappear when
  `source` says `measured`. This lets §5.3's prose be written against the real magnitudes now.

### A1 `flow_residual_steps_all` — appendix

`plotting/flow_residual_steps.py::plot_all`, figsize `(TEXTW, 3.2)`, `2 × 5`, all five families at their
`RESIDUAL_PICKS` dose; row 1 = local `rms ‖Π e^·_k‖`, row 2 = single-step footprint `rms ‖Π T_{N,k+1} e^·_k‖`; axes,
series, legend as F1. Caption: "Local magnitude against endpoint footprint, all five families."
**Today vs after:** both rows are `style.pending` today (nothing local exists on disk); the module runs and the PDF
exists, stamped provisional. This figure is the one that is genuinely empty until the run, and it is in the appendix
for exactly that reason.

### A2 `flow_residual_checks` — appendix

`plotting/flow_residual_checks.py`, figsize `(TEXTW, 1.9)`, `1 × 3`, shared log x = `dc_fro`, log y = relative error.
Panels: (a) reconstruction `‖Π(e^zz+e^cc+e^zc) − Πe_k‖ / rms‖Πe_k‖` (S1); (b) `ΠE^cc` against the free
`Π(δ̂²−δ̂¹)` (S2); (c) the footprint rms at `n = 128` against the split rms at `n = 512` (S8). Points coloured by `FAMILY_COLOR` and shaped by
`FAMILY_MARKER`; one legend of five family entries with `FAMILY_LABEL`. Caption: "Numerical checks of the split: the
three terms reconstruct the tested one-step residual, the measured context-curvature accumulation reproduces the
stored row-2 minus row-1 gap, and 128 draws suffice."
**Today vs after:** all three panels are `style.pending`; every check compares measured against stored and there is
nothing measured yet. It is the first figure to inspect the morning after the run.

### A3 `flow_residual_rows` — appendix

`plotting/flow_residual_rows.py`, figsize `(TEXTW, 2.0)`, `1 × 3`, one panel per nested-row gap, x = `k`, y = log
action units, one line per family (colour + `FAMILY_MARKER` + legend label). Panel 1: `Π(δ̂²_k − δ̂¹_k)` and `ΠE^cc_k`
overplotted — they coincide. Panel 2: `Π(δ̂³_k − δ̂²_k)` against `ΠE^zc_k`. Panel 3: `Π(δ_k − δ̂³_k)` against
`ΠE^zz_k`. Caption: "The README's nested ablations against the per-step split: only the row 1 → row 2 gap is exactly a
propagated residual term; the other two are accumulated surrogates."
**Today vs after:** panel 1 renders today but is tautological (today `ΠE^cc` *is* `Π(δ̂²−δ̂¹)`), so it is stamped and
annotated `identity by construction until measured`; panels 2 and 3 plot the surrogate alone today with the measured
companion `pending`. After the run all three panels carry two curves and panel 1 becomes a real check. This figure is
the one that quantifies how wrong the "rows 1/2/3 already do this" intuition is, so it cannot be written before the
run — and the spec should not pretend otherwise.

### A4 `residual_dominance` bars — appendix

`plotting/residual_dominance.py::plot`, figsize `(TEXTW, 2.3)`, one panel, 25 stacked bars (5 frames grouped inside
each of 5 families), y = share of the endpoint error (linear, 0–1). The four stack segments use the existing neutrals
`INK`, `MUTED`, `FAINT`, `GRID` — no invented hue and colourblind-safe by construction — while family identity is the
grouped x tick label. Legend: four segment entries. Caption: "The table's shares, per study frame."
**Today vs after:** renders today as three-segment bars (`cc` real, `zz`/`zc` surrogate) that sum to 1 with the
context-map segment absent and the legend entry suffixed; the stamp marks it provisional. After the run and the
sibling's hand-off the fourth segment appears. Segment order, colours and legend are fixed.

---

## 6. Main paper vs `figures/appendix/`

**Main (§5.3): F1, F2, T1.** Two figures and a table is the right budget for one subsection. F2 is the headline (Q3),
F1 is the mechanism that makes F2 readable (Q2), T1 is the one-line answer (Q4) and is the only display that can carry
the sibling's column, `θ*` in each family's own units, and `ρ` at once — three things a stacked bar cannot. The bar
version is kept in the appendix for readers who want the per-frame spread at a glance, so the honest comparison
(table vs figure) is resolved by *publishing both* with the table in front.

**Appendix (`figures/appendix/`): A1, A2, A3, A4.** A1 and A3 are completeness, A2 is numerics, A4 is the visual twin
of T1.

**The split is also the right one for the drafting order.** Of the three main-paper displays, F2 renders complete
today and T1 typesets today with two footnoted columns (§5.0), so §5.3's argument, layout and page budget can be
settled before the GPU night; only F1's second row and the four appendix displays wait. A section whose headline
figure cannot be drawn until the last run would be the wrong section to put in the main paper at this point in the
cycle, and this one is not that.

**Triage of the two existing figures that overlap this territory:**

* `flow_steps` (2 × 3, `plotting/flow_steps.py`) — **stays in the main paper, unchanged in content, trimmed to
  1 × 3.** It is the certificate's own figure (true vs first-order vs accumulated residual) and belongs to the bound
  sections, not to §4.4; but its two dose rows now duplicate what F2 says far better across eight doses, so keep the
  large-dose row only and move the full 2 × 3 to `figures/appendix/`. That trim is what pays for F1. It requires no
  new measurement, only `PICKS` reduced to one id per family in the plotting module.
* `summary_first_order` (`plotting/summary_frames.py::first_order`) — **moves to `figures/appendix/`.** Its three
  panels are the row-1/2/3 ratios `B̂/W₂` across frames; panels 2 and 3 are exactly the nested-ablation gaps that
  §2.3 shows to be accumulated surrogates, and T1 now reports the same information mechanistically, per term, with the
  context map included. Keep it in the appendix as the cross-frame `ρ` sanity view; do not spend a main-paper slot on
  it twice. `summary_dose_observation` and `summary_patch_scores` are untouched by this spec.

---

## 7. Sanity checks

Each is a test in `tests/`, and (S1, S2, S8) also an appendix panel in A2. Storage is float32, so relative tolerances
are quoted against that, not against float64.

| id | check | tolerance |
|---|---|---|
| S1 | `e^zz_k + e^cc_k + e^zc_k` reconstructs `one_step_residual(δ, j_delta, j_dc)` — the repo's tested numpy reference — at every `k`, every condition | `max_k ‖Π(Σ − e_k)‖ / rms‖Πe_k‖ ≤ 1e-5` |
| S2 | `Π E^cc_k` (new GPU pass) equals `Π(δ̂²_k − δ̂¹_k)` (existing `flow_steps` run), every `k`, every shared condition | `≤ 1e-4` relative |
| S3 | `Π(E^zz + E^cc + E^zc)_N` equals the stored row-1 accumulated residual `Π(δ_N − δ̂¹_N)` | `≤ 1e-4` relative |
| S4 | per family, the three smallest doses give a log–log slope of `‖ΠE^a_N‖` vs `‖Δc‖_F` of `2 ± 0.25`; and vs each term's own product (`‖Πδ‖²`, `‖Πδ‖‖Δc‖_F`, `‖Δc‖_F²`) a slope of `1 ± 0.15` | as stated |
| S5 | the `brightness_0` condition (`o' = o` bitwise) gives `dc_fro = 0` and every residual array **exactly** `0.0` | bitwise |
| S6 | `e^zz_0 = e^zc_0 = 0` exactly (`δ_0 = 0`, `z'_0 = z_0`), and `e_0 = e^cc_0` | bitwise |
| S7 | `propagate` agrees with dense `jacobian_products` on a 4-dim toy linear-quadratic map | `1e-12` (float64 CPU) |
| S8 | picks at `n = 128` vs the full `n = 512`: every reported rms agrees (justifies `--footprint-draws 128`) | `≤ 5 %` |
| S9 | the residual stage's recomputed perturbed trajectory `Π z'_k` equals the stored `z_prime` of `results/flow_steps` | **bitwise** |

S9 is what licenses the separate stage over a fused rerun (§2.4): it proves the two runs describe the same perturbed
trajectory, so the residual split and the certificate cannot drift apart. Assert it inside the stage itself, on the
first condition of each frame, and fail the run loudly — a mismatch means the checkpoint, the seed, the batch or the
determinism flags moved.

S2 is the load-bearing one: it validates the entire new pass — the jvp tangents, the accumulation recursion, the sign
of `dt`, the truncation boundary — against numbers produced by different code, at zero GPU cost, on every condition
the two runs share. Run it before any figure is drawn. S4 failing at *large* dose is the result, not a bug; S4 is
asserted only on the three smallest doses of each family.

---

## 8. Handoff to the sibling (image → context) agent

Their decomposition `φ_k = J^c_k J_VLM Δo + J^c_k e_c + e^cc_k` and this spec's split share one term and one operator.

**What this spec hands them.**

1. **`e^cc_k` and `E^cc_k` are ours, and `flow_residuals.json` is their single source of truth.** They must not
   re-measure context curvature: `e^cc_k = φ_k − J^c_k Δc` per step in `results/flow_residuals/<frame>/<id>.npz:e_cc`,
   its endpoint attribution `‖Π E^cc_N‖` in `flow_residuals.json → endpoint.E_cc`, and — for free, no GPU — the same
   quantity at every `k` from `Π(δ̂²_k − δ̂¹_k)` of the existing `flow_steps` run (§2.3; we also publish it as
   `endpoint.E_cc_free` as the cross-check).
2. **`j_dc = J^c_k Δc`**, per step, in `<id>.npz`. Because `J^c_k Δc = J^c_k Δĉ + J^c_k e_c`, they need to measure only
   **one** of their two first-order pieces and get the other by difference — one jvp per step saved on their side.
3. **`frame_analysis/flow_residuals.propagate(policy, c, z, x, k0, k1)`** — the jvp-only transport operator, so their
   `Π Σ_k T_{N,k+1} J^c_k e_c` is propagated through the *same* clean Jacobians, at the same clean states from the same
   `clean.npz`, with no dense Jacobian. Any divergence in this operator would silently break T1's shares.
4. The storage/firewall conventions of §3 and the condition set `conditions.FLOW_RESIDUALS` / `RESIDUAL_PICKS`.

**What this spec needs from them.**

1. `‖Π Σ_k T_{N,k+1} J^c_k e_c‖`, rms over draws, **per condition of `FLOW_RESIDUALS`, per frame**, on the same 512
   draws of the seed-2 stream at the same `--batch 16` — the context-map column of T1 and the fourth stack segment of
   A4. Delivered as `data/figures/context_map.json` with matching `frames → <condition id>` keys.
2. Their breakdown dose for that term, computed with `flow_deviation.local_slope` / `breakdown` (ours), so `θ*` in T1
   is defined identically for all four channels.
3. Confirmation of the firewall's directory and header key, so both trees agree (§3.1).

**Agreed boundary.** They own everything up to and including `Δc`; we own everything that happens to `Δc` inside the
sampler. `e^cc_k` sits exactly on the boundary and is measured **once, by us**, because closing it costs us one jvp we
already make for `e^zz`, and because its endpoint accumulation is free from rows 1 and 2.

---

## 9. Cost estimate

Calibration: `run_flow_steps` is ≈ 90 s per condition at `n = 512` (module docstring; 53 `FLOW_STEPS` conditions ≈ 80
min/frame, matching the README). Per condition it does `N × (3 jvp + 1 forward)` = 70 forward-equivalents at
`jvp ≈ 2 ×` a forward ⇒ **1 forward-equivalent ≈ 1.29 s at 512 draws, ≈ 0.32 s at 128 draws.** These are estimates;
the first run should print a measured per-condition time and this table should be corrected from it.

| measurement | source | cost |
|---|---|---|
| `φ_k`, `δ_k`, `Πδ̂^{1,2,3}_k`, row-1 accumulated residual, `W₂`, all dose norms | existing `results/` | **free**, CPU |
| `Π E^cc_k`, `Π E^cc_N` and the `zz`/`zc` surrogates, **all 53 conditions × 5 frames** | `δ̂²−δ̂¹`, `δ̂³−δ̂²`, `δ−δ̂³` (§2.3) | **free**, CPU, < 1 s — this is what renders the figures today |
| split + accumulations: `e^{zz,cc,zc}_k`, `j_delta`, `j_dc`, `E^{zz,cc,zc}_k` | new GPU, `n = 512` | 120 fwd-eq/condition ⇒ **≈ 155 s** |
| the grid | 54 conditions/frame | **≈ 2.3 h/frame ⇒ 11.5 h for 5 frames** |
| per-step endpoint footprints `Π T_{N,k+1} e^a_k` (`O(N²)`, 117 jvps) | `--footprint-draws 128`, full grid, 5 frames | +75 s/condition ⇒ **≈ 1.1 h total** |
| collect + figures | CPU | **< 1 min** |
| **total new GPU** | | **≈ 12.6 h on an RTX 5090**, ≈ 14.5 h with contingency — two tmux nights, or one if the frames are split across a second GPU |

Variants, priced honestly rather than offered as a menu: `--footprint-draws 512` (full draws for the `O(N²)` arrays)
adds **+2.5 h** and buys nothing S8 does not already certify — run it only if S8 fails. Fusing into `perturbed_run`
instead would cost **≈ 17 h** and rewrite the certificate run (§2.4). Disk: **≈ 18 GB** under `results/`.

**Order of operations for the night.** Run frames in `FLOW_STEP_PICKS`-first order exactly as `run_flow_steps` does,
and within a frame run `RESIDUAL_ZERO` and the five `RESIDUAL_PICKS` first: S5, S6, S9 and S2 then fire within the
first ten minutes on real data, and a mistake costs ten minutes rather than a night. The stage is resumable per
condition (`done()` on the npz keys), so a partial night still advances every figure.

**Acceleration worth one benchmark, not a redesign.** The five jvps of §2.5 share the primal `(c, z_k)` and differ
only in their tangent; stacking them along the model's batch dimension (16 is far below saturation for the action
expert with a cached prefix) should recover 1.5–2 × of wall clock, at the cost of replicating the context to the
stacked batch. Measure it on one condition before the night starts; if it holds, the bill is one night, not two.
