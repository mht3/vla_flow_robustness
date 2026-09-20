# Experiments I and II: the a-priori bound and probabilistic region coverage

Design spec for two experiments of the ICLR 2027 submission, plus the design (no runs) of the downstream-success
experiment. Repo: `vla_flow_robustness`, checkpoint `lerobot/pi05_libero_finetuned`, five study frames.

Scope owned here: the **a-priori** side of the bound (first-order term + slack S, the resulting B, the region mass
bound) and everything Experiment II touches. The **a-posteriori** anatomy (true Δc, z'_k, φ_k, rows 2/3, the
measured residual, ρ = B/W₂ for the a-posteriori B) is owned by two other agents; §2.6 lists exactly what this
design consumes from them.

All numbers quoted below were computed from the existing `data/figures/pi05_libero_finetuned/<frame>/*.json`
during this design pass (265 conditions = 5 frames × 53), so the spec's claims about tightness and coverage are
measured, not guessed.

---

## 1. Scientific questions

| # | Question | Paper section | Experiment |
|---|---|---|---|
| Q1 | Does a bound computed **without running the perturbed sampler** track the measured action shift, and how loose is it? | 4.2 | I |
| Q2 | Where does the looseness come from — the first-order term, the slack, or the Minkowski split — and how does it accumulate along the N = 10 Euler steps? | 4.2 | I |
| Q3 | Does the bound's quality hold across frames, perturbation families (including the two new patch families) and two decades of dose, or is it a single-frame artefact? | 4.3 | I |
| Q4 | Given a clean-calibrated action region A, how much perturbed mass Q(A) survives, and how does the a-priori lower bound Q_B(A) compare with the Monte-Carlo estimate and its Clopper–Pearson lower bound? | 5.1 | II |
| Q5 | How does the answer move with the region size (target coverage 0.80 → 0.99), and in what dose regime is the bound non-vacuous at all? | 5.2 | II |
| Q6 | Is the action-distribution consistency criterion predictive of rollout success degradation — and where does the analogy stop? | 5.4 | III (design only) |

Q1–Q3 are Experiment I, Q4–Q5 Experiment II, Q6 Experiment III. §5.3 (owned elsewhere) is the a-posteriori
decomposition; this spec supplies it with nothing and takes the measured residual from it as a calibration target.

### 1.1 The two theory gaps, stated as the paper will state them

**Gap 1 — no a-priori slack.** Today `flow_deviation.bound()` returns
`B = rms(Π δ̂_N) + rms(Π(δ_N − δ̂_N))`. The second term is measured from the perturbed rollout, so B is a
*post-hoc decomposition of a measured quantity*, not a certificate. A certificate needs
S ≥ (E‖Σ_ℓ T_{N,ℓ+1} e_ℓ‖²)^{1/2} computable from clean-side quantities and ‖Δc‖ alone. §4.1 states the
conditional theorem; §4.2 uses a **calibrated placeholder** S and says so in every caption.

**Gap 2 — no probabilistic bound beyond Wasserstein–Markov.** `region.wasserstein_mass_bound` (max_ε
[P(A_{−ε}) − B²/ε²]₊) stays as the placeholder. Measured fact the paper must report: with *today's a-posteriori*
B it is non-vacuous in only 5–14 of 53 conditions per frame (9/53 at `object_t5_step40`), because B ≳ R over most
of the dose range. Experiment II is therefore designed around the question *where* the bound bites, not around
the assumption that it always does.

### 1.2 What the paper may and may not claim about S

**May claim.**
- The conditional statement is a theorem: *if* S ≥ the true residual term, then W₂(P,Q) ≤ B = B̂ + S by Minkowski,
  and Q(A) ≥ Q_B(A) by Wasserstein–Markov. Only the antecedent is unproven.
- B is computable from the clean trajectory, the clean-side Jacobians and Δc, with no perturbed rollout. The
  firewall check of §7.4 is the evidence.
- S is a **calibrated envelope**: one dimensionless constant κ fitted as the 0.90 quantile of the required values
  on a single held-out frame (`object_t2_step25`, excluded from every headline number), then applied unchanged.
  Its measured held-out coverage — the fraction of the 212 remaining conditions where S ≥ the measured residual —
  is 93% for the mandated quadratic Grönwall form (§4.1), and the paper reports that number in the caption.
- The looseness is measured and reported: ρ = B/W₂ has median 13.5 over held-out conditions with the quadratic
  form (against median 2.0 for today's a-posteriori B). The paper says plainly that the placeholder costs an
  order of magnitude and that closing Gap 1 is the way to recover it.

**May not claim.** That B is a certificate, guarantee, or bound in any unconditional sense. That the coverage
transfers to unseen frames, checkpoints, perturbation families, or to ‖Δc‖ outside the calibrated range
(dc_fro ∈ [80, 4300] here). That Q_B(A) bounds anything about task success (§5.4). The words *certified*,
*guarantee* and *certificate* appear in §4.2/5.1/5.2 only inside the phrase "certified-style" or in a sentence
that immediately says it is not one.

**One further honesty item.** B as measured here is a-priori **with respect to the flow**, not with respect to
the VLM: it consumes the exact Δc = VLM(o') − VLM(o), one forward pass at o'. The threat model is therefore "a
named perturbation of a known frame". §4.2 states this in one sentence; the appendix quantifies the gap to the
stronger model with Δĉ = J_VLM Δo (§2.4).

---

## 2. Experiments

### 2.1 Quantities of Experiment I

Per frame × family × dose (265 conditions), at the endpoint k = N and at every Euler step k:

| # | Quantity | Symbol | A-priori? | Source |
|---|---|---|---|---|
| 1 | first-order term | B̂_k = (E‖Π δ̂_k‖²)^{1/2} | yes | stored `delta_hat_1` |
| 2 | placeholder slack | S_k | yes | `robustness_bound/slack.py`, §4.1 |
| 3 | a-priori bound | B_k = B̂_k + S_k | yes | derived |
| 4 | shared-noise paired RMS | (E‖Π δ_k‖²)^{1/2} | no | stored `z_prime` |
| 5 | empirical optimal-assignment W₂(P_k, Q_k) | Ŵ₂,k | no | new, free CPU (§2.5) |
| 6 | unpaired clean-vs-clean floor | — | n/a | endpoint: `dose["floor"]`; per step: split-half, §2.5 |
| 7 | measured accumulated residual | (E‖Π(δ_k − δ̂_k)‖²)^{1/2} | no | stored, **calibration target only** |

Row 1 is a-priori because δ̂ uses only the clean states, the clean Jacobians and Δc. Rows 4, 5, 7 are
a-posteriori; they appear in Experiment I only as the *comparison targets* — the question "does the bound track
the measured shift" has no content without them. The a-posteriori agents own their *decomposition* (rows 2/3 of
the README table, φ_k, the residual anatomy); this spec plots the measured shift as a single reference series and
never decomposes it.

**Division of labour, stated for the paper:** §4.2 (mine) = "B versus what actually happened". §5.3 (theirs) =
"why the first-order term misses". The measured residual crosses the line once, as κ's calibration target, and
that crossing is declared in the caption of the appendix calibration figure.

### 2.2 The measured facts this design already rests on

Computed during design from existing data; the spec's figures will re-derive them.

1. **The shared-noise pairing is essentially optimal.** paired RMS / Ŵ₂ ∈ [1.0000, 1.0118] over all 260 nonzero
   conditions, median 1.0000. So Ŵ₂ ≤ paired RMS holds with almost no slack, and Experiment I can plot one
   measured series with the other as a thin reference.
2. **Half the dose grid sits under the sampling floor.** 5–31 of 52 conditions per frame have Ŵ₂ below the
   clean-vs-clean floor (floor ∈ [0.198, 0.365] action units at 1024 draws). Any claim of the form "B ≥ W₂" is
   untestable there; the figures must show the floor, and the coverage statistics of §4.3 are reported both
   pooled and restricted to conditions above the floor.
3. **The accumulated residual is not second order at the measured dose sizes.** Fitting d log(residual) /
   d log(first order) per frame × family gives slopes in [0.82, 2.37], median 1.16 — i.e. the residual grows
   roughly *linearly* with the first-order term, not quadratically. Consequence: a genuinely quadratic slack
   calibrated at the small end is loose at the large end by an order of magnitude. This is a finding, it goes in
   §4.2, and it is the strongest available argument that Gap 1 needs a real theorem rather than a tighter fit.
4. **The mass bound is mostly vacuous.** See §1.1.

### 2.3 New GPU work

The full rerun is approved and runs overnight after the code lands. Three additions, all on the a-priori side.

| Stage | What it adds | Why it cannot be free | Runtime (RTX 5090) |
|---|---|---|---|
| `run_state_gain` (new) | clean-side state-Jacobian gain ĝ_k = (E‖J^z_k ξ‖² / E‖ξ‖²)^{1/2}, k = 0..N−1, over isotropic probes ξ and over the realized δ̂ direction | needs JVPs at the clean states that nothing stores | 4 probes × 10 steps × 512 draws ≈ **1.5 min/frame**, 8 min for 5 |
| `run_flow_steps` **+ drive norms** | per step, rms‖Π J^c_k Δc‖ — the a-priori forcing magnitude F_k, today only estimable as (B̂_{k+1} − ĝ_k B̂_k)₊ | one extra JVP per step with tangent (0, Δc) | +~25% on the perturbed run |
| `run_flow_steps` **+ Δĉ row** | δ̂ recursion driven by Δĉ = J_VLM Δo instead of Δc, and rms‖Π J^c_k Δĉ‖ | one VLM JVP per condition + one extra δ̂ chain | +~35% on the perturbed run |

Per-condition cost goes from ~90 s to ~145 s; 265 conditions ≈ **10.7 h**. `--no-dc-hat` drops it to ~8.3 h.
Add `run_state_gain` (8 min). `run_clouds`, `run_fields`, `run_calibration`, `run_patch_jacobian` are **not**
rerun — their outputs are unchanged by this design.

### 2.4 Δĉ = J_VLM Δo: needed, and how

**Decision: Experiment I's headline B uses the exact Δc, with the threat model stated in one sentence; Δĉ is
computed for every condition in the rerun and used for an appendix figure that quantifies the VLM-linearization
gap.** Reasons: (a) the exact Δc is already stored and free, and row 1 already linearizes ψ in c, so using exact
Δc isolates the flow-side linearization, which is the paper's subject; (b) the stronger threat model ("all o'
with ‖Δo‖ ≤ ε") needs not only Δĉ but a ball in context space and an operator-norm bound on J^c — that is a
second theorem, out of scope; (c) the cost of Δĉ is modest enough to include anyway, and an ICLR reviewer will
ask for it.

Implementation: `torch.func.jvp` through `frame_context` with tangent Δo, at batch 1, reusing the machinery that
`Policy.velocity_jvp` already uses. Risk: forward-mode through the frozen PaliGemma prefix roughly doubles
activation memory for 561 tokens; if it does not fit, fall back to the central difference
Δĉ ≈ [VLM(o + hΔo) − VLM(o − hΔo)] / (2h) with h chosen so h‖Δo‖ sits in the linear range (h ≈ 0.05/‖Δo‖ in
image units), two extra prefix forwards per condition, ~3 s. Both variants are a-priori under "known Δo"; both
record `dc_hat_mode` in the run metadata.

### 2.5 Free CPU work (renders **today** from existing `results/`)

- **Per-step optimal-assignment W₂(P_k, Q_k).** `transport.w2_trajectory`: 11 assignments of 512 × 512 per
  condition. 265 conditions × 11 ≈ 2900 `linear_sum_assignment` calls ≈ 1–2 min total.
- **Per-step floor.** No second clean seed exists per step, so the floor per step is the split-half
  W₂ between the two halves of the 512 clean draws (n = 256). Labelled "split-half floor (n = 256)" and drawn
  faint; the endpoint panel keeps `dose["floor"]` (n = 1024) as the primary floor.
- **Placeholder slack and B** for every condition, from the stored `delta_hat_1` trajectories, with ĝ_k = 1 today
  and the measured ĝ_k after the rerun.
- **κ calibration** on `object_t2_step25`.
- **Region sweep** at target coverages 0.80/0.90/0.95/0.99 from the existing 4096 calibration draws. All four
  ranks are feasible at n = 2048, α = 0.003 (k = 1688/1881/1973/2040) — verified.
- **Q(A), Q_cp, Q_B(A), Q_B̂(A)** for every condition × coverage from the stored final chunks.

### 2.6 What this design needs from the a-posteriori agents

1. `delta_hat_2`, `delta_hat_3`, `z_prime`, `v_prime` to stay in the **same conditions and draw order** so the
   measured series can be joined to the a-priori ones by condition id.
2. The measured accumulated residual per step in `aposteriori.json` under the key `residual`, unchanged in
   definition. It is κ's calibration target and the slack-coverage statistic's ground truth.
3. Agreement that `flow_steps.json` / `probability_mass.json` are retired in favour of the split
   `apriori.json` / `aposteriori.json` / `region.json` (§3), with one transition commit that writes both.

---

### 2.7 Experiment III (downstream success)

Defined in §5.9 together with its figure, because it is design-only this session. Its GPU cost, 6.7 h on a
separate night, is listed in §8 and is **not** part of the ~10.9 h of Experiments I and II.

---

## 3. Data schema and the a-priori / a-posteriori firewall

### 3.1 `results/<model>/<frame>/` (GPU outputs)

```
apriori/
  run.json              n, batch, checkpoint, frame, dc_hat_mode, code sha
  conditions.json       per id: op, level, family, theta, du_norm, du_rel,
                        dc_fro, dc_fro_rel, dc_op, dc_hat_fro, dc_hat_fro_rel, directions_sha1
  clean.npz             z [N+1, n, 50, 32], v [N, n, 50, 32]      (clean rollout: a-priori)
  gain.npz              g_iso [N], g_delta [N], probes, seed      (run_state_gain)
  <id>.npz              delta_hat_1     [N+1, n, 50, 7]
                        drive_norm      [N]      rms||Pi J^c_k Delta c||
                        delta_hat_1_hat [N+1, n, 50, 7]           (Delta c-hat row; --no-dc-hat omits)
                        drive_hat_norm  [N]
aposteriori/
  <id>.npz              z_prime, v_prime, delta_hat_2, delta_hat_3   [*, n, 50, 7]
calibration/clean.npz   z [4096, 50, 7]                              (clean only: a-priori)
patches/, dose/, fields/                                             (unchanged)
```

`delta_hat_2` and `delta_hat_3` are a-posteriori because they consume φ_k = ψ_k(z_k|c') − ψ_k(z_k|c), which needs
the perturbed velocity. `delta_hat_1` and `delta_hat_1_hat` are a-priori. `clean.npz` is a-priori and is read by
both paths.

**Migration without GPU:** `scripts/split_flow_steps.py` rewrites today's `flow_steps/<id>.npz` into
`apriori/<id>.npz` + `aposteriori/<id>.npz` (drive norms absent until the rerun), ~2 min CPU for 5 frames. Every
figure therefore renders today from the split tree.

### 3.2 `data/figures/<model>/<frame>/` (compact)

`apriori.json`
```json
{"slack_model": "gronwall", "kappa": 6.216, "kappa_source": "object_t2_step25 q0.90 @ 2026-09-19",
 "gain": {"mode": "unit", "g": [1.0, ...]},
 "forcing": {"mode": "estimated"},
 "rows": [{"id": "brightness_0.4", "family": "brightness", "theta": 0.4,
           "du_norm": 176.8, "du_rel": 0.815, "dc_fro": 733.8, "dc_op": 444.4,
           "first_order": [B_0 ... B_N], "forcing": [F_0 ... F_{N-1}],
           "slack": [S_0 ... S_N], "B": [B_0 ... B_N],
           "first_order_hat": [...], "B_hat": [...]}]}
```
`gain.mode` is `"unit"` today and `"measured"` after `run_state_gain`; `forcing.mode` is `"estimated"` today and
`"measured"` after the rerun. Both strings are printed in the appendix calibration figure's caption and nowhere
else, so main-paper captions stay true across the transition.

`aposteriori.json`
```json
{"floor": 0.2534, "floor_split_half": [f_0 ... f_N],
 "rows": [{"id": "...", "family": "...", "theta": 0.4,
           "paired_rms": [...], "w2_step": [...], "w2": 0.357, "residual": [...],
           "rows_23": {"2": {...}, "3": {...}}}]}
```

`region.json`
```json
{"n_calibration": 2048, "alpha": 0.003, "mass_alpha": 0.05, "n": 512, "mass_model": "wasserstein_markov",
 "regions": [{"coverage": 0.9, "k": 1881, "R": 0.4771, "P_A_heldout": 0.893}, ...],
 "rows": [{"id": "...", "family": "...", "theta": 0.4, "du_norm": 176.8, "coverage": 0.9,
           "Q": 0.41, "Q_cp": 0.37, "Q_B": 0.0, "Q_B_hat": 0.0, "Q_envelope_hat": 0.31, "B": 1.52}]}
```

`dose.json`, `dose_clouds.npz`, `flow_fields.npz`, `patch_heatmaps.npz`, `camera_inputs/` unchanged.
`flow_steps.json` and `probability_mass.json` are written for one transition commit, then removed.

### 3.3 The firewall check

`tests/test_firewall.py::test_apriori_runs_without_perturbed_arrays`:

1. copy a frame's `results/` into a tmp tree, then `shutil.rmtree(tmp/"aposteriori")`;
2. run `collect_apriori.main(["--results", tmp, "--out", tmp_out])` and assert `apriori.json` is written with the
   full condition list and finite `B`;
3. assert, by `unittest.mock.patch` on `numpy.load`, that no path containing `aposteriori` was opened;
4. run `make_figures --apriori-only` and assert `bound_dose_apriori.pdf` exists (the B-only variant, drawn
   without the measured series).

`collect_apriori.py` imports nothing from `collect_aposteriori.py`; a lint rule is unnecessary because the import
graph is checked by step 3.

---

## 4. Code changes

Style: module docstring states the identity the module implements; short numpy functions; no classes.

### 4.1 `src/vla_flow_robustness/robustness_bound/slack.py` (new) — **the seam**

```python
"""An a-priori upper bound S_k on the residual term (E||sum_l T_{k,l+1} e_l||^2)^(1/2) of the recursion
delta_{k+1} = J^z_k delta_k + J^c_k Delta c + e_k, from clean-side quantities and ||Delta c|| only.

With D_k = (E||Pi delta_hat_k||^2)^(1/2) the first-order magnitude, F_k = (E||Pi J^c_k Delta c||^2)^(1/2) the
forcing magnitude injected at step k, and g_k a clean-side state-Jacobian gain, the Gronwall recursion

    S_0 = 0,    S_{k+1} = g_k S_k + C_k,    C_k = kappa (D_k + F_k)^2

bounds the accumulation if the one-step remainder obeys ||e_k|| <= kappa (||delta_k|| + ||J^c_k Delta c||)^2 and
||J^z_k|| <= g_k. NEITHER hypothesis is proved here: kappa is CALIBRATED (scripts/fit_slack.py) as a quantile of
the values required on one held-out frame, and g_k is an RMS gain over isotropic probes, which under-estimates
the operator norm. S is therefore an empirical envelope, not a certificate; see the paper's section 4.2.

The real theorem drops in as one entry of MODELS with the same signature; every figure and every stored row
records `slack_model`, so captions stay true.
"""

KAPPA = 6.216                    # object_t2_step25, q0.90, gain "unit", forcing "estimated"
SLACK_MODEL = "gronwall"

def forcing_from_first_order(first_order, gain):
    """F_k = (D_{k+1} - g_k D_k)_+, the a-priori forcing magnitude when only D is stored (gain model exact)."""

def gronwall(first_order, forcing, gain, kappa=KAPPA):
    """S_0 = 0, S_{k+1} = g_k S_k + kappa (D_k + F_k)^2. Returns S [N+1]."""

def quadratic(first_order, forcing, gain, kappa):
    """S_k = kappa D_k^2: the non-recursive comparison of the appendix. `forcing` and `gain` are unused."""

MODELS = {"gronwall": gronwall, "quadratic": quadratic}

def slack_trajectory(first_order, forcing=None, gain=None, model=SLACK_MODEL, kappa=KAPPA):
    """Dispatch on MODELS; unit gain and estimated forcing when they are not supplied."""

def apriori_bound(first_order, forcing=None, gain=None, model=SLACK_MODEL, kappa=KAPPA):
    """B_k = D_k + S_k (Minkowski). Returns dict(first_order=D, slack=S, B=D+S, model=model, kappa=kappa)."""
```

Zero-perturbation behaviour is structural: Δc = 0 ⇒ D ≡ 0 ⇒ F ≡ 0 ⇒ S ≡ 0 ⇒ B = 0, for every model in `MODELS`.
The real theorem must preserve it, and §7.2 tests it.

### 4.2 `robustness_bound/flow_deviation.py` (edit)

- Rename `bound` → `posterior_bound`, same body, docstring gains one line: *"a-posteriori: the residual is
  measured from the perturbed pass. The a-priori counterpart is `slack.apriori_bound`."* Update the two call
  sites (`collect_figure_data`, tests).
- Add `def first_order_magnitude(delta_hat):` returning `[rms(delta_hat[k]) for k]` — used by both collectors so
  the two paths cannot drift.

### 4.3 `robustness_bound/region.py` (edit) — the second seam

```python
MASS_MODEL = "wasserstein_markov"
MASS_BOUNDS = {"wasserstein_markov": wasserstein_mass_bound}

def mass_bound(r_clean, R, B, model=MASS_MODEL):
    """Lower bound on Q(A) from W2(P,Q) <= B. The real probabilistic theorem drops in as a MASS_BOUNDS entry."""

def regions(calib, coverages, alpha):
    """clean_region for each target coverage, as a list of dicts with the held-out empirical P(A)."""
```
`wasserstein_mass_bound`, `clean_region`, `cp_lower`, `tolerance_rank`, `residual_envelope_bound` unchanged.

### 4.4 `robustness_bound/transport.py` (edit)

```python
def w2_trajectory(a, a_prime):
    """W2(P_k, Q_k) per flow step from clouds indexed [k, draw, coord]."""

def split_half_floor(a):
    """W2 between the two halves of one clean cloud: the finite-sample floor at n = len(a) // 2."""
```

### 4.5 `frame_analysis/state_gain.py` (new)

```python
"""g_k = (E||J^z_k xi||^2 / E||xi||^2)^(1/2) at the clean states, over isotropic tangents xi: the clean-side
amplification of the Euler recursion. An RMS gain under-estimates ||J^z_k||_op, so it calibrates, not certifies."""

@torch.no_grad()
def gain_trajectory(policy, c, z, probes=4, seed=7):
    """g_iso [N] over isotropic probes and g_delta [N] along a stored first-order direction, by velocity_jvp."""
```

### 4.6 `frame_analysis/context_jvp.py` (new)

```python
"""Delta c-hat = J_VLM Delta o, the first-order context change: the tangent of c = VLM(o) along Delta o, by
torch.func.jvp through frame_context (or a central difference when forward mode does not fit)."""

def context_tangent(policy, o, du, batch, mode="jvp", h=None):
    """Delta c-hat as a Context-shaped tangent, plus its Frobenius norm and the mode actually used."""
```

### 4.7 Scripts

| path | what | where it runs |
|---|---|---|
| `scripts/split_flow_steps.py` | today's `flow_steps/` → `apriori/` + `aposteriori/` | CPU, 2 min |
| `scripts/run_state_gain.py --out results/<..>/apriori` | writes `gain.npz` | GPU, 1.5 min/frame |
| `scripts/run_flow_steps.py` (edit) | `--dc-hat/--no-dc-hat`; writes `drive_norm`, `delta_hat_1_hat`, `drive_hat_norm` into `apriori/<id>.npz` and the perturbed arrays into `aposteriori/<id>.npz`; `conditions.json` gains `dc_hat_fro` | GPU |
| `scripts/fit_slack.py --data data/figures/<model> --frame object_t2_step25 --quantile 0.9` | writes `data/slack_calibration.json` (κ per model, per quantile, held-out coverage table) | CPU, seconds |
| `scripts/collect_apriori.py` | `apriori/` → `apriori.json`; never opens `aposteriori/` | CPU |
| `scripts/collect_aposteriori.py` | `aposteriori/` + `apriori/clean.npz` → `aposteriori.json` (paired RMS, W₂ per step, floors, residual) | CPU, 2 min |
| `scripts/collect_region.py` | `calibration/` + both trees → `region.json` for every target coverage | CPU |
| `scripts/make_figures.py` (edit) | new modules; `--apriori-only` flag for the firewall test | CPU |
| `scripts/make_summary.py` (edit) | adds `summary_bound_ratio` and Table 1 | CPU |
| `scripts/make_tables.py` (new) | Tables 1–3 as LaTeX `booktabs` into `figures/tables/` | CPU |
| `scripts/run_success.py` (new, **design only, not run**) | §6 | GPU |

`reproduce_frames.sh` gains `run_state_gain` in the cheap loop and replaces `collect_figure_data` with the three
collectors plus `fit_slack` between them.

---

## 5. Figure and table specs

House rules: matplotlib, `plotting/style.py`, `TEXTW = 5.5`, PDF + PNG through `style.save`, one module per
figure, `FAMILY_COLOR`/`FAMILY_MARKER`/`FAMILY_LABEL` wherever families are the series, `wrist_yaw` never
identified by colour alone (always its `^` marker and its legend label), no dual y-axis, legend whenever ≥ 2
series, recessive grid, no per-point numbers.

Where the series are *quantities* rather than families (the mass figures), the existing quantity palette
`INK`/`ORANGE`/`BLUE` from `probability_mass.py` is reused unchanged and the family is named in the panel title.

Every caption that mentions B carries the clause **"S is a calibrated envelope, not a certificate"**. The
placeholder/real status of each figure's *inputs* is tracked in `apriori.json`'s `gain.mode`/`forcing.mode`, not
in the main-paper captions, so no caption changes when the rerun lands.

### F1 `bound_dose` — main paper, §4.2 · replaces `dose_first_order`

- module `plotting/bound_dose.py`, `plot(apriori, aposteriori, out)`
- figsize `(TEXTW, 3.5)`, 2 × 3 grid, `sharey=True`, `wspace=0.16`, `hspace=0.5`; panels = the five families in
  `dose_first_order.PANELS` order, sixth cell `axis("off")` holds the legend
- x: the family's own dose, log, ticks from `dose_first_order.PANELS`, `minorticks_off`
- y: distance (action units), log, shared; label on the left column only
- series, per panel (family `f`):
  | series | style | legend |
  |---|---|---|
  | a-priori B = B̂ + S | `FAMILY_COLOR[f]`, solid `lw=1.7`, `FAMILY_MARKER[f]`, `ms=3.0` | `a-priori $B=\hat B+S$ (calibrated slack)` |
  | first-order term B̂ | `FAMILY_COLOR[f]`, dashed `(0,(4,1.6))`, `lw=1.1` | `first-order term $\hat B$` |
  | measured W₂ | `INK`, `ls=""`, `o`, `ms=2.8` | `measured $W_2(P,Q)$` |
  | paired RMS | `INK`, solid `lw=0.8`, `alpha=0.7` | `paired RMS (shared noise)` |
  | floor | `FAINT`, `ls=(0,(1,1.2))`, `lw=1.0` | `unpaired clean-vs-clean floor` |
- caption: *"The a-priori bound against the measured shift at `object_t5_step40`. B uses the first-order term
  plus the Grönwall placeholder slack S (κ calibrated on a held-out frame); S is a calibrated envelope, not a
  certificate. Below the clean-vs-clean floor the measured W₂ is sampling noise."*
- **today**: renders from `apriori/` (unit gain, estimated forcing) + `aposteriori/`. **after the rerun**: same
  module, same call, measured ĝ_k and measured F_k; the curves move, the figure does not.

### F2 `summary_bound_ratio` — main paper, §4.3 · replaces `summary_first_order` in the main body

- module `plotting/bound_ratio.py`, `plot(apriori_by_frame, aposteriori_by_frame, frames, out)` → `figures/<model>/summary/`
- figsize `(TEXTW, 2.5)`, 1 × 2, `wspace=0.26`
- panel (a): x = measured W₂ (log), y = ρ = B / W₂ (log); one point per condition; colour `FAMILY_COLOR`, marker
  `FRAME_MARKERS[frame]` (as `summary_frames` already does), `mec="white"`, `mew=0.3`, `ms=2.8`; horizontal
  `axhline(1, color=INK, lw=0.8)`; vertical `axvline(floor, color=FAINT, ls=(0,(1,1.2)))` at the median floor
- panel (b): x = measured accumulated residual (log), y = slack S (log); same markers; the diagonal S = residual
  as `INK lw=0.8`; points above it are covered. Panel title carries the held-out coverage percentage.
- legend: two blocks below the figure — five family entries (colour + `FAMILY_MARKER`, `FAMILY_LABEL`) and five
  frame entries (`MUTED` + frame marker, `summary_frames.frame_label`), `ncol=3`, `fontsize=6`
- caption: *"Bound quality over 5 frames × 5 families × 11–14 doses (265 conditions). (a) B exceeds the measured
  W₂ by a median factor of ρ; (b) the calibrated slack covers the measured residual in 93% of the 212 conditions
  outside the calibration frame. S is a calibrated envelope, not a certificate."*
- **today**: full figure from existing data. **after**: unchanged module; the caption's two numbers come from
  `make_tables.py` and are regenerated with the figure.

### F3 `region_mass` — main paper, §5.1 · replaces `probability_mass`

- module `plotting/region_mass.py`, `plot(region, out, coverage=0.9)`
- figsize `(TEXTW, 3.4)`, 2 × 3, `sharey=True`; five family panels, sixth cell = legend (as today)
- x: family dose, log, `dose_first_order.PANELS` ticks; y: % of chunks in A, **linear**, `ylim(-3, 103)`,
  ticks `[0, 25, 50, 75, 100]`
- series: Monte-Carlo Q(A) (`INK`, `o`, `lw=1.5`); Clopper–Pearson 95% lower (`INK`, dashed `(0,(3,1.5))`);
  Q_B(A) from the a-priori B (`ORANGE`, `D`, `lw=1.2`); Q_B̂(A) from B̂ alone (`ORANGE`, open `D`, dashed);
  clean P(A) reference (`FAINT`, dotted). The eq.-47 envelope moves to the appendix.
- a small grey band from y = 0 to y = 0 with the annotation `vacuous` is **not** drawn; instead each panel
  carries, at `(0.04, 0.06)` in axes coords, `fontsize=6.0`, `MUTED`: `non-vacuous: 3/11` — the count of doses
  where Q_B(A) > 0. This is the figure's most important number and it is not encodable as a line.
- caption: *"Perturbed mass in the clean region A (target coverage 0.90, confidence 0.997, radius R calibrated on
  held-out clean draws). The a-priori lower bound is non-vacuous only at the smallest doses; S is a calibrated
  envelope, not a certificate, so Q_B(A) is a certified-style bound conditional on the slack model."*
- **today**: full figure. **after**: identical module; Q_B(A) shifts (it will become *more* vacuous with measured
  gains if ĝ_k > 1) and the per-panel counts update automatically.

### F4 `region_size` — appendix, §5.2

- module `plotting/region_size.py`, `plot(region, out)`
- figsize `(TEXTW, 2.3)`, 1 × 3, `wspace=0.3`
- (a) x = target coverage (0.80/0.90/0.95/0.99, linear, categorical ticks), y = R (action units, linear); one
  line per frame, `FRAME_MARKERS`/`FRAME_STYLES`, `MUTED`
- (b) x = target coverage, y = held-out empirical P(A); the identity line as `INK lw=0.8` — the calibration
  sanity check as a figure
- (c) x = target coverage, y = fraction of conditions with Q_B(A) > 0; one line per family, `FAMILY_COLOR` +
  `FAMILY_MARKER` + `FAMILY_LABEL`
- caption: *"Region-size sensitivity. The tolerance-rank radius tracks its target coverage on held-out clean
  draws (b), and the dose range in which the bound is non-vacuous widens with R (c)."*

### F5 `bound_steps` — appendix, §4.2

- module `plotting/bound_steps.py`, `plot(apriori, aposteriori, out)`
- figsize `(TEXTW, 3.1)`, 2 × 3, same picks as `FLOW_STEP_PICKS` (two doses × three families)
- x = flow step k, ticks `[1, 4, 7, 10]`; y = action units, log
- series: B_k (`FAMILY_COLOR[f]`, solid `lw=1.6`), B̂_k (`FAMILY_COLOR[f]`, dashed), paired RMS_k (`INK`,
  `lw=1.8`), W₂(P_k,Q_k) (`INK`, `o`, `ms=2.4`, open), split-half floor per step (`FAINT`, dotted)
- per-panel annotation: the family/level label (as `flow_steps.level_label`) and `ρ_N = …`
- caption: *"The bound along the Euler recursion. B_k accumulates the placeholder slack with the clean-side gain;
  the measured W₂(P_k,Q_k) sits on the paired RMS from k ≈ 2 onward."*
- appendix rather than main because the a-posteriori `flow_steps` figure already carries the step-resolved story
  in §5.3; this one earns main-paper space only if that figure is cut.

### F6 `slack_calibration` — appendix, §4.2

- module `plotting/slack_calibration.py`, `plot(apriori_by_frame, aposteriori_by_frame, calibration, frames, out)`
- figsize `(TEXTW, 2.3)`, 1 × 2
- (a) x = first-order term B̂_N (log), y = measured residual (log), all 265 conditions, `FAMILY_COLOR` +
  frame marker; overlaid: the fitted slope (median 1.16) and the reference slopes 1 and 2 as `MUTED` guides —
  the figure that shows the residual is **not** second order at these dose sizes
- (b) x = calibration quantile q ∈ {0.75, 0.90, 0.95}, y (log) = held-out coverage and median ρ as two series
  (two separate line series on one log axis; **no dual axis** — ρ is plotted as a ratio and coverage as a
  fraction, both dimensionless), for the `gronwall` and `quadratic` models (solid vs dashed)
- caption: *"Calibrating κ. The measured residual grows with exponent ≈ 1.2 in the first-order term, so a
  quadratic envelope fitted at small doses is loose at large ones; the main-paper κ is the q = 0.90 value on the
  held-out frame `object_t2_step25`."*
- caption also states, once, in the appendix: *"this figure is the one place where an a-posteriori quantity (the
  measured residual) enters the a-priori construction, as κ's calibration target."*

### F7 `context_linearization` — appendix, §4.2

- module `plotting/context_linearization.py`, `plot(apriori, out)`
- figsize `(TEXTW * 0.6, 2.0)`, single panel; x = ‖Δo‖ (log), y = ‖Δĉ − Δc‖_F / ‖Δc‖_F (log); five families,
  `FAMILY_COLOR` + `FAMILY_MARKER` + `FAMILY_LABEL`
- caption: *"How far the VLM's context change is from its linearization. B in the main text uses the exact Δc;
  the stronger threat model would use Δĉ = J_VLM Δo, whose relative error is shown here."*
- **today**: cannot render (needs the rerun). `make_figures` skips it with a one-line notice when
  `dc_hat_fro` is absent — the only figure in this spec with that property, and it is an appendix figure.

### F8 `success_dose` — §5.4, design only (see §5.9)

### Table 1 `bound_quality` — main paper, §4.3

`scripts/make_tables.py`, LaTeX `booktabs`, one row per frame plus a pooled row.

Column template; every cell is generated by `make_tables.py`, the two rows below are the values measured during
this design pass with the gronwall model at q = 0.90, κ = 6.216, unit gain.

| frame | n | median ρ = B/W₂ | p90 ρ | median B̂/W₂ | slack coverage | non-vacuous Q_B |
|---|---|---|---|---|---|---|
| object_t5_step40 | 53 | 9.7 | 89 | gen. | 89% | gen. |
| … | | | | | | |
| pooled (held out) | 212 | 13.5 | 184 | gen. | 93% | gen. |

Footnote: κ from `object_t2_step25`, q = 0.90; that frame is excluded from the pooled row; ρ is reported both
pooled and restricted to conditions above the sampling floor.

### Table 2 `deployment_frontier` — main paper, §5.2

Per frame × family: the largest ‖Δo‖ at which Q_B(A) ≥ 0.5 at coverage 0.90 ("the certified-style consistency
frontier"), the measured Q(A) there, and the same at coverage 0.99. One row per family, one block per frame,
5 × 5 cells. Footnote: *"A is calibrated from the policy's own clean action distribution; crossing the frontier
says the action distribution has moved, not that the task fails."*

### Table 3 `slack_sensitivity` — appendix

κ, held-out coverage and median ρ for model ∈ {gronwall, quadratic} × q ∈ {0.75, 0.90, 0.95} × gain ∈ {unit,
measured}, and the same with the calibration frame rotated through all five frames (leave-one-frame-out). The
leave-one-out spread is the honest error bar on the coverage claim.

---

### 5.9 Experiment III — downstream success (paper §5.4, design only, nothing runs this session)

**Question.** Is the action-distribution consistency criterion predictive of rollout success degradation?

**Design.** Persistent perturbation: the chosen family and dose is applied to *both* camera images at *every*
control step of the episode, not only at the study frame. Patch families transfer the study frame's patch
location and worst direction, scaled to the same ‖Δo‖, to every step — this is a fixed, transferred adversarial
patch, and §5.4 defines it that way rather than implying a per-step attack.

- tasks: the tasks of two study frames, LIBERO-object t5 and LIBERO-spatial t0
- families: all five, including `patch_worst` and `patch_random`
- doses: three per family, chosen so the study-frame W₂ spans [below floor, ≈ R, ≫ R]
- episodes: 50 per (task, family, dose), fixed seeds from the paper's reset seed 1000; plus a clean arm
- total 16 conditions × 2 tasks × 50 = 1600 episodes ≈ **6.7 h** at ~15 s/episode — one overnight run,
  `scripts/run_success.py --out results/<model>/success`
- output `success.json`: per condition, successes/attempts, the Wilson and Clopper–Pearson intervals, and the
  study-frame join keys (`du_norm`, W₂, Q(A), Q_B(A))

**F8 `success_dose`** — main paper if the rollouts run, else cut (not an appendix figure: a half-powered success
plot is worse than none).
- module `plotting/success_dose.py`, `plot(success, region, out)`
- figsize `(TEXTW, 2.3)`, 1 × 2, `wspace=0.28`
- (a) x = ‖Δo‖ (log), y = success rate % (linear, 0–100); five families, `FAMILY_COLOR` + `FAMILY_MARKER` +
  `FAMILY_LABEL`; Clopper–Pearson 95% intervals as vertical bars in the family colour, `lw=0.8`, `alpha=0.7`;
  the clean success rate as a `FAINT` dotted `axhline`; one line style per task (`FRAME_STYLES[:2]`)
- (b) x = Q(A) at the study frame (linear, 0–100), y = success rate % (linear); one point per condition, same
  colours/markers; a `MUTED` LOWESS-free guide is **not** drawn — instead the panel reports Spearman ρ and its
  bootstrap CI as text at `(0.04, 0.96)`
- caption: *"Rollout success against perturbation size (a) and against the study-frame action-distribution
  consistency Q(A) (b). The region bound certifies (conditionally) that the action distribution stays near the
  clean one; it does not certify task success, and panel (b) is a correlation, not an implication."*

**Connection to the certificate, as §5.4 will state it.** A is calibrated from the policy's own clean action
distribution at a single frame; Q(A) is a statement about one chunk at one frame, while an episode compounds
~50 chunk decisions under a closed loop that can both amplify and correct a deviation. High Q(A) is therefore
neither necessary (a policy may recover from out-of-region chunks) nor sufficient (an in-region chunk sequence
may still fail) for success. What the experiment can establish is whether the criterion is *monotone* with
success over the measured dose range, which is what a practitioner would use it for: a cheap, rollout-free
screen for "this camera change has moved the policy's action distribution", with the failure modes named.

---

## 6. Triage of the existing figures

Main-paper budget assumed: 6 figures + 2 tables. "Mine" marks the ones this spec owns; the rest are triaged with
one line of reasoning as requested, and the a-posteriori agents own their final placement.

| existing figure | verdict | reasoning |
|---|---|---|
| `dose_response` | **appendix** | Four panels of per-family dose axes is a calibration detail; `dose_response_observation` says the same thing on one shared, physically meaningful axis. |
| `dose_response_observation` | **main** (unchanged) | The headline measurement: all five families, including the two new patch families, on one ‖Δo‖ axis. Earns its place as the figure the bound is then compared against. |
| `dose_response_context` | **appendix** | The ‖Δc‖ axis enters no measurement (README says so explicitly); as a main-paper panel it invites the misreading that ‖Δc‖_op is the bound's input. |
| `camera_inputs_{brightness,noise,patch_worst,patch_random}` | **main**, merged into one 4-row figure; the per-family versions to appendix | The reader must see what a dose of 0.5 vs 20 actually looks like, especially for the two new patch families; four separate figures is four times the space for one point. |
| `cloud_geometry_{brightness,wrist}` | **appendix** | Two families only, no bound content; it illustrates the shared-noise coupling, which §3 can state in a sentence. |
| `flow_fields` | **appendix** | Handsome and genuinely informative about *why* the flow amplifies, but it supports neither experiment's claim and costs a full figure slot. |
| `flow_steps` | **main**, owned by the a-posteriori agents (§5.3) | The step-resolved anatomy of the recursion is the paper's distinctive object. My F5 `bound_steps` is its a-priori counterpart and goes to the appendix rather than compete for the slot. |
| `dose_first_order` | **replaced** by F1 `bound_dose` | Its rows-1/2/3 content is the a-posteriori ablation and belongs to §5.3's appendix; the main body needs B against the measurement, which is F1. |
| `probability_mass` | **replaced** by F3 `region_mass` | Same layout and palette, but with the a-priori B, the non-vacuous counts, and the eq.-47 envelope demoted to the appendix. |
| `patch_heatmaps` | **appendix** | Construction detail of the two patch families; `summary_patch_scores` already carries the cross-frame message. |
| `summary_first_order` | **appendix** | Superseded in the main body by F2 `summary_bound_ratio`, which answers the same generality question about the quantity the paper actually claims (B, not B̂). |
| `summary_dose_observation` | **appendix** | Cross-frame generality of the *measurement*; F2 gives cross-frame generality of the *bound*, and one cross-frame figure in the main body is enough. |
| `summary_patch_scores` | **appendix** | A three-bar-per-frame chart; the one sentence it supports ("the worst patch is 1–2 orders above the median patch") fits in the text. |

Net main-paper figure list: `camera_inputs` (merged), `dose_response_observation`, `flow_steps` (theirs),
**F1 `bound_dose`**, **F2 `summary_bound_ratio`**, **F3 `region_mass`**, plus Tables 1 and 2, plus F8
`success_dose` if and when Experiment III runs (in which case `camera_inputs` moves to the appendix).

---

## 7. Sanity checks

All in `tests/`, run by `pytest tests/` without GPU except where noted.

1. **Ŵ₂ ≤ paired RMS on the same samples.** `test_transport.py`: for every stored condition of one frame, assert
   `w2(a, a_prime) <= paired_rms(a, a_prime) * (1 + 1e-9)`, at the endpoint and at every step. Measured today:
   ratio ∈ [1.0000, 1.0118] over 260 conditions, so the assertion is tight and meaningful.
2. **Zero perturbation gives zero.** `test_slack.py`: `apriori_bound` on `first_order = zeros` returns
   `S ≡ 0, B ≡ 0` for every entry of `MODELS`; and a GPU-marked `test_gpu_zero_condition` runs
   `perturbed_run` with `c_prime = c` and asserts `delta_hat_1`, `z_prime − z` and the paired RMS are 0 to
   float32 round-off while the *measured* Ŵ₂ equals the split-half floor (> 0) — the check that keeps the
   floor's role in F1 honest.
3. **Region calibration holds on held-out draws.** `test_region.py`: for each frame and each target coverage,
   `clean_region` on the first half and the empirical P(A) on 512 independent clean flow draws agree to within
   the binomial 99.7% interval. Verified today: 0.807/0.893/0.955/0.994 against targets 0.80/0.90/0.95/0.99 at
   `object_t5_step40`; 0.811/0.906/0.957/0.996 at `spatial_t2_pregrasp`.
4. **The a-priori path runs with the perturbed arrays hidden.** §3.3.
5. **Monotonicity and Minkowski.** `S_k` is non-decreasing in κ and in each `F_k`; `B_k ≥ B̂_k`; `B_k ≥ S_k`.
6. **Bit-identical figure data.** `collect_apriori` + `collect_aposteriori` on the split tree reproduce
   `flow_steps.json`'s `first_order`, `residual` and `w2` fields to 1e-12 — the migration check, deleted with
   `flow_steps.json` after the transition commit.
7. **Slack coverage is reported, never asserted.** No test asserts `S >= residual`; `make_tables.py` prints the
   coverage and the paper quotes it. Asserting it would turn a calibrated envelope into a claimed certificate.
8. **Palette contrast.** `test_style.py`: every family series in every new module passes `FAMILY_MARKER` and
   `FAMILY_LABEL` to its legend entry (checked by inspecting the returned `Line2D` handles), so `wrist_yaw` is
   never colour-only.

---

## 8. Cost and order of operations

| # | step | machine | cost |
|---|---|---|---|
| 1 | `slack.py`, `region.py`/`transport.py` edits, the three collectors, `split_flow_steps`, `fit_slack` | CPU | code |
| 2 | `split_flow_steps` on 5 frames | CPU | 2 min |
| 3 | `collect_apriori` + `collect_aposteriori` + `collect_region` on 5 frames (per-step W₂ included) | CPU | 5 min |
| 4 | `fit_slack --frame object_t2_step25 --quantile 0.9` | CPU | seconds |
| 5 | F1–F6, Tables 1–3 from today's data, unit gain and estimated forcing | CPU | seconds |
| 6 | `run_state_gain` on 5 frames | GPU | **8 min** |
| 7 | refit κ with measured gains, rerun steps 3–5 | CPU | 6 min |
| 8 | `run_flow_steps` rerun with drive norms and the Δĉ row, 5 frames × 53 conditions | GPU, overnight tmux | **10.7 h** (8.3 h with `--no-dc-hat`) |
| 9 | rerun steps 3–5, add F7 | CPU | 6 min |
| 10 | `run_success` (Experiment III) | GPU, separate night | **6.7 h** — not this session |

**Total new GPU for Experiments I and II: ~10.9 h in one overnight run** (8 min of gain probes + 10.7 h of the
flow-steps rerun). Experiment III adds 6.7 h on a later night. Steps 1–7 deliver every main-paper figure and
table **today** from the existing `results/`, with `gain.mode = "unit"` and `forcing.mode = "estimated"`
recorded in `apriori.json`; step 9 regenerates the identical figures with measured gains and exact forcing. No
figure module changes between step 5 and step 9.

Justification for the rerun, since a full 5-frame `run_flow_steps` is the expensive item: it buys (a) the exact
a-priori forcing F_k, without which the Grönwall recursion's per-step term is an estimate derived from the very
trajectory it is meant to bound, and (b) Δĉ = J_VLM Δo for all 265 conditions, which is what a reviewer will ask
for when the paper claims the bound is a-priori. Both are structural, not cosmetic, and neither can be obtained
from stored arrays.
