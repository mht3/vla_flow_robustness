# Reviewer 2 — paper-worthiness and clarity of presentation

Lens: does each figure earn its place in a 10-page ICLR body, and does the whole thing read as one argument.
Verdict up front: **the stacked plan is 2.5× over budget and must be cut from ~10 figures + 4 tables to
4 figures + 2 tables.** The headline framing must also change: the a-priori bound cannot carry a results
section as a certificate, and the region bound cannot carry a "deployment implications" subsection at all.

---

## A. Page budget and the final main-body list

### A.1 The budget

Assumptions: ICLR letter format, text block 5.5 in × 9.0 in, so one page = 9.0 column-inches; 10 pages = **90 in**.
Measured against the current draft (`_ICLR__27__VLA_Flow_Geometry (2).pdf`, 10 pp, §3 already occupies pp. 2–5.5
with 47 numbered equations, §1/§4.1/§5 are stubs, all 7 present figures carry "Caption").

| block | state | pages | inches |
|---|---|---|---|
| title + authors + abstract | written | 0.35 | 3.2 |
| §1 Introduction | **unwritten** | 1.00 | 9.0 |
| §2 Preliminaries (CFM, pi0.5) | written | 0.70 | 6.3 |
| §3 Robustness bound 3.1–3.4 | written, **must compress** from 3.5 pp by moving proofs of 3.3 to the appendix | 3.00 | 27.0 |
| §4 Experiments 4.1–4.4 (setup + protocol prose) | 4.1 unwritten | 1.00 | 9.0 |
| §5 Results 5.1–5.4 prose | **unwritten**; the honest hedging costs words | 1.80 | 16.2 |
| §6 Conclusion | stub | 0.30 | 2.7 |
| **text subtotal** | | **8.15** | **73.4** |
| **remaining for floats** | | **1.85** | **16.6** |

Float cost = panel height + caption + float separation. This paper's captions are long (every one carries a
hedging clause), so budget **0.60 in of caption + 0.15 in of separation per figure**, and **1.4–1.6 in per table
including caption**. That gives roughly 16.6 in to spend, i.e. **four figures averaging 3.0 in of panels, plus
two tables**. Five figures is possible only if §3 compresses to 2.6 pages; I do not plan on it.

If §1 or §3 overruns, the **first thing to drop is Fig. 3 `region_mass`** (§5.2 then runs on prose + the
non-vacuity counts quoted inline). Nothing else on the list is droppable without breaking a link in §C.

### A.2 Final main-body figures and tables, in paper order

| # | name | §| panels | height (panels only) | float cost | the one sentence it exists to prove |
|---|---|---|---|---|---|---|
| Fig. 1 | `perturbations_and_shift` (**new, merges the `camera_inputs` strip with `dose_response_observation`**) | 4.1 | (a) 1×5 image strip, 1.0 in; (b) single panel, 1.9 in | 2.90 | 3.65 | "Five perturbation families, shown at matched image change, move the executed action chunk by amounts spanning three decades — and half the dose grid lies under the sampling floor." |
| Fig. 2 | `bound_dose` (W2 F1) | 4.2/5.1 | 2×3, five family panels + legend cell | 3.00 | 3.75 | "The first-order term, computed without ever running the perturbed sampler, tracks the measured W₂ within a factor of about two; the slack needed to turn it into a Minkowski bound costs an order of magnitude and is fitted, not proved." |
| Tab. 1 | `bound_quality` (W2 T1) | 5.1 | 6 rows × 7 cols | — | 1.40 | "The tracking, the looseness and the held-out slack coverage hold across 5 frames × 5 families × 265 conditions, and here are the numbers." |
| Fig. 3 | `region_mass` (W2 F3) | 5.2 | 2×3, five family panels + legend cell | 2.80 | 3.55 | "The perturbed mass in a clean-calibrated action region collapses over about one decade of ‖Δo‖, at doses that differ by two orders of magnitude between families — and the Wasserstein–Markov lower bound on that mass is non-vacuous only at the smallest doses." |
| Fig. 4 | `error_anatomy` (**new, replaces flow F1+F2 and context F1+F2**) | 5.3 | 2×3, five family panels + legend cell | 2.70 | 3.45 | "The deviation the first-order term misses splits exactly into four named channels, and the channel that ends the trustworthy regime is nameable per family." |
| Tab. 2 | `residual_dominance` (**merged flow T1 + context T1**) | 5.3 | 6 rows × 8 cols | — | 1.60 | "At each family's breakdown dose, here is the share of the endpoint error owed to the image→context map, to context curvature, to state curvature and to their interaction — and the 1% linearity radius of the VLM model." |
| | | | | **11.40** | **17.40** | |

17.40 against a 16.6 in budget: **0.8 in over**, absorbed by trimming §5 prose or by dropping Fig. 3. Stated as a
live risk, not hidden.

§5.4 gets **no figure and no subsection.** See §C, link L5.

---

## B. Full triage

### B.1 The thirteen existing figures

| figure | verdict | one line |
|---|---|---|
| `dose_response` | **appendix** | Per-family dose axes are a calibration detail; `dose_response_observation` says it on one physically meaningful axis. |
| `dose_response_observation` | **main**, as Fig. 1(b) | It is the measurement the whole paper is about, it already carries the floor line, and it is one panel. |
| `dose_response_context` | **appendix** | ‖Δc‖_op enters no measurement (the README says so); in the main body it invites the misreading that it is the bound's input. |
| `camera_inputs_brightness` | **appendix** | The full 2×5 per-family version is a reference, not an argument. |
| `camera_inputs_noise` | **appendix** | Same. |
| `camera_inputs_patch_worst` | **appendix** | Same; its zoom row is genuinely informative but costs 2.5 in. |
| `camera_inputs_patch_random` | **appendix** | Same. |
| *(new)* 1×5 strip derived from the four above | **main**, as Fig. 1(a) | The reader must see once what these perturbations look like; one row at matched ‖Δo‖ does it in 1.0 in instead of 5.6 in. **Rejects the proposed merged 4-row `camera_inputs`** — that figure alone would be a third of the entire float budget. |
| `cloud_geometry_brightness` | **appendix** | Two families, no bound content; §3 states the shared-noise coupling in a sentence. |
| `cloud_geometry_wrist` | **appendix** | Same. |
| `flow_fields` | **appendix** | Handsome, and explains *why* the flow amplifies, but supports no numbered claim. |
| `flow_steps` | **appendix (contra both a-posteriori specs)** | Both specs assume it keeps a main slot; it cannot. Its rows-1/2/3 ablation is exactly what flow-spec A3 exists to show is *not* the per-step split, and Fig. 4 + Tab. 2 now carry §5.3 exactly. Keeping a main figure that an appendix figure then debunks is the wrong shape. The "trim to 1×3" compromise is also rejected: a trimmed figure that still needs a full caption is 2.6 in for one dose row. |
| `dose_first_order` | **dropped**, superseded | Fig. 2 `bound_dose` is the same layout with the quantity the paper actually claims. |
| `probability_mass` | **dropped**, superseded | Fig. 3 `region_mass` is the same layout with the a-priori B and the non-vacuity counts. |
| `patch_heatmaps` | **appendix** | Construction detail of two of the five families. |
| `summary_first_order` | **appendix** | Superseded by Tab. 1 in the main body; also has the colour-only family identity defect (§E). |
| `summary_dose_observation` | **appendix** | Cross-frame generality of the measurement; Tab. 1 gives cross-frame generality of the claim. |
| `summary_patch_scores` | **drop entirely** | Three bars per frame supporting one sentence ("the worst patch is 1–2 decades above the median"). Put the sentence in §4.1 and delete the figure from `make_summary`. |

### B.2 The twenty proposed figures and four tables

| proposed | spec | verdict | one line |
|---|---|---|---|
| F1 `bound_dose` | W2 | **main (Fig. 2)** | The core comparison; proven layout; the one figure that shows B, B̂, W₂ and the floor together. |
| F2 `summary_bound_ratio` | W2 | **appendix** | Its two numbers (median ρ, slack coverage) are Table 1 columns; a 265-point scatter is not worth 3.1 in when a table says it. Also carries a hard palette violation (§E-2). |
| F3 `region_mass` | W2 | **main (Fig. 3)**, reframed | Keep — but as a measurement figure whose *secondary* message is where the bound bites, not the reverse. |
| F4 `region_size` | W2 | **appendix** | Correctly placed by the spec. |
| F5 `bound_steps` | W2 | **appendix** | Correctly placed by the spec; its main-body claim is now moot since `flow_steps` also leaves the body. |
| F6 `slack_calibration` | W2 | **appendix**, with panel (b) re-cut | Panel (a) — the residual is not second order — is the paper's strongest honest finding and must be *cited by name* from §5.1 prose. Panel (b) is broken (§E-4). |
| F7 `context_linearization` (W2's) | W2 | **drop** | Duplicates the context spec's own Δĉ work; see §G-5. Keep the context spec's version. |
| F8 `success_dose` | W2 | **not in this paper** | Design-only, rollouts not run. A half-powered success plot is worse than none — the spec says so itself and is right. |
| T1 `bound_quality` | W2 | **main (Tab. 1)** | Carries §4.3's whole generality claim in 1.4 in. |
| T2 `deployment_frontier` | W2 | **appendix** | 5×5 cells of "largest ‖Δo‖ at which Q_B ≥ 0.5" for a bound that is zero at 40/53 doses is a table of mostly-empty cells. Fig. 3's per-panel counts carry the honest version. |
| T3 `slack_sensitivity` | W2 | **appendix** | Correct; the leave-one-frame-out spread is the honest error bar and belongs there. |
| F1 `context_linearization` | context | **appendix** | Its deliverable, r₁%, is a *number*; it becomes a Table 2 column. The figure is the supporting evidence, not the claim. Panel (c) also does not read (§F-3). |
| F2 `context_forcing` | context | **folded into Fig. 4** | Its result ("the flow transports the linearization error without amplifying it") is one series of `error_anatomy` plus one sentence. Panel (b) as specified does not read (§F-4). |
| T1 `context_linearization.tex` | context | **merged into Tab. 2** | Two tables for one subsection is not available. r₁%, the fitted slope and the endpoint ratio become three columns of `residual_dominance`. |
| A1 `context_layers` | context | **appendix** | Correct; fix the opacity-coded dose (§E-6). |
| A2 `context_tokens` | context | **appendix** | Correct, and the best-specified figure in the three documents. |
| A3 `summary/context_linearization` | context | **appendix** | Correct. |
| A4 `context_forcing_steps` | context | **appendix** | Correct. |
| F1 `flow_residual_steps` | flow | **appendix** | Its row 2 (does a residual born at step k survive to the action) is genuinely new, but it is a mechanism panel and §5.3 has one slot. Row 1's content is Fig. 4's. |
| F2 `flow_residual_scaling` | flow | **re-cut into Fig. 4** | The spec calls this "the headline" and it is the right *question*, but 2×5 at 5.5 in is unprintable (§F-1). Row 1 becomes Fig. 4 at 2×3; row 2 (local slopes) goes to the appendix. |
| T1 `residual_dominance` | flow | **main (Tab. 2)**, merged with context T1 | The single most efficient display in the three specs: θ*, four shares, the cancellation factor and ρ in one place. |
| A1 `flow_residual_steps_all` | flow | **appendix** | Correct; it is the one display that is genuinely empty until the run. |
| A2 `flow_residual_checks` | flow | **appendix** | Correct. |
| A3 `flow_residual_rows` | flow | **appendix** | Correct, and now load-bearing: it is what justifies moving `flow_steps` out of the body. |
| A4 `residual_dominance` bars | flow | **appendix**, re-cut | Publishing table + bars is right, but 25 stacked bars in four near-neutral greys fails the palette rule (§E-5). |

Count: **7 proposed main-body figures → 2 survive as such (W2 F1, W2 F3), 2 more are re-cut and merged into one
new figure (Fig. 4), 3 go to the appendix. 4 proposed tables → 2 survive, merged from 3.** Plus the two existing
main-body keepers merged into one (Fig. 1) and `flow_steps` removed from the body.

---

## C. The narrative of §§4–5 as a chain of links

Each link is a claim the paper asserts; each main-body float maps to exactly one link.

**L1 (§4.1). The object.** *Five local visual perturbation families, measured at one frame of a LIBERO task over
three decades of image change, move the policy's executed 10×7 action chunk by amounts that differ by three
decades at matched ‖Δo‖; and below a measured clean-vs-clean sampling floor the shift is not resolvable at all.*
→ **Fig. 1.** (a) shows what the perturbations are; (b) shows the shift and the floor. One figure, one link.

**L2 (§4.2 protocol, §5.1 result). The construction and its price.** *A quantity computable from the clean
rollout, the clean-side Jacobians and Δc alone — no perturbed pass — tracks the measured W₂ within a factor of
about two across 265 conditions; turning it into a Minkowski bound requires a slack whose constant we can only
calibrate, and that calibration covers 93% of held-out residuals at a cost of median B/W₂ = 13.5.*
→ **Fig. 2** (per-dose, one frame) and **Tab. 1** (cross-frame, the numbers). Figure and table split the same
link along the frame axis; that is a legitimate pairing, not a duplication.

**L3 (§4.3 protocol, §5.2 result). The consequence for a region.** *In a region calibrated from the policy's own
clean action distribution, the perturbed mass collapses over roughly one decade of dose, at doses two orders of
magnitude apart between families; the Wasserstein–Markov step is non-vacuous only at the smallest doses, so the
region inequality, not the flow-side construction, is the binding limitation.*
→ **Fig. 3.**

**L4 (§4.4 protocol, §5.3 result). The anatomy of what is missed.** *The deviation the first-order term does not
capture splits exactly into four channels — the VLM's linearization of c in o, context curvature, state
curvature and their interaction — and at each family's breakdown dose one of them dominates.*
→ **Fig. 4** and **Tab. 2.** Same split as L2: figure shows the dose dependence, table names the operating point.

**L5 (§6, not §5.4). What the criterion does not say.** *Q(A) is a statement about one chunk at one frame;
an episode compounds ~50 chunk decisions under a closed loop that can both amplify and correct a deviation, so
Q(A) is neither necessary nor sufficient for task success, and we do not claim it predicts success.*
→ **no float, and no results subsection.**

### Links with no figure — deliberate, listed

- **L2b (inside L2):** *the accumulated residual grows with exponent ≈ 1.16 in the first-order term, not 2, over
  the measured dose range, so a genuinely quadratic slack calibrated at small doses is loose at large ones by an
  order of magnitude.* This is the paper's strongest argument that Gap 1 needs a theorem and not a tighter fit.
  It is one sentence plus a pointer to appendix F6(a). **Must be in §5.1 prose verbatim** — it is what makes the
  ρ = 13.5 admission constructive rather than merely embarrassing.
- **L4b (inside L4):** *the 1% linearity radius r₁% per family.* A number; Table 2 column; appendix figure.
- **L5:** design only. **Ruling: §5.4 must be deleted as a numbered results subsection.** A results subsection
  with no result is worse than no subsection. Fold its content into §6 as a two-sentence limitation, and keep
  Experiment III entirely out of the submission unless the 6.7 h of rollouts actually run — in which case Fig. 1
  moves to the appendix to pay for `success_dose`, and §5.4 returns.

### Figures with no link

None on the final list. Every one of the ~6 proposed main-body figures I moved to the appendix was competing for
an already-claimed link (flow F1 and context F2 both for L4; W2 F2 for L2; context F1 for L4b).

---

## D. Honesty of the placeholder bound

### D.1 The judgement

**No, the a-priori bound cannot be the headline of a results section, and the framing must change.** Three
independent facts make "we compute robustness margins" unsupportable as written:

1. **The slack is fitted, not proved.** κ = 6.216 is the 0.90 quantile of the values *required* on a held-out
   frame. A quantity whose constant is chosen so that the inequality holds 93% of the time on data is an
   empirical envelope. Calling B a bound, a margin or a certificate in the results voice would be the single
   thing an ICLR reviewer flags in the first paragraph of their review.
2. **The price is an order of magnitude.** Median ρ = 13.5, p90 = 184. A conditional bound that is 13× loose
   and 184× loose in the tail is not a margin anyone would deploy against.
3. **The region step is already vacuous** in ~40 of 53 conditions per frame, *even with today's tighter
   a-posteriori B*. With the a-priori B it gets worse. The current `probability_mass.pdf` shows exactly this:
   the orange Q_B series lies flat on zero across most of every panel. A headline figure whose headline series
   is identically zero is not a headline figure.

Also worth saying plainly: half the dose grid sits below the sampling floor, so "B ≥ W₂" is **untestable** at
5–31 of 52 conditions per frame. Any coverage statistic must be reported both pooled and restricted.

### D.2 The framing that is honest and publishable

Do not sell a certificate. Sell **an anatomy** with a conditional bound as its organising object. The paper's
real, defensible, novel contributions are:

- **A first-order propagation model for a flow-matching VLA that is empirically faithful.** B̂ tracks W₂ to
  within about a factor of two over 265 conditions across 5 frames, 5 families and two decades of dose, using
  only clean-side quantities. Nobody has measured this for a VLA sampler. *This is the headline.*
- **A measured negative result about the theory.** The accumulated residual grows roughly linearly, not
  quadratically, in the first-order term (slope 1.16, range 0.82–2.37). This says precisely why a quadratic
  Grönwall slack cannot be both proved and tight at deployment-relevant perturbation sizes, and it is a result,
  not a failure.
- **An exact four-channel decomposition of what the first-order model misses**, measured per Euler step, with
  a nameable breakdown dose per family. This is the mechanism contribution and it is what §5.3 is for.
- **A measured limitation of the Wasserstein–Markov region step**, reported as the reason the a-priori
  pipeline does not yet yield a usable region guarantee, and as the specification of the next theorem.

Concretely:
- **Title.** "Robustness *margins*" over-promises. Either retitle — *"How far does a local visual perturbation
  move a flow-matching VLA's actions? A first-order analysis and its error anatomy"* — or keep the title and add
  "conditional" to the abstract's first claim sentence. Retitling is the safer choice.
- **Abstract.** The sentence that currently promises a bound must end with the antecedent: "...conditional on a
  slack term that we calibrate rather than prove, and whose cost we measure."
- **§1 contributions.** Four bullets in the order above. The third contribution bullet must be the negative
  result; burying it in an appendix and being caught is fatal, leading with it is a strength.
- **§5.1 title.** Not "Robustness margins", not "The W₂ bound". Use *"How well a clean-side first-order model
  predicts the perturbed action distribution"*.
- **§5.2 title.** Not "Deployment implications". Use *"Where a region bound can bite at all"*.
- **Vocabulary.** "certified", "guarantee", "certificate" appear only in the phrase "certified-style" or in a
  sentence that immediately denies it — the W2 spec's own rule (§1.2), which I endorse and extend to the
  abstract, §1 and every caption.

### D.3 Exact caption text I would accept

**Fig. 2 `bound_dose`:**

> **Figure 2: The clean-side construction against the measured shift** (`object_t5_step40`, 512 shared-noise
> draws per condition). The first-order term B̂ is computed from the clean rollout, the clean-side Jacobians and
> Δc, with no perturbed rollout. B = B̂ + S adds the Grönwall slack of §3.3, whose constant κ is **fitted** as
> the 0.90 quantile of the values required on the held-out frame `object_t2_step25`. **S is a calibrated
> envelope, not a certificate: nothing in this paper proves S ≥ the true residual term, so B is not a bound in
> any unconditional sense.** Its held-out coverage (93% of 212 conditions) and its cost (median B/W₂ = 13.5,
> p90 = 184) are in Table 1. Below the clean-vs-clean sampling floor the measured W₂ is sampling noise and no
> ordering between B and W₂ is testable. B is a-priori with respect to the flow, not the VLM: it consumes the
> exact Δc = VLM(o′) − VLM(o), i.e. one forward pass at o′; the threat model is a named perturbation of a known
> frame.

**Fig. 3 `region_mass`:**

> **Figure 3: Perturbed mass in a clean-calibrated action region** (target coverage 0.90, confidence 0.997;
> radius R from a tolerance rank on held-out clean draws). Monte-Carlo Q(A) and its Clopper–Pearson 95% lower
> bound are measurements. Q_B(A) is the Wasserstein–Markov lower bound evaluated at the B of Fig. 2; it is
> therefore **conditional on the calibrated slack and is not a guarantee**, and it is **vacuous (Q_B = 0) at the
> majority of doses**, as the per-panel counts state. We report it to locate where a Markov-type region
> inequality can bite at all at these perturbation magnitudes, not as a deployment margin. A is calibrated from
> the policy's own clean action distribution: crossing it says the action distribution has moved, not that the
> task fails.

**Tab. 1 `bound_quality` (caption + footnote):**

> **Table 1: Bound quality across frames.** ρ = B/W₂ over conditions above the sampling floor, with the pooled
> value over all conditions in brackets. "Slack coverage" is the fraction of conditions where the calibrated S
> exceeds the *measured* residual — **a reported statistic, not an asserted property**; the calibration frame
> `object_t2_step25` is excluded from the pooled row. κ is fitted at q = 0.90 on that frame alone; Table A.3
> gives the leave-one-frame-out spread, which is the honest error bar on the 93%.

**Fig. 4 `error_anatomy` (the sentence that must be in it):**

> The four channels are **not orthogonal**; the norm shares in Table 2 over-count by the cancellation factor
> reported in its last column.

**What I would reject outright:** any caption containing "we certify", "guaranteed", "the bound proves", or a
bare "bound B" without the conditional clause in the same caption. Also any caption that reports ρ without
naming what it is a ratio of.

---

## E. Placeholder mechanics — can the final paper mislead, can a stamp ship?

Both a-posteriori specs propose the same architecture: figure modules never branch on before/after the GPU run,
they branch on a `source: measured|surrogate` data field, with `style.pending()` for empty panels and a
`(surrogate)` legend suffix + a small corner stamp otherwise. The **data-layer** half of this is exactly right
and both teams deserve credit for it — a `placeholder` block that names what stands in for what, and a collector
that always writes the same schema, is better discipline than most papers have. The **presentation** half has
two defects, one of which is a live shipping hazard.

**E-1. `style.pending()` — accept.** An axes with its frame, ticks and labels drawn and the reason printed at
its centre is unmissable at any zoom. It cannot ship by accident. Keep as specified. Adopt the context spec's
signature (`pending(ax, what)`); delete the flow spec's duplicate.

**E-2. `PROVISIONAL = " (surrogate)"` legend suffix — reject for the main body.** Two problems:
- *It can mislead a reader of the final paper.* If the run lands for four frames and not the fifth, or if a
  module is called with a stale JSON, a legend entry reading `e^{zz} state curvature (surrogate)` reaches print.
  No reader can decode that, and no caption reliably will.
- *It understates the provisionality.* The flow spec proves (§2.3) that the `zz` and `zc` surrogates are
  **accumulated ablation gaps, not the propagated residual terms**, and that θ* read off a surrogate can land at
  a different dose than θ* read off the measurement. So what is provisional is not the number but the
  *conclusion*. A four-word legend suffix does not carry "the breakdown dose in this panel may move".
  **Ruling:** main-body figure modules must **raise** on any series whose `source` is not `"measured"`. The
  suffix is permitted in appendix modules only, and there the caption must state the surrogate's definition and
  the fact that it is not the propagated term.

**E-3. The corner stamp — reject as specified; it is the thing that ships.** The flow spec's
`fig.text(0.995, 0.005, "provisional — awaiting results/flow_residuals", fontsize=5.5, color=MUTED)` is 5.5 pt
grey text in the bottom-right corner, inside the `bbox_inches="tight"` box, on a page where the proofreader is
reading the caption. It will survive to camera-ready if anything goes wrong, and it is designed to be
unobtrusive — precisely the wrong design goal. **Replace with** a centred diagonal watermark: `PROVISIONAL —
<what is missing>`, 30 pt, `rotation=30`, `alpha=0.20`, `color=INK`, `zorder` above the axes. Unobtrusive is the
enemy; a provisional PDF should be visibly unusable.

**E-4. Neither spec has a ship guard. Add one.** The mechanism that makes accidental shipping *impossible*, not
merely unlikely:
- `make_figures --final` sets `style.STRICT = True`; every figure module asserts `source == "measured"` for
  every plotted series and raises with the offending field name otherwise.
- `tests/test_no_provisional.py`: run `make_figures --final`, then `pdftotext` every produced PDF and assert the
  text layer contains none of `surrogate`, `provisional`, `pending`, `awaiting`. Runs in CI, costs seconds.
- The LaTeX build sources only `figures/final/`, written only by `--final`.

**E-5. One more honesty item neither spec states.** Flow spec A3 panel 1 is, today, *tautological* —
`Π E^cc` **is** `Π(δ̂² − δ̂¹)` by construction until measured. The spec says so and annotates it, which is good;
but a tautological panel must not exist in any PDF that is circulated, even internally, because it looks like a
perfect agreement check. **Ruling:** that panel is `pending`, not "drawn and annotated", until the run lands.

---

## F. Data-visualisation violations, each with its fix

Checked against: no dual y-axis; legend whenever ≥ 2 series; identity never by colour alone (binding for
`wrist_yaw` aqua `#1baf7a`, 2.74:1 on white); no number on every point; recessive grid; small multiples share
scales where comparison is intended.

**Across all three specs:** no dual y-axis is proposed anywhere, and the flow spec explicitly names the
temptation (F1's amplification as a second *row*, not a twin axis) and resists it. Grids, spines, `TEXTW`, the
`FAMILY_MARKER`/`FAMILY_LABEL` discipline and the "no per-point numbers" rule are respected throughout. The
violations are these:

| # | figure | violation | fix |
|---|---|---|---|
| F-1 | **W2 F2 `summary_bound_ratio`, panel (a)** | **Family is encoded by colour alone.** The marker is spent on the frame, so `wrist_yaw` aqua at `ms=2.8` on white is identified only by a 2.74:1 hue. The legend's five family entries are colour swatches. The existing `summary_first_order.pdf` already has exactly this defect (its family legend is five plain coloured dots) — this is an inherited bug, not a new one. | Facet by family: 2×3 small multiples, five family panels + legend cell, frame by `FRAME_MARKERS` inside each panel. Family identity then comes from the panel title. If the 1×2 layout is kept, drop the frame encoding entirely, use `FAMILY_MARKER` for family, and put the frame spread in Table 1. |
| F-2 | **W2 F6 `slack_calibration`, panel (b)** | Plots held-out coverage (0.75–1.0) and median ρ (2–200) as two series on **one shared log axis**, explicitly to avoid a dual axis. The intention is right but the result is worse: coverage is squashed into the bottom 15% of a 2.5-decade axis and is unreadable. This is a dual-axis violation solved by making a worse chart. | Two stacked panels sharing the x = q axis, 1.2 in each. Or keep coverage in Table 3 and plot ρ alone. |
| F-3 | **W2 F1 `bound_dose`** | B and B̂ are the same hue distinguished by dash pattern and `lw` alone (1.7 vs 1.1), at 1.7 in panel width over four decades of log y. Solid-vs-dashed in one hue at that width is marginal, and it is the figure's central comparison. | Give B the filled `FAMILY_MARKER` and B̂ the **open** marker (`mfc="white"`) in addition to the dash. Costs nothing; the repo already has this idiom. |
| F-4 | **W2 F3 `region_mass`** | Q_B and Q_B̂ are both ORANGE and both pinned at y = 0 across most panels (see the current `probability_mass.pdf`), where they overlap each other and the axis spine. A reader cannot tell "measured zero" from "series absent". | Keep `ylim(-3, 103)` and draw an identically-zero series as a thickened segment at y = −1.5 with a labelled tick, so "Q_B = 0 here" is a positive statement. The per-panel `non-vacuous: k/n` annotation stays — it is one number per panel, not per point, so it does not violate the rule. |
| F-5 | **context F1, panel (c)** | **Ten series** (5 families × {σ solid, γ dashed}) in a panel roughly 1.5 in wide × 1.3 in tall, plus an in-panel 2-entry legend at 6.3 pt. Illegible. | Plot σ only — the claim is "what it misses is a *direction* error, not a gain error", which needs one series per family plus the statement that γ ≪ σ. Move γ to the appendix or to a Table 2 column. Raise the figure height to ≥ 2.4 in regardless. |
| F-6 | **context F2, panel (b)** | Ten series plus **five translucent CI bands at `alpha=0.18`** in five hues in one 2.5 in panel. The bands will mud, and a band under the aqua line pushes an already-2.74:1 colour further down. | Drop the bands; show the bootstrap CI as vertical error bars at three doses per family. Or facet by family. (Moot in my plan — F2 is folded into Fig. 4 — but the rule applies to whatever survives.) |
| F-7 | **context A1, panel (b)** | Dose encoded by **opacity** ("three doses of `patch_worst` added as increasingly opaque lines"). Identity by alpha fails greyscale and, again, hits the aqua. | Encode dose by line width or marker size ladder, or by three separate small panels. |
| F-8 | **flow A4 `residual_dominance` bars** | Four stack segments in `INK`/`MUTED`/`FAINT`/`GRID`. MUTED `#52514e` vs FAINT `#8a8984` is ≈ 1.9:1 — below any usable threshold — and **a stacked bar has no marker to fall back on**, so this is identity by colour alone in the one place with no escape hatch. Also 25 x tick labels at 5.5 in. | Add hatches (`''`, `'///'`, `'...'`, `'xxx'`) to the four segments, *or* switch to four grouped bars per family so each has its own baseline and its own axis label. Reduce to five group labels with minor ticks between. |
| F-9 | **flow A3 `flow_residual_rows`** | Ten lines (5 families × {surrogate, measured}) per 1.7 in panel. | Two families per panel, or a second row. Appendix, so low priority — but do not ship ten lines in 1.7 in. |
| F-10 | **general** | Three of the proposed figures label the family only via the x-axis label (`wrist yaw (degrees)`), which is the repo's existing convention and is fine — but **Fig. 4's `error_anatomy` panels must carry an explicit `FAMILY_LABEL` panel title**, because its x axis is ‖Δo‖ (shared), not the family's own dose, so the x label no longer names the family. | Panel titles from `FAMILY_LABEL`, 6.5 pt, `pad=2`. |

Not violations, recorded so they are not "fixed" by mistake: the W2 specs' reuse of the `INK`/`ORANGE`/`BLUE`
quantity palette where series are quantities rather than families; the flow spec's `TERM_STYLE` (style + marker
within one family hue, family carried by the panel annotation); context A2's reuse of `patch_heatmaps`'
sequential colormap with a single shared colorbar. All three are correct.

---

## G. Figure craft — does each main-body layout read at 5.5 in?

Calibration from the rendered repo figures, which is the right evidence: `dose_first_order.pdf` is a 2×3 at
5.5 in with five family panels, six x-ticks each and a legend in the sixth cell, and it reads. `flow_steps.pdf`
is a 2×3 with four series per panel and reads. So **2×3 with a legend cell is this repo's proven unit** and
every main-body figure should be one, or a single wide panel.

| layout | verdict |
|---|---|
| **Fig. 1** — 1×5 image strip over one wide panel | **Works.** `camera_inputs_patch_worst.pdf` shows a 5-column image row at 5.5 in reads at ~1.0 in row height; `dose_response_observation.pdf` shows the single wide panel with a 3-column legend reads. Put the legend in two columns under panel (b) to keep the figure to 2.9 in. Image strip needs per-column titles at 6.5 pt giving family + ‖Δo‖ only (drop the W₂ values the existing figure prints — that is a number per panel and it competes with panel (b)). |
| **Fig. 2 `bound_dose`** — 2×3, five series | **Works**, at 3.0 in rather than the proposed 3.5 in. Five series per 1.7 in panel is the density of `flow_steps.pdf` plus one, which is the ceiling. Legend in the sixth cell at 6.5 pt, `ncol=1`, five entries — fits. `minorticks_off()` and the `PANELS` ticks are mandatory; six x-ticks per panel is already at the limit, do not add a seventh. |
| **Fig. 3 `region_mass`** — 2×3, linear y | **Works** at 2.8 in. Linear y with five ticks needs less height than a log panel; take the saving. |
| **Fig. 4 `error_anatomy`** — 2×3, four series + total | **Works** at 2.7 in with `TERM_STYLE`. Requires panel titles (F-10) and the θ* markers as short ticks on the top spine, not as annotated vertical lines through the data. |
| **flow F2 as proposed — 2×5 at 5.5 in** | **Does not work. Must be re-cut.** 5.5 in / 5 columns with `wspace=0.14` gives ≈ 1.05 in of axes per column. The spec asks for "four decade ticks per column" on a log x: four labels of the form `10²` at 6.5 pt are ≈ 0.20 in each, so 0.8 in of tick labels in a 1.05 in panel, and adjacent columns' outermost labels will overlap across the 0.15 in gutter. Row 2 compounds it: a linear 0–3 axis with an `axhspan` band plus up to four per-term vertical breakdown ticks at the top spine, in three dash patterns, at 1.05 in. Column titles are `FAMILY_LABEL`s — `"random patch, worst direction"` is 27 characters and will not fit above a 1.05 in panel at any legible size. **Re-cut to 2×3** (five families + legend cell), which is what Fig. 4 does. |
| **context F1 — 1×3 at 1.95 in** | **Does not work as specified.** A shared 7-entry legend at `ncol=4` below the row is two lines ≈ 0.35 in, leaving ≈ 1.3 in of panel height for a log–log plot spanning four decades in x and several in y — roughly three y-tick labels' worth of room. Combined with F-5 (ten series in panel c) this is the second-worst layout in the three specs. **Fix:** 2.4 in minimum, panel (c) reduced to one series per family, legend at `ncol=5` on one line. It is an appendix figure in my plan, which lowers the stakes but not the standard. |
| **context F2 — 1×2 at 2.05 in** | Marginal; panel (b)'s five CI bands are the problem, not the height (F-6). |
| **flow F1 — 2×3 at 3.1 in** | **Works.** Three columns, four series, ticks `[0,3,6,9]`, family by panel annotation. Well judged. |
| **flow A4 — 25 bars at 5.5 in** | 0.22 in per bar; the bars themselves are fine, the tick labels and the greys are not (F-8). |
| **context A2 — 2×3 imshow at 2.45 in** | **Works.** One shared horizontal colorbar, no legend needed, single series per panel. The best-specified figure in the three documents. |

---

## H. Scores

Pass bar: 4.5/5 on accuracy, paper-worthiness, clarity and clean-code fit; 4.0/5 on efficiency.

### `spec_w2_prob`

| criterion | score | justification |
|---|---|---|
| accuracy | **4.5** | Every claim about tightness, coverage and vacuity was computed from the 265 stored conditions during the design pass; §1.2's may/may-not-claim list is exemplary and the firewall test is a real, executable check rather than a convention. |
| paper-worthiness | **3.5** | Its own assumed budget (6 figures + 2 tables) is already ~1.6× what the body can hold, and it proposes 3 main figures + 2 main tables for subsections that can carry 2 figures + 1 table between them. |
| clarity | **4.0** | F1 and F3 reuse the repo's proven 2×3; F2's colour-only family identity (F-1) and F6(b)'s two-scales-on-one-log-axis (F-2) are real defects, and F2 inherits a bug already visible in `summary_first_order.pdf`. |
| efficiency | **3.5** | 10.7 h of rerun whose headline new product, Δĉ, duplicates the context spec's 9-minute stage A; `--no-dc-hat` should be the default, saving 2.4 h for nothing lost. |
| clean-code fit | **4.5** | `slack.py` as a named seam with `MODELS` dispatch, the `bound`→`posterior_bound` rename, `first_order_magnitude` shared by both collectors, and check 7 ("slack coverage is reported, never asserted") are the best engineering in the three documents. |

### `spec_aposteriori_context`

| criterion | score | justification |
|---|---|---|
| accuracy | **4.5** | Feasibility verified against the actual source (`Policy.context` not under `no_grad`, `Context.tensors` a valid jvp pytree, `patch_jacobian` already traces that path); the achieved-Δo decision is sharp and correctly motivated; S1–S10 are genuine checks and S10 correctly refuses to assert a ratio it has no right to expect. |
| paper-worthiness | **3.0** | Claims 2 figures + 1 table in a §5.3 it shares with a sibling claiming 2 figures + 1 table. Its stated deliverable, r₁%, is a number and belongs in a table; F2's result ("the flow neither amplifies nor damps the linearization error") is one sentence. |
| clarity | **3.5** | F1 at 1×3/1.95 in with a ten-series panel (c) and F2(b)'s ten series plus five translucent bands do not read at 5.5 in; A2 is excellent and A1's opacity-coded dose is a palette violation. |
| efficiency | **3.5** | 7.4 h of stage B to measure a contribution the spec itself predicts is 2–3 decades below the leading term. `--n 256` should be the default, not the contingency: the spec says the only difference is the CI band width in a panel that is being cut. |
| clean-code fit | **4.0** | Clean module boundaries and a genuinely good data-layer placeholder design, but it adds `pending`/`stamp`/`series`/`appendix` to `style.py` that the sibling also adds with different signatures, and `frame_analysis/scaling.py` duplicates the sibling's `local_slope`. |

### `spec_aposteriori_flow`

| criterion | score | justification |
|---|---|---|
| accuracy | **5.0** | The §2.3 identity making E^cc free is correct and valuable; the spec then *refuses* the easy overclaim and states plainly that rows 2→3 and 3→δ are accumulated surrogates and **not** the propagated terms; S2 and S9 are the right load-bearing checks; "S4 failing at large dose is the result, not a bug" is exactly the right instinct. |
| paper-worthiness | **3.5** | F1 + F2 + T1 is one display too many for a shared subsection, and the main-body headline it nominates is the figure that cannot be printed. T1 is nonetheless the single most efficient display proposed anywhere in the three specs. |
| clarity | **3.0** | 2×5 at 5.5 in for the headline figure is the worst layout decision in the three documents (§G), and the 25 stacked bars in four near-neutral greys (F-8) is the worst palette decision. Against that, `TERM_STYLE` and the explicit refusal of a twin axis are well judged. |
| efficiency | **3.5** | 12.6 h, of which the O(N²) footprint sweep (1.1 h) feeds only a row that belongs in the appendix, and `j_dc` duplicates work the context spec's stage B also does. The acceleration note (stack the five jvps along the batch dim, benchmark before the night) is the right instinct and should be mandatory, not optional. |
| clean-code fit | **4.5** | The separate-stage argument — firewall, cheaper for a strictly larger output, resumable, and S9-provable rather than assumed — is correct and unusually well reasoned. Deductions for the `style.py` collision with the sibling and for putting `local_slope`/`breakdown` in `flow_deviation.py` when the sibling puts them in `scaling.py`. |

### The combined plan as submitted

| criterion | score | justification |
|---|---|---|
| accuracy | **4.5** | Individually strong, but the combination contains a flat contradiction: context §8 hands `pi_e_cc` to the sibling as "the sibling's array" while flow §8 instructs the sibling not to re-measure context curvature because "`flow_residuals.json` is their single source of truth". Both specs compute and store Π e^cc_k. No spec owns Δĉ either — two modules named `context_tangent` with the same signature. |
| paper-worthiness | **2.5** | ~10 figures and 4 tables into a 10-page body that must also carry an unwritten introduction and a three-page theory section: ≈ 34 in of floats against a 16.6 in budget. **Fails, decisively.** |
| clarity | **3.0** | Three independent figure grammars, two incompatible placeholder APIs, three JSON schemas for one subsection, and no agreed figure order or cross-reference plan between the three teams. |
| efficiency | **3.0** | 10.9 + 7.4 + 12.6 + 6.7 = **37.6 h** of GPU over four nights, ~4 h of it duplicated, to produce a main body that will show four figures. |
| clean-code fit | **3.5** | Two `context_tangent`s, two `local_slope`s, two `style.pending`s, two claimed owners of e^cc, and `flow_steps.json` being simultaneously retired (W2 §2.6) and read (flow §4.5). |

**Nothing passes on paper-worthiness or clarity. The combined plan fails four of five criteria.** The individual
accuracy and clean-code scores are genuinely good and I do not want that lost: the *measurement* design in all
three documents is above the bar for this venue. The failure is entirely one of scope and presentation.

---

## I. MANDATORY FIXES

1. **Adopt the 4-figure + 2-table main body of §A.2 and the triage of §B verbatim.** Publish the triage in the
   repo so `make_figures` writes `figures/final/` (the six main displays) and `figures/appendix/` (everything
   else), and so the LaTeX build sources only `figures/final/`. Delete `summary_patch_scores` from
   `make_summary`.
2. **Re-cut flow F2 from 2×5 to 2×3 and merge it with flow F1, context F1 and context F2 into one main-body
   figure `error_anatomy`** (2×3, five family panels + legend cell, 2.7 in, panel titles from `FAMILY_LABEL`,
   x = ‖Δo‖ log shared, y = rms‖Π E^a_N‖ for the four channels + the total, θ* as short ticks on the top spine).
   2×5 at 5.5 in is unprintable; the column titles alone do not fit. The discarded row 2 (local slopes) and the
   two absorbed figures go to the appendix unchanged.
3. **Merge flow T1 and context T1 into one main-body `residual_dominance` table** carrying, per family:
   θ*, ‖Δc‖_F at θ*, the four channel shares as median [min–max] over five frames, the cancellation factor
   Σ‖·‖/‖total‖, r₁%, and ρ at θ*. Move W2 T2 `deployment_frontier` to the appendix.
4. **Reframe the headline.** The claim is the first-order model's empirical fidelity plus the anatomy of what it
   misses, not a certified margin. Retitle (or qualify the abstract's first claim), rewrite §5.1's and §5.2's
   subsection titles per §D.2, lead the §1 contribution list with B̂'s fidelity and make the slope-1.16 negative
   result the third bullet, and adopt the caption text of §D.3 verbatim on Figs. 2 and 3 and Table 1. Enforce
   the vocabulary rule ("certified"/"guarantee"/"certificate" only inside "certified-style" or inside a sentence
   that immediately denies it) in the abstract and §1 as well as the captions.
5. **Delete §5.4 as a numbered results subsection.** Experiment III is design-only; fold its content into §6 as
   a two-sentence limitation. If and only if the 6.7 h of rollouts run, §5.4 returns and Fig. 1 moves to the
   appendix to pay for `success_dose`.
6. **Replace the provisional machinery and add a ship guard.** Delete `PROVISIONAL = " (surrogate)"` from the
   main-body path — main-body modules raise on any series whose `source` is not `"measured"`. Replace the 5.5 pt
   corner stamp with a centred 30 pt / `alpha=0.20` / `rotation=30` `PROVISIONAL` watermark. Add
   `make_figures --final` with `style.STRICT = True`, and `tests/test_no_provisional.py` which runs `--final`,
   `pdftotext`s every output and asserts the text layer contains none of `surrogate`/`provisional`/`pending`/
   `awaiting`. Flow A3 panel 1 is `pending`, not "drawn and annotated", until measured.
7. **Single-owner the shared code before anyone writes it.** One `context_tangent` (context spec's
   `frame_analysis/context_linearization.py`; delete W2 §4.6's `context_jvp.py` and W2 F7). One
   `local_slope`/`breakdown`/`threshold_crossing` (`frame_analysis/scaling.py`; delete the copies in
   `flow_deviation.py`). One `style.pending(ax, what)` / `style.stamp(fig, placeholder)` /
   `style.appendix(out)` / `style.series(...)` API with one owner. One owner for Π e^cc_k — the flow spec, per
   its §8 — with the context spec consuming it and **not** recomputing it.
8. **Cut duplicated GPU.** Default `--no-dc-hat` on the `run_flow_steps` rerun (−2.4 h; Δĉ comes from the
   context spec's 9-minute stage A). Default `--n 256` on context stage B (−3.7 h; the spec says the only
   effect is a CI band width in a panel that is being cut). Benchmark the flow spec's batched-jvp acceleration
   on one condition **before** the night, as it proposes, and treat a 1.5× result as mandatory. Target ≈ 22 h
   over two nights instead of 37.6 h over four.
9. **Fix the palette and legibility violations of §F,** in this order of severity: F-1 (colour-only family
   identity in `summary_bound_ratio`, which also fixes the existing `summary_first_order.pdf` bug), F-8 (add
   hatches or ungroup the stacked bars), F-5 and F-6 (the ten-series panels), F-2 (stack the two panels instead
   of sharing one log axis), F-4 (draw an identically-zero Q_B as a positive statement), F-3, F-7, F-9, F-10.
10. **Report every coverage and tightness statistic twice — pooled and restricted to conditions above the
    sampling floor** — in Table 1 and in every §5.1 sentence that quotes a number. 5–31 of 52 conditions per
    frame sit under the floor; a pooled-only ρ or coverage figure is not defensible.
11. **State the slope-1.16 finding in §5.1 prose, by name, with its range [0.82, 2.37],** citing appendix
    F6(a). It is the link (L2b) that makes the ρ = 13.5 admission constructive instead of merely damaging, and
    it is the single most reusable result in the paper for the next person who tries to prove the slack.
12. **Compress §3 to 2.6–3.0 pages** by moving the proofs of 3.3 (bounding the nonlinear terms) to the
    appendix. The float budget of §A.1 assumes 3.0 pages; at the current 3.5 the plan loses Fig. 3.
13. **Adopt the stage plan of §J.1** (no `run_flow_steps` rerun; a new 12 min/frame a-priori `run_drive_norms`;
    both a-posteriori stages at n = 256 on the **full** 53-dose grid; footprints restricted to the five
    `RESIDUAL_PICKS`). This meets the 1.5 h/frame cap on every stage without thinning a single dose.
14. **Put the mixed-draw disclosure of §J.2 into §4.1 verbatim, and a draw count in every caption.** No panel
    may mix draw counts: where a §5.3 panel needs a quantity that also exists at 512 draws, recompute it on the
    first 256 draws of the same seed-2 stream (free, CPU, the arrays are draw-aligned).
15. **Never draw a local-slope curve; draw markers with intervals** (§J.3). Report θ* and r₁% as **bracketing
    intervals** between adjacent doses, in the figures and in Table 2, not as single values.

---

## J. Addendum: the 1.5 h/frame cap, mixed draw counts, and a thinner dose grid

### J.1 The cap, and what it should actually cut

Measured against the cap (53 conditions/frame, timings from each spec's own §9):

| stage, as proposed | min/frame | |
|---|---|---|
| W2: `run_flow_steps` rerun, +drive norms +Δĉ (145 s/cond) | **128** | over |
| W2: same, `--no-dc-hat` (115 s/cond) | **102** | over |
| context: stage A + stage B at n = 512 (2 s + 96 s) | **87** | at the line |
| flow: split + accumulations + footprints (155 + 75 s) | **207** | over, by 2.3× |

The coordinator's proposed reconciliation is 256 draws **and** a thinned dose grid. **Take the draws; reject the
grid thinning.** The dose axis is the x axis of every figure the paper's claims are read off — Figs. 1, 2, 3 and
4 are all dose sweeps, and Table 2's entire operating point θ* is read off the dose grid. Draw count sets the
width of an error bar; dose count sets whether a slope, a knee or a breakdown dose exists at all. Cut the
cheap axis first. There are three levers before a single dose has to go:

1. **Do not rerun `run_flow_steps` at all.** It is already ~80 min/frame, i.e. already at the cap, so anything
   added to it breaks the constraint by construction. Its two intended new products are obtainable elsewhere:
   Δĉ from the context spec's 9-minute stage A (already mandated, fix 7), and the per-step drive norm
   F_k = rms‖Π J^c_k Δc‖ from **a new, tiny, a-priori-only stage** `run_drive_norms` — one JVP per Euler step
   with tangent (0, Δc) at the *clean* states, no perturbed rollout, ≈ 13 s/condition ⇒ **12 min/frame**. This
   is strictly better than the 10.7 h rerun on three counts: it fits the cap, it keeps §5.1/§5.2's numbers at
   n = 512 **unchanged and already on disk**, and it keeps F_k on the a-priori side of the firewall. (The flow
   spec's residual stage also computes `j_dc = J^c_k Δc` and could supply F_k for free — but that would put an
   a-priori quantity behind an a-posteriori job, which is exactly what the W2 spec's firewall exists to forbid.
   Pay the 12 minutes.)
2. **Drop the O(N²) endpoint-footprint sweep from the nightly grid.** It is 75 s of the flow stage's 230 s per
   condition — a third of the whole bill — and it feeds only `flow_residual_steps` row 2 and appendix A1, both
   of which I have already moved out of the main body, and A1 only ever shows the five `RESIDUAL_PICKS`. Run
   footprints on those five conditions only: **3 min/frame instead of 66.**
3. **Both a-posteriori stages at n = 256**, on the same first 256 draws of the same seed-2 stream.

| reconciled stage | min/frame | |
|---|---|---|
| `run_drive_norms` (new, a-priori, n = 512) | 12 | OK |
| context `--phase context` (stage A) | 2 | OK |
| context `--phase forcing` (stage B), n = 256 | 42 | OK |
| flow split + accumulations, n = 256, **full 53-dose grid** | 70 | OK |
| flow footprints, `RESIDUAL_PICKS` only | 3 | OK |
| **total** | **129 min = 2.15 h/frame, 10.8 h for five frames** | |

Every stage is under the cap with margin, no dose is lost, and total GPU falls from 30.9 h to **10.8 h — two
nights, not four.** `run_state_gain` (8 min for all five frames) is unchanged. Experiment III stays out.

**Both a-posteriori stages must use the same n.** They compare ratios of paired rms values on identical clean
trajectories and hand arrays to each other (`pi_e_cc`, `j_dc`); if one runs at 512 and the other at 256 every
comparison acquires a slicing caveat and the flow spec's S2/S5 identities stop being all-draw checks. 256 for
both, recorded in `run.json`, read by the collectors rather than assumed — which the context spec already
specifies correctly.

### J.2 Disclosure of the mixed protocol

**Judgement: sensible allocation, not sloppiness — but only if declared, and it is currently not declared at
all.** The allocation is defensible on a real statistical argument: §5.1/§5.2's quantities are unpaired or
counting statistics whose resolution is set directly by n (the clean-vs-clean floor falls as n^(−1/2); Q(A) is
a binomial proportion out of n), whereas §5.3's quantities are ratios of paired rms values over *identical*
clean trajectories, where the pairing removes most of the variance and 256 draws are ample. Spending draws
where n binds is competence. It reads as sloppiness in exactly two situations, and one of them is already live:

- **It is discovered rather than declared.** Note that the draft **already** mixes protocols and says nothing:
  `dose_response_observation` comes from `run_clouds --set dose` at **1024** draws, `dose_first_order` and
  `flow_steps` come from `run_flow_steps` at **512**, and `probability_mass` mixes 512 flow draws against a
  **2048**-draw calibration set with 4096 clean draws available. That is three distinct counts in today's nine
  figures, undisclosed. Adding a fourth (256) does not create the problem; it forces the fix that was already
  owed.
- **A single panel mixes counts silently.** Two proposed panels do: context F2(a) overlays the measured W₂
  (512, from disk) with the new δ̂ terms (256); and Fig. 4 `error_anatomy` would draw the total
  Π(δ_N − δ̂¹_N) from the 512-draw store beside four channels measured at 256. **Rule: no panel may mix draw
  counts.** Where a §5.3 panel needs a quantity that also exists at 512 draws, recompute it on the **first 256
  draws of the same seed-2 stream** — free, CPU-only, and exact, because every stored array is draw-aligned on
  that stream. Then Figs. 1/2/3 are wholly 1024/512/512-draw figures, Fig. 4 is wholly a 256-draw figure, and
  the protocol boundary falls at the figure level, which is the only granularity a reader can track.
  Table 2's ρ column (drawn from the 512 store) must likewise be recomputed at 256 or carry a footnote.

**Exact sentence for §4.1** (insert as its final paragraph, headed *Source data*):

> **Source data.** All action distributions are sampled with the shared-noise coupling of §3.1 from one fixed
> seed-2 stream, so any two runs are paired draw for draw and any prefix of the stream is itself a valid paired
> sample. The dose response of Fig. 1 uses n = 1024 draws per condition. The certificate quantities of
> §§5.1–5.2 — W₂(P, Q), the paired RMS, the clean-vs-clean floor, the endpoint bound and the region mass Q(A),
> the last against 2048 held-out clean calibration draws — use n = 512, because each is an unpaired or counting
> statistic whose resolution is set directly by n: the sampling floor falls as n^(−1/2) and Q(A) is a binomial
> proportion out of n. The per-step error decomposition of §5.3 uses the first n = 256 draws of the same
> stream, because every quantity it reports is a ratio of paired rms values over identical clean trajectories,
> for which 256 draws give bootstrap intervals narrower than the effects resolved (Fig. A.x). No panel mixes
> draw counts: where §5.3 plots a quantity that also exists at 512 draws, it is recomputed on the same first
> 256 draws so the panel is internally paired. Every caption states its draw count. The dose grid is identical
> for every stage — 53 conditions per frame (8 brightness, 9 pixel-noise, 14 wrist-yaw, 11 worst-patch, 11
> random-patch) on each of five study frames, 265 conditions in all.

The last clause is why the grid must not be thinned: it is the sentence that makes the mixed draw counts read
as an allocation rather than as whatever was lying around. If the grid is *also* ragged across stages, the
paragraph stops being a design statement and becomes an apology.

**Captions needing the annotation — all six main-body displays, plus every appendix figure:**

| display | clause to append |
|---|---|
| Fig. 1 `perturbations_and_shift` | `(n = 1024 shared-noise draws per condition)` |
| Fig. 2 `bound_dose` | `(n = 512)` |
| Tab. 1 `bound_quality` | `(n = 512; region radii from 2048 held-out clean draws)` |
| Fig. 3 `region_mass` | `(n = 512 perturbed draws against a region calibrated on 2048 held-out clean draws)` |
| Fig. 4 `error_anatomy` | `(n = 256; the total is recomputed on the same 256 draws)` — the second clause is mandatory, it is the one that forestalls "why is the total different from Fig. 2?" |
| Tab. 2 `residual_dominance` | `(n = 256; ρ recomputed at n = 256)` |
| appendix `flow_residual_checks` | its S8 panel now compares 128 against **256**, not 512 — **relabel it, do not silently reuse the old text**; and say that its discriminating power is correspondingly halved |

### J.3 Figure craft at a thinner grid — and the panels that would look convincing but be under-determined

I am arguing the grid does *not* need thinning (§J.1). But the judgement is owed, and it also applies at the
**existing** grid for the families that are already sparse (brightness has 8 doses, noise 9), and to every
family once the fit windows of the context spec (clipping excluded, `ec_rel ≤ 0.10`) bite.

**Ruling: a local log–log slope computed from ~7 points must not be plotted as a curve.** At 7 doses a
two-point finite difference gives 6 estimates, each from a single pair; the flow spec's centred 3-point window
gives 5 estimates with one residual degree of freedom each, from overlapping windows, so adjacent points are
roughly two-thirds correlated. A continuous line through that, over an `axhspan(1.7, 2.3)` band, with a single
vertical tick marking where it first leaves the band, is precisely the figure that *looks* like a measured
function and *is* five correlated noisy numbers. And the tick it produces, θ*, is the operating point of every
row of Table 2.

| # | panel | why it is under-determined | fix |
|---|---|---|---|
| J-1 | **flow F2 row 2** (local slope per term per family, `axhline(2)` + `axhspan(1.7,2.3)`, θ* ticks) — inherited by my Fig. 4's θ* markers | 5 correlated estimates drawn as a curve; θ* read as a point | Plot the slope estimates as **discrete markers with vertical 95% intervals** from the window regression's standard error. A marker with an error bar says "five estimates"; a line says "a function". Never interpolate between them. |
| J-2 | **θ\* wherever it appears** (flow F2, Fig. 4, Tab. 2 col. 2, and the θ* that defines Tab. 2's whole operating point) | Its uncertainty is at least one grid spacing — ~0.45 decades at 7 doses per three decades — and is currently unreported | Define θ* by its **bracketing pair**: the last dose inside the band and the first dose outside. Draw it as a horizontal bracket on the x axis, not a vertical tick. Table 2 prints `θ* ∈ [θ_i, θ_{i+1}]`. A bracket that is a third of a decade wide is honest; a tick is not. |
| J-3 | **context F1(b) r₁% ticks** — "read off by log–log interpolation between the two doses bracketing 0.01" | At 7 doses the bracketing pair straddles ~0.45 decades, so a log-linear interpolation across it is an extrapolation wearing a interpolation's clothes | Same fix: mark r₁% as a bracketed interval on the axis and print the bracket in Table 2. If the crossing is not bracketed at all (all doses on one side), print `> θ_max` or `< θ_min`, never an extrapolated number. |
| J-4 | **slope-2 guide segments** (context F1(a), flow F2 row 1, Fig. 4) — "anchored at the smallest-dose point" | The guide's intercept then carries the noise of a *single* measurement, and the smallest dose is the one most likely to be under the sampling floor. The reader eyeballs agreement against a line placed by the worst point in the panel. | Anchor the guide at the **geometric mean of the fit-window points**, and draw it only across the span of that window, not across the whole panel. Grid density does not matter for a reference line — its anchoring does. |
| J-5 | **context spec's OLS fits** (`slope, se, 95% t-interval, R²`, "fit only if ≥ 4 window points") | The rule is correct and already in the spec, but at 7 doses minus clipped doses minus the `ec_rel ≤ 0.10` restriction it will start **firing**, and then a family silently vanishes from the figure and prints `--` in the table | Keep the rule; make the absence **visible**. A family with no fit gets its points plotted with **no line** and an explicit in-panel note `no fit (n_window = 3)`, and Table 2 prints `— (n=3)`, not a bare dash. A table with silently missing families is the specific failure mode here. |
| J-6 | **flow A2(c)** — "footprint rms at n = 128 against the split rms at n = 512" | Becomes 128 vs 256 under the new plan; the check's discriminating power halves | Relabel and restate; do not reuse the old caption. If S8's tolerance (≤ 5%) was set for 128-vs-512, re-derive it for 128-vs-256. |
| J-7 | **any panel whose x span shrinks below ~2 decades after thinning** | A log–log panel with 7 points over 1.5 decades and a slope-2 guide will "confirm" slope 2 against almost any monotone data | If thinning is forced, **thin the bottom of the grid, not the middle**: the doses below the clean-vs-clean floor are where nothing is testable anyway (`dose_response_observation.pdf` shows the interesting knee for wrist_yaw between 0.5° and 5°). Hold **≥ 5 doses above the floor per family** as a hard floor — the minimum for a 3-point-window slope sequence to yield three even loosely independent estimates. Below that, drop the family's slope claim rather than the panel. |

**Summary of the craft judgement.** With the §J.1 plan, none of this binds on the grid axis — the full 53-dose
grid survives and J-1 through J-4 become straightforward honesty improvements that should be made anyway,
because they are already true at 8 and 9 doses for brightness and noise. If the grid *is* thinned against my
recommendation, J-1, J-2 and J-3 stop being improvements and become **the difference between a defensible
Table 2 and a fabricated operating point.**

### J.4 Effect on the scores

The cap is a fact about the specs as written, so the efficiency line changes:

| spec | efficiency, as written, under the 1.5 h/frame cap | after adopting §J.1 |
|---|---|---|
| `spec_w2_prob` | **3.0** — its central new GPU item (a 128 min/frame rerun) is inadmissible, and `--no-dc-hat` at 102 min/frame is still over | 4.5 |
| `spec_aposteriori_context` | **3.5** — 87 min/frame sits on the line with no margin for the S3/S4/S6 validation pass it also specifies | 4.5 |
| `spec_aposteriori_flow` | **3.0** — 207 min/frame, 2.3× the cap, and a third of it is an O(N²) sweep feeding one appendix row | 4.5 |
| combined | **2.5** — 30.9 h over four nights, two of three stages inadmissible, ~4 h duplicated | 4.5 |

No other score moves. Accuracy is unaffected — every spec's cost table was honest, which is precisely why the
overrun was visible at all. Paper-worthiness and clarity are unaffected because the cap does not touch the
float budget, and §J.1 is designed so that it does not touch the dose grid either. **The cap costs the plan
nothing presentationally, provided grid thinning is the last lever pulled rather than the first.**
