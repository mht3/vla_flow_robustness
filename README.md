# vla_flow_robustness

Code for *How far does an image perturbation move a flow-matching VLA's actions?* (ICLR 2027 submission).
It measures, at one frame of a LIBERO task, how a perturbed camera image o → o' moves the action distribution of
pi0.5, and evaluates the paper's bound on W₂(P, Q): the shared-noise recursion
δ_{k+1} = J^z_k δ_k + J^c_k Δc + e_k along the flow's Euler steps gives W₂(P, Q) ≤ B = first-order term + two
curvature terms (Theorem 1, Section 3.3), and Theorem 2 (Section 3.4) turns B into a lower bound on the mass Q(A_c) of a clean
action region, a sublevel set of −log p. The curvature terms use operator-norm constants M_zz, M_zc, M_cc, M_VLM
computed as Hessian responses of the policy at the clean point along the perturbation's own directions, assumed to
bound the segment and checked a posteriori; nothing is a certificate, which the figures say wherever they draw B.
`./reproduce.sh` regenerates every figure.

Five perturbation families are measured: brightness, Gaussian pixel noise and a physical wrist-camera yaw (both
cameras' raw images, re-rendered for the yaw), and the worst first-order direction of one 14 × 14 patch, on the most
sensitive patch (`patch_worst`) and on a random patch (`patch_random`), sized by ||Δo||. The first three are 8-bit
operators in their own physical units. For the local analysis every family is also measured at the same sizes
‖Δo‖ = 0.01 … 500: one fixed direction per family at the frame, `u = (o_ref − o) / ‖o_ref − o‖`, scaled in float space
(`perturbations/image_direction`, the `ray_*` families). The sizes mean something different physically for each
family, but they put every local regime, and where it ends, on one axis.

| folder | what |
|---|---|
| `src/vla_flow_robustness/models` | load pi0.5; context c = VLM(o), velocity, Euler step ψ_k, sampler, J'_k by `torch.func.jvp` |
| `src/vla_flow_robustness/perturbations` | image perturbations per image index (brightness, pixel noise, contrast, saturation, hue, sharpness, zoom), physical camera rotation, patch directions |
| `src/vla_flow_robustness/sim` | a LIBERO session (env, rendering, scene edits) shared by the GUI and the analysis |
| `src/vla_flow_robustness/robustness_bound` | W₂ and the transport decomposition, the flow-deviation recursion and bound B, the regions A_c and Theorem 1, cloud geometry |
| `src/vla_flow_robustness/frame_analysis` | measurements at one saved frame: shared-noise clouds, context-change norms, velocity fields, patch Jacobians, per-step runs of the bound, Hessian responses (curvature constants) |
| `src/vla_flow_robustness/plotting` | one module per paper figure |
| `src/vla_flow_robustness/gui` | live viewer: roll out, pause at a frame, perturb an image, measure the action shift |
| `src/vla_flow_robustness/scripts` | GPU runners, `collect_figure_data`, `make_figures`, `setup_libero` |
| `models/` | checkpoints (not in git) |
| `results/`, `data/figures/`, `figures/` | GPU outputs, compact figure data, PDFs (not in git) |

## Install

Python 3.12 and a CUDA GPU (about 10 GB in bfloat16, 20 GB in float32). With conda:

```bash
conda create -n vla_flow python=3.12 && conda activate vla_flow
# RTX 50xx (sm_120) needs the cu128 wheels; torchcodec 0.3.0 matches torch 2.7
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev]"
conda install -c conda-forge "ffmpeg=7"                     # torchcodec needs the FFmpeg shared libraries
pip uninstall -y opencv-python      # headless rendering; the uninstall deletes files the headless build shares:
pip install --force-reinstall --no-deps "opencv-python-headless>=4.9,<4.14"
python -m vla_flow_robustness.scripts.setup_libero --download-assets
```

`setup_libero` writes `~/.libero/config.yaml`. Without it, the first `import libero` asks on stdin where to put
its datasets, which makes every headless run fail with `EOFError`. `--download-assets` fetches the object meshes
and textures (~400 MB, public dataset `lerobot/libero-assets`) into `~/.cache/libero/assets`. Point `LIBERO_ASSETS`
at another copy to use it instead. Rendering is offscreen through EGL (`MUJOCO_GL=egl`).

### Hugging Face access

- **PaliGemma license.** pi0.5 uses the PaliGemma tokenizer `google/paligemma-3b-pt-224`, a gated repository.
  Accept the Gemma license on its model page with your Hugging Face account, then log in once with
  `hf auth login` (older `huggingface_hub`: `huggingface-cli login`). Until then, loading a checkpoint that does not
  ship its own tokenizer fails with a 401/403 "gated repo" error, even though the policy weights are public.
- **The paper's checkpoint ships no tokenizer**, so it needs the license above. The local
  `models/pi05_libero_expert_050000/` does ship one (`tokenizer/`) and never contacts the gated repository; its
  weights derive from PaliGemma, so the Gemma terms of use still apply, including if you redistribute it.
- **Offline runs.** Once everything is cached, `HF_HUB_OFFLINE=1` stops every Hub call. A transient 429 from the
  Hub otherwise surfaces as a corrupt tokenizer file.
- **LeRobot.** `lerobot[pi,libero]==0.6.1` pulls `transformers` 5.5 with the PaliGemma/Gemma expert code. Other
  lerobot versions change `PI05Policy` internals (`embed_prefix`, `denoise_step`) that `models/pi05.py` calls.

## Model

**`lerobot/pi05_libero_finetuned`** (the public LeRobot fine-tune) is the checkpoint behind every number in the
paper, and the default of every script. Three things to know:

- It needs the PaliGemma license above, because it ships no tokenizer.
- It sets `compile_model: true`, which `load_policy` turns off. torch.compile would also switch TF32 on globally.
- It executes 50 actions per chunk; the analysis uses 10 executed steps, so S, the executed chunk, is 10 steps × 7
  dims. Chunk size 50, N = 10 Euler steps.

**`models/pi05_libero_expert_050000/`** is an alternative (`--checkpoint models/pi05_libero_expert_050000`), the
same PI05Policy architecture with the same tensors, chunk size, Euler steps and normalization statistics:

- Fine-tuned from `lerobot/pi05_libero_base` on `lerobot/libero` for 50,000 steps (batch 8, seed 1000).
- Action expert only; the vision tower and language model are frozen and bitwise equal to the base.
- bfloat16 weights; 10 executed steps.
- LIBERO success over 400 episodes (seed 1000): Spatial 95.0, Object 99.0, Goal 96.0, Long 94.0.
- `train_config.json` has the full recipe.

```
sha256  0bb472faa0549a3eb9c6fe807cf07e092254189f1e3f18a727e6089a1f67aec7  model.safetensors
sha256  8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6  tokenizer/tokenizer.model
```

Every number differs between the two.

## Reproduce the figures

```bash
./reproduce.sh             # GPU measurements, then compact data, then figures/ (~2 h on an RTX 5090, run in tmux)
./reproduce.sh figures     # CPU only, from existing results/
```

| stage | `python -m vla_flow_robustness.scripts.` | output | time (RTX 5090) |
|---|---|---|---|
| image Jacobian of the executed chunk, patch scores and directions | `run_patch_jacobian --out results/patches` | patch figures; the directions every later stage uses | ~4 min |
| clouds of the 8-bit operators, 1024 shared-noise draws per condition | `run_clouds --out results/perturbation_scale --set perturbation_scale` | camera_inputs, cloud_geometry, the clean-vs-clean line | ~23 min |
| showcase clouds (256 draws) and velocity fields | `run_clouds --out results/fields --set showcase --draws 256`, `run_fields --out results/fields` | flow_fields | ~6 min |
| clean calibration draws for the regions A | `run_calibration --out results/calibration` | probability_mass | ~2 min |
| per-step run, 512 pairs, rows 1-3 by JVP, all 105 conditions (a posteriori) | `run_flow_steps --out results/flow_steps --all` | W₂, paired RMS, rows 1-3, z', v' | ~2.6 h |
| **a-priori row 0**, Δĉ = J_VLM Δo; never evaluates VLM(o') | `run_apriori --out results/apriori --clean results/flow_steps/clean.npz` | the first-order term of B in every figure | ~35 min (each direction computed once, its sizes scaled) |
| **curvature constants** M_VLM(u), M_zz, M_zc, M_cc per flow step and draw, Hessian responses at the clean point along the perturbation's directions (a priori; flavour D), and `--uniform` for the sup over directions (flavour U) | `run_curvature --out results/curvature --clean results/flow_steps/clean.npz` | the curvature terms of B | ~2 min per direction (64 draws); `--uniform` ~1 h |
| clean-side operator norms ‖J^z_k‖, ‖J^c_k‖, ‖S T_{N,ℓ+1}‖, ‖Σ S T J^c‖ for the curvature terms (a priori, once per frame) | `run_operator_norms --out results/operator_norms --clean results/flow_steps/clean.npz` | the curvature terms of B | ~20 min (64 draws) |
| the same norms at every flow step k, ‖S T_{k,ℓ+1}‖ and ‖Σ_{ℓ<k} S T_{k,ℓ+1} J^c_ℓ‖ | `run_operator_norms ... --per-step` | bound_flow_steps | ~45 min (64 draws) |
| backbone linearization error e_c = Δc − Δĉ (a posteriori), and with `--clean` the exact forcing and row 1's full-state norm for the bound with the true Δc | `run_context_error --out results/context_error --clean results/flow_steps/clean.npz` | `context_error` of each condition, the true-Δc curve | ~4 min |
| three-way split of the one-step residual (a posteriori) | `run_flow_residuals --out results/flow_residuals --clean results/flow_steps/clean.npz` | residual_split | ~1.5 h for the 55 non-ray conditions |
| homogeneous gain of the clean state Jacobians (a priori) | `run_state_gain --out results/state_gain --clean results/flow_steps/clean.npz` | summary_state_gain | ~9 min |
| compact data | `collect_figure_data --results results --out data/figures` | `data/figures/` | ~1 min, CPU |
| figures | `make_figures --data data/figures --out figures` | `figures/*.pdf`, `figures/appendix/*.pdf` | seconds, CPU |
| cross-frame figures and tables | `make_summary --data data/figures/<model> --out figures/<model>/summary` | `summary_*`, `table_*.csv` | seconds, CPU |

The a-priori / a-posteriori line is physical: `run_apriori` and `run_state_gain` read the clean observation, the image
change o' − o and the clean trajectory, and nothing else; every other GPU stage evaluates the policy at o'. The
collector takes row 0 only from an `apriori/` run whose `run.json` and per-condition ‖Δo‖ match the `flow_steps/`
run, and records which context drove the first-order term as `bound.context` (`estimated` or `exact`).

Figures, PDF and PNG. The main body's figures are written to `figures/<model>/<frame>/`, the rest to `appendix/`. The main body shows six families (`style.MAIN_SCALE`: brightness, pixel noise, contrast, zoom, Gaussian blur, wrist yaw) in 2 × 3 grids; the appendix repeats each figure for the others (`style.APPENDIX_SCALE`: the two patch directions, hue, saturation). Each ‖Δo‖ panel ends a little after its first-order prediction diverges (`perturbation_scaling.prediction_limit`: 3× the first size ≥ 0.1 where it is off by > 10%), and the prediction and bound figures share their ranges, so the gap between them is the curvature terms.

| figure | shows |
|---|---|
| `perturbation_scaling_observation` | one panel per family: W₂, paired RMS, the a priori W₂ bound (dashed), the bound with the measured Δc (dotted), and the unpaired W₂(P, P) (dash-dot) |
| `perturbation_scaling_observation_prediction` | the same with every curvature constant set to 0: the first term of eq. 47 (dashed) and row 1 (dotted), over the same ranges |
| appendix: `perturbation_scaling` | the 8-bit operators in physical units and the two patch directions in ‖Δo‖ |
| `bound_flow_steps_0.01`, `_0.05` | the W₂ bound at every flow step k (the theorem on the flow stopped at k) against W₂(P_k, Q_k) and paired RMS, one 2 × 3 figure per size |
| `probability_mass_0.7`, `_0.8`, `_0.95` | Q(A_c) on the common axis, one figure per clean coverage of the sublevel set A_c (of −log p for a kernel density estimate on the leading two principal components of the clean chunk, `collect_figure_data.REGION_PCS`, `REGION_DENSITY`): the Monte Carlo estimate, Theorem 2 at the W₂ bound (with the band of B's interval) and at our bound with the true Δc, and P̂(A_c) |
| `first_order_ablation` | the relative error of rows 0-3: what the backbone's linearization, the context curvature and the state curvature each cost |
| appendix: `bound_ratio` | the a priori bound and the bound with the measured Δc divided by the measured W₂, per family: 1 is tight, and where each curve leaves 1 is where it starts to diverge |
| appendix: `region_pc_plane` | the clean calibration draws on the plane of the two leading principal components, coloured by the smallest A_c holding them, with the boundary f = c of each set: level sets of the data's kernel density estimate, nested |
| appendix: `flow_steps` | per Euler step: W₂(P_k, Q_k), paired RMS and the recorded B_k |
| appendix: `perturbation_scaling_context` | W₂ against ‖Δc‖_op = max_l max(‖ΔK_l‖₂, ‖ΔV_l‖₂) |
| appendix: `perturbation_examples` | the policy input at five sizes per class, with the physical level each stands for |
| appendix: `cloud_geometry_*`, `flow_fields`, `patch_heatmaps` | the clouds on the clean PC plane, the velocity field, the patch scores |
| summary: `summary_first_order_validation` | every frame: the median per-draw relative error (above) and the ratio of rms the bound is built from (below) against ‖Δo‖ |
| summary: `summary_state_gain` | per frame, n_eff of the clean flow's endpoint gain ‖S T_{N,0} w‖, one point per random tangent |
| summary: `table_linear_range.csv`, `table_error_channels.csv` | the size up to which the first-order error stays under 10%, by both statistics, with the gain n_eff; the dominant error channel where it first exceeds 10% |

Every ‖Δo‖ axis is logarithmic from 1e-4 to 20, and a family is drawn from its first size whose measured shift clears ten times the float32 floor of the run (`style.shown`; the floor is the family's 1e-4 control): below it the measured W₂ is roundoff, not the true W₂, while the a priori bound (a jvp) has no floor. The patches start at 1e-4 or 1e-3, the whole-image rays at 1e-2 (1e-1 for brightness on spatial_t0). On every drawn point B ≥ W₂. A marker is drawn hollow where its number does not summarise its cloud: the rms rests on fewer than 10 of the draws
(`n_eff`, or `n_eff_resid` for an error), or the measured shift is within ten float32 floors of its direction. The
floor is measured by one control per common-scale family at ‖Δo‖ = 1e-4, a step too small to move the actions: what
it reads is the roundoff of VLM(o') carried through the flow, which the a-priori row, a jvp, does not have.

Brightness, pixel noise and the wrist yaw act on uint8 pixels, so their perturbation grids stop at brightness ×1.02,
noise std 0.005 and 0.05°: below that a smaller level does not shrink ‖Δo‖ along a fixed direction, it turns the
direction as the rounding threshold sweeps the histogram, and at brightness ×1.002 the image is bitwise unchanged.
`run_flow_steps` refuses a condition whose ‖Δo‖ is 0. The patch directions perturb in the float domain and reach
‖Δo‖ / ‖o‖ ≈ 5e-5, three decades below brightness ×1.05, so until the common-scale rays they were the only sweep that probed the linear
regime of the bound.

`collect_figure_data` records, per condition and first-order row, how well the first-order term predicts rather
than only how large it is: `rel` is the ratio of rms over draws, rms(S(δ̂_N − δ_N)) / rms(S δ_N), which must vanish
with ‖Δo‖ wherever the linearization is valid, `rel_median` is the median of the per-draw ratios and says the same
thing without letting a couple of draws speak for the cloud, `corr` correlates the two per-draw magnitudes, and
`n_eff` is the number of draws the rms effectively rests on ((Σw)² / Σw² for w_i = ‖x_i‖²). A large ratio with a small `corr`, or an `n_eff` of
O(1), means the rms is not summarising the cloud and no interval should be read off it. `first_order_lo`/`_hi` give a
bootstrap interval.

`run_clouds` records per condition ‖Δo‖ (`du_norm`), ‖Δo‖ / ‖o‖ (`du_rel`, where ‖o‖ ≈ 217 is measured from 0 = mid
grey, so a strong brightening exceeds 1) and the context change Δc = VLM(o') − VLM(o) over the 561 valid prefix
tokens: its Frobenius norm (`dc_fro`, the ℓ2 norm of the vectorized Δc), `dc_fro` / ‖c‖_F (`dc_fro_rel`) and the
largest per-layer spectral norm (`dc_op`). `perturbation_scale.json` keeps all five. The norm on the x-axis does not enter any
measurement: Δc, the forcing φ_k, δ_k, W₂ and B are the same whichever norm sizes Δc.

Everything runs in float32 with deterministic kernels and math attention, so a rerun reproduces its outputs bit
for bit. The context c = VLM(o) is computed once per observation and shared by every batch of draws. A run records
its parameters in `run.json` and refuses to resume with different ones.

The paper's clouds (Figures 1-7 of the draft) were sampled in bfloat16. This repo reproduces those runs bit for bit
in bfloat16 (checked during the port), but it samples in float32. The change is within 3% for every perturbation
except the smallest, where bfloat16 rounding (about 8e-3 relative) is comparable to the shift itself. For example,
W₂ at brightness ×1.05 is 0.047 in float32 against 0.057 in bfloat16.

Five study frames are measured (`frame_analysis/frames/*.npz`, `./reproduce_frames.sh`), each rolled out with
`lerobot/pi05_libero_finetuned` from initial state 0 with reset seed 1000, and the results on disk under
`results/pi05_libero_finetuned/<frame>/` were all produced with that public checkpoint:

| frame | scene | phase |
|---|---|---|
| `object_t5_step40` | LIBERO-object task 5 (tomato sauce → basket) | approach, step 40 |
| `object_t5_pregrasp` | the same scene | 2 steps before the gripper closes (step 53) |
| `object_t2_step25` | LIBERO-object task 2 (salad dressing → basket) | approach, step 25 |
| `spatial_t0_step20` | LIBERO-spatial task 0 (bowl between plate and ramekin) | approach, step 20 |
| `spatial_t2_pregrasp` | LIBERO-spatial task 2 (bowl from table center) | 2 steps before the grasp (step 38) |

A frame is re-rendered from its saved simulator state, so a physical camera rotation and the clean image share one
renderer path. The frames differ most in how unevenly the clean flow amplifies a displacement (`summary_state_gain`):
the first-order rms rests on 1-4 of 512 draws at three of them and on about 400 at `spatial_t0_step20` and
`object_t2_step25`, which is why per-frame figures carry hollow markers and the tables report two statistics.

## Notation

Code names follow the paper (Section 3).

| symbol | meaning | in code |
|---|---|---|
| o, o', Δo | observation, perturbed observation, their difference | `o`, `o_prime`, `image_change`, `apriori.image_tangent` |
| c = VLM(o), Δc | frame context (the VLM's keys and values), Δc = VLM(o') − c exactly (a posteriori) | `Policy.context`, `Context.change` |
| J_VLM, Δĉ, e_c | the backbone's Jacobian at the clean o; Δĉ = J_VLM Δo (eq. 54, a priori); e_c = Δc − Δĉ (eq. 63) | `apriori.context_tangent`, `run_context_error` |
| z_k, z'_k, z_0 | flow states of the clean and perturbed runs, shared initial noise | `z`, `z_prime`, `z0` |
| u_t^θ(z \| c), ψ_k | velocity field, Euler step ψ_k(z \| c) = z + h u | `Policy.velocity` (returns v = −u), `Policy.step` |
| J^z_k, J^c_k | ∂ψ_k/∂z and ∂ψ_k/∂c at the clean point (z_k, c) | `Policy.velocity_jvp` (tangent `dz`, and `dc` for J^c) |
| δ_k, e_k | deviation z'_k − z_k; residual of δ_{k+1} = J^z_k δ_k + J^c_k Δc + e_k | `delta`, `one_step_residual` |
| e^zz_k, e^cc_k, e^zc_k | the state, context and mixed parts of e_k (eqs. 67-69) | `flow_residuals.residual_run` |
| T_{k,j} | J^z_{k−1} ⋯ J^z_j (T_{j,j} = I) | `jacobian_products` |
| S, a, A_c | selector of the executed chunk (first 10 actions × 7 dims), a = S z_N (eq. 11), clean region A_c = {a : f(a) ≤ c} with f = −log p of a Gaussian kernel density estimate on the leading `REGION_PCS` = 2 principal components of the clean chunk, fitted to the clean calibration draws (a highest-density region of the data on that plane, extended along the other coordinates; eqs. 51, 57; `REGION_DENSITY = "gaussian"` gives ellipsoids instead, in any number of components). The components were chosen after measuring: in all 70 dimensions a Gaussian's smallest eigenvalue (≈1e-5) sets the margin at ≈0.01 action units and Theorem 2 is empty at every measured W₂ while Q(A_c) stays ≈0.95 | `transport.executed`, `region.fit_kde`, `region.level` |
| W₂ | optimal-assignment distance between the executed chunks of the two runs | `w2` |
| B | Theorem 1 (eq. 47): the a priori first-order term + the backbone-curvature term (M_VLM/2)‖Δo‖² rms‖ΣSTJ^c‖_op + the flow-curvature term | `bound` record of `flow_steps.json`; `flow_deviation.context_slack`, `flow_slack` |
| r_k, q_k, ρ_c | the a-priori envelope of ‖δ_k‖: r_k = ‖δ̂_k‖ + q_k with row 0 carried exactly per draw and the operator norms applied to the error q_k only (the refinement of draft 14's eq. 46, whose form is kept as `B_eq46` in `flow_steps.json`); ρ_c bounds ‖Δc‖ (eq. 44) | `flow_deviation.envelope` |
| M_zz, M_zc, M_cc, M_VLM | the operator-norm curvature constants (‖∇²f[v,w]‖ ≤ M‖v‖‖w‖). **Computed here** as Hessian responses at the clean point along the directions the perturbation takes a priori (row 0's δ̂_k, Δĉ, u = Δo/‖Δo‖; flavour D, per flow step and draw), by nested `torch.func.jvp` on the action expert and a central difference of the backbone's jvp on an ε ladder; `--uniform` estimates the sup over directions (flavour U). Assumed to bound the segment, checked a posteriori with the eq. 56 ratios (`flow_deviation.violations`, a refutation is an excess of more than 10%, the numerical accuracy of the constants and ratios); a refuted point is drawn hollow | `frame_analysis.curvature`, `flow_deviation.curvature_ratios`, `violations` |
| d(a) | the margin of a clean action to leaving A_c (eq. 52): the distance to the set's boundary read from a distance transform of the set on a 600² grid, one cell diagonal short (a lower bound, as the paper allows); exact for the Gaussian ellipsoid; 0 outside | `region.margin` |
| Theorem 2 | Q(A_c) ≥ sup_λ {E_P[min{1, λ d(a)²}] − λB²} (eqs. 53, 60), solved exactly at λ ∈ {0} ∪ {1/d_i²}; equal to the fractional knapsack 1 − m_out(B) by LP duality (a test) | `region.mass_bound` |

`flow_deviation.bound` is a different, a-posteriori sum (first-order term + the *measured* accumulated residual) kept
for the ablation; it is not the paper's B. In code `alpha` is a confidence level. Every norm on a map is a spectral
norm and every norm on a vector the ℓ2 norm of its vectorized form (the K/V tensors' Frobenius norm); the table at the
top of `flow_deviation.py` lists which are exact and which power-iteration estimates from below.

The first-order trajectory is stored four ways, each removing one approximation. Row 0 is the paper's a-priori term
and comes from `run_apriori`; rows 1-3 need the perturbed forward pass and come from `run_flow_steps`. All four use the
state Jacobian at the clean state z_k; row 3 evaluates it under the perturbed context c'.

| row | recursion | what it still leaves out |
|---|---|---|
| 0 `delta_hat_prior` | δ̂_{k+1} = J^z_k δ̂_k + J^c_k Δĉ | J^c_k e_c + e^cc_k + e^zz_k + e^zc_k |
| 1 `delta_hat_1` | δ̂_{k+1} = J^z_k δ̂_k + J^c_k Δc | e^cc_k + e^zz_k + e^zc_k |
| 2 `delta_hat_2` | δ̂_{k+1} = J^z_k δ̂_k + φ_k, φ_k = ψ_k(z_k \| c') − ψ_k(z_k \| c) (eq. 64) | e^zz_k + e^zc_k |
| 3 `delta_hat_3` | δ̂_{k+1} = J^z_k\|_{c'} δ̂_k + φ_k | the state curvature |

So the rows telescope into the accumulated channels of Section 4.4, exactly, at every flow step
(`flow_deviation.residual_channels`): row 1 − row 0 = Σ_ℓ T_{k,ℓ+1} J^c_ℓ e_c, the backbone's linearization;
row 2 − row 1 = Σ_ℓ T_{k,ℓ+1} e^cc_ℓ, the context curvature; δ − row 2 = Σ_ℓ T_{k,ℓ+1} (e^zz_ℓ + e^zc_ℓ), the state pair.
Each is that residual propagated through the remaining clean state Jacobians to the step it is read at.

The checkpoint's velocity v runs in reversed time: u_{t_k}(z | c) = −v(z, 1 − t_k), so ψ_k(z) = z − v / N.

## GUI

```bash
python -m vla_flow_robustness.gui                  # http://127.0.0.1:8088
python -m vla_flow_robustness.gui --dtype float32  # ~19 GB VRAM
```

To measure the paper frame: keep the initial state at 0, set *pause at step* to 40, start the rollout, choose an
image effect, then press *Measure this frame*.

## Tests

```bash
pytest tests/
```

`gpu` tests need CUDA and the checkpoint in `models/`, and `sim` tests need LIBERO; both skip otherwise.
`tests/migration/` checks the port against the scratch repo's stored runs (`VFR_SCRATCH`) and skips without them.
Delete it once the migrated data is confirmed.
