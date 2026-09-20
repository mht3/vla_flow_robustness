# vla_flow_robustness

Code for *How far does an image perturbation move a flow-matching VLA's actions?* (ICLR 2027 submission).
It measures, at one frame of a LIBERO task, how a perturbed camera image o → o' moves the action distribution of
pi0.5, and evaluates the bound B ≥ W₂(P, Q) built from the one-step identity
δ_{k+1} = J'_k δ_k + φ_k + r_k along the flow's Euler steps. `./reproduce.sh` regenerates every figure.

Five perturbation families are measured: brightness, Gaussian pixel noise and a physical wrist-camera yaw (both
cameras' raw images, re-rendered for the yaw), and the worst first-order direction of one 14 × 14 patch, on the most
sensitive patch (`patch_worst`) and on a random patch (`patch_random`), sized by ||Δo||.

| folder | what |
|---|---|
| `src/vla_flow_robustness/models` | load pi0.5; context c = VLM(o), velocity, Euler step ψ_k, sampler, J'_k by `torch.func.jvp` |
| `src/vla_flow_robustness/perturbations` | image perturbations per image index (brightness, pixel noise, contrast, saturation, hue, sharpness, zoom), physical camera rotation, patch directions |
| `src/vla_flow_robustness/sim` | a LIBERO session (env, rendering, scene edits) shared by the GUI and the analysis |
| `src/vla_flow_robustness/robustness_bound` | W₂ and the transport decomposition, the flow-deviation recursion and bound B, clean-region mass bounds, cloud geometry |
| `src/vla_flow_robustness/frame_analysis` | measurements at one saved frame: shared-noise clouds, context-change norms, velocity fields, patch Jacobians, per-step runs of the bound |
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
pip uninstall -y opencv-python && pip install "opencv-python-headless>=4.9,<4.14"   # headless rendering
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
- **Our checkpoint ships the tokenizer** (`models/pi05_libero_expert_050000/tokenizer/`). `load_policy` uses it,
  so this checkpoint never contacts the gated repository. Its weights derive from PaliGemma, so the Gemma terms of
  use still apply, including if you redistribute it.
- **Offline runs.** Once everything is cached, `HF_HUB_OFFLINE=1` stops every Hub call. A transient 429 from the
  Hub otherwise surfaces as a corrupt tokenizer file.
- **LeRobot.** `lerobot[pi,libero]==0.6.1` pulls `transformers` 5.5 with the PaliGemma/Gemma expert code. Other
  lerobot versions change `PI05Policy` internals (`embed_prefix`, `denoise_step`) that `models/pi05.py` calls.

## Model

`models/pi05_libero_expert_050000/` holds the checkpoint behind every number in the paper:

- Fine-tuned from `lerobot/pi05_libero_base` on `lerobot/libero` for 50,000 steps (batch 8, seed 1000).
- Action expert only; the vision tower and language model are frozen and bitwise equal to the base.
- bfloat16 weights; chunk size 50, 10 executed steps, N = 10 Euler steps.
- LIBERO success over 400 episodes (seed 1000): Spatial 95.0, Object 99.0, Goal 96.0, Long 94.0.
- `train_config.json` has the full recipe.

```
sha256  0bb472faa0549a3eb9c6fe807cf07e092254189f1e3f18a727e6089a1f67aec7  model.safetensors
sha256  8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6  tokenizer/tokenizer.model
```

**The public `lerobot/pi05_libero_finetuned` works too** (`--checkpoint lerobot/pi05_libero_finetuned`), including
the Jacobian analysis: it is the same PI05Policy architecture, with the same tensors, chunk size, Euler steps and
normalization statistics. Three differences to know:

- It needs the PaliGemma license above, because it ships no tokenizer.
- It sets `compile_model: true`, which `load_policy` turns off. torch.compile would also switch TF32 on globally.
- It executes 50 actions per chunk rather than 10. Π, the executed chunk, stays at the paper's 10 steps × 7 dims.

It is a full fine-tune on different data, so every number differs from the paper's.

## Reproduce the figures

```bash
./reproduce.sh             # GPU measurements, then compact data, then figures/ (~2 h on an RTX 5090, run in tmux)
./reproduce.sh figures     # CPU only, from existing results/
```

| stage | `python -m vla_flow_robustness.scripts.` | output | time (RTX 5090) |
|---|---|---|---|
| image Jacobian of the executed chunk, patch scores and directions | `run_patch_jacobian --out results/patches` | patch figures; the directions every later stage uses | ~4 min |
| dose clouds, 1024 shared-noise draws per condition (52) | `run_clouds --out results/dose --set dose` | dose_response(_context, _observation), camera_inputs, cloud_geometry | ~23 min |
| showcase clouds (256 draws) and velocity fields | `run_clouds --out results/fields --set showcase --draws 256`, `run_fields --out results/fields` | flow_fields | ~6 min |
| clean calibration draws for the region A | `run_calibration --out results/calibration` | probability_mass | ~2 min |
| per-step bound, 512 pairs, J'_k by JVP, every condition | `run_flow_steps --out results/flow_steps --all` | flow_steps, dose_first_order, probability_mass | ~80 min |
| homogeneous gain of the clean state Jacobians (a-priori) | `run_state_gain --out results/state_gain --clean results/flow_steps/clean.npz` | which draws the first-order prediction rests on | ~2 min |
| compact data | `collect_figure_data --results results --out data/figures` | `data/figures/` | ~1 min, CPU |
| figures | `make_figures --data data/figures --out figures` | `figures/*.pdf` | seconds, CPU |

Figures (`figures/`, PDF and PNG):

| figure | shows |
|---|---|
| `dose_response` | paired RMS and W₂ against each family's own level (patch directions against ‖Δo‖) |
| `dose_response_observation` | W₂ of all five families against the relative image change ‖Δo‖₂ / ‖o‖₂ (both cameras) |
| `dose_response_context` | W₂ of all five families against ‖Δc‖_op = max_l max(‖ΔK_l‖₂, ‖ΔV_l‖₂) |
| `camera_inputs_{brightness,noise,patch_worst,patch_random}` | the policy's 224 × 224 inputs (upright) at four sizes; patch figures outline the patch and zoom on it |
| `cloud_geometry_{brightness,wrist}` | the executed chunk on the clean cloud's PC1 × PC2, shared-noise arrows |
| `flow_fields` | velocity field on the clean PC plane, clean and perturbed |
| `flow_steps` | per flow step: Π δ_k, the first-order Π δ̂_k, remainder and forcing; B and ρ |
| `dose_first_order` | measured W₂ against the bound's first-order term, per family |
| `probability_mass` | Q(A), the perturbed mass inside the clean region A, and its lower bounds |
| `patch_heatmaps` | the patch score s(R) over both cameras' 16 × 16 grids, the worst and the random patch, their directions |
| `residual_channels` | the row-1 residual split into context curvature (rows 1 vs 2) and the state pair, per flow step |
| `summary_first_order_validation` | first-order relative error against ‖Δo‖, one line per frame: the check that the linearization converges |

`collect_figure_data` records, per condition and first-order row, how well the first-order term predicts rather
than only how large it is: `rel` is the per-draw relative error rms(Π(δ̂_N − δ_N)) / rms(Πδ_N), which must vanish with
‖Δo‖ wherever the linearization is valid, `corr` correlates the two per-draw magnitudes, and `n_eff` is the number of
draws the rms effectively rests on ((Σw)² / Σw² for w_i = ‖x_i‖²). A large ratio with a small `corr`, or an `n_eff` of
O(1), means the rms is not summarising the cloud and no interval should be read off it. `first_order_lo`/`_hi` give a
bootstrap interval. The dose grids reach down to θ = 0.002 because at some frames the linear regime lies well below the
levels the first runs sampled.

`run_clouds` records per condition ‖Δo‖ (`du_norm`), ‖Δo‖ / ‖o‖ (`du_rel`, where ‖o‖ ≈ 217 is measured from 0 = mid
grey, so a strong brightening exceeds 1) and the context change Δc = VLM(o') − VLM(o) over the 561 valid prefix
tokens: its Frobenius norm (`dc_fro`, the ℓ2 norm of the vectorized Δc), `dc_fro` / ‖c‖_F (`dc_fro_rel`) and the
largest per-layer spectral norm (`dc_op`). `dose.json` keeps all five. The norm on the x-axis does not enter any
measurement: Δc, the forcing φ_k, δ_k, W₂ and B are the same whichever norm sizes Δc.

Everything runs in float32 with deterministic kernels and math attention, so a rerun reproduces its outputs bit
for bit. The context c = VLM(o) is computed once per observation and shared by every batch of draws. A run records
its parameters in `run.json` and refuses to resume with different ones.

The paper's clouds (Figures 1-7 of the draft) were sampled in bfloat16. This repo reproduces those runs bit for bit
in bfloat16 (checked during the port), but it samples in float32. The change is within 3% for every perturbation
except the smallest, where bfloat16 rounding (about 8e-3 relative) is comparable to the shift itself. For example,
W₂ at brightness ×1.05 is 0.047 in float32 against 0.057 in bfloat16.

All runs use the study frame of LIBERO-object task 5 at step 40
(`frame_analysis/frames/object_t5_step40.npz`). It is re-rendered from its saved simulator state, so a physical
camera rotation and the clean image share one renderer path.

## Notation

Code names follow the paper (Section 3).

| symbol | meaning | in code |
|---|---|---|
| o, o', Δo | observation, perturbed observation, their difference | `o`, `o_prime`, `image_change` |
| c = VLM(o), Δc | frame context (the VLM's keys and values), Δc = VLM(o') − c exactly | `Policy.context`, `Context.change` |
| z_k, z'_k, z_0 | flow states of the clean and perturbed runs, shared initial noise | `z`, `z_prime`, `z0` |
| u_t^θ(z \| c), ψ_k | velocity field, Euler step ψ_k(z \| c) = z + h u | `Policy.velocity` (returns v = −u), `Policy.step` |
| J^z_k, J^c_k | ∂ψ_k/∂z and ∂ψ_k/∂c at the clean point (z_k, c) | `Policy.velocity_jvp` (tangent `dz`, and `dc` for J^c) |
| δ_k, e_k | deviation z'_k − z_k; residual of δ_{k+1} = J^z_k δ_k + J^c_k Δc + e_k | `delta`, `one_step_residual` |
| T_{k,j} | J^z_{k−1} ⋯ J^z_j (T_{j,j} = I) | `jacobian_products` |
| δ̂_k | first-order term Σ_{ℓ<k} T_{k,ℓ+1} J^c_ℓ Δc, i.e. δ̂_{k+1} = J^z_k δ̂_k + J^c_k Δc | `delta_hat_1` |
| Π, a, A | executed chunk (first 10 actions × 7 dims), action, clean region {‖a − ā‖ ≤ R} | `executed`, `clean_region` |
| W₂, B, ρ | optimal-assignment distance, bound = first-order term + accumulated residual, B / W₂ | `w2`, `bound` |
| B̂ | the first-order term alone (residual dropped): feeds the first-order predictions of eqs. 44 and 47 | `first_order` |

`run_flow_steps` stores the first-order trajectory three ways. Row 1 is the theorem's term above. Rows 2 and 3 are
diagnostic ablations: they use the exact context forcing φ_k = ψ_k(z_k | c') − ψ_k(z_k | c) in place of J^c_k Δc,
with the clean J^z_k (row 2) or the state Jacobian J^z'_k under c' (row 3).

| row | recursion | nonlinear terms left out |
|---|---|---|
| 1 `delta_hat_1` | δ̂_{k+1} = J^z_k δ̂_k + J^c_k Δc | O(‖δ‖²) + O(‖δ‖‖Δc‖) + O(‖Δc‖²) |
| 2 `delta_hat_2` | δ̂_{k+1} = J^z_k δ̂_k + φ_k | O(‖δ‖²) + O(‖δ‖‖Δc‖) |
| 3 `delta_hat_3` | δ̂_{k+1} = J^z'_k δ̂_k + φ_k | O(‖δ‖²) |

The gap between rows 1 and 2 is the error of linearizing the context. The gap between rows 2 and 3 is the context's
effect on the state sensitivity. What remains is state nonlinearity.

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
