# Robustness Margins for Flow-Matching VLA Policies

Official code for **Robustness Margins for Local Visual Perturbations in
Vision–Language–Action Policies with Flow Matching** (under review at ICLR 2027).
[Read the paper](paper/VLA_Robustness_Margins_ICLR_2027.pdf).

Given one observation and a visual perturbation, calculate the numerical
Wasserstein-2 bound (Theorem 1) and clean-action retention estimates (Theorem 2
and Corollary 1). The interactive LIBERO viewer lets you explore perturbations.

[![Figure 1: shared-noise clean and perturbed flows, the first-order prediction, and the bounding tube.](docs/assets/figure1.png)](paper/VLA_Robustness_Margins_ICLR_2027.pdf#page=2)

**Figure 1.** Clean and perturbed conditioning share the same initial noise.
The yellow dashed curve gives the first-order prediction; the green tube bounds
the nonlinear deviation, leading to a bound on the shift in the action distribution.

## Setup

From the repository root:

```bash
conda env create -f environment.yml
conda activate vla_flow
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e '.[dev]'
```

GUI dependencies are optional (see below). With the conda environment activated,
`pip` and `pytest` use that environment directly; `python -m` is unnecessary.
The `.` in `pip install -e .` means the current repository and is required.

## Pretrained models and datasets

We use the LeRobot conversions of π0.5:

| Evaluation | Hugging Face checkpoint | Dataset |
|---|---|---|
| LIBERO | [lerobot/pi05_libero_finetuned](https://huggingface.co/lerobot/pi05_libero_finetuned) (now redirects to `_v044`) | [LIBERO benchmark](https://github.com/Lifelong-Robot-Learning/LIBERO), [LeRobot dataset](https://huggingface.co/datasets/HuggingFaceVLA/libero) |
| DROID | [lerobot/pi05_droid](https://huggingface.co/lerobot/pi05_droid) | [DROID](https://droid-dataset.github.io/), [data and download instructions](https://droid-dataset.github.io/droid/the-droid-dataset.html) |

Accept the license for the [PaliGemma tokenizer](https://huggingface.co/google/paligemma-3b-pt-224),
then authenticate and download either checkpoint. These pinned revisions retain
the checkpoint layouts used here; the DROID download includes its tokenizer and
normalization statistics.

```bash
hf auth login
hf download lerobot/pi05_libero_finetuned_v044 \
  --revision 7152f13e34c6c115d808aea0e5d08aca74eac14b --local-dir models/pi05_libero
hf download lerobot/pi05_droid \
  --revision 72824c0a93f00ce5bb8bedb7feb58953ba1da364 --local-dir models/pi05_droid
```

The full datasets are unnecessary for the included examples. To obtain more
LIBERO observations, use `hf download HuggingFaceVLA/libero --repo-type dataset
--local-dir data/libero`. DROID's official download guide also provides a
100-episode sample (`gs://gresearch/robotics/droid_100`).

## Analyze a frame

The included examples are the black-bowl and cream-cheese LIBERO observations
and the DROID towel observation from the paper. Start with:

```bash
vla-analyze --checkpoint models/pi05_libero \
  --frame examples/spatial_t0_step20.npz --profile libero_spatial \
  --perturbation brightness --strength 0.1 --output results/black_bowl/brightness_run
```

The default perturbation is a 10% brightness gain on the wrist camera. To compare a specific
pair of observations, replace the perturbation options with
`--perturbed-frame path/to/perturbed.npz`. State and instruction must match.

```bash
# Add the paper's five-PC, 95%-coverage action-retention calculation.
vla-analyze --checkpoint models/pi05_libero \
  --frame examples/object_t1_step10.npz --profile libero_object \
  --perturbation brightness --strength 0.1 --retention --output results/cream_cheese/retention_run

# Blur the DROID towel patch: sigma 3.22 pixels, a 28 x 28 region.
vla-analyze --checkpoint models/pi05_droid \
  --frame examples/droid_towel.npz --profile droid \
  --perturbation blur --strength 3.22 --patch 90 82 28 28 --output results/droid/blur_run
```

`--camera image` selects the exterior camera. `--patch TOP LEFT HEIGHT WIDTH`
uses coordinates in the **224 × 224 preprocessed image**, without display
mirroring; omit it for the whole camera. Supported operators are brightness,
contrast, saturation (additive gains), noise (pre-clipping L2 magnitude in
model pixels), blur (sigma in pixels), and warp (swirl angle in radians).

Each run writes `summary.json` with the bound, first-order and nonlinear terms,
translation-adjusted residual budget, empirical W2, paired RMS, numerical settings,
and input hashes. `samples.npz` contains action samples, initial noise, first-order
responses, tube radii, operator norms, curvature estimates, and the model images.
With `--retention`, it also saves the independent fitting/calibration/evaluation
clouds and reports both retention estimates and observed coverage. Use a new
output directory for each run.

### Sweep context-displacement levels

Pass `--delta-c` instead of `--strength` to calibrate the perturbation to each
requested **context norm** $\|\Delta c\|_F$ and calculate its bound:

```bash
vla-analyze --checkpoint models/pi05_libero \
  --frame examples/spatial_t0_step20.npz --profile libero_spatial \
  --perturbation brightness contrast --delta-c 25 50 100 150 250 375 500 \
  --output results/black_bowl/global_sweep

vla-analyze --checkpoint models/pi05_droid \
  --frame examples/droid_towel.npz --profile droid \
  --perturbation noise blur saturation warp --patch 90 82 28 28 \
  --delta-c 25 50 100 150 250 375 500 --output results/droid/patch_sweep
```

Each perturbation has a tqdm bar showing completed levels and the current
calibration/bound stage. All levels share the same action noise and perturbation
seed. Strength is calibrated to within 0.2% of the requested norm; the saved
results and plots use the **measured** norm. If a target cannot be reached, the
command reports it and keeps completed levels. `--max-strength` overrides the
operator's search limit. Add `--retention` to evaluate retention at every level;
the three independent clean clouds are reused across the sweep.

Results live under three gitignored folders: `results/black_bowl/`,
`results/cream_cheese/`, and `results/droid/`. Use a new subfolder for each run.
For a sweep, each operator gets `sweep.csv`, `sweep.json`,
`bound_vs_delta_c.png` / `.svg`, and a `perturbations.png` contact sheet.
Each `dc_<level>/` contains `summary.json`, `samples.npz`, `clean.png`,
`perturbed.png`, and `comparison.png`. With one operator, its files go directly
in the output folder. PNGs are display previews; NPZ files preserve numerical
precision. New previews use the model-image orientation.

The local `paper_sweep/` subfolders contain recovered paper runs for these
three observations, with source paths and numerical settings in `provenance.json`.
These generated files are not distributed through Git; the commands above
produce new sweeps after downloading the models.

### Your own input

Save an NPZ with these four keys; no pickled objects or simulator state is needed:

```python
import numpy as np

np.savez_compressed(
    "frame.npz",
    image=exterior_rgb,        # uint8 [H, W, 3], RGB
    wrist_image=wrist_rgb,     # uint8 [H, W, 3], RGB
    state=robot_state,         # float32 [8], raw checkpoint state coordinates
    instruction=np.array("pick up the bowl"),  # scalar Unicode string
)
```

For LIBERO, `state` is end-effector position (3), axis-angle orientation (3),
and the two gripper joint positions (2). Supply camera images in LeRobot's
orientation: its LIBERO environment processor flips both raw simulator image
axes. The included examples already use that orientation. The checkpoint's
preprocessor handles normalization and state tokenization.

For DROID, `state` is seven joint positions followed by gripper position;
`image` is `exterior_image_1_left` and `wrist_image` is `wrist_image_left`.
The adapter uses the checkpoint's quantile statistics, SentencePiece tokenizer,
and uint8 resize/padding order from the paper's DROID analysis. The included
DROID example preserves the paper's already-resized 224 × 224 pixels. Actions are
measured in **normalized checkpoint coordinates**, before postprocessing.

## Numerical defaults

All presets use float32 and 10 Euler steps. These are the paper's main-study
budgets (Appendices A.2–A.4), with seed 0 for action noise and search directions.

| Preset | Selected actions | Power iterations | Boundary directions | Interpolation points | First-order / curvature / empirical draws |
|---|---|---:|---:|---:|---:|
| `libero_spatial` | 10 steps × 7 coordinates | 10 | 6 | 7 | 128 / 8 / 512 |
| `libero_object` | 10 steps × 7 coordinates | 10 | 4 | 5 | 128 / 8 / 512 |
| `droid` | 15 steps × 8 coordinates | 100 | 6 | 7 | 8 / 8 / 8 |


Retention defaults to three independent sets of 2048 clean samples: PCA/KDE
fitting, density-threshold calibration, and evaluation. It uses
`scipy.stats.gaussian_kde` with Scott's bandwidth, five principal components,
95% coverage, and the analytic KDE margin lower bound from Appendix A.4.
Corollary 1 translates the clean evaluation samples by the mean predicted
response and uses the centered-response residual budget. Retention seeds are
1001, 1002, and 1003 plus `--noise-seed`.

Override budgets with `--power-iterations`, `--directions`,
`--interpolation-points`, `--first-order-draws`, `--curvature-draws`,
`--empirical-draws`, or `--retention-draws`. `--batch-size` defaults to 8;
changing batching can slightly change float32 results. `--help` lists all options.

## Interactive GUI

```bash
pip install -e '.[gui]'
vla-setup-libero --download-assets
vla-gui --checkpoint models/pi05_libero --open
```

Open `http://127.0.0.1:8088`. Run/pause a LIBERO rollout, change image effects,
camera pose, or scene objects, and select **Measure this frame** to compare
camera inputs, action distributions, and velocity fields. The viewer uses the
checkpoint's inference dtype by default; add `--dtype float32` for analysis.
The GUI is for LIBERO; offline frame analysis supports both LIBERO and DROID.

## Code and checks

```text
src/vla_flow_robustness/
  bound.py         first-order response, tube recursion, Theorem 1
  numerics.py      reusable power iteration and directional Hessians
  retention.py     SciPy KDE region, margin, Theorem 2 / Corollary 1
  transport.py     empirical action-distribution distances
  frames.py        portable frame input
  sweeps.py        SciPy calibration of perturbation strength to delta c
  results.py       data bundles, image previews, and sweep plots
  cli.py           frame-analysis command
  models/          pi0.5 context, flow, and preprocessing adapters
  perturbations/   image effects and camera transforms
  gui/, sim/       optional interactive LIBERO viewer
examples/          three observations from the paper
paper/             paper PDF
```

```bash
pytest tests/
ruff check src tests
```

Tests compare operator norms against SVD, derivatives and bounds against analytic
flows, retention against a transport linear program, and exercise frame inputs
and GUI measurements (simulator tests skip if GUI dependencies are absent).

## Citation

If you use this code in your research, please cite the software repository:

```bibtex
@misc{taylor2026vlaflowrobustness,
  author       = {Taylor, Matt},
  title        = {{VLA Flow Robustness}: Code for Robustness Margins for Flow-Matching VLA Policies},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/mht3/vla_flow_robustness}
}
```

An arXiv citation for the paper will be added when available.
