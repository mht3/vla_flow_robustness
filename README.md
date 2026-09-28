# Robustness Margins for Local Visual Perturbations in Vision–Language–Action Policies with Flow Matching

Under review at ICLR 2027. Paper: [`paper/iclr_paper.pdf`](paper/iclr_paper.pdf)

## Abstract

Vision-language-action (VLA) policies often remain effective under visual disturbances such as changes in lighting,
but it is not well understood why their behavior is insensitive to some perturbations and highly sensitive to others.
As a first step toward understanding this robustness, we study a more local question: given a fixed observation and a
perturbation to its visual conditioning, how much can the distribution of executed action chunks change? We formulate
this question probabilistically and derive a local bound on the shift of the action distribution under small
perturbations. The bound depends on the magnitude and direction of the input perturbation together with the
sensitivity of the policy's flow to its conditioning variable, characterized through the Jacobian. This provides a way
to relate perturbations in observation space to changes in the distribution of sampled actions without making
assumptions about downstream task success. We empirically study this relationship in LIBERO using several classes of
visual perturbations and compare the predicted sensitivity with the observed shifts in action distributions. Our
results provide an initial framework for analyzing VLA robustness through the geometry of how conditioning
perturbations propagate through the generative action policy.

![Visual perturbations on LIBERO](assets/fig1_perturbations.png)
*Visual perturbations on LIBERO at context-displacement magnitudes ‖Δc‖_F = 250 and 500.*

![Wasserstein-2 bound](assets/fig2_w2_bound.png)
*Measured action-distribution shift and the Theorem 1 bound across perturbation magnitudes (black bowl task).*

![Probabilistic action retention](assets/fig4_retention.png)
*Clean and perturbed actions on the leading principal components under a brightness perturbation.*

## File structure

```
src/vla_flow_robustness/
  models/            pi0.5 loading, context, flow sampler, Jacobians
  perturbations/     image and patch perturbations
  sim/               LIBERO environment
  robustness_bound/  W2 bound and clean-action regions
  frame_analysis/    measurements at a saved frame
  plotting/          paper figures
  gui/               interactive viewer
  scripts/           experiment runners
tests/
tables/              paper tables
paper/               paper PDF
reproduce.sh         regenerate results and figures
```

## Environment setup

Python 3.12 and a CUDA GPU (about 10 GB in bfloat16, 20 GB in float32).

```bash
conda create -n vla_flow python=3.12 && conda activate vla_flow
# RTX 50xx (sm_120) needs the cu128 wheels; torchcodec 0.3.0 matches torch 2.7
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev]"
conda install -c conda-forge "ffmpeg=7"   # torchcodec needs the FFmpeg shared libraries
pip uninstall -y opencv-python            # headless rendering
pip install --force-reinstall --no-deps "opencv-python-headless>=4.9,<4.14"
python -m vla_flow_robustness.scripts.setup_libero --download-assets
```

pi0.5 uses the gated PaliGemma tokenizer (`google/paligemma-3b-pt-224`): accept the Gemma license on its Hugging Face
page, then run `hf auth login`.
