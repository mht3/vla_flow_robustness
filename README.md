# vla_flow_robustness

## Getting started

```bash
git clone git@github.com:mht3/vla_flow_robustness.git
cd vla_flow_robustness
```

Create the environment using your favorite package manager. Here we use conda:

```bash
conda create -n vla_flow python=3.12
conda activate vla_flow
```

<details>
<summary>PyTorch on GPU</summary>
<br>
An RTX 5090 is sm_120 and needs the cu128 wheels. torchcodec 0.3.0 is the build
matching torch 2.7.

```sh
pip install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
```
</details>

<details>
<summary>PyTorch on CPU only</summary>
<br>

```sh
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cpu
```
</details>

```sh
pip install -e ".[dev]"
pip uninstall -y opencv-python && pip install "opencv-python-headless>=4.9,<4.14"


python -m jlens_vla.scripts.setup_libero
```

Check the install:

```sh
pytest tests/ 
```