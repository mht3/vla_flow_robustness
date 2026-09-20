import importlib.util
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # must precede CUDA init for bit-exact float32 runs

import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "models" / "pi05_libero_expert_050000"
SCRATCH = Path(os.environ.get("VFR_SCRATCH", ROOT.parent / "empirical_and_theoretical_scratch_work"))


def _cuda() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


def pytest_collection_modifyitems(config, items):
    no_gpu = not (_cuda() and CHECKPOINT.is_dir())
    no_sim = importlib.util.find_spec("libero") is None
    for item in items:
        if "gpu" in item.keywords and no_gpu:
            item.add_marker(pytest.mark.skip(reason=f"needs CUDA and {CHECKPOINT}"))
        if "sim" in item.keywords and no_sim:
            item.add_marker(pytest.mark.skip(reason="needs the LIBERO simulator"))


@pytest.fixture(scope="session")
def checkpoint() -> Path:
    return CHECKPOINT


@pytest.fixture(scope="session")
def results() -> Path:
    """The scratch repo's stored runs, for the migration checks."""
    path = SCRATCH / "experiments" / "results"
    if not path.is_dir():
        pytest.skip(f"scratch results not found at {path} (set VFR_SCRATCH)")
    return path


@pytest.fixture(scope="session")
def figure_data() -> Path:
    path = ROOT / "data" / "figures"
    if not path.is_dir():
        pytest.skip("run `python -m vla_flow_robustness.scripts.collect_figure_data` first")
    return path
