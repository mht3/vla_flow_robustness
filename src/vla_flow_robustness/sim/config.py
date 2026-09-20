"""LIBERO's config file, written non-interactively: the first ``import libero.libero`` otherwise asks on stdin."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import yaml


def libero_config_path() -> Path:
    return Path(os.environ.get("LIBERO_CONFIG_PATH", Path.home() / ".libero")) / "config.yaml"


def write_config(*, force: bool = False) -> Path:
    """Point LIBERO at its installed package, unless a config already exists."""
    path = libero_config_path()
    if path.exists() and not force:
        return path
    spec = importlib.util.find_spec("libero.libero")
    if spec is None or spec.origin is None:
        raise ModuleNotFoundError("libero is not installed; `pip install 'lerobot[libero]==0.6.1'`")
    root = Path(spec.origin).parent
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.dump({
        "benchmark_root": str(root),
        "bddl_files": str(root / "bddl_files"),
        "init_states": str(root / "init_files"),
        "datasets": str(root.parent / "datasets"),
        "assets": str(root / "assets"),
    }))
    return path
