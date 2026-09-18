"""Write LIBERO's config file non-interactively.

``libero.libero.__init__`` prompts on stdin the first time it is imported
("Do you want to specify a custom path for the dataset folder? (Y/N)"), which
turns any headless run -- a test, a CI job, a background rollout -- into an
``EOFError``. Writing the config up front removes the prompt.

    python -m jlens_vla.scripts.setup_libero
"""

from __future__ import annotations

import argparse
import importlib.util
import os

import yaml


def libero_config_path() -> str:
    root = os.environ.get("LIBERO_CONFIG_PATH", os.path.expanduser("~/.libero"))
    return os.path.join(root, "config.yaml")


def write_config(*, force: bool = False) -> str:
    path = libero_config_path()
    if os.path.exists(path) and not force:
        return path

    spec = importlib.util.find_spec("libero.libero")
    if spec is None or spec.origin is None:
        raise ModuleNotFoundError(
            "libero is not installed; `pip install 'lerobot[libero]==0.6.1'`"
        )
    root = os.path.dirname(spec.origin)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(
            {
                "benchmark_root": root,
                "bddl_files": os.path.join(root, "./bddl_files"),
                "init_states": os.path.join(root, "./init_files"),
                "datasets": os.path.join(root, "../datasets"),
                "assets": os.path.join(root, "./assets"),
            },
            f,
        )
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="overwrite an existing config")
    args = ap.parse_args()

    path = write_config(force=args.force)
    with open(path) as f:
        cfg = yaml.safe_load(f)
    print(f"LIBERO config: {path}")
    for key, value in cfg.items():
        # `assets` is downloaded from the Hub on first use, and `datasets` is
        # only needed for training -- neither missing path is an error here.
        print(f"  {key:16s} exists={os.path.exists(value)}  {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
