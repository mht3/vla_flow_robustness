"""Write LIBERO's config file non-interactively, and optionally download its assets.

    python -m vla_flow_robustness.scripts.setup_libero [--download-assets]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from ..sim.config import write_config


def download_assets() -> None:
    """Object meshes and textures (~400 MB) into ~/.cache/libero/assets; LIBERO otherwise fetches them on first use."""
    from libero.libero.utils.download_utils import download_assets_from_huggingface  # needs the config written

    download_assets_from_huggingface()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="overwrite an existing config")
    ap.add_argument("--download-assets", action="store_true")
    args = ap.parse_args()

    path = write_config(force=args.force)
    print(f"LIBERO config: {path}")
    for key, value in yaml.safe_load(path.read_text()).items():
        # `assets` resolves to ~/.cache/libero when missing, and `datasets` is only needed for training.
        print(f"  {key:16s} exists={Path(value).exists()}  {value}")
    if args.download_assets:
        download_assets()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
