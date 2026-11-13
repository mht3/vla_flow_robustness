"""Command line of the viewer."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Options:
    checkpoint: str | None
    dtype: str | None
    host: str
    port: int
    share: bool
    open_browser: bool
    config: str | None
    offline: bool

    @property
    def checkpoint_label(self) -> str:
        return Path(self.checkpoint).name or self.checkpoint


def parse(description: str, argv: list[str] | None = None) -> Options:
    ap = argparse.ArgumentParser(prog="python -m vla_flow_robustness.gui", description=description,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    # No default here: resolving models.DEFAULT_CHECKPOINT imports the hub before --offline can take effect.
    ap.add_argument("--checkpoint", default=None,
                    help="pi0.5 LeRobot checkpoint folder or Hub id (default: lerobot/pi05_libero_finetuned_v044)")
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default=None,
                    help="policy dtype (default: the checkpoint's bfloat16; float32 needs ~19 GB)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8088)
    ap.add_argument("--share", action="store_true", help="request a public viser share URL")
    ap.add_argument("--open", dest="open_browser", action="store_true", help="open a browser once the server is up")
    ap.add_argument("--config", default=None, help="experiment JSON to load at startup (see Save in the app)")
    ap.add_argument("--offline", action="store_true", help="never contact the Hugging Face hub")
    args = ap.parse_args(argv)
    return Options(checkpoint=args.checkpoint, dtype=args.dtype, host=args.host, port=args.port, share=args.share,
                   open_browser=args.open_browser, config=args.config, offline=args.offline)
