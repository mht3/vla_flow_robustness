"""Live view of pi0.5 under input perturbations (GPU only, ~10 GB in bfloat16).

    python -m vla_flow_robustness.gui                    # http://127.0.0.1:8088
    python -m vla_flow_robustness.gui --dtype float32    # float32 policy, ~19 GB

It opens on the paper's object frame (LIBERO-object task 1, reset seed 1000, initial state 0). Set "pause at step" to
10, press Start rollout, set an image effect (e.g. brightness 1.2), press Measure this frame and read the Distribution
tab; Resume rollout continues the same episode. LIBERO assets come from $LIBERO_ASSETS, else ~/.cache/libero.
"""

import os
import sys
from dataclasses import replace

from ..sim.config import write_config
from .common.args import parse


def main(argv: list[str] | None = None) -> None:
    options = parse(__doc__, argv)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if options.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    # Imported only now: torch and the hub read the variables above when they are first imported.
    import torch

    from ..models import DEFAULT_CHECKPOINT

    if not torch.cuda.is_available():
        sys.exit("no CUDA device: this viewer runs the policy on the GPU only")
    # The fused attention kernels are not bit-reproducible: two rollouts from one seed drift apart within the first
    # action chunk. The paper's sweeps ran under the math kernel too.
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    write_config()  # before anything imports libero, which otherwise asks on stdin for its paths

    from .app import App

    App(replace(options, checkpoint=options.checkpoint or str(DEFAULT_CHECKPOINT))).run()


if __name__ == "__main__":
    main()
