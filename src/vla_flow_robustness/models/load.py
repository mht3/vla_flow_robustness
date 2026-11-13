"""Load a pi0.5 LeRobot checkpoint (local folder or Hub id) as a frozen Policy."""

import os
from pathlib import Path

import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

from .pi05 import Policy

DEFAULT_CHECKPOINT = "lerobot/pi05_libero_finetuned_v044"               # the paper's; ships no tokenizer (README)


def exact_numerics():
    """Paper float32 settings: no TF32, highest matmul precision, deterministic kernels.

    CUBLAS_WORKSPACE_CONFIG only takes effect if set before CUDA initializes, so call this first.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_policy(checkpoint=DEFAULT_CHECKPOINT, dtype="float32", device="cuda", n_action_steps=10, dataset="libero"):
    """A frozen Policy with its pre- and postprocessor. dtype None keeps the checkpoint's own (bfloat16 for ours).

    n_action_steps: actions of each 50-step chunk a rollout executes before replanning (10, as in the paper, for every
    checkpoint; lerobot/pi05_libero_finetuned ships 50). It changes rollouts only, never a predicted chunk.
    """
    if dataset not in ("libero", "droid"):
        raise ValueError("dataset must be libero or droid")
    checkpoint = str(checkpoint)
    cfg = PreTrainedConfig.from_pretrained(checkpoint)
    if cfg.type != "pi05" or cfg.num_inference_steps != 10:
        raise ValueError("Expected a pi0.5 checkpoint with 10 flow steps")
    expected_chunk = 15 if dataset == "droid" else 50
    if cfg.chunk_size != expected_chunk or cfg.max_action_dim != 32:
        raise ValueError(f"Expected the {dataset} checkpoint shape ({expected_chunk}, 32)")
    cfg.device = device
    cfg.compile_model = False          # torch.compile would also switch TF32 on globally
    cfg.n_action_steps = n_action_steps
    if dtype is not None:
        cfg.dtype = dtype
    policy = get_policy_class(cfg.type).from_pretrained(checkpoint, config=cfg)
    policy.eval().to(device)
    if dataset == "droid":
        return Policy(policy, None, None)
    overrides = {"device_processor": {"device": device}}
    tokenizer = Path(checkpoint) / "tokenizer"
    if tokenizer.is_dir():             # a shipped tokenizer avoids the gated google/paligemma-3b-pt-224 download
        overrides["tokenizer_processor"] = {"tokenizer_name": str(tokenizer)}
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=checkpoint,
                                         preprocessor_overrides=overrides)
    return Policy(policy, pre, post)
