"""DROID preprocessing used in Appendix A.3 (OpenPI quantiles and tokenizer).

The converted checkpoint's generic LeRobot processor does not contain the
required quantile statistics; use its shipped assets/droid/norm_stats.json.
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .pi05 import Obs


def resize_image(image, size=224):
    """Antialiased resize, uint8 rounding, centered black padding (OpenPI order)."""
    h, w = image.shape[:2]
    ratio = max(w / size, h / size)
    nh, nw = max(1, int(h / ratio)), max(1, int(w / ratio))
    x = torch.from_numpy(image.copy()).permute(2, 0, 1)[None].float()
    small = F.interpolate(x, (nh, nw), mode="bilinear", align_corners=False, antialias=True)
    small = small.round().clamp(0, 255).to(torch.uint8)[0].permute(1, 2, 0).numpy()
    out = np.zeros((size, size, 3), dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = small
    return out


def observe(frame, checkpoint, device, max_length=200):
    import sentencepiece

    checkpoint = Path(checkpoint)
    raw = json.loads((checkpoint / "assets/droid/norm_stats.json").read_text())
    stats = raw.get("norm_stats", raw)["state"]
    lo, hi = (np.asarray(stats[q], dtype=float)[:8] for q in ("q01", "q99"))
    if lo.shape != (8,) or hi.shape != (8,) or not np.all(hi > lo):
        raise ValueError("Invalid DROID state quantiles")
    normalized = (frame.state.astype(float) - lo) / (hi - lo + 1e-6) * 2 - 1
    bins = np.digitize(normalized, np.linspace(-1, 1, 257)[:-1]) - 1
    task = frame.instruction.strip().replace("_", " ").replace("\n", " ")
    prompt = f"Task: {task}, State: {' '.join(map(str, bins))};\nAction: "
    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(checkpoint / "paligemma_tokenizer.model"))
    ids = tokenizer.encode(prompt, add_bos=True)
    if len(ids) > max_length:
        raise ValueError("Instruction and state exceed the DROID tokenizer length")
    mask = [True] * len(ids) + [False] * (max_length - len(ids))
    ids += [0] * (max_length - len(ids))
    images = [torch.as_tensor(resize_image(x), device=device).permute(2, 0, 1)[None].float() / 127.5 - 1
              for x in (frame.image, frame.wrist_image)]
    images.append(torch.full_like(images[0], -1))
    return Obs(tuple(images), tuple(torch.tensor([v], device=device) for v in (True, True, False)),
               torch.tensor([ids], device=device), torch.tensor([mask], device=device))
