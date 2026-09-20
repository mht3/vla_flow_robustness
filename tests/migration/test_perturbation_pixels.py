"""Migration check: brightness and noise reproduce the stored dose_v3 camera images byte for byte."""

import json

import numpy as np
from PIL import Image

from vla_flow_robustness.perturbations import apply


def load(path):
    """Stored PNGs are upright; the policy's raw buffer is bottom-up."""
    return np.asarray(Image.open(path))[::-1]


def test_brightness_and_noise_pixels(results):
    inputs = results / "dose_v3" / "inputs"
    clean = {"image": load(inputs / "clean_agentview.png"), "image2": load(inputs / "clean_wrist.png")}
    conds = [json.loads(line) for line in (results / "dose_v3" / "conditions.jsonl").read_text().splitlines()]
    checked = 0
    for c in conds:
        if c.get("op") not in ("brightness", "noise") or c["cam"] != "both":
            continue
        out = apply(clean, c["op"], c["level"])
        for cam, key in (("agentview", "image"), ("wrist", "image2")):
            assert np.array_equal(out[key], load(inputs / f"{c['id']}_{cam}.png")), (c["id"], cam)
        checked += 1
    assert checked >= 15
