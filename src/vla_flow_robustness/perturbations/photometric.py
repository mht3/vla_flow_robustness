"""Image perturbations on the policy's raw camera images (HWC uint8), selected by image index.

pi0.5 LIBERO has two images: index 0 is the agent view ("image"), index 1 the wrist camera ("image2").
Brightness and noise are the operators of the paper's Figure 1 and must stay byte-exact.
"""

import zlib

import numpy as np
import torch
from torchvision.transforms import functional as TF

IMAGE_KEYS = ("image", "image2")
OPS = ("brightness", "noise", "contrast", "saturation", "hue", "sharpness", "zoom", "gaussian_blur")
IDENTITY = {"brightness": 1.0, "noise": 0.0, "contrast": 1.0, "saturation": 1.0, "hue": 0.0, "sharpness": 1.0,
            "zoom": 1.0, "gaussian_blur": 0.0}


def gaussian_noise(img, std, key, rep=0):
    """Additive pixel noise with std = std x 255, re-quantized to uint8.

    One fixed noise image per (camera key, level, rep); rep = 0 is the image the paper's sweeps use.
    """
    if std <= 0:
        return np.ascontiguousarray(img)
    seed = (zlib.crc32(key.encode()) + int(round(std * 1e6)) * 7919 + int(rep) * 104729) % (2**32)
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float32) + rng.normal(0.0, std * 255.0, size=img.shape).astype(np.float32)
    return np.ascontiguousarray(np.clip(np.rint(noisy), 0, 255).astype(np.uint8))


def zoom(t, factor):
    """Center crop by `factor` >= 1 and resize back: a digital zoom with no black borders."""
    h, w = t.shape[-2:]
    crop = TF.center_crop(t, [max(1, round(h / factor)), max(1, round(w / factor))])
    return TF.resize(crop, [h, w], antialias=True)


def gaussian_blur(t, sigma):
    """Gaussian blur with std `sigma` in pixels (0: identity), on a kernel of about six sigmas."""
    if sigma <= 0:
        return t
    size = max(3, 2 * int(3 * sigma) + 1)
    return TF.gaussian_blur(t, [size, size], [float(sigma), float(sigma)])


_TORCHVISION = {"brightness": TF.adjust_brightness, "contrast": TF.adjust_contrast,
                "saturation": TF.adjust_saturation, "hue": TF.adjust_hue, "sharpness": TF.adjust_sharpness,
                "zoom": zoom, "gaussian_blur": gaussian_blur}


def perturb_image(img, op, value, key, rep=0):
    if op == "noise":
        return gaussian_noise(img, value, key, rep)
    t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)
    return np.ascontiguousarray(_TORCHVISION[op](t, value).permute(1, 2, 0).numpy())


def apply(pixels, op, value, images=(0, 1), rep=0):
    """Perturb the listed image indices of a {key: HWC uint8} dict; the other images pass through unchanged."""
    out = dict(pixels)
    for i in images:
        key = IMAGE_KEYS[i]
        out[key] = perturb_image(pixels[key], op, value, key, rep)
    return out
