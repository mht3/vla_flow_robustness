"""Analyze one frame and visual perturbation with the paper's numerical presets."""

import argparse
import hashlib
from dataclasses import asdict, replace
from functools import cache
from pathlib import Path

import numpy as np

from .bound import Settings
from .frames import Frame


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, help="Local checkpoint directory or Hugging Face model ID")
    p.add_argument("--revision", help="Hugging Face commit (only for a Hub ID)")
    p.add_argument("--frame", type=Path, required=True, help="NPZ with image, wrist_image, state, instruction")
    p.add_argument("--profile", choices=("libero_spatial", "libero_object", "droid"), default="libero_spatial")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--perturbed-frame", type=Path, help="Second NPZ with the same state and instruction")
    source.add_argument("--perturbation", nargs="+", choices=("brightness", "contrast", "noise", "blur", "saturation", "warp"))
    level = p.add_mutually_exclusive_group()
    level.add_argument("--strength", type=float, help="Perturbation strength (default: 0.1)")
    level.add_argument("--delta-c", type=float, nargs="+", help="Target context norms; calibrate strength and sweep")
    p.add_argument("--max-strength", type=float, help="Override the operator's strength search limit")
    p.add_argument("--camera", choices=("image", "wrist_image"), default="wrist_image")
    p.add_argument("--patch", type=int, nargs=4, metavar=("TOP", "LEFT", "HEIGHT", "WIDTH"),
                   help="Region in the 224x224 model image; default whole camera")
    p.add_argument("--output", type=Path, default=Path("results/frame"), help="New output directory")
    p.add_argument("--device", default="cuda")
    p.add_argument("--retention", action="store_true", help="Also fit/evaluate the clean-action KDE region")
    p.add_argument("--retention-draws", type=int, default=2048, help="Draws in EACH of three independent clean sets")
    p.add_argument("--components", type=int, default=5, help="Clean PCA dimensions for retention (paper: 5)")
    for name in ("first-order-draws", "curvature-draws", "empirical-draws", "power-iterations",
                 "directions", "interpolation-points", "batch-size", "noise-seed", "direction-seed"):
        p.add_argument(f"--{name}", type=int, help="Override the selected paper preset")
    return p


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    updates = {k: getattr(args, k) for k in asdict(Settings()) if hasattr(args, k) and getattr(args, k) is not None}
    try:
        settings = replace(Settings.preset(args.profile), **updates)
        frame_hash = file_hash(args.frame)
        frame = Frame.load(args.frame)
        other_hash = file_hash(args.perturbed_frame) if args.perturbed_frame else None
        other = Frame.load(args.perturbed_frame) if args.perturbed_frame else None
        if other:
            frame.check_visual_pair(other)
        if args.output.exists():
            raise ValueError(f"Output already exists: {args.output}; choose a new --output directory")
        if args.strength is not None and (not np.isfinite(args.strength) or args.strength < 0):
            raise ValueError("strength must be finite and nonnegative")
        if args.delta_c is not None and (not np.isfinite(args.delta_c).all() or min(args.delta_c) < 0
                                         or len(set(args.delta_c)) != len(args.delta_c)):
            raise ValueError("delta-c targets must be distinct, finite and nonnegative")
        if args.max_strength is not None and (not np.isfinite(args.max_strength) or args.max_strength <= 0):
            raise ValueError("max-strength must be finite and positive")
        if args.max_strength is not None and args.delta_c is None:
            raise ValueError("--max-strength requires --delta-c")
        if args.perturbation and len(set(args.perturbation)) != len(args.perturbation):
            raise ValueError("perturbation operators must be distinct")
        if args.patch:
            top, left, height, width = args.patch
            if min(top, left) < 0 or min(height, width) < 1 or top + height > 224 or left + width > 224:
                raise ValueError("patch must lie within the 224x224 model image")
        if other and (args.patch or args.strength is not None or args.delta_c is not None or args.camera != "wrist_image"):
            raise ValueError("--perturbed-frame supplies the perturbation; omit delta-c/strength/camera/patch options")
        if args.retention and not 1 <= args.components < min(args.retention_draws, settings.action_steps * settings.action_dim):
            raise ValueError("retention-draws and action dimension must exceed components >= 1")
    except (ValueError, OSError) as e:
        p.error(str(e))

    import torch
    from huggingface_hub import snapshot_download
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from tqdm.auto import tqdm

    from .bound import CleanCache, estimate_bound, sample_actions
    from .models import exact_numerics, load_policy
    from .perturbations.patch_ops import apply_patch_op
    from .results import save_result, save_sweep
    from .retention import ActionRegion, retention
    from .sweeps import MAX_STRENGTH, match_strength
    from .transport import paired_rms, w2

    exact_numerics()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("CUDA is unavailable; select --device cpu or use a CUDA machine")
    checkpoint = Path(args.checkpoint).expanduser()
    if not checkpoint.is_dir():
        checkpoint = Path(snapshot_download(args.checkpoint, revision=args.revision))
    elif args.revision:
        p.error("--revision applies to a Hub ID, not a local checkpoint")
    dataset = "droid" if args.profile == "droid" else "libero"
    print(f"Loading {dataset} pi0.5 in float32", flush=True)
    policy = load_policy(checkpoint, device=args.device, n_action_steps=settings.action_steps, dataset=dataset)
    obs = frame.observe(policy, checkpoint, dataset)
    slot = ("image", "wrist_image").index(args.camera)
    patch = np.ones((224, 224), dtype=bool)
    if args.patch:
        patch[:] = False
        top, left, height, width = args.patch
        patch[top:top + height, left:left + width] = True
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        context = policy.context(obs)
    noise = policy.noise(max(settings.first_order_draws, settings.empirical_draws), settings.noise_seed)
    tqdm.write("Sampling shared clean actions")
    clean = sample_actions(policy, context, noise[:settings.empirical_draws], settings)
    metadata = {"kind": "numerical_estimate", "profile": args.profile, "settings": asdict(settings),
                "checkpoint": str(checkpoint.resolve()), "requested_checkpoint": args.checkpoint,
                "revision": args.revision, "checkpoint_config_sha256": file_hash(checkpoint / "config.json"),
                "frame": str(args.frame.resolve()), "frame_sha256": frame_hash,
                "torch_version": torch.__version__, "dtype": "float32", "device": args.device}
    if args.retention:
        tqdm.write("Sampling independent clean sets for PCA/KDE, calibration and evaluation")
        seeds = [settings.noise_seed + j for j in (1001, 1002, 1003)]
        clouds = [sample_actions(policy, context, policy.noise(args.retention_draws, seed), settings)
                  for seed in tqdm(seeds, desc="Retention clean sets", unit="set")]
        action_region = ActionRegion.fit(clouds[0], clouds[1], components=args.components)
    operators = args.perturbation or ["brightness"]
    sweeping = args.delta_c is not None or len(operators) > 1
    clean_cache = CleanCache(policy, context, noise, settings)
    all_entries = []
    for operator in operators:
        output = args.output / operator if len(operators) > 1 else args.output
        entries = []
        with tqdm(args.delta_c if args.delta_c is not None else [None],
                  desc=operator if not other else "Supplied frame", unit="level") as bar:
            def observe_strength(strength, operator=operator):
                perturbed = (other.observe(policy, checkpoint, dataset) if other else
                             apply_patch_op(obs, slot, patch, operator, strength, seed=settings.direction_seed))
                with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
                    cp = policy.context(perturbed)
                dc = context.change(cp)
                norm = float(torch.sqrt(sum(torch.sum(t.double()**2) for t in dc)))
                return perturbed, cp, dc, norm

            @cache
            def measure(strength):
                value = observe_strength(strength)[-1]
                bar.set_postfix_str(f"calibrating: measured Δc={value:.4g}")
                return value

            for target in bar:
                strength = 0.1 if args.strength is None else args.strength
                if target is not None:
                    bar.set_description(f"{operator}: target Δc={target:g}")
                    strength = match_strength(measure, target, args.max_strength or MAX_STRENGTH[operator])
                perturbed, context_prime, dc, context_norm = observe_strength(strength)
                result = estimate_bound(policy, context, dc, noise, settings, progress=bar.set_postfix_str,
                                        clean_cache=clean_cache)
                bar.set_postfix_str("sampling perturbed actions")
                changed = sample_actions(policy, context_prime, noise[:settings.empirical_draws], settings)
                report = {**metadata, "target_delta_c": target, "context_displacement": context_norm,
                          "perturbation": ({"frame": str(args.perturbed_frame.resolve()), "sha256": other_hash,
                                            "cameras": ["image", "wrist_image"]} if other else
                                           {"operator": operator, "strength": strength, "camera": args.camera,
                                            "patch": args.patch, "seed": settings.direction_seed}),
                          **{k: result[k] for k in ("bound", "first_order", "nonlinear", "residual_bound")},
                          "empirical_w2": w2(clean, changed), "paired_rms": paired_rms(clean, changed)}
                arrays = {k: v for k, v in result.items() if isinstance(v, np.ndarray)}
                arrays.update(clean_actions=clean, perturbed_actions=changed, initial_noise=noise.cpu().numpy(),
                              model_images=torch.cat(obs.images).cpu().numpy(),
                              perturbed_model_images=torch.cat(perturbed.images).cpu().numpy())
                if not other:
                    arrays["patch_mask"] = patch
                if args.retention:
                    bar.set_postfix_str("evaluating action retention")
                    perturbed_eval = sample_actions(policy, context_prime,
                                                    policy.noise(args.retention_draws, seeds[-1]), settings)
                    report["retention"] = {**retention(action_region, clouds[2], result["bound"], result["translation"],
                                                      result["residual_bound"], perturbed_eval),
                                           "draws_per_set": args.retention_draws, "seeds": seeds,
                                           "coverage": 0.95, "components": args.components}
                    arrays.update(fitting_actions=clouds[0], calibration_actions=clouds[1], evaluation_actions=clouds[2],
                                  perturbed_evaluation_actions=perturbed_eval,
                                  pca_mean=action_region.mean, pca_axes=action_region.axes)
                directory = output / f"dc_{np.format_float_positional(target, trim='-')}" if target is not None else output
                save_result(directory, report, arrays)
                entries.append((directory, report))
                all_entries.append((directory, report))
                if sweeping:
                    save_sweep(output, entries)
                bar.set_postfix_str(f"Δc={context_norm:.4g}, bound={result['bound']:.4g}, W2={report['empirical_w2']:.4g}")
        if len(operators) > 1:
            save_sweep(args.output, all_entries, previews=False)
    tqdm.write(f"Saved data and images to {args.output}")
    return 0
