"""Small, portable result bundles and plots for individual frames and sweeps."""

import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image


def rgb(image):
    """CHW model pixels in [-1, 1] to a display-only uint8 preview."""
    return np.rint((np.moveaxis(image, 0, -1).clip(-1, 1) + 1) * 127.5).astype(np.uint8)


def save_result(path, report, arrays, clean_rgb=None, perturbed_rgb=None):
    """Save full-precision data plus camera PNGs; never overwrite an existing run."""
    path = Path(path)
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise FloatingPointError("Analysis produced nonfinite values; no result was written")
    summary = json.dumps(report, indent=2, allow_nan=False) + "\n"
    path.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(path / "samples.npz", **arrays)
    (path / "summary.json").write_text(summary)
    if clean_rgb is None:
        cameras = report["perturbation"].get("cameras") or [report["perturbation"]["camera"]]
        views = []
        for name in cameras:
            camera = ("image", "wrist_image").index(name)
            views.append((f"_{name}" if len(cameras) > 1 else "",
                          rgb(arrays["model_images"][camera]), rgb(arrays["perturbed_model_images"][camera])))
        if len(views) > 1:
            # Combined previews stack cameras in the order recorded in summary.json.
            views.append(("", np.concatenate([v[1] for v in views]), np.concatenate([v[2] for v in views])))
    else:
        views = [("", clean_rgb, perturbed_rgb)]
    for suffix, clean, perturbed in views:
        Image.fromarray(clean).save(path / f"clean{suffix}.png")
        Image.fromarray(perturbed).save(path / f"perturbed{suffix}.png")
        Image.fromarray(np.concatenate([clean, perturbed], axis=1)).save(path / f"comparison{suffix}.png")


def save_sweep(path, entries, *, previews=True):
    """Refresh CSV/JSON and figures from completed (directory, summary) pairs."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    rows = []
    for directory, report in entries:
        rows.append({"operator": report["perturbation"].get("operator", "supplied_frame"),
                     "target_delta_c": report.get("target_delta_c"),
                     "context_displacement": report["context_displacement"],
                     "strength": report["perturbation"].get("strength"),
                     **{key: report[key] for key in ("bound", "first_order", "nonlinear", "empirical_w2", "paired_rms")},
                     "directory": str(Path(directory).relative_to(path))})
    (path / "sweep.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    with (path / "sweep.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig = Figure(figsize=(7, 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    operators = list(dict.fromkeys(r["operator"] for r in rows))
    for op in operators:
        group = sorted((r for r in rows if r["operator"] == op), key=lambda r: r["context_displacement"])
        x = [r["context_displacement"] for r in group]
        line, = ax.plot(x, [r["bound"] for r in group], "o-", label=f"{op}: bound")
        ax.plot(x, [r["empirical_w2"] for r in group], "x--", color=line.get_color(), label=f"{op}: empirical W2")
    ax.set(xlabel=r"Measured $\|\Delta c\|_F$", ylabel="Action displacement", title="Numerical bound and empirical W2")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    for extension in ("png", "svg"):
        fig.savefig(path / f"bound_vs_delta_c.{extension}", dpi=160)
    if previews:
        columns = min(4, len(entries) + 1)
        fig = Figure(figsize=(3 * columns, 3 * int(np.ceil((len(entries) + 1) / columns))), layout="constrained")
        FigureCanvasAgg(fig)
        axes = np.asarray(fig.subplots(int(np.ceil((len(entries) + 1) / columns)), columns, squeeze=False)).ravel()
        with Image.open(Path(entries[0][0]) / "clean.png") as img:
            axes[0].imshow(np.asarray(img))
        axes[0].set_title("Clean")
        for ax, (directory, report) in zip(axes[1:], entries, strict=False):
            with Image.open(Path(directory) / "perturbed.png") as img:
                ax.imshow(np.asarray(img))
            ax.set_title(f"Δc = {report['context_displacement']:.3g}\nBound = {report['bound']:.3g}")
        for ax in axes:
            ax.axis("off")
        fig.savefig(path / "perturbations.png", dpi=120)
