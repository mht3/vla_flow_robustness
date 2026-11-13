import csv
import json

import numpy as np
import pytest

from vla_flow_robustness.results import save_result, save_sweep
from vla_flow_robustness.sweeps import match_strength


def test_strength_matching_and_unreachable_targets():
    # A saturating response: reach the target without pretending larger norms exist.
    def measure(strength):
        return 100 * (1 - np.exp(-strength))
    strength = match_strength(measure, 75, 10)
    assert measure(strength) == pytest.approx(75, rel=0.002)
    assert match_strength(measure, 0, 10) == 0
    with pytest.raises(ValueError, match="unreachable"):
        match_strength(measure, 150, 10)
    with pytest.raises(ValueError, match="discontinuous"):
        match_strength(lambda x: 0 if x < 1 else 100, 50, 10)


def test_matching_does_not_require_global_monotonicity():
    # Endpoint bracketing would miss the first crossing of this swirl-like response.
    strength = match_strength(lambda x: 1 - np.cos(x), 1.5, 2 * np.pi)
    assert strength == pytest.approx(2 * np.pi / 3, rel=0.002)


def test_result_bundle_uses_measured_displacement_and_preserves_data(tmp_path):
    entries = []
    for target, achieved in [(25, 24.99), (50, 50.01)]:
        report = dict(target_delta_c=target, context_displacement=achieved,
                      perturbation=dict(operator="brightness", camera="wrist_image", strength=target / 1000),
                      bound=target / 100, first_order=target / 125, nonlinear=target / 500,
                      empirical_w2=target / 150, paired_rms=target / 150)
        arrays = dict(model_images=np.zeros((2, 3, 8, 8), dtype=np.float32),
                      perturbed_model_images=np.full((2, 3, 8, 8), target / 100, dtype=np.float32),
                      clean_actions=np.arange(12).reshape(3, 4))
        directory = tmp_path / f"dc_{target}"
        save_result(directory, report, arrays)
        entries.append((directory, report))
        with np.load(directory / "samples.npz") as saved:
            np.testing.assert_array_equal(saved["clean_actions"], arrays["clean_actions"])
        assert json.loads((directory / "summary.json").read_text())["context_displacement"] == achieved
        assert (directory / "comparison.png").read_bytes().startswith(b"\x89PNG")
        with pytest.raises(FileExistsError):
            save_result(directory, report, arrays)
    save_sweep(tmp_path, entries)
    rows = list(csv.DictReader((tmp_path / "sweep.csv").open()))
    assert [float(r["context_displacement"]) for r in rows] == [24.99, 50.01]
    assert (tmp_path / "bound_vs_delta_c.png").read_bytes().startswith(b"\x89PNG")
    assert (tmp_path / "perturbations.png").read_bytes().startswith(b"\x89PNG")


@pytest.mark.parametrize("changed_camera", [0, 1])
def test_supplied_frame_previews_include_each_camera(tmp_path, changed_camera):
    from PIL import Image

    from vla_flow_robustness.results import rgb

    clean = np.zeros((3, 3, 8, 8), dtype=np.float32)
    changed = clean.copy()
    changed[changed_camera] = 0.5
    report = dict(perturbation=dict(frame="perturbed.npz", cameras=["image", "wrist_image"]))
    output = tmp_path / "result"
    save_result(output, report, dict(model_images=clean, perturbed_model_images=changed))
    for camera, name in enumerate(("image", "wrist_image")):
        with Image.open(output / f"perturbed_{name}.png") as image:
            np.testing.assert_array_equal(np.asarray(image), rgb(changed[camera]))
        with Image.open(output / f"comparison_{name}.png") as image:
            np.testing.assert_array_equal(np.asarray(image), np.concatenate([rgb(clean[camera]), rgb(changed[camera])], axis=1))
    with Image.open(output / "comparison.png") as image:
        grid = np.asarray(image)
    expected = np.concatenate([np.concatenate([rgb(clean[i]), rgb(changed[i])], axis=1) for i in (0, 1)])
    np.testing.assert_array_equal(grid, expected)
    assert not np.array_equal(grid[:, :8], grid[:, 8:])
