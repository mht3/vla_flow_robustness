import json
from unittest.mock import patch

import numpy as np
import pytest

from vla_flow_robustness.cli import main
from vla_flow_robustness.frames import Frame


def write_frame(path, **overrides):
    data = dict(image=np.zeros((32, 40, 3), dtype=np.uint8), wrist_image=np.zeros((40, 32, 3), dtype=np.uint8),
                state=np.arange(8, dtype=np.float32), instruction=np.array("pick up the bowl"))
    np.savez(path, **(data | overrides))


def test_portable_frame_roundtrip_and_pair_validation(tmp_path):
    path = tmp_path / "frame.npz"
    write_frame(path)
    frame = Frame.load(path)
    frame.check_visual_pair(Frame.load(path))
    write_frame(path, state=np.arange(8, dtype=np.float32) + 1)
    with pytest.raises(ValueError, match="identical state"):
        frame.check_visual_pair(Frame.load(path))
    write_frame(path, image=np.zeros((3, 32, 32)))
    with pytest.raises(ValueError, match="uint8 RGB"):
        Frame.load(path)


def test_cli_rejects_bad_budgets_before_loading_model(tmp_path):
    path = tmp_path / "frame.npz"
    write_frame(path)
    with pytest.raises(SystemExit) as error:
        main(["--checkpoint", "missing", "--frame", str(path), "--power-iterations", "0"])
    assert error.value.code == 2


@pytest.mark.parametrize("options", [
    ["--delta-c", "-1"], ["--delta-c", "nan"], ["--delta-c", "25", "25"],
    ["--delta-c", "25", "--strength", "0.1"], ["--max-strength", "10"],
    ["--perturbation", "noise", "noise"],
])
def test_cli_rejects_invalid_sweeps_before_loading_model(tmp_path, options):
    path = tmp_path / "frame.npz"
    write_frame(path)
    with pytest.raises(SystemExit) as error:
        main(["--checkpoint", "missing", "--frame", str(path), *options])
    assert error.value.code == 2


@pytest.fixture
def cli_model(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import torch

    from vla_flow_robustness import models
    from vla_flow_robustness.models.pi05 import Context, Obs, Policy

    class TinyPolicy(Policy):
        N, dt = 10, -0.1
        config = SimpleNamespace(chunk_size=10, max_action_dim=7)
        device = torch.device("cpu")

        def __init__(self):
            pass

        def context(self, obs):
            value = sum(image.mean() for image in obs.images).reshape(1, 1, 1, 1)
            return Context([(value, value, None)], torch.ones(1, 1, dtype=torch.bool))

        def velocity(self, c, z, k):
            return z - c.tensors[0].reshape(-1, 1, 1).square()

    path = tmp_path / "frame.npz"
    write_frame(path, image=np.full((32, 40, 3), 128, dtype=np.uint8),
                wrist_image=np.full((40, 32, 3), 128, dtype=np.uint8))
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")

    def observe(frame, *args):
        images = tuple(torch.nn.functional.interpolate(
            torch.from_numpy(x).permute(2, 0, 1)[None].float() / 127.5 - 1, size=(224, 224), mode="nearest")
            for x in (frame.image, frame.wrist_image))
        return Obs(images, (torch.tensor([True]),) * 2, torch.zeros(1, 1), torch.ones(1, 1))

    policy = TinyPolicy()
    monkeypatch.setattr(models, "load_policy", lambda *a, **kw: policy)
    monkeypatch.setattr(Frame, "observe", observe)
    return path, checkpoint, policy


def test_cli_sweep_reuses_clean_samples_and_saves_retention(tmp_path, cli_model, capsys):
    path, checkpoint, _ = cli_model
    output = tmp_path / "sweep"
    assert main(["--checkpoint", str(checkpoint), "--frame", str(path), "--device", "cpu",
                 "--delta-c", "0.025", "0.05", "--first-order-draws", "2", "--curvature-draws", "2",
                 "--empirical-draws", "4", "--power-iterations", "2", "--directions", "2",
                 "--interpolation-points", "2", "--retention", "--retention-draws", "16", "--components", "2",
                 "--output", str(output)]) == 0
    rows = json.loads((output / "sweep.json").read_text())
    assert len(rows) == 2
    clouds = []
    for target, row in zip((0.025, 0.05), rows, strict=True):
        directory = output / row["directory"]
        report = json.loads((directory / "summary.json").read_text())
        assert report["context_displacement"] == pytest.approx(target, rel=0.002)
        assert report["bound"] == pytest.approx(report["paired_rms"], rel=0.001)
        assert report["retention"]["seeds"] == [1001, 1002, 1003]
        with np.load(directory / "samples.npz") as samples:
            clouds.append({key: samples[key] for key in ("initial_noise", "clean_actions", "fitting_actions",
                                                        "calibration_actions", "evaluation_actions")})
    for key in clouds[0]:
        np.testing.assert_array_equal(clouds[0][key], clouds[1][key])
    assert "brightness" in capsys.readouterr().err


def test_supplied_frame_cli_saves_the_changed_exterior_view(tmp_path, cli_model):
    from PIL import Image

    path, checkpoint, _ = cli_model
    clean = Frame.load(path)
    changed = tmp_path / "perturbed.npz"
    write_frame(changed, image=np.full_like(clean.image, 192), wrist_image=clean.wrist_image)
    output = tmp_path / "comparison"
    assert main(["--checkpoint", str(checkpoint), "--frame", str(path), "--perturbed-frame", str(changed),
                 "--device", "cpu", "--first-order-draws", "1", "--curvature-draws", "1",
                 "--empirical-draws", "2", "--power-iterations", "1", "--directions", "2",
                 "--interpolation-points", "2", "--output", str(output)]) == 0
    report = json.loads((output / "summary.json").read_text())
    assert report["perturbation"]["cameras"] == ["image", "wrist_image"]
    assert report["context_displacement"] > 0
    with Image.open(output / "comparison_image.png") as image:
        grid = np.asarray(image)
        assert not np.array_equal(grid[:, :224], grid[:, 224:])
    with Image.open(output / "comparison_wrist_image.png") as image:
        grid = np.asarray(image)
        np.testing.assert_array_equal(grid[:, :224], grid[:, 224:])


def test_cli_shares_clean_cache_across_operators(tmp_path, cli_model):
    from vla_flow_robustness import bound

    path, checkpoint, policy = cli_model
    output = tmp_path / "operators"
    with patch.object(policy, "sample", wraps=policy.sample) as samples, \
            patch.object(bound, "operator_norms", wraps=bound.operator_norms) as norms:
        assert main(["--checkpoint", str(checkpoint), "--frame", str(path), "--device", "cpu",
                     "--perturbation", "brightness", "contrast", "--strength", "0.1",
                     "--first-order-draws", "1", "--curvature-draws", "1", "--empirical-draws", "2",
                     "--power-iterations", "1", "--directions", "2", "--interpolation-points", "2",
                     "--output", str(output)]) == 0
        assert samples.call_count == norms.call_count == 1
    assert len(json.loads((output / "sweep.json").read_text())) == 2
