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


def test_cli_sweep_reuses_clean_samples_and_saves_retention(tmp_path, monkeypatch, capsys):
    import json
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
            value = obs.images[1].mean().reshape(1, 1, 1, 1)
            return Context([(value, value, None)], torch.ones(1, 1, dtype=torch.bool))

        def velocity(self, c, z, k):
            return z - c.tensors[0].reshape(-1, 1, 1).square()

    path = tmp_path / "frame.npz"
    write_frame(path)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    pixels = torch.zeros(1, 3, 224, 224)
    obs = Obs((pixels, pixels), (torch.tensor([True]),) * 2, torch.zeros(1, 1), torch.ones(1, 1))
    monkeypatch.setattr(models, "load_policy", lambda *a, **kw: TinyPolicy())
    monkeypatch.setattr(Frame, "observe", lambda *a: obs)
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
