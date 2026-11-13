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
