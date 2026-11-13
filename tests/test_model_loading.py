from types import SimpleNamespace

import pytest
import torch

from vla_flow_robustness.gui.common.args import parse
from vla_flow_robustness.models import load


@pytest.mark.parametrize("checkpoint_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("dataset,chunk_size", [("libero", 50), ("droid", 15)])
def test_checkpoint_precision_cannot_override_float32(monkeypatch, checkpoint_dtype, dataset, chunk_size):
    cfg = SimpleNamespace(type="pi05", num_inference_steps=10, chunk_size=chunk_size,
                          max_action_dim=32, dtype=str(checkpoint_dtype).removeprefix("torch."))
    # Mimic checkpoint weights and floating buffers that arrive in lower precision.
    saved = torch.nn.Module()
    saved.config = cfg
    saved.model = torch.nn.Linear(2, 2, dtype=checkpoint_dtype)
    saved.register_buffer("offset", torch.ones(2, dtype=checkpoint_dtype))

    def from_pretrained(checkpoint, config):
        assert config.dtype == "float32"
        assert not config.compile_model
        return saved

    monkeypatch.setattr(load.PreTrainedConfig, "from_pretrained", lambda _: cfg)
    monkeypatch.setattr(load, "get_policy_class", lambda _: SimpleNamespace(from_pretrained=from_pretrained))
    monkeypatch.setattr(load, "make_pre_post_processors", lambda **kw: (None, None))
    policy = load.load_policy("unused-checkpoint", device="cpu", dataset=dataset)
    assert all(t.dtype == torch.float32 for t in (*saved.parameters(), *saved.buffers()))
    assert (policy.model(torch.ones(1, 2)) + saved.offset).dtype == torch.float32
    assert not saved.training and not any(p.requires_grad for p in saved.parameters())
    assert torch.get_float32_matmul_precision() == "highest"
    assert not torch.backends.cuda.matmul.allow_tf32


def test_gui_does_not_offer_a_half_precision_mode():
    assert parse("test", ["--checkpoint", "local-model"]).checkpoint == "local-model"
    for dtype in ("float16", "bfloat16"):
        with pytest.raises(SystemExit) as error:
            parse("test", ["--dtype", dtype])
        assert error.value.code == 2
