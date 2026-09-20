"""The live measurement on a toy policy (CPU): shared-noise pairing, and every panel can be drawn from it."""

from types import SimpleNamespace

import torch

from vla_flow_robustness.gui.analysis import plots
from vla_flow_robustness.gui.analysis.measure import measure
from vla_flow_robustness.models.pi05 import Obs, Policy


class ToyPolicy(Policy):
    """Policy's own sampler over a linear field whose target depends on the image: v = z - c (1 + k / N)."""

    def __init__(self):
        self.N, self.dt = 10, -0.1
        self.config = SimpleNamespace(chunk_size=50, max_action_dim=32)

    @property
    def device(self):
        return torch.device("cpu")

    def context(self, o):
        return o.images[0].mean(dim=(1, 2, 3))

    def velocity(self, c, z, k):
        return z - c[:, None, None] * (1 + k / self.N)

    def noise(self, n, seed):
        return torch.randn((n, 50, 32), generator=torch.Generator().manual_seed(seed))


class Progress:
    cancelled = False

    def check(self):
        pass

    def status(self, text):
        pass


def observation(brightness):
    img = torch.full((1, 3, 8, 8), brightness)
    return Obs((img,), (torch.tensor([True]),), torch.zeros(1, 4), torch.ones(1, 4))


def test_measure_draws_every_panel():
    m = measure(ToyPolicy(), observation(0.3), observation(0.35), draws=12, progress=Progress(), batch=8)
    assert m.a.shape == m.a_prime.shape == m.a_baseline.shape == (12, 70)
    s = plots.summary(m)
    # the toy flow is affine in z_0 with a context-free linear part, so shared noise makes a' - a one translation
    assert s["mean"] > 0 and s["D"] < 1e-4 * s["mean"]
    n_points = len(m.plane["a_axis"]) * len(m.plane["b_axis"])
    assert m.plane["v"].shape == m.plane["v_prime"].shape == (3, n_points, 350)
    for fig in (plots.inputs_figure(m), plots.pca_figure(m, s), plots.residual_figure(m, s),
                plots.distance_figure(m, s), plots.field_figure(m, s)):
        assert plots.png(fig, dpi=30).startswith(b"\x89PNG")
