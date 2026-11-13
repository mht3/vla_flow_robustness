import numpy as np
import pytest
from scipy.optimize import linprog

from vla_flow_robustness.retention import ActionRegion, mass_bound, retention


def test_probability_bound_matches_transport_linear_program():
    margins = np.array([0., 0.1, 0.3, 0.3, 0.8, 1.1])
    for budget in [0., 0.01, 0.15, 0.5, 2.]:
        lp = linprog(-np.ones(len(margins)), A_ub=[margins**2], b_ub=[budget**2],
                     bounds=[(0, 1 / len(margins))] * len(margins), method="highs")
        assert lp.success
        np.testing.assert_allclose(mass_bound(margins, budget), 1 + lp.fun, atol=1e-10)
    with pytest.raises(ValueError):
        mass_bound([np.nan], 1)
    with pytest.raises(ValueError):
        mass_bound([1], -1)


def test_kde_margins_stay_inside_and_translation_is_applied_to_clean_samples():
    rng = np.random.default_rng(17)
    fit, cal, evaluation = [rng.normal(size=(400, 5)) for _ in range(3)]
    region = ActionRegion.fit(fit, cal, components=3)
    margin = region.margins(evaluation)
    assert np.all(margin[~region.contains(evaluation)] == 0)
    axes = rng.normal(size=(400, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    displaced = evaluation + (0.99 * margin[:, None] * axes) @ region.axes
    assert region.contains(displaced)[margin > 0].all()
    report = retention(region, evaluation, 0, np.full(5, 50.), 0, evaluation)
    assert 0.85 < report["retention_estimate"] <= 1
    assert report["translated_retention_estimate"] == 0
    assert report["clean_coverage"] == report["perturbed_coverage"]


def test_singular_cloud_rejected():
    with pytest.raises(ValueError, match="rank deficient"):
        ActionRegion.fit(np.ones((10, 4)), np.ones((10, 4)), components=2)
