import numpy as np

from vla_flow_robustness.robustness_bound.geometry import field_change


def test_field_change_ignores_padded_coordinates():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(3, 5, 350))
    v_prime = v.copy()
    v_prime[..., 70:] += 1.0
    rel, rel_rms = field_change(v, v_prime)
    assert np.all(rel == 0) and np.all(rel_rms == 0)
