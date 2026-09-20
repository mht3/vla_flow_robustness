import numpy as np
import pytest

from vla_flow_robustness.robustness_bound.transport import executed, transport, w2


def test_executed_selects_before_flattening():
    z = np.arange(2 * 50 * 32, dtype=float).reshape(2, 50, 32)
    a = executed(z)
    assert a.shape == (2, 70)
    assert np.array_equal(a[0], z[0, :10, :7].ravel())


def test_w2_splits_into_mean_shift_and_shape():
    a = np.random.default_rng(0).normal(size=(64, 70))
    b = np.full(70, 0.3)
    t = transport(a, a + b)
    assert t["W2"] == pytest.approx(np.linalg.norm(b))
    assert t["D"] == pytest.approx(0.0, abs=1e-9)
    t = transport(a, 1.3 * a + 0.1)
    assert t["W2"] ** 2 == pytest.approx(t["mean"] ** 2 + t["D"] ** 2)


def test_w2_forgets_the_pairing_and_returns_the_assignment():
    a = np.random.default_rng(1).normal(size=(8, 70))
    perm = np.array([3, 1, 0, 2, 7, 6, 5, 4])
    value, j = w2(a, a[perm], return_assignment=True)
    assert value == pytest.approx(0.0, abs=1e-12)
    assert np.array_equal(perm[j], np.arange(8))
