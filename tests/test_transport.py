import numpy as np
import pytest

from vla_flow_robustness.transport import paired_rms, transport, w2


@pytest.mark.parametrize("distance", [w2, paired_rms])
@pytest.mark.parametrize("a,b", [
    ([[0.], [100.]], [[0.]]),
    ([[0., 1.]], [[0.]]),
    ([0., 1.], [0., 1.]),
    (np.empty((0, 2)), np.empty((0, 2))),
    (np.empty((2, 0)), np.empty((2, 0))),
    ([[np.nan]], [[0.]]),
    ([[0.]], [[np.inf]]),
])
def test_distances_reject_unsupported_clouds(distance, a, b):
    with pytest.raises(ValueError):
        distance(a, b)


def test_w2_preserves_optimal_assignment_and_single_sample_support():
    a = np.array([[0., 0.], [100., 100.], [200., 200.]])
    b = a[::-1] + [3., 4.]
    value, assignment = w2(a, b, return_assignment=True)
    assert value == pytest.approx(5.)
    np.testing.assert_array_equal(assignment, [2, 1, 0])
    assert paired_rms(a, b) > value
    assert w2([[0., 0.]], [[3., 4.]]) == pytest.approx(5.)
    result = transport(a, b)
    assert result["W2"] == pytest.approx(5.)
    assert result["D"] == pytest.approx(0.)
