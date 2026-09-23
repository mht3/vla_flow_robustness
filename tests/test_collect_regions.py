"""The collector's regions: nested sublevel sets from the calibration draws, margins on the clean draws, and the
clean-vs-perturbed data behind the region_overlap figure."""

import numpy as np

from vla_flow_robustness.robustness_bound.region import margin
from vla_flow_robustness.scripts.collect_figure_data import (
    REGION_COVERAGES,
    region_nll,
    region_overlap,
    regions_from,
)


def test_regions_nest_and_margins_vanish_outside():
    rng = np.random.default_rng(0)
    calib = rng.normal(size=(4096, 70)) @ rng.normal(size=(70, 70))
    clean = rng.normal(size=(512, 70)) @ np.eye(70)
    reg = regions_from(calib, clean, k=3)
    cs = [reg[q]["c"] for q in REGION_COVERAGES]
    assert cs == sorted(cs) and reg["n_fit"] == 2048 and reg["n_level"] == 2048
    assert reg["components"].shape == (3, 70) and np.allclose(reg["components"] @ reg["components"].T, np.eye(3))
    for q in REGION_COVERAGES:
        assert 0.0 <= reg[q]["P_A"] <= 1.0 and reg[q]["d"].shape == (512,)
        assert np.all(reg[q]["d"][~reg[q]["inside"]] == 0) and np.all(reg[q]["d"][reg[q]["inside"]] > 0)
        assert np.array_equal(reg[q]["inside"], region_nll(reg, clean) <= reg[q]["c"])
    assert np.all(reg[0.7]["inside"] <= reg[0.95]["inside"])


def test_cylinder_margin_is_the_margin_in_the_component_subspace():
    """Moving along a direction orthogonal to the components never leaves the region, and the projected margin is
    exactly the distance to leave the cylinder."""
    rng = np.random.default_rng(2)
    calib = rng.normal(size=(2000, 6)) @ np.diag([3.0, 2.0, 0.5, 0.1, 0.1, 0.1]) @ rng.normal(size=(6, 6))
    reg = regions_from(calib, calib[:200], k=2)
    a = calib[:200]
    normal = rng.normal(size=6)
    normal -= reg["components"].T @ (reg["components"] @ normal)                # orthogonal to the components
    assert np.array_equal(region_nll(reg, a) <= reg[0.95]["c"], region_nll(reg, a + 5 * normal) <= reg[0.95]["c"])
    y = (a - reg["mu"]) @ reg["components"].T
    assert np.allclose(reg[0.95]["d"], margin(reg["density"], reg[0.95]["c"], y))


def test_kernel_region_is_a_level_set_of_the_data_with_margins_to_its_boundary(tmp_path):
    """A bimodal cloud: the kernel density's 0.7 set is not one ellipse (its grid region has two components), in two
    and in three dimensions; every member's margin is positive and no larger than its distance to the nearest
    non-member, and each projection drawn on a plane holds every member's projection."""
    from scipy.ndimage import label
    rng = np.random.default_rng(3)
    a = np.concatenate([rng.normal(size=(1500, 4)) * 0.1, rng.normal(size=(1500, 4)) * 0.1 + [0.8, 0.0, 0.0, 0.0]])
    calib = a[rng.permutation(len(a))]
    for k in (2, 3):
        reg = regions_from(calib, calib[:400], k=k)
        assert reg["density"]["kind"] == "kde"
        assert label(reg["density"]["grid_f"] <= reg[0.7]["c"])[1] == 2    # two modes, two pieces: no ellipse does that
    ov = region_overlap(reg, calib[:400], tmp_path, ids=())                # k = 3, the leading plane
    a_, b_ = (int(v) for v in ov["pair"])
    ax_a, ax_b = ov["axis_0"], ov["axis_1"]
    pts = ov["clean"][ov["clean_inside"]]
    i = np.clip(np.rint((pts[:, a_] - ax_a[0]) / (ax_a[1] - ax_a[0])).astype(int), 0, len(ax_a) - 1)
    j = np.clip(np.rint((pts[:, b_] - ax_b[0]) / (ax_b[1] - ax_b[0])).astype(int), 0, len(ax_b) - 1)
    # the outline is f minimised over the component not drawn, so every member projects inside the drawn set
    assert np.mean(ov["outline"][i, j] <= ov["c"]) > 0.99
    assert np.all(ov["outline"] <= reg["density"]["grid_f"].min(axis=2) + 1e-12)
    for q in REGION_COVERAGES:
        d, inside = reg[q]["d"], reg[q]["inside"]
        # the grid margin is a lower bound one cell diagonal short, so the samples nearest the boundary read 0
        assert np.all(d[~inside] == 0) and np.mean(d[inside] > 0) > 0.85
        y = (calib[:400] - reg["mu"]) @ reg["components"].T
        gap = np.min(np.linalg.norm(y[inside][:, None] - y[~inside][None], axis=2), axis=1)
        assert np.all(d[inside] <= gap + 1e-9)                               # never above the true distance


def test_overlap_carries_the_perturbed_cloud_and_the_membership_Q_counts(tmp_path):
    """region_overlap's per-condition entries are the executed chunks of that run in the region's coordinates, and
    their membership is the one Q(A_c) is the mean of."""
    rng = np.random.default_rng(5)
    calib = rng.normal(size=(2000, 70)) @ rng.normal(size=(70, 70))
    clean = rng.normal(size=(256, 70))
    reg = regions_from(calib, clean, k=3)
    z_prime = rng.normal(size=(4, 256, 10, 7)) + 0.4                    # [steps, draws, chunk, action dims]
    np.savez(tmp_path / "cond_a.npz", z_prime=z_prime)
    ov = region_overlap(reg, clean, tmp_path, ids=("cond_a", "absent"))
    assert "pts_absent" not in ov                                        # a condition the run never produced
    a_prime = z_prime[-1].reshape(256, -1)
    assert np.allclose(ov["pts_cond_a"], ((a_prime - reg["mu"]) @ reg["components"].T)[:, :3])
    assert np.array_equal(ov["in_cond_a"], region_nll(reg, a_prime) <= ov["c"])
    assert np.array_equal(ov["clean_inside"], reg[0.95]["inside"]) and ov["P_A"] == reg[0.95]["P_A"]
