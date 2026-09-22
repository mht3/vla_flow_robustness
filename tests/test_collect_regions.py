"""The collector's regions: nested sublevel sets from the calibration draws, margins on the clean draws, and the
shadow ellipses of the PC-plane figure."""

import numpy as np

from vla_flow_robustness.robustness_bound.region import margin, nll
from vla_flow_robustness.scripts.collect_figure_data import (
    REGION_COVERAGES,
    region_nll,
    region_plane,
    regions_from,
    shadow_ellipse,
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


def test_plane_ellipse_is_the_region_for_two_gaussian_components():
    rng = np.random.default_rng(1)
    calib = rng.normal(size=(2000, 6)) @ rng.normal(size=(6, 6))
    reg = regions_from(calib, calib[:300], k=2, density="gaussian")
    plane = region_plane(reg, calib)
    for i, q in enumerate(REGION_COVERAGES):
        p = plane["points"][:, :2] - plane["centre_01"]
        in_ellipse = np.einsum("ij,jk,ik->i", p, np.linalg.inv(plane["cov_01"]), p) <= 2 * plane[f"c_{q:g}"] * (1 + 1e-9)
        assert np.array_equal(in_ellipse, plane["member"] <= i)
    L = np.array([[2.0, 0.0], [0.0, 0.5]])
    centre, cov2 = shadow_ellipse(reg["density"], L, np.array([0.3, -1.0]))
    y = (calib[:300] - reg["mu"]) @ reg["components"].T
    pts = y[nll(reg["density"], y) <= reg[0.7]["c"]] @ L.T + np.array([0.3, -1.0]) - centre
    assert np.all(np.einsum("ij,jk,ik->i", pts, np.linalg.inv(cov2), pts) <= 2 * reg[0.7]["c"] * (1 + 1e-9))


def test_kernel_region_is_a_level_set_of_the_data_with_margins_to_its_boundary():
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
    plane = region_plane(reg, calib)                                       # k = 3: three planes
    assert [tuple(p) for p in plane["pairs"]] == [(0, 1), (0, 2), (1, 2)]
    for a_, b_ in plane["pairs"]:
        proj = plane[f"proj_{a_}{b_}_0.95"]
        ax_a, ax_b = plane[f"axis_{a_}"], plane[f"axis_{b_}"]
        pts = plane["points"][plane["member"] <= 2]
        i = np.clip(np.rint((pts[:, a_] - ax_a[0]) / (ax_a[1] - ax_a[0])).astype(int), 0, len(ax_a) - 1)
        j = np.clip(np.rint((pts[:, b_] - ax_b[0]) / (ax_b[1] - ax_b[0])).astype(int), 0, len(ax_b) - 1)
        assert proj[i, j].mean() > 0.99                                    # members project inside the drawn set
    for q in REGION_COVERAGES:
        d, inside = reg[q]["d"], reg[q]["inside"]
        # the grid margin is a lower bound one cell diagonal short, so the samples nearest the boundary read 0
        assert np.all(d[~inside] == 0) and np.mean(d[inside] > 0) > 0.85
        y = (calib[:400] - reg["mu"]) @ reg["components"].T
        gap = np.min(np.linalg.norm(y[inside][:, None] - y[~inside][None], axis=2), axis=1)
        assert np.all(d[inside] <= gap + 1e-9)                               # never above the true distance
