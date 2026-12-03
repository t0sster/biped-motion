import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from biped_motion.retargeting.flat_support import (
    flatten_sole_target,
    support_weight,
    validate_support_intervals,
)


def test_projection_levels_the_sole_and_preserves_its_xy_and_heading():
    link = Rotation.from_euler("xyz", [0.2, -0.3, 0.6])
    site = Rotation.from_euler("xyz", [-0.12, 0.1, -0.4])
    position = np.array([1.1, 0.4, 0.11])
    offset = np.array([0.016, 0.001, -0.052])
    original_sole_position = position + link.apply(offset)
    original_forward = (link * site).apply([1, 0, 0])

    new_position, new_orientation = flatten_sole_target(
        position,
        link.as_quat(scalar_first=True),
        offset,
        site.as_quat(scalar_first=True),
        weight=1.0,
        height_m=0.001,
    )

    new_link = Rotation.from_quat(new_orientation, scalar_first=True)
    new_sole = new_link * site
    actual_position = new_position + new_link.apply(offset)
    np.testing.assert_allclose(actual_position[:2], original_sole_position[:2])
    assert actual_position[2] == pytest.approx(0.001)
    np.testing.assert_allclose(new_sole.apply([0, 0, 1]), [0, 0, 1], atol=1e-12)
    np.testing.assert_allclose(
        new_sole.apply([1, 0, 0])[:2],
        original_forward[:2] / np.linalg.norm(original_forward[:2]),
    )


def test_weight_at_static_clip_edges_and_walking_transitions():
    bounds = (0.0, 2.0)
    feet = ("left_foot", "right_foot")
    standing = validate_support_intervals(True, feet, *bounds)
    assert support_weight(0.0, standing["left_foot"], bounds, 0.1) == 1
    assert support_weight(2.0, standing["right_foot"], bounds, 0.1) == 1

    walking = validate_support_intervals({"left_foot": [[0.5, 1.5]]}, feet, *bounds)
    intervals = walking["left_foot"]
    assert support_weight(0.4, intervals, bounds, 0.1) == 0
    assert support_weight(0.55, intervals, bounds, 0.1) == pytest.approx(0.5)
    assert support_weight(1.0, intervals, bounds, 0.1) == 1
    assert support_weight(1.45, intervals, bounds, 0.1) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="nonoverlapping"):
        validate_support_intervals({"left_foot": [[0.5, 1.5], [1, 2]]}, feet, *bounds)



def test_support_at_rounded_clip_boundary_does_not_blend_out():
    end = 299 * 0.033333
    labels = {"left_foot": [[7.4, 9.966567]]}
    intervals = validate_support_intervals(labels, ("left_foot",), 0.0, end)
    assert support_weight(end - 0.02, intervals["left_foot"], (0.0, end), 0.06) == 1
