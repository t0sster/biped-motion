from math import atan2

import numpy as np
from scipy.spatial.transform import Rotation


def validate_support_intervals(
    labels: bool | dict[str, list[list[float]]],
    foot_names: tuple[str, ...],
    start_s: float,
    end_s: float,
) -> dict[str, list[tuple[float, float]]]:
    if labels is True:
        return {name: [(start_s, end_s)] for name in foot_names}
    if labels is False:
        return {}
    if not isinstance(labels, dict) or labels.keys() - set(foot_names):
        raise ValueError("flat_support must be a boolean or intervals by foot name.")

    intervals = {}
    for name, values in labels.items():
        spans = []
        previous_end = start_s
        for start, end in values:
            if abs(start - start_s) <= 1e-6:
                start = start_s
            if abs(end - end_s) <= 1e-6:
                end = end_s
            if not previous_end <= start < end <= end_s:
                raise ValueError(
                    f"{name}: flat support intervals must be ordered, nonoverlapping "
                    f"and inside [{start_s:.3f}, {end_s:.3f}] s."
                )
            spans.append((start, end))
            previous_end = end
        intervals[name] = spans
    return intervals


def support_weight(
    time_s: float,
    intervals: list[tuple[float, float]],
    clip_bounds: tuple[float, float],
    blend_s: float,
) -> float:
    for start, end in intervals:
        if start <= time_s <= end:
            if blend_s == 0:
                return 1.0
            start_weight = (time_s - start) / blend_s if start > clip_bounds[0] else 1.0
            end_weight = (end - time_s) / blend_s if end < clip_bounds[1] else 1.0
            t = min(1.0, start_weight, end_weight)
            return t * t * (3 - 2 * t)
    return 0.0


def flatten_sole_target(
    position: np.ndarray,
    quaternion: np.ndarray,
    sole_position_in_link: np.ndarray,
    sole_orientation_in_link: np.ndarray,
    *,
    weight: float,
    height_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    link_rotation = Rotation.from_quat(quaternion, scalar_first=True)
    site_rotation = Rotation.from_quat(sole_orientation_in_link, scalar_first=True)
    sole_rotation = link_rotation * site_rotation
    sole_position = position + link_rotation.apply(sole_position_in_link)
    forward = sole_rotation.as_matrix()[:, 0]
    flat = Rotation.from_euler("z", atan2(forward[1], forward[0]))
    delta = (sole_rotation.inv() * flat).as_rotvec()
    corrected = (
        sole_rotation * Rotation.from_rotvec(weight * delta) * site_rotation.inv()
    )
    sole_position[2] += weight * (height_m - sole_position[2])
    return (
        sole_position - corrected.apply(sole_position_in_link),
        corrected.as_quat(scalar_first=True),
    )
