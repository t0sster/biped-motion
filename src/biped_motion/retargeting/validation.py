from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from biped_motion.motion.models import RobotMotion, RobotReferenceFrame
from biped_motion.robots.description import RobotDescription
from biped_motion.robots.kinematics import (
    contact_clearances,
    contact_geom_groups,
    contact_height_spans,
)


@dataclass(frozen=True, slots=True)
class MotionQualityReport:
    frame_count: int
    duration_s: float
    fps: float | None
    quaternion_norm_error_max: float
    joint_limit_margin_min_rad: float
    joint_limit_margin_min_joint: str
    joint_limit_margin_min_frame: int
    joint_limit_frames: dict[str, int]
    joint_limit_ranges: dict[str, tuple[tuple[int, int], ...]]
    joint_speed_max_rad_s: dict[str, float]
    joint_speed_max_frames: dict[str, int]
    joint_speed_p99_rad_s: dict[str, float]
    root_linear_speed_max_m_s: float
    root_linear_speed_max_frame: int
    root_linear_speed_p99_m_s: float
    root_angular_speed_max_rad_s: float
    root_angular_speed_max_frame: int
    root_angular_speed_p99_rad_s: float
    root_tilt_max_deg: float
    root_tilt_max_frame: int
    contact_clearance_min_m: dict[str, float]
    contact_tilt_p95_deg: dict[str, float | None]
    contact_height_span_p95_m: dict[str, float | None]
    contact_fraction: dict[str, float]
    contact_transitions: dict[str, int]
    double_support_fraction: float
    flight_fraction: float
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_robot_motion(motion: RobotMotion, robot_spec: RobotDescription) -> None:
    frame_count = len(motion)
    joint_count = len(robot_spec.joint_names)
    contact_count = len(robot_spec.contact_body_names)
    expected_shapes = {
        "joint_positions": (frame_count, joint_count),
        "joint_velocities": (frame_count, joint_count),
        "root_positions": (frame_count, 3),
        "root_orientations": (frame_count, 4),
        "root_linear_velocities": (frame_count, 3),
        "root_angular_velocities": (frame_count, 3),
        "contacts": (frame_count, contact_count),
    }
    for name, shape in expected_shapes.items():
        if np.shape(getattr(motion, name)) != shape:
            raise ValueError(f"{name} must have shape {shape}")
    if motion.joint_names != robot_spec.joint_names:
        raise ValueError("RobotMotion joint order does not match RobotDescription")
    if motion.contact_body_names != robot_spec.contact_body_names:
        raise ValueError(
            "RobotMotion contact body order does not match RobotDescription"
        )
    if frame_count == 0 or np.any(np.diff(motion.timestamps_s) <= 0.0):
        raise ValueError(
            "RobotMotion timestamps must be non-empty and strictly increasing"
        )
    numeric_arrays = (
        motion.timestamps_s,
        motion.joint_positions,
        motion.joint_velocities,
        motion.root_positions,
        motion.root_orientations,
        motion.root_linear_velocities,
        motion.root_angular_velocities,
    )
    if not all(np.all(np.isfinite(values)) for values in numeric_arrays):
        raise ValueError("RobotMotion contains non-finite values")


def analyze_robot_motion(
    motion: RobotMotion, robot_spec: RobotDescription
) -> MotionQualityReport:
    validate_robot_motion(motion, robot_spec)
    limits = np.asarray(robot_spec.joint_limits)
    lower_margins = motion.joint_positions - limits[:, 0]
    upper_margins = limits[:, 1] - motion.joint_positions
    margins = np.minimum(lower_margins, upper_margins)
    minimum_margin_frame, minimum_margin_joint = np.unravel_index(
        np.argmin(margins), margins.shape
    )
    limit_frames = {
        name: int(np.count_nonzero(margins[:, index] <= 1e-4))
        for index, name in enumerate(robot_spec.joint_names)
    }
    limit_ranges = {
        name: _boolean_ranges(margins[:, index] <= 1e-4)
        for index, name in enumerate(robot_spec.joint_names)
    }
    speed_max = {
        name: float(np.max(np.abs(motion.joint_velocities[:, index])))
        for index, name in enumerate(robot_spec.joint_names)
    }
    speed_max_frames = {
        name: int(np.argmax(np.abs(motion.joint_velocities[:, index])))
        for index, name in enumerate(robot_spec.joint_names)
    }
    speed_p99 = {
        name: float(np.percentile(np.abs(motion.joint_velocities[:, index]), 99.0))
        for index, name in enumerate(robot_spec.joint_names)
    }
    root_linear_speeds = np.linalg.norm(motion.root_linear_velocities, axis=1)
    root_angular_speeds = np.linalg.norm(motion.root_angular_velocities, axis=1)
    _, clearances, foot_tilts, height_spans = compute_contact_kinematics(
        robot_spec,
        motion.to_frames(),
    )
    contact_fraction = {
        name: float(np.mean(motion.contacts[:, index]))
        for index, name in enumerate(motion.contact_body_names)
    }
    transitions = {
        name: int(np.count_nonzero(np.diff(motion.contacts[:, index].astype(int))))
        for index, name in enumerate(motion.contact_body_names)
    }
    quaternion_norm_error = np.abs(
        np.linalg.norm(motion.root_orientations, axis=1) - 1.0
    )
    root_tilt = np.arccos(
        np.clip(
            1.0
            - 2.0
            * (
                motion.root_orientations[:, 1] ** 2
                + motion.root_orientations[:, 2] ** 2
            ),
            -1.0,
            1.0,
        )
    )
    warnings = []
    if np.min(margins) < -1e-6:
        warnings.append("joint limit violation")
    if any(count > 0.01 * len(motion) for count in limit_frames.values()):
        warnings.append("joint remains near a limit for more than 1% of frames")
    if np.min(clearances) < -0.005:
        warnings.append("foot geometry penetrates the floor by more than 5 mm")
    if np.max(root_tilt) > np.deg2rad(45.0):
        warnings.append("root tilt exceeds 45 degrees")
    if np.max(quaternion_norm_error) > 1e-3:
        warnings.append("root quaternion is not normalized")

    return MotionQualityReport(
        frame_count=len(motion),
        duration_s=float(motion.timestamps_s[-1] - motion.timestamps_s[0]),
        fps=motion.fps,
        quaternion_norm_error_max=float(np.max(quaternion_norm_error)),
        joint_limit_margin_min_rad=float(np.min(margins)),
        joint_limit_margin_min_joint=robot_spec.joint_names[minimum_margin_joint],
        joint_limit_margin_min_frame=int(minimum_margin_frame),
        joint_limit_frames=limit_frames,
        joint_limit_ranges=limit_ranges,
        joint_speed_max_rad_s=speed_max,
        joint_speed_max_frames=speed_max_frames,
        joint_speed_p99_rad_s=speed_p99,
        root_linear_speed_max_m_s=float(np.max(root_linear_speeds)),
        root_linear_speed_max_frame=int(np.argmax(root_linear_speeds)),
        root_linear_speed_p99_m_s=float(np.percentile(root_linear_speeds, 99.0)),
        root_angular_speed_max_rad_s=float(np.max(root_angular_speeds)),
        root_angular_speed_max_frame=int(np.argmax(root_angular_speeds)),
        root_angular_speed_p99_rad_s=float(np.percentile(root_angular_speeds, 99.0)),
        root_tilt_max_deg=float(np.rad2deg(np.max(root_tilt))),
        root_tilt_max_frame=int(np.argmax(root_tilt)),
        contact_clearance_min_m={
            name: float(np.min(clearances[:, index]))
            for index, name in enumerate(motion.contact_body_names)
        },
        contact_tilt_p95_deg={
            name: _contact_percentile(
                foot_tilts[:, index], motion.contacts[:, index], 95.0
            )
            for index, name in enumerate(motion.contact_body_names)
        },
        contact_height_span_p95_m={
            name: _contact_percentile(
                height_spans[:, index], motion.contacts[:, index], 95.0
            )
            for index, name in enumerate(motion.contact_body_names)
        },
        contact_fraction=contact_fraction,
        contact_transitions=transitions,
        double_support_fraction=float(np.mean(np.all(motion.contacts, axis=1))),
        flight_fraction=float(np.mean(~np.any(motion.contacts, axis=1))),
        warnings=tuple(warnings),
    )


def _boolean_ranges(values: np.ndarray) -> tuple[tuple[int, int], ...]:
    indices = np.flatnonzero(values)
    if len(indices) == 0:
        return ()
    boundaries = np.flatnonzero(np.diff(indices) > 1) + 1
    groups = np.split(indices, boundaries)
    return tuple((int(group[0]), int(group[-1])) for group in groups)


def compute_contact_kinematics(
    robot_spec: RobotDescription,
    references: list[RobotReferenceFrame],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from mujoco._enums import mjtObj
    from mujoco._functions import mj_forward, mj_name2id
    from mujoco._structs import MjData

    model = robot_spec.model
    data = MjData(model)
    body_ids = [
        mj_name2id(model, mjtObj.mjOBJ_BODY, name)
        for name in robot_spec.contact_body_names
    ]
    body_geom_ids = contact_geom_groups(model, robot_spec.contact_body_names)
    body_positions = np.empty((len(references), len(body_ids), 3))
    clearances = np.empty((len(references), len(body_ids)))
    tilts = np.empty((len(references), len(body_ids)))
    height_spans = np.empty((len(references), len(body_ids)))
    for frame_index, frame in enumerate(references):
        if robot_spec.floating_base:
            data.qpos[:3] = frame.root_position
            data.qpos[3:7] = frame.root_orientation
        for name, position in zip(
            frame.joint_names, frame.joint_positions, strict=True
        ):
            joint_id = mj_name2id(model, mjtObj.mjOBJ_JOINT, name)
            data.qpos[model.jnt_qposadr[joint_id]] = position
        mj_forward(model, data)
        body_positions[frame_index] = data.xpos[body_ids]
        clearances[frame_index] = contact_clearances(model, data, body_geom_ids)
        body_rotations = data.xmat[body_ids].reshape(-1, 3, 3)
        tilts[frame_index] = np.rad2deg(
            np.arccos(np.clip(body_rotations[:, 2, 2], -1.0, 1.0))
        )
        height_spans[frame_index] = contact_height_spans(model, data, body_geom_ids)
    return body_positions, clearances, tilts, height_spans


def _contact_percentile(
    values: np.ndarray,
    contacts: np.ndarray,
    percentile: float,
) -> float | None:
    selected = values[contacts]
    return float(np.percentile(selected, percentile)) if len(selected) else None
