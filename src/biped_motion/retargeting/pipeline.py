from collections.abc import Sequence

import numpy as np

from biped_motion.motion.models import HumanMotion, RobotMotion, RobotReferenceFrame

from .backend import RetargetingBackend
from .validation import compute_contact_kinematics, validate_robot_motion


def retarget_motion(
    backend: RetargetingBackend,
    motion: HumanMotion,
    *,
    contact_height_m: float = 0.02,
    contact_speed_m_s: float = 0.4,
    contact_min_duration_s: float = 0.05,
) -> RobotMotion:
    backend.prepare_motion(motion)
    references = backend.retarget_sequence(motion.to_frames())
    if not references:
        raise ValueError("Cannot retarget an empty motion")
    timestamps = motion.timestamps_s.copy()
    joint_positions = np.stack([frame.joint_positions for frame in references])
    root_positions = np.stack([frame.root_position for frame in references])
    root_orientations = _continuous_quaternions(
        np.stack([frame.root_orientation for frame in references])
    )
    contact_names, contacts = _infer_contacts(
        backend,
        references,
        timestamps,
        contact_height_m,
        contact_speed_m_s,
        contact_min_duration_s,
    )
    result = RobotMotion(
        timestamps_s=timestamps,
        joint_names=backend.robot_spec.joint_names,
        joint_positions=joint_positions,
        joint_velocities=_differentiate(joint_positions, timestamps),
        root_positions=root_positions,
        root_orientations=root_orientations,
        root_linear_velocities=_differentiate(root_positions, timestamps),
        root_angular_velocities=_angular_velocities(root_orientations, timestamps),
        contact_body_names=contact_names,
        contacts=contacts,
        metadata={
            **motion.metadata,
            **backend.metadata,
            "robot": backend.robot_spec.name,
            "robot_model_sha256": backend.robot_spec.fingerprint(),
            "coordinate_frame": "world_z_up",
            "quaternion_order": "wxyz",
            "contact_height_m": contact_height_m,
            "contact_speed_m_s": contact_speed_m_s,
            "contact_min_duration_s": contact_min_duration_s,
        },
    )
    validate_robot_motion(result, backend.robot_spec)
    return result


def _infer_contacts(
    backend: RetargetingBackend,
    references: Sequence[RobotReferenceFrame],
    timestamps: np.ndarray,
    height_threshold: float,
    speed_threshold: float,
    minimum_duration_s: float,
) -> tuple[tuple[str, ...], np.ndarray]:
    spec = backend.robot_spec
    body_positions, clearances, _, _ = compute_contact_kinematics(
        spec,
        list(references),
    )
    speeds = np.linalg.norm(_differentiate(body_positions, timestamps), axis=-1)
    contacts = (clearances <= height_threshold) & (speeds <= speed_threshold)
    frame_duration = (
        float(np.median(np.diff(timestamps))) if len(timestamps) > 1 else 0.0
    )
    minimum_frames = (
        max(1, round(minimum_duration_s / frame_duration))
        if frame_duration > 0.0
        else 1
    )
    contacts = _remove_short_boolean_runs(contacts, minimum_frames)
    return spec.contact_body_names, contacts


def _remove_short_boolean_runs(values: np.ndarray, minimum_frames: int) -> np.ndarray:
    result = values.copy()
    for column in range(result.shape[1]):
        trace = result[:, column]
        while True:
            boundaries = np.flatnonzero(np.diff(trace.astype(int))) + 1
            starts = np.concatenate(([0], boundaries))
            stops = np.concatenate((boundaries, [len(trace)]))
            short_run = next(
                (
                    (start, stop)
                    for start, stop in zip(starts, stops, strict=True)
                    if stop - start < minimum_frames
                ),
                None,
            )
            if short_run is None:
                break
            start, stop = short_run
            if start == 0 and stop == len(trace):
                break
            replacement = (
                trace[stop] if start == 0 and stop < len(trace) else trace[start - 1]
            )
            trace[start:stop] = replacement
    return result


def _differentiate(values: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    if len(timestamps) < 2:
        return np.zeros_like(values)
    return np.gradient(values, timestamps, axis=0)


def _continuous_quaternions(quaternions: np.ndarray) -> np.ndarray:
    result = quaternions.copy()
    result /= np.linalg.norm(result, axis=1, keepdims=True)
    for index in range(1, len(result)):
        if np.dot(result[index - 1], result[index]) < 0:
            result[index] *= -1
    return result


def _angular_velocities(quaternions: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    velocities = np.zeros((len(quaternions), 3), dtype=quaternions.dtype)
    for index in range(1, len(quaternions)):
        delta = _quaternion_multiply(
            quaternions[index], _quaternion_conjugate(quaternions[index - 1])
        )
        if delta[0] < 0:
            delta *= -1
        vector_norm = np.linalg.norm(delta[1:])
        if vector_norm > 1e-12:
            angle = 2.0 * np.arctan2(vector_norm, delta[0])
            velocities[index] = (
                delta[1:]
                / vector_norm
                * angle
                / (timestamps[index] - timestamps[index - 1])
            )
    if len(velocities) > 1:
        velocities[0] = velocities[1]
    return velocities


def _quaternion_conjugate(quaternion: np.ndarray) -> np.ndarray:
    return quaternion * np.array((1.0, -1.0, -1.0, -1.0))


def _quaternion_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return np.array(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        )
    )
