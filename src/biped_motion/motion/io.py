import json
from pathlib import Path

import numpy as np

from .models import HumanMotion, RobotMotion

SCHEMA_VERSION = 1


def save_human_motion(path: Path, motion: HumanMotion) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    orientations = (
        np.empty((0, 0, 4))
        if motion.joint_orientations is None
        else motion.joint_orientations
    )
    confidences = (
        np.empty((0, 0))
        if motion.joint_confidences is None
        else motion.joint_confidences
    )
    np.savez_compressed(
        path,
        kind="human_motion",
        schema_version=SCHEMA_VERSION,
        timestamps_s=motion.timestamps_s,
        joint_names=np.asarray(motion.joint_names),
        joint_positions=motion.joint_positions,
        joint_orientations=orientations,
        has_joint_orientations=motion.joint_orientations is not None,
        joint_confidences=confidences,
        has_joint_confidences=motion.joint_confidences is not None,
        neutral_joint_positions=(
            np.empty((0, 3))
            if motion.neutral_joint_positions is None
            else motion.neutral_joint_positions
        ),
        has_neutral_joint_positions=motion.neutral_joint_positions is not None,
        metadata=json.dumps(motion.metadata),
    )


def load_human_motion(path: Path) -> HumanMotion:
    with np.load(path, allow_pickle=False) as data:
        _check_file(data, "human_motion")
        has_orientations = bool(data["has_joint_orientations"].item())
        has_neutral = (
            bool(data["has_neutral_joint_positions"].item())
            if "has_neutral_joint_positions" in data
            else False
        )
        has_confidences = (
            bool(data["has_joint_confidences"].item())
            if "has_joint_confidences" in data
            else False
        )
        return HumanMotion(
            timestamps_s=data["timestamps_s"].copy(),
            joint_names=tuple(data["joint_names"].tolist()),
            joint_positions=data["joint_positions"].copy(),
            joint_orientations=(
                data["joint_orientations"].copy() if has_orientations else None
            ),
            joint_confidences=(
                data["joint_confidences"].copy() if has_confidences else None
            ),
            neutral_joint_positions=(
                data["neutral_joint_positions"].copy() if has_neutral else None
            ),
            metadata=json.loads(str(data["metadata"].item())),
        )


def save_robot_motion(path: Path, motion: RobotMotion) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        kind="robot_motion",
        schema_version=SCHEMA_VERSION,
        timestamps_s=motion.timestamps_s,
        joint_names=np.asarray(motion.joint_names),
        joint_positions=motion.joint_positions,
        joint_velocities=motion.joint_velocities,
        root_positions=motion.root_positions,
        root_orientations=motion.root_orientations,
        root_linear_velocities=motion.root_linear_velocities,
        root_angular_velocities=motion.root_angular_velocities,
        contact_body_names=np.asarray(motion.contact_body_names),
        contacts=motion.contacts,
        metadata=json.dumps(motion.metadata),
    )


def load_robot_motion(path: Path) -> RobotMotion:
    with np.load(path, allow_pickle=False) as data:
        _check_file(data, "robot_motion")
        return RobotMotion(
            timestamps_s=data["timestamps_s"].copy(),
            joint_names=tuple(data["joint_names"].tolist()),
            joint_positions=data["joint_positions"].copy(),
            joint_velocities=data["joint_velocities"].copy(),
            root_positions=data["root_positions"].copy(),
            root_orientations=data["root_orientations"].copy(),
            root_linear_velocities=data["root_linear_velocities"].copy(),
            root_angular_velocities=data["root_angular_velocities"].copy(),
            contact_body_names=tuple(data["contact_body_names"].tolist()),
            contacts=data["contacts"].copy(),
            metadata=json.loads(str(data["metadata"].item())),
        )


def motion_kind(path: Path) -> str | None:
    with np.load(path, allow_pickle=False) as data:
        return str(data["kind"].item()) if "kind" in data else None


def _check_file(data: np.lib.npyio.NpzFile, expected_kind: str) -> None:
    kind = str(data["kind"].item())
    version = int(data["schema_version"].item())
    if kind != expected_kind:
        raise ValueError(f"Expected {expected_kind}, got {kind}")
    if version != SCHEMA_VERSION:
        raise ValueError(f"Unsupported motion schema version: {version}")
