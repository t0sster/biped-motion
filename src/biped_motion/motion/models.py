from dataclasses import dataclass, field
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

FloatArray: TypeAlias = NDArray[np.floating[Any]]
MetadataValue = str | int | float | bool


@dataclass(slots=True)
class HumanFrame:
    """Human joints in world coordinates at one point in time."""

    timestamp_s: float
    joint_names: tuple[str, ...]
    joint_positions: FloatArray
    joint_orientations: FloatArray | None = None
    joint_confidences: FloatArray | None = None


@dataclass(slots=True)
class RobotReferenceFrame:
    """Robot pose produced by retargeting and consumed by training or runtime."""

    timestamp_s: float
    joint_names: tuple[str, ...]
    joint_positions: FloatArray
    root_position: FloatArray
    root_orientation: FloatArray
    joint_velocities: FloatArray | None = None


@dataclass(slots=True)
class HumanMotion:
    """A source-independent sequence of human joints in world coordinates."""

    timestamps_s: FloatArray
    joint_names: tuple[str, ...]
    joint_positions: FloatArray
    joint_orientations: FloatArray | None = None
    joint_confidences: FloatArray | None = None
    neutral_joint_positions: FloatArray | None = None
    metadata: dict[str, MetadataValue] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.timestamps_s)

    @property
    def fps(self) -> float | None:
        if len(self.timestamps_s) < 2:
            return None
        return float(1.0 / np.median(np.diff(self.timestamps_s)))

    def to_frames(self) -> list[HumanFrame]:
        frames = []
        for index, timestamp_s in enumerate(self.timestamps_s):
            orientations = (
                None
                if self.joint_orientations is None
                else self.joint_orientations[index].copy()
            )
            confidences = (
                None
                if self.joint_confidences is None
                else self.joint_confidences[index].copy()
            )
            frames.append(
                HumanFrame(
                    timestamp_s=float(timestamp_s),
                    joint_names=self.joint_names,
                    joint_positions=self.joint_positions[index].copy(),
                    joint_orientations=orientations,
                    joint_confidences=confidences,
                )
            )
        return frames


@dataclass(slots=True)
class RobotMotion:
    """Robot-native motion consumed by training and runtime."""

    timestamps_s: FloatArray
    joint_names: tuple[str, ...]
    joint_positions: FloatArray
    joint_velocities: FloatArray
    root_positions: FloatArray
    root_orientations: FloatArray
    root_linear_velocities: FloatArray
    root_angular_velocities: FloatArray
    contact_body_names: tuple[str, ...]
    contacts: np.ndarray
    metadata: dict[str, MetadataValue] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.timestamps_s)

    @property
    def fps(self) -> float | None:
        if len(self.timestamps_s) < 2:
            return None
        return float(1.0 / np.median(np.diff(self.timestamps_s)))

    def to_frames(self) -> list[RobotReferenceFrame]:
        return [
            RobotReferenceFrame(
                timestamp_s=float(timestamp_s),
                joint_names=self.joint_names,
                joint_positions=self.joint_positions[index].copy(),
                joint_velocities=self.joint_velocities[index].copy(),
                root_position=self.root_positions[index].copy(),
                root_orientation=self.root_orientations[index].copy(),
            )
            for index, timestamp_s in enumerate(self.timestamps_s)
        ]
