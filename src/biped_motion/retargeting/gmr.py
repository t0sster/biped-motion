import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from biped_motion.motion.models import HumanFrame, HumanMotion, RobotReferenceFrame
from biped_motion.retargeting.backend import RetargetingBackend
from biped_motion.retargeting.flat_support import (
    flatten_sole_target,
    support_weight,
    validate_support_intervals,
)
from biped_motion.robots.description import RobotDescription
from biped_motion.robots.kinematics import contact_clearances, contact_geom_groups


@dataclass(frozen=True, slots=True)
class _PositionTransform:
    source_neutral: np.ndarray
    target_neutral: np.ndarray
    gain: np.ndarray

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "_PositionTransform":
        return cls(
            source_neutral=np.asarray(config["source_neutral"], dtype=float),
            target_neutral=np.asarray(config["target_neutral"], dtype=float),
            gain=np.asarray(config["gain"], dtype=float),
        )

    def apply(self, position: np.ndarray) -> np.ndarray:
        return self.target_neutral + self.gain * (position - self.source_neutral)


def _load_gmr_runtime() -> tuple[type[Any], dict[str, Any], dict[str, dict[str, Any]]]:
    try:
        from general_motion_retargeting.motion_retarget import GeneralMotionRetargeting
        from general_motion_retargeting.params import IK_CONFIG_DICT, ROBOT_XML_DICT
    except ImportError as exc:
        raise ImportError(
            "GMRBackend requires the 'retarget' dependency group"
        ) from exc

    return GeneralMotionRetargeting, ROBOT_XML_DICT, IK_CONFIG_DICT


class GMRBackend(RetargetingBackend):
    def __init__(
        self,
        robot_spec: RobotDescription,
        ik_config_path: Path,
        *,
        source_profile: str = "smplx",
        actual_human_height: float | None = None,
        solver: str = "proxqp",
        damping: float = 0.5,
        use_velocity_limit: bool = False,
        offset_to_ground: bool = False,
        verbose: bool = False,
        robot_key: str | None = None,
        initialization_max_steps: int = 12,
        initialization_tolerance: float = 1e-4,
        sole_sites: dict[str, str] | None = None,
        flat_support_blend_s: float = 0.06,
    ) -> None:
        self._robot_spec = robot_spec
        self._offset_to_ground = offset_to_ground
        self._robot_key = robot_key or f"biped_motion_{robot_spec.name}"
        self._initialization_max_steps = initialization_max_steps
        self._initialization_tolerance = initialization_tolerance
        config_bytes = ik_config_path.read_bytes()
        ik_config = json.loads(config_bytes)
        self._metadata: dict[str, str | int | float | bool] = {
            "retargeting_backend": "gmr",
            "retargeting_source_profile": source_profile,
            "retargeting_config": ik_config_path.name,
            "retargeting_config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "retargeting_solver": solver,
            "retargeting_damping": damping,
        }
        if ik_config.pop("nominal_targets", False):
            import mujoco
            from scipy.spatial.transform import Rotation

            data = mujoco.MjData(robot_spec.model)
            data.qpos[:] = robot_spec.nominal_qpos
            mujoco.mj_forward(robot_spec.model, data)
            transform = ik_config["motion_transform"]
            root_pos = data.xpos[robot_spec.model.body(robot_spec.root_body_name).id]
            transform["root_translation"]["target_neutral"] = root_pos.tolist()
            source_rotation = Rotation.from_quat(
                (0.5, 0.5, 0.5, 0.5), scalar_first=True
            )
            for body_name, entry in ik_config["ik_match_table1"].items():
                body_id = robot_spec.model.body(body_name).id
                if entry[0] in transform["relative_positions"]:
                    transform["relative_positions"][entry[0]]["target_neutral"] = (
                        data.xpos[body_id] - root_pos
                    ).tolist()
                target_rotation = Rotation.from_quat(
                    data.xquat[body_id], scalar_first=True
                )
                entry[4] = (
                    (source_rotation.inv() * target_rotation)
                    .as_quat(scalar_first=True)
                    .tolist()
                )
            self._effective_config_dir = tempfile.TemporaryDirectory(
                prefix="biped-motion-gmr-"
            )
            effective_path = Path(self._effective_config_dir.name) / "profile.json"
            effective_path.write_text(json.dumps(ik_config))
            runtime_config_path = effective_path
        else:
            runtime_config_path = ik_config_path
        transform_config = ik_config.get("motion_transform")
        self._human_root_name = ik_config["human_root_name"]
        self._root_translation_transform: _PositionTransform | None = None
        self._root_horizontal_anchor_name: str | None = None
        self._root_horizontal_anchor_gain = 0.0
        self._relative_position_transforms: dict[str, _PositionTransform] = {}
        self._normalize_horizontal_origin = False
        self._normalize_heading = False
        self._root_frame_offset = np.array((1.0, 0.0, 0.0, 0.0))
        self._minimum_target_height: float | None = None
        self._ground_target_names: tuple[str, ...] = ()
        self._ground_projection_iterations = 0
        self._ground_clearance = 0.0
        self._shape_reference_leg_length: float | None = None
        self._nominal_posture_cost = 0.0
        if transform_config is not None:
            if any(scale != 1.0 for scale in ik_config["human_scale_table"].values()):
                raise ValueError(
                    "GMR human_scale_table must be 1.0 when motion_transform is used"
                )
            if actual_human_height is not None:
                raise ValueError(
                    "Normalize HumanFrame before using actual_human_height with motion_transform"
                )
            self._root_translation_transform = _PositionTransform.from_config(
                transform_config["root_translation"]
            )
            horizontal_anchor = transform_config.get("root_horizontal_anchor")
            if horizontal_anchor is not None:
                self._root_horizontal_anchor_name = horizontal_anchor["joint"]
                self._root_horizontal_anchor_gain = float(horizontal_anchor["gain"])
            self._normalize_horizontal_origin = transform_config.get(
                "normalize_horizontal_origin", False
            )
            self._normalize_heading = transform_config.get("normalize_heading", False)
            self._root_frame_offset = np.asarray(
                transform_config.get("root_frame_offset", (1.0, 0.0, 0.0, 0.0)),
                dtype=float,
            )
            self._minimum_target_height = transform_config.get("minimum_target_height")
            self._ground_target_names = tuple(
                transform_config.get("ground_target_names", ())
            )
            self._ground_projection_iterations = transform_config.get(
                "ground_projection_iterations", 0
            )
            self._ground_clearance = transform_config.get("ground_clearance", 0.0)
            shape_config = transform_config.get("shape_normalization")
            if shape_config is not None:
                self._shape_reference_leg_length = float(
                    shape_config["reference_leg_length"]
                )
            self._nominal_posture_cost = float(
                transform_config.get("nominal_posture_cost", 0.0)
            )
            self._relative_position_transforms = {
                name: _PositionTransform.from_config(transform)
                for name, transform in transform_config["relative_positions"].items()
            }

        factory, robot_xml_registry, ik_config_registry = _load_gmr_runtime()
        if not np.isfinite(flat_support_blend_s) or flat_support_blend_s < 0:
            raise ValueError("Flat support blend time must be finite and non-negative.")
        self._flat_support_blend_s = flat_support_blend_s
        self._sole_sites = sole_sites or {}
        self._support_intervals: dict[str, list[tuple[float, float]]] = {}
        self._support_clip_bounds = (0.0, 0.0)
        self._support_weights: dict[str, float] = {}
        self._ground_lifts: dict[str, float] = {}
        if self._sole_sites:
            backend = self

            class GMRWithFlatSupport(factory):
                def update_targets(self, human_data, offset_to_ground=False):
                    super().update_targets(human_data, offset_to_ground)
                    backend._apply_flat_support(self)

            factory = GMRWithFlatSupport

        robot_xml_registry[self._robot_key] = robot_spec.mjcf_path.resolve()
        ik_config_registry.setdefault(source_profile, {})[self._robot_key] = (
            runtime_config_path.resolve()
        )

        self._solver = factory(
            src_human=source_profile,
            tgt_robot=self._robot_key,
            actual_human_height=(
                None
                if self._root_translation_transform is not None
                else actual_human_height
            ),
            solver=solver,
            damping=damping,
            verbose=verbose,
            use_velocity_limit=use_velocity_limit,
        )
        if use_velocity_limit:
            raise ValueError("Velocity limits require an upstream GMR/Mink API fix")
        # GMR passes this value into Mink's safety_break positional parameter.
        # False restores Mink's normal tolerance while its default joint limits remain active.
        self._solver.ik_limits = False
        solver_model = getattr(self._solver.configuration, "model", None)
        self._contact_geom_groups = (
            contact_geom_groups(solver_model, self.robot_spec.contact_body_names)
            if solver_model is not None
            else []
        )
        self._last_target_frame: HumanFrame | None = None
        self._last_normalized_human_frame: HumanFrame | None = None
        self._subject_neutral_offsets: dict[str, np.ndarray] = {}
        self._shape_scale = 1.0
        self.reset()

    def set_flat_support(self, labels: bool | dict, timestamps_s: np.ndarray) -> None:
        self._support_clip_bounds = (float(timestamps_s[0]), float(timestamps_s[-1]))
        self._support_intervals = validate_support_intervals(
            labels, tuple(self._sole_sites), *self._support_clip_bounds
        )

    def _apply_flat_support(self, solver) -> None:
        from mink import SE3, SO3

        for name, weight in self._support_weights.items():
            if weight <= 0:
                continue
            site = solver.model.site(self._sole_sites[name])
            position, orientation = solver.scaled_human_data[name]
            position, orientation = flatten_sole_target(
                position,
                orientation,
                site.pos,
                site.quat,
                weight=weight,
                height_m=self._ground_clearance + self._ground_lifts.get(name, 0.0),
            )
            solver.scaled_human_data[name] = (position, orientation)
            target = SE3.from_rotation_and_translation(SO3(orientation), position)
            for task in self._flat_support_tasks[name]:
                task.set_target(target)

    def _add_nominal_posture_task(self) -> None:
        model = getattr(self._solver.configuration, "model", None)
        if model is None or self._nominal_posture_cost <= 0.0:
            return
        from mink import PostureTask

        task = PostureTask(model, cost=self._nominal_posture_cost)
        target = self._solver.configuration.data.qpos.copy()
        addresses = self._joint_addresses(model)
        target[addresses] = self.robot_spec.nominal_joint_positions
        task.set_target(target)
        self._solver.tasks1.append(task)

    @property
    def robot_spec(self) -> RobotDescription:
        return self._robot_spec

    @property
    def metadata(self) -> dict[str, str | int | float | bool]:
        return self._metadata.copy()

    @property
    def last_target_frame(self) -> HumanFrame | None:
        """Human targets after BitmoDe transform and GMR offsets."""
        return self._last_target_frame

    @property
    def last_normalized_human_frame(self) -> HumanFrame | None:
        return self._last_normalized_human_frame

    def prepare_motion(self, motion: HumanMotion) -> None:
        self._subject_neutral_offsets = {}
        self._shape_scale = 1.0
        neutral = motion.neutral_joint_positions
        if neutral is None or self._shape_reference_leg_length is None:
            return
        positions = dict(zip(motion.joint_names, neutral, strict=True))
        root = positions[self._human_root_name]
        self._subject_neutral_offsets = {
            name: positions[name] - root
            for name in self._ground_target_names
            if name in positions
        }
        leg_lengths = [
            np.linalg.norm(offset) for offset in self._subject_neutral_offsets.values()
        ]
        if leg_lengths:
            self._shape_scale = self._shape_reference_leg_length / float(
                np.mean(leg_lengths)
            )

    def reset(self) -> None:
        self._last_target_frame = None
        self._last_normalized_human_frame = None
        self._subject_neutral_local: dict[str, np.ndarray] = {}
        self._subject_neutral_root_height: float | None = None
        self._motion_rotation: np.ndarray | None = None
        self._motion_rotation_quaternion: np.ndarray | None = None
        self._motion_origin: np.ndarray | None = None
        self._motion_target_origin: np.ndarray | None = None
        self._solver.setup_retarget_configuration()
        self._flat_support_tasks = {}
        for name, site_name in self._sole_sites.items():
            solver = self._solver
            tasks = [
                mapping[name]
                for enabled, mapping in (
                    (solver.use_ik_match_table1, solver.human_body_to_task1),
                    (solver.use_ik_match_table2, solver.human_body_to_task2),
                )
                if enabled and name in mapping
            ]
            site = solver.model.site(site_name)
            parent = solver.model.body(int(site.bodyid[0])).name
            if not tasks or any(task.frame_name != parent for task in tasks):
                raise ValueError(
                    f"Flat support for {name} requires IK targets on the parent "
                    f"body {parent!r} of sole site {site_name!r}."
                )
            self._flat_support_tasks[name] = tasks
        self._add_nominal_posture_task()
        configuration = self._solver.configuration
        qpos = configuration.data.qpos.copy()
        addresses = self._joint_addresses(configuration.model)
        qpos[addresses] = self.robot_spec.nominal_joint_positions
        qpos[:7] = self.robot_spec.nominal_qpos[:7]
        configuration.update(qpos)

    def initialize(self, frame: HumanFrame) -> RobotReferenceFrame:
        self.reset()
        previous_qpos = self._solver.configuration.data.qpos.copy()
        result: RobotReferenceFrame | None = None
        for _ in range(self._initialization_max_steps):
            result = self.retarget_frame(frame)
            current_qpos = self._solver.configuration.data.qpos.copy()
            if (
                np.linalg.norm(current_qpos - previous_qpos)
                < self._initialization_tolerance
            ):
                break
            previous_qpos = current_qpos
        if result is None:
            raise ValueError("initialization_max_steps must be positive")
        return result

    def retarget_frame(self, frame: HumanFrame) -> RobotReferenceFrame:
        if frame.joint_orientations is None:
            raise ValueError("GMR requires global orientations for human joints")

        human_data = {
            name: (position.copy(), orientation.copy())
            for name, position, orientation in zip(
                frame.joint_names,
                frame.joint_positions,
                frame.joint_orientations,
                strict=True,
            )
        }
        normalized_human_data = self._normalize_motion_frame(human_data)
        self._last_normalized_human_frame = _human_frame_from_data(
            frame.timestamp_s,
            normalized_human_data,
        )
        human_data = self._apply_motion_transform(normalized_human_data)
        self._support_weights = {
            name: support_weight(
                frame.timestamp_s,
                intervals,
                self._support_clip_bounds,
                self._flat_support_blend_s,
            )
            for name, intervals in self._support_intervals.items()
        }
        self._ground_lifts = {}
        qpos = self._retarget_with_ground_projection(human_data)
        qpos = self._clamp_joint_positions(qpos)
        self._last_target_frame = None
        scaled_human_data = getattr(self._solver, "scaled_human_data", None)
        if scaled_human_data:
            target_names = tuple(scaled_human_data)
            self._last_target_frame = HumanFrame(
                timestamp_s=frame.timestamp_s,
                joint_names=target_names,
                joint_positions=np.stack(
                    [scaled_human_data[name][0] for name in target_names]
                ).copy(),
                joint_orientations=np.stack(
                    [scaled_human_data[name][1] for name in target_names]
                ).copy(),
            )

        if self.robot_spec.floating_base:
            root_position = qpos[:3].copy()
            root_orientation = qpos[3:7].copy()
        else:
            root_position = np.zeros(3, dtype=qpos.dtype)
            root_orientation = np.array((1.0, 0.0, 0.0, 0.0), dtype=qpos.dtype)

        addresses = self._joint_addresses(self._solver.configuration.model)
        return RobotReferenceFrame(
            timestamp_s=frame.timestamp_s,
            joint_names=self.robot_spec.joint_names,
            joint_positions=qpos[addresses].copy(),
            root_position=root_position,
            root_orientation=root_orientation,
        )

    def _joint_addresses(self, model) -> np.ndarray:
        return np.array(
            [model.joint(name).qposadr[0] for name in self.robot_spec.joint_names]
        )

    def _clamp_joint_positions(self, qpos: np.ndarray) -> np.ndarray:
        result = qpos.copy()
        addresses = self._joint_addresses(self._solver.configuration.model)
        limits = np.asarray(self.robot_spec.joint_limits)
        result[addresses] = np.clip(
            result[addresses],
            limits[:, 0],
            limits[:, 1],
        )
        self._solver.configuration.update(result)
        return result

    def _retarget_with_ground_projection(
        self,
        human_data: dict[str, tuple[np.ndarray, np.ndarray]],
    ) -> np.ndarray:
        if not self._contact_geom_groups:
            return np.asarray(
                self._solver.retarget(
                    human_data,
                    offset_to_ground=self._offset_to_ground,
                )
            )
        corrections = np.zeros(len(self._ground_target_names))
        qpos = np.empty(0)
        for iteration in range(self._ground_projection_iterations + 1):
            adjusted_data = {
                name: (position.copy(), orientation.copy())
                for name, (position, orientation) in human_data.items()
            }
            for name, correction in zip(
                self._ground_target_names, corrections, strict=True
            ):
                position, orientation = adjusted_data[name]
                position[2] += correction
                adjusted_data[name] = (position, orientation)
            if self._support_weights:
                self._ground_lifts = dict(
                    zip(self._ground_target_names, corrections, strict=True)
                )
            qpos = np.asarray(
                self._solver.retarget(
                    adjusted_data,
                    offset_to_ground=self._offset_to_ground,
                )
            )
            if iteration == self._ground_projection_iterations:
                break
            clearances = contact_clearances(
                self._solver.configuration.model,
                self._solver.configuration.data,
                self._contact_geom_groups,
            )
            penetration = np.maximum(0.0, self._ground_clearance - clearances)
            if not np.any(penetration):
                break
            corrections += penetration
        return qpos

    def _apply_motion_transform(
        self,
        human_data: dict[str, tuple[np.ndarray, np.ndarray]],
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        if self._root_translation_transform is None:
            return human_data

        root_position, root_orientation = human_data[self._human_root_name]
        aligned_root_orientation = _quaternion_multiply(
            root_orientation, self._root_frame_offset
        )
        root_matrix = _quaternion_matrix(aligned_root_orientation)
        root_yaw = np.arctan2(root_matrix[1, 0], root_matrix[0, 0])
        world_from_root = _yaw_matrix(root_yaw)
        transformed_pelvis_position = self._root_translation_transform.apply(
            self._normalize_root_translation(root_position)
        )
        transformed_root_position = transformed_pelvis_position.copy()
        if self._root_horizontal_anchor_name is not None:
            anchor_position = human_data[self._root_horizontal_anchor_name][0]
            anchored_position = root_position.copy()
            anchored_position[:2] += self._root_horizontal_anchor_gain * (
                anchor_position[:2] - root_position[:2]
            )
            transformed_anchor = self._root_translation_transform.apply(
                self._normalize_root_translation(anchored_position)
            )
            transformed_root_position[:2] = transformed_anchor[:2]
        transformed_data = {}
        for name, (position, orientation) in human_data.items():
            transform = self._relative_position_transforms.get(name)
            if name == self._human_root_name:
                transformed_position = transformed_root_position
            elif transform is None:
                transformed_position = position
            else:
                local_position = world_from_root.T @ (position - root_position)
                subject_neutral = self._subject_neutral_local.get(name)
                if subject_neutral is not None:
                    local_position = transform.source_neutral + self._shape_scale * (
                        local_position - subject_neutral
                    )
                transformed_position = transformed_pelvis_position + (
                    world_from_root @ transform.apply(local_position)
                )
            transformed_data[name] = (transformed_position.copy(), orientation.copy())
        if self._minimum_target_height is not None:
            target_heights = [
                transformed_data[name][0][2]
                for name in self._ground_target_names
                if name in transformed_data
            ]
            if target_heights:
                height_correction = max(
                    0.0, self._minimum_target_height - min(target_heights)
                )
                if height_correction > 0.0:
                    correction = np.array((0.0, 0.0, height_correction))
                    transformed_data = {
                        name: (position + correction, orientation)
                        for name, (position, orientation) in transformed_data.items()
                    }
        return transformed_data

    def _normalize_root_translation(self, position: np.ndarray) -> np.ndarray:
        if self._subject_neutral_root_height is None:
            return position
        assert self._root_translation_transform is not None
        return self._root_translation_transform.source_neutral + self._shape_scale * (
            position - np.array((0.0, 0.0, self._subject_neutral_root_height))
        )

    def _normalize_motion_frame(
        self,
        human_data: dict[str, tuple[np.ndarray, np.ndarray]],
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        root_position, root_orientation = human_data[self._human_root_name]
        if self._motion_rotation is None:
            aligned_orientation = _quaternion_multiply(
                root_orientation, self._root_frame_offset
            )
            world_from_root = _quaternion_matrix(aligned_orientation)
            yaw = (
                np.arctan2(world_from_root[1, 0], world_from_root[0, 0])
                if self._normalize_heading
                else 0.0
            )
            half_yaw = -0.5 * yaw
            self._motion_rotation_quaternion = np.array(
                (np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw))
            )
            self._motion_rotation = _quaternion_matrix(self._motion_rotation_quaternion)
            self._motion_origin = np.array((root_position[0], root_position[1], 0.0))
            self._motion_target_origin = (
                np.zeros(3)
                if self._normalize_horizontal_origin
                else self._motion_origin
            )
            if self._subject_neutral_offsets:
                source_rotation = _quaternion_matrix(root_orientation)
                self._subject_neutral_local = {
                    name: self._motion_rotation @ source_rotation @ offset
                    for name, offset in self._subject_neutral_offsets.items()
                }
                assert self._root_translation_transform is not None
                self._subject_neutral_root_height = float(
                    self._root_translation_transform.source_neutral[2]
                    / self._shape_scale
                )

        assert self._motion_origin is not None
        assert self._motion_target_origin is not None
        assert self._motion_rotation_quaternion is not None
        return {
            name: (
                self._motion_target_origin
                + self._motion_rotation @ (position - self._motion_origin),
                _quaternion_multiply(self._motion_rotation_quaternion, orientation),
            )
            for name, (position, orientation) in human_data.items()
        }


def _quaternion_matrix(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = quaternion
    return np.array(
        (
            (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
        )
    )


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


def _yaw_matrix(yaw: float) -> np.ndarray:
    cosine = np.cos(yaw)
    sine = np.sin(yaw)
    return np.array(((cosine, -sine, 0.0), (sine, cosine, 0.0), (0.0, 0.0, 1.0)))


def _human_frame_from_data(
    timestamp_s: float,
    human_data: dict[str, tuple[np.ndarray, np.ndarray]],
) -> HumanFrame:
    names = tuple(human_data)
    return HumanFrame(
        timestamp_s=timestamp_s,
        joint_names=names,
        joint_positions=np.stack([human_data[name][0] for name in names]),
        joint_orientations=np.stack([human_data[name][1] for name in names]),
    )
