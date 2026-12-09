import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from biped_motion.robots.description import RobotDescription

from .models import RobotMotion


def _resample(motion: RobotMotion, fps: float):
    times = np.asarray(motion.timestamps_s, dtype=float)
    if len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("At least two increasing, finite timestamps are required.")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("FPS must be positive and finite.")
    times = times - times[0]
    output_times = np.arange(int(np.floor(times[-1] * fps + 1e-8)) + 1) / fps
    if len(output_times) < 2:
        raise ValueError("Motion is shorter than one output interval.")
    positions = np.column_stack(
        [np.interp(output_times, times, row) for row in motion.root_positions.T]
    )
    joints = np.column_stack(
        [np.interp(output_times, times, row) for row in motion.joint_positions.T]
    )
    rotations = Slerp(
        times, Rotation.from_quat(motion.root_orientations, scalar_first=True)
    )(np.minimum(output_times, times[-1]))
    return output_times, positions, rotations.as_quat(scalar_first=True), joints


def export_mjlab_motion(
    motion: RobotMotion,
    robot: RobotDescription,
    output: Path,
    *,
    fps: float = 50.0,
) -> None:
    if set(motion.joint_names) != set(robot.joint_names):
        raise ValueError("Motion joint names do not match the selected robot.")
    count = len(motion.timestamps_s)
    if len(set(motion.joint_names)) != len(motion.joint_names):
        raise ValueError("Motion has duplicate joint names.")
    for name, shape in (
        ("joint_positions", (count, len(robot.joint_names))),
        ("root_positions", (count, 3)),
        ("root_orientations", (count, 4)),
    ):
        array = np.asarray(getattr(motion, name))
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"Invalid shape or values in {name}.")
    if not np.allclose(
        np.linalg.norm(motion.root_orientations, axis=-1), 1.0, atol=1e-3
    ):
        raise ValueError("Root quaternions must be normalized.")
    model_hash = robot.fingerprint()
    if motion.metadata.get("robot_model_sha256", model_hash) != model_hash:
        raise ValueError("Robot model changed; retarget the human motion again.")
    times, roots, quats, joints = _resample(motion, fps)
    model, data = robot.model, mujoco.MjData(robot.model)
    qpos = np.tile(robot.nominal_qpos, (len(times), 1))
    addresses = np.array([model.joint(n).qposadr[0] for n in motion.joint_names])
    qpos[:, :3], qpos[:, 3:7], qpos[:, addresses] = roots, quats, joints
    qvel = np.empty((len(times), model.nv))
    for i in range(len(times)):
        left, right = max(0, i - 1), min(len(times) - 1, i + 1)
        mujoco.mj_differentiatePos(
            model, qvel[i], times[right] - times[left], qpos[left], qpos[right]
        )
    body_ids = np.arange(1, model.nbody)
    log = {
        name: []
        for name in ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
    }
    spatial_velocity = np.empty(6)
    for pose, velocity in zip(qpos, qvel, strict=True):
        data.qpos[:], data.qvel[:] = pose, velocity
        mujoco.mj_forward(model, data)
        log["body_pos_w"].append(data.xpos[body_ids].copy())
        log["body_quat_w"].append(data.xquat[body_ids].copy())
        linear, angular = [], []
        for body_id in body_ids:
            mujoco.mj_objectVelocity(
                model, data, mujoco.mjtObj.mjOBJ_XBODY, body_id, spatial_velocity, 0
            )
            angular.append(spatial_velocity[:3].copy())
            linear.append(spatial_velocity[3:].copy())
        log["body_lin_vel_w"].append(linear)
        log["body_ang_vel_w"].append(angular)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        fps=fps,
        joint_names=np.asarray(robot.joint_names),
        body_names=np.asarray(robot.body_names),
        joint_pos=qpos[:, robot.joint_qpos_addresses].astype(np.float32),
        joint_vel=qvel[:, robot.joint_dof_addresses].astype(np.float32),
        metadata=json.dumps({**motion.metadata, "robot_model_sha256": model_hash}),
        **{name: np.asarray(array, dtype=np.float32) for name, array in log.items()},
    )


def load_robot_csv(
    path: Path,
    robot: RobotDescription,
    *,
    fps: float,
    joint_names: tuple[str, ...],
    line_range: tuple[int, int] | None = None,
) -> RobotMotion:
    """CSV columns: root XYZ, root quaternion XYZW, named joint positions."""
    start, stop = line_range if line_range is not None else (1, None)
    if start < 1 or (stop is not None and stop <= start):
        raise ValueError("CSV line range must contain at least two rows.")
    array = np.loadtxt(
        path,
        delimiter=",",
        ndmin=2,
        skiprows=start - 1,
        max_rows=None if stop is None else stop - start + 1,
    )
    if array.shape[1] != 7 + len(joint_names) or len(array) < 2:
        raise ValueError("CSV width must be 7 + the declared joint count.")
    if len(set(joint_names)) != len(joint_names) or set(joint_names) != set(
        robot.joint_names
    ):
        raise ValueError("CSV needs an explicit, complete robot joint ordering.")
    if not np.isfinite(array).all() or not np.isfinite(fps) or fps <= 0:
        raise ValueError("CSV values and FPS must be finite, with positive FPS.")
    count = len(array)
    return RobotMotion(
        timestamps_s=np.arange(count) / fps,
        joint_names=joint_names,
        joint_positions=array[:, 7:],
        joint_velocities=np.zeros((count, len(joint_names))),
        root_positions=array[:, :3],
        root_orientations=array[:, [6, 3, 4, 5]],
        root_linear_velocities=np.zeros((count, 3)),
        root_angular_velocities=np.zeros((count, 3)),
        contact_body_names=(),
        contacts=np.zeros((count, 0), dtype=bool),
        metadata={"source_format": "robot_csv_xyzw", "robot": robot.name},
    )


def load_mjlab_reference(path: Path, robot: RobotDescription) -> RobotMotion:
    with np.load(path, allow_pickle=False) as data:
        names = tuple(data["joint_names"].tolist())
        if names != robot.joint_names:
            raise ValueError("Reference joint ordering does not match the robot.")
        metadata = json.loads(data["metadata"].item())
        if metadata.get("robot_model_sha256") != robot.fingerprint():
            raise ValueError("Reference was exported for a different robot model.")
        root = data["body_names"].tolist().index(robot.root_body_name)
        positions = data["joint_pos"]
        count = len(positions)
        fps = float(data["fps"].item())
        if count < 2 or not np.isfinite(fps) or fps <= 0:
            raise ValueError("Reference needs at least two frames at a positive FPS.")
        contact_names = (
            tuple(data["contact_body_names"].tolist())
            if "contact_body_names" in data
            else ()
        )
        return RobotMotion(
            timestamps_s=np.arange(count, dtype=float) / fps,
            joint_names=names,
            joint_positions=positions,
            joint_velocities=data["joint_vel"],
            root_positions=data["body_pos_w"][:, root],
            root_orientations=data["body_quat_w"][:, root],
            root_linear_velocities=data["body_lin_vel_w"][:, root],
            root_angular_velocities=data["body_ang_vel_w"][:, root],
            contact_body_names=contact_names,
            contacts=(
                data["contacts"] if contact_names else np.zeros((count, 0), dtype=bool)
            ),
            metadata=metadata,
        )


def load_mujoco_qpos(
    path: Path, source_model: mujoco.MjModel, robot: RobotDescription
) -> RobotMotion:
    with np.load(path, allow_pickle=False) as data:
        poses = np.asarray(data["qpos"], dtype=float)
        fps = float(data["fps"].item())
    if (
        poses.ndim != 2
        or poses.shape != (len(poses), source_model.nq)
        or len(poses) < 2
    ):
        raise ValueError(
            "qpos must contain at least two frames matching the source MJCF."
        )
    if not np.isfinite(poses).all() or not np.isfinite(fps) or fps <= 0:
        raise ValueError("qpos and FPS must be finite, with positive FPS.")

    free = np.flatnonzero(source_model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    if free.size != 1 or source_model.jnt_qposadr[free[0]] != 0:
        raise ValueError("The source MJCF needs one leading free joint.")
    source_root = source_model.body(int(source_model.jnt_bodyid[free[0]])).name
    hinges = np.flatnonzero(source_model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
    names = {source_model.joint(int(joint)).name for joint in hinges}
    if source_root != robot.root_body_name or names != set(robot.joint_names):
        raise ValueError("The source root and joint names must match the target robot.")
    if source_model.nq != 7 + len(names):
        raise ValueError("Unexpected coordinates beyond the floating base and hinges.")

    addresses = [source_model.joint(name).qposadr[0] for name in robot.joint_names]
    count = len(poses)
    return RobotMotion(
        timestamps_s=np.arange(count, dtype=float) / fps,
        joint_names=robot.joint_names,
        joint_positions=poses[:, addresses],
        joint_velocities=np.zeros((count, len(addresses))),
        root_positions=poses[:, :3],
        root_orientations=poses[:, 3:7],
        root_linear_velocities=np.zeros((count, 3)),
        root_angular_velocities=np.zeros((count, 3)),
        contact_body_names=(),
        contacts=np.zeros((count, 0), dtype=bool),
        metadata={"robot": robot.name, "source_format": "mujoco_qpos_wxyz"},
    )
