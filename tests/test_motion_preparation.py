from dataclasses import replace

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from biped_motion.motion.io import load_robot_motion, save_robot_motion
from biped_motion.motion.mjlab import export_mjlab_motion
from biped_motion.motion.models import RobotMotion
from biped_motion.robots.description import describe_robot
from biped_motion.robots.tinker import HEAD_JOINT_NAMES, TinkerHeadRobotCfg


@pytest.fixture(scope="module")
def robot():
    return describe_robot("tinker_v4_head")


def make_motion(robot):
    names = tuple(reversed(robot.joint_names))
    positions = np.array(
        [robot.nominal_qpos[robot.model.joint(n).qposadr[0]] for n in names]
    )
    positions[names.index("joint_neck_yaw")] = 0.2
    times = np.arange(13) / 120
    roots = np.tile(robot.nominal_qpos[:3], (len(times), 1))
    roots[:, 0] += times * 0.3
    quats = Rotation.from_euler("z", (times * 0.5)[:, None]).as_quat(scalar_first=True)
    return RobotMotion(
        timestamps_s=times,
        joint_names=names,
        joint_positions=np.tile(positions, (len(times), 1)),
        joint_velocities=np.zeros((len(times), len(names))),
        root_positions=roots,
        root_orientations=quats,
        root_linear_velocities=np.zeros((len(times), 3)),
        root_angular_velocities=np.zeros((len(times), 3)),
        contact_body_names=robot.contact_body_names,
        contacts=np.ones((len(times), 2), dtype=bool),
        metadata={"robot_model_sha256": robot.fingerprint()},
    )


def test_fk_export_resamples_and_resolves_named_joint_order(robot, tmp_path):
    motion = make_motion(robot)
    source, exported = tmp_path / "robot.npz", tmp_path / "tracking.npz"
    save_robot_motion(source, motion)
    export_mjlab_motion(load_robot_motion(source), robot, exported, fps=50)
    with np.load(exported, allow_pickle=False) as data:
        assert data["joint_pos"].shape == (6, 13)
        assert tuple(data["joint_names"]) == robot.joint_names
        assert data["joint_pos"][
            0, robot.joint_names.index("joint_neck_yaw")
        ] == pytest.approx(0.2)
        base = robot.body_names.index(robot.root_body_name)
        assert data["body_lin_vel_w"][:, base] == pytest.approx(
            np.tile((0.3, 0, 0), (6, 1)), abs=1e-5
        )
        assert data["body_ang_vel_w"][:, base] == pytest.approx(
            np.tile((0, 0, 0.5), (6, 1)), abs=1e-5
        )
        head = robot.body_names.index("head")
        r = data["body_pos_w"][:, head] - data["body_pos_w"][:, base]
        expected = np.array((0.3, 0, 0)) + np.cross(np.tile((0, 0, 0.5), (6, 1)), r)
        assert data["body_lin_vel_w"][:, head] == pytest.approx(expected, abs=1e-5)


def test_export_rejects_references_from_another_model(robot, tmp_path):
    motion = make_motion(robot)
    motion.metadata["robot_model_sha256"] = "old-model"
    with pytest.raises(ValueError, match="model changed"):
        export_mjlab_motion(motion, robot, tmp_path / "wrong.npz")


def test_export_rejects_missing_joints(robot, tmp_path):
    motion = replace(make_motion(robot), joint_names=("unknown",))
    with pytest.raises(ValueError, match="joint names"):
        export_mjlab_motion(motion, robot, tmp_path / "wrong.npz")


def test_head_servos_are_independent_and_all_joints_are_actuated():
    from mjlab.entity import Entity

    first, second = TinkerHeadRobotCfg(), TinkerHeadRobotCfg()
    first.head_servos[HEAD_JOINT_NAMES[0]].effort_limit = 1.25
    model = Entity(first.make_entity_cfg()).spec.compile()
    assert model.nu == 13
    actuator = model.actuator("motor_neck_yaw")
    assert actuator.forcerange == pytest.approx((-1.25, 1.25))
    assert second.head_servos[HEAD_JOINT_NAMES[0]].effort_limit == 2.0
    for name in HEAD_JOINT_NAMES:
        assert model.joint(name).type[0] == mujoco.mjtJoint.mjJNT_HINGE


def test_viewer_matches_human_frames_by_timestamp(robot):
    from biped_motion.motion.models import HumanMotion
    from biped_motion.retargeting.viewer import make_viewer_frames

    motion = make_motion(robot)
    human = HumanMotion(
        timestamps_s=np.array((0.0, 0.05, 0.1)),
        joint_names=("pelvis",),
        joint_positions=np.array(
            [[[0.0, 0.0, 1.0]], [[0.1, 0.0, 1.0]], [[0.2, 0.0, 1.0]]]
        ),
    )
    original = human.joint_positions.copy()
    frames = make_viewer_frames(motion, human)
    assert len(frames) == len(motion)
    assert frames[0].human.timestamp_s == 0
    assert frames[-1].human.timestamp_s == 0.1
    assert all(
        abs(frame.robot.timestamp_s - frame.human.timestamp_s) <= 0.025 + 1e-8
        for frame in frames
    )
    np.testing.assert_array_equal(human.joint_positions, original)
    with pytest.raises(ValueError, match="cover the robot timestamps"):
        make_viewer_frames(motion, replace(human, timestamps_s=human.timestamps_s + 1))


def test_named_preparation_rejects_mixed_versions(tmp_path):
    import importlib.util
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts/prepare_references.py"
    spec = importlib.util.spec_from_file_location("prepare_references", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    metadata = {"robot": "tinker_v4_head", "model_sha256": "original", "output_fps": 50}
    destination = tmp_path / "baseline_v1"
    module.check_preparation(destination, metadata)
    destination.mkdir()
    (destination / "preparation.json").write_text(json.dumps(metadata))
    (destination / "existing.npz").write_bytes(b"preserved")
    module.check_preparation(destination, metadata)
    with pytest.raises(ValueError, match="Choose another --name"):
        module.check_preparation(destination, {**metadata, "model_sha256": "new"})
    assert (destination / "existing.npz").read_bytes() == b"preserved"
