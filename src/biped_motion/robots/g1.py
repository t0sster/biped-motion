# Copyright (c) 2025, The MjLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""G1 tracking bindings adapted from mjlab 1.6.0; see THIRD_PARTY_NOTICES.md."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco

if TYPE_CHECKING:
    from mjlab.entity import EntityCfg

G1_ROOT_BODY = "pelvis"
G1_ANCHOR_BODY = "torso_link"
G1_FOOT_GEOMS = r"^(left|right)_ankle_roll(_sphere_[1-5])?_link$"
G1_HAND_BODIES = ("left_sphere_hand_link", "right_sphere_hand_link")
G1_TRACKING_BODIES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    G1_HAND_BODIES[0],
    "right_shoulder_roll_link",
    "right_elbow_link",
    G1_HAND_BODIES[1],
)
G1_END_EFFECTOR_BODIES = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    G1_HAND_BODIES[0],
    G1_HAND_BODIES[1],
)


def make_g1_robot_cfg() -> EntityCfg:
    from mjlab.asset_zoo.robots import get_g1_robot_cfg

    cfg = deepcopy(get_g1_robot_cfg())
    cfg.spec_fn = make_g1_spec
    cfg.collisions = ()
    return cfg


def make_g1_action_scale() -> dict[str, float]:
    from mjlab.asset_zoo.robots import G1_ACTION_SCALE

    return dict(G1_ACTION_SCALE)


HOLOSOMA_G1_DIR = Path(
    "data/tools/holosoma/src/holosoma_retargeting/holosoma_retargeting/models/g1"
)
G1_SPHEREHAND_FILE = "g1_29dof_spherehand.xml"


def g1_model_path() -> Path:
    relative_path = HOLOSOMA_G1_DIR / G1_SPHEREHAND_FILE
    project_path = Path(__file__).resolve().parents[3] / relative_path
    return project_path if project_path.is_file() else relative_path.resolve()


def make_g1_spec() -> mujoco.MjSpec:
    path = g1_model_path()
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; set up the pinned Holosoma checkout.")
    spec = mujoco.MjSpec.from_file(str(path))
    # mjlab supplies the terrain, joint controllers and initial keyframe.
    spec.delete(spec.geom("ground"))
    for element in (*spec.actuators, *spec.keys):
        spec.delete(element)
    spec.sensor("angular-velocity").name = "imu_ang_vel"
    spec.add_sensor(
        name="imu_lin_vel",
        type=mujoco.mjtSensor.mjSENS_VELOCIMETER,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname="imu_in_pelvis",
    )
    for index, geom in enumerate(spec.geoms):
        if not geom.name and (geom.contype or geom.conaffinity):
            geom.name = f"collision_{index}"
    return spec
