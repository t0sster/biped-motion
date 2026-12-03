# Copyright (c) 2025, The MjLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""G1 tracking bindings adapted from mjlab 1.6.0; see THIRD_PARTY_NOTICES.md."""

import re
from copy import deepcopy

from mjlab.asset_zoo.robots import G1_ACTION_SCALE, get_g1_robot_cfg
from mjlab.entity import EntityCfg

G1_ROOT_BODY = "pelvis"
G1_ANCHOR_BODY = "torso_link"
G1_FOOT_GEOMS = r"^(left|right)_foot[1-7]_collision$"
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
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)
G1_END_EFFECTOR_BODIES = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
)


def make_g1_robot_cfg() -> EntityCfg:
    return deepcopy(get_g1_robot_cfg())


def make_g1_action_scale() -> dict[str, float]:
    return dict(G1_ACTION_SCALE)


G1_23_FIXED = (
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)


def make_g1_23_spec():
    from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_spec

    spec = get_spec()
    for name in G1_23_FIXED:
        spec.delete(spec.joint(name))
    return spec


def make_g1_23_robot_cfg() -> EntityCfg:
    cfg = make_g1_robot_cfg()
    cfg.spec_fn = make_g1_23_spec
    cfg.articulation.actuators = tuple(
        a
        for a in cfg.articulation.actuators
        if not all(
            any(re.fullmatch(pattern, joint) for joint in G1_23_FIXED)
            for pattern in a.target_names_expr
        )
    )
    return cfg
