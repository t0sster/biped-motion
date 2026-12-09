# Copyright (c) 2025, The MjLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""Adapted from mjlab 1.6.0 tasks/tracking/config/g1/env_cfgs.py."""

from copy import deepcopy
from dataclasses import fields

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg

from biped_motion.robots.g1 import (
    G1_ANCHOR_BODY,
    G1_END_EFFECTOR_BODIES,
    G1_FOOT_GEOMS,
    G1_ROOT_BODY,
    G1_TRACKING_BODIES,
    make_g1_action_scale,
    make_g1_robot_cfg,
)

from .mdp import G1MotionCommandCfg


def make_g1_tracking_env_cfg(
    *, play: bool = False, has_state_estimation: bool = True
) -> ManagerBasedRlEnvCfg:

    cfg = deepcopy(make_tracking_env_cfg())
    cfg.sim.nconmax = 128
    cfg.sim.njmax = 640
    cfg.scene.entities = {"robot": make_g1_robot_cfg()}
    cfg.scene.sensors = (
        ContactSensorCfg(
            name="self_collision",
            primary=ContactMatch(mode="subtree", pattern=G1_ROOT_BODY, entity="robot"),
            secondary=ContactMatch(
                mode="subtree", pattern=G1_ROOT_BODY, entity="robot"
            ),
            fields=("found", "force"),
            reduce="none",
            num_slots=1,
            history_length=cfg.decimation,
        ),
    )

    action_cfg = cfg.actions["joint_pos"]
    assert isinstance(action_cfg, JointPositionActionCfg)
    action_cfg.scale = make_g1_action_scale()

    motion_cfg = cfg.commands["motion"]
    assert isinstance(motion_cfg, MotionCommandCfg)
    motion_cfg = G1MotionCommandCfg(
        **{
            field.name: getattr(motion_cfg, field.name)
            for field in fields(MotionCommandCfg)
        }
    )
    cfg.commands["motion"] = motion_cfg
    motion_cfg.anchor_body_name = G1_ANCHOR_BODY
    motion_cfg.body_names = G1_TRACKING_BODIES

    cfg.events["foot_friction"].params["asset_cfg"].geom_names = G1_FOOT_GEOMS
    cfg.events["base_com"].params["asset_cfg"].body_names = (G1_ANCHOR_BODY,)
    cfg.terminations["ee_body_pos"].params["body_names"] = G1_END_EFFECTOR_BODIES
    cfg.viewer.body_name = G1_ANCHOR_BODY

    if not has_state_estimation:
        cfg.observations["actor"] = ObservationGroupCfg(
            terms={
                name: term
                for name, term in cfg.observations["actor"].terms.items()
                if name not in {"motion_anchor_pos_b", "base_lin_vel"}
            },
            concatenate_terms=True,
            enable_corruption=True,
        )

    if play:
        cfg.episode_length_s = int(1e9)
        cfg.observations["actor"].enable_corruption = False
        cfg.events.pop("push_robot", None)
        motion_cfg.pose_range = {}
        motion_cfg.velocity_range = {}
        motion_cfg.sampling_mode = "start"

    return cfg
