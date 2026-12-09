from mjlab.envs import mdp
from mjlab.envs.mdp import dr
from mjlab.managers import (
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.utils.noise import UniformNoiseCfg

from biped_motion.retargeting.contacts import G1_CONTACT_BODIES
from biped_motion.tasks.multi_tracking.env_cfg import make_g1_tracking_env_cfg

from . import mdp as acp
from .commands import ContactCommandCfg


def observations(play):
    proprio = (
        ("ang_vel", mdp.base_ang_vel, 0.05),
        ("gravity", mdp.projected_gravity, 0.0125),
        ("joint_pos", mdp.joint_pos_rel, 0.01),
        ("joint_vel", mdp.joint_vel_rel, 1.5),
        ("actions", mdp.last_action, 0),
    )

    def term(func, noise=0, history=0, **params):
        return ObservationTermCfg(
            func=func,
            params=params,
            history_length=history,
            noise=UniformNoiseCfg(n_min=-noise, n_max=noise) if noise else None,
        )

    actor = {name: term(func, noise, 5) for name, func, noise in proprio}
    actor.update(
        scan=term(acp.plane_heights, 0.1, count=63, odometry=True),
        goal=term(acp.goal, 0.2),
        targets=term(acp.targets, amplitude=0.0 if play else 0.1),
    )
    critic = {name: term(func) for name, func, _ in proprio}
    critic.update(
        scan=term(acp.plane_heights, count=187),
        lin_vel=term(mdp.base_lin_vel),
        reference=term(acp.ref_kinematics),
        bodies=term(acp.ref_positions),
        flags=term(acp.ref_flags),
    )
    return {
        "actor": ObservationGroupCfg(terms=actor, enable_corruption=not play),
        "critic": ObservationGroupCfg(terms=critic, enable_corruption=False),
    }


def make_env_cfg(play=False):
    cfg = make_g1_tracking_env_cfg(play=play)
    robot = cfg.scene.entities["robot"]
    contact_bodies = G1_CONTACT_BODIES
    cfg.actions["joint_pos"].scale = 0.25
    support_groups = (
        ("support", "subtree", contact_bodies[:4]),
        ("support_body", "body", (*contact_bodies[4:], "torso_link")),
    )
    cfg.scene.sensors = tuple(
        ContactSensorCfg(
            name=name,
            primary=ContactMatch(mode=mode, pattern=bodies, entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("force",),
            reduce="netforce",
            num_slots=1,
            history_length=cfg.decimation,
        )
        for name, mode, bodies in support_groups
    )
    cfg.commands["motion"] = ContactCommandCfg(
        noisy_odometry=not play,
        entity_name="robot",
        anchor_body_name="pelvis",
        body_names=("pelvis", *contact_bodies[:-1]),
        contact_bodies=contact_bodies,
        motion_file="experiments/acp_stage1/lafan_locomotion.toml",
        resampling_time_range=(1e9, 1e9),
        sampling_mode="start" if play else "uniform",
        dataset_split="eval" if play else "train",
        pose_range={} if play else {"z": (0, 0.05)},
        joint_position_range=(0, 0) if play else (-0.2, 0.2),
        velocity_range={},
    )
    cfg.terminations = {
        "motion_end": cfg.terminations["motion_end"],
        "torso_ground_contact": TerminationTermCfg(func=acp.TorsoGroundContact),
    }
    cfg.observations = observations(play)
    cfg.events.pop("push_robot", None)
    if play:
        cfg.events.clear()
    else:
        for actuator in robot.articulation.actuators:
            actuator.delay_max_lag = 4

        def startup(func, **params):
            return EventTermCfg(mode="startup", func=func, params=params)

        cfg.events.pop("encoder_bias")
        cfg.events.update(
            torso_mass=startup(
                dr.body_mass,
                asset_cfg=SceneEntityCfg("robot", body_names="torso_link"),
                ranges=(-2, 4),
                operation="add",
            ),
            leg_mass=startup(
                dr.body_mass,
                asset_cfg=SceneEntityCfg(
                    "robot", body_names=".*_(hip|knee|ankle).*_link"
                ),
                ranges=(0.85, 1.15),
            ),
            armature=startup(dr.joint_armature, ranges=(0.9, 1.1), operation="scale"),
            gains=startup(dr.pd_gains, kp_range=(0.9, 1.1), kd_range=(0.9, 1.1)),
            zero_ankle=startup(
                dr.joint_default_pos,
                asset_cfg=SceneEntityCfg("robot", joint_names=".*_ankle_.*"),
                ranges=(-0.03, 0.03),
            ),
            zero_other=startup(
                dr.joint_default_pos,
                asset_cfg=SceneEntityCfg("robot", joint_names="(?!.*_ankle_).*"),
                ranges=(-0.01, 0.01),
            ),
        )
    cfg.rewards = {
        name: RewardTermCfg(func=func, weight=weight)
        for name, func, weight in (
            ("track_base_pos", acp.base_pose, 3),
            ("track_base_vel", acp.base_velocity, 1),
            ("track_joint_pos", acp.joint_pose, 2.5),
            ("track_joint_vel", acp.joint_velocity, 0.5),
            ("track_contact_label", acp.contact_labels, 5),
            ("action_rate", mdp.action_rate_l2, -0.1),
            ("action_rate_2nd", mdp.action_acc_l2, -0.05),
            ("joint_torque", mdp.joint_torques_l2, -1e-5),
            ("torque_limits", acp.torque_limits, -1e-3),
            ("dof_pos_limits", acp.position_limits, -10),
            ("dof_vel_limits", acp.VelocityLimits, -1),
            ("contact_acc", acp.ContactAcceleration, -0.01),
        )
    }
    for frame, weight in (("base", 2), ("global", 1)):
        cfg.rewards[f"track_contact_pos_{frame}"] = RewardTermCfg(
            func=acp.contact_positions, weight=weight, params={"local": frame == "base"}
        )
    return cfg
