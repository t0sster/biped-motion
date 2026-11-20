from copy import deepcopy

from mjlab.envs.mdp import base_ang_vel, base_lin_vel
from mjlab.managers import MetricsTermCfg, TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg

from biped_motion.robots.tinker import TinkerHeadRobotCfg
from biped_motion.tasks.multi_tracking.mdp.commands import MultiMotionCommandCfg
from biped_motion.tasks.multi_tracking.mdp.metrics import record_tracking_metrics
from biped_motion.tasks.multi_tracking.mdp.terminations import (
    episode_time_limit,
    motion_finished,
)


def make_tinker_tracking_env_cfg(*, play=False, robot=None):
    robot = TinkerHeadRobotCfg() if robot is None else robot
    cfg = deepcopy(make_tracking_env_cfg())
    cfg.scene.entities = {"robot": robot.make_entity_cfg()}
    cfg.scene.sensors = (
        ContactSensorCfg(
            name="self_collision",
            primary=ContactMatch(
                mode="subtree", pattern=robot.base_body_name, entity="robot"
            ),
            secondary=ContactMatch(
                mode="subtree", pattern=robot.base_body_name, entity="robot"
            ),
            fields=("found", "force"),
            reduce="none",
            num_slots=1,
            history_length=robot.decimation,
        ),
    )
    cfg.sim = robot.make_sim_cfg()
    cfg.decimation = robot.decimation
    cfg.actions["joint_pos"] = robot.make_action_cfg("robot")
    for group in ("actor", "critic"):
        for name, function in (
            ("base_lin_vel", base_lin_vel),
            ("base_ang_vel", base_ang_vel),
        ):
            term = cfg.observations[group].terms[name]
            term.func = function
            term.params = {}
    bodies = (
        robot.base_body_name,
        "link_l_hip_roll",
        "link_l_hip_yaw",
        "link_l_knee_pitch",
        "link_l_ankle_pitch",
        "link_r_hip_roll",
        "link_r_hip_yaw",
        "link_r_knee_pitch",
        "link_r_ankle_pitch",
        "head",
    )
    motion = MultiMotionCommandCfg(
        entity_name="robot",
        resampling_time_range=(1e9, 1e9),
        motion_file="",
        anchor_body_name=robot.base_body_name,
        body_names=bodies,
        sampling_mode="start" if play else "uniform",
        pose_range={"x": (-0.01, 0.01), "y": (-0.01, 0.01), "yaw": (-0.1, 0.1)},
        velocity_range={},
        joint_position_range=(-0.03, 0.03),
    )
    cfg.commands["motion"] = motion
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = "collision_.*foot.*"
    cfg.events["base_com"].params["asset_cfg"].body_names = (robot.base_body_name,)
    cfg.events.pop("push_robot", None)
    cfg.events.update(robot.make_calibration_events("robot"))
    cfg.terminations["anchor_pos"].params["threshold"] = 0.08
    cfg.terminations["ee_body_pos"].params.update(
        body_names=robot.foot_body_names, threshold=0.08
    )
    cfg.terminations["time_out"] = TerminationTermCfg(
        func=episode_time_limit, time_out=True, params={"command_name": "motion"}
    )
    cfg.terminations["motion_end"] = TerminationTermCfg(
        func=motion_finished, time_out=False, params={"command_name": "motion"}
    )
    for name in ("motion_global_root_pos", "motion_body_pos"):
        cfg.rewards[name].params["std"] = 0.06
    cfg.metrics["tracking_body_pos"] = MetricsTermCfg(
        func=record_tracking_metrics, params={"command_name": "motion"}
    )
    cfg.viewer.body_name = robot.base_body_name
    if play:
        cfg.episode_length_s = int(1e9)
        cfg.observations["actor"].enable_corruption = False
        motion.pose_range = {}
        motion.joint_position_range = (0.0, 0.0)
    return cfg


def make_tinker_tracking_ppo_cfg():
    from .rl_cfg import make_tracking_ppo_cfg

    cfg = make_tracking_ppo_cfg()
    cfg.experiment_name = "tracking_tinker_v4_head"
    cfg.wandb_project = "biped-motion"
    return cfg
