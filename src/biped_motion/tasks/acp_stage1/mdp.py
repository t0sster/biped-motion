import torch
from mjlab.envs import mdp
from mjlab.utils.lab_api.math import (
    quat_apply_inverse,
    quat_error_magnitude,
    wrap_to_pi,
)

from .commands import local_points


def goal(env):
    return env.command_manager.get_term("motion").goal()


def targets(env, amplitude):
    return env.command_manager.get_term("motion").contact_targets(amplitude)


def plane_heights(env, count, odometry=False):
    base_z = (
        env.command_manager.get_term("motion").pose[:, 2]
        if odometry
        else env.scene["robot"].data.root_link_pos_w[:, 2]
    )
    return (env.scene.env_origins[:, 2] - base_z)[:, None].expand(-1, count)


def ref_kinematics(env):
    c = env.command_manager.get_term("motion")
    q = c.anchor_quat_w
    return torch.cat(
        (
            quat_apply_inverse(q, c.anchor_lin_vel_w),
            quat_apply_inverse(q, c.anchor_ang_vel_w),
            c.joint_pos,
            c.joint_vel,
        ),
        dim=-1,
    )


def ref_positions(env):
    c = env.command_manager.get_term("motion")
    return local_points(
        c.body_pos_w[:, c.contact_ids], c.anchor_pos_w, c.anchor_quat_w
    ).flatten(1)


def ref_flags(env):
    c = env.command_manager.get_term("motion")
    return c.flags[c.global_frames].float()


def moving(c):
    return c.anchor_lin_vel_w.norm(dim=-1) > 0.1


def base_pose(env):
    c = env.command_manager.get_term("motion")
    displacement = (c.anchor_pos_w - c.robot_anchor_pos_w).square().sum(-1)
    angle = quat_error_magnitude(c.anchor_quat_w, c.robot_anchor_quat_w)
    return torch.exp(-4 * moving(c) * displacement - angle.square())


def base_velocity(env):
    c = env.command_manager.get_term("motion")
    linear = (c.anchor_lin_vel_w - c.robot_anchor_lin_vel_w).square().sum(-1)
    angular = (c.anchor_ang_vel_w - c.robot_anchor_ang_vel_w).square().sum(-1)
    return torch.exp(-linear - angular / 9)


def joint_pose(env):
    c = env.command_manager.get_term("motion")
    return torch.exp(
        -wrap_to_pi(c.joint_pos - c.robot.data.joint_pos).square().sum(-1) / 4
    )


def joint_velocity(env):
    c = env.command_manager.get_term("motion")
    return torch.exp(-(c.joint_vel - c.robot.data.joint_vel).square().sum(-1) / 100)


class TorsoGroundContact:
    def __init__(self, cfg, env):
        self.sensor = env.scene["support_body"]
        self.torso = self.sensor.primary_names.index("torso_link")

    def __call__(self, env):
        force_z = self.sensor.data.force_history[:, self.torso, :, 2]
        return force_z.abs().amax(dim=-1) > 1


def contact_labels(env):
    c = env.command_manager.get_term("motion")
    return (c.measured_contacts() * (2 * ref_flags(env) - 1)).mean(-1)


def contact_positions(env, local):
    c = env.command_manager.get_term("motion")
    actual = c.robot_body_pos_w[:, c.contact_ids]
    reference = c.body_pos_w[:, c.contact_ids]
    if local:
        actual = local_points(actual, c.robot_anchor_pos_w, c.robot_anchor_quat_w)
        reference = local_points(reference, c.anchor_pos_w, c.anchor_quat_w)
    error = (actual - reference).square().sum(dim=(1, 2))
    return torch.exp(-error if local else -moving(c).float() * error)


def position_limits(env):
    return mdp.joint_pos_limits(env).clamp_max(30)


class VelocityLimits:
    def __init__(self, cfg, env):
        limits = {
            "knee_joint": 20,
            "hip_pitch_joint": 32,
            "hip_roll_joint": 32,
            "hip_yaw_joint": 32,
            "waist_yaw_joint": 32,
            "wrist_pitch_joint": 22,
            "wrist_yaw_joint": 22,
        }
        limits = [
            limits.get(name.removeprefix("left_").removeprefix("right_"), 37)
            for name in env.scene["robot"].joint_names
        ]
        self.soft = torch.tensor(limits, device=env.device) * 0.9

    def __call__(self, env):
        return (env.scene["robot"].data.joint_vel.abs() - self.soft).clamp(0, 1).sum(-1)


def torque_limits(env):
    data, model = env.sim.data, env.sim.model
    raw = (
        model.actuator_gainprm[..., 0] * data.ctrl
        + model.actuator_biasprm[..., 0]
        + model.actuator_biasprm[..., 1] * data.actuator_length
        + model.actuator_biasprm[..., 2] * data.actuator_velocity
    )
    return (raw - data.actuator_force).abs().sum(-1)


class ContactAcceleration:
    def __init__(self, cfg, env):
        c = env.command_manager.get_term("motion")
        self.ids = c.body_indexes[c.contact_ids]
        self.previous = torch.zeros(env.num_envs, 9, 3, device=env.device)
        self.ready = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids):
        self.ready[env_ids] = False

    def __call__(self, env):
        velocity = env.scene["robot"].data.body_link_lin_vel_w[:, self.ids]
        acc = ((velocity - self.previous) / env.step_dt).norm(dim=-1).sum(-1)
        cost = torch.where(self.ready, acc.clamp_max(1e4), 0)
        self.ready.fill_(True)
        self.previous.copy_(velocity)
        return cost
