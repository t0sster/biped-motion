from dataclasses import dataclass

import numpy as np
import torch
from mjlab.utils.buffers import DelayBuffer
from mjlab.utils.lab_api.math import (
    euler_xyz_from_quat,
    quat_apply_inverse,
    wrap_to_pi,
    yaw_quat,
)

from biped_motion.tasks.multi_tracking.mdp.commands import (
    MultiMotionCommand,
    MultiMotionCommandCfg,
)


def upcoming_contacts(flags, positions, horizon):
    frames = len(flags)
    onset = flags & ~np.vstack((np.zeros_like(flags[:1]), flags[:-1]))
    time = np.arange(frames)[:, None]
    index = np.minimum.accumulate(np.where(onset, time, frames)[::-1], axis=0)[::-1]
    valid = (index < frames) & (index - time <= horizon)
    points = positions[index.clip(max=frames - 1), np.arange(flags.shape[1])]
    return np.where(valid[..., None], points, 0), valid


def local_points(points, origin, orientation):
    rotation = yaw_quat(orientation)[:, None, :].expand(-1, points.shape[1], -1)
    return quat_apply_inverse(rotation, points - origin[:, None, :])


@dataclass(kw_only=True)
class ContactCommandCfg(MultiMotionCommandCfg):
    contact_bodies: tuple[str, ...]
    noisy_odometry: bool = True
    min_reference_distance_m: float = 0.25
    motion_speed_threshold_mps: float = 0.1
    motion_speed_window_s: float = 0.25

    def build(self, env):
        return ContactCommand(self, env)


class ContactCommand(MultiMotionCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        # Framework episode length metadata follows the longest loaded reference.
        env.cfg.episode_length_s = (
            int(self.motion.lengths.max().item()) - 1
        ) * env.step_dt
        flags, targets, valid = [], [], []
        for source, length in zip(
            self.motion.sources, self.motion.lengths.tolist(), strict=True
        ):
            with np.load(source.path, allow_pickle=False) as data:
                if (
                    "contacts" not in data
                    or tuple(data["contact_body_names"]) != cfg.contact_bodies
                ):
                    raise ValueError(
                        f"{source.path}: expected labelled G1 contacts in ACP order"
                    )
                active = data["contacts"]
                points = data["contact_positions_w"]
                if (
                    active.dtype != np.bool_
                    or active.shape != (length, 9)
                    or points.shape != (length, 9, 3)
                    or not np.isfinite(points[active]).all()
                ):
                    raise ValueError(
                        f"{source.path}: invalid contact labels or positions"
                    )
                pts, mask = upcoming_contacts(
                    active, points, round(1.5 * self.motion.fps)
                )
                flags.append(active)
                targets.append(pts)
                valid.append(mask)
        self.flags, self.targets, self.valid = (
            torch.as_tensor(np.concatenate(rows), device=self.device)
            for rows in (flags, targets, valid)
        )
        self.phase = torch.full((self.num_envs,), 0.9, device=self.device)
        self.lookahead = torch.zeros_like(self.time_steps)
        self.reference_distance = torch.zeros_like(self.phase)
        self.forward_distance = torch.zeros_like(self.phase)
        self.previous_root_xy = self.robot.data.root_link_pos_w[:, :2].clone()
        self.speed_window_steps = max(
            1, round(cfg.motion_speed_window_s * self.motion.fps)
        )
        self.pose = self.robot.data.root_link_pose_w.clone()
        self.drift = torch.zeros_like(self.pose[:, :3])
        self.odometry = (
            DelayBuffer(3, 5, self.num_envs, self.device)
            if cfg.noisy_odometry
            else None
        )
        self.contact_ids = [cfg.body_names.index(name) for name in cfg.contact_bodies]
        self.force_sensors = [env.scene["support"]]
        if "support_body" in env.scene.sensors:
            self.force_sensors.append(env.scene["support_body"])
        sensor_names = [
            name for sensor in self.force_sensors for name in sensor.primary_names
        ]
        self.force_ids = [sensor_names.index(name) for name in cfg.contact_bodies]

    def measured_contacts(self):
        forces = torch.cat(
            [sensor.data.force_history[..., 2] for sensor in self.force_sensors], dim=1
        )
        return forces[:, self.force_ids].abs().amax(dim=-1) > 1

    def record_step_metrics(self):
        frame = self.global_frames
        start = self.motion.starts[self.motion_ids]
        end = start + self.motion.lengths[self.motion_ids] - 1
        previous = torch.maximum(frame - self.speed_window_steps + 1, start)
        following = torch.minimum(frame + 1, end)
        ref_xy = self.motion.body_pos_w[:, 0, :2]
        reference_delta = ref_xy[following] - ref_xy[frame]
        distance = reference_delta.norm(dim=-1)
        elapsed = (following - previous) / self.motion.fps
        movement = (ref_xy[following] - ref_xy[previous]).norm(dim=-1)
        moving = (elapsed > 0) & (
            movement >= self.cfg.motion_speed_threshold_mps * elapsed
        )
        actual_delta = self.robot.data.root_link_pos_w[:, :2] - self.previous_root_xy
        projection = (actual_delta * reference_delta).sum(dim=-1) / distance.clamp_min(
            1e-8
        )
        self.reference_distance += torch.where(moving, distance, 0)
        self.forward_distance += torch.where(moving, projection, 0)
        return super().record_step_metrics()

    def curriculum_success(self, env_ids):
        length = self.motion.lengths[self.motion_ids[env_ids]] - 1
        success = (self.time_steps[env_ids] / length) >= 0.99
        termination = self._env.termination_manager
        if "torso_ground_contact" in termination.active_terms:
            success &= ~termination.get_term("torso_ground_contact")[env_ids]
        return success

    def reset(self, env_ids):
        completed = env_ids[self._episode_steps[env_ids] > 0]
        reference_distance = self.reference_distance[completed]
        moving = reference_distance >= self.cfg.min_reference_distance_m
        scored = completed[moving]
        promoted = self.curriculum_success(completed).float()
        extras = super().reset(env_ids)
        if completed.numel():
            extras["curriculum/success"] = promoted
            extras["curriculum/next_start_phase"] = self.phase[completed]
            extras["curriculum/reference_distance_m"] = reference_distance
            extras["curriculum/progress_scored"] = moving.float()
        if scored.numel():
            extras["curriculum/progress_ratio"] = (
                self.forward_distance[scored] / self.reference_distance[scored]
            )
        self.reference_distance[env_ids] = 0
        self.forward_distance[env_ids] = 0
        return extras

    def _resample_command(self, env_ids):
        success = self.curriculum_success(env_ids)
        advance = torch.where(success, -0.05, 0.05)
        completed = self._env.episode_length_buf[env_ids] > 0
        self.phase[env_ids] = (self.phase[env_ids] + completed * advance).clamp(0, 0.99)
        if self.odometry is not None:
            self.odometry.reset(env_ids)
            angle = torch.rand_like(advance) * (2 * torch.pi)
            radius = 0.05 * torch.rand_like(advance).sqrt()
            self.drift[env_ids] = torch.stack(
                (
                    radius * angle.cos(),
                    radius * angle.sin(),
                    torch.empty_like(advance).uniform_(-0.05, 0.05),
                ),
                dim=-1,
            )
        super()._resample_command(env_ids)

    def _uniform_sampling(self, env_ids):
        length = self.motion.lengths[self.motion_ids[env_ids]] - 1
        self.time_steps[env_ids] = (self.phase[env_ids] * length).long()

    def compute(self, dt, env_ids=None):
        selected = slice(None) if env_ids is None else env_ids
        length = self.motion.lengths[self.motion_ids[selected]] - 1
        if isinstance(dt, torch.Tensor):
            increment = (dt[selected] > 0).long()
        else:
            increment = int(dt > 0)
        self.time_steps[selected] = torch.minimum(
            self.time_steps[selected] + increment, length
        )
        fps = self.motion.fps
        self.lookahead[selected] = torch.randint(
            round(0.5 * fps), round(1.5 * fps) + 1, length.shape, device=self.device
        )
        pose = self.robot.data.root_link_pose_w
        self.previous_root_xy[selected] = pose[selected, :2]
        if self.odometry is None:
            self.pose[selected] = pose[selected]
        elif env_ids is None or not self.odometry.is_initialized:
            self.odometry.append(pose)
            self.pose[:] = self.odometry.compute()
        else:
            self.odometry.backfill(pose, env_ids)
            self.pose[selected] = self.odometry.peek()[selected]
        self.pose[selected, :3] += self.drift[selected]
        self.update_relative_body_poses()
        self._update_metrics()

    def contact_targets(self, noise):
        frame = self.global_frames
        origin = self.pose[:, :3] - self._env.scene.env_origins
        points = local_points(self.targets[frame], origin, self.pose[:, 3:])
        if noise:
            points = points + torch.empty_like(points).uniform_(-noise, noise)
        return torch.where(self.valid[frame, :, None], points, 0).flatten(1)

    def goal(self):
        ends = (
            self.motion.starts[self.motion_ids]
            + self.motion.lengths[self.motion_ids]
            - 1
        )
        frame = torch.minimum(self.global_frames + self.lookahead, ends)
        base = self.pose[:, :3] - self._env.scene.env_origins
        ref = self.motion.body_pos_w[frame, 0]
        xy = quat_apply_inverse(yaw_quat(self.pose[:, 3:]), ref - base)[:, :2]
        xy = xy / xy.norm(dim=-1, keepdim=True).clamp_min(0.3)
        heading = euler_xyz_from_quat(self.motion.body_quat_w[frame, 0])[2]
        yaw = euler_xyz_from_quat(self.pose[:, 3:])[2]
        return torch.cat((xy, wrap_to_pi(heading - yaw)[:, None]), dim=1)
