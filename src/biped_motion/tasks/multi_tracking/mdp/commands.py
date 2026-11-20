from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import torch
from mjlab.tasks.tracking.mdp import MotionCommand, MotionCommandCfg

from biped_motion.motion.library import MotionLibrary, resolve_motion_sources

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class MultiMotionCommandCfg(MotionCommandCfg):
    sampling_mode: Literal["uniform", "start"] = "uniform"
    motion_root: str = "."
    dataset_split: str = "train"
    motion_ids: tuple[str, ...] = ()

    def build(self, env: "ManagerBasedRlEnv") -> "MultiMotionCommand":
        return MultiMotionCommand(self, env)


class MultiMotionCommand(MotionCommand):
    cfg: MultiMotionCommandCfg
    ERROR_METRICS = ("error_body_pos", "error_anchor_pos", "error_anchor_rot")

    def __init__(self, cfg: MultiMotionCommandCfg, env: "ManagerBasedRlEnv") -> None:
        if cfg.sampling_mode not in {"uniform", "start"}:
            raise ValueError(
                "Multi-tracking currently supports uniform or start sampling."
            )
        sources = resolve_motion_sources(
            cfg.motion_file,
            root=cfg.motion_root,
            split=cfg.dataset_split,
            motion_ids=cfg.motion_ids,
        )
        # Bootstrap upstream state/reset machinery with one valid NPZ.
        super().__init__(replace(cfg, motion_file=str(sources[0].path)), env)
        self.cfg = cfg
        for name in ("sampling_entropy", "sampling_top1_prob", "sampling_top1_bin"):
            self.metrics.pop(name)
        self.motion = MotionLibrary(
            sources,
            self.body_indexes,
            joint_names=self.robot.joint_names,
            body_names=self.robot.body_names,
            num_joints=len(self.robot.joint_names),
            num_bodies=len(self.robot.body_names),
            fps=1.0 / env.step_dt,
            device=self.device,
        )
        self.motion_ids = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._episode_steps = torch.zeros_like(self.motion_ids)
        self._error_sums = torch.zeros(
            (self.num_envs, len(self.ERROR_METRICS)), device=self.device
        )
        self._episode_completed = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._episode_failed = torch.zeros_like(self._episode_completed)

    @property
    def global_frames(self) -> torch.Tensor:
        return self.motion.starts[self.motion_ids] + self.time_steps

    @property
    def motion_finished(self) -> torch.Tensor:
        return self.time_steps >= self.motion.lengths[self.motion_ids] - 1

    @property
    def joint_pos(self) -> torch.Tensor:
        return self.motion.joint_pos[self.global_frames]

    @property
    def joint_vel(self) -> torch.Tensor:
        return self.motion.joint_vel[self.global_frames]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return (
            self.motion.body_pos_w[self.global_frames]
            + self._env.scene.env_origins[:, None, :]
        )

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self.motion.body_quat_w[self.global_frames]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self.motion.body_lin_vel_w[self.global_frames]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self.motion.body_ang_vel_w[self.global_frames]

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        return self.body_pos_w[:, self.motion_anchor_body_index]

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        return self.body_quat_w[:, self.motion_anchor_body_index]

    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        return self.body_lin_vel_w[:, self.motion_anchor_body_index]

    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        return self.body_ang_vel_w[:, self.motion_anchor_body_index]

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        self.motion_ids[env_ids] = torch.randint(
            len(self.motion.sources), (len(env_ids),), device=self.device
        )
        super()._resample_command(env_ids)

    def _uniform_sampling(self, env_ids: torch.Tensor) -> None:
        lengths = self.motion.lengths[self.motion_ids[env_ids]]
        self.time_steps[env_ids] = (
            torch.rand(len(env_ids), device=self.device) * (lengths - 1)
        ).long()

    def compute(self, dt, env_ids: torch.Tensor | None = None) -> None:
        # Switching clips writes robot state and is allowed only at an env reset.
        self._update_metrics()
        self._update_command(env_ids)

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        selected = slice(None) if env_ids is None else env_ids
        self.time_steps[selected] = torch.minimum(
            self.time_steps[selected] + 1,
            self.motion.lengths[self.motion_ids[selected]] - 1,
        )
        self.update_relative_body_poses()

    def record_step_metrics(self) -> torch.Tensor:
        self._update_metrics()
        self._error_sums += torch.stack(
            [self.metrics[name] for name in self.ERROR_METRICS], dim=-1
        )
        self._episode_steps += 1
        failures = torch.zeros_like(self._episode_failed)
        manager = self._env.termination_manager
        for name in manager.active_terms:
            if name != "motion_end" and not manager.get_term_cfg(name).time_out:
                failures |= manager.get_term(name)
        self._episode_failed[:] = failures
        self._episode_completed[:] = self.motion_finished & ~failures
        return self.metrics["error_body_pos"]

    def reset(self, env_ids: torch.Tensor) -> dict[str, float | torch.Tensor]:
        extras: dict[str, float | torch.Tensor] = {}
        # RSL-RL aggregates per-episode vectors; transfer diagnostics in one batch.
        episodes = torch.cat(
            (
                self.motion_ids[env_ids, None].float(),
                self._episode_steps[env_ids, None].float(),
                self._episode_completed[env_ids, None].float(),
                self._episode_failed[env_ids, None].float(),
                self._error_sums[env_ids],
            ),
            dim=-1,
        ).cpu()
        for motion_id, name in enumerate(self.motion.names):
            rows = episodes[(episodes[:, 0] == motion_id) & (episodes[:, 1] > 0)]
            if rows.shape[0] == 0:
                continue
            prefix = f"clips/{name}"
            extras[f"{prefix}/end_reached"] = rows[:, 2]
            extras[f"{prefix}/tracking_failure"] = rows[:, 3]
            extras[f"{prefix}/duration_s"] = rows[:, 1] * self._env.step_dt
            means = rows[:, 4:] / rows[:, 1, None]
            for index, metric in enumerate(self.ERROR_METRICS):
                extras[f"{prefix}/{metric}"] = means[:, index]
        self._episode_steps[env_ids] = 0
        self._error_sums[env_ids] = 0
        self._episode_completed[env_ids] = False
        self._episode_failed[env_ids] = False
        extras.update(super().reset(env_ids))
        return extras

    def create_gui(self, *args, **kwargs) -> None:
        # The upstream scrubber assumes one continuous sequence.
        if len(self.motion.sources) == 1:
            super().create_gui(*args, **kwargs)

    def reset_to_frame(self, env_ids: torch.Tensor, frame: int) -> None:
        if frame < 0 or torch.any(
            frame >= self.motion.lengths[self.motion_ids[env_ids]]
        ):
            raise ValueError("Frame is outside the selected clip.")
        super().reset_to_frame(env_ids, frame)
