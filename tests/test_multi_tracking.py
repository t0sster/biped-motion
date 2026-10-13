from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from mjlab.tasks.registry import load_env_cfg, load_runner_cls

from adaptive_shadow.motion.library import (
    MotionLibrary,
    MotionSource,
    resolve_motion_sources,
)
from adaptive_shadow.tasks.multi_tracking import TRACKING_TASK_ID
from adaptive_shadow.tasks.multi_tracking.mdp.commands import (
    MultiMotionCommand,
    MultiMotionCommandCfg,
)
from adaptive_shadow.tasks.multi_tracking.mdp.terminations import (
    episode_time_limit,
    motion_finished,
)
from adaptive_shadow.tasks.multi_tracking.runner import MultiTrackingOnPolicyRunner
from adaptive_shadow.tasks.tracking.env_cfg import make_g1_tracking_env_cfg


def write_motion(path: Path, frames: int, marker: float, fps: float = 50) -> None:
    positions = np.full((frames, 2, 3), marker, dtype=np.float32)
    positions[:, :, 0] += np.arange(frames)[:, None]
    quaternions = np.zeros((frames, 2, 4), dtype=np.float32)
    quaternions[:, :, 0] = 1
    np.savez(
        path,
        fps=[fps],
        joint_pos=np.full((frames, 2), marker, dtype=np.float32),
        joint_vel=np.full((frames, 2), 0.5, dtype=np.float32),
        body_pos_w=positions,
        body_quat_w=quaternions,
        body_lin_vel_w=np.full((frames, 2, 3), 0.25, dtype=np.float32),
        body_ang_vel_w=np.zeros((frames, 2, 3), dtype=np.float32),
    )


@pytest.fixture
def manifest(tmp_path):
    write_motion(tmp_path / "short.npz", 3, 0.0)
    write_motion(tmp_path / "long.npz", 9, 1.0)
    write_motion(tmp_path / "heldout.npz", 5, 2.0)
    path = tmp_path / "motions.toml"
    path.write_text(
        '[conversion]\noutput_dir = "."\n'
        '[[motions]]\nid = "short"\nsplit = "train"\n'
        '[[motions]]\nid = "long"\nsplit = "train"\n'
        '[[motions]]\nid = "heldout"\nsplit = "eval"\n'
    )
    return path


class Robot:
    joint_names = ("a", "b")
    body_names = ("pelvis", "torso")

    def __init__(self, num_envs):
        quats = torch.zeros(num_envs, 2, 4)
        quats[:, :, 0] = 1
        self.data = SimpleNamespace(
            soft_joint_pos_limits=torch.tensor([-3.0, 3.0]).expand(num_envs, 2, 2),
            joint_pos=torch.zeros(num_envs, 2),
            joint_vel=torch.zeros(num_envs, 2),
            body_link_pos_w=torch.zeros(num_envs, 2, 3),
            body_link_quat_w=quats,
            body_link_lin_vel_w=torch.zeros(num_envs, 2, 3),
            body_link_ang_vel_w=torch.zeros(num_envs, 2, 3),
        )

    def find_bodies(self, names, preserve_order):
        return [self.body_names.index(name) for name in names], names

    def write_joint_state_to_sim(self, positions, velocities, *, env_ids):
        self.data.joint_pos[env_ids] = positions
        self.data.joint_vel[env_ids] = velocities

    def write_root_state_to_sim(self, state, *, env_ids):
        self.data.body_link_pos_w[env_ids] = state[:, None, :3]
        self.data.body_link_quat_w[env_ids] = state[:, None, 3:7]
        self.data.body_link_lin_vel_w[env_ids] = state[:, None, 7:10]
        self.data.body_link_ang_vel_w[env_ids] = state[:, None, 10:13]

    def reset(self, *, env_ids):
        pass


class Scene(dict):
    def __init__(self, num_envs):
        super().__init__(robot=Robot(num_envs))
        self.env_origins = torch.zeros(num_envs, 3)


def make_command(manifest, *, num_envs=4, sampling_mode="uniform"):
    env = SimpleNamespace(
        device="cpu", num_envs=num_envs, step_dt=0.02, scene=Scene(num_envs)
    )
    cfg = MultiMotionCommandCfg(
        motion_file=str(manifest),
        motion_root=str(manifest.parent),
        entity_name="robot",
        body_names=("pelvis", "torso"),
        anchor_body_name="torso",
        resampling_time_range=(1e9, 1e9),
        sampling_mode=sampling_mode,
        joint_position_range=(0.0, 0.0),
    )
    command = MultiMotionCommand(cfg, env)
    env.command_manager = SimpleNamespace(get_term=lambda name: command)
    failed = torch.zeros(num_envs, dtype=torch.bool)
    env.termination_manager = SimpleNamespace(
        active_terms=("failure", "motion_end"),
        get_term_cfg=lambda name: SimpleNamespace(time_out=False),
        get_term=lambda name: failed if name == "failure" else command.motion_finished,
    )
    return command, env, failed


def test_manifest_filters_holdout_and_supports_explicit_selection(manifest):
    sources = resolve_motion_sources(str(manifest), root=str(manifest.parent))
    assert [source.name for source in sources] == ["short", "long"]
    selected = resolve_motion_sources(
        str(manifest), root=str(manifest.parent), motion_ids=("long",)
    )
    assert selected == [MotionSource("long", manifest.parent / "long.npz")]
    with pytest.raises(ValueError, match="absent from selected split"):
        resolve_motion_sources(str(manifest), motion_ids=("heldout",))


def test_library_rejects_mismatched_fps(manifest):
    source = manifest.parent / "bad.npz"
    write_motion(source, 5, 0, fps=30)
    with pytest.raises(ValueError, match="FPS must match"):
        MotionLibrary(
            [MotionSource("bad", source)],
            torch.tensor([0, 1]),
            num_joints=2,
            num_bodies=2,
            fps=50,
            device="cpu",
        )


def test_clip_sampling_is_balanced_despite_different_lengths(manifest):
    torch.manual_seed(42)
    command, env, _ = make_command(manifest, num_envs=4000)
    command.reset(torch.arange(env.num_envs))
    fraction = command.motion_ids.float().mean().item()
    assert fraction == pytest.approx(0.5, abs=0.04)
    assert torch.all(
        command.time_steps < command.motion.lengths[command.motion_ids] - 1
    )
    assert torch.allclose(env.scene["robot"].data.joint_pos, command.joint_pos)
    assert torch.allclose(env.scene["robot"].data.joint_vel, command.joint_vel)
    assert torch.allclose(env.scene["robot"].data.body_link_pos_w, command.body_pos_w)
    assert torch.allclose(
        env.scene["robot"].data.body_link_lin_vel_w, command.body_lin_vel_w
    )


def test_end_of_clip_never_reads_or_teleports_into_next_clip(manifest):
    command, env, _ = make_command(manifest)
    command.motion_ids[:] = torch.tensor([0, 1, 0, 1])
    command.time_steps[:] = command.motion.lengths[command.motion_ids] - 2
    state_before = env.scene["robot"].data.body_link_pos_w.clone()
    command._update_command()
    assert torch.all(motion_finished(env, "motion"))
    expected_frames = (
        command.motion.starts[command.motion_ids]
        + command.motion.lengths[command.motion_ids]
        - 1
    )
    assert torch.equal(command.global_frames, expected_frames)
    for _ in range(3):
        command._update_command()
    assert torch.equal(command.global_frames, expected_frames)
    assert torch.equal(env.scene["robot"].data.body_link_pos_w, state_before)


def test_partial_reset_preserves_other_environments(manifest):
    command, env, _ = make_command(manifest)
    command.reset(torch.arange(env.num_envs))
    command._update_command()
    ids_before = command.motion_ids.clone()
    frames_before = command.time_steps.clone()
    poses_before = env.scene["robot"].data.body_link_pos_w.clone()
    command.reset(torch.tensor([1]))
    command.compute(dt=0.0, env_ids=torch.tensor([1]))
    untouched = torch.tensor([0, 2, 3])
    assert torch.equal(command.motion_ids[untouched], ids_before[untouched])
    assert torch.equal(command.time_steps[untouched], frames_before[untouched])
    assert torch.equal(
        env.scene["robot"].data.body_link_pos_w[untouched], poses_before[untouched]
    )


def test_clip_end_is_terminal_even_at_episode_time_limit(manifest):
    command, env, _ = make_command(manifest)
    command.motion_ids[:] = 0
    command.time_steps[:] = torch.tensor([2, 1, 2, 0])
    env.max_episode_length = 500
    env.episode_length_buf = torch.full((env.num_envs,), 500)
    assert torch.equal(
        episode_time_limit(env, "motion"), torch.tensor([False, True, False, True])
    )


def test_per_clip_metrics_distinguish_completion_from_failure(manifest):
    command, env, failed = make_command(manifest, sampling_mode="start")
    command.reset(torch.arange(env.num_envs))
    command.motion_ids[:] = torch.tensor([0, 1, 0, 1])
    command.time_steps[:] = command.motion.lengths[command.motion_ids] - 1
    failed[1] = True
    command.record_step_metrics()
    extras = command.reset(torch.arange(env.num_envs))
    assert extras["clips/short/end_reached"].mean().item() == 1.0
    assert extras["clips/long/end_reached"].mean().item() == 0.5
    assert extras["clips/long/tracking_failure"].mean().item() == 0.5
    assert extras["clips/short/duration_s"].mean().item() == pytest.approx(0.02)
    command._error_sums[:] = 100.0
    assert torch.all(extras["clips/short/error_body_pos"] < 100.0)
    assert command._episode_steps.sum() == 0


def test_registered_task_keeps_original_robot_and_policy_observations():
    cfg = load_env_cfg(TRACKING_TASK_ID)
    baseline = make_g1_tracking_env_cfg()
    assert cfg.observations == baseline.observations
    assert cfg.actions == baseline.actions
    assert cfg.rewards == baseline.rewards
    assert isinstance(cfg.commands["motion"], MultiMotionCommandCfg)
    assert cfg.commands["motion"].sampling_mode == "uniform"
    assert cfg.commands["motion"].dataset_split == "train"
    assert not cfg.terminations["motion_end"].time_out
    assert load_runner_cls(TRACKING_TASK_ID) is MultiTrackingOnPolicyRunner
