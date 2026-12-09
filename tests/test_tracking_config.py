from dataclasses import asdict
from importlib import import_module

import mujoco
import pytest
from mjlab.entity import Entity
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner

from biped_motion.robots.g1 import G1_FOOT_GEOMS, G1_HAND_BODIES, make_g1_robot_cfg
from biped_motion.tasks.tracking import (
    TRACKING_NO_STATE_ESTIMATION_TASK_ID,
    TRACKING_TASK_ID,
)
from biped_motion.tasks.tracking.env_cfg import make_g1_tracking_env_cfg
from biped_motion.tasks.tracking.rl_cfg import make_tracking_ppo_cfg


@pytest.mark.parametrize("play", [False, True])
@pytest.mark.parametrize("has_state_estimation", [False, True])
def test_environment_preserves_upstream_mdp_except_robot_bindings(
    play, has_state_estimation
):
    project = asdict(
        make_g1_tracking_env_cfg(play=play, has_state_estimation=has_state_estimation)
    )
    upstream = asdict(
        unitree_g1_flat_tracking_env_cfg(
            play=play, has_state_estimation=has_state_estimation
        )
    )
    # Each plane terrain factory creates a new equivalent lambda.
    project["scene"]["terrain"].pop("spec_fn")
    upstream["scene"]["terrain"].pop("spec_fn")
    assert (
        project["events"]["foot_friction"]["params"]["asset_cfg"]["geom_names"]
        == G1_FOOT_GEOMS
    )
    assert project["scene"]["entities"]["robot"]["collisions"] == ()
    assert (
        tuple(project["terminations"]["ee_body_pos"]["params"]["body_names"][-2:])
        == G1_HAND_BODIES
    )
    for field in ("observations", "actions", "rewards", "viewer", "decimation"):
        assert project[field] == upstream[field]
    assert (
        project["commands"]["motion"]["pose_range"]
        == upstream["commands"]["motion"]["pose_range"]
    )


def test_robot_configs_do_not_share_mutable_actuator_settings():
    first = make_g1_robot_cfg()
    pristine = asdict(make_g1_robot_cfg())
    first.articulation.actuators[0].stiffness = 0.0
    first.init_state.joint_pos[".*_knee_joint"] = 0.0
    assert asdict(make_g1_robot_cfg()) == pristine


def test_tasks_do_not_share_motion_reset_and_push_ranges():
    first = make_g1_tracking_env_cfg()
    second = make_g1_tracking_env_cfg()
    original = dict(second.commands["motion"].velocity_range)
    first.commands["motion"].velocity_range["x"] = (0.0, 0.0)
    assert second.commands["motion"].velocity_range == original
    assert (
        unitree_g1_flat_tracking_env_cfg().commands["motion"].velocity_range == original
    )


def test_tracking_targets_and_actions_bind_to_g1_model():
    cfg = make_g1_tracking_env_cfg()
    entity = Entity(cfg.scene.entities["robot"])
    model = entity.spec.compile()
    assert model.nu == 29
    assert all(model.body(name).mass[0] > 0 for name in G1_HAND_BODIES)
    assert model.nq == 36
    assert model.nv == 35
    motion_cfg = cfg.commands["motion"]
    for name in motion_cfg.body_names:
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) >= 0
    assert motion_cfg.anchor_body_name in motion_cfg.body_names
    assert set(cfg.terminations["ee_body_pos"].params["body_names"]) <= set(
        motion_cfg.body_names
    )
    assert cfg.sim.mujoco.timestep * cfg.decimation == pytest.approx(0.02)


def test_ppo_preserves_upstream_algorithm_and_networks():
    project = asdict(make_tracking_ppo_cfg())
    upstream = asdict(unitree_g1_tracking_ppo_runner_cfg())
    for field in ("experiment_name", "logger", "wandb_project"):
        project.pop(field)
        upstream.pop(field)
    assert project == upstream


@pytest.mark.parametrize(
    "task_id", [TRACKING_TASK_ID, TRACKING_NO_STATE_ESTIMATION_TASK_ID]
)
def test_registry_returns_independent_train_and_play_configs(task_id):
    import_module("biped_motion.tasks.tracking")
    import_module("biped_motion.tasks.tracking")
    train = load_env_cfg(task_id)
    play = load_env_cfg(task_id, play=True)
    train.commands["motion"].body_names = ()
    train.scene.entities["robot"].articulation.actuators[0].stiffness = 0.0
    assert load_env_cfg(task_id).commands["motion"].body_names
    assert play.commands["motion"].sampling_mode == "start"
    assert load_rl_cfg(task_id).logger == "tensorboard"
    assert load_runner_cls(task_id) is MotionTrackingOnPolicyRunner
