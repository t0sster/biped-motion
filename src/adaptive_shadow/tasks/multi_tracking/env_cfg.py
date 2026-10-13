from dataclasses import fields

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import MetricsTermCfg, TerminationTermCfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg

from adaptive_shadow.tasks.tracking.env_cfg import (
    make_g1_tracking_env_cfg as make_single_tracking_env_cfg,
)

from .mdp.commands import MultiMotionCommandCfg
from .mdp.metrics import record_tracking_metrics
from .mdp.terminations import episode_time_limit, motion_finished


def make_g1_tracking_env_cfg(
    *, play: bool = False, has_state_estimation: bool = True
) -> ManagerBasedRlEnvCfg:
    cfg = make_single_tracking_env_cfg(
        play=play, has_state_estimation=has_state_estimation
    )
    original = cfg.commands["motion"]
    assert isinstance(original, MotionCommandCfg)
    motion = MultiMotionCommandCfg(
        **{
            field.name: getattr(original, field.name)
            for field in fields(MotionCommandCfg)
        }
    )
    motion.motion_file = "experiments/tracking/motions.toml"
    motion.sampling_mode = "start" if play else "uniform"
    cfg.commands["motion"] = motion
    cfg.terminations["time_out"] = TerminationTermCfg(
        func=episode_time_limit, time_out=True, params={"command_name": "motion"}
    )
    cfg.terminations["motion_end"] = TerminationTermCfg(
        func=motion_finished, time_out=False, params={"command_name": "motion"}
    )
    cfg.metrics["tracking_body_pos"] = MetricsTermCfg(
        func=record_tracking_metrics, params={"command_name": "motion"}
    )
    return cfg
