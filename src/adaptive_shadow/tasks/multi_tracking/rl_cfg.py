from mjlab.rl import RslRlOnPolicyRunnerCfg

from adaptive_shadow.tasks.tracking.rl_cfg import (
    make_tracking_ppo_cfg as make_single_tracking_ppo_cfg,
)


def make_tracking_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = make_single_tracking_ppo_cfg()
    cfg.experiment_name = "shadow_multi_tracking_g1"
    return cfg
