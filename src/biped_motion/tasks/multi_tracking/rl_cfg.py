from mjlab.rl import RslRlOnPolicyRunnerCfg

from biped_motion.tasks.tracking.rl_cfg import (
    make_tracking_ppo_cfg as make_single_tracking_ppo_cfg,
)


def make_tracking_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = make_single_tracking_ppo_cfg()
    cfg.experiment_name = "shadow_multi_tracking_g1_29_s"
    return cfg
