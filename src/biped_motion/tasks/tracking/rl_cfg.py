from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg


def make_tracking_ppo_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = unitree_g1_tracking_ppo_runner_cfg()
    cfg.experiment_name = "shadow_tracking_g1_29_s"
    cfg.logger = "tensorboard"
    cfg.wandb_project = "biped-shadow"
    return cfg
