from mjlab.tasks.registry import register_mjlab_task

from biped_motion.tasks.multi_tracking.runner import MultiTrackingOnPolicyRunner
from biped_motion.tasks.tracking.rl_cfg import make_tracking_ppo_cfg

from .env_cfg import make_env_cfg

TASK_ID = "ACP-Stage1-Flat-G1-23-v0"
ppo = make_tracking_ppo_cfg()
ppo.experiment_name = "acp_stage1_flat_g1_23"
ppo.algorithm.num_mini_batches = 8
ppo.algorithm.learning_rate = 1e-4
ppo.algorithm.desired_kl = 0.02
ppo.algorithm.entropy_coef = 0.006

register_mjlab_task(
    TASK_ID,
    make_env_cfg(),
    make_env_cfg(play=True),
    ppo,
    runner_cls=MultiTrackingOnPolicyRunner,
)
