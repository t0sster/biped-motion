from pathlib import Path

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner

from .env_cfg import make_g1_tracking_env_cfg
from .rl_cfg import make_tracking_ppo_cfg

TRACKING_TASK_ID = "Shadow-Tracking-Flat-G1-29-S-v0"
TRACKING_NO_STATE_ESTIMATION_TASK_ID = (
    "Shadow-Tracking-Flat-G1-29-S-No-State-Estimation-v0"
)

for task_id, has_state_estimation in (
    (TRACKING_TASK_ID, True),
    (TRACKING_NO_STATE_ESTIMATION_TASK_ID, False),
):
    register_mjlab_task(
        task_id=task_id,
        env_cfg=make_g1_tracking_env_cfg(has_state_estimation=has_state_estimation),
        play_env_cfg=make_g1_tracking_env_cfg(
            play=True, has_state_estimation=has_state_estimation
        ),
        rl_cfg=make_tracking_ppo_cfg(),
        runner_cls=MotionTrackingOnPolicyRunner,
    )


if (
    Path(__file__).resolve().parents[2]
    / "assets/zoo/robots/tinker_v2/mjcf/tinker_v4_head.xml"
).is_file():
    from biped_motion.tasks.multi_tracking.runner import MultiTrackingOnPolicyRunner

    from .tinker import make_tinker_tracking_env_cfg, make_tinker_tracking_ppo_cfg

    register_mjlab_task(
        task_id="Biped-Tracking-Flat-Tinker-V4-Head-v0",
        env_cfg=make_tinker_tracking_env_cfg(),
        play_env_cfg=make_tinker_tracking_env_cfg(play=True),
        rl_cfg=make_tinker_tracking_ppo_cfg(),
        runner_cls=MultiTrackingOnPolicyRunner,
    )
