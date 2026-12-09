"""Bind LAFAN hand landmarks to the upstream SphereHand model."""

import tyro
from holosoma_retargeting.config_types.data_type import MotionDataConfig
from holosoma_retargeting.examples.robot_retarget import RetargetingConfig, main

if __name__ == "__main__":
    cfg = tyro.cli(RetargetingConfig)
    motion = MotionDataConfig(data_format="lafan", robot_type="g1")
    cfg.motion_data_config = MotionDataConfig(
        data_format="lafan",
        robot_type="g1",
        joints_mapping={
            **motion.resolved_joints_mapping,
            "LeftHand": "left_sphere_hand_link",
            "RightHand": "right_sphere_hand_link",
        },
    )
    main(cfg)
