from dataclasses import dataclass

import numpy as np
from mjlab.tasks.tracking.mdp import MotionCommand, MotionCommandCfg


@dataclass(kw_only=True)
class G1MotionCommandCfg(MotionCommandCfg):
    def build(self, env) -> MotionCommand:
        robot = env.scene[self.entity_name]
        with np.load(self.motion_file, allow_pickle=False) as data:
            for field, names in (
                ("joint_names", robot.joint_names),
                ("body_names", robot.body_names),
            ):
                if field not in data or tuple(data[field]) != tuple(names):
                    raise ValueError(
                        f"{self.motion_file}: {field} must match G1 SphereHand; re-export the reference."
                    )
        return MotionCommand(self, env)
