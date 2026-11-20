from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import mujoco

from biped_motion.assets.zoo.robots.tinker_v2 import TinkerMotorCfg, TinkerV4RobotCfg

HEAD_JOINT_NAMES = ("joint_neck_yaw", "joint_neck_pitch", "joint_head_roll")
LEG_JOINT_NAMES = TinkerV4RobotCfg().joint_names


@dataclass
class HeadServoCfg:
    """Provisional simulation parameters; replace after servo identification."""

    effort_limit: float = 2.0
    stiffness: float = 5.0
    damping: float = 0.2
    armature: float = 0.0001


@dataclass
class TinkerHeadRobotCfg(TinkerV4RobotCfg):
    version: ClassVar[str] = "v4_head"
    mjcf_path: Path = (
        Path(__file__).resolve().parents[1]
        / "assets/zoo/robots/tinker_v2/mjcf/tinker_v4_head.xml"
    )
    head_servos: dict[str, HeadServoCfg] = field(
        default_factory=lambda: {name: HeadServoCfg() for name in HEAD_JOINT_NAMES}
    )
    # Named ordering is shared by controls; model qpos ordering is resolved separately.
    joint_names: tuple[str, ...] = LEG_JOINT_NAMES + HEAD_JOINT_NAMES

    def _ordered_motors(self):
        return tuple(
            TinkerMotorCfg(
                self.head_servos[name].effort_limit,
                self.head_servos[name].armature,
                0.0,
                0.0,
                0.0,
            )
            if name in self.head_servos
            else self.motors[name]
            for name in self.joint_names
        )

    def make_spec(self) -> mujoco.MjSpec:
        from mjlab.utils.spec import create_position_actuator

        spec = mujoco.MjSpec.from_file(str(self.mjcf_path))
        for name in self.joint_names:
            head = name in self.head_servos
            motor = self.head_servos[name] if head else self.motors[name]
            create_position_actuator(
                spec,
                name,
                actuator_name=name.replace("joint_", "motor_", 1),
                stiffness=motor.stiffness if head else self.motor_stiffness,
                damping=motor.damping if head else self.motor_damping,
                effort_limit=motor.effort_limit * (1.0 if head else motor.gear_ratio),
                armature=motor.armature,
                viscous_damping=0.0 if head else motor.viscous_damping,
                frictionloss=0.0 if head else motor.frictionloss,
            )
        return spec

    def make_entity_cfg(self):
        from mjlab.actuator import XmlActuatorCfg

        cfg = super().make_entity_cfg()
        cfg.init_state.joint_pos.update({name: 0.0 for name in HEAD_JOINT_NAMES})
        cfg.articulation.actuators = (
            XmlActuatorCfg(
                target_names_expr=LEG_JOINT_NAMES,
                command_field="position",
                delay_min_lag=round(self.motor_command_delay_s / self.physics_timestep),
                delay_max_lag=round(self.motor_command_delay_s / self.physics_timestep),
            ),
            XmlActuatorCfg(
                target_names_expr=HEAD_JOINT_NAMES, command_field="position"
            ),
        )
        return cfg

    def make_action_cfg(self, entity_name):
        cfg = super().make_action_cfg(entity_name)
        cfg.scale.update({name: 0.25 for name in HEAD_JOINT_NAMES})
        return cfg
