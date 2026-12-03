from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

ROBOT_NAMES = ("g1", "tinker_v4_head")


@dataclass(frozen=True)
class RobotDescription:
    name: str
    mjcf_path: Path
    model: mujoco.MjModel
    root_body_name: str
    joint_names: tuple[str, ...]
    nominal_qpos: np.ndarray
    contact_body_names: tuple[str, ...]

    def scene_spec(self):
        if self.name == "g1_23":
            from .g1 import make_g1_23_spec

            return make_g1_23_spec()
        return mujoco.MjSpec.from_file(str(self.mjcf_path))

    @property
    def floating_base(self) -> bool:
        return True

    @property
    def joint_qpos_addresses(self) -> np.ndarray:
        return np.array([self.model.joint(n).qposadr[0] for n in self.joint_names])

    @property
    def joint_dof_addresses(self) -> np.ndarray:
        return np.array([self.model.joint(n).dofadr[0] for n in self.joint_names])

    @property
    def joint_limits(self) -> np.ndarray:
        return np.array([self.model.joint(n).range for n in self.joint_names])

    @property
    def nominal_joint_positions(self) -> np.ndarray:
        return self.nominal_qpos[self.joint_qpos_addresses]

    @property
    def body_names(self) -> tuple[str, ...]:
        return tuple(self.model.body(i).name for i in range(1, self.model.nbody))

    def fingerprint(self) -> str:
        import hashlib

        buffer = np.empty(mujoco.mj_sizeModel(self.model), dtype=np.uint8)
        mujoco.mj_saveModel(self.model, None, buffer)
        return hashlib.sha256(buffer.tobytes()).hexdigest()


def describe_robot(name: str) -> RobotDescription:
    from mjlab.entity import Entity

    if name in ("g1", "g1_23"):
        from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML

        from .g1 import G1_ROOT_BODY, make_g1_23_robot_cfg, make_g1_robot_cfg

        entity = Entity(
            make_g1_23_robot_cfg() if name == "g1_23" else make_g1_robot_cfg()
        )
        path, root = G1_XML, G1_ROOT_BODY
        contacts = ("left_ankle_roll_link", "right_ankle_roll_link")
    elif name == "tinker_v4_head":
        from .tinker import TinkerHeadRobotCfg

        cfg = TinkerHeadRobotCfg()
        entity = Entity(cfg.make_entity_cfg())
        path, root, contacts = cfg.mjcf_path, cfg.base_body_name, cfg.foot_body_names
    else:
        raise ValueError(f"Unknown robot {name!r}; choose g1, g1_23 or tinker_v4_head.")
    model = entity.spec.compile()
    return RobotDescription(
        name=name,
        mjcf_path=path,
        model=model,
        root_body_name=root,
        joint_names=entity.joint_names,
        nominal_qpos=model.key("init_state").qpos.copy(),
        contact_body_names=contacts,
    )
