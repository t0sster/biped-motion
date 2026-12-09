import mujoco
import numpy as np

from biped_motion.motion.models import RobotMotion
from biped_motion.robots.description import RobotDescription
from biped_motion.robots.g1 import G1_HAND_BODIES
from biped_motion.robots.kinematics import contact_geom_groups

G1_CONTACT_BODIES = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    *G1_HAND_BODIES,
    "left_elbow_link",
    "right_elbow_link",
    "left_knee_link",
    "right_knee_link",
    "pelvis",
)
FLOOR_GEOM = "reference_floor"


class FlatContactLabeler:
    def __init__(
        self, robot: RobotDescription, body_names: tuple[str, ...], tolerance_m: float
    ) -> None:
        if not np.isfinite(tolerance_m) or tolerance_m < 0:
            raise ValueError("Contact tolerance must be finite and nonnegative.")
        spec = robot.scene_spec()
        spec.worldbody.add_geom(
            name=FLOOR_GEOM,
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=(0, 0, 0.1),
            contype=0,
            conaffinity=0,
        )
        geom_groups = contact_geom_groups(robot.model, body_names)
        if robot.name == "g1_29_s":
            for index, name in enumerate(body_names):
                if name in G1_CONTACT_BODIES[:4]:
                    subtree = spec.body(name).find_all(mujoco.mjtObj.mjOBJ_GEOM)
                    geom_groups[index] = [
                        robot.model.geom(geom.name).id
                        for geom in subtree
                        if geom.contype or geom.conaffinity
                    ]
        columns = {}
        for column, group in enumerate(geom_groups):
            for geom_id in group:
                name = robot.model.geom(int(geom_id)).name
                spec.add_pair(
                    geomname1=FLOOR_GEOM,
                    geomname2=name,
                    margin=tolerance_m,
                    gap=0,
                )
                columns[name] = column
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.floor = self.model.geom(FLOOR_GEOM).id
        self.body_names = body_names
        self.joint_names = robot.joint_names
        self.joint_addresses = np.array(
            [self.model.joint(name).qposadr[0] for name in robot.joint_names]
        )
        self.geom_columns = {
            self.model.geom(name).id: column for name, column in columns.items()
        }
        self.tolerance_m = tolerance_m

    def label(self, motion: RobotMotion) -> tuple[np.ndarray, np.ndarray]:
        if motion.joint_names != self.joint_names:
            raise ValueError("Motion joint ordering does not match the contact model.")
        shape = (len(motion), len(self.body_names))
        points_w = np.full((*shape, 3), np.nan, dtype=np.float32)
        distances = np.full(shape, np.nan, dtype=np.float32)

        for i in range(len(motion)):
            self.data.qpos[:3] = motion.root_positions[i]
            self.data.qpos[3:7] = motion.root_orientations[i]
            self.data.qpos[self.joint_addresses] = motion.joint_positions[i]
            mujoco.mj_forward(self.model, self.data)

            samples: dict[int, list[tuple[float, np.ndarray]]] = {}
            for contact in self.data.contact:
                first, second = contact.geom
                if first == self.floor:
                    geom = second
                elif second == self.floor:
                    geom = first
                else:
                    continue
                column = self.geom_columns.get(int(geom))
                if column is None or contact.dist > self.tolerance_m:
                    continue
                samples.setdefault(column, []).append(
                    (float(contact.dist), contact.pos.copy())
                )
            for column, contacts in samples.items():
                separation, points = zip(*contacts, strict=True)
                points_w[i, column] = np.mean(points, axis=0)
                points_w[i, column, 2] = 0.0
                distances[i, column] = min(separation)

        return points_w, distances
