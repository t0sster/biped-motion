import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from mujoco import viewer
from mujoco._enums import mjtGeom, mjtObj
from mujoco._functions import mj_forward, mj_name2id, mjv_connector, mjv_initGeom
from mujoco._structs import MjData, MjModel, MjvScene

from biped_motion.motion.models import (
    HumanFrame,
    HumanMotion,
    RobotMotion,
    RobotReferenceFrame,
)

_SKELETON_EDGES = (
    ("pelvis", "left_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("left_ankle", "left_foot"),
    ("pelvis", "right_hip"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
    ("right_ankle", "right_foot"),
    ("pelvis", "spine3"),
    ("spine3", "head"),
    ("spine3", "left_collar"),
    ("left_collar", "left_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("spine3", "right_collar"),
    ("right_collar", "right_shoulder"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
)


_LAFAN1_EDGES = (
    ("Hips", "Spine"),
    ("Spine", "Spine1"),
    ("Spine1", "Spine2"),
    ("Spine2", "Neck"),
    ("Neck", "Head"),
    *(
        (side + parent, side + child)
        for side in ("Left", "Right")
        for parent, child in (
            ("UpLeg", "Leg"),
            ("Leg", "Foot"),
            ("Foot", "Toe"),
            ("Shoulder", "Arm"),
            ("Arm", "ForeArm"),
            ("ForeArm", "Hand"),
        )
    ),
    *(
        (parent, side + child)
        for side in ("Left", "Right")
        for parent, child in (("Hips", "UpLeg"), ("Spine2", "Shoulder"))
    ),
)


@dataclass(slots=True)
class ViewerFrame:
    human: HumanFrame | None
    robot: RobotReferenceFrame
    targets: HumanFrame | None = None
    contacts: Mapping[str, bool] | None = None
    contact_points: np.ndarray | None = None


def make_viewer_frames(
    motion: RobotMotion,
    human: HumanMotion | None = None,
    *,
    contact_points: np.ndarray | None = None,
) -> list[ViewerFrame]:
    if human is not None and (
        len(human) == 0
        or not np.isfinite(human.timestamps_s).all()
        or np.any(np.diff(human.timestamps_s) <= 0)
    ):
        raise ValueError("Human timestamps must be finite and strictly increasing.")
    if contact_points is not None and contact_points.shape != (
        len(motion),
        len(motion.contact_body_names),
        3,
    ):
        raise ValueError("Contact points must match the reference frames and bodies.")
    human_frames = [] if human is None else human.to_frames()
    frames = []
    for frame_id, (reference, contact) in enumerate(
        zip(motion.to_frames(), motion.contacts, strict=True)
    ):
        source = None
        if human is not None:
            times = human.timestamps_s
            if (
                reference.timestamp_s < times[0] - 1e-6
                or reference.timestamp_s > times[-1] + 1e-6
            ):
                raise ValueError("Human motion does not cover the robot timestamps.")
            right = min(
                int(np.searchsorted(times, reference.timestamp_s)), len(times) - 1
            )
            left = max(0, right - 1)
            index = (
                left
                if abs(times[left] - reference.timestamp_s)
                <= abs(times[right] - reference.timestamp_s)
                else right
            )
            source = human_frames[index]
        frames.append(
            ViewerFrame(
                human=source,
                robot=reference,
                contacts=dict(zip(motion.contact_body_names, contact, strict=True)),
                contact_points=(
                    None if contact_points is None else contact_points[frame_id]
                ),
            )
        )
    return frames


class RetargetingViewer:
    def __init__(
        self,
        scene_path: Path | mujoco.MjSpec,
        root_body_name: str,
        *,
        human_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        spec = (
            scene_path
            if isinstance(scene_path, mujoco.MjSpec)
            else mujoco.MjSpec.from_file(str(scene_path))
        )
        spec.add_texture(
            name="reference_grid",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
            rgb1=[0.2, 0.24, 0.28],
            rgb2=[0.65, 0.68, 0.7],
            width=128,
            height=128,
        )
        material = spec.add_material(
            name="reference_ground", texuniform=True, texrepeat=[5, 5], reflectance=0
        )
        textures = [""] * int(mujoco.mjtTextureRole.mjNTEXROLE)
        textures[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = "reference_grid"
        material.textures = textures
        spec.worldbody.add_geom(
            name="reference_floor",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[10, 10, 0.1],
            rgba=[1, 1, 1, 1],
            material="reference_ground",
            group=0,
            contype=0,
            conaffinity=0,
        )
        spec.worldbody.add_light(
            name="reference_light",
            pos=[0, 0, 3],
            dir=[0, 0, -1],
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        )
        self.model = spec.compile()
        self.data = MjData(self.model)
        self.root_body_name = root_body_name
        self.human_offset = np.asarray(human_offset)

    def show(
        self, frames: Sequence[ViewerFrame], *, playback_speed: float = 1.0
    ) -> None:
        if not frames:
            raise ValueError("At least one frame is required")
        if not np.isfinite(playback_speed) or playback_speed <= 0:
            raise ValueError("Playback speed must be positive and finite.")

        current_index = 0
        frame_changed = True
        paused = len(frames) == 1
        show_human = True
        show_targets = True
        show_contacts = True

        def key_callback(key: int) -> None:
            nonlocal current_index, frame_changed, paused
            nonlocal show_human, show_targets, show_contacts
            if key in (ord("H"), ord("h")):
                show_human = not show_human
            elif key in (ord("T"), ord("t")):
                show_targets = not show_targets
            elif key in (ord("C"), ord("c")):
                show_contacts = not show_contacts
            elif key == ord(" ") and len(frames) > 1:
                paused = not paused
            elif key in (ord("R"), ord("r")) and len(frames) > 1:
                current_index = 0
                frame_changed = True
            elif key in (ord("N"), ord("n")) and len(frames) > 1:
                paused = True
                current_index = (current_index + 1) % len(frames)
                frame_changed = True
                print(f"frame: {current_index}")
            elif key in (ord("P"), ord("p")) and len(frames) > 1:
                paused = True
                current_index = (current_index - 1) % len(frames)
                frame_changed = True
                print(f"frame: {current_index}")

        set_robot_reference(self.model, self.data, frames[0].robot)
        with viewer.launch_passive(
            self.model, self.data, key_callback=key_callback
        ) as handle:
            points = self.data.xpos[1:]
            if frames[0].human is not None:
                points = np.vstack(
                    (points, frames[0].human.joint_positions + self.human_offset)
                )
            lower, upper = points.min(axis=0), points.max(axis=0)
            handle.cam.lookat[:] = (lower + upper) / 2
            handle.cam.distance = max(1.5, float(np.linalg.norm(upper - lower)) * 1.7)
            handle.cam.azimuth = 135
            handle.cam.elevation = -15
            handle.opt.geomgroup[0] = 1
            user_scene = handle.user_scn
            if user_scene is None:
                raise RuntimeError("MuJoCo viewer does not provide a user scene")

            controls = "H: human | C: contacts"
            if any(frame.targets is not None for frame in frames):
                controls += " | T: IK targets"
            if len(frames) > 1:
                controls += " | Space: pause | N/P: step | R: restart"
            print(controls)

            next_frame_time = (
                time.monotonic() + _frame_duration(frames, 0) / playback_speed
            )
            while handle.is_running():
                now = time.monotonic()
                if not paused and not frame_changed and now >= next_frame_time:
                    current_index = (current_index + 1) % len(frames)
                    frame_changed = True

                with handle.lock():
                    if frame_changed:
                        set_robot_reference(
                            self.model, self.data, frames[current_index].robot
                        )
                        next_frame_time = (
                            now
                            + _frame_duration(frames, current_index) / playback_speed
                        )
                        frame_changed = False

                    current_frame = frames[current_index]
                    _draw_frame(
                        user_scene,
                        self.model,
                        self.data,
                        current_frame,
                        self.human_offset,
                        show_human,
                        show_targets,
                        show_contacts,
                    )
                handle.sync()
                time.sleep(1 / 120)

    def show_live(self, frames: Iterable[ViewerFrame | None]) -> None:
        show_human = True
        show_targets = True

        def key_callback(key: int) -> None:
            nonlocal show_human, show_targets
            if key in (ord("H"), ord("h")):
                show_human = not show_human
            elif key in (ord("T"), ord("t")):
                show_targets = not show_targets

        with viewer.launch_passive(
            self.model, self.data, key_callback=key_callback
        ) as handle:
            root_id = mj_name2id(self.model, mjtObj.mjOBJ_BODY, self.root_body_name)
            handle.cam.lookat[:] = self.data.xpos[root_id]
            handle.cam.distance = 2.2
            handle.cam.azimuth = 135
            handle.cam.elevation = -15
            user_scene = handle.user_scn
            if user_scene is None:
                raise RuntimeError("MuJoCo viewer does not provide a user scene")

            print("H: human | T: IK targets")
            for frame in frames:
                if not handle.is_running():
                    break
                with handle.lock():
                    if frame is not None:
                        set_robot_reference(self.model, self.data, frame.robot)
                        _draw_frame(
                            user_scene,
                            self.model,
                            self.data,
                            frame,
                            self.human_offset,
                            show_human,
                            show_targets,
                            False,
                        )
                handle.sync()


def set_robot_reference(
    model: MjModel,
    data: MjData,
    frame: RobotReferenceFrame,
) -> None:
    data.qpos[:3] = frame.root_position
    data.qpos[3:7] = frame.root_orientation
    for name, position in zip(frame.joint_names, frame.joint_positions, strict=True):
        joint_id = mj_name2id(model, mjtObj.mjOBJ_JOINT, name)
        data.qpos[model.jnt_qposadr[joint_id]] = position
    mj_forward(model, data)


def target_position_errors(
    model: MjModel,
    data: MjData,
    targets: HumanFrame,
    body_to_target: Mapping[str, str],
) -> dict[str, float]:
    target_positions = dict(
        zip(targets.joint_names, targets.joint_positions, strict=True)
    )
    errors = {}
    for body_name, target_name in body_to_target.items():
        if target_name not in target_positions:
            continue
        body_id = mj_name2id(model, mjtObj.mjOBJ_BODY, body_name)
        errors[body_name] = float(
            np.linalg.norm(data.xpos[body_id] - target_positions[target_name])
        )
    return errors


def _frame_duration(frames: Sequence[ViewerFrame], index: int) -> float:
    if len(frames) == 1:
        return 1.0
    if index + 1 < len(frames):
        duration = frames[index + 1].robot.timestamp_s - frames[index].robot.timestamp_s
    else:
        duration = frames[1].robot.timestamp_s - frames[0].robot.timestamp_s
    return max(duration, 1 / 120)


def _add_human_skeleton(
    scene: MjvScene,
    frame: HumanFrame,
    offset: np.ndarray,
) -> None:
    positions = {
        name: position + offset
        for name, position in zip(frame.joint_names, frame.joint_positions, strict=True)
    }
    color = np.array((0.2, 0.65, 1.0, 0.85), dtype=np.float32)
    for position in positions.values():
        _add_sphere(scene, position, 0.025, color)
    edges = _LAFAN1_EDGES if "Hips" in positions else _SKELETON_EDGES
    for start_name, end_name in edges:
        if start_name in positions and end_name in positions:
            _add_capsule(
                scene, positions[start_name], positions[end_name], 0.012, color
            )


def _draw_frame(
    scene: MjvScene,
    model: MjModel,
    data: MjData,
    frame: ViewerFrame,
    human_offset: np.ndarray,
    show_human: bool,
    show_targets: bool,
    show_contacts: bool,
) -> None:
    scene.ngeom = 0
    if show_human and frame.human is not None:
        _add_human_skeleton(scene, frame.human, human_offset)
    if show_targets and frame.targets is not None:
        _add_targets(scene, frame.targets)
    if show_contacts and frame.contacts is not None:
        _add_contacts(scene, model, data, frame.contacts, frame.contact_points)


def _add_targets(scene: MjvScene, frame: HumanFrame) -> None:
    color = np.array((1.0, 0.45, 0.05, 0.65), dtype=np.float32)
    for position in frame.joint_positions:
        _add_sphere(scene, position, 0.035, color)


def _add_contacts(
    scene: MjvScene,
    model: MjModel,
    data: MjData,
    contacts: Mapping[str, bool],
    points_w: np.ndarray | None,
) -> None:
    active_color = np.array((0.1, 0.9, 0.2, 0.8), dtype=np.float32)
    if points_w is not None:
        marker_color = np.array((0.2, 1.0, 0.1, 1.0), dtype=np.float32)
        for active, point in zip(contacts.values(), points_w, strict=True):
            if active and np.isfinite(point).all():
                top = point + np.array((0.0, 0.0, 0.14))
                _add_capsule(scene, point, top, 0.009, marker_color)
                _add_sphere(scene, top, 0.026, marker_color)
        return
    inactive_color = np.array((0.9, 0.15, 0.1, 0.5), dtype=np.float32)
    for body_name, active in contacts.items():
        body_id = mj_name2id(model, mjtObj.mjOBJ_BODY, body_name)
        _add_sphere(
            scene,
            data.xpos[body_id],
            0.025,
            active_color if active else inactive_color,
        )


def _add_sphere(
    scene: MjvScene,
    position: np.ndarray,
    radius: float,
    color: np.ndarray,
) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    mjv_initGeom(
        scene.geoms[scene.ngeom],
        mjtGeom.mjGEOM_SPHERE,
        np.array((radius, 0.0, 0.0)),
        position,
        np.eye(3).ravel(),
        color,
    )
    scene.ngeom += 1


def _add_capsule(
    scene: MjvScene,
    start: np.ndarray,
    end: np.ndarray,
    radius: float,
    color: np.ndarray,
) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mjv_initGeom(
        geom,
        mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3),
        np.zeros(3),
        np.eye(3).ravel(),
        color,
    )
    mjv_connector(geom, mjtGeom.mjGEOM_CAPSULE, radius, start, end)
    scene.ngeom += 1
