import argparse
import hashlib
import json
import re
import tempfile
import tomllib
from importlib.metadata import version
from pathlib import Path

import mujoco

from biped_motion.motion.mjlab import (
    export_mjlab_motion,
    load_mjlab_reference,
    load_robot_csv,
)
from biped_motion.robots.description import RobotDescription, describe_robot

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# LAFAN1 Unitree CSV column order, after the floating-base pose.
CSV_JOINT_NAMES = (
    *(
        f"{side}_{joint}_joint"
        for side in ("left", "right")
        for joint in (
            "hip_pitch",
            "hip_roll",
            "hip_yaw",
            "knee",
            "ankle_pitch",
            "ankle_roll",
        )
    ),
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    *(
        f"{side}_{joint}_joint"
        for side in ("left", "right")
        for joint in (
            "shoulder_pitch",
            "shoulder_roll",
            "shoulder_yaw",
            "elbow",
            "wrist_roll",
            "wrist_pitch",
            "wrist_yaw",
        )
    ),
)


def load_manifest(path: Path, selected_ids: list[str] | None) -> tuple[dict, list]:
    with path.open("rb") as stream:
        manifest = tomllib.load(stream)
    if manifest["dataset"]["robot"] != "unitree_g1":
        raise ValueError("This CSV manifest must use the Unitree G1 column order.")

    motions = manifest["motions"]
    ids = [motion["id"] for motion in motions]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Motion IDs must be non-empty and unique.")
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) for name in ids):
        raise ValueError("Motion IDs may contain letters, digits, '_', '-' and '.'.")
    if selected_ids:
        unknown = set(selected_ids) - set(ids)
        if unknown:
            raise ValueError(f"Unknown motion IDs: {', '.join(sorted(unknown))}")
        motions = [motion for motion in motions if motion["id"] in selected_ids]
    return manifest, motions


def conversion_settings(manifest: dict, motion: dict) -> dict:
    settings = dict(manifest["conversion"])
    for key in ("input_fps", "line_range"):
        if key in motion:
            settings[key] = motion[key]
    if settings["input_fps"] <= 0 or settings["output_fps"] <= 0:
        raise ValueError("Frame rates must be positive.")
    if not isinstance(settings["render"], bool):
        raise ValueError("render must be a TOML boolean.")
    if "line_range" in settings:
        rows = settings["line_range"]
        if (
            not isinstance(rows, list)
            or len(rows) != 2
            or any(type(row) is not int for row in rows)
            or rows[0] < 1
            or rows[1] <= rows[0]
        ):
            raise ValueError(
                "line_range must be [first, last], with 1 <= first < last."
            )
    return settings


def output_paths(output_dir: Path, motion_id: str) -> list[Path]:
    return [output_dir / f"{motion_id}{suffix}" for suffix in (".npz", ".json", ".mp4")]


def render_motion(
    reference: Path, robot: RobotDescription, output: Path, fps: float
) -> None:
    import mediapy

    motion = load_mjlab_reference(reference, robot)
    spec = robot.scene_spec()
    spec.worldbody.add_geom(
        name="preview_floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=(0, 0, 0.1),
        rgba=(0.24, 0.26, 0.30, 1),
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    addresses = robot.joint_qpos_addresses
    camera = mujoco.MjvCamera()
    camera.distance, camera.elevation, camera.azimuth = 2.0, -10.0, 40.0
    with (
        mujoco.Renderer(model, height=480, width=640) as renderer,
        mediapy.VideoWriter(output, shape=(480, 640), fps=fps) as writer,
    ):
        for position, orientation, joints in zip(
            motion.root_positions,
            motion.root_orientations,
            motion.joint_positions,
            strict=True,
        ):
            data.qpos[:3], data.qpos[3:7], data.qpos[addresses] = (
                position,
                orientation,
                joints,
            )
            mujoco.mj_forward(model, data)
            camera.lookat[:] = position
            renderer.update_scene(data, camera=camera)
            writer.add_image(renderer.render())


def prepare_motion(
    manifest: dict, motion: dict, output_dir: Path, robot: RobotDescription
) -> None:
    settings = conversion_settings(manifest, motion)
    source = (PROJECT_ROOT / motion["source"]).resolve()
    reference = load_robot_csv(
        source,
        robot,
        fps=settings["input_fps"],
        joint_names=CSV_JOINT_NAMES,
        line_range=settings.get("line_range"),
    )
    metadata = {
        "dataset": manifest["dataset"],
        "motion": motion,
        "conversion": settings,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "robot_model_sha256": robot.fingerprint(),
        "mjlab_version": version("mjlab"),
    }
    reference.metadata["source_sha256"] = metadata["source_sha256"]
    npz, sidecar, video = output_paths(output_dir, motion["id"])
    with tempfile.TemporaryDirectory(prefix=f".{motion['id']}-", dir=output_dir) as tmp:
        staged = Path(tmp)
        stage_npz = staged / npz.name
        export_mjlab_motion(reference, robot, stage_npz, fps=settings["output_fps"])
        stage_sidecar = staged / sidecar.name
        stage_sidecar.write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        if settings["render"]:
            stage_video = staged / video.name
            render_motion(stage_npz, robot, stage_video, settings["output_fps"])
            stage_video.replace(video)
        else:
            video.unlink(missing_ok=True)
        stage_npz.replace(npz)
        stage_sidecar.replace(sidecar)
    print(f"Saved {npz}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "experiments/tracking/motions.toml",
    )
    parser.add_argument("--motion", nargs="+", help="Only convert these motion IDs.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()

    try:
        manifest, motions = load_manifest(args.manifest, args.motion)
        if args.no_render:
            manifest["conversion"]["render"] = False
        output_dir = (PROJECT_ROOT / manifest["conversion"]["output_dir"]).resolve()
        for motion in motions:
            conversion_settings(manifest, motion)
            source = (PROJECT_ROOT / motion["source"]).resolve()
            if not source.is_file():
                raise FileNotFoundError(source)
            paths = output_paths(output_dir, motion["id"])
            existing = [str(path) for path in paths if path.exists()]
            if existing and not args.overwrite:
                raise FileExistsError(
                    f"Outputs already exist: {', '.join(existing)}. Use --overwrite."
                )

        output_dir.mkdir(parents=True, exist_ok=True)
        robot = describe_robot("g1_29_s")
        for index, motion in enumerate(motions, start=1):
            print(f"[{index}/{len(motions)}] {motion['id']}", flush=True)
            prepare_motion(manifest, motion, output_dir, robot)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Preparation failed: {error}\n")


if __name__ == "__main__":
    main()
