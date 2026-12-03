import argparse
import hashlib
import json
import os
import re
import subprocess
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from prepare_references import check_preparation, write_motion_manifest

from biped_motion.motion.mjlab import export_mjlab_motion, load_mujoco_qpos
from biped_motion.robots.description import RobotDescription, describe_robot
from biped_motion.robots.g1 import G1_23_FIXED
from biped_motion.robots.kinematics import contact_geom_groups

ROOT = Path(__file__).resolve().parents[1]


def match_foot_collisions(source_xml: Path, robot: RobotDescription) -> str:
    spec = mujoco.MjSpec.from_file(str(source_xml))
    groups = contact_geom_groups(robot.model, robot.contact_body_names)
    for body_name, group in zip(robot.contact_body_names, groups, strict=True):
        ankle = spec.body(body_name)
        contact_bodies = [
            child
            for child in ankle.bodies
            if child.name.startswith(body_name.replace("_link", "_sphere_"))
        ]
        for body in (ankle, *contact_bodies):
            for geom in body.geoms:
                geom.contype = 0
                geom.conaffinity = 0
        for geom_id in group:
            geom = robot.model.geom(int(geom_id))
            ankle.add_geom(
                name=geom.name,
                type=mujoco.mjtGeom(int(geom.type[0])),
                pos=geom.pos,
                quat=geom.quat,
                size=geom.size,
                contype=int(geom.contype[0]),
                conaffinity=int(geom.conaffinity[0]),
                density=0.0,
            )
    if robot.name == "g1_23":
        for name in G1_23_FIXED:
            spec.delete(spec.joint(name))
    spec.compile()
    return spec.to_xml()


def foot_lock_arguments(config: dict, frames: int) -> list[str]:
    z_floor = float(config["z_floor"])
    tolerance = float(config["tolerance"])
    if not np.isfinite([z_floor, tolerance]).all() or tolerance <= 0:
        raise ValueError(
            "Foot lock needs a finite anchor height and positive tolerance."
        )
    windows = config["windows"]
    if not windows or windows.keys() - {"left", "right"}:
        raise ValueError("Foot lock windows must be keyed by left and/or right.")
    arguments = [
        "--retargeter.foot-lock.enable",
        "--retargeter.foot-lock.z-floor",
        str(z_floor),
        "--retargeter.foot-lock.tolerance",
        str(tolerance),
        "--retargeter.foot-lock.windows",
    ]
    for side, spans in windows.items():
        if not spans:
            raise ValueError(f"Foot lock needs at least one interval for {side}.")
        arguments.append(side)
        previous_end = -1
        for start, end in spans:
            if (
                type(start) is not int
                or type(end) is not int
                or not previous_end < start <= end < frames
            ):
                raise ValueError(
                    f"{side}: foot lock intervals must be inclusive, ordered and "
                    f"nonoverlapping in [0, {frames - 1}]."
                )
            arguments.extend((str(start), str(end)))
            previous_end = end
    return arguments


def prepare(args: argparse.Namespace) -> None:
    manifest = tomllib.loads(args.manifest.read_text())
    settings = manifest["preparation"]
    config = manifest["omniretarget"]
    motions = manifest["motions"]
    by_id = {motion["id"]: motion for motion in motions}
    if len(by_id) != len(motions):
        raise ValueError("Duplicate motion IDs in the manifest.")
    if args.motion:
        missing = set(args.motion) - by_id.keys()
        if missing:
            raise ValueError(f"Unknown motion IDs: {', '.join(sorted(missing))}.")
        motions = [motion for motion in motions if motion["id"] in args.motion]
    if args.frames and (len(motions) != 1 or args.name is None):
        raise ValueError("--frames requires one motion and a separate --name.")

    foot_lock = None
    if args.foot_lock is not None:
        if len(motions) != 1 or args.name is None:
            raise ValueError("--foot-lock requires one motion and a separate --name.")
        foot_lock = tomllib.loads(args.foot_lock.read_text())

    name = args.name or settings["name"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("Invalid output set name.")
    robot = describe_robot(settings.get("robot", "g1"))
    destination = ROOT / settings["output_dir"] / robot.name / name
    for motion in motions:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", motion["id"]):
            raise ValueError(f"Invalid motion ID: {motion['id']!r}.")
        if not (ROOT / motion["source"]).is_file():
            raise FileNotFoundError(ROOT / motion["source"])
        output = destination / f"{motion['id']}.npz"
        if output.exists() and not args.overwrite:
            raise FileExistsError(f"{output} already exists. Use --overwrite.")

    checkout = ROOT / config["checkout"]
    python = checkout / ".venv/bin/python"
    package = checkout / "src/holosoma_retargeting/holosoma_retargeting"
    source_xml = package / "models/g1/g1_29dof.xml"
    lafan = ROOT / settings["lafan_checkout"]
    for path in (python, source_xml, lafan / "lafan1/extract.py"):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. See the G1 preparation in README."
            )
    revision = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != config["revision"]:
        raise ValueError(f"Expected Holosoma {config['revision']}, found {revision}.")
    if subprocess.check_output(
        ["git", "-C", str(checkout), "status", "--porcelain", "-uno"], text=True
    ).strip():
        raise ValueError(
            "Holosoma has tracked changes. Use the version in the manifest."
        )

    matched_xml = (
        match_foot_collisions(source_xml, robot)
        if args.match_foot_geometry or robot.name == "g1_23"
        else None
    )
    source_model_bytes = (
        matched_xml.encode() if matched_xml is not None else source_xml.read_bytes()
    )
    metadata = {
        "robot": robot.name,
        "model_sha256": robot.fingerprint(),
        "retargeter": "omniretarget",
        "holosoma_revision": revision,
        "source_model_sha256": hashlib.sha256(source_model_bytes).hexdigest(),
        "ground_range_m": config["ground_range_m"],
        "foot_sticking_tolerance_m": config["foot_sticking_tolerance_m"],
        "output_fps": settings["output_fps"],
    }
    if matched_xml is not None:
        metadata["foot_geometry"] = "mjlab"
    if args.frames:
        metadata["frame_range"] = args.frames
    if foot_lock is not None:
        metadata["foot_lock"] = foot_lock
    check_preparation(destination, metadata)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "preparation.json").write_text(json.dumps(metadata, indent=2) + "\n")
    raw_dir = destination / "omniretarget"
    raw_dir.mkdir(exist_ok=True)
    model_args = []
    if matched_xml is not None:
        model_dir = raw_dir / "model"
        model_dir.mkdir(exist_ok=True)
        urdf = source_xml.with_suffix(".urdf")
        assets = source_xml.parent / "assets"
        link = model_dir / "assets"
        if not link.is_symlink():
            link.symlink_to(assets, target_is_directory=True)
        elif link.resolve() != assets.resolve():
            raise ValueError(f"{link} points to a different asset directory.")
        if robot.name == "g1_23":
            tree = ET.parse(urdf)
            for joint in tree.getroot().findall("joint"):
                if joint.get("name") in G1_23_FIXED:
                    joint.set("type", "fixed")
                    for child in list(joint):
                        if child.tag in ("axis", "limit", "dynamics"):
                            joint.remove(child)
            urdf = model_dir / "g1_23dof.urdf"
            if urdf.is_symlink():
                raise ValueError(f"Expected a generated file at {urdf}.")
            tree.write(urdf, encoding="utf-8", xml_declaration=True)
        else:
            link = model_dir / urdf.name
            if not link.exists():
                link.symlink_to(urdf)
            elif link.resolve() != urdf.resolve():
                raise ValueError(f"{link} points to a different source model.")
            urdf = link
        source_xml = urdf.with_suffix(".xml")
        if source_xml.is_symlink():
            raise ValueError(f"Expected a generated file at {source_xml}.")
        source_xml.write_text(matched_xml)
        model_args = ["--robot-config.robot-urdf-file", str(model_dir / urdf.name)]
    source_model = mujoco.MjModel.from_xml_path(str(source_xml))
    for entry in motions:
        motion_id = entry["id"]
        source = ROOT / entry["source"]
        with TemporaryDirectory(dir=destination) as directory:
            work = Path(directory)
            (work / f"{motion_id}.bvh").symlink_to(source)
            subprocess.run(
                [
                    str(python),
                    "data_utils/extract_global_positions.py",
                    "--input-dir",
                    str(work),
                    "--output-dir",
                    str(work),
                ],
                cwd=package,
                env={**os.environ, "PYTHONPATH": str(lafan)},
                check=True,
            )
            positions = work / f"{motion_id}.npy"
            bounds = args.frames or entry.get("frames")
            if bounds is not None:
                data = np.load(positions, allow_pickle=False)
                start, stop = bounds
                if not 0 <= start < stop <= len(data) or stop - start < 2:
                    raise ValueError(f"Invalid frame range {bounds} for {motion_id}.")
                np.save(positions, data[start:stop])
            lock_args = []
            if foot_lock is not None:
                frame_count = np.load(
                    positions, mmap_mode="r", allow_pickle=False
                ).shape[0]
                lock_args = foot_lock_arguments(foot_lock, frame_count)
            subprocess.run(
                [
                    str(python),
                    str(ROOT / "scripts/omni_g1_23.py")
                    if robot.name == "g1_23"
                    else "examples/robot_retarget.py",
                    "--data-path",
                    str(work),
                    "--task-type",
                    "robot_only",
                    "--task-name",
                    motion_id,
                    "--data-format",
                    "lafan",
                    "--robot",
                    "g1",
                    *model_args,
                    "--task-config.ground-range",
                    *(str(value) for value in config["ground_range_m"]),
                    "--retargeter.foot-sticking-tolerance",
                    str(config["foot_sticking_tolerance_m"]),
                    *lock_args,
                    "--save-dir",
                    str(work),
                ],
                cwd=package,
                check=True,
            )
            raw = work / f"{motion_id}.npz"
            motion = load_mujoco_qpos(raw, source_model, robot)
            raw_output = raw_dir / raw.name
            motion.metadata.update(
                {
                    "retargeter": "omniretarget",
                    "foot_geometry": metadata.get("foot_geometry", "holosoma"),
                    "holosoma_revision": revision,
                    "source_model_sha256": metadata["source_model_sha256"],
                    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                    "source_frame_range": str(bounds or [0, len(motion)]),
                    "robot_model_sha256": metadata["model_sha256"],
                    "omniretarget_file": raw_output.relative_to(ROOT).as_posix(),
                }
            )
            exported = work / "exported.npz"
            export_mjlab_motion(motion, robot, exported, fps=settings["output_fps"])
            raw.replace(raw_output)
            exported.replace(destination / raw.name)
        write_motion_manifest(destination, [entry])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "experiments/acp_stage1/lafan1.toml"
    )
    parser.add_argument("--motion", nargs="+")
    parser.add_argument("--frames", nargs=2, type=int, metavar=("START", "STOP"))
    parser.add_argument("--name")
    parser.add_argument(
        "--match-foot-geometry",
        action="store_true",
        help="Use the mjlab foot collision shapes in a generated OmniRetarget model.",
    )
    parser.add_argument(
        "--foot-lock",
        type=Path,
        help="TOML settings for OmniRetarget's foot lock in cropped frame coordinates.",
    )
    parser.add_argument("--overwrite", action="store_true")
    try:
        prepare(parser.parse_args())
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
