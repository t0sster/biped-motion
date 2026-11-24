import argparse
import hashlib
import json
import re
import tomllib
from pathlib import Path

from biped_motion.motion.amass import AmassSmplxSource
from biped_motion.motion.io import (
    load_human_motion,
    save_human_motion,
    save_robot_motion,
)
from biped_motion.motion.lafan import load_lafan1_bvh
from biped_motion.motion.mjlab import export_mjlab_motion
from biped_motion.retargeting.gmr import GMRBackend
from biped_motion.retargeting.pipeline import retarget_motion
from biped_motion.retargeting.validation import analyze_robot_motion
from biped_motion.robots.description import ROBOT_NAMES, describe_robot

ROOT = Path(__file__).resolve().parents[1]


def check_preparation(destination: Path, metadata: dict) -> None:
    path = destination / "preparation.json"
    if path.is_file():
        previous = json.loads(path.read_text())
        changed = [
            key
            for key in sorted(metadata.keys() | previous.keys())
            if previous.get(key) != metadata.get(key)
        ]
        if changed:
            raise ValueError(
                f"Preparation {destination.name!r} has different settings: {', '.join(changed)}. "
                "Choose another --name; --overwrite only replaces compatible motions."
            )
    elif destination.exists() and any(destination.iterdir()):
        raise ValueError(
            f"{destination} lacks preparation.json; choose another --name."
        )


def prepare(
    manifest_path,
    robot_name,
    selected,
    overwrite,
    name=None,
    *,
    flat_support=False,
    frame_range=None,
):
    manifest = tomllib.loads(manifest_path.read_text())
    robot = describe_robot(robot_name)
    settings = manifest["preparation"]
    source_format = settings.get("source_format", "amass_smplx")
    if source_format not in {"amass_smplx", "lafan1_bvh"}:
        raise ValueError(f"Unsupported source format {source_format!r}.")
    if frame_range is not None and (
        source_format != "lafan1_bvh" or not selected or len(selected) != 1 or not name
    ):
        raise ValueError("--frames requires LAFAN1, one --motion and a separate --name.")
    if robot_name not in manifest["retargeting"]:
        choices = ", ".join(manifest["retargeting"])
        raise ValueError(f"Manifest has no profile for {robot_name}. Choose: {choices}.")
    retargeting = manifest["retargeting"][robot_name]
    profile = retargeting["profile"]
    sole_sites = retargeting.get("sole_sites", {}) if flat_support else {}
    if flat_support and not sole_sites:
        raise ValueError(f"{robot_name} has no sole_sites configured for flat support.")
    blend_s = settings.get("flat_support_blend_s", 0.06)
    if profile.startswith("gmr:"):
        import general_motion_retargeting

        profile_path = (
            Path(general_motion_retargeting.__file__).parent
            / "ik_configs"
            / profile[4:]
        )
    else:
        profile_path = ROOT / profile
    profile_hash = hashlib.sha256(profile_path.read_bytes()).hexdigest()
    fps = settings["output_fps"]
    name = name or settings.get("name", "baseline_v1")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError(
            "Preparation name must contain letters, digits, '_', '-' or '.'."
        )
    destination = ROOT / settings["output_dir"] / robot_name / name
    metadata = {
        "robot": robot_name,
        "model_sha256": robot.fingerprint(),
        "profile_sha256": profile_hash,
        "output_fps": fps,
    }
    source_profile = retargeting.get("source_profile", "smplx")
    human_height_m = retargeting.get("human_height_m")
    if source_format == "amass_smplx":
        model_path = ROOT / settings["smplx_model"]
        model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
        metadata["smplx_model_sha256"] = model_hash
        importer = AmassSmplxSource(model_path)
    else:
        metadata.update(
            source_format=source_format,
            source_profile=source_profile,
            human_height_m=human_height_m,
        )
        if frame_range is not None:
            metadata["frame_range"] = list(frame_range)
    if flat_support:
        metadata.update(sole_sites=sole_sites, flat_support_blend_s=blend_s)
    check_preparation(destination, metadata)
    selected = set(selected or ())
    motions = manifest["motions"]
    if selected - {entry["id"] for entry in motions}:
        raise ValueError("Unknown motion IDs.")
    if selected:
        motions = [entry for entry in motions if entry["id"] in selected]
    if flat_support:
        missing = [entry["id"] for entry in motions if "flat_support" not in entry]
        if missing:
            raise ValueError(
                "Add flat_support annotations or select labeled clips with --motion. "
                f"Missing: {', '.join(missing)}."
            )
    for entry in motions:
        path = ROOT / entry["source"]
        if not path.is_file():
            raise FileNotFoundError(path)
        if (destination / f"{entry['id']}.npz").exists() and not overwrite:
            raise FileExistsError(f"{entry['id']} already prepared; use --overwrite.")
    backend = GMRBackend(
        robot,
        profile_path,
        source_profile=source_profile,
        actual_human_height=human_height_m,
        sole_sites=sole_sites,
        flat_support_blend_s=blend_s,
    )
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "preparation.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for entry in motions:
        path = ROOT / entry["source"]
        source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        if source_format == "amass_smplx":
            cache_input = source_hash + model_hash + "amass-v1"
        else:
            bounds = frame_range or entry.get("frames")
            cache_input = f"{source_hash}:lafan1-bvh-v1:{bounds}"
        cache_key = hashlib.sha256(cache_input.encode()).hexdigest()[:12]
        cache = ROOT / settings["human_cache_dir"] / f"{entry['id']}-{cache_key}.npz"
        if cache.is_file():
            human = load_human_motion(cache)
        else:
            if source_format == "amass_smplx":
                human = importer.load(path)
                human.metadata["smplx_model_sha256"] = model_hash
            else:
                human = load_lafan1_bvh(path, bounds)
            human.metadata["source_sha256"] = source_hash
            save_human_motion(cache, human)
        human.metadata["human_motion_file"] = cache.relative_to(ROOT).as_posix()
        if flat_support:
            backend.set_flat_support(entry["flat_support"], human.timestamps_s)
            human.metadata["flat_support"] = json.dumps(entry["flat_support"])
            human.metadata["flat_support_blend_s"] = blend_s
        motion = retarget_motion(backend, human)
        saved_motion = destination / "robot" / f"{entry['id']}.npz"
        save_robot_motion(saved_motion, motion)
        report = analyze_robot_motion(motion, robot).to_dict()
        (destination / f"{entry['id']}.json").write_text(
            json.dumps(
                {
                    "motion": entry,
                    "model_sha256": robot.fingerprint(),
                    "profile_sha256": profile_hash,
                    "source_sha256": source_hash,
                    "quality": report,
                },
                indent=2,
            )
            + "\n"
        )
        export_mjlab_motion(motion, robot, destination / f"{entry['id']}.npz", fps=fps)
        print(f"Prepared {entry['id']}: {len(report['warnings'])} warnings")
    prepared = destination / "motions.toml"
    existing = {}
    if prepared.is_file():
        existing = {
            entry["id"]: entry
            for entry in tomllib.loads(prepared.read_text())["motions"]
        }
    existing.update({entry["id"]: entry for entry in motions})
    lines = [
        "[conversion]",
        f"output_dir = {json.dumps(destination.relative_to(ROOT).as_posix())}",
    ]
    for entry in existing.values():
        lines += [
            "",
            "[[motions]]",
            f"id = {json.dumps(entry['id'])}",
            f"split = {json.dumps(entry['split'])}",
        ]
    prepared.write_text("\n".join(lines) + "\n")
    print(f"Training manifest: {prepared}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "experiments/tracking/humaneva.toml"
    )
    parser.add_argument("--robot", choices=ROBOT_NAMES, default="tinker_v4_head")
    parser.add_argument("--motion", nargs="+")
    parser.add_argument(
        "--name", help="Output set name; overrides preparation.name in the manifest."
    )
    parser.add_argument(
        "--frames", nargs=2, type=int, metavar=("START", "STOP"),
        help="Process a single BVH window using zero-based, stop-exclusive frames.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--flat-support", action="store_true", help="Apply annotated flat-foot support."
    )
    args = parser.parse_args()
    try:
        prepare(
            args.manifest,
            args.robot,
            args.motion,
            args.overwrite,
            name=args.name,
            flat_support=args.flat_support,
            frame_range=args.frames,
        )
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
