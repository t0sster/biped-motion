import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from importlib.metadata import version
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONVERTER_OUTPUT = Path("/tmp/motion.npz")


def load_manifest(path: Path, selected_ids: list[str] | None) -> tuple[dict, list]:
    with path.open("rb") as stream:
        manifest = tomllib.load(stream)
    if manifest["dataset"]["robot"] != "unitree_g1":
        raise ValueError("mjlab's csv_to_npz converter targets Unitree G1.")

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


def prepare_motion(manifest: dict, motion: dict, output_dir: Path) -> None:
    settings = conversion_settings(manifest, motion)
    source = (PROJECT_ROOT / motion["source"]).resolve()
    command = [
        sys.executable,
        "-m",
        "mjlab.scripts.csv_to_npz",
        "--input-file",
        str(source),
        "--input-fps",
        str(settings["input_fps"]),
        "--output-fps",
        str(settings["output_fps"]),
        "--output-name",
        motion["id"],
        "--device",
        settings["device"],
        "--render",
        str(settings["render"]),
    ]
    if "line_range" in settings:
        command.extend(["--line-range", str(tuple(settings["line_range"]))])
    child_env = dict(os.environ, WANDB_MODE="disabled")
    paths = output_paths(output_dir, motion["id"])

    with tempfile.TemporaryDirectory(prefix=f".{motion['id']}-", dir=output_dir) as tmp:
        work_dir = Path(tmp)
        subprocess.run(command, cwd=work_dir, env=child_env, check=True)
        if not CONVERTER_OUTPUT.is_file():
            raise FileNotFoundError(f"Converter did not produce {CONVERTER_OUTPUT}")
        if settings["render"] and not (work_dir / "motion.mp4").is_file():
            raise FileNotFoundError("Converter did not produce motion.mp4")

        staged_npz = work_dir / paths[0].name
        shutil.move(CONVERTER_OUTPUT, staged_npz)
        metadata = {
            "dataset": manifest["dataset"],
            "motion": motion,
            "conversion": settings,
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "mjlab_version": version("mjlab"),
        }
        staged_metadata = work_dir / paths[1].name
        staged_metadata.write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )

        staged_npz.replace(paths[0])
        staged_metadata.replace(paths[1])
        if settings["render"]:
            (work_dir / "motion.mp4").replace(paths[2])
        else:
            paths[2].unlink(missing_ok=True)
    print(f"Saved {paths[0]}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "experiments/tracking/motions.toml",
    )
    parser.add_argument("--motion", nargs="+", help="Only convert these motion IDs.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    try:
        manifest, motions = load_manifest(args.manifest, args.motion)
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
        # mjlab 1.6.0 writes a fixed /tmp path; serialize this script's instances.
        with Path("/tmp/mjlab-csv-to-npz.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for index, motion in enumerate(motions, start=1):
                print(f"[{index}/{len(motions)}] {motion['id']}", flush=True)
                prepare_motion(manifest, motion, output_dir)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Preparation failed: {error}\n")


if __name__ == "__main__":
    main()
