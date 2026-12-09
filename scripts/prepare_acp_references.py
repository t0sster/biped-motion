import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import tomllib
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
from prepare_references import check_preparation, write_motion_manifest
from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn

from biped_motion.motion.mjlab import export_mjlab_motion, load_mujoco_qpos
from biped_motion.robots.description import describe_robot
from biped_motion.robots.g1 import G1_SPHEREHAND_FILE

ROOT = Path(__file__).resolve().parents[1]
SOLVER_PROGRESS = re.compile(r"^\s*\d+%\|.*\|\s*(\d+)/(\d+)\s*\[")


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


def run_clip_command(command, *, cwd, env, log, update):
    if log is None:
        subprocess.run(command, cwd=cwd, env=env, check=True)
        return
    with (
        log.open("a", encoding="utf-8") as stream,
        subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        ) as child,
    ):
        for line in child.stdout:
            match = SOLVER_PROGRESS.match(line)
            if match:
                update(*(int(value) for value in match.groups()))
            else:
                stream.write(line)
                stream.flush()
        if child.wait():
            raise ValueError(
                f"{Path(command[1]).name} exited with code {child.returncode}; see {log}"
            )


def process_clips(entries, workers, process, keep_going):
    failed = []
    remaining = iter(entries)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        active = {
            pool.submit(process, entry, slot): (entry, slot)
            for slot, entry in enumerate(islice(remaining, workers))
        }
        while active:
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            first_error = None
            slots = []
            for future in done:
                entry, slot = active.pop(future)
                slots.append(slot)
                try:
                    future.result()
                except (OSError, ValueError, subprocess.CalledProcessError) as error:
                    motion_id = entry["id"]
                    print(f"{motion_id}: {error}", file=sys.stderr)
                    failed.append(motion_id)
                    if first_error is None:
                        first_error = error
            if first_error is not None and not keep_going:
                raise first_error
            for slot, entry in zip(slots, remaining, strict=False):
                active[pool.submit(process, entry, slot)] = (entry, slot)
    if failed:
        raise ValueError(f"{len(failed)} clip(s) failed: {', '.join(sorted(failed))}")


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
    robot = describe_robot("g1_29_s")
    destination = ROOT / settings["output_dir"] / robot.name / name
    for motion in motions:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", motion["id"]):
            raise ValueError(f"Invalid motion ID: {motion['id']!r}.")
        if not (ROOT / motion["source"]).is_file():
            raise FileNotFoundError(ROOT / motion["source"])

    checkout = ROOT / config["checkout"]
    python = checkout / ".venv/bin/python"
    package = checkout / "src/holosoma_retargeting/holosoma_retargeting"
    source_xml = package / "models/g1" / G1_SPHEREHAND_FILE
    if source_xml.resolve() != robot.mjcf_path:
        raise ValueError(
            "Use the same Holosoma checkout for retargeting and simulation."
        )
    source_urdf = source_xml.with_suffix(".urdf")
    lafan = ROOT / settings["lafan_checkout"]
    for path in (python, source_xml, source_urdf, lafan / "lafan1/extract.py"):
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

    metadata = {
        "robot": robot.name,
        "model_sha256": robot.fingerprint(),
        "retargeter": "omniretarget",
        "holosoma_revision": revision,
        "source_model_sha256": hashlib.sha256(source_xml.read_bytes()).hexdigest(),
        "ground_range_m": config["ground_range_m"],
        "foot_sticking_tolerance_m": config["foot_sticking_tolerance_m"],
        "output_fps": settings["output_fps"],
    }
    if args.frames:
        metadata["frame_range"] = args.frames
    if foot_lock is not None:
        metadata["foot_lock"] = foot_lock
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (destination.parent / f".{destination.name}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(
                f"Another preparation is writing {destination}."
            ) from error
        check_preparation(destination, metadata)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "preparation.json").write_text(
            json.dumps(metadata, indent=2) + "\n"
        )
        raw_dir = destination / "omniretarget"
        raw_dir.mkdir(exist_ok=True)
        source_model = mujoco.MjModel.from_xml_path(str(source_xml))
        child_env = os.environ.copy()
        if args.workers > 1:
            for variable in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            ):
                child_env[variable] = "1"

        def export_clip(entry, log, update, status):
            motion_id = entry["id"]
            source = ROOT / entry["source"]
            with TemporaryDirectory(dir=destination) as directory:
                work = Path(directory)
                (work / f"{motion_id}.bvh").symlink_to(source)
                run_clip_command(
                    [
                        str(python),
                        "data_utils/extract_global_positions.py",
                        "--input-dir",
                        str(work),
                        "--output-dir",
                        str(work),
                    ],
                    cwd=package,
                    env={**child_env, "PYTHONPATH": str(lafan)},
                    log=log,
                    update=update,
                )
                positions = work / f"{motion_id}.npy"
                bounds = args.frames or entry.get("frames")
                if bounds is not None:
                    data = np.load(positions, allow_pickle=False)
                    start, stop = bounds
                    if not 0 <= start < stop <= len(data) or stop - start < 2:
                        raise ValueError(
                            f"Invalid frame range {bounds} for {motion_id}."
                        )
                    np.save(positions, data[start:stop])
                status("Solving")
                lock_args = []
                if foot_lock is not None:
                    frame_count = np.load(
                        positions, mmap_mode="r", allow_pickle=False
                    ).shape[0]
                    lock_args = foot_lock_arguments(foot_lock, frame_count)
                run_clip_command(
                    [
                        str(python),
                        str(ROOT / "scripts/omni_g1_spherehand.py"),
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
                        "--robot-config.robot-urdf-file",
                        str(source_urdf),
                        "--task-config.ground-range",
                        *(str(value) for value in config["ground_range_m"]),
                        "--retargeter.foot-sticking-tolerance",
                        str(config["foot_sticking_tolerance_m"]),
                        *lock_args,
                        "--save-dir",
                        str(work),
                    ],
                    cwd=package,
                    env=child_env,
                    log=log,
                    update=update,
                )
                status("Exporting")
                raw = work / f"{motion_id}.npz"
                motion = load_mujoco_qpos(raw, source_model, robot)
                raw_output = raw_dir / raw.name
                motion.metadata.update(
                    {
                        "retargeter": "omniretarget",
                        "foot_geometry": "holosoma",
                        "holosoma_revision": revision,
                        "source_model_sha256": metadata["source_model_sha256"],
                        "source_sha256": hashlib.sha256(
                            source.read_bytes()
                        ).hexdigest(),
                        "source_frame_range": str(bounds or [0, len(motion)]),
                        "robot_model_sha256": metadata["model_sha256"],
                        "omniretarget_file": raw_output.relative_to(ROOT).as_posix(),
                    }
                )
                exported = work / "exported.npz"
                export_mjlab_motion(motion, robot, exported, fps=settings["output_fps"])
                raw.replace(raw_output)
                exported.replace(destination / raw.name)

        pending = []
        for entry in motions:
            output = destination / f"{entry['id']}.npz"
            if output.exists() and args.skip_existing:
                continue
            if output.exists() and not args.overwrite:
                raise FileExistsError(
                    f"{output} already exists. Use --overwrite or --skip-existing."
                )
            pending.append(entry)
        parallel = args.workers > 1 and len(pending) > 1
        console = Console(stderr=True)
        live = (
            parallel
            and console.is_terminal
            and console.height > min(args.workers, len(pending)) + 2
        )
        progress = Progress(
            TextColumn("{task.description}", markup=False),
            BarColumn(),
            TextColumn("{task.fields[status]}", markup=False),
            console=console,
            transient=True,
            disable=not live,
        )
        tasks = (
            [
                progress.add_task("Idle", status="", total=1)
                for _ in range(min(args.workers, len(pending)))
            ]
            if live
            else []
        )
        log_dir = destination / "retarget_logs"
        if parallel:
            log_dir.mkdir(exist_ok=True)

        def process(entry, slot):
            motion_id = entry["id"]
            log = log_dir / f"{motion_id}.log" if parallel else None
            if log is not None:
                log.write_text("")

            def status(label):
                if live:
                    progress.update(tasks[slot], description=motion_id, status=label)

            def update(current, total):
                if live:
                    progress.update(
                        tasks[slot],
                        completed=current,
                        total=total,
                        status=f"{current}/{total} frames",
                    )

            if live:
                progress.reset(
                    tasks[slot],
                    description=motion_id,
                    total=None,
                    status="Extracting BVH",
                )
            try:
                export_clip(entry, log, update, status)
            except Exception:
                status("Failed")
                raise
            if live:
                progress.update(tasks[slot], completed=1, total=1, status="Saved")
            elif parallel:
                print(f"{motion_id}: saved", flush=True)

        try:
            with progress:
                process_clips(pending, args.workers, process, args.keep_going)
        finally:
            prepared = [
                entry
                for entry in motions
                if (destination / f"{entry['id']}.npz").is_file()
            ]
            if prepared:
                write_motion_manifest(destination, prepared)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "experiments/acp_stage1/g1_29_s.toml"
    )
    parser.add_argument("--motion", nargs="+")
    parser.add_argument(
        "--workers", type=int, default=1, help="Maximum concurrent clip solvers."
    )
    parser.add_argument("--frames", nargs=2, type=int, metavar=("START", "STOP"))
    parser.add_argument("--name")
    parser.add_argument(
        "--foot-lock",
        type=Path,
        help="TOML settings for OmniRetarget's foot lock in cropped frame coordinates.",
    )
    existing = parser.add_mutually_exclusive_group()
    existing.add_argument("--overwrite", action="store_true")
    existing.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--keep-going", action="store_true", help="Continue after a clip fails."
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1.")
    try:
        prepare(args)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
