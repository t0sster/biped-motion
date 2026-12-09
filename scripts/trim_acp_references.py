import argparse
import json
import re
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FRAME_FIELDS = (
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
    "contacts",
    "contact_positions_w",
    "contact_distances_m",
)


def trim(source: Path, output: Path, start_s: float, stop_s: float) -> None:
    with np.load(source, allow_pickle=False) as data:
        fps = float(data["fps"].item())
        if not np.isfinite([fps, start_s, stop_s]).all() or fps <= 0:
            raise ValueError(f"{source}: invalid FPS or trim interval.")
        start, stop = round(start_s * fps), round(stop_s * fps)
        count = len(data["joint_pos"])
        if not 0 <= start < stop <= count or stop - start < 2:
            raise ValueError(f"{source}: invalid frame interval [{start}, {stop}).")
        arrays = dict(data)
    for field in FRAME_FIELDS:
        if arrays[field].shape[0] != count:
            raise ValueError(f"{source}: {field} is not aligned with the poses.")
        arrays[field] = arrays[field][start:stop]
    metadata = json.loads(arrays["metadata"].item())
    metadata.update(
        trimmed_reference=source.relative_to(ROOT).as_posix(),
        trim_frames=[start, stop],
    )
    arrays["metadata"] = json.dumps(metadata)
    with TemporaryDirectory(dir=output.parent) as work:
        staged = Path(work) / output.name
        np.savez_compressed(staged, **arrays)
        staged.replace(output)
    print(f"{output}: {stop - start} frames ({(stop - start) / fps:g} s)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Trim labelled ACP references by time."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "experiments/acp_stage1/lafan_trims.toml",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        config = tomllib.loads(args.manifest.read_text())
        source_dir = (ROOT / config["source_dir"]).resolve()
        output_dir = (ROOT / config["output_dir"]).resolve()
        if source_dir == output_dir:
            raise ValueError("Use a separate output directory for trimmed clips.")
        for name in config["clips"]:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
                raise ValueError(f"Invalid clip ID {name!r}.")
            path = output_dir / f"{name}.npz"
            if path.exists() and not args.overwrite:
                raise FileExistsError(f"{path} exists. Use --overwrite.")
        output_dir.mkdir(parents=True, exist_ok=True)
        for name, (start, stop) in config["clips"].items():
            filename = f"{name}.npz"
            trim(source_dir / filename, output_dir / filename, start, stop)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
