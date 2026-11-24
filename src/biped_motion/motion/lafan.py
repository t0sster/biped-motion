from pathlib import Path

import numpy as np

from .models import HumanMotion


def load_lafan1_bvh(
    path: Path, frame_range: tuple[int, int] | None = None
) -> HumanMotion:
    from general_motion_retargeting.utils.lafan1 import load_bvh_file

    frame_time = None
    with path.open(encoding="utf-8") as source:
        for line in source:
            label, separator, value = line.strip().partition(":")
            if separator and label == "Frame Time":
                frame_time = float(value)
                break
    if frame_time is None or not np.isfinite(frame_time) or frame_time <= 0:
        raise ValueError(f"Missing or invalid BVH frame time in {path}.")

    frames, _ = load_bvh_file(str(path))
    start, stop = frame_range or (0, len(frames))
    if not 0 <= start < stop <= len(frames) or stop - start < 2:
        raise ValueError(f"Expected at least two BVH frames within [0, {len(frames)}].")
    frames = frames[start:stop]
    names = tuple(frames[0])
    return HumanMotion(
        timestamps_s=np.arange(len(frames), dtype=float) * frame_time,
        joint_names=names,
        joint_positions=np.asarray(
            [[frame[name][0] for name in names] for frame in frames]
        ),
        joint_orientations=np.asarray(
            [[frame[name][1] for name in names] for frame in frames]
        ),
        metadata={
            "source_format": "lafan1_bvh",
            "source_start_frame": start,
            "source_stop_frame": stop,
        },
    )
