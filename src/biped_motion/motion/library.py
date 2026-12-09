import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class MotionSource:
    name: str
    path: Path


def resolve_motion_sources(
    motion_file: str,
    *,
    root: str = ".",
    split: str = "train",
    motion_ids: tuple[str, ...] = (),
) -> list[MotionSource]:
    root_path = Path(root).resolve()
    path = (root_path / motion_file).resolve()
    if path.suffix == ".npz":
        sources = [MotionSource(path.stem, path)]
    elif path.suffix == ".toml":
        with path.open("rb") as stream:
            manifest = tomllib.load(stream)
        output_dir = root_path / manifest.get("conversion", {}).get("output_dir", ".")
        sources = [
            MotionSource(
                motion["id"],
                (
                    root_path / motion["file"]
                    if "file" in motion
                    else output_dir / f"{motion['id']}.npz"
                ).resolve(),
            )
            for motion in manifest["motions"]
            if not split or motion["split"] == split
        ]
    else:
        raise ValueError(
            "motion_file must be a prepared NPZ or a motions TOML manifest."
        )
    names = [source.name for source in sources]
    if len(names) != len(set(names)):
        raise ValueError("Motion IDs must be unique.")
    if motion_ids:
        missing = set(motion_ids) - set(names)
        if missing:
            raise ValueError(
                f"Motion IDs absent from selected split: {sorted(missing)}"
            )
        sources = [source for source in sources if source.name in motion_ids]
    if not sources:
        raise ValueError(f"No motions selected for split {split!r}.")
    for source in sources:
        if not source.path.is_file():
            raise FileNotFoundError(source.path)
    return sources


class MotionLibrary:
    def __init__(
        self,
        sources: list[MotionSource],
        body_indexes: torch.Tensor,
        *,
        num_joints: int,
        num_bodies: int,
        fps: float,
        device: str,
        joint_names: tuple[str, ...] | None = None,
        body_names: tuple[str, ...] | None = None,
    ) -> None:
        self.sources = sources
        shapes = {
            "joint_pos": (num_joints,),
            "joint_vel": (num_joints,),
            "body_pos_w": (num_bodies, 3),
            "body_quat_w": (num_bodies, 4),
            "body_lin_vel_w": (num_bodies, 3),
            "body_ang_vel_w": (num_bodies, 3),
        }
        chunks: dict[str, list[np.ndarray]] = {name: [] for name in shapes}
        lengths = []
        selected_bodies = body_indexes.cpu().numpy()
        for source in sources:
            with np.load(source.path, allow_pickle=False) as data:
                for field, expected in (
                    ("joint_names", joint_names),
                    ("body_names", body_names),
                ):
                    if (
                        expected is not None
                        and field in data
                        and tuple(data[field].tolist()) != tuple(expected)
                    ):
                        raise ValueError(
                            f"{source.path}: {field} ordering differs from the robot."
                        )
                if "fps" not in data or data["fps"].size != 1:
                    raise ValueError(f"{source.path}: expected a single fps value.")
                if not np.isclose(float(data["fps"].item()), fps):
                    raise ValueError(
                        f"{source.path}: FPS must match controller rate {fps}."
                    )
                frames = data["joint_pos"].shape[0]
                if frames < 2:
                    raise ValueError(
                        f"{source.path}: at least two frames are required."
                    )
                for name, shape in shapes.items():
                    array = data[name]
                    if array.shape != (frames, *shape) or not np.isfinite(array).all():
                        raise ValueError(
                            f"{source.path}: invalid shape or values in {name}."
                        )
                    if name == "body_quat_w" and not np.allclose(
                        np.linalg.norm(array, axis=-1), 1.0, atol=1e-3
                    ):
                        raise ValueError(
                            f"{source.path}: body quaternions must be normalized."
                        )
                    if name.startswith("body_"):
                        array = array[:, selected_bodies]
                    chunks[name].append(array.astype(np.float32, copy=False))
                lengths.append(frames)

        # Concatenation is storage only; commands never advance across clip boundaries.
        for name, arrays in chunks.items():
            setattr(self, name, torch.as_tensor(np.concatenate(arrays), device=device))
        self.lengths = torch.tensor(lengths, dtype=torch.long, device=device)
        self.starts = torch.cumsum(self.lengths, dim=0) - self.lengths
        self.time_step_total = sum(lengths)
        self.fps = fps

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(source.name for source in self.sources)
