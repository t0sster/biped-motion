import argparse
import json
import os
import tempfile
import tomllib
from collections import defaultdict
from pathlib import Path

import numpy as np
from prepare_references import write_motion_manifest

from biped_motion.motion.mjlab import load_mjlab_reference
from biped_motion.retargeting.contacts import (
    FLOOR_GEOM,
    G1_CONTACT_BODIES,
    FlatContactLabeler,
)
from biped_motion.robots.description import describe_robot


def plot_foot_support(output: Path, clips: list[tuple[str, float, np.ndarray]]) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    supported_color = "#227c77"
    gap_color = "#c44f24"
    figure = Figure(
        figsize=(12, max(2.8, 1.8 + 0.43 * len(clips))), layout="constrained"
    )
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    labels = []
    for row, (name, fps, support) in enumerate(clips):
        span = (row - 0.31, 0.62)
        missing = ~support
        edges = np.flatnonzero(np.diff(np.r_[False, missing, False]))
        gaps = [
            (start / fps, (stop - start) / fps) for start, stop in edges.reshape(-1, 2)
        ]
        axes.broken_barh([(0, support.size / fps)], span, facecolors=supported_color)
        axes.broken_barh(gaps, span, facecolors=gap_color)
        labels.append(f"{name}  ({missing.mean():.1%})")
    axes.set_yticks(range(len(clips)), labels)
    axes.invert_yaxis()
    axes.set_xlim(0, max(support.size / fps for _, fps, support in clips))
    axes.set_xlabel("Time from clip start (s)")
    axes.set_title("Foot contact labels by clip")
    axes.grid(axis="x", alpha=0.25)
    axes.tick_params(axis="y", length=0)
    axes.legend(
        handles=[
            Patch(facecolor=supported_color, label="At least one foot labelled"),
            Patch(facecolor=gap_color, label="Neither foot labelled"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.12),
        ncols=2,
        frameon=False,
    )
    figure.savefig(output, dpi=160)
    print(f"Foot support plot: {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "references", type=Path, nargs="+", help="Exported G1 mjlab NPZs."
    )
    parser.add_argument("--tolerance-m", type=float, default=0.005)
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Save a foot support timeline beside the labels.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    destinations = [path.parent / "contacts" / path.name for path in args.references]
    for source, destination in zip(args.references, destinations, strict=True):
        if not source.is_file():
            parser.error(f"Missing reference {source}.")
        if destination.exists() and not args.overwrite:
            parser.error(
                f"{destination} already exists. Use --overwrite to replace it."
            )

    labelers = {}
    manifests = defaultdict(list)
    plot_rows = defaultdict(list)
    for source, destination in zip(args.references, destinations, strict=True):
        with np.load(source, allow_pickle=False) as data:
            name = json.loads(data["metadata"].item()).get("robot", "g1_29_s")
        if name != "g1_29_s":
            parser.error(f"Unsupported contact model {name}")
        if name not in labelers:
            robot = describe_robot(name)
            labelers[name] = (
                robot,
                FlatContactLabeler(
                    robot,
                    G1_CONTACT_BODIES,
                    args.tolerance_m,
                ),
            )
        robot, labeler = labelers[name]
        motion = load_mjlab_reference(source, robot)
        positions, distances = labeler.label(motion)
        flags = np.isfinite(distances)
        with np.load(source, allow_pickle=False) as data:
            arrays = dict(data)
        arrays.update(
            contact_body_names=np.asarray(labeler.body_names),
            contacts=flags,
            contact_positions_w=positions,
            contact_distances_m=distances,
            contact_surface=FLOOR_GEOM,
            metadata=json.dumps(
                {**motion.metadata, "contact_tolerance_m": args.tolerance_m}
            ),
        )

        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
            temporary = Path(directory) / destination.name
            np.savez_compressed(temporary, **arrays)
            if args.overwrite:
                temporary.replace(destination)
            else:
                os.link(temporary, destination)

        source_manifest = source.parent / "motions.toml"
        if source_manifest.exists():
            with source_manifest.open("rb") as stream:
                manifests[destination.parent].extend(
                    m for m in tomllib.load(stream)["motions"] if m["id"] == source.stem
                )
        onsets = flags & ~np.vstack((np.zeros_like(flags[:1]), flags[:-1]))
        foot_support = flags[:, :2].any(axis=1)
        if args.plot:
            fps = float(arrays["fps"].item())
            plot_rows[destination.parent].append((source.stem, fps, foot_support))
        print(
            f"{destination}: {len(motion)} frames, new supports "
            f"L={onsets[:, 0].sum()} R={onsets[:, 1].sum()}, "
            f"no foot support {(~foot_support).mean():.1%}"
        )
    for directory, entries in manifests.items():
        write_motion_manifest(directory.resolve(), entries)
    for directory, rows in plot_rows.items():
        plot_foot_support(directory / "foot_support.png", rows)


if __name__ == "__main__":
    main()
