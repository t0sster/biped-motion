import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from biped_motion.motion.mjlab import load_mjlab_reference
from biped_motion.retargeting.contacts import (
    FLOOR_GEOM,
    G1_CONTACT_BODIES,
    FlatContactLabeler,
)
from biped_motion.robots.description import describe_robot


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "references", type=Path, nargs="+", help="Exported G1 mjlab NPZs."
    )
    parser.add_argument("--tolerance-m", type=float, default=0.005)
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

    robot = describe_robot("g1")
    labeler = FlatContactLabeler(robot, G1_CONTACT_BODIES, args.tolerance_m)
    for source, destination in zip(args.references, destinations, strict=True):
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

        onsets = flags & ~np.vstack((np.zeros_like(flags[:1]), flags[:-1]))
        print(
            f"{destination}: {len(motion)} frames, new supports "
            f"L={onsets[:, 0].sum()} R={onsets[:, 1].sum()}, "
            f"no foot support {(~flags[:, :2].any(axis=1)).mean():.1%}"
        )


if __name__ == "__main__":
    main()
