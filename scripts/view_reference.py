import argparse
import json
from pathlib import Path

import numpy as np

from biped_motion.motion.io import load_human_motion, load_robot_motion, motion_kind
from biped_motion.motion.mjlab import load_mjlab_reference
from biped_motion.retargeting.viewer import RetargetingViewer, make_viewer_frames
from biped_motion.robots.description import ROBOT_NAMES, describe_robot

ROOT = Path(__file__).resolve().parents[1]


def find_human_motion(motion):
    recorded = motion.metadata.get("human_motion_file")
    if recorded and (ROOT / str(recorded)).is_file():
        return ROOT / str(recorded)
    source_hash = motion.metadata.get("source_sha256")
    if not source_hash:
        return None
    matches = []
    for candidate in (ROOT / "data/interim/human").glob("*.npz"):
        with np.load(candidate, allow_pickle=False) as data:
            metadata = json.loads(data["metadata"].item())
        if metadata.get("source_sha256") == source_hash and metadata.get(
            "smplx_model_sha256"
        ) == motion.metadata.get("smplx_model_sha256"):
            matches.append(candidate)
    if len(matches) != 1:
        raise ValueError(
            "Cannot uniquely identify cached human motion; pass --human-motion explicitly."
        )
    return matches[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path, help="RobotMotion or exported mjlab NPZ.")
    parser.add_argument("--robot", choices=(*ROBOT_NAMES, "g1_23"), required=True)
    human_group = parser.add_mutually_exclusive_group()
    human_group.add_argument("--human-motion", type=Path)
    human_group.add_argument("--no-human", action="store_true")
    parser.add_argument("--human-offset", nargs=3, type=float, default=(0.0, 0.7, 0.0))
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args()
    robot = describe_robot(args.robot)
    contact_points = None
    if motion_kind(args.input) == "robot_motion":
        motion = load_robot_motion(args.input)
    else:
        motion = load_mjlab_reference(args.input, robot)
        with np.load(args.input, allow_pickle=False) as data:
            if "contact_positions_w" in data:
                contact_points = data["contact_positions_w"]
    if contact_points is not None:
        print(f"Frames with contact: {motion.contacts.any(axis=1).sum()}/{len(motion)}")
    if motion.joint_names != robot.joint_names:
        parser.error("Motion joint ordering does not match the selected robot.")
    human = None
    offset = np.asarray(args.human_offset, dtype=float)
    if not args.no_human:
        human_path = args.human_motion or find_human_motion(motion)
        if human_path is not None:
            human = load_human_motion(human_path)
            root_name = (
                "pelvis" if "pelvis" in human.joint_names else human.joint_names[0]
            )
            index = human.joint_names.index(root_name)
            offset[:2] += (
                motion.root_positions[0, :2] - human.joint_positions[0, index, :2]
            )
            print(f"Human source: {human_path}")
    frames = make_viewer_frames(motion, human, contact_points=contact_points)
    RetargetingViewer(
        robot.scene_spec(), robot.root_body_name, human_offset=tuple(offset)
    ).show(frames, playback_speed=args.speed)


if __name__ == "__main__":
    main()
