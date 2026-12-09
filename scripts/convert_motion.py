import argparse
from pathlib import Path

import mujoco

from biped_motion.motion.io import load_robot_motion
from biped_motion.motion.mjlab import (
    export_mjlab_motion,
    load_mujoco_qpos,
    load_robot_csv,
)
from biped_motion.robots.description import ROBOT_NAMES, describe_robot


def main():
    parser = argparse.ArgumentParser(
        description="Prepare robot-native motion for mjlab tracking."
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--robot", choices=ROBOT_NAMES, required=True)
    parser.add_argument("--fps", type=float, default=50.0)
    parser.add_argument("--input-fps", type=float)
    parser.add_argument(
        "--omniretarget",
        action="store_true",
        help="Read robot-only qpos from a G1 SphereHand OmniRetarget NPZ.",
    )
    parser.add_argument("--joint-names", nargs="+")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        parser.error("Output already exists; use --overwrite.")
    robot = describe_robot(args.robot)
    if args.omniretarget:
        if args.robot != "g1_29_s" or args.input.suffix.lower() != ".npz":
            parser.error("--omniretarget requires a G1 SphereHand NPZ.")
        source = mujoco.MjModel.from_xml_path(str(robot.mjcf_path))
        motion = load_mujoco_qpos(args.input, source, robot)
        motion.metadata["source_model"] = robot.mjcf_path.name
    elif args.input.suffix.lower() == ".csv":
        if args.input_fps is None or not args.joint_names:
            parser.error("CSV input needs --input-fps and --joint-names in CSV order.")
        motion = load_robot_csv(
            args.input, robot, fps=args.input_fps, joint_names=tuple(args.joint_names)
        )
    else:
        motion = load_robot_motion(args.input)
    export_mjlab_motion(motion, robot, args.output, fps=args.fps)


if __name__ == "__main__":
    main()
