import argparse
from pathlib import Path

from biped_motion.motion.io import load_robot_motion
from biped_motion.motion.mjlab import export_mjlab_motion, load_robot_csv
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
    parser.add_argument("--joint-names", nargs="+")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        parser.error("Output already exists; use --overwrite.")
    robot = describe_robot(args.robot)
    if args.input.suffix.lower() == ".csv":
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
