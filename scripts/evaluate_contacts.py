import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls


def match_landings(reference, actual, window):
    """Maximize ordered matches, then minimize their total timing error."""
    rows, cols = len(reference), len(actual)
    scores = [[(0, 0.0)] * (cols + 1) for _ in range(rows + 1)]
    choices = np.zeros((rows + 1, cols + 1), dtype=np.int8)
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            candidates = [(scores[i - 1][j], 1), (scores[i][j - 1], 2)]
            delta = abs(reference[i - 1][0] - actual[j - 1][0])
            if delta <= window + 1e-9:
                count, cost = scores[i - 1][j - 1]
                candidates.append(((count + 1, cost - delta), 3))
            scores[i][j], choices[i, j] = max(candidates)
    pairs = {}
    i, j = rows, cols
    while i and j:
        choice = choices[i, j]
        if choice == 3:
            pairs[i - 1] = j - 1
        i -= choice in (1, 3)
        j -= choice in (2, 3)
    return pairs


def report_landings(reference, actual, window, duration, complete):
    pairs = match_landings(reference, actual, window)
    landings = []
    errors = []
    for index, (time, xy) in enumerate(reference):
        row = {"reference_s": time, "reference_xy_m": xy}
        if index in pairs:
            observed, point = actual[pairs[index]]
            error = float(np.linalg.norm(np.subtract(point, xy)) * 100)
            errors.append(error)
            row.update(
                status="matched",
                actual_s=observed,
                actual_xy_m=point,
                timing_error_s=observed - time,
                error_cm=error,
            )
        else:
            row["status"] = (
                "unobserved" if not complete and time + window > duration else "missed"
            )
        landings.append(row)
    for index, (time, xy) in enumerate(actual):
        if index not in pairs.values():
            landings.append({"status": "extra", "actual_s": time, "actual_xy_m": xy})
    return {
        **{
            status: sum(row["status"] == status for row in landings)
            for status in ("matched", "missed", "extra", "unobserved")
        },
        "mean_error_cm": float(np.mean(errors)) if errors else None,
        "landings": landings,
    }


@torch.inference_mode()
def evaluate(args):
    with np.load(args.motion_file, allow_pickle=False) as data:
        names = data["contact_body_names"].tolist()
        bodies = args.foot_bodies or names[:2]
        if len(set(bodies)) != 2 or any(body not in names for body in bodies):
            raise ValueError("Select two distinct labelled feet with --foot-bodies.")
        columns = [names.index(body) for body in bodies]
        flags = data["contacts"][:, columns].astype(bool)
        points = data["contact_positions_w"][:, columns, :2]
        fps = float(data["fps"].item())
    if len(flags) < 2 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Reference needs at least two frames and a positive FPS.")
    if not np.isfinite(points[flags]).all():
        raise ValueError("Active reference contacts must have finite positions.")
    cfg = load_env_cfg(args.task, play=True)
    motion_cfg = cfg.commands["motion"]
    motion_cfg.motion_file = str(args.motion_file.resolve())
    motion_cfg.sampling_mode = "start"
    if hasattr(motion_cfg, "motion_ids"):
        motion_cfg.motion_ids = ()
    cfg.scene.num_envs = 1
    cfg.auto_reset = False
    cfg.seed = args.seed
    slots = 16
    cfg.scene.sensors = (
        *cfg.scene.sensors,
        ContactSensorCfg(
            name="evaluation_feet",
            primary=ContactMatch(
                mode="subtree", pattern=tuple(bodies), entity=motion_cfg.entity_name
            ),
            secondary=ContactMatch(mode="body", pattern=args.ground_body),
            fields=("found", "pos", "force", "normal", "tangent"),
            global_frame=True,
            reduce="maxforce",
            num_slots=slots,
        ),
    )
    agent_cfg = load_rl_cfg(args.task)
    agent_cfg.seed = args.seed
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        if not np.isclose(env.step_dt, 1 / fps):
            raise ValueError("Reference FPS must match the policy control rate.")
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
        runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
        runner.load(
            str(args.checkpoint_file),
            load_cfg={"actor": True},
            strict=True,
            map_location=device,
        )
        policy = runner.get_inference_policy(device=device)
        obs, _ = wrapped.reset()
        sensor = env.scene["evaluation_feet"]
        order = [sensor.primary_names.index(body) for body in bodies]
        origin = env.scene.env_origins[0, :2].cpu().numpy()
        # Foot supports active at reset are inherited from the reference pose.
        previous = flags[0].copy()
        actual = [[], []]
        command = env.command_manager.get_term("motion")
        for step in range(1, len(flags) + 1):
            obs, _, done, _ = wrapped.step(policy(obs))
            contact = sensor.data
            forces = contact.force[0, :, 2].abs().reshape(2, slots)[order].cpu().numpy()
            found = contact.found[0].reshape(2, slots)[order].cpu().numpy() > 0
            xy = contact.pos[0, :, :2].reshape(2, slots, 2)[order].cpu().numpy()
            active = (forces * found).sum(axis=1) > 1.0
            for foot in np.flatnonzero(active & ~previous):
                point = xy[foot, found[foot]].mean(axis=0) - origin
                actual[foot].append((step / fps, point.tolist()))
            previous = active
            if done.item():
                break
        manager = env.termination_manager
        reasons = [
            name for name in manager.active_terms if manager.get_term(name)[0].item()
        ]
        frame = int(command.time_steps[0].item())
        complete = frame == len(flags) - 1 and not set(reasons) - {"motion_end"}
    finally:
        env.close()

    feet = {}
    for foot, body in enumerate(bodies):
        onsets = np.flatnonzero(flags[1:, foot] & ~flags[:-1, foot]) + 1
        reference = [(i / fps, points[i, foot].tolist()) for i in onsets]
        feet[body] = report_landings(
            reference, actual[foot], args.match_window_s, step / fps, complete
        )
    return {
        "task": args.task,
        "checkpoint": str(args.checkpoint_file),
        "motion": str(args.motion_file),
        "seed": args.seed,
        "duration_s": step / fps,
        "reference_progress_pct": 100 * frame / (len(flags) - 1),
        "completed": complete,
        "termination_terms": reasons,
        "match_window_s": args.match_window_s,
        "feet": feet,
    }


def plot_report(report, output):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(13, 9), layout="constrained")
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(3, 2, width_ratios=(1, 1.35))
    map_ax = figure.add_subplot(grid[:, 0])
    timeline = figure.add_subplot(grid[0, 1])
    spatial = figure.add_subplot(grid[1, 1], sharex=timeline)
    timing = figure.add_subplot(grid[2, 1], sharex=timeline)
    colors = ("#1f77b4", "#ce641d")
    styles = {
        "matched": ("o", "Matched"),
        "missed": ("x", "Missed"),
        "extra": ("+", "Extra"),
        "unobserved": ("|", "Outside observed window"),
    }
    labels = []
    legend = {}
    errors_plotted = False
    for index, ((body, metrics), color) in enumerate(
        zip(report["feet"].items(), colors, strict=True)
    ):
        ref_lane, actual_lane = 3 * index + 1, 3 * index
        labels.extend([(actual_lane, f"{body} · sim"), (ref_lane, f"{body} · ref")])
        rows = metrics["landings"]
        for key, marker, label in (
            ("reference", "o", "Reference"),
            ("actual", "^", "Simulation"),
        ):
            points = [row[f"{key}_xy_m"] for row in rows if f"{key}_xy_m" in row]
            if points:
                map_ax.scatter(
                    *np.array(points).T,
                    marker=marker,
                    s=40,
                    color=color,
                    facecolors="none" if key == "reference" else color,
                    label=f"{body} · {label}",
                )
        for status, (marker, label) in styles.items():
            for key, lane in (("reference", ref_lane), ("actual", actual_lane)):
                times = [
                    row[f"{key}_s"]
                    for row in rows
                    if row["status"] == status and f"{key}_s" in row
                ]
                if times:
                    artist = timeline.scatter(
                        times, [lane] * len(times), marker=marker, color=color, s=42
                    )
                    legend.setdefault(label, artist)
        matched = [row for row in rows if row["status"] == "matched"]
        if matched:
            errors_plotted = True
            for row in matched:
                map_ax.plot(
                    *np.array([row["reference_xy_m"], row["actual_xy_m"]]).T,
                    color=color,
                    alpha=0.35,
                    linewidth=1,
                )
                timeline.plot(
                    [row["reference_s"], row["actual_s"]],
                    [ref_lane, actual_lane],
                    color=color,
                    alpha=0.35,
                    linewidth=1,
                )
            times = [row["reference_s"] for row in matched]
            spatial.plot(
                times,
                [row["error_cm"] for row in matched],
                "o-",
                color=color,
                label=body,
            )
            timing.plot(
                times,
                [row["timing_error_s"] * 1000 for row in matched],
                "o-",
                color=color,
            )
    map_ax.set(title="Landing locations", xlabel="World X (m)", ylabel="World Y (m)")
    map_ax.set_aspect("equal", adjustable="datalim")
    if map_ax.collections:
        map_ax.legend(loc="upper left", fontsize=7)
    timeline.set_title("Landing events")
    timeline.set_yticks(
        [lane for lane, _ in labels], [label for _, label in labels], fontsize=8
    )
    if legend:
        timeline.legend(legend.values(), legend.keys(), fontsize=7, loc="best")
    spatial.set_ylabel("XY error (cm)")
    spatial.set_ylim(bottom=0)
    timing.set(
        xlabel="Time from clip start (s)", ylabel="Timing error (ms)\npositive = late"
    )
    timing.axhline(0, color="0.4", linewidth=1)
    if not errors_plotted:
        for axis in (spatial, timing):
            axis.text(
                0.5,
                0.5,
                "No matched landings",
                transform=axis.transAxes,
                ha="center",
                va="center",
            )
    end = report["duration_s"]
    for axis in (timeline, spatial, timing):
        axis.axvline(end, color="0.5", linestyle=":", linewidth=1)
        axis.grid(axis="x", alpha=0.2)
    for axis in (timeline, spatial):
        axis.tick_params(labelbottom=False)
    map_ax.grid(alpha=0.2)
    sums = {
        status: sum(foot[status] for foot in report["feet"].values())
        for status in styles
    }
    end_reason = ", ".join(report["termination_terms"]) or "rollout limit"
    figure.suptitle(
        f"{Path(report['motion']).stem} · {Path(report['checkpoint']).stem}\n"
        f"{report['reference_progress_pct']:.1f}% clip · {end:.2f} s · {end_reason} · "
        f"matching ±{report['match_window_s']:.2f} s\n"
        + " · ".join(f"{count} {status}" for status, count in sums.items()),
        fontsize=12,
    )
    figure.savefig(output, dpi=160)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a checkpoint on one labelled flat-ground clip."
    )
    parser.add_argument("--task", default="ACP-Stage1-Flat-G1-29-S-v0")
    parser.add_argument("--checkpoint-file", type=Path)
    parser.add_argument("--motion-file", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--plot", action="store_true", help="Save a PNG beside the JSON."
    )
    parser.add_argument(
        "--from-report",
        type=Path,
        help="Plot an existing JSON without running a rollout.",
    )
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--foot-bodies",
        nargs=2,
        help="Foot body names. Defaults to the first two labels in the NPZ.",
    )
    parser.add_argument("--ground-body", default="terrain")
    parser.add_argument("--match-window-s", type=float, default=0.25)
    args = parser.parse_args()
    if args.from_report:
        if any((args.checkpoint_file, args.motion_file, args.output)):
            parser.error("--from-report is a standalone plotting mode.")
        plot_file = args.from_report.with_suffix(".png")
        plot_report(json.loads(args.from_report.read_text()), plot_file)
        print(plot_file)
        return
    if not all((args.checkpoint_file, args.motion_file, args.output)):
        parser.error(
            "A rollout requires --checkpoint-file, --motion-file and --output."
        )
    if args.plot and args.output.suffix.lower() == ".png":
        parser.error("Use a JSON path for --output.")
    if not np.isfinite(args.match_window_s) or args.match_window_s < 0:
        parser.error("--match-window-s must be finite and nonnegative")
    for path in (args.checkpoint_file, args.motion_file):
        if not path.is_file():
            parser.error(f"File does not exist: {path}")
    report = evaluate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(
        f"{report['reference_progress_pct']:.1f}% of clip, completed={report['completed']}"
    )
    for foot, metrics in report["feet"].items():
        error = metrics["mean_error_cm"]
        mean = f"{error:.1f} cm" if error is not None else "n/a"
        print(
            f"{foot}: {mean}, matched={metrics['matched']}, missed={metrics['missed']}, extra={metrics['extra']}"
        )
    print(args.output)
    if args.plot:
        plot_file = args.output.with_suffix(".png")
        plot_report(report, plot_file)
        print(plot_file)


if __name__ == "__main__":
    main()
