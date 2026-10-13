# Biped Shadow

Research on adaptive reference synchronization for real-time human-to-humanoid
shadowing. The project investigates how a humanoid can adapt its progress through
observed human motion to its own state and spatial context, using a low-level
whole-body motion controller.

## Environment

- Python 3.12, managed with [uv](https://docs.astral.sh/uv/).
- [mjlab](https://github.com/mujocolab/mjlab) 1.6.0 with MuJoCo Warp and RSL-RL.
- Linux with an NVIDIA GPU for training; PyTorch uses CUDA 12.8 wheels on Linux.
  A compatible NVIDIA driver is required; the CUDA toolkit is not needed for
  the standard wheel-based installation.

Install the locked environment, including development tools:

```bash
uv sync --locked
```

Inspect available tasks:

```bash
uv run list-envs
```

Run the upstream pretrained motion-tracking demo:

```bash
uv run demo
```

The demo downloads upstream assets and starts an interactive viewer.
See the [mjlab documentation](https://mujocolab.github.io/mjlab/) for motion
preprocessing and training.

## Low-level tracking

The project registers `Shadow-Tracking-Flat-G1-v0`, a full-reference G1 tracking
task based on mjlab's BeyondMimic implementation. The initial MDP, actuator
parameters and PPO settings follow mjlab 1.6.0. Robot bindings live in
`src/adaptive_shadow/robots/g1.py`; task and RL configuration live in
`src/adaptive_shadow/tasks/tracking/`.

Train using an existing mjlab-compatible motion NPZ:

```bash
uv run train Shadow-Tracking-Flat-G1-v0 \
  --env.commands.motion.motion-file /path/to/motion.npz \
  --env.scene.num-envs 4096
```

TensorBoard is the default logger; runs are saved under
`logs/rsl_rl/shadow_tracking_g1/`. Use `--agent.logger wandb` to select W&B.
mjlab saves the resolved environment and agent configurations with each training
run. Record the project commit alongside runs to identify the task implementation.

Inspect a trained policy:

```bash
uv run play Shadow-Tracking-Flat-G1-v0 \
  --motion-file /absolute/path/to/motion.npz \
  --checkpoint-file /absolute/path/to/model.pt
```

The play preset is for visualization; quantitative evaluation requires a separate
protocol. `Shadow-Tracking-Flat-G1-No-State-Estimation-v0` omits reference-position
error and base linear velocity from the actor, while retaining critic observations.
It requires a separately trained policy.

Task-specific options are available by appending `--help` to either command.
Streaming reference management is not implemented yet.
See [third-party notices](THIRD_PARTY_NOTICES.md) for code attribution.

## Motion preparation

The candidate clips are listed in `experiments/tracking/motions.toml`. Paths are
relative to the project root. Clips use full sequences unless `line_range` is
specified; its CSV row numbers are 1-based and inclusive. Split assignments are
provisional, and `review_status = "pending"` requires manual inspection.

After downloading the G1 CSVs, prepare the clips with mjlab's converter:

```bash
uv run python scripts/prepare_motions.py
```

Use `--motion walk1_subject1` to select specific clips and `--overwrite` to replace
existing outputs. Conversion runs sequentially with W&B disabled and saves an NPZ,
video and metadata JSON per clip under `data/npz/lafan1_unitree/`. Output FPS must
match the controller rate, currently 50 Hz. The metadata records preparation
settings, the source checksum and mjlab version. Video and data validation remain
a separate step.

## Multi-reference tracking

`Shadow-MultiTracking-Flat-G1-v0` reuses the G1 tracking MDP and PPO configuration.
Each environment samples a clip uniformly, then a start frame uniformly. Robot
pose and velocities are initialized from that frame using the upstream reset
logic. Clips remain independent; reaching a clip's last frame terminates the
episode before any new clip is sampled. The existing 10-second episode limit and
tracking-failure conditions also apply.

Refresh the installed project metadata after adding the task entry point:

```bash
uv sync --locked
```

Train on the prepared clips whose manifest split is `train`:

```bash
uv run train Shadow-MultiTracking-Flat-G1-v0 \
  --env.commands.motion.motion-file experiments/tracking/motions.toml \
  --env.scene.num-envs 4096 \
  --agent.run-name multi_reference
```

Use `--env.commands.motion.motion-ids "('walk1_subject1', 'run1_subject2')"` to
select a subset. `dataset-split` defaults to `train`; `motion-root` defaults to
the working directory and resolves manifest paths and the prepared output folder.
The loader checks FPS, array dimensions, finite values and quaternion norms.
Supported start-frame sampling modes are `uniform` and `start`.

Inspect a checkpoint on a single prepared reference, including an unseen clip:

```bash
uv run play Shadow-MultiTracking-Flat-G1-v0 \
  --checkpoint-file /absolute/path/to/model.pt \
  --motion-file data/npz/lafan1_unitree/walk4_subject1.npz \
  --num-envs 1 --viewer native
```

For a controlled single-versus-multi comparison, use this same task with a single
NPZ or the manifest, respectively, so episode-boundary handling is identical.
The original `tracking` task remains the upstream baseline.

TensorBoard logs `Metrics/motion/clips/<id>/` diagnostics: episode mean body/root
errors, root orientation error, tracking-failure fraction, duration and whether
the clip end was reached. With random starts and time limits, `end_reached` is not
a whole-clip success rate. These diagnostics do not replace held-out evaluation.
Checkpoints record selected clip IDs and paths; ONNX exports contain the policy
alone, with reference observations supplied externally. The Viser frame scrubber
is available when playing a single NPZ.
