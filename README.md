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
  --env.commands.motion.motion-file /absolute/path/to/motion.npz \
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
Motion preprocessing and streaming reference management are not implemented yet.
See [third-party notices](THIRD_PARTY_NOTICES.md) for code attribution.
