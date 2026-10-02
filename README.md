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

Inspect available upstream tasks:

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
