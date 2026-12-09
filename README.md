# Biped Motion

The project investigates how bipedal robots can adapt demonstrated skills to
changed scenes and contact opportunities. Current implementations cover motion
preparation and low-level reference tracking for Unitree G1 and Tinker.

## Environment

- Python 3.12, managed with [uv](https://docs.astral.sh/uv/).
- [mjlab](https://github.com/mujocolab/mjlab) 1.6.0 with MuJoCo Warp and RSL-RL.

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

The project registers `Shadow-Tracking-Flat-G1-29-S-v0`, a full-reference G1 tracking
task based on mjlab's BeyondMimic implementation. The initial MDP, actuator
parameters and PPO settings follow mjlab 1.6.0. Robot bindings live in
`src/biped_motion/robots/g1.py`; task and RL configuration live in
`src/biped_motion/tasks/tracking/`.

Train using an existing mjlab-compatible motion NPZ:

```bash
uv run train Shadow-Tracking-Flat-G1-29-S-v0 \
  --env.commands.motion.motion-file /path/to/motion.npz \
  --env.scene.num-envs 4096
```

TensorBoard is the default logger; runs are saved under
`logs/rsl_rl/shadow_tracking_g1_29_s/`. Use `--agent.logger wandb` to select W&B.
mjlab saves the resolved environment and agent configurations with each training
run. Record the project commit alongside runs to identify the task implementation.

Inspect a trained policy:

```bash
uv run play Shadow-Tracking-Flat-G1-29-S-v0 \
  --motion-file /absolute/path/to/motion.npz \
  --checkpoint-file /absolute/path/to/model.pt
```

The play preset is for visualization; quantitative evaluation requires a separate
protocol. `Shadow-Tracking-Flat-G1-29-S-No-State-Estimation-v0` omits reference-position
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

After downloading the G1 CSVs, export them with the SphereHand model from the pinned Holosoma checkout described below:

```bash
uv run python scripts/prepare_motions.py
```

Use `--motion walk1_subject1` to select specific clips and `--overwrite` to replace
existing outputs. The converter saves an NPZ, metadata JSON and optional preview
video under `data/npz/lafan1_g1_29_s/`. Pass `--no-render` to skip the video. Output FPS must
match the controller rate, currently 50 Hz. The metadata records preparation
settings, the source checksum and mjlab version. Video and data validation remain
a separate step.

## Multi-reference tracking

`Shadow-MultiTracking-Flat-G1-29-S-v0` reuses the G1 tracking MDP and PPO configuration.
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
uv run train Shadow-MultiTracking-Flat-G1-29-S-v0 \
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
uv run play Shadow-MultiTracking-Flat-G1-29-S-v0 \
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


## Human motion and Tinker

Robot descriptions are pinned through the `biped-zoo` submodule:

```bash
git submodule update --init --recursive
```

`src/biped_motion/robots/tinker.py` selects `tinker_v4_head` and adds provisional
position-servo parameters for its three head joints. All 13 joints are controlled;
head orientation can follow the reference. `HeadServoCfg` contains independently
editable torque limits, stiffness and damping, in SI units. Its defaults are
simulation placeholders, not measured servo specifications. Leg actuation and
calibration come from zoo. Task-specific tracking settings are in
`src/biped_motion/tasks/tracking/tinker.py`.

Human motion import, retargeting and saved `RobotMotion` data are independent of
the RL task. Install the optional preparation dependencies:

```bash
uv sync --locked --extra retarget
```

GMR is pinned to a source commit. The existing training dependencies are retained.
HumanEva in AMASS SMPL-X N format and `SMPLX_NEUTRAL.npz` are the initial inputs.
Obtain them through [AMASS](https://amass.is.tue.mpg.de/) and
[SMPL-X](https://smpl-x.is.tue.mpg.de/), and place them at:

```text
data/raw/amass/HumanEva/<subject>/<recording>_stageii.npz
data/models/smplx/SMPLX_NEUTRAL.npz
```

These paths may be symlinks to an existing local dataset. Licensed data and body
models remain outside version control. The existing LAFAN1 G1 CSVs remain useful
for G1 training; they are already robot motions. Retargeting to Tinker requires
human motion input.

The initial HumanEva manifest separates subjects across train, validation and
test. Its retargeting profiles and selection are in `experiments/tracking/humaneva.toml`.
Start with a static clip before preparing walking:

```bash
uv run --extra retarget python scripts/prepare_references.py \
  --robot tinker_v4_head --motion S1_Static
```

Omit `--motion` to prepare the selected HumanEva dataset. The Tinker profile in
`experiments/retargeting/tinker_v4_head.json` initializes target neutral positions
and orientation offsets from the model's nominal FK. Its gains and IK weights
remain experimental and require visual and physical validation.

To prepare Tinker standing with both soles parallel to the floor, run:

```bash
uv run --extra retarget python scripts/prepare_references.py \
  --robot tinker_v4_head --motion S1_Static --flat-support --name flat_support_v1
```

In the HumanEva manifest, `flat_support = true` marks both feet for the entire
clip. For walking, use `flat_support = { left_foot = [[start_s, end_s]],
right_foot = [[start_s, end_s]] }` with verified full-support intervals in clip
seconds, using numeric times. Each foot may have multiple intervals. The
correction preserves sole heading and XY and blends at the interval edges
over `flat_support_blend_s`. Inspect the actual IK result with the viewer and
the report's `contact_tilt_p95_deg` and joint-limit metrics.

Preparation caches human motion independently of the target robot. It saves
robot-native motions, quality reports, mjlab NPZ files and a training manifest
under `data/prepared/humaneva/<robot>/<name>/`. The default name is
`baseline_v1`; set `preparation.name` in the input manifest or pass
`--name stance_v2` to create a separately named set. The printed
manifest path selects these exact outputs; `--overwrite` is required to replace
existing motions with compatible settings. `preparation.json` records the model,
profile, SMPL-X model and output FPS. A changed configuration requires a new name,
even with `--overwrite`, so different versions cannot be mixed.
Filenames and train/evaluation splits remain stable across
robots. Files store named joints, timestamps, world positions in metres,
scalar-first quaternions and model/profile fingerprints. Contact labels are
estimated from foot clearance and speed against a flat floor.

Inspect the saved robot-native result before training:

```bash
uv run python scripts/view_reference.py \
  data/prepared/humaneva/tinker_v4_head/baseline_v1/robot/S1_Static.npz \
  --robot tinker_v4_head
```

The viewer finds the cached human sequence by provenance and shows a synchronized
blue skeleton next to the robot over a checkerboard floor. Use `--human-motion`
to select it explicitly, `--human-offset X Y Z` to adjust its placement, or
`--no-human` for the robot alone. `H` toggles the skeleton and `C` the contact markers.

The converter uses CPU MuJoCo FK and resampling, without W&B or GPU simulation.
It supports any registered robot:

```bash
uv run python scripts/convert_motion.py robot_motion.npz tracking.npz \
  --robot tinker_v4_head --fps 50
```

CSV inputs use root XYZ, root quaternion XYZW and joint positions; provide
`--input-fps` and `--joint-names` in CSV column order. The earlier
`scripts/prepare_motions.py` exports the Unitree CSVs for the SphereHand model.
The new preparation path writes data and reports; viewing is a separate command.

Train or play using mjlab's existing commands:

```bash
uv run train Biped-Tracking-Flat-Tinker-V4-Head-v0 \
  --env.commands.motion.motion-file data/prepared/humaneva/tinker_v4_head/baseline_v1/S1_Static.npz \
  --env.scene.num-envs 1024

uv run play Biped-Tracking-Flat-Tinker-V4-Head-v0 \
  --checkpoint-file /path/to/model.pt \
  --motion-file data/prepared/humaneva/tinker_v4_head/baseline_v1/S1_Static.npz
```

Use the generated `motions.toml` instead of a single NPZ to sample multiple clips.
The task reuses multi-tracking's reset, clip-boundary and metric handling. Current
rewards and tolerances are initial Tinker presets; physical tracking performance
has to be established by training and evaluation. G1 task configurations remain
available as the previous baselines.


## G1 contact reference preparation

[OmniRetarget](https://github.com/amazon-far/holosoma/tree/main/src/holosoma_retargeting)
prepares the G1 LAFAN1 references for the ACP Stage 1 experiment. The
[SphereHand manifest](experiments/acp_stage1/g1_29_s.toml) pins the Holosoma
revision and records the solver settings, input clips and splits. It uses
OmniRetarget's `g1_29dof_spherehand` geometry and mjlab joint-position control.
Use the pinned checkout under `data/tools/holosoma` and the official LAFAN1
checkout under `data/raw/lafan1`, with unpacked BVH clips in `data/raw/lafan1/bvh`.

Install the retargeting package in its own environment.

```bash
uv venv --python 3.11 data/tools/holosoma/.venv
uv pip install --torch-backend cpu --python data/tools/holosoma/.venv/bin/python \
  -e data/tools/holosoma/src/holosoma_retargeting
```

Prepare and label the clips, then train.

```bash
uv run --no-sync python scripts/prepare_acp_references.py \
  --manifest experiments/acp_stage1/g1_29_s.toml
d=data/prepared/acp_stage1/g1_29_s/flat_walk_v1
uv run --no-sync python scripts/label_reference_contacts.py --plot "$d"/walk*.npz
uv run --no-sync train ACP-Stage1-Flat-G1-29-S-v0 --env.scene.num-envs 4096
```

Add `--frames START STOP --name NAME` to prepare a zero-based, stop-exclusive
window in a separate output set. The script runs the upstream LAFAN and
`robot_only` tools and preserves the original output under `omniretarget/`.
Joint coordinates are mapped from the upstream MuJoCo model by name before
export at 50 Hz. The labeler saves the geometry-derived contact positions in
`contacts/` alongside the unlabelled exports. Pass `--plot` and the paths to
all the exports to save `contacts/foot_support.png`. The plot shows when
neither foot is labelled and the share of those frames in each clip.
