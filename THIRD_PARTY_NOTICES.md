# Third-party code

The G1 body selections in `src/adaptive_shadow/robots/g1.py` and task assembly
in `src/adaptive_shadow/tasks/tracking/env_cfg.py` are adapted from
[mjlab 1.6.0's G1 tracking configuration](https://github.com/mujocolab/mjlab/blob/v1.6.0/src/mjlab/tasks/tracking/config/g1/env_cfgs.py).

Copyright (c) 2025, The MjLab Developers. Licensed under Apache-2.0;
the license is included in `LICENSES/Apache-2.0.txt`.

Changes separate robot-specific settings from the task, isolate mutable robot
configuration, and register project tasks. The baseline MDP and PPO implementation
are imported from mjlab rather than copied. mjlab's tracking implementation is
based on [BeyondMimic](https://github.com/HybridRobotics/whole_body_tracking).

Dependencies, robot assets, motion datasets and checkpoints retain their respective
licenses; this notice does not grant permission to redistribute them.
