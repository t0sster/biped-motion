# Third-party code

The G1 body selections in `src/biped_motion/robots/g1.py` and task assembly
in `src/biped_motion/tasks/tracking/env_cfg.py` are adapted from
[mjlab 1.6.0's G1 tracking configuration](https://github.com/mujocolab/mjlab/blob/v1.6.0/src/mjlab/tasks/tracking/config/g1/env_cfgs.py).

Copyright (c) 2025, The MjLab Developers. Licensed under Apache-2.0;
the license is included in `LICENSES/Apache-2.0.txt`.

Changes separate robot-specific settings from the task, isolate mutable robot
configuration, and register project tasks. The baseline MDP and PPO implementation
are imported from mjlab rather than copied. mjlab's tracking implementation is
based on [BeyondMimic](https://github.com/HybridRobotics/whole_body_tracking).

Dependencies, robot assets, motion datasets and checkpoints retain their respective
licenses; this notice does not grant permission to redistribute them.

The project uses the upstream `g1_29dof_spherehand` MJCF and URDF from
[OmniRetarget in Holosoma](https://github.com/amazon-far/holosoma/tree/5b300b7d114fffdc3f5c1c35fd4e697e1e6563e7/src/holosoma_retargeting/holosoma_retargeting/models/g1).
The files and meshes are loaded from that checkout.
