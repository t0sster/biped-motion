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

## LAFAN1 to G1 IK profile

`experiments/retargeting/bvh_lafan1_to_g1.json` is copied unchanged from [General Motion Retargeting at bb1bbe4](https://github.com/YanjieZe/GMR/blob/bb1bbe40774794fceb2a7c579a3464a28e68c844/general_motion_retargeting/ik_configs/bvh_lafan1_to_g1.json).

Copyright 2025 Yanjieze

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
