"""Run the pinned Holosoma G1 solver with its joint-indexed settings mapped to 23 DoF."""

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import tyro
from holosoma_retargeting.examples.robot_retarget import RetargetingConfig, main


def configure(cfg):
    original = cfg.robot_config
    full = mujoco.MjModel.from_xml_path("models/g1/g1_29dof.xml")
    reduced = mujoco.MjModel.from_xml_path(
        str(Path(original.ROBOT_URDF_FILE).with_suffix(".xml"))
    )
    indices = {i: i for i in range(7)}
    for joint in range(1, reduced.njnt):
        name = reduced.joint(joint).name
        indices[int(full.joint(name).qposadr[0])] = int(reduced.jnt_qposadr[joint])

    def remap(values):
        return {str(indices[int(i)]): v for i, v in values.items() if int(i) in indices}

    cfg.robot_config = replace(
        original,
        robot_dof=23,
        manual_lb=remap(original.MANUAL_LB),
        manual_ub=remap(original.MANUAL_UB),
        manual_cost=remap(original.MANUAL_COST),
        nominal_tracking_indices=np.array(
            [indices[i] for i in original.NOMINAL_TRACKING_INDICES if i in indices]
        ),
    )
    return cfg


if __name__ == "__main__":
    main(configure(tyro.cli(RetargetingConfig)))
