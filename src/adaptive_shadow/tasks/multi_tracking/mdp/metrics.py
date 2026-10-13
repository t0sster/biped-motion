from typing import TYPE_CHECKING, cast

import torch

from .commands import MultiMotionCommand

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def record_tracking_metrics(
    env: "ManagerBasedRlEnv", command_name: str
) -> torch.Tensor:
    command = cast(MultiMotionCommand, env.command_manager.get_term(command_name))
    return command.record_step_metrics()
