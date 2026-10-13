from typing import TYPE_CHECKING, cast

import torch
from mjlab.envs.mdp.terminations import time_out

from .commands import MultiMotionCommand

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def motion_finished(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
    command = cast(MultiMotionCommand, env.command_manager.get_term(command_name))
    return command.motion_finished


def episode_time_limit(env: "ManagerBasedRlEnv", command_name: str) -> torch.Tensor:
    # Clip completion stays terminal even when it coincides with the time limit.
    return time_out(env) & ~motion_finished(env, command_name)
