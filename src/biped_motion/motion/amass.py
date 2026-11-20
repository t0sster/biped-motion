from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from biped_motion.motion.models import HumanMotion


@dataclass(frozen=True, slots=True)
class _SmplxParameters:
    fps: float
    root_orient: np.ndarray
    pose_body: np.ndarray
    trans: np.ndarray
    betas: np.ndarray
    jaw_pose: np.ndarray
    leye_pose: np.ndarray
    reye_pose: np.ndarray
    left_hand_pose: np.ndarray
    right_hand_pose: np.ndarray


class AmassSmplxSource:
    """Convert an AMASS SMPL-X sequence to world-space human joints."""

    def __init__(self, model_path: Path, *, batch_size: int = 256) -> None:
        self.model_path = model_path
        self.batch_size = batch_size
        self._model: Any | None = None
        self._model_num_betas: int | None = None

    def load(self, motion_path: Path) -> HumanMotion:
        try:
            import smplx
            import torch
            from scipy.spatial.transform import Rotation
            from smplx.joint_names import JOINT_NAMES
        except ImportError as exc:
            raise ImportError(
                "AMASS SMPL-X loading requires the 'retarget' group"
            ) from exc

        with np.load(motion_path, allow_pickle=False) as data:
            parameters = _read_smplx_parameters(data)

        if self._model is None or self._model_num_betas != len(parameters.betas):
            self._model = smplx.create(
                str(self.model_path),
                model_type="smplx",
                gender="neutral",
                use_pca=False,
                flat_hand_mean=True,
                num_betas=len(parameters.betas),
            )
            self._model.eval()
            self._model_num_betas = len(parameters.betas)
        model = self._model
        frame_count = len(parameters.trans)
        parents = cast(Any, model.parents).detach().cpu().numpy()
        joint_count = len(parents)
        with torch.no_grad():
            neutral_positions = (
                model(
                    betas=torch.as_tensor(
                        parameters.betas, dtype=torch.float32
                    ).reshape(1, -1)
                )
                .joints[0, :joint_count]
                .detach()
                .cpu()
                .numpy()
            )
        position_batches = []
        pose_batches = []
        betas = torch.as_tensor(parameters.betas, dtype=torch.float32).reshape(1, -1)
        with torch.no_grad():
            for start in range(0, frame_count, self.batch_size):
                stop = min(start + self.batch_size, frame_count)
                output = model(
                    betas=betas,
                    global_orient=torch.as_tensor(
                        parameters.root_orient[start:stop], dtype=torch.float32
                    ),
                    body_pose=torch.as_tensor(
                        parameters.pose_body[start:stop], dtype=torch.float32
                    ),
                    transl=torch.as_tensor(
                        parameters.trans[start:stop], dtype=torch.float32
                    ),
                    jaw_pose=torch.as_tensor(
                        parameters.jaw_pose[start:stop], dtype=torch.float32
                    ),
                    leye_pose=torch.as_tensor(
                        parameters.leye_pose[start:stop], dtype=torch.float32
                    ),
                    reye_pose=torch.as_tensor(
                        parameters.reye_pose[start:stop], dtype=torch.float32
                    ),
                    left_hand_pose=torch.as_tensor(
                        parameters.left_hand_pose[start:stop], dtype=torch.float32
                    ),
                    right_hand_pose=torch.as_tensor(
                        parameters.right_hand_pose[start:stop], dtype=torch.float32
                    ),
                    return_full_pose=True,
                )
                position_batches.append(
                    output.joints[:, :joint_count].detach().cpu().numpy()
                )
                pose_batches.append(
                    output.full_pose.reshape(stop - start, -1, 3).detach().cpu().numpy()
                )

        positions = np.concatenate(position_batches)
        local_rotvecs = np.concatenate(pose_batches)
        global_rotations = []
        orientations = np.empty((frame_count, joint_count, 4), dtype=float)
        for joint_index, parent_index in enumerate(parents):
            local_rotation = Rotation.from_rotvec(local_rotvecs[:, joint_index])
            rotation = (
                local_rotation
                if joint_index == 0
                else global_rotations[int(parent_index)] * local_rotation
            )
            global_rotations.append(rotation)
            orientations[:, joint_index] = rotation.as_quat(scalar_first=True)

        return HumanMotion(
            timestamps_s=np.arange(frame_count, dtype=float) / parameters.fps,
            joint_names=tuple(JOINT_NAMES[:joint_count]),
            joint_positions=positions,
            joint_orientations=orientations,
            neutral_joint_positions=neutral_positions,
            metadata={
                "source_format": "amass_smplx",
                "source_path": str(motion_path),
                "fps": parameters.fps,
                "coordinate_frame": "world_z_up",
                "quaternion_order": "wxyz",
            },
        )


def _read_smplx_parameters(data: np.lib.npyio.NpzFile) -> _SmplxParameters:
    fields = set(data.files)
    if "poses" in fields:
        poses = np.asarray(data["poses"], dtype=float)
        root_orient = poses[:, :3]
        pose_body = poses[:, 3:66]
        jaw_pose = _pose_slice(poses, 66, 69)
        leye_pose = _pose_slice(poses, 69, 72)
        reye_pose = _pose_slice(poses, 72, 75)
        left_hand_pose = _pose_slice(poses, 75, 120)
        right_hand_pose = _pose_slice(poses, 120, 165)
    else:
        pose_body = np.asarray(data["pose_body"], dtype=float)
        root_orient = np.asarray(data["root_orient"], dtype=float)
        frame_count = len(pose_body)
        jaw_pose = np.zeros((frame_count, 3))
        leye_pose = np.zeros((frame_count, 3))
        reye_pose = np.zeros((frame_count, 3))
        left_hand_pose = np.zeros((frame_count, 45))
        right_hand_pose = np.zeros((frame_count, 45))

    frame_rate_field = (
        "mocap_frame_rate" if "mocap_frame_rate" in fields else "mocap_framerate"
    )
    betas = np.asarray(data["betas"], dtype=float)
    if betas.ndim > 1:
        betas = betas[0]
    return _SmplxParameters(
        fps=float(np.asarray(data[frame_rate_field]).item()),
        root_orient=root_orient,
        pose_body=pose_body,
        trans=np.asarray(data["trans"], dtype=float),
        betas=betas,
        jaw_pose=jaw_pose,
        leye_pose=leye_pose,
        reye_pose=reye_pose,
        left_hand_pose=left_hand_pose,
        right_hand_pose=right_hand_pose,
    )


def _pose_slice(poses: np.ndarray, start: int, stop: int) -> np.ndarray:
    width = stop - start
    if poses.shape[1] >= stop:
        return poses[:, start:stop]
    return np.zeros((len(poses), width))
