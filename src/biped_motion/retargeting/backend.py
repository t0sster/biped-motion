from abc import ABC, abstractmethod
from collections.abc import Sequence

from biped_motion.motion.models import HumanFrame, HumanMotion, RobotReferenceFrame
from biped_motion.robots.description import RobotDescription


class RetargetingBackend(ABC):
    @property
    def metadata(self) -> dict[str, str | int | float | bool]:
        return {"retargeting_backend": type(self).__name__}

    @property
    @abstractmethod
    def robot_spec(self) -> RobotDescription:
        pass

    @abstractmethod
    def reset(self) -> None:
        pass

    @abstractmethod
    def retarget_frame(self, frame: HumanFrame) -> RobotReferenceFrame:
        pass

    def initialize(self, frame: HumanFrame) -> RobotReferenceFrame:
        """Reset backend state and solve the first frame."""
        self.reset()
        return self.retarget_frame(frame)

    def prepare_motion(self, motion: HumanMotion) -> None:
        """Configure optional sequence-level source data before retargeting."""
        del motion

    def retarget_sequence(
        self, sequence: Sequence[HumanFrame]
    ) -> list[RobotReferenceFrame]:
        """Reset backend state and process frames in order."""
        if not sequence:
            return []
        references = [self.initialize(sequence[0])]
        references.extend(self.retarget_frame(frame) for frame in sequence[1:])
        return references
