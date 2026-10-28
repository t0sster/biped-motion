from mjlab.rl import MjlabOnPolicyRunner
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner


class MultiTrackingOnPolicyRunner(MotionTrackingOnPolicyRunner):
    def export_policy_to_onnx(
        self, path: str, filename: str = "policy.onnx", verbose: bool = False
    ) -> None:
        MjlabOnPolicyRunner.export_policy_to_onnx(self, path, filename, verbose)

    def save(self, path: str, infos=None) -> None:
        command = self.env.unwrapped.command_manager.get_term("motion")
        library = {
            "motion_ids": list(command.motion.names),
            "motion_files": [str(source.path) for source in command.motion.sources],
            "fps": command.motion.fps,
        }
        super().save(path, {**(infos or {}), "motion_library": library})
