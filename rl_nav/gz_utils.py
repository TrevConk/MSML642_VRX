import math
import subprocess
from typing import Tuple


class GazeboVRXUtils:
    """Gazebo Harmonic CLI helpers for WAM-V pose resets and hidden water currents."""

    def __init__(
        self,
        world_name: str = "sydney_regatta",
        model_name: str = "wamv",
        base_link_name: str = "wamv::wamv/base_link",
    ):
        self.world_name = world_name
        self.model_name = model_name
        self.base_link_name = base_link_name

        # Linear + quadratic drag proxy coefficients matching VRX surge/sway scale
        self.linear_drag = 100.0
        self.quad_drag = 150.0

    def _run_gz(self, args: list[str], timeout: float = 5.0) -> bool:
        try:
            res = subprocess.run(
                args,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
            )
            return res.returncode == 0
        except subprocess.TimeoutExpired:
            return False

    def set_pose(
        self,
        x: float = -532.0,
        y: float = 162.0,
        z: float = 0.1,
        yaw: float = 1.0,
    ) -> bool:
        """Teleport WAM-V to a target world pose (default is Sydney Regatta start)."""
        qz = math.sin(yaw / 2.0)
        qw = math.cos(yaw / 2.0)
        req = (
            f'name: "{self.model_name}", '
            f'position: {{x: {x}, y: {y}, z: {z}}}, '
            f'orientation: {{x: 0.0, y: 0.0, z: {qz}, w: {qw}}}'
        )
        return self._run_gz([
            "gz", "service",
            "-s", f"/world/{self.world_name}/set_pose/blocking",
            "--reqtype", "gz.msgs.Pose",
            "--reptype", "gz.msgs.Boolean",
            "--timeout", "2000",
            "--req", req,
        ])

    def set_paused(self, paused: bool) -> bool:
        """Pause or unpause the Gazebo world."""
        flag = "true" if paused else "false"
        return self._run_gz([
            "gz", "service",
            "-s", f"/world/{self.world_name}/control",
            "--reqtype", "gz.msgs.WorldControl",
            "--reptype", "gz.msgs.Boolean",
            "--timeout", "2000",
            "--req", f"pause: {flag}",
        ])

    def compute_current_force(
        self,
        current_xy: Tuple[float, float],
        boat_vel_xy: Tuple[float, float] = (0.0, 0.0),
    ) -> Tuple[float, float]:
        """Convert water current velocity (m/s) into world-frame force (N)."""
        rel_vx = current_xy[0] - boat_vel_xy[0]
        rel_vy = current_xy[1] - boat_vel_xy[1]
        fx = self.linear_drag * rel_vx + self.quad_drag * rel_vx * abs(rel_vx)
        fy = self.linear_drag * rel_vy + self.quad_drag * rel_vy * abs(rel_vy)
        return fx, fy

    def apply_current_wrench(self, fx: float, fy: float) -> bool:
        """Apply a persistent world-frame force (N) to the WAM-V base link."""
        msg = (
            f'entity: {{name: "{self.base_link_name}", type: LINK}}, '
            f'wrench: {{force: {{x: {fx:.2f}, y: {fy:.2f}, z: 0.0}}}}'
        )
        return self._run_gz([
            "gz", "topic",
            "-t", f"/world/{self.world_name}/wrench/persistent",
            "-m", "gz.msgs.EntityWrench",
            "-p", msg,
        ])

    def clear_current_wrench(self) -> bool:
        """Clear persistent water current wrench on reset."""
        msg = f'name: "{self.base_link_name}", type: LINK'
        return self._run_gz([
            "gz", "topic",
            "-t", f"/world/{self.world_name}/wrench/clear",
            "-m", "gz.msgs.Entity",
            "-p", msg,
        ])