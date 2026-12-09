import math
import subprocess
import time


class GazeboVRXUtils:
    """Helpers for Gazebo Harmonic pose resets, pause control, and persistent water-current wrenches."""

    def __init__(
        self,
        world_name: str | None = None,
        model_name: str = "wamv",
        base_link_name: str = "wamv::wamv/base_link",
    ):
        self.world_name = world_name or self._detect_world_name()
        self.model_name = model_name
        self.base_link_name = base_link_name

        # Hydrodynamic current drag coefficients scaled for 4000 N/thruster WAM-V
        self.linear_drag = 350.0
        self.quad_drag = 450.0

    def _detect_world_name(self) -> str:
        """Auto-detect the active Gazebo world name from /world/*/set_pose."""
        try:
            res = subprocess.run(["gz", "service", "-l"], capture_output=True, text=True, timeout=5.0)
            for line in res.stdout.splitlines():
                if line.startswith("/world/") and line.endswith("/set_pose"):
                    detected = line.split("/")[2]
                    print(f"[GazeboVRXUtils] Detected active world: {detected}")
                    return detected
        except subprocess.TimeoutExpired:
            pass
        return "sydney_regatta"

    def _run_gz(self, args: list[str], timeout: float = 5.0, expect_true: bool = False) -> bool:
        try:
            res = subprocess.run(
                args,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
            )
            ok = res.returncode == 0 and (not expect_true or "data: true" in res.stdout)
            if not ok:
                print(
                    f"[GazeboVRXUtils] Command failed: {' '.join(args[:4])}\n"
                    f"  stdout: {res.stdout.strip()}\n"
                    f"  stderr: {res.stderr.strip()}"
                )
            return ok
        except subprocess.TimeoutExpired:
            print(f"[GazeboVRXUtils] Command timed out: {' '.join(args[:4])}")
            return False

    def set_paused(self, paused: bool) -> bool:
        req = f"pause: {'true' if paused else 'false'}"
        return self._run_gz(
            [
                "gz", "service",
                "-s", f"/world/{self.world_name}/control",
                "--reqtype", "gz.msgs.WorldControl",
                "--reptype", "gz.msgs.Boolean",
                "--timeout", "2000",
                "--req", req,
            ],
            expect_true=True,
        )

    def set_pose(self, x: float, y: float, z: float, yaw: float) -> bool:
        qz = math.sin(yaw / 2.0)
        qw = math.cos(yaw / 2.0)
        req = (
            f'name: "{self.model_name}", '
            f"position: {{x: {x:.4f}, y: {y:.4f}, z: {z:.4f}}}, "
            f"orientation: {{x: 0.0, y: 0.0, z: {qz:.6f}, w: {qw:.6f}}}"
        )
        cmd = [
            "gz", "service",
            "-s", f"/world/{self.world_name}/set_pose/blocking",
            "--reqtype", "gz.msgs.Pose",
            "--reptype", "gz.msgs.Boolean",
            "--timeout", "5000",
            "--req", req,
        ]
        for _ in range(2):
            if self._run_gz(cmd, timeout=7.0, expect_true=True):
                return True
            time.sleep(0.2)
        return False

    def compute_current_force(self, current_xy: tuple[float, float]) -> tuple[float, float]:
        cx, cy = current_xy
        speed = math.hypot(cx, cy)
        if speed < 1e-6:
            return 0.0, 0.0
        mag = self.linear_drag * speed + self.quad_drag * (speed ** 2)
        return mag * (cx / speed), mag * (cy / speed)

    def apply_current_wrench(self, fx: float, fy: float) -> bool:
        payload = (
            f'entity: {{name: "{self.base_link_name}", type: LINK}}, '
            f"wrench: {{force: {{x: {fx:.3f}, y: {fy:.3f}, z: 0.0}}}}"
        )
        cmd = [
            "gz", "topic",
            "-t", f"/world/{self.world_name}/wrench/persistent",
            "-m", "gz.msgs.EntityWrench",
            "-p", payload,
        ]
        # Gazebo adds every persistent wrench until it receives a clear message.
        return self._run_gz(cmd)

    def has_current_wrench(self) -> bool:
        try:
            result = subprocess.run(
                ["gz", "topic", "-i", "-t", f"/world/{self.world_name}/wrench/persistent"],
                capture_output=True, text=True, timeout=10.0, check=False,
            )
        except subprocess.TimeoutExpired:
            return False
        return any(
            "gz.msgs.EntityWrench" in line
            for line in result.stdout.partition("Subscribers")[2].splitlines()
        )

    def clear_current_wrench(self) -> bool:
        payload = f'name: "{self.base_link_name}", type: LINK'
        cmd = [
            "gz", "topic",
            "-t", f"/world/{self.world_name}/wrench/clear",
            "-m", "gz.msgs.Entity",
            "-p", payload,
        ]
        ok = True
        for i in range(2):
            ok = self._run_gz(cmd) and ok
            if i == 0:
                time.sleep(0.05)
        return ok
