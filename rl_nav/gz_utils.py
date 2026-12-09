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
            "--timeout", "15000",
            "--req", req,
        ]

        # Retry if Gazebo does not respond to the pose reset.
        for attempt in range(3):
            if self._run_gz(cmd, timeout=20.0, expect_true=True):
                return True

            print(f"Pose reset failed on attempt {attempt + 1}/3")
            time.sleep(0.5)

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
        result = subprocess.run(
            ["gz", "topic", "-i", "-t", f"/world/{self.world_name}/wrench/persistent"],
            capture_output=True, text=True, timeout=10.0, check=False,
        )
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
    
    def _send_marker(self, marker: str) -> bool:
        """Send a GUI-only visualization marker to Gazebo."""
        return self._run_gz(
            [
                "gz", "service",
                "-s", "/marker_array",
                "--reqtype", "gz.msgs.Marker_V",
                "--reptype", "gz.msgs.Boolean",
                "--timeout", "3000",
                "--req", f"marker: {{{marker}}}",
            ],
            expect_true=True,
        )

    def show_goal_marker(
        self, x: float, y: float, radius: float = 3.0
    ) -> bool:
        """Display the active goal and its acceptance radius."""

        material = (
            "material: {"
            "ambient: {r: 0 g: 1 b: 0 a: 1} "
            "diffuse: {r: 0 g: 1 b: 0 a: 1} "
            "emissive: {r: 0 g: 0.5 b: 0 a: 1}"
            "}"
        )

        # Vertical goal marker
        pole = (
            'action: ADD_MODIFY ns: "rl_navigation" '
            'id: 1 type: CYLINDER visibility: GUI '
            f"pose: {{position: {{x: {x} y: {y} z: 2.0}} "
            "orientation: {w: 1}} "
            "scale: {x: 0.5 y: 0.5 z: 4.0} "
            + material
        )

        # Circular goal acceptance boundary
        points = []
        for i in range(73):
            angle = 2.0 * math.pi * i / 72
            px = x + radius * math.cos(angle)
            py = y + radius * math.sin(angle)
            points.append(
                f"point: {{x: {px:.4f} y: {py:.4f} z: 0.4}}"
            )

        ring = (
            'action: ADD_MODIFY ns: "rl_navigation" '
            'id: 2 type: LINE_STRIP visibility: GUI '
            "pose: {orientation: {w: 1}} "
            + material + " " + " ".join(points)
        )

        pole_ok = self._send_marker(pole)
        ring_ok = self._send_marker(ring)

        return pole_ok and ring_ok

    def clear_goal_marker(self) -> bool:
        """Remove navigation goal markers."""
        ok = True
        for marker_id in (1, 2):
            marker = (
                'action: DELETE_MARKER ns: "rl_navigation" '
                f"id: {marker_id}"
            )
            ok = self._send_marker(marker) and ok
        return ok

    
    def show_current_marker(self, x, y, current_xy):
        """Display water current direction, speed, and force."""

        cx, cy = current_xy
        speed = math.hypot(cx, cy)

        # Remove the previous current visualization
        for marker_id in (3, 4):
            self._send_marker(
                'action: DELETE_MARKER '
                'ns: "rl_navigation" '
                f'id: {marker_id}'
            )

        if speed < 1e-6:
            return True

        fx, fy = self.compute_current_force(current_xy)
        force = math.hypot(fx, fy)

        # Unit direction vector
        ux = cx / speed
        uy = cy / speed

        # Arrow length proportional to current speed
        length = 8.0 * speed

        ex = x + length * ux
        ey = y + length * uy

        # Arrowhead geometry
        head = 0.25 * length
        width = 0.12 * length

        lx = ex - head * ux - width * uy
        ly = ey - head * uy + width * ux

        rx = ex - head * ux + width * uy
        ry = ey - head * uy - width * ux

        material = (
            "material: {"
            "ambient: {r: 0 g: 0.5 b: 1 a: 1} "
            "diffuse: {r: 0 g: 0.5 b: 1 a: 1} "
            "emissive: {r: 0 g: 0.3 b: 0.8 a: 1}"
            "}"
        )

        points = [
            (x, y),
            (ex, ey),
            (ex, ey),
            (lx, ly),
            (ex, ey),
            (rx, ry),
        ]

        point_msg = " ".join(
            f"point: {{x: {px:.4f} y: {py:.4f} z: 1.5}}"
            for px, py in points
        )

        arrow = (
            'action: ADD_MODIFY ns: "rl_navigation" '
            'id: 3 type: LINE_LIST visibility: GUI '
            'pose: {orientation: {w: 1}} '
            + material + " " + point_msg
        )

        label = (
            'action: ADD_MODIFY ns: "rl_navigation" '
            'id: 4 type: TEXT visibility: GUI '
            f'text: "Current: {speed:.2f} m/s | {force:.0f} N" '
            f'pose: {{position: {{x: {x} y: {y} z: 3.5}} '
            'orientation: {w: 1}} '
            'scale: {x: 1 y: 1 z: 1} '
            + material
        )

        arrow_ok = self._send_marker(arrow)
        label_ok = self._send_marker(label)

        return arrow_ok and label_ok


