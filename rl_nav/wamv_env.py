import math
import threading
import time
from collections import deque
from typing import Optional

import gymnasium as gym
import numpy as np
import rclpy
from gymnasium import spaces
from rclpy.executors import SingleThreadedExecutor

from rl_nav.gz_utils import GazeboVRXUtils
from rl_nav.project_geometry import project_gps, wayfinding_route
from rl_nav.wamv_io import WamvIO


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class ProjectResetError(RuntimeError):
    """A verified reset could not be established in the current simulator."""


def station_thrusters(surge, turn, sway, max_thrust, angles):
    """Allocate a body wrench to the H-layout's two aft azimuth thrusters."""
    # Opposing longitudinal force cancels the moment of sway applied aft.
    differential = turn + (2.373776 / 1.027135) * sway
    scale = min(max_thrust, 2300.0)
    commands = []
    for x, actual in zip((surge - differential, surge + differential), angles):
        magnitude = math.hypot(x, sway)
        # Reverse near straight aft to avoid wrapping a joint around its stops.
        sign = -1.0 if x < 0.0 and abs(sway) < -0.20 * x else 1.0
        if magnitude > 0.0:
            limit = min(max_thrust, 1000.0 if sign < 0.0 else 2300.0)
            scale = min(scale, limit / magnitude)
        pos = math.atan2(sign * sway, sign * x) if magnitude > 0.01 else actual
        alignment = max(0.0, math.cos(pos - actual)) ** 2
        commands.append((sign * magnitude * alignment, pos))
    (left, left_pos), (right, right_pos) = commands
    return scale * left, scale * right, left_pos, right_pos


class WamvCurrentEnv(gym.Env):
    """Gymnasium POMDP environment for WAM-V navigation in unknown water currents."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        control_hz: float = 5.0,
        max_steps: int = 350,
        history_len: int = 4,
        max_thrust: float = 4000.0,
        goal_radius: float = 3.0,
        collision_dist: float = 2.0,
        waypoint_range: tuple[float, float] = (15.0, 35.0),
        max_current_speed: float = 0.0,
        use_residual: bool = True,
        residual_scale: float = 0.3,
        start_pose: tuple[float, float, float, float] = (-532.0, 162.0, 0.1, 1.0),
        multitask_training: bool = False,
        world_name: Optional[str] = None,
        reliability_controller: bool = False,
    ):
        super().__init__()
        self.dt = 1.0 / control_hz
        self.max_steps = max_steps
        self.history_len = history_len
        self.max_thrust = max_thrust
        self.goal_radius = goal_radius
        self.collision_dist = collision_dist
        self.waypoint_range = waypoint_range
        self.max_current_speed = max_current_speed
        self.use_residual = use_residual
        self.residual_scale = residual_scale
        self.start_pose = start_pose
        self.multitask_training = multitask_training
        self.reliability_controller = reliability_controller

        # ROS 2 setup in a background thread
        self._owns_ros_context = not rclpy.ok()
        if self._owns_ros_context:
            rclpy.init()
        self.node = WamvIO(num_lidar_sectors=8, max_lidar_range=30.0)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self._spin_thread = threading.Thread(target=self.executor.spin, daemon=True)
        self._spin_thread.start()
        self._closed = False

        self.gz = GazeboVRXUtils(world_name=world_name)

        # Action: [surge, turn, sway]. Transit uses the first two components.
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        # Six navigation values, six pose/task values, and three prior commands.
        self.frame_dim = 15
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.frame_dim * self.history_len,),
            dtype=np.float32,
        )

        self._history = deque(maxlen=self.history_len)
        self._origin_lat: Optional[float] = None
        self._origin_lon: Optional[float] = None
        self._goal_xy = np.zeros(2, dtype=np.float32)
        self._prev_xy = np.zeros(2, dtype=np.float32)
        self._vel_ema = np.zeros(2, dtype=np.float32)
        self._prev_dist = 0.0
        self._prev_action = np.zeros(self.action_space.shape, dtype=np.float32)
        self._prev_residual = np.zeros_like(self._prev_action)
        self._last_nav = (0.0, 0.0, 0.0)  # (dist, heading_err, yaw_rate)
        self._current_xy = (0.0, 0.0)
        self._clear_wrench_on_close = False
        self._current_endpoint_verified = False
        self._step_count = 0
        self._station_yaw = None

    def _wait_for_sensors(self, timeout: float = 10.0):
        t0 = time.monotonic()
        while not self.node.is_ready():
            if time.monotonic() - t0 > timeout:
                raise RuntimeError("Timed out waiting for WAM-V GPS/IMU. Is Gazebo running and unpaused?")
            time.sleep(0.05)

    def _gps_to_local_xy(self, lat: float, lon: float) -> np.ndarray:
        r_earth = 6378137.0
        dlat = math.radians(lat - self._origin_lat)
        dlon = math.radians(lon - self._origin_lon)
        x_east = dlon * r_earth * math.cos(math.radians(self._origin_lat))
        y_north = dlat * r_earth
        return np.array([x_east, y_north], dtype=np.float32)

    def _pd_action(self) -> np.ndarray:
        """Baseline proportional-derivative heading controller (unaware of currents)."""
        dist, heading_err, yaw_rate = self._last_nav
        if self._station_yaw is None:
            surge = float(np.clip(dist / 8.0, 0.25, 0.85))
            turn = float(np.clip(1.5 * heading_err - 0.3 * yaw_rate, -1.0, 1.0))
            sway = 0.0
        else:
            surge, turn, sway = np.clip(self._station_pd, -0.85, 0.85)
        return np.array([surge, turn, sway], dtype=np.float32)

    def _build_frame(self, state: dict, xy: np.ndarray, vel_world: np.ndarray) -> tuple[np.ndarray, float, float]:
        yaw = state["yaw_rad"]
        dx = float(self._goal_xy[0] - xy[0])
        dy = float(self._goal_xy[1] - xy[1])
        dist = math.hypot(dx, dy)

        goal_bearing = math.atan2(dy, dx)

        # Rotate filtered world velocity into boat body frame
        c, s = math.cos(yaw), math.sin(yaw)
        vx_body = c * vel_world[0] + s * vel_world[1]
        vy_body = -s * vel_world[0] + c * vel_world[1]
        dx_body, dy_body = c * dx + s * dy, -s * dx + c * dy
        station = self._station_yaw is not None
        target_yaw_error = wrap_angle(self._station_yaw - yaw) if station else 0.0
        if station:
            self._thruster_angles = state["thruster_angles"]
            if self._thruster_angles is None:
                raise RuntimeError("Station Keeping requires WAM-V azimuth joint feedback")
            integral_east, integral_north = self._station_integral
            self._station_pd = (
                0.13 * dx_body - 0.20 * vx_body + c * integral_east + s * integral_north,
                0.32 * target_yaw_error - 0.16 * np.clip(state["yaw_rate"], -1.5, 1.5),
                0.13 * dy_body - 0.20 * vy_body - s * integral_east + c * integral_north,
            )
        heading_err = wrap_angle(goal_bearing - yaw)
        self._nav_yaw = yaw

        self._last_nav = (dist, heading_err, float(state["yaw_rate"]))

        frame = np.concatenate([
            np.array([
                min(dist / 50.0, 2.0),
                math.sin(heading_err),
                math.cos(heading_err),
                np.clip(vx_body / 5.0, -2.0, 2.0),
                np.clip(vy_body / 5.0, -2.0, 2.0),
                np.clip(state["yaw_rate"] / 2.0, -2.0, 2.0),
                np.clip(dx_body / 20.0, -5.0, 5.0),
                np.clip(dy_body / 20.0, -5.0, 5.0),
                float(station),
                float(len(self._goals) > 1),
                math.sin(target_yaw_error),
                math.cos(target_yaw_error) if station else 0.0,
            ], dtype=np.float32),
            self._prev_action,
        ])
        return frame, dist, heading_err

    def _get_stacked_obs(self) -> np.ndarray:
        return np.concatenate(list(self._history), axis=0).astype(np.float32)

    def _fill_history(self, frame: np.ndarray) -> None:
        self._history.clear()
        self._history.extend(frame.copy() for _ in range(self.history_len))

    def _training_scenario(self) -> dict:
        task = self.np_random.choice(("waypoint", "wayfinding", "stationkeeping"), p=(0.20, 0.35, 0.45))
        angle = float(self.np_random.uniform(-math.pi, math.pi))
        if task == "stationkeeping":
            distance = float(self.np_random.uniform(0.5, 8.0))
            north = distance * math.sin(angle)
            if self.reliability_controller:
                # The project training spawn borders the southern shallow bank.
                north = abs(north)
            return {
                "local_targets": [(distance * math.cos(angle), north)],
                "station_yaw": float(self.np_random.uniform(-math.pi, math.pi)),
                "station_seconds": 30.0,
                "station_transit_seconds": 60.0 if self.reliability_controller else 0.0,
            }
        if task == "wayfinding" or self.reliability_controller:
            route = wayfinding_route(self.np_random, self.start_pose, self.waypoint_range,
                                     count=3 if task == "wayfinding" else 1)
            east, north = self.start_pose[:2]
            return {"gps_targets": [project_gps(east + x, north + y) for x, y in route]}
        distance = float(self.np_random.uniform(*self.waypoint_range))
        self.np_random.uniform(math.pi / 3, 5 * math.pi / 3)  # Preserve the waypoint RNG draw order.
        return {"local_targets": [(distance * math.cos(angle), distance * math.sin(angle))]}

    def _reset_project_pose(self):
        """Retry a reset if Gazebo acknowledges it but the hull has not settled."""
        for attempt in range(1, 4):
            self.node.stop()
            if self.gz.clear_current_wrench() and self.gz.set_pose(*self.start_pose):
                try:
                    self.node.wait_sim_time(2.0, timeout=15.0)
                    first = self.node.get_state()
                    elapsed = self.node.wait_sim_time(1.0, timeout=10.0)
                except RuntimeError as error:
                    print(f"Project reset attempt {attempt}/3: {error}", flush=True)
                    continue
                last = self.node.get_state()
                fresh = all(first[key] is not None and last[key] is not None and last[key] > first[key]
                            for key in ("gps_stamp", "imu_stamp"))
                if fresh:
                    self._origin_lat, self._origin_lon = first["lat"], first["lon"]
                    moved = np.linalg.norm(self._gps_to_local_xy(last["lat"], last["lon"]))
                    expected = project_gps(*self.start_pose[:2])
                    self._origin_lat, self._origin_lon = expected
                    error = np.linalg.norm(self._gps_to_local_xy(last["lat"], last["lon"]))
                    yaw_error = abs(wrap_angle(last["yaw_rad"] - self.start_pose[3]))
                    speed = moved / elapsed
                    settled_yaw_rate = abs(wrap_angle(last["yaw_rad"] - first["yaw_rad"])) / elapsed
                    angles = last["thruster_angles"]
                    azimuth_ready = angles is not None and max(abs(wrap_angle(a)) for a in angles) < 0.35
                    if (self.gz.world_name != "sydney_regatta_rl" or error < 5.0) and (
                        speed < 0.8 and yaw_error < 0.6 and settled_yaw_rate < 0.5 and azimuth_ready
                    ):
                        self.node.clear_hull_contact()
                        return attempt
                    print(f"Reset {attempt}/3: pose error {error:.2f} m, speed {speed:.2f} m/s, "
                          f"yaw error {yaw_error:.2f} rad, net yaw rate {settled_yaw_rate:.2f} rad/s, "
                          f"azimuths {angles}.", flush=True)
                else:
                    print(f"Reset {attempt}/3: GPS or IMU samples did not advance.", flush=True)
            print(f"Project reset attempt {attempt}/3 failed verification; retrying.", flush=True)
        raise ProjectResetError("Project reset failed: no verified fresh, settled pose after three attempts")

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if options is None:
            options = self._training_scenario() if self.multitask_training else {}
        self._station_yaw = options.get("station_yaw")
        self._station_seconds = float(options.get("station_seconds", 0.0))
        self._station_transit_seconds = float(options.get("station_transit_seconds", 0.0))
        self._station_arrival_s = None
        self._hold_elapsed = 0.0
        self._hold_squared_error = 0.0
        self._hold_heading_error = 0.0
        self._elapsed = 0.0
        self._step_count = 0
        self._prev_action.fill(0.0)
        self._prev_residual.fill(0.0)
        self._vel_ema = np.zeros(2, dtype=np.float32)
        self._station_integral = np.zeros(2, dtype=np.float32)
        self._recovering_north = False
        self._transit_yaw_rate = 0.0
        reset_attempts = 0

        # Official scoring owns the vessel's initial pose and release clock.
        official_task = options.get("official_task")
        self._official_task = official_task
        self._official_full_window = options.get("official_full_window", False)
        if official_task:
            self.node.stop()
            self.node.clear_hull_contact()
            status = self.node.wait_for_task(
                official_task, fresh_release=options.get("fresh_official_release", False)
            )
            if options.get("fresh_official_release") and status["elapsed"] > 1.0:
                raise RuntimeError(f"Missed the VRX release by {status['elapsed']:.1f} simulated seconds")
            self._wait_for_sensors()
            if self.max_current_speed > 0.0 and not self.gz.has_current_wrench():
                raise RuntimeError("This VRX world has no persistent wrench subscriber. Use a current-enabled copy.")
            print(f"VRX {official_task} running at {status['elapsed']:.1f} simulated seconds", flush=True)
        else:
            if self.max_current_speed > 0.0 and not self._current_endpoint_verified:
                if not self.gz.has_current_wrench():
                    raise ProjectResetError("Project reset failed: persistent wrench subscriber unavailable")
                self._current_endpoint_verified = True
            self._clear_wrench_on_close = True
            reset_attempts = self._reset_project_pose()

        self._wait_for_sensors()
        state = self.node.get_state()

        # Anchor local ENU frame at episode start GPS
        self._origin_lat = state["lat"]
        self._origin_lon = state["lon"]
        xy = np.zeros(2, dtype=np.float32)
        self._prev_xy = xy.copy()

        # 2. Sample a random waypoint ahead of the boat (+/- 60 deg of initial heading)
        dist = float(self.np_random.uniform(*self.waypoint_range))
        angle = self.start_pose[3] + float(self.np_random.uniform(-math.pi / 3.0, math.pi / 3.0))
        targets = options.get("gps_targets")
        self._benchmark_wayfinding = targets is not None and len(targets) > 1
        self._goals = (
            [self._gps_to_local_xy(lat, lon) for lat, lon in targets]
            if targets is not None
            else [np.asarray(goal, dtype=np.float32) for goal in options.get(
                "local_targets", [(dist * math.cos(angle), dist * math.sin(angle))]
            )]
        )
        self._goal_index = 0
        self._leg_start = xy.copy()
        self._goal_xy = self._goals[0]

        # 3. Sample and inject hidden water current (NOT included in observation)
        if self.max_current_speed > 0.0:
            sampled_speed = float(self.np_random.uniform(0.0, self.max_current_speed))
            speed = self.max_current_speed if options.get("fixed_current") else sampled_speed
            c_dir = float(self.np_random.uniform(-math.pi, math.pi))
            self._current_xy = (speed * math.cos(c_dir), speed * math.sin(c_dir))
            fx, fy = self.gz.compute_current_force(self._current_xy)
            if not self.gz.apply_current_wrench(fx, fy):
                if not official_task:
                    raise ProjectResetError("Project reset failed: could not apply the current wrench")
                raise RuntimeError("Could not apply the current wrench")
            self._clear_wrench_on_close = True
        else:
            self._current_xy = (0.0, 0.0)

        frame, init_dist, _ = self._build_frame(state, xy, np.zeros(2, dtype=np.float32))
        self._prev_dist = init_dist
        self._fill_history(frame)
        if self._station_yaw is not None and init_dist < self.goal_radius:
            self._station_arrival_s = 0.0

        info = {
            "goal_xy": self._goal_xy.tolist(),
            "goals_xy": [goal.tolist() for goal in self._goals],
            "origin_gps": (self._origin_lat, self._origin_lon),
            "hidden_current_xy": self._current_xy,
            "initial_dist_m": init_dist,
            "reset_attempts": reset_attempts,
        }
        if official_task:
            info["official_release_elapsed_s"] = status["elapsed"]
        return self._get_stacked_obs(), info

    def _project_transit_command(self, residual: np.ndarray) -> tuple[float, float]:
        dist, _, yaw_rate = self._last_nav
        yaw = self._nav_yaw
        self._transit_yaw_rate = 0.65 * self._transit_yaw_rate + 0.35 * float(np.clip(yaw_rate, -1.5, 1.5))
        bow = np.array([math.cos(yaw), math.sin(yaw)])
        velocity = self._vel_ema
        direction = (self._goal_xy - self._prev_xy) / max(dist, 1e-6)
        speed = float(np.clip(0.9 + 0.20 * (dist - self.goal_radius), 0.65, 3.0))
        desired_velocity = speed * direction

        # Turn into open water before the hull reaches shallows that LiDAR can miss.
        north = self.start_pose[1] + self._prev_xy[1]
        predicted_north = north + 2.0 * min(float(velocity[1]), 0.0)
        if predicted_north < 168.0:
            self._recovering_north = True
        elif north >= 172.0:
            self._recovering_north = False
        if self._recovering_north:
            error = wrap_angle(math.pi / 2 - yaw)
            surge = max(0.0, bow[1]) ** 2 * float(np.clip(0.24 + 0.40 * (1.5 - velocity[1]), 0.0, 0.75))
            turn = float(np.clip(0.80 * error - 0.30 * self._transit_yaw_rate, -0.40, 0.40))
            return surge, 0.5 * (float(self._prev_action[1]) + turn)

        # Aim into lateral slip while controlling speed independently along the bow.
        course = desired_velocity / max(float(np.linalg.norm(desired_velocity)), 1e-6)
        lateral_velocity = velocity - float(velocity @ course) * course
        aim = desired_velocity - 1.10 * lateral_velocity
        heading_error = wrap_angle(math.atan2(aim[1], aim[0]) - yaw)
        alignment = max(0.0, math.cos(heading_error))
        forward_speed = float(velocity @ bow)
        authority = float(np.clip((dist - 6.0) / 12.0, 0.0, 1.0))
        approach_alignment = alignment * (authority + (1.0 - authority) * alignment)
        surge = 0.34 * (float(desired_velocity @ bow) * approach_alignment - forward_speed)
        surge += approach_alignment * (0.12 + 0.15 * authority * float(residual[0]))
        turn = 0.85 * heading_error - 0.35 * self._transit_yaw_rate
        turn += 0.12 * authority * float(residual[1])
        turn_limit = 0.28 + 0.17 * authority
        turn = float(np.clip(turn, -turn_limit, turn_limit))
        return float(np.clip(surge, -0.40, 0.85)), 0.5 * (float(self._prev_action[1]) + turn)

    def step(self, action):
        self._step_count += 1
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        if self._station_yaw is None:
            action[2] = 0.0

        # Low-pass filter residual action to prevent 5 Hz bang-bang oscillation
        smooth_res = 0.5 * self._prev_residual + 0.5 * action
        res_delta = smooth_res - self._prev_residual
        self._prev_residual = smooth_res.copy()

        # Combine PD base with smoothed residual correction
        if self.use_residual and self.reliability_controller and self._station_yaw is None and not self._official_task:
            surge, turn = self._project_transit_command(smooth_res)
            cmd = np.array([surge, turn, 0.0], dtype=np.float32)
        elif self.use_residual:
            pd = self._pd_action()
            if self._station_yaw is None:
                # Reduce the entire surge command during turns, including the PD contribution.
                heading_cos = math.cos(self._last_nav[1])
                alignment = float(np.clip(heading_cos / 0.5, 0.0, 1.0))
                surge = alignment * float(np.clip(pd[0] + 0.35 * smooth_res[0], 0.40, 1.0))
                if self._benchmark_wayfinding:
                    # Brake on approach so the hull can turn inside the arrival radius.
                    approach = float(np.clip((self._last_nav[0] - self.goal_radius) / 12.0, 0.0, 1.0))
                    # Near the waypoint, turn toward it before adding more forward thrust.
                    approach_alignment = max(0.0, 2.0 * heading_cos - 1.0)
                    alignment = (1.0 - approach) * approach_alignment + approach * alignment
                    surge = min(surge, alignment * (0.10 + 0.90 * approach ** 2))
                    if self.reliability_controller and self._last_nav[0] < 6.0 and heading_cos > 0.9:
                        yaw = self._nav_yaw
                        forward_speed = self._vel_ema @ np.array([math.cos(yaw), math.sin(yaw)])
                        surge = max(surge, float(np.clip(0.30 * (0.8 - forward_speed), 0.0, 0.27)))
                sway = 0.0
            else:
                compensating = self.reliability_controller and self._station_arrival_s is not None
                surge_limit, sway_limit = (0.68, 0.65) if compensating else (0.60, 0.55)
                if compensating:
                    position_margin = float(np.clip((3.0 - self._last_nav[0]) / 2.0, 0.0, 1.0))
                    yaw_error_deg = abs(math.degrees(wrap_angle(self._station_yaw - self._nav_yaw)))
                    yaw_margin = float(np.clip((30.0 - yaw_error_deg) / 20.0, 0.0, 1.0))
                    hold_authority = position_margin * yaw_margin
                    residual_scale = 0.10 * hold_authority
                    turn_scale = 0.06 * hold_authority
                else:
                    residual_scale, turn_scale = 0.18, 0.12
                surge = float(np.clip(pd[0] + residual_scale * smooth_res[0], -surge_limit, surge_limit))
                sway = float(np.clip(pd[2] + residual_scale * smooth_res[2], -sway_limit, sway_limit))
            if self._station_yaw is None:
                turn_scale = 0.40
            turn = float(np.clip(pd[1] + turn_scale * smooth_res[1], -0.75, 0.75))
            cmd = np.array([surge, turn, sway], dtype=np.float32)
        else:
            cmd = smooth_res

        surge, turn, sway = map(float, cmd)
        if self._station_yaw is None:
            left_thrust = np.clip(surge - turn, -1.0, 1.0) * self.max_thrust
            right_thrust = np.clip(surge + turn, -1.0, 1.0) * self.max_thrust
            applied_command = (left_thrust, right_thrust, 0.0, 0.0)
        else:
            cmd = 0.55 * self._prev_action + 0.45 * cmd
            surge, turn, sway = map(float, cmd)
            applied_command = station_thrusters(
                surge, turn, sway, self.max_thrust, self._thruster_angles,
            )
        self.node.send_command(*applied_command)
        elapsed = self.node.wait_sim_time(self.dt, timeout=30.0)
        self._elapsed += elapsed

        state = self.node.get_state()
        xy = self._gps_to_local_xy(state["lat"], state["lon"])

        # Low-pass filter finite-difference GPS velocity to damp 5 Hz sensor noise
        raw_vel = (xy - self._prev_xy) / elapsed
        self._vel_ema = 0.35 * raw_vel + 0.65 * self._vel_ema
        self._prev_xy = xy.copy()
        if self.reliability_controller and self._station_arrival_s is not None:
            error = self._goal_xy - xy
            candidate = self._station_integral + 0.070 * elapsed * error
            norm = np.linalg.norm(candidate)
            at_limit = abs(surge) >= 0.67 or abs(sway) >= 0.64
            if not at_limit or np.dot(error, self._station_integral) < 0:
                self._station_integral = candidate * min(1.0, 0.55 / max(norm, 1e-6))

        # Store the body command after task limits and smoothing.
        self._prev_action = cmd.copy()
        frame, dist, heading_error = self._build_frame(state, xy, self._vel_ema)
        self._history.append(frame)

        # --- Dense + Terminal Reward Shaping ---
        progress = self._prev_dist - dist
        self._prev_dist = dist

        leg = self._goal_xy - self._leg_start
        offset = xy - self._leg_start
        goal_norm = max(float(np.linalg.norm(leg)), 1e-6)
        cte = abs(float(leg[0] * offset[1] - leg[1] * offset[0])) / goal_norm

        yaw_error = None
        if self._station_yaw is None:
            reward = 5.0 * progress
        else:
            yaw_error = wrap_angle(self._station_yaw - state["yaw_rad"])
            reward = 1.5 * math.exp(-dist / 2.0) + math.cos(yaw_error)
        reward -= 0.1  # Time penalty: rewards faster arrival
        reward -= 0.02 * float(np.sum(smooth_res ** 2))  # Light penalty on unneeded residual
        reward -= 0.05 * float(np.sum(res_delta ** 2))  # Smoothness penalty against oscillation

        terminated = False
        truncated = False
        success = False
        collision = False
        hold_step = 0.0
        collision_reason = ("terrain_contact" if state["hull_grounded"] else
                            "lidar_collision" if state["min_lidar_dist"] < self.collision_dist else None)
        goal_index = self._goal_index
        goal_xy = self._goal_xy
        arrived = False

        if self._station_yaw is not None:
            # Transit and hold have separate clocks. A departure after arrival remains
            # part of the hold and contributes to both position and heading error.
            if self._station_arrival_s is not None or self._station_transit_seconds == 0:
                hold_step = min(elapsed, self._station_seconds - self._hold_elapsed)
                self._hold_elapsed += hold_step
                self._hold_squared_error += hold_step * dist ** 2
                self._hold_heading_error += hold_step * abs(yaw_error)
            if self._station_arrival_s is None and dist < self.goal_radius:
                self._station_arrival_s = self._elapsed
            if collision_reason:
                reward -= 100.0
                terminated = collision = True
            elif self._hold_elapsed >= self._station_seconds:
                terminated = not self._official_full_window
                success = (
                    self._hold_squared_error <= self.goal_radius ** 2 * self._hold_elapsed
                    and self._hold_heading_error <= math.radians(30) * self._hold_elapsed
                    and (self._station_transit_seconds == 0 or
                         self._station_arrival_s <= self._station_transit_seconds)
                )
            elif (not self._official_full_window and self._station_transit_seconds > 0 and self._station_arrival_s is None
                  and self._elapsed >= self._station_transit_seconds):
                truncated = True
        elif collision_reason:
            reward -= 100.0
            terminated = collision = True
        elif dist < self.goal_radius and self._goal_index + 1 == len(self._goals):
            arrived = True
            reward += 100.0
            terminated = True
            success = True
        elif self._step_count >= self.max_steps:
            truncated = True
        elif dist < self.goal_radius:
            arrived = True
            self._leg_start = self._goal_xy
            self._goal_index += 1
            self._goal_xy = self._goals[self._goal_index]
            next_frame, self._prev_dist, _ = self._build_frame(state, xy, self._vel_ema)
            self._fill_history(next_frame)

        if collision:
            self.node.stop()

        info = {
            "dist_to_goal": dist,
            "cte": cte,
            "success": success,
            "is_success": success,
            "collision": collision,
            "termination_reason": collision_reason or (
                "success" if success else "hold_threshold" if terminated else
                ("station_entry_timeout" if self._station_yaw is not None else "step_limit")
                if truncated else None
            ),
            "hidden_current_xy": self._current_xy,
            "xy": xy.copy(),
            "elapsed_sim_s": self._elapsed,
            "step_sim_s": elapsed,
            "yaw_error": yaw_error,
            "hold_step_s": hold_step,
            "arrival_sim_s": self._station_arrival_s,
            "task": "stationkeeping" if yaw_error is not None else
                    ("wayfinding" if len(self._goals) > 1 else "waypoint"),
        }
        left_angle, right_angle = state["thruster_angles"] or (None, None)
        info.update(
            goal_index=goal_index, goal_xy=goal_xy, arrived=arrived,
            left_thrust=applied_command[0], right_thrust=applied_command[1],
            left_azimuth_cmd_rad=applied_command[2], right_azimuth_cmd_rad=applied_command[3],
            heading_error_rad=heading_error, speed_mps=float(np.linalg.norm(self._vel_ema)),
            min_lidar_m=state["min_lidar_dist"], hull_grounded=state["hull_grounded"],
            left_azimuth_rad=left_angle, right_azimuth_rad=right_angle,
        )
        return self._get_stacked_obs(), float(reward), terminated, truncated, info

    def finish_official_trial(self):
        self.node.stop()
        if self._clear_wrench_on_close:
            self.gz.clear_current_wrench()
            self._clear_wrench_on_close = False

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if rclpy.ok():
                self.node.stop()
            if self._clear_wrench_on_close:
                self.gz.clear_current_wrench()
        finally:
            self.executor.shutdown()
            self._spin_thread.join()
            self.executor.remove_node(self.node)
            self.node.destroy_node()
            if self._owns_ros_context:
                rclpy.try_shutdown()


if __name__ == "__main__":
    from stable_baselines3.common.env_checker import check_env

    env = WamvCurrentEnv(max_current_speed=0.5, use_residual=True)
    try:
        check_env(env, warn=True)
        print("check_env PASSED!")
    finally:
        env.close()
