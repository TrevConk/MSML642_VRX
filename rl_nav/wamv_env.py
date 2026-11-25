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
from rl_nav.wamv_io import WamvIO


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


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
        residual_scale: float = 0.6,
        start_pose: tuple[float, float, float, float] = (-532.0, 162.0, 0.1, 1.0),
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

        # ROS 2 setup in a background thread
        if not rclpy.ok():
            rclpy.init()
        self.node = WamvIO(num_lidar_sectors=8, max_lidar_range=30.0)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self._spin_thread = threading.Thread(target=self.executor.spin, daemon=True)
        self._spin_thread.start()

        self.gz = GazeboVRXUtils()

        # Action: [surge, turn] residual (or raw command if use_residual=False) in [-1, 1]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # Frame: [dist_norm, sin_err, cos_err, vx_b, vy_b, yaw_rate, 8x lidar, 2x prev_cmd] = 16
        self.frame_dim = 16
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
        self._prev_dist = 0.0
        self._prev_action = np.zeros(2, dtype=np.float32)
        self._last_nav = (0.0, 0.0, 0.0)  # (dist, heading_err, yaw_rate)
        self._current_xy = (0.0, 0.0)
        self._step_count = 0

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
        surge = float(np.clip(dist / 8.0, 0.25, 0.85))
        turn = float(np.clip(1.5 * heading_err - 0.3 * yaw_rate, -1.0, 1.0))
        return np.array([surge, turn], dtype=np.float32)

    def _build_frame(self, state: dict, xy: np.ndarray, vel_world: np.ndarray) -> tuple[np.ndarray, float, float]:
        yaw = state["yaw_rad"]
        dx = float(self._goal_xy[0] - xy[0])
        dy = float(self._goal_xy[1] - xy[1])
        dist = math.hypot(dx, dy)

        goal_bearing = math.atan2(dy, dx)
        heading_err = wrap_angle(goal_bearing - yaw)

        # Rotate world velocity into boat body frame
        c, s = math.cos(yaw), math.sin(yaw)
        vx_body = c * vel_world[0] + s * vel_world[1]
        vy_body = -s * vel_world[0] + c * vel_world[1]

        self._last_nav = (dist, heading_err, float(state["yaw_rate"]))

        frame = np.concatenate([
            np.array([
                min(dist / 50.0, 2.0),
                math.sin(heading_err),
                math.cos(heading_err),
                np.clip(vx_body / 5.0, -2.0, 2.0),
                np.clip(vy_body / 5.0, -2.0, 2.0),
                np.clip(state["yaw_rate"] / 2.0, -2.0, 2.0),
            ], dtype=np.float32),
            state["lidar_sectors"],
            self._prev_action,
        ])
        return frame, dist, heading_err

    def _get_stacked_obs(self) -> np.ndarray:
        return np.concatenate(list(self._history), axis=0).astype(np.float32)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self._step_count = 0
        self._prev_action = np.zeros(2, dtype=np.float32)

        # 1. Stop thrusters, clear previous current, teleport WAM-V to start
        self.node.stop()
        self.gz.clear_current_wrench()
        self.gz.set_pose(*self.start_pose)
        time.sleep(0.5)  # Allow physics & GPS/IMU to settle

        self._wait_for_sensors()
        state = self.node.get_state()

        # Anchor local ENU frame at episode start GPS
        self._origin_lat = state["lat"]
        self._origin_lon = state["lon"]
        xy = np.zeros(2, dtype=np.float32)
        self._prev_xy = xy.copy()

        # 2. Sample a random waypoint ahead of the boat (+/- 60 deg of initial heading)
        dist = float(self.np_random.uniform(*self.waypoint_range))
        angle = state["yaw_rad"] + float(self.np_random.uniform(-math.pi / 3.0, math.pi / 3.0))
        self._goal_xy = np.array([dist * math.cos(angle), dist * math.sin(angle)], dtype=np.float32)

        # 3. Sample and inject hidden water current (NOT included in observation)
        if self.max_current_speed > 0.0:
            speed = float(self.np_random.uniform(0.0, self.max_current_speed))
            c_dir = float(self.np_random.uniform(-math.pi, math.pi))
            self._current_xy = (speed * math.cos(c_dir), speed * math.sin(c_dir))
            fx, fy = self.gz.compute_current_force(self._current_xy)
            self.gz.apply_current_wrench(fx, fy)
        else:
            self._current_xy = (0.0, 0.0)

        frame, init_dist, _ = self._build_frame(state, xy, np.zeros(2, dtype=np.float32))
        self._prev_dist = init_dist
        self._history.clear()
        for _ in range(self.history_len):
            self._history.append(frame.copy())

        info = {"goal_xy": self._goal_xy.tolist(), "hidden_current_xy": self._current_xy}
        return self._get_stacked_obs(), info

    def step(self, action):
        self._step_count += 1
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)

        # Combine PD base with learned residual correction
        if self.use_residual:
            cmd = np.clip(self._pd_action() + self.residual_scale * action, -1.0, 1.0)
        else:
            cmd = action

        surge, turn = float(cmd[0]), float(cmd[1])

        # Mix (surge, turn) into differential thruster Newtons (+turn = CCW / left)
        left_thrust = np.clip(surge - turn, -1.0, 1.0) * self.max_thrust
        right_thrust = np.clip(surge + turn, -1.0, 1.0) * self.max_thrust
        self.node.send_command(left_thrust, right_thrust, 0.0, 0.0)

        time.sleep(self.dt)

        state = self.node.get_state()
        xy = self._gps_to_local_xy(state["lat"], state["lon"])
        vel_world = (xy - self._prev_xy) / self.dt
        self._prev_xy = xy.copy()

        # Store executed command in history so TD3 observes actual control effort
        self._prev_action = cmd.copy()
        frame, dist, heading_err = self._build_frame(state, xy, vel_world)
        self._history.append(frame)

        # --- Dense + Terminal Reward Shaping ---
        progress = self._prev_dist - dist
        self._prev_dist = dist

        reward = 5.0 * progress                             # Dominant signal: closing distance
        reward -= 0.1 * abs(heading_err)                    # Penalty for off-heading drift
        reward -= 0.02 * float(np.sum(action ** 2))         # Light penalty on unnecessary residual
        reward -= 0.1                                       # Time penalty: rewards faster arrival

        terminated = False
        truncated = False
        success = False
        collision = False

        if dist < self.goal_radius:
            reward += 100.0
            terminated = True
            success = True
        elif state["min_lidar_dist"] < self.collision_dist:
            reward -= 100.0
            terminated = True
            collision = True
        elif self._step_count >= self.max_steps:
            truncated = True

        info = {
            "dist_to_goal": dist,
            "success": success,
            "collision": collision,
            "hidden_current_xy": self._current_xy,
        }
        return self._get_stacked_obs(), float(reward), terminated, truncated, info

    def close(self):
        self.node.stop()
        self.gz.clear_current_wrench()
        self.executor.shutdown()
        self.node.destroy_node()


if __name__ == "__main__":
    from stable_baselines3.common.env_checker import check_env

    env = WamvCurrentEnv(max_current_speed=0.5, use_residual=True)
    try:
        check_env(env, warn=True)
        print("check_env PASSED!")
    finally:
        env.close()