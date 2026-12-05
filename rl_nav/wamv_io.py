import math
import threading
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, JointState, LaserScan, NavSatFix
from std_msgs.msg import Float64


def quat_to_yaw(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


class WamvIO(Node):
    """Thread-safe ROS 2 interface for WAM-V sensors and thrusters."""

    def __init__(self, num_lidar_sectors: int = 8, max_lidar_range: float = 30.0, verbose: bool = False):
        super().__init__("wamv_io_rl")
        self._lock = threading.Lock()
        self._clock_changed = threading.Condition()
        self._sim_time = None
        self.num_lidar_sectors = num_lidar_sectors
        self.max_lidar_range = max_lidar_range

        self.state = {
            "lat": None,
            "lon": None,
            "yaw_rad": None,
            "yaw_rate": 0.0,
            "thruster_angles": None,
            "lidar_sectors": np.ones(num_lidar_sectors, dtype=np.float32),
            "min_lidar_dist": max_lidar_range,
        }

        self.pub_left_thrust = self.create_publisher(Float64, "/wamv/thrusters/left/thrust", 10)
        self.pub_right_thrust = self.create_publisher(Float64, "/wamv/thrusters/right/thrust", 10)
        self.pub_left_pos = self.create_publisher(Float64, "/wamv/thrusters/left/pos", 10)
        self.pub_right_pos = self.create_publisher(Float64, "/wamv/thrusters/right/pos", 10)

        self.create_subscription(NavSatFix, "/wamv/sensors/gps/gps/fix", self._gps_cb, qos_profile_sensor_data)
        self.create_subscription(Imu, "/wamv/sensors/imu/imu/data", self._imu_cb, qos_profile_sensor_data)
        self.create_subscription(Clock, "/clock", self._clock_cb, qos_profile_sensor_data)
        self.create_subscription(JointState, "/wamv/joint_states", self._joint_cb, qos_profile_sensor_data)
        self.create_subscription(
            LaserScan, "/wamv/sensors/lidars/lidar_wamv_sensor/scan", self._lidar_cb, qos_profile_sensor_data
        )

        if verbose:
            self.create_timer(1.0, self._log_status)

    def _clock_cb(self, msg: Clock):
        with self._clock_changed:
            self._sim_time = msg.clock.sec + msg.clock.nanosec * 1e-9
            self._clock_changed.notify_all()

    def wait_sim_time(self, duration: float, timeout: float = 10.0) -> float:
        with self._clock_changed:
            if not self._clock_changed.wait_for(lambda: self._sim_time is not None, timeout):
                raise RuntimeError("No simulation clock received on /clock")
            start = self._sim_time
            if not self._clock_changed.wait_for(lambda: self._sim_time >= start + duration, timeout):
                raise RuntimeError("Simulation clock stopped advancing")
            return self._sim_time - start

    def _gps_cb(self, msg: NavSatFix):
        with self._lock:
            self.state["lat"] = msg.latitude
            self.state["lon"] = msg.longitude

    def _imu_cb(self, msg: Imu):
        q = msg.orientation
        with self._lock:
            self.state["yaw_rad"] = quat_to_yaw(q.x, q.y, q.z, q.w)
            self.state["yaw_rate"] = msg.angular_velocity.z

    def _joint_cb(self, msg: JointState):
        positions = dict(zip(msg.name, msg.position))
        left = positions.get("wamv/left_chassis_engine_joint")
        right = positions.get("wamv/right_chassis_engine_joint")
        if left is not None and right is not None:
            with self._lock:
                self.state["thruster_angles"] = (left, right)

    def _lidar_cb(self, msg: LaserScan):
        ranges = np.asarray(msg.ranges, dtype=np.float32)
        invalid = ~np.isfinite(ranges) | (ranges < msg.range_min) | (ranges > self.max_lidar_range)
        ranges = np.where(invalid, self.max_lidar_range, ranges)

        sectors = np.array_split(ranges, self.num_lidar_sectors)
        binned = np.array(
            [float(np.min(s)) / self.max_lidar_range if s.size > 0 else 1.0 for s in sectors],
            dtype=np.float32,
        )
        with self._lock:
            self.state["lidar_sectors"] = np.clip(binned, 0.0, 1.0)
            self.state["min_lidar_dist"] = float(np.min(ranges)) if ranges.size > 0 else self.max_lidar_range

    def send_command(self, left_thrust: float, right_thrust: float, left_pos: float = 0.0, right_pos: float = 0.0):
        self.pub_left_thrust.publish(Float64(data=float(left_thrust)))
        self.pub_right_thrust.publish(Float64(data=float(right_thrust)))
        self.pub_left_pos.publish(Float64(data=float(left_pos)))
        self.pub_right_pos.publish(Float64(data=float(right_pos)))

    def stop(self):
        self.send_command(0.0, 0.0, 0.0, 0.0)

    def is_ready(self) -> bool:
        with self._lock:
            return self.state["lat"] is not None and self.state["yaw_rad"] is not None

    def get_state(self) -> dict:
        with self._lock:
            return {
                "lat": self.state["lat"],
                "lon": self.state["lon"],
                "yaw_rad": self.state["yaw_rad"],
                "yaw_rate": self.state["yaw_rate"],
                "thruster_angles": self.state["thruster_angles"],
                "lidar_sectors": self.state["lidar_sectors"].copy(),
                "min_lidar_dist": self.state["min_lidar_dist"],
            }

    def _log_status(self):
        s = self.get_state()
        self.get_logger().info(f"GPS=({s['lat']}, {s['lon']}) Yaw={s['yaw_rad']} MinLiDAR={s['min_lidar_dist']:.2f}")
