import math
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, LaserScan, NavSatFix
from std_msgs.msg import Float64


def quat_to_yaw(x: float, y: float, z: float, w: float) -> float:
    """Convert quaternion to heading (yaw) in radians."""
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


class WamvIO(Node):
    """Monitors WAM-V sensors (outputs) and publishes/tracks thruster commands (inputs)."""

    def __init__(self):
        super().__init__('wamv_io_monitor')

        # Latest sensor readings & command state
        self.state = {
            'lat': None,
            'lon': None,
            'yaw_rad': None,
            'yaw_rate': None,
            'accel_xy': (None, None),
            'min_lidar_dist': None,
            'cmd_left_thrust': 0.0,
            'cmd_right_thrust': 0.0,
            'cmd_left_pos': 0.0,
            'cmd_right_pos': 0.0,
        }

        # --- Publishers (Inputs to WAM-V) ---
        self.pub_left_thrust = self.create_publisher(Float64, '/wamv/thrusters/left/thrust', 10)
        self.pub_right_thrust = self.create_publisher(Float64, '/wamv/thrusters/right/thrust', 10)
        self.pub_left_pos = self.create_publisher(Float64, '/wamv/thrusters/left/pos', 10)
        self.pub_right_pos = self.create_publisher(Float64, '/wamv/thrusters/right/pos', 10)

        # --- Subscribers (Outputs from WAM-V Sensors) ---
        self.create_subscription(
            NavSatFix, '/wamv/sensors/gps/gps/fix', self._gps_cb, qos_profile_sensor_data
        )
        self.create_subscription(
            Imu, '/wamv/sensors/imu/imu/data', self._imu_cb, qos_profile_sensor_data
        )
        self.create_subscription(
            LaserScan, '/wamv/sensors/lidars/lidar_wamv_sensor/scan', self._lidar_cb, qos_profile_sensor_data
        )

        # --- Subscribers (Mirror current thruster commands from any source) ---
        self.create_subscription(Float64, '/wamv/thrusters/left/thrust', self._lt_cb, 10)
        self.create_subscription(Float64, '/wamv/thrusters/right/thrust', self._rt_cb, 10)
        self.create_subscription(Float64, '/wamv/thrusters/left/pos', self._lp_cb, 10)
        self.create_subscription(Float64, '/wamv/thrusters/right/pos', self._rp_cb, 10)

        # Print telemetry at 2 Hz
        self.create_timer(0.5, self.print_status)

    # --- Sensor Callbacks ---
    def _gps_cb(self, msg: NavSatFix):
        self.state['lat'] = msg.latitude
        self.state['lon'] = msg.longitude

    def _imu_cb(self, msg: Imu):
        q = msg.orientation
        self.state['yaw_rad'] = quat_to_yaw(q.x, q.y, q.z, q.w)
        self.state['yaw_rate'] = msg.angular_velocity.z
        self.state['accel_xy'] = (msg.linear_acceleration.x, msg.linear_acceleration.y)

    def _lidar_cb(self, msg: LaserScan):
        ranges = np.asarray(msg.ranges, dtype=np.float32)
        valid = ranges[np.isfinite(ranges) & (ranges >= msg.range_min) & (ranges <= msg.range_max)]
        self.state['min_lidar_dist'] = float(np.min(valid)) if valid.size > 0 else float('inf')

    # --- Thruster Feedback Callbacks ---
    def _lt_cb(self, msg: Float64): self.state['cmd_left_thrust'] = msg.data
    def _rt_cb(self, msg: Float64): self.state['cmd_right_thrust'] = msg.data
    def _lp_cb(self, msg: Float64): self.state['cmd_left_pos'] = msg.data
    def _rp_cb(self, msg: Float64): self.state['cmd_right_pos'] = msg.data

    # --- Control Methods ---
    def send_command(
        self,
        left_thrust: float,
        right_thrust: float,
        left_pos: float = 0.0,
        right_pos: float = 0.0,
    ):
        """Publish thrust (Newtons) and azimuth angle (radians) to both thrusters."""
        self.pub_left_thrust.publish(Float64(data=float(left_thrust)))
        self.pub_right_thrust.publish(Float64(data=float(right_thrust)))
        self.pub_left_pos.publish(Float64(data=float(left_pos)))
        self.pub_right_pos.publish(Float64(data=float(right_pos)))

    def stop(self):
        self.send_command(0.0, 0.0, 0.0, 0.0)

    def get_state(self) -> dict:
        return dict(self.state)

    def print_status(self):
        s = self.state
        yaw_deg = math.degrees(s['yaw_rad']) if s['yaw_rad'] is not None else float('nan')
        lat = s['lat'] if s['lat'] is not None else float('nan')
        lon = s['lon'] if s['lon'] is not None else float('nan')
        lidar = s['min_lidar_dist'] if s['min_lidar_dist'] is not None else float('nan')
        yaw_rate = s['yaw_rate'] if s['yaw_rate'] is not None else float('nan')

        self.get_logger().info(
            f"IN  | Thrust(L/R): {s['cmd_left_thrust']:6.1f}, {s['cmd_right_thrust']:6.1f} N | "
            f"Pos(L/R): {s['cmd_left_pos']:+.2f}, {s['cmd_right_pos']:+.2f} rad\n"
            f"OUT | GPS: ({lat:.6f}, {lon:.6f}) | Yaw: {yaw_deg:6.1f} deg ({yaw_rate:+.2f} rad/s) | "
            f"Min LiDAR: {lidar:.2f} m"
        )


def main():
    rclpy.init()
    node = WamvIO()

    # Optional: uncomment to test a 3-second forward pulse via code
    # node.send_command(left_thrust=300.0, right_thrust=300.0)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.stop()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()