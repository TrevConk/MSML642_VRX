#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source /opt/ros/jazzy/setup.bash
source install/setup.bash
export GZ_SIM_RESOURCE_PATH="$PWD/rl_nav/worlds:$PWD/src/vrx/vrx_gz/models:$PWD/src/vrx/vrx_urdf/vrx_gazebo/models:$PWD/src/vrx/vrx_urdf:$PWD/install/wamv_description/share:$PWD/install/wamv_gazebo/share:${GZ_SIM_RESOURCE_PATH:-}"
run_dir=$(mktemp -d /tmp/msml642_vrx.XXXXXX)
trap 'rm -f -- "$run_dir/wamv.urdf"; rmdir -- "$run_dir"' EXIT
# Keep the original links, joints, GPS, IMU, and LiDAR. Camera image generation
# is unused by the navigation controller and expensive in software rendering.
xacro "$(ros2 pkg prefix wamv_gazebo)/share/wamv_gazebo/urdf/wamv_gazebo.urdf.xacro" \
    namespace:=wamv locked:=true vrx_sensors_enabled:=true thruster_config:=H |
    python3 -c '
import sys
import os
import xml.etree.ElementTree as ET
robot = ET.parse(sys.stdin)
for gazebo in robot.findall(".//gazebo"):
    for sensor in list(gazebo.findall("./sensor")):
        sensor_type = sensor.get("type", "")

        # Always remove unused cameras
        if sensor_type == "camera":
            gazebo.remove(sensor)

        # Optionally remove LiDAR for faster open-water training
        elif sensor_type in ("gpu_lidar", "lidar", "gpu_ray", "ray"):
            if os.getenv("VRX_USE_LIDAR", "1") == "0":
                gazebo.remove(sensor)

robot.write(sys.argv[1], encoding="utf-8")
' "$run_dir/wamv.urdf"
ros2 launch vrx_gz competition.launch.py "world:=${VRX_WORLD:-sydney_regatta_rl}" paused:=False \
    "headless:=${VRX_HEADLESS:-True}" "urdf:=$run_dir/wamv.urdf" "$@"
