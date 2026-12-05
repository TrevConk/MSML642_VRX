# MSML642 WAM-V Residual TD3 Navigation

A single task-aware **Residual TD3** policy controls the WAM-V Unmanned Surface Vehicle (USV) across **Waypoint navigation**, **VRX Wayfinding**, and **VRX Station Keeping** in Gazebo Harmonic with ROS 2 Jazzy. The observation space uses four stacked 15-feature frames (60 dimensions total) processed by a two-layer (`128 × 128`) MLP policy. Water current is applied strictly as a simulator disturbance and is **never** included in the policy's observations.

Project evaluation is scoped strictly to waypoint navigation, VRX Wayfinding, and VRX Station Keeping across calm (`0.0 m/s`), moderate (`0.6 m/s`), and strong (`1.2 m/s`) hidden current regimes. Perception, acoustic perception/tracking, wildlife encounter, path following, and scan/dock/deliver benchmarks are excluded.

---

## 1. Complete Setup (Ubuntu 24.04 / WSL2)

Run all commands from the repository root in Bash using a repository path without spaces.

### System Packages & ROS 2 Jazzy + Gazebo Harmonic
Install ROS 2 Jazzy, `ros_gz` (which supplies Gazebo Harmonic), `xacro`, and `colcon` following the official ROS 2 Jazzy and Gazebo Harmonic ROS pairing documentation:

```bash
sudo apt update
sudo apt install -y git python3.12-venv python3-rosdep python3-colcon-common-extensions \
  ros-jazzy-ros-base ros-jazzy-ros-gz ros-jazzy-xacro

if [ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]; then
  sudo rosdep init
fi
rosdep update