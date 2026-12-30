# mercury

Official repo for ICMTC UGVC-2026 (`humble` branch — Ubuntu 22.04 / ROS 2 Humble).

## Prerequisites

- Ubuntu 22.04 LTS
- ROS 2 Humble
- Python 3.10
- `colcon` and `rosdep`
- Optional: Node.js/npm (for the web GUI in `communication/base/gui`), `kitty` (for `run.sh` / `turret.sh`)

> `src/rplidar_ros` in this repo is a ROS 1 (`catkin`) package. Skip it when building with `colcon` and install `ros-humble-rplidar-ros` from apt instead.

---

## Installation

### 1. Install ROS 2 Humble (skip if already installed)

```bash
# locale
sudo apt update && sudo apt install -y locales
sudo locale-gen en_US en_US.UTF-8
sudo update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8
export LANG=en_US.UTF-8

# repo setup
sudo apt install -y software-properties-common curl gnupg
sudo add-apt-repository -y universe
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
  -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" \
  | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null

# install
sudo apt update && sudo apt upgrade -y
sudo apt install -y ros-humble-desktop
source /opt/ros/humble/setup.bash
```

### 2. System tools & ROS 2 dependencies

```bash
# build tools and system utilities
sudo apt install -y \
  git build-essential \
  python3-colcon-common-extensions python3-rosdep python3-vcstool \
  python3-pip python3-venv python3-tk v4l-utils

# init rosdep (only needed once)
sudo rosdep init || true
rosdep update

# navigation, slam, localization
sudo apt install -y \
  ros-humble-navigation2 ros-humble-nav2-bringup \
  ros-humble-slam-toolbox ros-humble-robot-localization

# description, tf, ros2_control
sudo apt install -y \
  ros-humble-robot-state-publisher ros-humble-joint-state-publisher \
  ros-humble-xacro ros-humble-tf2-ros ros-humble-tf-transformations \
  ros-humble-ros2-control ros-humble-ros2-controllers \
  ros-humble-controller-manager ros-humble-ros2controlcli

# vision & rviz
sudo apt install -y \
  ros-humble-cv-bridge ros-humble-vision-opencv \
  ros-humble-image-transport ros-humble-rviz2

# gazebo simulation (Gazebo Harmonic — requires OSRF gazebo-stable apt repo; do not install ros-humble-ros-gz)
sudo apt install -y \
  gz-harmonic ros-humble-ros-gzharmonic

# real hardware drivers
sudo apt install -y \
  ros-humble-usb-cam ros-humble-nmea-navsat-driver \
  ros-humble-realsense2-camera ros-humble-rplidar-ros
```

### 3. Build `gz_ros2_control` (Gazebo Harmonic) & workspace

> `ros-humble-ros-gz*` and `ros-humble-gz-ros2-control` apt packages target Gazebo Fortress. Build `gz_ros2_control` from source against Harmonic in a separate underlay workspace (`~/gz_control_ws`), and skip those Fortress rosdep keys when setting up `mercury`.

```bash
# build gz_ros2_control (humble branch) against Gazebo Harmonic
mkdir -p ~/gz_control_ws/src
git clone https://github.com/ros-controls/gz_ros2_control.git -b humble ~/gz_control_ws/src/gz_ros2_control
cd ~/gz_control_ws
source /opt/ros/humble/setup.bash
export GZ_VERSION=harmonic
colcon build --packages-select gz_ros2_control --cmake-args -DBUILD_TESTING=OFF
source ~/gz_control_ws/install/setup.bash

# clone mercury humble branch
git clone -b humble https://github.com/AnkitRoyy/mercury.git ~/mercury
cd ~/mercury

# create venv with access to ROS 2 system packages
python3 -m venv ~/mercury_venv --system-site-packages
source ~/mercury_venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# install remaining package.xml deps (skip Fortress rosdep keys + catkin rplidar_ros) and build
rosdep install --from-paths src --ignore-src -r -y \
  --skip-keys="rplidar_ros ros_gz ros_gz_sim ros_gz_bridge gz_ros2_control"
colcon build --symlink-install --packages-skip rplidar_ros
source install/setup.bash
```

### 4. Add to `~/.bashrc`

```bash
# ROS 2 Humble
source /opt/ros/humble/setup.bash

# gz_ros2_control (Harmonic) underlay + mercury workspace
export GZ_VERSION=harmonic
source ~/gz_control_ws/install/setup.bash
source ~/mercury/install/setup.bash

# python venv (keep active for perception, turret_vision, hardware, comms)
source ~/mercury_venv/bin/activate

# gazebo paths (append to preserve ~/gz_control_ws plugin hook)
export GZ_SIM_RESOURCE_PATH="$(ros2 pkg prefix simulation 2>/dev/null)/share/simulation/models:$GZ_SIM_RESOURCE_PATH"
export GZ_SIM_SYSTEM_PLUGIN_PATH="/opt/ros/humble/lib:$GZ_SIM_SYSTEM_PLUGIN_PATH"
```

```bash
source ~/.bashrc
```

### 5. Serial permissions (real hardware)

```bash
# log out and back in after this
sudo usermod -aG dialout $USER

# check connected device paths
ls -l /dev/serial/by-id/
```

### 6. Web GUI deps (optional)

```bash
sudo apt install -y nodejs npm
cd ~/mercury/communication/base/gui
npm install
```

---

## Running

### Simulation

```bash
cd ~/mercury
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch bringup bringup_sim.launch.py
```

### Real Hardware

```bash
# default bringup
ros2 launch bringup bringup_real.launch.py

# test using a recorded video instead of usb_cam
ros2 launch bringup bringup_real.launch.py video_path:=/path/to/video.mp4 video_loop:=true

# other useful args
ros2 launch bringup bringup_real.launch.py swap_motors:=true show_telemetry:=false camera_hfov:=1.688
```

### Monitoring (`watchdog_monitor`)

```bash
# health + waypoints
ros2 launch watchdog_monitor watchdog.launch.py

# with terminal dashboard
ros2 launch watchdog_monitor watchdog.launch.py dashboard:=true

# standalone dashboard or telemetry GUI
ros2 launch watchdog_monitor dashboard.launch.py
ros2 run watchdog_monitor telemetry_window
```

### Turret Vision (Face Detection)

Start `watchdog_monitor` first so waypoint events trigger the task.

```bash
# terminal 1
ros2 launch watchdog_monitor watchdog.launch.py

# terminal 2 (lighting: super_cloudy, cloudy, partly_cloudy, sunny, very_bright, super_bright)
ros2 launch turret_vision turret_vision.launch.py \
  target_image:=$HOME/mercury/data/target.jpg \
  camera_device:=/dev/video4 \
  lighting_condition:=partly_cloudy

# if running scanner/turret/trigger manually
ros2 run turret_vision scanner --ros-args --params-file src/turret_vision/config/vision_params.yaml
ros2 run turret_vision turret  --ros-args --params-file src/turret_vision/config/vision_params.yaml
ros2 run turret_vision trigger --ros-args --params-file src/turret_vision/config/vision_params.yaml
```

### Mission Stack

```bash
# runs mission_setup, then watchdog + turret_vision + waypoint_sender
ros2 launch mission mission.launch.py
```

### Perception

```bash
ros2 launch perception perception.launch.py use_sim_time:=true

# also enable legacy Hough lane_detection node
ros2 launch perception perception.launch.py use_sim_time:=true enable_lane_detection:=true

# BEV carrot chasing node
ros2 run perception lane_bev_carrot

# interactive OpenVINO / HSV tuner
python3 ~/mercury/carrot_tuner.py
```

### Ground Station Comms

Set `ROVER_IP` and `BASE_IP` in `mercury.env`, then:

```bash
# rover side
python3 communication/rover/rover_logger.py &
python3 communication/rover/rover_bridge.py --gcs-ip <BASE_IP> --log-dir "$HOME/robot_logs"

# base station side
./scripts/base_comms.sh
```

> `run.sh`, `turret.sh`, and `scripts/rover_comms.sh` still point to `/opt/ros/jazzy/setup.zsh` (and `kitty`). Update those paths to Humble before running them directly.

---

## Common Commands

### Send a Navigation Goal (`map` frame)

```bash
ros2 topic pub --once /final_goal geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: map}, pose: {position: {x: 24.5, y: -22.4}, orientation: {w: 1.0}}}"
```

`orientation: {w: 1.0}` uses zero yaw. For a specific yaw θ (radians): `w = cos(θ/2)`, `z = sin(θ/2)`.

### Send a GPS Goal (real hardware)

```bash
# planner picks approach angle
ros2 run mission send_gps_goal --lat 28.75321 --lon 77.11765

# with heading (degrees, 0 = North clockwise)
ros2 run mission send_gps_goal --lat 28.75321 --lon 77.11765 --heading 90

# convert mission_params.yaml waypoints to lat/lon
ros2 run mission map_to_gps
```

### Manual Turret & Task Triggers

```bash
# pan / tilt / laser
ros2 topic pub --once /pan_deg std_msgs/msg/Float32 "{data: 30.0}"
ros2 topic pub --once /tilt_deg std_msgs/msg/Float32 "{data: 15.0}"
ros2 topic pub --once /laser_fire std_msgs/msg/Bool "{data: true}"

# fake waypoint event
ros2 topic pub --once /waypoint_reached std_msgs/msg/String \
  '{"data": "{\"event\": \"waypoint_reached\", \"waypoint\": {\"name\": \"WP-2\", \"index\": 2}}"}'

# start face detection directly
ros2 topic pub --once /start std_msgs/msg/Bool "{data: true}"
```

### Quick Debug

```bash
ros2 node list
ros2 topic list
ros2 topic hz /scan /camera/image_raw /odometry/filtered /gps
ros2 run tf2_tools view_frames
v4l2-ctl --list-devices
ros2 run logger logger_node
```

---

## Waypoints Config

Edit `src/watchdog_monitor/config/watchdog_params.yaml`:

```yaml
waypoints:
  ros__parameters:
    spawn_x: -21.0
    spawn_y: -47.0
    waypoints: [-19.0, -47.0, -15.0, -47.0, -21.0, -43.0]
    waypoint_names: ["WP-1", "WP-2", "WP-3"]
    arrival_radius: 0.5
```

`spawn_x`/`spawn_y` need to match the robot's spawn pose in the world.

---

## Key Topics

| Topic | Type | Publisher |
|---|---|---|
| `/system_status` | `std_msgs/String` (JSON) | `health` |
| `/system_alerts` | `std_msgs/String` (JSON) | `health` |
| `/waypoint_reached` | `std_msgs/String` (JSON) | `waypoints` |
| `/waypoint_status` | `std_msgs/String` (JSON) | `waypoints` |
| `/final_goal` | `geometry_msgs/PoseStamped` | External / `send_gps_goal` |
| `/start` | `std_msgs/Bool` | `trigger` |
| `/complete` | `std_msgs/Bool` | `scanner` |
| `/done` | `std_msgs/Bool` | `trigger` |
| `/match_found` | `std_msgs/Bool` | `recognition` |
| `/capture_request` | `std_msgs/Bool` | `scanner` |
| `/pan_deg`, `/tilt_deg` | `std_msgs/Float32` | `scanner` |
| `/laser_fire` | `std_msgs/Bool` | `scanner` |
| `/horizontal_error`, `/vertical_error` | `std_msgs/Float32` | `recognition` |

---

## Package Structure

```text
src/
├── bringup/           # sim & real launch files, twist_to_stamped
├── control/           # C++ control interfaces
├── description/       # URDF/xacro and controller configs
├── hardware/          # ESP32-S3, wheel odom, video cam, hardware.launch.py
├── localization/      # dual EKF, navsat_transform, slam_toolbox
├── logger/            # telemetry & system logger
├── mission/           # mission_setup, waypoint_sender, GPS goal tools
├── perception/        # lane costmap, BEV carrot chasing, pothole costmap
├── planning/          # Nav2 configs and BT XMLs
├── rplidar_ros/       # ROS 1 catkin package (skip in colcon build)
├── simulation/        # Gazebo world, track models, gps_relay
├── turret_vision/     # InsightFace recognition, scanner, turret, trigger
└── watchdog_monitor/  # health, waypoints, dashboard, telemetry_window
```

---

## Clean Build

```bash
rm -rf build/ install/ log/
colcon build --symlink-install --packages-skip rplidar_ros
source install/setup.bash
```

## Quick Fixes

- **`rplidar_ros` catkin error** → pass `--packages-skip rplidar_ros` and install `ros-humble-rplidar-ros`.
- **`cv_bridge` / NumPy crash** → make sure `numpy==1.26.4` is installed inside `~/mercury_venv`.
- **Missing `tf_transformations` / `transforms3d`** → `sudo apt install ros-humble-tf-transformations` and `pip install transforms3d`.
- **Missing `openvino` / `onnxruntime` / `insightface`** → activate `~/mercury_venv` and run `pip install -r requirements.txt`.
- **Missing `tkinter` or `v4l2-ctl`** → `sudo apt install python3-tk v4l-utils`.
- **Serial permission denied** → `sudo usermod -aG dialout $USER`, then log out and back in.
