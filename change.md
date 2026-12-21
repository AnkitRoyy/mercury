# Parameter & Configuration Changes (`mppi-planner`)

This document records every parameter and configuration change made on the `mppi-planner` branch, why each change was made, what issue it fixed, and a reusable prompt template for retuning parameters after real-hardware testing.

---

## 1. Local Planner Migration: DWB → MPPI & BT Rate (`src/planning/config/nav2_params.yaml`)

Replaced `dwb_core::DWBLocalPlanner` with `nav2_mppi_controller::MPPIController` in [nav2_params.yaml](file:///home/tushar/mercury/src/planning/config/nav2_params.yaml#L26-L162).

### Controller Server & MPPI Core
| Parameter | Old | New | Description & Why Changed | What It Fixed |
| :--- | :--- | :--- | :--- | :--- |
| `controller_frequency` | *(implicit 20.0)* | `20.0` | Explicit control loop frequency (Hz). Paired with `model_dt: 0.05`. | Ensures MPPI `model_dt` stays locked to `1.0 / controller_frequency`. |
| `FollowPath.plugin` | `"dwb_core::DWBLocalPlanner"` | `"nav2_mppi_controller::MPPIController"` | Switches Nav2 local planner from DWB to sampling-based MPPI. | Smoother trajectory rollouts around lane boundaries and obstacles without DWB jerky switching. |
| `time_steps` | *(DWB `sim_time: 2.0`)* | `40` | Rollout horizon steps (`40 × 0.05 s = 2.0 s` lookahead). | Matches 2.0 s horizon for `0.12 m/s` rover speed within CPU budget. |
| `model_dt` | *(N/A)* | `0.05` | Integration step size (`s`). Must equal `1.0 / controller_frequency`. | Required by MPPI controller initialization (`20.0 Hz -> 0.05 s`). |
| `batch_size` | *(DWB `8 × 21`)* | `800` | Number of sampled trajectories per cycle. | Gives dense coverage of forward/turning rollouts without overloading WSL2/CPU. |
| `iteration_count` | *(N/A)* | `1` | MPPI optimizer iterations per tick. | Keeps 20 Hz loop timing within budget. |
| `prune_distance` | *(N/A)* | `1.5` | Distance (`m`) behind robot to prune passed global path poses. | Prevents MPPI from looking backward at already-passed path points. |
| `transform_tolerance` | `0.5` | `1.0` | Allowed TF age (`s`) when transforming `map`-frame path into `odom`. | Prevents transient `Transform data too old` aborts under Gazebo/CPU load. |
| `temperature` / `gamma` | *(N/A)* | `0.3` / `0.015` | Softmax temperature and smoothness regularization weight. | Produces smooth steering commands without twitching. |
| `motion_model` | *(N/A)* | `"DiffDrive"` | Kinematic rollout model matching differential-drive rover. | Ensures sampled trajectories are kinematically feasible. |
| `reset_period` / `regenerate_noises` / `visualize` | *(N/A)* | `1.0` / `false` / `false` | Noise reset period (`s`) and debug visualization off. | Avoids per-tick noise allocation and MarkerArray overhead. |

### MPPI Velocity & Sampling Limits
| Parameter | Old | New | Description & Why Changed | What It Fixed |
| :--- | :--- | :--- | :--- | :--- |
| `vx_std` / `vy_std` / `wz_std` | *(N/A)* | `0.06` / `0.0` / `0.15` | Sampling standard deviations for linear (`m/s`) and angular (`rad/s`) velocities. | Explores forward speeds (`0..0.12 m/s`) and smooth turns (`±0.25 rad/s`). |
| `vx_max` / `vx_min` | `max_vel_x: 0.12` / `min_vel_x: 0.0` | `0.12` / `0.0` | Forward-only speed bounds (`m/s`), no reverse. | Matches safe rover speed and hardware limits. |
| `vy_max` | *(N/A)* | `0.0` | Lateral velocity (`m/s`), zero for diff-drive. | Enforces non-holonomic constraint. |
| `wz_max` | `max_vel_theta: 0.25` | `0.25` | Max angular velocity (`rad/s`). | Matches `esp32_s3_driver` `max_angular_vel` (`0.25 rad/s`). |

### MPPI Critics
*(Note: `VelocityDeadbandCritic` was intentionally omitted because a `wz` deadband around `0.0` penalizes straight-line driving.)*

| Critic | Key Parameters | Why Changed & What It Fixed |
| :--- | :--- | :--- |
| `ConstraintCritic` | `cost_weight: 4.0` | Enforces `vx_min`/`vx_max`/`wz_max` bounds cleanly. |
| `CostCritic` | `cost_weight: 3.81`, `critical_cost: 300.0`, `consider_footprint: true`, `collision_cost: 1000000.0`, `near_goal_distance: 1.0`, `trajectory_point_step: 2` | Replaces DWB `BaseObstacle`/`ObstacleFootprint`; steers around `local_costmap` obstacles using full robot footprint. |
| `GoalCritic` | `cost_weight: 5.0`, `threshold_to_consider: 1.4` | Pulls trajectories smoothly toward goal within 1.4 m. |
| `GoalAngleCritic` | `cost_weight: 1.5`, `threshold_to_consider: 0.5` | Low weight prevents spinning in place at intermediate carrots. |
| `PreferForwardCritic` | `cost_weight: 5.0`, `threshold_to_consider: 0.5` | Encourages forward progress over unnecessary in-place turning. |
| `PathAlignCritic` | `cost_weight: 10.0`, `max_path_occupancy_ratio: 0.07`, `trajectory_point_step: 4`, `threshold_to_consider: 0.5`, `offset_from_furthest: 12`, `use_path_orientations: false` | Keeps rover aligned with `SmacPlanner2D` global path without locking onto noisy path yaw. |
| `PathFollowCritic` | `cost_weight: 5.0`, `offset_from_furthest: 5`, `threshold_to_consider: 1.4` | Advances along the global path smoothly. |
| `PathAngleCritic` | `cost_weight: 2.0`, `offset_from_furthest: 4`, `threshold_to_consider: 0.5`, `max_angle_to_furthest: 1.0`, `mode: 0` | Prevents sharp backward/off-path heading deviations. |

### Behavior Tree Navigator
| Parameter | Old | New | Description & Why Changed | What It Fixed |
| :--- | :--- | :--- | :--- | :--- |
| `bt_navigator.bt_loop_duration` | *(implicit 10 ms)* | `50` | BT tick period in milliseconds (`20 Hz` instead of `100 Hz`). | Fixes `[BehaviorTreeEngine]: Behavior Tree tick rate 100.00 was exceeded!` warning and lowers CPU load. |

---

## 2. SLAM Toolbox TF & Scan Queue Tuning (`src/localization/launch/slam.launch.py`)

Updated `async_slam_toolbox_node` parameters in [slam.launch.py](file:///home/tushar/mercury/src/localization/launch/slam.launch.py#L36-L47).

| Parameter | Old | New | Description & Why Changed | What It Fixed |
| :--- | :--- | :--- | :--- | :--- |
| `scan_queue_size` | `20` | `1` | Keeps only the newest LiDAR scan instead of buffering up to 2.0 s of 10 Hz scans. | Stopped `slam_toolbox` from processing 2-second-old queued scans, which caused `map -> odom` timestamps to lag behind `/clock`. |
| `minimum_travel_distance` | `0.02` | `0.2` | Minimum translation (`m`) before inserting a new SLAM pose-graph node. | Stopped `slam_toolbox` from adding nodes every 2 cm and choking Ceres under CPU load. |
| `minimum_travel_heading` | `0.02` | `0.15` | Minimum rotation (`rad`) before inserting a new SLAM pose-graph node. | Reduces unnecessary graph growth during small steering corrections. |
| `minimum_time_interval` | *(implicit 0.5)* | `0.2` | Minimum sim-time interval (`s`) between processed scans. | Keeps `map -> odom` stamp updating frequently (`<= 0.2 s` cadence) when moving. |
| `map_update_interval` | `0.3` | `1.5` | How often (`s`) `/map` OccupancyGrid is rasterized and published. | Frees CPU from 3.3 Hz full-map rasterization while keeping `/map` fresh for `global_costmap`. |
| `transform_publish_period` | *(implicit 0.05)* | `0.05` | Explicit `map -> odom` TF broadcast rate (`20 Hz`). | Ensures continuous TF publishing. |
| `transform_timeout` | `0.2` | `0.5` | Future-stamp offset (`s`) added to `map -> odom` TF header stamp. | Prevents `[tf_help]: Transform data too old when converting from map to odom` in `controller_server`. |

---

## 3. Lane Carrot & Perception Launch (`src/bringup/launch/bringup_base.launch.py` & `src/perception/perception/lane_bev_carrot_node.py`)

Updated carrot distance, projection range, clearance, and added runtime `use_carrot` toggle in [bringup_base.launch.py](file:///home/tushar/mercury/src/bringup/launch/bringup_base.launch.py#L35-L142) and [lane_bev_carrot_node.py](file:///home/tushar/mercury/src/perception/perception/lane_bev_carrot_node.py#L133-L155).

| Parameter | Old | New | Description & Why Changed | What It Fixed |
| :--- | :--- | :--- | :--- | :--- |
| `use_carrot` *(CLI + param)* | *(none)* | `true` | Launch arg & live ROS parameter (`ros2 param set /lane_bev_carrot use_carrot false`). | Allows switching between intermediate lane-carrot tracking (`true`) and direct `/final_goal` forwarding (`false`) without restarting. |
| `carrot_dist_m` | `1.6` | `2.5` | Nominal lookahead distance (`m`) for intermediate lane carrot. | Gives MPPI a smoother, farther target so the rover doesn't wobble chasing a close 1.6 m carrot. |
| `max_proj_m` | `5.0` | `6.0` | Maximum BEV ground projection distance (`m`). | Supports the longer 2.5 m–4.5 m carrot lookahead. |
| `max_carrot_dist_m` | `3.5` | `4.5` | Maximum clamped carrot distance (`m`) along the lane. | Allows `carrot_dist_m: 2.5` + obstacle-avoidance extension without premature clamping. |
| `min_clear_m` | `0.70` *(node default)* | `0.85` | Minimum clearance (`m`) required around candidate carrot points. | Keeps carrots further from lane walls/obstacles for wider rover footprint. |
| `safety_radius` | `0.55` (launch) / `0.45` (node) | `0.50` | Unified robot safety radius (`m`) between launch and node default. | Matches `local_costmap` `0.50 m` footprint half-width and `obstacle_min_range: 0.50`. |

---

## 4. Lane Costmap Gradient & Decay (`src/perception/perception/lane_costmap_node.py` & `src/perception/launch/perception.launch.py`)

Updated lane cost shaping in [lane_costmap_node.py](file:///home/tushar/mercury/src/perception/perception/lane_costmap_node.py#L262-L513) and comment in [perception.launch.py](file:///home/tushar/mercury/src/perception/launch/perception.launch.py#L108-L110).

| Setting / Parameter | Old | New | Description & Why Changed | What It Fixed |
| :--- | :--- | :--- | :--- | :--- |
| Outer lane wall cost | `100` (lethal) | `95` (high non-lethal) | Outer lane boundary cell value in `/lane_costmap`. | Lets `SmacPlanner2D` escape/cross if temporarily pushed onto a lane edge instead of failing with `0 poses`. |
| U-shaped interior gradient | `0` everywhere inside | `0` (center), `30` (mid-shoulder), `65` (outer shoulder) | Soft lane-centering cost profile (`abs(frac)` `<=0.35 -> 0`, `<=0.70 -> 30`, `>0.70 -> 65`). | Guides `SmacPlanner2D` toward the lane centerline naturally. |
| Expiry threshold (`_grid >= 30`) | `_grid == 100` | `_grid >= 30` | Decays both `95` lane walls and `30`/`65` shoulders after `_decay_sec` (`1.0 s`). | Prevents old shoulder/wall costs from lingering after the rover moves past. |
| Footprint clear threshold (`_grid >= 90`) | `_grid == 100` | `_grid >= 90` | Clears `95`-cost walls inside the robot footprint. | Prevents self-trapping inside the rover's own footprint. |
| `publish_rate` / `process_every_n` | `2.0` / `2` | `2.0` / `2` | Kept at `2.0 Hz` / every 2nd frame in `perception.launch.py`. | Keeps CPU headroom free for Nav2 MPPI and SLAM. |

---

## 5. Supporting Non-Parameter Updates

- [src/planning/package.xml](file:///home/tushar/mercury/src/planning/package.xml): Replaced `<depend>dwb_core</depend>` with `<depend>nav2_mppi_controller</depend>`.
- [src/watchdog_monitor/watchdog_monitor/health.py](file:///home/tushar/mercury/src/watchdog_monitor/watchdog_monitor/health.py): Updated `/controller_server` diagnostic hint to `MPPI critic config`.
- [src/perception/perception/pothole_costmap_node.py](file:///home/tushar/mercury/src/perception/perception/pothole_costmap_node.py): Updated docstring reference `DWB` → `MPPI`.

---

## 6. Reusable Prompt for Post-Real-Test Parameter Tuning

Copy and edit the `[REPLACE: ...]` blocks below after testing on the real rover, then paste the prompt to apply the new values **and** automatically update all coupled parameters across the codebase:

```text
Update the Mercury rover parameters based on my real-hardware test results below, and automatically update every coupled/dependent parameter across planning, perception, localization, and bringup so nothing conflicts or breaks:

[REPLACE: DESCRIBE WHAT HAPPENED IN REAL TEST — e.g. "Rover is too slow on straight lanes, oscillates slightly at 2.5m carrot, and real LiDAR runs at 15Hz on Jetson/NUC"]

Apply these exact parameter changes (delete any line you don't want to change):
- Max forward speed (vx_max): [REPLACE: e.g. 0.25] m/s
- Max angular speed (wz_max): [REPLACE: e.g. 0.40] rad/s
- Controller frequency: [REPLACE: e.g. 20.0] Hz
- MPPI batch_size / time_steps: [REPLACE: e.g. 800 / 40]
- Carrot lookahead (carrot_dist_m): [REPLACE: e.g. 2.5] m
- Default use_carrot mode: [REPLACE: true or false]
- Robot safety radius / half-width: [REPLACE: e.g. 0.50] m
- SLAM minimum_travel_distance / heading: [REPLACE: e.g. 0.2 / 0.15]

Coupling rules you MUST check and update accordingly:
1. In src/planning/config/nav2_params.yaml:
   - Keep model_dt == 1.0 / controller_frequency.
   - Scale vx_std (~0.4–0.5 * vx_max) and wz_std (~0.5–0.6 * wz_max) proportionally.
   - Keep behavior_server.max_rotational_vel aligned with wz_max (and check esp32_s3_driver / hardware limits if applicable).
   - Keep MPPI transform_tolerance >= slam_toolbox transform_timeout + 0.3s margin.
   - Keep bt_navigator.bt_loop_duration appropriate for CPU load (e.g. 50 ms = 20 Hz).
2. In src/bringup/launch/bringup_base.launch.py and src/perception/perception/lane_bev_carrot_node.py:
   - Keep max_carrot_dist_m >= carrot_dist_m + 1.5m and max_proj_m >= max_carrot_dist_m + 1.5m.
   - Keep safety_radius identical across bringup_base.launch.py, lane_bev_carrot_node.py, and costmap footprint / obstacle_min_range.
   - Keep min_clear_m >= safety_radius + 0.30m.
3. In src/localization/launch/slam.launch.py (and real_localization.launch.py if real rover uses it):
   - Keep scan_queue_size: 1 for async mode so map->odom TF never lags behind queued scans.
   - Ensure transform_timeout and minimum_time_interval stay compatible with Nav2 transform_tolerance.
4. Rebuild affected ROS 2 packages with colcon build, verify Nav2 lifecycle configure and launch files parse cleanly, and summarize every changed file with exact old -> new values.
```
