# Mercury UGV — Change Summary, Line Map, Revert & Test Guide

This document summarizes every change currently present in the workspace, why each change was made, what issue it solved, exact file paths with line numbers, revert commands, and test commands.

---

## Modified Files Overview

1. [`src/perception/perception/lane_bev_carrot_node.py`](file:///home/tushar/mercury/src/perception/perception/lane_bev_carrot_node.py)
2. [`src/perception/perception/lane_costmap_node.py`](file:///home/tushar/mercury/src/perception/perception/lane_costmap_node.py)
3. [`src/perception/perception/pothole_costmap_node.py`](file:///home/tushar/mercury/src/perception/perception/pothole_costmap_node.py)
4. [`src/perception/perception/lane_tracker_core.py`](file:///home/tushar/mercury/src/perception/perception/lane_tracker_core.py)
5. [`src/perception/launch/perception.launch.py`](file:///home/tushar/mercury/src/perception/launch/perception.launch.py)
6. [`src/bringup/launch/bringup_base.launch.py`](file:///home/tushar/mercury/src/bringup/launch/bringup_base.launch.py)
7. [`src/localization/config/ekf.yaml`](file:///home/tushar/mercury/src/localization/config/ekf.yaml)
8. [`src/mission/launch/mission.launch.py`](file:///home/tushar/mercury/src/mission/launch/mission.launch.py)
9. [`src/planning/config/nav2_params.yaml`](file:///home/tushar/mercury/src/planning/config/nav2_params.yaml)

---

## Detailed File-by-File Changes

### 1. [`src/perception/perception/lane_bev_carrot_node.py`](file:///home/tushar/mercury/src/perception/perception/lane_bev_carrot_node.py)

| Lines (Current) | What Changed | Why Changed | What It Solved |
| :--- | :--- | :--- | :--- |
| L22 | Added `from collections import deque` | Needed bounded frame history buffer (`_img_ring`) | Enables exact image-to-mask timestamp pairing |
| L69–73, L85, L101–102, L114 | Defaults: `carrot_dist_m: 1.6`, `goal_tolerance: 0.35`, `publish_rate: 8.0`, added `allow_standalone_nn`, `mask_stale_sec`, `obstacle_min_range: 0.45` | Match Nav2 `SimpleGoalChecker` (`0.35 m`), tune lookahead, prevent duplicate OpenVINO launch & LiDAR chassis hits | Prevents early goal clearing, reduces CPU usage, filters chassis/mast reflections |
| L137–164, L215–221 | Added `_img_ring` (`maxlen=20`), `_last_img_stamp`, `_last_sem_header_stamp`, `_final_published`, `_avoid_mode`, `_avoid_target`, `_avoid_lock_until`, `_clear_lane_streak`, `_smooth_carrot_xy`; skip OpenVINO load when `allow_standalone_nn=False` | Track avoidance lock state & disable redundant 2nd neural network during bringup | Cuts duplicate neural CPU load and stops Nav2 goal preemption mid-detour |
| L191–193, L236–249 | Removed `/goal_pose` subscription & `_goal_pose_cb` (was L226–238); switched fallback odom to `/odometry/filtered`; reset avoidance & carrot smoother state in `_goal_cb` | Node published carrots on `/goal_pose` and also subscribed to `/goal_pose`, which could overwrite `_final_goal` during lag | Eliminates "rover forgets `/final_goal`" bug and supports both sim & real `/odometry/filtered` |
| L258–326 | Added `_stamp_ns()`, saved `msg.header.stamp` in `_img_cb` / `_semantic_mask_cb`, added `_lookup_tf_synced()`, filtered `r >= obstacle_min_range` (`0.45 m`) in `_scan_cb` | Previously projected older camera/scan frames using `rclpy.time.Time()` (latest pose) and accepted `0.10 m` chassis LiDAR hits | Eliminates lane/carrot angular swing when turning and stops false obstacle triggers on empty roads |
| L358–407, L426–498 | Split `_is_hazard_free` / `_is_path_hazard_free` (LiDAR + potholes only) from `_is_safe`; sped up `_lateral_clearance()` (`0.25–1.05 m` coarse steps); added `_obstacle_ahead()`, `_stabilize_carrot()` (`max_step=0.45 m`, `alpha=0.40`), and `_select_synced_frame_and_mask()` | Narrow road boundaries failed `_is_path_safe()`, 20-step radial loops wasted CPU, and unsmoothed horizon projections caused carrot spikes | Keeps centerline smooth inside narrow lanes, cuts clearance CPU, and stops carrot hallucination spikes |
| L780, L819 | Added `_final_published` tracking on final goals (`is_final=True`) | Prevents clearing `_final_goal` before Nav2 actually receives `(gx, gy)` | Guarantees clean arrival at final goal |
| L829–872 | Wait for synced `/perception/semantic_mask` when `allow_standalone_nn=False`; TF lookup at `sync_stamp`; corrected URDF fallback camera height/pitch (`z=1.0 m`, `pitch=0.25 rad`) | Synced image+mask+TF and accurate fallback camera geometry matching `robot_base.xacro` | Eliminates mask-vs-image frame tearing and projection scale errors |
| L919–945 | Publish final goal before clearing `_final_goal`; reset `_avoid_mode` on `GOAL REACHED` and `PROXIMITY_SNAP` | Prevents Nav2 stopping at old intermediate carrot when entering `goal_tolerance` | Ensures rover drives cleanly to exact `(gx, gy)` |
| L962–1163 | Added `NAV2_AVOID_LOCK`, `min_mid_dist = 1.25` when `obs_ahead`, reduced far-clearance bias (`-0.12 * min(clearance, 1.0)`), soft `wall_penalty=0.75`, gated `LANE_AVOID_OBSTACLE` on `(obs_ahead or center_blocked_by_hazard)`, replaced `DIRECT_NAV_GOAL` with `_fallback_carrot` / `NAV2_GLOBAL_BYPASS`, and aligned Preview Mode with `_is_path_hazard_free` + `_stabilize_carrot` | Unchecked `DIRECT_NAV_GOAL` dropped goals into obstacles/off-road, far unknown cells pulled carrots to horizon, and Preview Mode jumped sideways on narrow roads | Starts avoidance early (`~1.5–2 m`), locks detour until clear, stabilizes Preview & Goal carrots, and resumes `/final_goal` |

**Revert single file:**
```bash
git checkout -- src/perception/perception/lane_bev_carrot_node.py
```

---

### 2. [`src/perception/perception/lane_costmap_node.py`](file:///home/tushar/mercury/src/perception/perception/lane_costmap_node.py)

| Lines (Current) | What Changed | Why Changed | What It Solved |
| :--- | :--- | :--- | :--- |
| L128 | `_decay_sec` changed from `60.0` to `4.0` | `60 s` persistence trapped Nav2 behind stale edge marks long after passing a curve/glare | Clears old boundary artifacts in `4 s` while live views continuously refresh |
| L188–198, L283–284 | Added `_lookup_tf_synced()` using `msg.header.stamp` instead of `rclpy.time.Time()` | Inference delay (~`60–80 ms`) caused walls to project with newer robot yaw during turns | Stops painted lane walls from swinging across the road during turns |

**Revert single file:**
```bash
git checkout -- src/perception/perception/lane_costmap_node.py
```

---

### 3. [`src/perception/perception/pothole_costmap_node.py`](file:///home/tushar/mercury/src/perception/perception/pothole_costmap_node.py)

| Lines (Current) | What Changed | Why Changed | What It Solved |
| :--- | :--- | :--- | :--- |
| L183–198, L223–224 | Added `_lethal_stamp`, `_decay_sec = 25.0`, `_dirty`, `_cached_grid_list`, `_pothole_last_seen`, `_candidates`, and `/perception/road_mask` subscription | Previously stamped single-frame bright glare forever and re-ran `1500×1500` `.tolist()` (`20.1 ms`) every publish | Prevents permanent glare obstacles and eliminates idle `2.25M`-element list conversion overhead |
| L370–392, L439–450 | Added `_road_mask_cb()` and `_lookup_tf_synced()` using `msg.header.stamp`; set `_dirty=True` in `_mark_circle()` | Synchronizes pothole projection pose to exact image capture time | Eliminates pothole map drift while moving/turning |
| L464–536, L554–578 | Added surrounding road-context check (`±28 px` × `±40 px`, `>= 20` road pixels), `2`-frame confirmation (`hits >= 2`), `25.0 s` expiry, and cached `_cached_grid_list` publish in `_publish_costmap()` | Small centroid box could reject dark road potholes; single noisy frames created false obstacles; repeated `.tolist()` hurt FPS | Keeps real potholes inside the road while rejecting off-road glare and boosting FPS |

**Revert single file:**
```bash
git checkout -- src/perception/perception/pothole_costmap_node.py
```

---

### 4. [`src/perception/perception/lane_tracker_core.py`](file:///home/tushar/mercury/src/perception/perception/lane_tracker_core.py)

| Lines (Current) | What Changed | Why Changed | What It Solved |
| :--- | :--- | :--- | :--- |
| L276 | Tightened `w_bot` upper bound from `2.2 * fw` to `1.35 * fw` in `select_ego_lane()` | `2.2 * fw` allowed pairing distant unrelated markings across the frame | Prevents wide off-screen lane jumps |
| L441–449 | Updated `ROAD_CENTERING` to select the largest contiguous road span per row (`np.diff(cols_r) > 20`) instead of `cols_r[0]..cols_r[-1]` | Stray off-road glare/sidewalk pixels pulled the entire road boundary sideways | Keeps `ROAD_CENTERING` locked to the actual road surface |

**Revert single file:**
```bash
git checkout -- src/perception/perception/lane_tracker_core.py
```

---

### 5. [`src/perception/launch/perception.launch.py`](file:///home/tushar/mercury/src/perception/launch/perception.launch.py)

| Lines (Current) | What Changed | Why Changed | What It Solved |
| :--- | :--- | :--- | :--- |
| L3, L13–21, L103–104, L150 | Added `enable_lane_detection` launch arg (default `'false'`) gating `lane_detection_node`; set `lane_costmap` `process_every_n: 1` and `publish_rate: 3.0` | Nothing subscribes to `/lane_center_error`, `depth=1` QoS already drops stale frames (skipping every Nth frame cut FPS), and `global_costmap` updates at `2 Hz` | Frees CPU cores, removes artificial frame drops, and boosts `/perception/semantic_mask` FPS |

**Revert single file:**
```bash
git checkout -- src/perception/launch/perception.launch.py
```

---

### 6. [`src/bringup/launch/bringup_base.launch.py`](file:///home/tushar/mercury/src/bringup/launch/bringup_base.launch.py)

| Lines (Current) | What Changed | Why Changed | What It Solved |
| :--- | :--- | :--- | :--- |
| L85–89 | Updated `carrot_dist_m: 1.6`, `goal_tolerance: 0.35`, `publish_rate: 8.0`, added `allow_standalone_nn: False`, `mask_stale_sec: 1.5` | Stop `lane_bev_carrot` from loading a duplicate OpenVINO model during bringup and match `SimpleGoalChecker` (`0.35 m`) | Cuts duplicate neural inference while keeping carrot updates responsive |

**Revert single file:**
```bash
git checkout -- src/bringup/launch/bringup_base.launch.py
```

---

### 7. [`src/localization/config/ekf.yaml`](file:///home/tushar/mercury/src/localization/config/ekf.yaml)

| Lines (Current) | What Changed | Why Changed | What It Solved |
| :--- | :--- | :--- | :--- |
| L17, L25, L32–33 | Removed `odom1: /odometry/gps`, removed redundant `odom0` `x/y` (`[true, true, false]` -> `[false, false, false]`) and `imu0` `roll/pitch/yaw` (`[true, true, true]` -> `[false, false, false]`) | Fusing discontinuous GPS (`x, y`) into `world_frame: odom` caused `odom -> base_link` & `local_costmap` jumps during motion | Keeps `odom -> base_link` smooth like `ekf_local.yaml`, while `slam_toolbox` handles `map -> odom` |

**Revert single file:**
```bash
git checkout -- src/localization/config/ekf.yaml
```

---

### 8. [`src/mission/launch/mission.launch.py`](file:///home/tushar/mercury/src/mission/launch/mission.launch.py)

| Lines (Current) | What Changed | Why Changed | What It Solved |
| :--- | :--- | :--- | :--- |
| L19–21 | Replaced hardcoded `/home/soap/probes/mercury/src/mission/config/mission_params.yaml` with `os.path.join(get_package_share_directory("mission"), "config", "mission_params.yaml")` | Hardcoded user path failed on `/home/tushar/mercury` | Allows `mission.launch.py` (`mission_setup`, `waypoint_sender`, `turret_vision`, `watchdog`) to run on any machine |

**Revert single file:**
```bash
git checkout -- src/mission/launch/mission.launch.py
```

---

### 9. [`src/planning/config/nav2_params.yaml`](file:///home/tushar/mercury/src/planning/config/nav2_params.yaml)

| Lines (Current) | What Changed | Why Changed | What It Solved |
| :--- | :--- | :--- | :--- |
| L48 | Comment update only on `min_vel_x: 0.04` (value preserved at `0.04`) | Tested `0.0` then restored `0.04` to keep smooth forward arcs | Preserves forward arc motion instead of stationary pivoting |

> **Note:** Earlier suggested `prune_distance` / `transform_tolerance` tweaks in `nav2_params.yaml` & `local_costmap.yaml` and cost `95` in `lane_costmap_node.py` are not present in the current files. If `[controller_server]: Resulting plan has 0 poses in it.` still appears when approaching goals or on narrow lanes, that is the next place to adjust.

**Revert single file:**
```bash
git checkout -- src/planning/config/nav2_params.yaml
```

---

## Full Revert Command (Revert All Changes at Once)

```bash
cd /home/tushar/mercury
git checkout -- \
  src/bringup/launch/bringup_base.launch.py \
  src/localization/config/ekf.yaml \
  src/mission/launch/mission.launch.py \
  src/perception/launch/perception.launch.py \
  src/perception/perception/lane_bev_carrot_node.py \
  src/perception/perception/lane_costmap_node.py \
  src/perception/perception/lane_tracker_core.py \
  src/perception/perception/pothole_costmap_node.py \
  src/planning/config/nav2_params.yaml
```

After reverting (or editing), rebuild:
```bash
source /opt/ros/humble/setup.bash
colcon build --packages-select bringup perception planning localization mission
source install/setup.bash
```

---

## Command Lines to Test the Changes

### 1. Build & Syntax / Node Smoke Check
```bash
cd /home/tushar/mercury
source /opt/ros/humble/setup.bash
colcon build --packages-select bringup perception planning localization mission
source install/setup.bash

python3 -m py_compile \
  src/perception/perception/lane_tracker_core.py \
  src/perception/perception/lane_costmap_node.py \
  src/perception/perception/pothole_costmap_node.py \
  src/perception/perception/lane_bev_carrot_node.py \
  src/perception/launch/perception.launch.py \
  src/bringup/launch/bringup_base.launch.py \
  src/mission/launch/mission.launch.py
```

### 2. Simulation Full Stack Test
Terminal 1 — Launch Gazebo + Localization + Nav2 + Perception + Carrot + RViz:
```bash
cd /home/tushar/mercury
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch bringup bringup_sim.launch.py
```
Then use RViz **2D Goal Pose** (configured to publish on `/final_goal` in `bringup.rviz`), or send a goal from CLI:
```bash
source /opt/ros/humble/setup.bash
source /home/tushar/mercury/install/setup.bash
ros2 topic pub --once /final_goal geometry_msgs/msg/PoseStamped "{header: {frame_id: 'map'}, pose: {position: {x: 8.0, y: 0.0, z: 0.0}, orientation: {w: 1.0}}}"
```

### 3. Real Hardware & TEKNOFEST Mission Launch
Terminal 1 — Real rover hardware + localization + Nav2 + perception:
```bash
cd /home/tushar/mercury
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch bringup bringup_real.launch.py
# Or for outdoor GPS open-field mode:
# ros2 launch bringup bringup_real.launch.py use_gps_global_tf:=true
```
Terminal 2 — TEKNOFEST waypoint mission + watchdog + turret task:
```bash
source /opt/ros/humble/setup.bash
source /home/tushar/mercury/install/setup.bash
ros2 launch mission mission.launch.py
```

### 4. Live Diagnostic Commands (FPS, Goal Tracking, Costmaps, TF)
Run these in another terminal while moving to verify everything is healthy:
```bash
source /opt/ros/humble/setup.bash
source /home/tushar/mercury/install/setup.bash

# Check perception & carrot output rates
ros2 topic hz /perception/semantic_mask
ros2 topic hz /perception/road_costmap
ros2 topic hz /goal_pose

# Monitor final goal vs carrot goals published to Nav2
ros2 topic echo /final_goal
ros2 topic echo /goal_pose

# Verify smooth odom and map->base_link TF
ros2 run tf2_ros tf2_echo map base_link

# Optional: inspect carrot debug overlay image in rqt
ros2 run rqt_image_view rqt_image_view /perception/carrot_debug/image
```
