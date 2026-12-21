#!/usr/bin/env python3
"""
carrot_tuner.py — Live Neural Road Segmentation & Carrot Target Visualizer.
==========================================================================
Real-time tester and visualizer for:
  1. Live USB Camera / ROS 2 camera feed / Image / Video file
  2. Neural Network Model Inference (road_segmentation.onnx via OpenVINO CPU)
  3. Drivable Road Detection (% coverage, Road Detected YES/NO alert banner)
  4. Multi-class Semantic Segmentation Map (Road=Green, Markings=Cyan, Curb=Red)
  5. Bird's Eye View (BEV) perspective warp (from bev_config.json)
  6. 2nd-Degree Polynomial Centerline Curve Fitting
  7. Nav2 Carrot Target Bullseye (carrot_dist_m) & 3D Ground Projection
  8. ROS Pipeline Integration: Direct topic subscriber mode (--ros)

Usage:
  # Standalone USB Camera (auto-detects /dev/video2, /dev/video8, /dev/video0):
  python3 carrot_tuner.py

  # Specific camera device:
  python3 carrot_tuner.py --device /dev/video2

  # Direct ROS 2 pipeline mode (subscribes to /perception/road_mask & /camera/image_raw):
  python3 carrot_tuner.py --ros

  # Test on static image or video file:
  python3 carrot_tuner.py --image data/test_road.jpg
  python3 carrot_tuner.py --video path/to/drive.mp4

Controls:
  - Sliders:
      * Carrot Dist (cm): Lookahead distance along lane centerline (0.5m - 4.0m)
      * Goal Dist (m) & Goal Angle (deg): Simulated goal for fallback testing
      * Road Det Thresh (%): Minimum road coverage threshold to trigger "ROAD DETECTED"
      * Alpha Overlay: Drivable corridor transparency
      * Engine Mode: 0=Neural Model (OpenVINO), 1=HSV Threshold, 2=ROS Topic
  - Mouse:
      * Left-Click: Sample HSV / inspect pixel under cursor
      * Right-Click: Place / move simulated Goal interactively on camera view
  - Keyboard:
      * S: Save tuned config & print Nav2 launch parameters
      * P: Pause / freeze video frame for inspection
      * C: Reset / center simulated goal
      * Q or ESC: Quit
"""

import os
import sys
import math
import json
import time
import argparse
import numpy as np
import cv2

# Default projection & camera parameters (matches UGV Mercury URDF & LaneBevCarrotNode)
DEFAULT_HFOV     = 1.047        # 60 degrees in radians
DEFAULT_WIDTH    = 640
DEFAULT_HEIGHT   = 480
DEFAULT_CAM_POS  = np.array([0.15, 0.0, 0.38], dtype=np.float64)  # camera_link relative to base_link
_R_OPT           = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float64)

# Pure ASCII Window Names (ensures 100% compatibility with OpenCV Qt HighGUI backend)
WIN_MAIN = "Carrot and Lane Live View"
WIN_CTRL = "Carrot and Perception Controls"

# Fallback default BEV points if config is missing
DEFAULT_SRC = [[-5, 143], [638, 133], [641, 348], [-8, 345]]
DEFAULT_DST = [[0.0, 0.0], [649.0, 0.0], [649.0, 215.0], [0.0, 215.0]]


def find_file_path(filename, subdirs=None):
    """Finds files across workspace, parent directories, and common search paths."""
    subdirs = subdirs or ["src/perception/config", "mercury/src/perception/config", "src/perception/models", "mercury/src/perception/models"]
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(script_dir, filename),
        os.path.join(os.getcwd(), filename),
    ]
    for sd in subdirs:
        candidates.append(os.path.join(script_dir, sd, filename))
        candidates.append(os.path.join(script_dir, "..", sd, filename))
        candidates.append(os.path.join(os.getcwd(), sd, filename))
        candidates.append(os.path.join(os.getcwd(), "..", sd, filename))
        candidates.append(os.path.join("/home/ario/leap/documents/ugv/mercury", sd, filename))

    for c in candidates:
        if os.path.exists(c):
            return os.path.abspath(c)
    return os.path.abspath(candidates[0])


def load_configs():
    """Loads existing BEV, road, and sliding window configs."""
    bev_path = find_file_path("bev_config.json")
    road_path = find_file_path("road_config.json")
    sw_path = find_file_path("sliding_window_config.json")

    bev_src, bev_dst = DEFAULT_SRC, DEFAULT_DST
    if os.path.exists(bev_path):
        try:
            with open(bev_path, "r") as f:
                b = json.load(f)
                bev_src = b.get("src_points", DEFAULT_SRC)
                bev_dst = b.get("dst_points", DEFAULT_DST)
        except Exception as e:
            print(f"[WARN] Error reading {bev_path}: {e}")

    road_cfg = {
        "h_min": 0, "h_max": 180,
        "s_min": 0, "s_max": 60,
        "v_min": 0, "v_max": 110,
    }
    if os.path.exists(road_path):
        try:
            with open(road_path, "r") as f:
                r = json.load(f)
                for k in ["h_min", "h_max", "s_min", "s_max", "v_min", "v_max"]:
                    if k in r:
                        road_cfg[k] = int(r[k])
        except Exception as e:
            print(f"[WARN] Error reading {road_path}: {e}")

    win_h = 10
    if os.path.exists(sw_path):
        try:
            with open(sw_path, "r") as f:
                sw = json.load(f)
                win_h = int(sw.get("window_height", 10))
        except Exception:
            pass

    return bev_src, bev_dst, road_cfg, win_h, road_path


def init_neural_model():
    """Initializes Intel OpenVINO CPU runtime with road_segmentation.onnx."""
    model_path = find_file_path("road_segmentation.onnx")
    if not os.path.exists(model_path):
        print(f"[WARN] Neural model file not found at: {model_path}")
        return None, None, None

    try:
        import openvino as ov
        core = ov.Core()
        print(f"[INFO] Compiling neural model with OpenVINO: {model_path} ...")
        t0 = time.time()
        model = core.read_model(model_path)
        compiled = core.compile_model(model, "CPU")
        out_layer = compiled.output(0)
        print(f"[OK] Neural model ready! ({model.inputs[0].shape} -> {model.outputs[0].shape}) in {(time.time()-t0)*1000:.1f}ms")
        return compiled, out_layer, "OpenVINO-CPU"
    except Exception as e:
        print(f"[WARN] OpenVINO compilation error: {e}")
        return None, None, None


def open_camera_stream(device_arg=None):
    """Automatically detects and opens the best available camera device."""
    probes = []
    if device_arg:
        probes.append(device_arg)
    probes.extend(["/dev/video2", "/dev/video8", "/dev/video0", "/dev/video4", "/dev/video6"])

    unique_probes = []
    for d in probes:
        if d not in unique_probes:
            unique_probes.append(d)

    for dev in unique_probes:
        if not os.path.exists(dev) and not dev.isdigit():
            continue
        idx = int(dev.replace("/dev/video", "")) if dev.startswith("/dev/video") else dev
        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, DEFAULT_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, DEFAULT_HEIGHT)
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                print(f"[OK] Successfully opened camera on: {dev} ({frame.shape[1]}x{frame.shape[0]})")
                return cap, dev
            cap.release()

    return None, None


def nothing(_):
    pass


def make_windows(initial_road, initial_win_h, has_model):
    """Creates the high-resolution visualization window and control trackbars."""
    cv2.namedWindow(WIN_MAIN, cv2.WINDOW_NORMAL)
    cv2.namedWindow(WIN_CTRL, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN_MAIN, 1180, 780)
    cv2.resizeWindow(WIN_CTRL, 480, 560)
    cv2.waitKey(1)

    default_engine = 0 if has_model else 1
    bars = [
        # Detection Engine: 0=Neural Model, 1=HSV Threshold, 2=ROS Topic
        ("Engine_Mode",      default_engine, 2),
        ("Road_Thresh_%",    10, 80),          # Road detection minimum coverage %
        # Carrot & Goal Planning
        ("Carrot_Dist_cm",   200, 400),        # 200cm = 2.0m (default)
        ("Goal_Dist_m_x10",  40,  100),        # 4.0m
        ("Goal_Angle_deg",   45,  90),         # 45 = 0 deg (range -45 to +45)
        # Visual Alpha Overlay
        ("Corridor_Alpha_%", 45, 100),
        ("Inference_Skip",   2,   5),          # Run neural inference every N frames
        # HSV Bounds (Active when Engine_Mode == 1)
        ("H_min", int(initial_road.get("h_min", 0)),   180),
        ("H_max", int(initial_road.get("h_max", 180)), 180),
        ("S_min", int(initial_road.get("s_min", 0)),   255),
        ("S_max", int(initial_road.get("s_max", 60)),  255),
        ("V_min", int(initial_road.get("v_min", 0)),   255),
        ("V_max", int(initial_road.get("v_max", 110)), 255),
        ("Win_Height",   max(2, initial_win_h), 30),
    ]

    for name, val, mx in bars:
        cv2.createTrackbar(name, WIN_CTRL, int(val), mx, nothing)


def get_params():
    """Reads current trackbar slider values."""
    g = lambda n: cv2.getTrackbarPos(n, WIN_CTRL)

    return {
        "engine_mode":     g("Engine_Mode"),
        "road_thresh_pct": max(1.0, float(g("Road_Thresh_%"))),
        "carrot_dist_m":   max(0.3, g("Carrot_Dist_cm") / 100.0),
        "goal_dist_m":     max(0.5, g("Goal_Dist_m_x10") / 10.0),
        "goal_angle_rad":  math.radians(g("Goal_Angle_deg") - 45),
        "alpha":           g("Corridor_Alpha_%") / 100.0,
        "infer_skip":      max(1, g("Inference_Skip")),
        "h_min":           g("H_min"),
        "h_max":           g("H_max"),
        "s_min":           g("S_min"),
        "s_max":           g("S_max"),
        "v_min":           g("V_min"),
        "v_max":           g("V_max"),
        "win_h":           max(2, g("Win_Height")),
    }


def bev_to_ground(u_bev, v_bev, M_inv, cx, cy, fx, cam_pos, R_cam):
    """Ray-to-ground 3D projection from BEV pixel to ground plane (wx, wy) in metres."""
    pt = cv2.perspectiveTransform(
        np.array([[[u_bev, v_bev]]], dtype=np.float32), M_inv)[0, 0]
    ray = R_cam @ (_R_OPT @ np.array([(pt[0] - cx) / fx, (pt[1] - cy) / fx, 1.0]))
    if ray[2] >= -1e-4:
        return None
    lam = -cam_pos[2] / ray[2]
    if lam <= 0:
        return None
    wx = cam_pos[0] + lam * ray[0]
    wy = cam_pos[1] + lam * ray[1]
    return float(wx), float(wy)


def ground_to_cam_px(wx, wy, cx, cy, fx, cam_pos, R_cam):
    """Projects ground point (wx, wy, 0.0) in robot frame to camera image pixel (u, v)."""
    dp = np.array([wx - cam_pos[0], wy - cam_pos[1], -cam_pos[2]], dtype=np.float64)
    p_link = R_cam.T @ dp
    p_opt = _R_OPT.T @ p_link
    if p_opt[2] <= 0.05:
        return None
    u = int(round(cx + (fx * p_opt[0]) / p_opt[2]))
    v = int(round(cy + (fx * p_opt[1]) / p_opt[2]))
    return u, v


def bev_to_cam_px(u_bev, v_bev, M_inv):
    """Projects BEV pixel (u_bev, v_bev) back to camera image pixel coordinates."""
    pt = cv2.perspectiveTransform(
        np.array([[[u_bev, v_bev]]], dtype=np.float32), M_inv)[0, 0]
    return int(round(pt[0])), int(round(pt[1]))


def fit_centerline(mask, win_h):
    """Sliding window centerline polynomial fit on binary BEV mask."""
    h, w = mask.shape[:2]
    xs, ys = [], []
    centers_debug = []

    y = h
    while y > 0:
        y0 = max(0, y - win_h)
        cols = np.where(np.any(mask[y0:y, :] > 0, axis=0))[0]
        if len(cols) >= 2:
            left_col = int(cols[0])
            right_col = int(cols[-1])
            center_x = (left_col + right_col) // 2
            center_y = (y0 + y) // 2
            xs.append(center_x)
            ys.append(center_y)
            centers_debug.append((center_x, center_y, left_col, right_col, y0, y))
        y -= win_h

    if len(xs) >= 3:
        fit = np.polyfit(ys, xs, 2)
        return fit, centers_debug
    return None, centers_debug


def run_neural_inference(frame, compiled_model, out_layer):
    """Executes OpenVINO neural road segmentation model and returns class map & color visualization."""
    fh, fw = frame.shape[:2]
    inp = cv2.resize(frame, (896, 512)).astype(np.float32)
    res = compiled_model([inp[np.newaxis, ...]])[out_layer][0]
    pred = np.argmax(res, axis=-1).astype(np.uint8)
    pred_orig = cv2.resize(pred, (fw, fh), interpolation=cv2.INTER_NEAREST)

    # Class definitions: 0=Background, 1=Road (Asphalt), 2=Curb, 3=Lane Markings
    is_road = (pred_orig == 1)
    is_curb = (pred_orig == 2)
    is_mark = (pred_orig == 3)

    # Drivable surface mask (road + markings)
    drivable_mask = ((is_road | is_mark).astype(np.uint8) * 255)

    # Semantic segmentation color visualization
    seg_color = np.zeros((fh, fw, 3), dtype=np.uint8)
    seg_color[is_road] = (0, 220, 0)     # Green: Road Surface
    seg_color[is_curb] = (0, 69, 255)    # Orange/Red: Curbs & Sidewalks
    seg_color[is_mark] = (255, 255, 0)   # Cyan: Lane Markings

    return drivable_mask, seg_color, pred_orig


def process_frame(frame, p, M, M_inv, bev_w, bev_h, src_poly,
                  compiled_model, out_layer, cached_mask_data,
                  clicked_info, sim_goal_click, ros_road_mask, frame_idx):
    """Main perception & carrot generation pipeline."""
    fh, fw = frame.shape[:2]
    cx = fw / 2.0
    cy = fh / 2.0
    fx = (fw / 2.0) / math.tan(DEFAULT_HFOV / 2.0)
    R_cam = np.eye(3)

    engine_mode = p["engine_mode"]
    drivable_mask = None
    seg_color = None
    engine_name = "NONE"

    # 1. Determine Drivable Mask & Color Map
    if engine_mode == 2 and ros_road_mask is not None:
        # ROS 2 Pipeline Topic (/perception/road_mask)
        engine_name = "ROS 2 Topic (/perception/road_mask)"
        rm = ros_road_mask
        if rm.shape[:2] != (fh, fw):
            rm = cv2.resize(rm, (fw, fh), interpolation=cv2.INTER_NEAREST)
        drivable_mask = rm
        seg_color = np.zeros((fh, fw, 3), dtype=np.uint8)
        seg_color[rm > 128] = (0, 220, 0)

    elif engine_mode == 0 and compiled_model is not None:
        # OpenVINO Neural Network Model (road_segmentation.onnx)
        engine_name = "Neural Model (road_segmentation.onnx)"
        if cached_mask_data["mask"] is None or (frame_idx % p["infer_skip"] == 0):
            t0 = time.time()
            drivable_mask, seg_color, _ = run_neural_inference(frame, compiled_model, out_layer)
            cached_mask_data["mask"] = drivable_mask
            cached_mask_data["seg"] = seg_color
            cached_mask_data["latency"] = (time.time() - t0) * 1000.0
        else:
            drivable_mask = cached_mask_data["mask"]
            seg_color = cached_mask_data["seg"]

    else:
        # HSV Color Thresholding Fallback
        engine_name = "HSV Asphalt Threshold"
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower = np.array([p["h_min"], p["s_min"], p["v_min"]], dtype=np.uint8)
        upper = np.array([p["h_max"], p["s_max"], p["v_max"]], dtype=np.uint8)
        drivable_mask = cv2.inRange(hsv, lower, upper)
        k = np.ones((5, 5), np.uint8)
        drivable_mask = cv2.morphologyEx(drivable_mask, cv2.MORPH_OPEN, k)
        drivable_mask = cv2.morphologyEx(drivable_mask, cv2.MORPH_CLOSE, k)
        seg_color = np.zeros((fh, fw, 3), dtype=np.uint8)
        seg_color[drivable_mask > 0] = (0, 220, 0)

    # 2. Road Coverage & Detection Status Check
    # Examine the lower 60% of the camera image where the robot navigates
    roi_top = int(fh * 0.40)
    roi_mask = drivable_mask[roi_top:, :]
    roi_total_px = max(1, roi_mask.size)
    road_px = np.count_nonzero(roi_mask > 128)
    coverage_pct = (road_px / float(roi_total_px)) * 100.0

    road_detected = coverage_pct >= p["road_thresh_pct"]

    # 3. BEV Transform & Polynomial Centerline Fitting
    bev_mask = cv2.warpPerspective(drivable_mask, M, (bev_w, bev_h))
    bev_frame = cv2.warpPerspective(frame, M, (bev_w, bev_h))

    fit = None
    centers_debug = []
    if road_detected:
        fit, centers_debug = fit_centerline(bev_mask, p["win_h"])

    # 4. Compute Simulated Navigation Goal
    if sim_goal_click is not None:
        goal_wx, goal_wy = sim_goal_click
    else:
        goal_wx = p["goal_dist_m"] * math.cos(p["goal_angle_rad"])
        goal_wy = p["goal_dist_m"] * math.sin(p["goal_angle_rad"])
    dist_to_goal = math.hypot(goal_wx, goal_wy)

    # 5. Determine Carrot Target Position
    carrot = None
    carrot_bev_pt = None
    carrot_cam_px = None
    tracking_mode = "IDLE"
    best_diff = float("inf")

    # Mode A: If lane polynomial fit exists, sample along centerline strictly within drive zone
    if fit is not None and bev_mask is not None:
        for v in np.linspace(bev_h - 1, 0, 50):
            vi = int(round(v))
            if not (0 <= vi < bev_h):
                continue
            cols = np.where(bev_mask[vi, :] > 128)[0]
            if len(cols) < 5:
                continue
            u_left = float(cols[0])
            u_right = float(cols[-1])
            u_center = (u_left + u_right) / 2.0
            margin = max(4.0, (u_right - u_left) * 0.12)
            u_min = u_left + margin
            u_max = u_right - margin
            u_fit = float(fit[0] * v**2 + fit[1] * v + fit[2])
            u = float(np.clip(u_fit, u_min, u_max)) if u_min < u_max else float(u_center)
            if bev_mask[vi, int(round(u))] < 128:
                continue
            pt_ground = bev_to_ground(u, v, M_inv, cx, cy, fx, DEFAULT_CAM_POS, R_cam)
            if pt_ground is None:
                continue
            wx, wy = pt_ground
            d = math.hypot(wx, wy)
            if d > dist_to_goal:
                continue
            diff = abs(d - p["carrot_dist_m"])
            if diff < best_diff:
                best_diff = diff
                carrot = (wx, wy)
                carrot_bev_pt = (u, v)
                carrot_cam_px = bev_to_cam_px(u, v, M_inv)
                tracking_mode = "LANE_FIT"

    # Mode B: Proximity Snap or Fallback Goal (only if goal is within drivable corridor)
    if carrot is None or dist_to_goal <= p["carrot_dist_m"] * 0.9:
        cand_cam = ground_to_cam_px(goal_wx, goal_wy, cx, cy, fx, DEFAULT_CAM_POS, R_cam)
        goal_in_drive_zone = False
        if cand_cam is not None:
            gx_px, gy_px = cand_cam
            if 0 <= gx_px < fw and 0 <= gy_px < fh and drivable_mask is not None:
                goal_in_drive_zone = bool(drivable_mask[gy_px, gx_px] > 128)
        if goal_in_drive_zone:
            carrot = (goal_wx, goal_wy)
            carrot_cam_px = cand_cam
            tracking_mode = "GOAL_SNAP" if dist_to_goal <= p["carrot_dist_m"] * 0.9 else "FALLBACK_GOAL"

    # 6. Render Live Camera View with Augmented Overlays
    vis = frame.copy()

    # Drivable road overlay
    if p["alpha"] > 0.0 and drivable_mask is not None:
        corridor = np.zeros_like(vis)
        corridor[drivable_mask > 128] = (0, 220, 0)
        vis = cv2.addWeighted(vis, 1.0, corridor, p["alpha"], 0)

    # Draw BEV ROI source trapezoid
    cv2.polylines(vis, [src_poly], isClosed=True, color=(255, 200, 0), thickness=2, lineType=cv2.LINE_AA)
    cv2.putText(vis, "BEV ROI", (src_poly[0][0][0] + 10, src_poly[0][0][1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1, cv2.LINE_AA)

    # Draw 3D-Projected Centerline Ribbon
    if fit is not None:
        poly_cam_pts = []
        for v in np.linspace(bev_h - 1, 0, 40):
            u = float(np.clip(fit[0] * v**2 + fit[1] * v + fit[2], 0, bev_w - 1))
            cu, cv_pt = bev_to_cam_px(u, v, M_inv)
            if -80 <= cu < fw + 80 and -80 <= cv_pt < fh + 80:
                poly_cam_pts.append((cu, cv_pt))
        if len(poly_cam_pts) >= 2:
            pts_arr = np.array(poly_cam_pts, dtype=np.int32)
            cv2.polylines(vis, [pts_arr], isClosed=False, color=(255, 255, 0), thickness=4, lineType=cv2.LINE_AA)

    # Draw Simulated Goal Marker
    goal_cam_px = ground_to_cam_px(goal_wx, goal_wy, cx, cy, fx, DEFAULT_CAM_POS, R_cam)
    if goal_cam_px is not None:
        gx, gy = goal_cam_px
        if 0 <= gx < fw and 0 <= gy < fh:
            cv2.drawMarker(vis, (gx, gy), (0, 165, 255), markerType=cv2.MARKER_STAR, markerSize=18, thickness=2)
            cv2.putText(vis, f"GOAL ({goal_wx:.1f}m, {goal_wy:+.1f}m)", (gx + 12, gy + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1, cv2.LINE_AA)

    # Draw Carrot Target & Guidance Line
    steer_deg = 0.0
    if carrot is not None:
        steer_rad = math.atan2(carrot[1], carrot[0])
        steer_deg = math.degrees(steer_rad)

    if carrot_cam_px is not None:
        tx, ty = carrot_cam_px
        c_dist = math.hypot(carrot[0], carrot[1])

        if 0 <= tx < fw and 0 <= ty < fh:
            # Guidance vector from robot nose (bottom center)
            bot_px = (fw // 2, fh - 12)
            cv2.arrowedLine(vis, bot_px, (tx, ty), (0, 255, 255), 3, tipLength=0.04)

            # High-visibility bullseye target
            cv2.circle(vis, (tx, ty), 22, (0, 0, 255), 3, cv2.LINE_AA)       # Outer red ring
            cv2.circle(vis, (tx, ty), 13, (0, 140, 255), -1, cv2.LINE_AA)    # Orange ring
            cv2.circle(vis, (tx, ty), 5, (255, 255, 255), -1, cv2.LINE_AA)   # White center
            cv2.line(vis, (tx - 30, ty), (tx + 30, ty), (0, 0, 255), 2, cv2.LINE_AA)
            cv2.line(vis, (tx, ty - 30), (tx, ty + 30), (0, 0, 255), 2, cv2.LINE_AA)

            # Floating coordinate HUD tag
            tag = f"CARROT: X:{carrot[0]:.2f}m Y:{carrot[1]:+.2f}m ({c_dist:.2f}m)"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
            bx0 = max(10, min(fw - tw - 20, tx + 18))
            by0 = max(th + 10, min(fh - 15, ty - 10))
            cv2.rectangle(vis, (bx0 - 4, by0 - th - 4), (bx0 + tw + 4, by0 + 4), (0, 0, 0), -1)
            cv2.rectangle(vis, (bx0 - 4, by0 - th - 4), (bx0 + tw + 4, by0 + 4), (0, 0, 255), 1)
            cv2.putText(vis, tag, (bx0, by0), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            c_str = f"CARROT AHEAD [X: {carrot[0]:.2f}m  Y: {carrot[1]:+.2f}m] Dist: {c_dist:.2f}m"
            cv2.putText(vis, f"^ {c_str} ^", (fw // 2 - 200, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 0, 255), 2, cv2.LINE_AA)

    # 7. Render Inset Panels on Right Column
    right_w, right_h = 420, 240

    # Panel A (Top): Bird's Eye View (BEV)
    bev_vis = bev_frame.copy()
    for cx_b, cy_b, l_col, r_col, y0, y1 in centers_debug:
        cv2.circle(bev_vis, (cx_b, cy_b), 3, (0, 255, 255), -1)
        cv2.line(bev_vis, (l_col, cy_b), (r_col, cy_b), (100, 255, 100), 1)

    if fit is not None:
        bev_curve_pts = []
        for v in range(bev_h):
            u = int(np.clip(fit[0] * v**2 + fit[1] * v + fit[2], 0, bev_w - 1))
            bev_curve_pts.append((u, v))
        if len(bev_curve_pts) >= 2:
            cv2.polylines(bev_vis, [np.array(bev_curve_pts, dtype=np.int32)], False, (0, 255, 255), 2, cv2.LINE_AA)

    if carrot_bev_pt is not None:
        cbx, cby = int(carrot_bev_pt[0]), int(carrot_bev_pt[1])
        cv2.circle(bev_vis, (cbx, cby), 7, (0, 0, 255), -1)
        cv2.circle(bev_vis, (cbx, cby), 12, (0, 255, 255), 2)
        cv2.putText(bev_vis, "CARROT", (cbx + 10, cby + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

    bev_panel = cv2.resize(bev_vis, (right_w, right_h))
    cv2.putText(bev_panel, "BIRD'S EYE VIEW (BEV)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 1, cv2.LINE_AA)

    # Panel B (Bottom): Semantic Model Output Map
    seg_panel = cv2.resize(seg_color, (right_w, right_h))
    cv2.putText(seg_panel, "MODEL PREDICTION MAP", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    # Legend in segmentation panel
    cv2.rectangle(seg_panel, (10, right_h - 26), (right_w - 10, right_h - 6), (20, 20, 20), -1)
    cv2.putText(seg_panel, "Green=Road  Cyan=Markings  Red=Curbs", (15, right_h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1, cv2.LINE_AA)

    right_col = np.vstack([bev_panel, seg_panel])

    # Assemble Combined Canvas
    main_resized = cv2.resize(vis, (640, 480))
    canvas = np.hstack([main_resized, right_col])

    # 8. High-Contrast Top & Bottom Status Banners
    ch, cw = canvas.shape[:2]

    # Top Status Bar
    cv2.rectangle(canvas, (0, 0), (cw, 50), (25, 25, 25), -1)

    # Road Detection Status Indicator
    if road_detected:
        status_box_col = (0, 160, 0)
        status_txt = f"ROAD DETECTED (YES)  {coverage_pct:.1f}%"
    else:
        status_box_col = (0, 0, 200)
        status_txt = f"ROAD DETECTED (NO)   {coverage_pct:.1f}%"

    cv2.rectangle(canvas, (10, 8), (340, 42), status_box_col, -1)
    cv2.putText(canvas, status_txt, (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)

    # Navigation Tracking Mode
    cv2.putText(canvas, f"Mode: {tracking_mode}", (355, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1, cv2.LINE_AA)

    # Steer Angle
    steer_col = (0, 255, 255) if abs(steer_deg) < 15 else (0, 140, 255)
    cv2.putText(canvas, f"Steer: {steer_deg:+.1f} deg", (540, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, steer_col, 2, cv2.LINE_AA)

    # Active Perception Engine
    cv2.putText(canvas, f"Engine: {engine_name}", (720, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

    # Bottom Instructions Bar
    cv2.rectangle(canvas, (0, ch - 30), (cw, ch), (20, 20, 20), -1)
    cmd_help = "[LeftClick] Sample Pixel  |  [RightClick] Move Goal  |  [S] Save  |  [P] Pause  |  [C] Reset  |  [Q] Quit"
    cv2.putText(canvas, cmd_help, (12, ch - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 200, 200), 1, cv2.LINE_AA)

    # Clicked HSV feedback
    if clicked_info is not None:
        ch_val, cs_val, cv_val, px, py = clicked_info
        click_str = f"Clicked ({px},{py}) -> H:{ch_val} S:{cs_val} V:{cv_val}"
        cv2.putText(canvas, click_str, (cw - 280, ch - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

    return canvas, road_detected


def save_config(p, road_config_path):
    """Saves tuned road parameters and outputs configuration launch snippet."""
    road_out = {
        "h_min": int(p["h_min"]),
        "h_max": int(p["h_max"]),
        "s_min": int(p["s_min"]),
        "s_max": int(p["s_max"]),
        "v_min": int(p["v_min"]),
        "v_max": int(p["v_max"]),
    }
    print("\n" + "=" * 65)
    print("SAVED ROAD CONFIGURATION (road_config.json):")
    print("=" * 65)
    print(json.dumps(road_out, indent=4))
    print("=" * 65)

    try:
        os.makedirs(os.path.dirname(road_config_path), exist_ok=True)
        with open(road_config_path, "w") as f:
            json.dump(road_out, f, indent=4)
        print(f"--> [SUCCESS] Updated file: {road_config_path}")
    except Exception as e:
        print(f"--> [ERROR] Failed to save {road_config_path}: {e}")

    print("\n" + "=" * 65)
    print("COPY INTO perception.launch.py -> lane_bev_carrot parameters:")
    print("=" * 65)
    print(f"  'carrot_dist_m':      {p['carrot_dist_m']:.2f},")
    print(f"  'safe_cost_max':      50,")
    print(f"  'safety_radius':      0.45,  # 80x80cm bot half-width buffer")
    print(f"  'min_clear_m':        0.70,")
    print("=" * 65 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Carrot & Lane Detection Interactive Tuner on Camera Feed")
    parser.add_argument("--device", default=None, help="Camera device path (e.g. /dev/video2, /dev/video8, /dev/video0)")
    parser.add_argument("--image", default=None, help="Path to static image file to test with")
    parser.add_argument("--video", default=None, help="Path to recorded video file to test with")
    parser.add_argument("--ros", action="store_true", help="Subscribe to ROS 2 /camera/image_raw & /perception/road_mask")
    args = parser.parse_args()

    # Load configs
    bev_src, bev_dst, initial_road, initial_win_h, road_config_path = load_configs()

    src = np.float32(bev_src)
    dst = np.float32(bev_dst)
    M = cv2.getPerspectiveTransform(src, dst)
    M_inv = cv2.getPerspectiveTransform(dst, src)
    bev_w = int(np.max(dst[:, 0]))
    bev_h = int(np.max(dst[:, 1]))
    src_poly = np.array(bev_src, dtype=np.int32).reshape((-1, 1, 2))

    # Initialize OpenVINO Neural Model
    compiled_model, out_layer, nn_backend = init_neural_model()
    has_model = compiled_model is not None

    # Initialize video capture / ROS
    cap = None
    ros_node = None
    ros_data = {"img": None, "mask": None}

    if args.ros:
        try:
            import rclpy
            from sensor_msgs.msg import Image
            from cv_bridge import CvBridge

            rclpy.init(args=None)
            ros_node = rclpy.create_node("carrot_tuner_ros_client")
            bridge = CvBridge()

            def img_cb(msg):
                try:
                    ros_data["img"] = bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
                except Exception:
                    pass

            def mask_cb(msg):
                try:
                    ros_data["mask"] = bridge.imgmsg_to_cv2(msg, desired_encoding="mono8")
                except Exception:
                    pass

            ros_node.create_subscription(Image, "/camera/image_raw", img_cb, 10)
            ros_node.create_subscription(Image, "/perception/road_mask", mask_cb, 10)
            print("[OK] Subscribed to ROS 2 topics: /camera/image_raw and /perception/road_mask")
        except Exception as e:
            print(f"[WARN] Failed to initialize ROS 2: {e}. Falling back to USB camera.")
            args.ros = False

    if not args.ros:
        if args.image:
            img = cv2.imread(args.image)
            if img is None:
                print(f"[ERROR] Failed to load image {args.image}")
                return
            frame_source = f"Image: {args.image}"
        elif args.video:
            cap = cv2.VideoCapture(args.video)
            if not cap.isOpened():
                print(f"[ERROR] Failed to open video {args.video}")
                return
            frame_source = f"Video: {args.video}"
        else:
            cap, device_name = open_camera_stream(args.device)
            if cap is None:
                print("\n[ERROR] No working camera could be opened!")
                print("Available options:")
                print("  1. Specify your camera device:  python3 carrot_tuner.py --device /dev/video2")
                print("  2. Test with a static image:    python3 carrot_tuner.py --image data/test_road.jpg")
                print("  3. Test with a recorded video:  python3 carrot_tuner.py --video /path/to/drive.mp4")
                print("  4. Test live ROS 2 feed:        python3 carrot_tuner.py --ros")
                return
            frame_source = device_name

    # Create UI
    make_windows(initial_road, initial_win_h, has_model)

    # State variables
    clicked_info = [None]
    sim_goal_click = [None]
    current_frame = [None]
    cached_mask_data = {"mask": None, "seg": None, "latency": 0.0}
    paused = False

    def on_mouse(event, x, y, flags, param):
        if current_frame[0] is None:
            return
        fw = current_frame[0].shape[1]
        fh = current_frame[0].shape[0]

        # Main camera panel is 640x480 on the left
        if x < 640 and y < 480:
            scale_x = fw / 640.0
            scale_y = fh / 480.0
            orig_x = int(x * scale_x)
            orig_y = int(y * scale_y)
            orig_x = max(0, min(fw - 1, orig_x))
            orig_y = max(0, min(fh - 1, orig_y))

            if event == cv2.EVENT_LBUTTONDOWN:
                hsv_frame = cv2.cvtColor(current_frame[0], cv2.COLOR_BGR2HSV)
                h, s, v = hsv_frame[orig_y, orig_x]
                clicked_info[0] = (int(h), int(s), int(v), orig_x, orig_y)
                print(f"[SAMPLE] Clicked pixel ({orig_x}, {orig_y}) -> H: {h}, S: {s}, V: {v}")
            elif event == cv2.EVENT_RBUTTONDOWN:
                cx = fw / 2.0
                cy = fh / 2.0
                fx = (fw / 2.0) / math.tan(DEFAULT_HFOV / 2.0)
                R_cam = np.eye(3)
                ray = R_cam @ (_R_OPT @ np.array([(orig_x - cx) / fx, (orig_y - cy) / fx, 1.0]))
                if ray[2] < -1e-4:
                    lam = -DEFAULT_CAM_POS[2] / ray[2]
                    if lam > 0:
                        gx = DEFAULT_CAM_POS[0] + lam * ray[0]
                        gy = DEFAULT_CAM_POS[1] + lam * ray[1]
                        sim_goal_click[0] = (gx, gy)
                        print(f"[GOAL] Interactive simulated goal set to: ({gx:.2f}m, {gy:.2f}m)")

    cv2.setMouseCallback(WIN_MAIN, on_mouse)

    fps_time = time.time()
    fps = 0.0
    frame_idx = 0

    print("\n" + "=" * 65)
    print("CARROT & NEURAL ROAD TUNER ACTIVE!")
    print(f"Perception Model: {nn_backend if has_model else 'HSV Fallback'}")
    print("Controls:")
    print("  - [Top Banner] Confirms whether the model detects the road (YES/NO + %)")
    print("  - [Bottom Right Panel] Shows the model's exact semantic prediction map")
    print("  - [Right-Click] Place virtual goal to test carrot fallback tracking")
    print("  - [S] Save config  |  [P] Pause frame  |  [C] Reset  |  [Q] Quit")
    print("=" * 65 + "\n")

    try:
        while True:
            if not paused:
                if ros_node is not None:
                    import rclpy
                    rclpy.spin_once(ros_node, timeout_sec=0.01)
                    if ros_data["img"] is not None:
                        current_frame[0] = ros_data["img"].copy()
                elif args.image:
                    current_frame[0] = img.copy()
                else:
                    ret, f = cap.read()
                    if not ret:
                        if args.video:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                        print("[WARN] Camera frame capture failed")
                        break
                    current_frame[0] = f
                frame_idx += 1

            if current_frame[0] is None:
                time.sleep(0.01)
                continue

            # Calculate FPS
            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(1e-4, now - fps_time))
            fps_time = now

            p = get_params()

            canvas, road_detected = process_frame(
                current_frame[0], p, M, M_inv, bev_w, bev_h,
                src_poly, compiled_model, out_layer, cached_mask_data,
                clicked_info[0], sim_goal_click[0], ros_data["mask"], frame_idx
            )

            # Display FPS & Latency
            inf_ms = cached_mask_data.get("latency", 0.0)
            perf_str = f"FPS: {fps:.1f} ({inf_ms:.0f}ms inf)"
            cv2.putText(canvas, perf_str, (canvas.shape[1] - 180, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 255, 180), 1, cv2.LINE_AA)

            if paused:
                cv2.putText(canvas, "** PAUSED **", (canvas.shape[1] // 2 - 80, canvas.shape[0] // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.90, (0, 0, 255), 2, cv2.LINE_AA)

            cv2.imshow(WIN_MAIN, canvas)

            key = cv2.waitKey(20) & 0xFF
            if key == ord("q") or key == 27:
                break
            elif key == ord("s"):
                save_config(p, road_config_path)
            elif key == ord("p"):
                paused = not paused
                print(f"[INFO] {'PAUSED' if paused else 'RESUMED'}")
            elif key == ord("c"):
                sim_goal_click[0] = None
                print("[INFO] Cleared custom click goal; using slider goal.")

    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
