#!/usr/bin/env python3
"""
test_carrot_window.py
---------------------
Standalone runner for Mercury UGV Neural Lane Carrot Tracking.
Uses OpenVINO Neural Network Model (road_segmentation.onnx) to:
1. Detect Road Surface (Class 1) and White Lane Markings (Class 3).
2. Lock Drivable Zone (Green Overlay) strictly between the White Lanes.
3. Compute Road Midpoint Centerline and place Carrot Target at the road midpoint.
4. Render Top-Right BEV Inset & Top-Left Telemetry HUD in ONE single window.

Usage:
  python3 src/perception/test_carrot_window.py [--image path/to/image.jpg] [--save output.jpg] [--headless]
"""

import sys, os, argparse, time, json
import cv2
import numpy as np

def run_carrot_window(image_path=None, save_output=None, headless=False):
    if image_path is None or not os.path.exists(image_path):
        candidates = [
            'data/test_road.jpg',
            os.path.expanduser('~/.gemini/antigravity-ide/brain/fcedcf9f-a9f8-43be-bc0f-03f8c0be54e4/test_road_camera_frame_1793539282101.jpg'),
            'src/perception/models/test_road.jpg',
            'data/target.jpg'
        ]
        for c in candidates:
            if os.path.exists(c):
                image_path = c
                break

    if not image_path or not os.path.exists(image_path):
        print("Error: No test image found.")
        return

    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Error: Could not read image at '{image_path}'.")
        return

    fh, fw = frame.shape[:2]
    # If image is smaller than standard display resolution, upscale with preserved aspect ratio
    if fw < 640 or fh < 480:
        scale = max(640.0 / fw, 480.0 / fh)
        new_w = int(round(fw * scale))
        new_h = int(round(fh * scale))
        frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        fh, fw = frame.shape[:2]

    print(f"[1/4] Loaded image '{image_path}' ({fw}x{fh})")

    # ── 1. Load Neural Model ─────────────────────────────────────────────────
    model_path = os.path.join(os.path.dirname(__file__), 'models', 'road_segmentation.onnx')
    if not os.path.exists(model_path):
        model_path = '/home/ario/leap/documents/ugv/mercury/src/perception/models/road_segmentation.onnx'

    print(f"[2/4] Loading OpenVINO engine from {model_path}...")
    import openvino as ov
    core = ov.Core()
    model = core.read_model(model_path)
    compiled = core.compile_model(model, 'CPU')
    out_layer = compiled.output(0)

    # ── 2. Run Pure Neural Model Inference ───────────────────────────────────
    print("[3/4] Running neural road & lane segmentation (OpenVINO)...")
    inp = cv2.resize(frame, (896, 512)).astype(np.float32)
    t0 = time.time()
    res = compiled([inp[np.newaxis, ...]])[out_layer][0]
    pred = np.argmax(res, axis=-1).astype(np.uint8)
    pred_orig = cv2.resize(pred, (fw, fh), interpolation=cv2.INTER_NEAREST)
    dt = (time.time() - t0) * 1000.0

    # Neural Classes: 0=Background, 1=Road (Asphalt), 2=Curb, 3=Lane Markings (White Lines)
    is_road = (pred_orig == 1)
    is_mark = (pred_orig == 3)
    drivable_surface = (is_road | is_mark).astype(np.uint8) * 255

    # ── 3. Extract Drivable Corridor: Lane-First, Road-Fallback ─────────────
    roi_top_frac = 0.38
    roi_y = int(fh * roi_top_frac)
    roi_bot = int(fh * 0.90)  # Stop cleanly above vehicle hood
    mid_x = fw // 2

    # Global presence check: Is an actual road present in the frame?
    total_road_px = int(np.count_nonzero(drivable_surface[roi_y:roi_bot, :]))
    mean_bright = float(np.mean(frame[roi_y:roi_bot, :]))

    # Minimum presence guard to completely eliminate false positives on black / covered camera
    has_basic_vis = (mean_bright >= 14.0 and total_road_px >= 3500)

    # 1. First, search for white lane markings (Class 3)
    lane_ys, lane_left_xs, lane_right_xs = [], [], []
    if has_basic_vis:
        for y in range(roi_bot, roi_y, -4):
            cols_m = np.where(is_mark[y, :])[0]
            if len(cols_m) >= 2:
                left_c = cols_m[cols_m < mid_x]
                right_c = cols_m[cols_m >= mid_x]
                if len(left_c) > 0 and len(right_c) > 0:
                    lane_ys.append(y)
                    lane_left_xs.append(float(np.median(left_c)))
                    lane_right_xs.append(float(np.median(right_c)))

    has_lanes = (len(lane_ys) >= 6 and (max(lane_ys) - min(lane_ys)) >= 20)

    # 2. Second, if white lanes NOT present, search for normal road surface boundaries (Class 1 or 3)
    road_ys, road_left_xs, road_right_xs = [], [], []
    if has_basic_vis and not has_lanes:
        for y in range(roi_bot, roi_y, -4):
            cols_r = np.where(drivable_surface[y, :])[0]
            if len(cols_r) >= 25:
                l_edge = cols_r[0]
                r_edge = cols_r[-1]
                if r_edge - l_edge >= 35:
                    road_ys.append(y)
                    road_left_xs.append(float(l_edge))
                    road_right_xs.append(float(r_edge))

    has_road = (len(road_ys) >= 6 and (max(road_ys) - min(road_ys)) >= 20)

    eval_ys = np.linspace(roi_y, roi_bot, 70)
    pts_l, pts_r, pts_mid = [], [], []
    cx, cy = None, None
    lane_corridor_mask = np.zeros((fh, fw), dtype=np.uint8)

    if has_lanes:
        mode = "LANE_CENTERING"
        # Fit clean perspective lines through detected white lane markings
        poly_l = np.polyfit(lane_ys, lane_left_xs, 1)
        poly_r = np.polyfit(lane_ys, lane_right_xs, 1)
        xl = np.clip(np.polyval(poly_l, eval_ys), 0, fw - 1)
        xr = np.clip(np.polyval(poly_r, eval_ys), 0, fw - 1)

        # Enforce minimum separation
        for i in range(len(eval_ys)):
            if xr[i] <= xl[i] + 40:
                mid = (xl[i] + xr[i]) / 2.0
                xl[i] = mid - (fw * 0.20)
                xr[i] = mid + (fw * 0.20)

        mid_xs = (xl + xr) / 2.0
        pts_l = [(int(round(x)), int(round(y))) for x, y in zip(xl, eval_ys)]
        pts_r = [(int(round(x)), int(round(y))) for x, y in zip(xr, eval_ys)]
        corridor_poly = np.array(pts_l + pts_r[::-1], dtype=np.int32)
        cv2.fillPoly(lane_corridor_mask, [corridor_poly], 255)
        # Lock strictly to drivable surface
        lane_corridor_mask = cv2.bitwise_and(lane_corridor_mask, drivable_surface)

        pts_mid = [(int(round(x)), int(round(y))) for x, y in zip(mid_xs, eval_ys)]
        c_idx = int(len(eval_ys) * 0.75)
        cx = int(round(mid_xs[c_idx]))
        cy = int(round(eval_ys[c_idx]))

    elif has_road:
        mode = "ROAD_CENTERING"
        # Fit perspective lines through actual normal road edges
        poly_l = np.polyfit(road_ys, road_left_xs, 1)
        poly_r = np.polyfit(road_ys, road_right_xs, 1)
        xl = np.clip(np.polyval(poly_l, eval_ys), 0, fw - 1)
        xr = np.clip(np.polyval(poly_r, eval_ys), 0, fw - 1)

        # Enforce minimum separation
        for i in range(len(eval_ys)):
            if xr[i] <= xl[i] + 40:
                mid = (xl[i] + xr[i]) / 2.0
                xl[i] = mid - (fw * 0.20)
                xr[i] = mid + (fw * 0.20)

        mid_xs = (xl + xr) / 2.0
        pts_l = [(int(round(x)), int(round(y))) for x, y in zip(xl, eval_ys)]
        pts_r = [(int(round(x)), int(round(y))) for x, y in zip(xr, eval_ys)]
        corridor_poly = np.array(pts_l + pts_r[::-1], dtype=np.int32)
        cv2.fillPoly(lane_corridor_mask, [corridor_poly], 255)
        lane_corridor_mask = cv2.bitwise_and(lane_corridor_mask, drivable_surface)

        pts_mid = [(int(round(x)), int(round(y))) for x, y in zip(mid_xs, eval_ys)]
        c_idx = int(len(eval_ys) * 0.75)
        cx = int(round(mid_xs[c_idx]))
        cy = int(round(eval_ys[c_idx]))

    else:
        mode = "NO_ROAD"
        lane_corridor_mask = np.zeros((fh, fw), dtype=np.uint8)

    # ── 4. Render Single-Window Visualization ────────────────────────────────
    vis = frame.copy()

    if mode in ("LANE_CENTERING", "ROAD_CENTERING") and cx is not None:
        # Green transparent overlay strictly between lane markings or road surface
        green = np.zeros_like(vis)
        green[lane_corridor_mask > 0] = (0, 220, 0)
        vis = cv2.addWeighted(vis, 0.70, green, 0.35, 0)

        # Highlight neural lane markings in bright cyan if present
        if mode == "LANE_CENTERING":
            vis[is_mark] = (255, 255, 0)

        # Draw detected boundary lines in cyan
        cv2.polylines(vis, [np.array(pts_l, dtype=np.int32)], False, (255, 255, 0), 3, cv2.LINE_AA)
        cv2.polylines(vis, [np.array(pts_r, dtype=np.int32)], False, (255, 255, 0), 3, cv2.LINE_AA)

        # Draw Road Midpoint Centerline (Bright Yellow)
        cv2.polylines(vis, [np.array(pts_mid, dtype=np.int32)], False, (0, 255, 255), 3, cv2.LINE_AA)

        # Guidance Arrow from vehicle base-link
        bot_px = (mid_x, fh - 15)
        cv2.arrowedLine(vis, bot_px, (cx, cy), (0, 255, 255), 3, tipLength=0.04)

        # Carrot Target Bullseye
        cv2.circle(vis, (cx, cy), 22, (0, 0, 255), 3, cv2.LINE_AA)
        cv2.circle(vis, (cx, cy), 13, (0, 140, 255), -1, cv2.LINE_AA)
        cv2.circle(vis, (cx, cy), 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.line(vis, (cx - 30, cy), (cx + 30, cy), (0, 0, 255), 2, cv2.LINE_AA)
        cv2.line(vis, (cx, cy - 30), (cx, cy + 30), (0, 0, 255), 2, cv2.LINE_AA)

        tag = f"CARROT TARGET (ROAD MIDPOINT) 1.0m"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        bx0 = max(10, min(fw - tw - 20, cx + 18))
        by0 = max(th + 10, min(fh - 15, cy - 10))
        cv2.rectangle(vis, (bx0 - 4, by0 - th - 4), (bx0 + tw + 4, by0 + 4), (0, 0, 0), -1)
        cv2.rectangle(vis, (bx0 - 4, by0 - th - 4), (bx0 + tw + 4, by0 + 4), (0, 0, 255), 1)
        cv2.putText(vis, tag, (bx0, by0), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    else:
        # Warning banner when camera is dark, covered, or off-road
        warn_txt = "NO ROAD / LANE DETECTED"
        (ww, wh), _ = cv2.getTextSize(warn_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        wx0 = max(10, (fw - ww) // 2)
        wy0 = fh // 2
        cv2.rectangle(vis, (wx0 - 10, wy0 - wh - 10), (wx0 + ww + 10, wy0 + 10), (0, 0, 0), -1)
        cv2.rectangle(vis, (wx0 - 10, wy0 - wh - 10), (wx0 + ww + 10, wy0 + 10), (0, 0, 255), 2)
        cv2.putText(vis, warn_txt, (wx0, wy0), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

    # Top-Right BEV Top-Down Schematic Inset
    pip_w = min(240, max(120, int(fw * 0.28)))
    pip_h = min(110, max(60, int(fh * 0.20)))
    bev_pip = np.zeros((pip_h, pip_w, 3), dtype=np.uint8)

    if mode in ("LANE_CENTERING", "ROAD_CENTERING") and cx is not None:
        # Draw converging lane walls & midpoint in BEV inset
        b_lx0, b_rx0 = int(pip_w * 0.15), int(pip_w * 0.85)
        b_lx1, b_rx1 = int(pip_w * 0.35), int(pip_w * 0.65)
        bev_poly = np.array([
            [b_lx0, pip_h - 1], [b_lx1, 0], [b_rx1, 0], [b_rx0, pip_h - 1]
        ], dtype=np.int32)
        cv2.fillPoly(bev_pip, [bev_poly], (0, 180, 0))
        cv2.polylines(bev_pip, [bev_poly[:2]], False, (255, 255, 0), 2)
        cv2.polylines(bev_pip, [bev_poly[2:]], False, (255, 255, 0), 2)
        # Centerline in BEV inset
        cv2.line(bev_pip, (pip_w // 2, pip_h - 1), (pip_w // 2, 0), (0, 255, 255), 2)
        # Carrot dot in BEV inset (at 1.0m lookahead)
        c_bev_y = int(pip_h * 0.75)
        cv2.circle(bev_pip, (pip_w // 2, c_bev_y), 5, (0, 0, 255), -1)
        cv2.circle(bev_pip, (pip_w // 2, c_bev_y), 7, (255, 255, 255), 1)
    else:
        cv2.putText(bev_pip, "NO ROAD", (pip_w // 2 - 35, pip_h // 2 + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

    px0 = max(10, fw - pip_w - 15)
    py0 = 15
    cv2.rectangle(vis, (px0 - 2, py0 - 2), (px0 + pip_w + 2, py0 + pip_h + 2), (255, 255, 255), 2)
    vis[py0:py0 + pip_h, px0:px0 + pip_w] = bev_pip
    cv2.rectangle(vis, (px0, py0), (px0 + pip_w, py0 + 18), (0, 0, 0), -1)
    cv2.putText(vis, "BEV TOP-DOWN VIEW", (px0 + 5, py0 + 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1)

    # Top-Left HUD Telemetry Overlay
    hud_w = min(440, max(250, int(fw * 0.52)))
    hud_h = min(105, max(70, int(fh * 0.22)))
    hud_x, hud_y = 15, 15
    sub = vis[hud_y:hud_y + hud_h, hud_x:hud_x + hud_w]
    blk = np.zeros_like(sub)
    vis[hud_y:hud_y + hud_h, hud_x:hud_x + hud_w] = cv2.addWeighted(sub, 0.35, blk, 0.65, 0)
    cv2.rectangle(vis, (hud_x, hud_y), (hud_x + hud_w, hud_y + hud_h), (80, 80, 80), 1)

    if mode == "LANE_CENTERING":
        cv2.putText(vis, "MODE: LANE CENTERING (STRICT MIDPOINT)", (hud_x + 10, hud_y + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 0), 2)
        cv2.putText(vis, f"CARROT: (X: +1.00m, Y: 0.00m) | LAT: {dt:.0f}ms",
                    (hud_x + 10, hud_y + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 240, 240), 1)
        cv2.putText(vis, "DRIVE ZONE: LOCKED (BETWEEN WHITE LANES)",
                    (hud_x + 10, hud_y + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 0), 1)
    elif mode == "ROAD_CENTERING":
        cv2.putText(vis, "MODE: ROAD CENTERING (UNMARKED ROAD)", (hud_x + 10, hud_y + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 0), 2)
        cv2.putText(vis, f"CARROT: (X: +1.00m, Y: 0.00m) | LAT: {dt:.0f}ms",
                    (hud_x + 10, hud_y + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 240, 240), 1)
        cv2.putText(vis, "DRIVE ZONE: ROAD SURFACE (NO LANES DETECTED)",
                    (hud_x + 10, hud_y + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 0), 1)
    else:
        cv2.putText(vis, "MODE: NO ROAD DETECTED", (hud_x + 10, hud_y + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 255), 2)
        cv2.putText(vis, "CARROT: NONE (NO ROAD IN VIEW)",
                    (hud_x + 10, hud_y + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 0, 255), 1)
        cv2.putText(vis, "DRIVE ZONE: UNLOCKED (ZERO VISIBILITY)",
                    (hud_x + 10, hud_y + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 255), 1)
    cv2.putText(vis, "PRESS ANY KEY TO CLOSE WINDOW", (hud_x + 10, hud_y + 92),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 180, 180), 1)

    if save_output:
        cv2.imwrite(save_output, vis)
        print(f"[4/4] Saved visualization screenshot to: {save_output}")

    if not headless:
        print("\n>>> OPENING WINDOW: 'Mercury UGV - Lane Carrot Tracking' <<<")
        cv2.namedWindow('Mercury UGV - Lane Carrot Tracking', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Mercury UGV - Lane Carrot Tracking', min(1280, fw), min(800, fh))
        cv2.imshow('Mercury UGV - Lane Carrot Tracking', vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        print("Window closed.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Test Neural Lane Detection with Carrot Window")
    parser.add_argument('--image', type=str, default=None, help="Input image path")
    parser.add_argument('--save', type=str, default=None, help="Path to save output screenshot")
    parser.add_argument('--headless', action='store_true', help="Run without opening GUI window")
    args = parser.parse_args()
    run_carrot_window(args.image, args.save, args.headless)
