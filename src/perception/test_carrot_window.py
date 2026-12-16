#!/usr/bin/env python3
"""
test_carrot_window.py
---------------------
Standalone runner for Mercury UGV Neural Lane Carrot Tracking (images, videos, or webcam).
Uses `perception.lane_tracker_core.NeuralLaneTracker` on `road_segmentation.onnx`.

Usage:
  python3 src/perception/test_carrot_window.py [--image path/to/image_or_video] [--save output] [--headless] [--loop] [--tune]
"""

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perception.lane_tracker_core import (
    NeuralLaneTracker,
    TrackerConfig,
    load_segmentation_engine,
    open_video_writer,
)

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}


def render_carrot_frame(res: dict, draw_hud: bool = True) -> np.ndarray:
    """Render corridor, lane curves, carrot bullseye, BEV schematic inset, and HUD."""
    vis = res['enhanced'].copy()
    fh, fw = vis.shape[:2]
    mode = res['mode']
    carrot = res['carrot_px']
    mid_x = fw // 2

    if mode in ("LANE_CENTERING", "ROAD_CENTERING") and carrot is not None:
        cx, cy = carrot
        green = np.zeros_like(vis)
        green[res['corridor_mask'] > 0] = (0, 220, 0)
        vis = cv2.addWeighted(vis, 0.70, green, 0.35, 0)
        if mode == "LANE_CENTERING":
            vis[res['is_mark']] = (255, 255, 0)

        cv2.polylines(vis, [np.array(res['pts_l'], dtype=np.int32)], False, (255, 255, 0), 3, cv2.LINE_AA)
        cv2.polylines(vis, [np.array(res['pts_r'], dtype=np.int32)], False, (255, 255, 0), 3, cv2.LINE_AA)
        cv2.polylines(vis, [np.array(res['pts_mid'], dtype=np.int32)], False, (0, 255, 255), 3, cv2.LINE_AA)

        cv2.arrowedLine(vis, (mid_x, fh - 15), (cx, cy), (0, 255, 255), 3, tipLength=0.04)
        cv2.circle(vis, (cx, cy), 22, (0, 0, 255), 3, cv2.LINE_AA)
        cv2.circle(vis, (cx, cy), 13, (0, 140, 255), -1, cv2.LINE_AA)
        cv2.circle(vis, (cx, cy), 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.line(vis, (cx - 30, cy), (cx + 30, cy), (0, 0, 255), 2, cv2.LINE_AA)
        cv2.line(vis, (cx, cy - 30), (cx, cy + 30), (0, 0, 255), 2, cv2.LINE_AA)

        tag = "CARROT TARGET (ROAD MIDPOINT) 1.0m"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        bx0 = max(10, min(fw - tw - 20, cx + 18))
        by0 = max(th + 10, min(fh - 15, cy - 10))
        cv2.rectangle(vis, (bx0 - 4, by0 - th - 4), (bx0 + tw + 4, by0 + 4), (0, 0, 0), -1)
        cv2.rectangle(vis, (bx0 - 4, by0 - th - 4), (bx0 + tw + 4, by0 + 4), (0, 0, 255), 1)
        cv2.putText(vis, tag, (bx0, by0), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    else:
        warn_txt = "NO ROAD / LANE DETECTED"
        (ww, wh), _ = cv2.getTextSize(warn_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        wx0, wy0 = max(10, (fw - ww) // 2), fh // 2
        cv2.rectangle(vis, (wx0 - 10, wy0 - wh - 10), (wx0 + ww + 10, wy0 + 10), (0, 0, 0), -1)
        cv2.rectangle(vis, (wx0 - 10, wy0 - wh - 10), (wx0 + ww + 10, wy0 + 10), (0, 0, 255), 2)
        cv2.putText(vis, warn_txt, (wx0, wy0), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

    if draw_hud:
        pip_w = min(240, max(120, int(fw * 0.28)))
        pip_h = min(110, max(60, int(fh * 0.20)))
        bev_pip = np.zeros((pip_h, pip_w, 3), dtype=np.uint8)
        if mode in ("LANE_CENTERING", "ROAD_CENTERING") and carrot is not None:
            b_lx0, b_rx0 = int(pip_w * 0.15), int(pip_w * 0.85)
            b_lx1, b_rx1 = int(pip_w * 0.35), int(pip_w * 0.65)
            bev_poly = np.array([[b_lx0, pip_h - 1], [b_lx1, 0], [b_rx1, 0], [b_rx0, pip_h - 1]], dtype=np.int32)
            cv2.fillPoly(bev_pip, [bev_poly], (0, 180, 0))
            cv2.polylines(bev_pip, [bev_poly[:2]], False, (255, 255, 0), 2)
            cv2.polylines(bev_pip, [bev_poly[2:]], False, (255, 255, 0), 2)
            cv2.line(bev_pip, (pip_w // 2, pip_h - 1), (pip_w // 2, 0), (0, 255, 255), 2)
            c_bev_y = int(pip_h * 0.75)
            cv2.circle(bev_pip, (pip_w // 2, c_bev_y), 5, (0, 0, 255), -1)
            cv2.circle(bev_pip, (pip_w // 2, c_bev_y), 7, (255, 255, 255), 1)
        else:
            cv2.putText(bev_pip, "NO ROAD", (pip_w // 2 - 35, pip_h // 2 + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

        px0, py0 = max(10, fw - pip_w - 15), 15
        cv2.rectangle(vis, (px0 - 2, py0 - 2), (px0 + pip_w + 2, py0 + pip_h + 2), (255, 255, 255), 2)
        vis[py0:py0 + pip_h, px0:px0 + pip_w] = bev_pip
        cv2.rectangle(vis, (px0, py0), (px0 + pip_w, py0 + 18), (0, 0, 0), -1)
        cv2.putText(vis, "BEV TOP-DOWN VIEW", (px0 + 5, py0 + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1)

        hud_w = min(460, max(250, int(fw * 0.54)))
        hud_h = min(110, max(70, int(fh * 0.22)))
        hud_x, hud_y = 15, 15
        sub = vis[hud_y:hud_y + hud_h, hud_x:hud_x + hud_w]
        vis[hud_y:hud_y + hud_h, hud_x:hud_x + hud_w] = cv2.addWeighted(sub, 0.35, np.zeros_like(sub), 0.65, 0)
        cv2.rectangle(vis, (hud_x, hud_y), (hud_x + hud_w, hud_y + hud_h), (80, 80, 80), 1)

        dt, curv, luma, boost = res['latency_ms'], res['curvature'], res['luma'], res['boost']
        if mode == "LANE_CENTERING":
            cv2.putText(vis, "MODE: LANE CENTERING (CURVED MIDPOINT)", (hud_x + 10, hud_y + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 0), 2)
            cv2.putText(vis, f"LAT: {dt:.0f}ms | CURVE: {curv:.2f} | LUMA: {luma:.0f} (+{boost:.2f})",
                        (hud_x + 10, hud_y + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (240, 240, 240), 1)
            cv2.putText(vis, "DRIVE ZONE: LOCKED (BETWEEN LANES)",
                        (hud_x + 10, hud_y + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 255, 0), 1)
        elif mode == "ROAD_CENTERING":
            cv2.putText(vis, "MODE: ROAD CENTERING (UNMARKED ROAD)", (hud_x + 10, hud_y + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 0), 2)
            cv2.putText(vis, f"LAT: {dt:.0f}ms | CURVE: {curv:.2f} | LUMA: {luma:.0f} (+{boost:.2f})",
                        (hud_x + 10, hud_y + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (240, 240, 240), 1)
            cv2.putText(vis, "DRIVE ZONE: ROAD SURFACE (NO LANES DETECTED)",
                        (hud_x + 10, hud_y + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 0), 1)
        else:
            cv2.putText(vis, "MODE: NO ROAD DETECTED", (hud_x + 10, hud_y + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 255), 2)
            cv2.putText(vis, f"CARROT: NONE | LUMA: {luma:.0f}",
                        (hud_x + 10, hud_y + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 0, 255), 1)
            cv2.putText(vis, "DRIVE ZONE: UNLOCKED (ZERO VISIBILITY)",
                        (hud_x + 10, hud_y + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 0, 255), 1)
        cv2.putText(vis, "KEYS: [SPACE] PAUSE  [S] SAVE  [Q/ESC] QUIT", (hud_x + 10, hud_y + 94),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)

    return vis


def attach_trackbars(cfg: TrackerConfig):
    ctrl_win = "Mercury UGV - Tuner"
    cv2.namedWindow(ctrl_win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(ctrl_win, 420, 260)
    cv2.createTrackbar("ROI Top %", ctrl_win, int(cfg.roi_top_frac * 100), 70, lambda _: None)
    cv2.createTrackbar("LowLight Thr", ctrl_win, int(cfg.low_light_thresh), 180, lambda _: None)
    cv2.createTrackbar("CLAHE x10", ctrl_win, int(cfg.clahe_clip_max * 10), 60, lambda _: None)
    cv2.createTrackbar("Lookahead %", ctrl_win, int(cfg.lookahead_frac * 100), 55, lambda _: None)
    cv2.createTrackbar("CurvePull %", ctrl_win, int(cfg.curve_pullback * 100), 30, lambda _: None)
    cv2.createTrackbar("EMA x100", ctrl_win, int(cfg.ema_alpha * 100), 100, lambda _: None)
    cv2.createTrackbar("PolyDeg 1-2", ctrl_win, cfg.poly_degree, 2, lambda _: None)
    return ctrl_win


def sync_trackbars(ctrl_win: str, cfg: TrackerConfig):
    cfg.roi_top_frac = max(0.10, cv2.getTrackbarPos("ROI Top %", ctrl_win) / 100.0)
    cfg.low_light_thresh = float(cv2.getTrackbarPos("LowLight Thr", ctrl_win))
    cfg.clahe_clip_max = max(1.0, cv2.getTrackbarPos("CLAHE x10", ctrl_win) / 10.0)
    cfg.lookahead_frac = max(0.10, cv2.getTrackbarPos("Lookahead %", ctrl_win) / 100.0)
    cfg.curve_pullback = cv2.getTrackbarPos("CurvePull %", ctrl_win) / 100.0
    cfg.ema_alpha = max(0.05, cv2.getTrackbarPos("EMA x100", ctrl_win) / 100.0)
    cfg.poly_degree = max(1, cv2.getTrackbarPos("PolyDeg 1-2", ctrl_win))


def resolve_model_path() -> str:
    for candidate in (
        os.path.join(os.path.dirname(__file__), 'models', 'road_segmentation.onnx'),
        os.path.join(os.getcwd(), 'src', 'perception', 'models', 'road_segmentation.onnx'),
    ):
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError("road_segmentation.onnx not found in src/perception/models/")


def run_carrot_window(image_path=None, save_output=None, headless=False, loop=False, tune=False):
    if image_path is None:
        for c in ('data/test_road.jpg', 'src/perception/models/test_overlay.jpg', 'data/target.jpg'):
            if os.path.exists(c):
                image_path = c
                break

    if not image_path:
        print("Error: No test image or video provided.")
        return

    is_camera = str(image_path).isdigit()
    ext = os.path.splitext(str(image_path))[1].lower()
    is_image = (not is_camera) and (ext in IMAGE_EXTS)

    if not is_camera and not os.path.exists(image_path):
        print(f"Error: Input '{image_path}' not found.")
        return

    model_path = resolve_model_path()
    print(f"[1/3] Loading segmentation engine from {model_path}...")
    compiled, out_layer, backend = load_segmentation_engine(model_path)
    print(f"      Backend: {backend}")

    cfg = TrackerConfig()
    win_name = 'Mercury UGV - Lane Carrot Tracking'

    if is_image:
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"Error: Could not read image at '{image_path}'.")
            return
        if frame.shape[1] < 640 or frame.shape[0] < 480:
            scale = max(640.0 / frame.shape[1], 480.0 / frame.shape[0])
            frame = cv2.resize(frame, (int(round(frame.shape[1] * scale)), int(round(frame.shape[0] * scale))))

        tracker = NeuralLaneTracker(compiled, out_layer, cfg, is_video=False)
        print(f"[2/3] Running perception on image '{image_path}' ({frame.shape[1]}x{frame.shape[0]})...")
        info = tracker.process_frame(frame)
        vis = render_carrot_frame(info, draw_hud=True)
        print(f"[3/3] mode={info['mode']} lat={info['latency_ms']:.1f}ms luma={info['luma']:.1f} "
              f"boost={info['boost']:.2f} curve={info['curvature']:.2f} err={info['error_px']:+d}px")

        if save_output:
            cv2.imwrite(save_output, vis)
            print(f"Saved visualization screenshot to: {save_output}")

        if not headless:
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win_name, min(1280, frame.shape[1]), min(800, frame.shape[0]))
            ctrl_win = attach_trackbars(cfg) if tune else None
            while True:
                if ctrl_win:
                    sync_trackbars(ctrl_win, cfg)
                    vis = render_carrot_frame(tracker.process_frame(frame), draw_hud=True)
                cv2.imshow(win_name, vis)
                key = cv2.waitKey(50 if ctrl_win else 0) & 0xFF
                if key in (ord('q'), 27) or not ctrl_win:
                    break
                if key == ord('s'):
                    snap = save_output or 'carrot_snapshot.jpg'
                    cv2.imwrite(snap, vis)
                    print(f"Saved snapshot: {snap}")
            cv2.destroyAllWindows()
        return

    src = int(image_path) if is_camera else image_path
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"Error: Could not open video/camera '{image_path}'.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0 or fps > 120.0:
        fps = 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    out_size = (w, h)
    if save_output:
        writer, used_codec, out_size = open_video_writer(save_output, fps, (w, h))
        print(f"      Recording MP4 using codec '{used_codec}' ({out_size[0]}x{out_size[1]} @ {fps:.2f} fps)")

    tracker = NeuralLaneTracker(compiled, out_layer, cfg, is_video=True)
    ctrl_win = None
    if not headless:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, min(1280, w), min(800, h))
        if tune:
            ctrl_win = attach_trackbars(cfg)

    paused = False
    frame_idx = 0
    last_vis = None
    mode_counts = {}
    lat_sum = 0.0
    err_abs_sum = 0.0

    try:
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    if loop and not is_camera and not headless:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    break
                if ctrl_win:
                    sync_trackbars(ctrl_win, cfg)
                info = tracker.process_frame(frame)
                last_vis = render_carrot_frame(info, draw_hud=True)
                frame_idx += 1
                mode_counts[info['mode']] = mode_counts.get(info['mode'], 0) + 1
                lat_sum += info['latency_ms']
                err_abs_sum += abs(info['error_px'])
                if writer is not None:
                    frame_out = last_vis if last_vis.shape[1] == out_size[0] and last_vis.shape[0] == out_size[1] else cv2.resize(last_vis, out_size)
                    writer.write(frame_out)
                if frame_idx % 30 == 0:
                    print(f"[frame {frame_idx}] mode={info['mode']} lat={info['latency_ms']:.1f}ms "
                          f"luma={info['luma']:.0f} curve={info['curvature']:.2f} err={info['error_px']:+d}px")
            elif ctrl_win and last_vis is not None:
                sync_trackbars(ctrl_win, cfg)

            if not headless and last_vis is not None:
                cv2.imshow(win_name, last_vis)
                key = cv2.waitKey(1 if not paused else 30) & 0xFF
                if key in (ord('q'), 27):
                    break
                elif key == ord(' '):
                    paused = not paused
                elif key == ord('s'):
                    snap = f"carrot_snap_{frame_idx}.jpg"
                    cv2.imwrite(snap, last_vis)
                    print(f"Saved snapshot: {snap}")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
            print(f"Saved output video to: {save_output}")
        if frame_idx > 0:
            avg_lat = lat_sum / frame_idx
            avg_err = err_abs_sum / frame_idx
            lc_pct = 100.0 * mode_counts.get('LANE_CENTERING', 0) / frame_idx
            rc_pct = 100.0 * mode_counts.get('ROAD_CENTERING', 0) / frame_idx
            print(f"[Summary] frames={frame_idx} avg_lat={avg_lat:.1f}ms ({1000.0/max(1.0, avg_lat):.1f} FPS) "
                  f"LANE={lc_pct:.1f}% ROAD={rc_pct:.1f}% mean_|err|={avg_err:.1f}px")
        if not headless:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Test Neural Lane Detection with Carrot Window (Image / Video)")
    parser.add_argument('--image', '--input', '-i', dest='image', type=str, default=None,
                        help="Input image path, video path, or camera index")
    parser.add_argument('--save', '-o', type=str, default=None, help="Path to save output image or .mp4 video")
    parser.add_argument('--headless', action='store_true', help="Run without opening GUI window")
    parser.add_argument('--loop', action='store_true', help="Loop video playback in GUI mode")
    parser.add_argument('--tune', action='store_true', help="Open interactive parameter trackbars")
    args = parser.parse_args()
    run_carrot_window(args.image, args.save, args.headless, args.loop, args.tune)
