#!/usr/bin/env python3
"""
test_perception.py
------------------
3-panel neural perception report for BOTH images and videos (plus webcam),
reusing `perception.lane_tracker_core.NeuralLaneTracker` and `test_carrot_window.py`.

Panels:
  1. Input Camera Frame (with low-light boost indicator)
  2. Neural Segmentation Classes (Road, Markings, Curbs, Background)
  3. Curved Driving Corridor & Carrot Target

Usage:
  python3 src/perception/test_perception.py --image path/to/image.jpg [--output report.jpg]
  python3 src/perception/test_perception.py --image path/to/video.mp4 --output out.mp4 --headless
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
from test_carrot_window import (
    IMAGE_EXTS,
    attach_trackbars,
    render_carrot_frame,
    resolve_model_path,
    sync_trackbars,
)


def _render_3panel(frame: np.ndarray, res: dict, panel_w=480, panel_h=360) -> np.ndarray:
    pred_orig = res['pred']
    class_map = np.zeros_like(frame)
    class_map[pred_orig == 0] = [40, 40, 40]
    class_map[pred_orig == 1] = [0, 180, 0]
    class_map[pred_orig == 2] = [0, 0, 255]
    class_map[res['is_mark']] = [0, 255, 255]

    vis = render_carrot_frame(res, draw_hud=False)
    p1 = cv2.resize(res['enhanced'], (panel_w, panel_h))
    p2 = cv2.resize(class_map, (panel_w, panel_h))
    p3 = cv2.resize(vis, (panel_w, panel_h))

    cv2.putText(p1, f"1. Input (Luma={res['luma']:.0f}, +{res['boost']:.2f})",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
    cv2.putText(p2, "2. Neural Classes (Road / Mark / Curb)",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2)
    col3 = (0, 255, 0) if res['mode'] != 'NO_ROAD' else (0, 0, 255)
    cv2.putText(p3, f"3. {res['mode']} ({res['latency_ms']:.0f}ms, c={res['curvature']:.2f})",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, col3, 2)

    return np.hstack([p1, p2, p3])


def run_test(image_path: str, output_path=None, headless=False, loop=False, tune=False):
    is_camera = str(image_path).isdigit()
    ext = os.path.splitext(str(image_path))[1].lower()
    is_image = (not is_camera) and (ext in IMAGE_EXTS)

    if not is_camera and not os.path.exists(image_path):
        print(f"Error: Input '{image_path}' does not exist.")
        return None

    model_path = resolve_model_path()
    print(f"[1/3] Loading neural engine: {model_path}")
    compiled, out_layer, backend = load_segmentation_engine(model_path)
    print(f"      Backend: {backend}")

    cfg = TrackerConfig()
    win_name = "Mercury Perception - 3-Panel Report"

    if is_image:
        frame = cv2.imread(image_path)
        if frame is None:
            print(f"Error: Could not read image '{image_path}'.")
            return None
        if frame.shape[1] < 640 or frame.shape[0] < 480:
            s = max(640.0 / frame.shape[1], 480.0 / frame.shape[0])
            frame = cv2.resize(frame, (int(round(frame.shape[1] * s)), int(round(frame.shape[0] * s))))

        tracker = NeuralLaneTracker(compiled, out_layer, cfg, is_video=False)
        info = tracker.process_frame(frame)
        canvas = _render_3panel(frame, info)

        road_px = int(np.count_nonzero(info['pred'] == 1))
        mark_px = int(np.count_nonzero(info['is_mark']))
        print(f"[2/3] {os.path.basename(image_path)}: mode={info['mode']} lat={info['latency_ms']:.1f}ms "
              f"road={road_px:,} mark={mark_px:,} curve={info['curvature']:.2f} err={info['error_px']:+d}px")

        if output_path is None:
            output_path = os.path.join(os.path.dirname(image_path), 'perception_test_report.jpg')
        cv2.imwrite(output_path, canvas)
        print(f"[3/3] Output saved to: {output_path}")

        if not headless:
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
            ctrl_win = attach_trackbars(cfg) if tune else None
            while True:
                if ctrl_win:
                    sync_trackbars(ctrl_win, cfg)
                    canvas = _render_3panel(frame, tracker.process_frame(frame))
                cv2.imshow(win_name, canvas)
                key = cv2.waitKey(50 if ctrl_win else 0) & 0xFF
                if key in (ord('q'), 27) or not ctrl_win:
                    break
            cv2.destroyAllWindows()
        return output_path

    src = int(image_path) if is_camera else image_path
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"Error: Could not open video/camera '{image_path}'.")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0 or fps > 120.0:
        fps = 25.0

    panel_w, panel_h = 480, 360
    writer = None
    out_size = (panel_w * 3, panel_h)
    if output_path:
        writer, used_codec, out_size = open_video_writer(output_path, fps, out_size)
        print(f"      Recording 3-panel MP4 using codec '{used_codec}' ({out_size[0]}x{out_size[1]} @ {fps:.2f} fps)")

    tracker = NeuralLaneTracker(compiled, out_layer, cfg, is_video=True)
    ctrl_win = None
    if not headless:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        if tune:
            ctrl_win = attach_trackbars(cfg)

    paused = False
    frame_idx = 0
    last_canvas = None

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
                last_canvas = _render_3panel(frame, info, panel_w, panel_h)
                frame_idx += 1
                if writer is not None:
                    frame_out = last_canvas if last_canvas.shape[1] == out_size[0] and last_canvas.shape[0] == out_size[1] else cv2.resize(last_canvas, out_size)
                    writer.write(frame_out)
                if frame_idx % 30 == 0:
                    print(f"[frame {frame_idx}] mode={info['mode']} lat={info['latency_ms']:.1f}ms "
                          f"curve={info['curvature']:.2f} err={info['error_px']:+d}px")
            elif ctrl_win and last_canvas is not None:
                sync_trackbars(ctrl_win, cfg)

            if not headless and last_canvas is not None:
                cv2.imshow(win_name, last_canvas)
                key = cv2.waitKey(1 if not paused else 30) & 0xFF
                if key in (ord('q'), 27):
                    break
                elif key == ord(' '):
                    paused = not paused
    finally:
        cap.release()
        if writer is not None:
            writer.release()
            print(f"[3/3] Output video saved to: {output_path}")
        if not headless:
            cv2.destroyAllWindows()
    return output_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Test Neural Perception (3-Panel Image / Video)")
    parser.add_argument('--image', '--input', '-i', dest='image', required=True,
                        help="Path to input image, video, or camera index")
    parser.add_argument('--output', '--save', '-o', dest='output', default=None,
                        help="Path to save output image or .mp4 video")
    parser.add_argument('--headless', action='store_true', help="Run without opening GUI window")
    parser.add_argument('--loop', action='store_true', help="Loop video playback in GUI mode")
    parser.add_argument('--tune', action='store_true', help="Open interactive parameter trackbars")
    args = parser.parse_args()
    run_test(args.image, args.output, args.headless, args.loop, args.tune)
