#!/usr/bin/env python3
"""
test_perception.py
------------------
Interactive tool to test the Neural Semantic Perception on any camera image.
Outputs a 3-panel visual report:
  Panel 1: Input Camera Frame
  Panel 2: Neural Segmentation Classes (Road, Markings, Curbs, Background)
  Panel 3: Final Driving Corridor & Safe Centerline

Usage:
  python3 src/perception/test_perception.py --image path/to/image.jpg
"""

import sys, os, argparse, time
import cv2
import numpy as np

def run_test(image_path, output_path=None):
    if not os.path.exists(image_path):
        print(f"Error: Image '{image_path}' does not exist.")
        return

    frame = cv2.imread(image_path)
    if frame is None:
        print(f"Error: Could not read image '{image_path}'.")
        return

    fh, fw = frame.shape[:2]
    print(f"[1/4] Loaded image '{image_path}' ({fw}x{fh})")

    # ── 1. Load Neural Model ─────────────────────────────────────────────────
    model_path = os.path.join(os.path.dirname(__file__), 'models', 'road_segmentation.onnx')
    if not os.path.exists(model_path):
        model_path = '/home/ario/leap/documents/ugv/mercury/src/perception/models/road_segmentation.onnx'

    print(f"[2/4] Loading OpenVINO engine: {model_path}")
    try:
        import openvino as ov
        core = ov.Core()
        model = core.read_model(model_path)
        compiled = core.compile_model(model, 'CPU')
        out_layer = compiled.output(0)
        backend = "OpenVINO-CPU"
    except Exception as e:
        print(f"OpenVINO fallback to ONNX Runtime: {e}")
        import onnxruntime as ort
        session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        input_name = session.get_inputs()[0].name
        backend = "ONNXRuntime-CPU"

    # ── 2. Run Inference ─────────────────────────────────────────────────────
    print(f"[3/4] Running inference using {backend}...")
    inp = cv2.resize(frame, (896, 512)).astype(np.float32)

    t0 = time.time()
    if backend.startswith("OpenVINO"):
        res = compiled([inp[np.newaxis, ...]])[out_layer][0]
    else:
        res = session.run(None, {input_name: inp[np.newaxis, ...]})[0][0]

    pred = np.argmax(res, axis=-1).astype(np.uint8)
    pred_orig = cv2.resize(pred, (fw, fh), interpolation=cv2.INTER_NEAREST)
    dt = (time.time() - t0) * 1000.0

    # Classes: 0=Background, 1=Road, 2=Curb, 3=Mark
    is_road = (pred_orig == 1)
    is_curb = (pred_orig == 2)
    is_mark = (pred_orig == 3)
    is_bg   = (pred_orig == 0)

    road_count = np.count_nonzero(is_road)
    mark_count = np.count_nonzero(is_mark)
    print(f"      Inference latency: {dt:.1f} ms ({1000.0/dt:.1f} FPS)")
    print(f"      Road pixels: {road_count:,} | Mark pixels: {mark_count:,}")

    # ── 3. Panel 2: Class Segmentation Map ───────────────────────────────────
    class_map = np.zeros_like(frame)
    class_map[is_bg]   = [40, 40, 40]       # Dark gray for background/off-road
    class_map[is_road] = [0, 180, 0]        # Green for drivable road surface
    class_map[is_curb] = [0, 0, 255]        # Red for curbs/borders
    class_map[is_mark] = [0, 255, 255]      # Yellow for lane stripes/markings

    # ── 4. Panel 3: Driving Corridor & Centerline Overlay ────────────────────
    vis = frame.copy()
    green_overlay = np.zeros_like(frame)
    green_overlay[is_road] = [0, 220, 0]
    vis = cv2.addWeighted(vis, 0.75, green_overlay, 0.35, 0)
    vis[is_mark] = [0, 255, 255]
    vis[is_curb] = [0, 0, 255]

    # Compute road centerline through sliding windows on the drivable mask
    roi_top = 0.35
    roi_y = int(fh * roi_top)
    xs, ys = [], []
    win_h = 20
    y = fh - 1
    while y > roi_y:
        y0 = max(roi_y, y - win_h)
        # Look for road corridor columns
        row_slice = is_road[y0:y, :]
        cols = np.where(np.any(row_slice, axis=0))[0]
        if len(cols) >= 10:
            center_x = int((cols[0] + cols[-1]) / 2)
            xs.append(center_x)
            ys.append((y0 + y) // 2)
        y -= win_h

    # Fit centerline curve if sufficient points
    if len(xs) >= 3:
        poly = np.polyfit(ys, xs, 2)
        eval_ys = np.linspace(roi_y, fh - 1, 30).astype(int)
        eval_xs = np.clip(np.polyval(poly, eval_ys), 0, fw - 1).astype(int)
        for i in range(len(eval_ys) - 1):
            pt1 = (eval_xs[i], eval_ys[i])
            pt2 = (eval_xs[i+1], eval_ys[i+1])
            cv2.line(vis, pt1, pt2, (255, 255, 0), 4) # Cyan centerline

        # Mark lookahead carrot target (e.g. at 60% depth)
        carrot_idx = int(len(eval_ys) * 0.5)
        carrot_pt = (eval_xs[carrot_idx], eval_ys[carrot_idx])
        cv2.circle(vis, carrot_pt, 12, (0, 0, 255), -1)
        cv2.circle(vis, carrot_pt, 16, (255, 255, 255), 3)
        cv2.putText(vis, "Carrot Goal", (carrot_pt[0] + 20, carrot_pt[1] + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # ── 5. Assemble 3-Panel Comparison Canvas ────────────────────────────────
    panel_w = 480
    panel_h = 360
    p1 = cv2.resize(frame, (panel_w, panel_h))
    p2 = cv2.resize(class_map, (panel_w, panel_h))
    p3 = cv2.resize(vis, (panel_w, panel_h))

    # Add Titles
    cv2.putText(p1, "1. Input Camera Frame", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(p2, "2. Neural Classes (Road / Mark / Curb)", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(p3, f"3. Driving Corridor ({dt:.0f}ms)", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    canvas = np.hstack([p1, p2, p3])

    if output_path is None:
        output_path = os.path.join(os.path.dirname(image_path), 'perception_test_report.jpg')

    cv2.imwrite(output_path, canvas)
    print(f"[4/4] Output saved to: {output_path}")
    return output_path

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Test Neural Perception on an Image")
    parser.add_argument('--image', type=str, required=True, help="Path to input image file")
    parser.add_argument('--output', type=str, default=None, help="Path to save output report")
    args = parser.parse_args()
    run_test(args.image, args.output)
