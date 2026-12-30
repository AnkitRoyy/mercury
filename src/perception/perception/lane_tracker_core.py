"""
lane_tracker_core.py
--------------------
Shared, ROS-independent neural road & curved-lane tracking core used by:
  - lane_bev_carrot_node.py
  - lane_costmap_node.py
  - lane_detection.py
  - test_carrot_window.py / test_perception.py
"""

from dataclasses import dataclass
import os
import time

import cv2
import numpy as np


SRC_OBSERVED = 0
SRC_EXTRAPOLATED = 1
SRC_COASTED = 2


@dataclass
class TrackerConfig:
    roi_top_frac: float = 0.35
    roi_bot_frac: float = 1.0
    # Confidence & low-light enhancement
    mark_conf_margin: float = 0.0
    low_light_thresh: float = 95.0
    clahe_clip_max: float = 3.5
    gamma_min: float = 0.62
    boost_white_marks: bool = False
    # Curve & lane fitting
    poly_degree: int = 2
    min_lane_pts: int = 6
    min_span_px: int = 24
    default_lane_width_frac: float = 0.42
    # Carrot & temporal smoothing
    lookahead_frac: float = 0.36
    curve_pullback: float = 0.10
    occlusion_margin_frac: float = 0.18
    ema_alpha: float = 0.35
    max_jump_px: float = 65.0
    max_coast_frames: int = 6
    coasting_enabled: bool = True


def resolve_model_path(explicit_path: str = None) -> str:
    """Resolve road_segmentation.onnx from explicit path, ROS package share, or source tree."""
    candidates = []
    if explicit_path:
        candidates.append(explicit_path)
    try:
        from ament_index_python.packages import get_package_share_directory
        candidates.append(os.path.join(get_package_share_directory('perception'), 'models', 'road_segmentation.onnx'))
    except Exception:
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.join(os.path.dirname(here), 'models', 'road_segmentation.onnx'))
    candidates.append(os.path.join(os.getcwd(), 'src', 'perception', 'models', 'road_segmentation.onnx'))
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return ''


def load_segmentation_engine(model_path: str):
    """Load road_segmentation.onnx using OpenVINO CPU (latency-tuned), falling back to ONNX Runtime."""
    try:
        import openvino as ov
        core = ov.Core()
        model = core.read_model(model_path)
        try:
            compiled = core.compile_model(
                model, 'CPU',
                {'PERFORMANCE_HINT': 'LATENCY', 'NUM_STREAMS': '1'}
            )
        except Exception:
            compiled = core.compile_model(model, 'CPU')
        return compiled, compiled.output(0), 'OpenVINO-CPU'
    except Exception as ov_err:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(model_path, sess_options=opts, providers=['CPUExecutionProvider'])
        in_name = sess.get_inputs()[0].name

        class _OrtCompiled:
            def __call__(self, inputs):
                return {0: sess.run(None, {in_name: inputs[0]})[0]}

        return _OrtCompiled(), 0, f'ONNXRuntime-CPU (ov fallback: {ov_err})'


def fit_robust_poly(ys, xs, deg: int, fw: int):
    """
    Fit x(y) with 2-pass MAD outlier rejection and anti-curl regularization.
    Returns padded [a, b, c] and effective degree.
    """
    ys_arr = np.asarray(ys, dtype=np.float64)
    xs_arr = np.asarray(xs, dtype=np.float64)
    if len(ys_arr) < 4:
        return None, 0

    y_min, y_max = float(np.min(ys_arr)), float(np.max(ys_arr))
    span = y_max - y_min
    if span < 12.0 or len(np.unique(ys_arr)) < 2:
        return None, 0

    y_mid = 0.5 * (y_min + y_max)
    has_both_halves = (np.count_nonzero(ys_arr <= y_mid) >= 3) and (np.count_nonzero(ys_arr > y_mid) >= 3)
    use_deg = deg if (deg >= 2 and len(np.unique(ys_arr)) >= 9 and span >= 55.0 and has_both_halves) else 1

    poly = np.polyfit(ys_arr, xs_arr, use_deg)
    for _ in range(2):
        res = np.abs(xs_arr - np.polyval(poly, ys_arr))
        thresh = max(12.0, 2.3 * float(np.median(res)))
        inliers = res <= thresh
        if np.count_nonzero(inliers) < max(4, use_deg + 2):
            break
        ys_in, xs_in = ys_arr[inliers], xs_arr[inliers]
        if len(np.unique(ys_in)) < 2:
            break
        y_min_i, y_max_i = float(np.min(ys_in)), float(np.max(ys_in))
        y_mid_i = 0.5 * (y_min_i + y_max_i)
        both_i = (np.count_nonzero(ys_in <= y_mid_i) >= 3) and (np.count_nonzero(ys_in > y_mid_i) >= 3)
        use_deg = deg if (deg >= 2 and len(np.unique(ys_in)) >= 9 and (y_max_i - y_min_i) >= 55.0 and both_i) else 1
        poly = np.polyfit(ys_in, xs_in, use_deg)

    if use_deg == 2:
        a, b, _ = poly
        s_top = abs(2.0 * a * y_min + b)
        s_bot = abs(2.0 * a * y_max + b)
        max_quad_bend = 0.35 * fw / max(1.0, span * span)
        if abs(a) > max_quad_bend or max(s_top, s_bot) > 2.2:
            poly_lin = np.polyfit(ys_arr, xs_arr, 1)
            poly = np.array([0.0, poly_lin[0], poly_lin[1]], dtype=np.float64)
            use_deg = 1
    else:
        poly = np.array([0.0, poly[0], poly[1]], dtype=np.float64)

    return poly, use_deg


def extract_candidate_polylines(is_mark: np.ndarray, y_top: int, y_bot: int, fw: int):
    """Scan bottom-up and link neural lane-marking segments across dash gaps using predicted slope."""
    tracks = []
    max_link_dx = max(16.0, 0.025 * fw)
    max_gap_dy = max(48, int(0.14 * max(1, y_bot - y_top)))
    min_seg_gap = max(5, int(0.008 * fw))

    for y in range(y_bot, y_top, -4):
        cols = np.where(is_mark[y, :])[0]
        if len(cols) == 0:
            continue

        splits = np.where(np.diff(cols) > min_seg_gap)[0] + 1
        segs = np.split(cols, splits)
        seg_centers = [
            float(np.median(s)) for s in segs if (s[-1] - s[0]) <= 0.12 * fw
        ]

        used_tracks = set()
        for cx in seg_centers:
            best_t = None
            best_dist = 1e9
            for ti, t in enumerate(tracks):
                if ti in used_tracks:
                    continue
                dy = t['y_last'] - y
                if dy <= 0 or dy > max_gap_dy:
                    continue
                x_pred = t['x_last'] + t['vx'] * dy
                dist = abs(cx - x_pred)
                tol = max_link_dx + 0.25 * dy
                if dist <= tol and dist < best_dist:
                    best_dist = dist
                    best_t = ti

            if best_t is not None:
                t = tracks[best_t]
                dy = max(1, t['y_last'] - y)
                inst_vx = np.clip((cx - t['x_last']) / dy, -2.0, 2.0)
                t['vx'] = 0.65 * t['vx'] + 0.35 * inst_vx
                t['x_last'] = cx
                t['y_last'] = y
                t['ys'].append(y)
                t['xs'].append(cx)
                used_tracks.add(best_t)
            else:
                tracks.append({'ys': [y], 'xs': [cx], 'x_last': cx, 'y_last': y, 'vx': 0.0})

    return [t for t in tracks if len(t['ys']) >= 8 and (max(t['ys']) - min(t['ys'])) >= 45]


def select_ego_lane(tracks, drivable_surface, y_top: int, y_bot: int,
                    fw: int, prev_l_poly, prev_r_poly, expected_width: float, deg: int):
    """Select the ego lane pair (or single marking + road edge) from candidate tracks."""
    mid_x = 0.5 * fw
    y_ref = 0.5 * (y_top + y_bot)

    fitted = []
    for t in tracks:
        poly, d = fit_robust_poly(t['ys'], t['xs'], deg, fw)
        if poly is None:
            continue
        fitted.append({
            'poly': poly,
            'deg': d,
            'ys': t['ys'],
            'xs': t['xs'],
            'x_bot': float(np.polyval(poly, y_bot)),
            'x_ref': float(np.polyval(poly, y_ref)),
            'span': float(max(t['ys']) - min(t['ys'])),
        })

    if len(fitted) >= 2:
        best_pair = None
        best_score = 1e12
        for i in range(len(fitted)):
            for j in range(i + 1, len(fitted)):
                a, b = fitted[i], fitted[j]
                l_tr, r_tr = (a, b) if a['x_ref'] < b['x_ref'] else (b, a)
                w_bot = r_tr['x_bot'] - l_tr['x_bot']
                w_ref = r_tr['x_ref'] - l_tr['x_ref']

                if w_bot < max(55.0, 0.16 * fw) or w_bot > 2.2 * fw or w_ref < max(35.0, 0.10 * fw):
                    continue
                if l_tr['x_ref'] >= mid_x + 0.15 * fw or r_tr['x_ref'] <= mid_x - 0.15 * fw:
                    continue

                lane_mid_ref = 0.5 * (l_tr['x_ref'] + r_tr['x_ref'])
                if abs(lane_mid_ref - mid_x) > 0.38 * fw:
                    continue

                # Prefer long, consistent neural lane markings centered around the ego path
                score = abs(lane_mid_ref - mid_x) * 1.1
                score -= 1.2 * (l_tr['span'] + r_tr['span'])
                if prev_l_poly is not None and prev_r_poly is not None:
                    pl_r = float(np.polyval(prev_l_poly, y_ref))
                    pr_r = float(np.polyval(prev_r_poly, y_ref))
                    score += 0.70 * (abs(l_tr['x_ref'] - pl_r) + abs(r_tr['x_ref'] - pr_r))

                if score < best_score:
                    best_score = score
                    best_pair = (l_tr, r_tr)

        if best_pair is not None:
            l_tr, r_tr = best_pair
            return l_tr['poly'], r_tr['poly'], "LANE_CENTERING", l_tr['ys'], r_tr['ys']

    return None, None, "NO_ROAD", [], []


def _couple_poly_curvature(poly_src, poly_dst, y_mid: float):
    """Transfer quadratic curvature from poly_src to linear poly_dst while preserving midpoint & slope."""
    a = float(poly_src[0])
    x_mid = float(np.polyval(poly_dst, y_mid))
    s_mid = float(poly_dst[1])
    b_new = s_mid - 2.0 * a * y_mid
    c_new = x_mid - a * y_mid * y_mid - b_new * y_mid
    return np.array([a, b_new, c_new], dtype=np.float64)


def _extract_ego_road_roi(drivable_roi: np.ndarray) -> np.ndarray:
    """Keep the main neural drivable connected component anchored near bottom-center."""
    rh, rw = drivable_roi.shape[:2]
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(drivable_roi, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(drivable_roi)

    min_area = max(150, int(0.010 * rw * rh))
    cx_ref = 0.5 * rw
    best_lbl = 0
    best_score = -1e12

    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        top = int(stats[lbl, cv2.CC_STAT_TOP])
        height = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        bottom = top + height
        cx = float(centroids[lbl][0])
        score = float(area) + 4.0 * bottom - 2.0 * abs(cx - cx_ref)
        if score > best_score:
            best_score = score
            best_lbl = lbl

    if best_lbl == 0:
        return np.zeros_like(drivable_roi)
    out = np.zeros_like(drivable_roi)
    out[labels == best_lbl] = 255
    return out


def _extract_marking_tracks(is_mark_roi: np.ndarray, fw: int, roi_h: int):
    """Link neural lane-marking segments bottom-up without polynomial fitting."""
    tracks = []
    max_link_dx = max(18.0, 0.03 * fw)
    max_gap_dy = max(28, int(0.14 * roi_h))
    min_seg_gap = max(5, int(0.008 * fw))

    for y_rel in range(roi_h - 1, -1, -2):
        cols = np.where(is_mark_roi[y_rel, :])[0]
        if len(cols) == 0:
            continue

        splits = np.where(np.diff(cols) > min_seg_gap)[0] + 1
        segs = np.split(cols, splits)
        valid_segs = [
            (float(s[0]), float(s[-1]), float(np.median(s)))
            for s in segs
            if (s[-1] - s[0]) <= 0.14 * fw
        ]

        used_tracks = set()
        for x_min, x_max, cx in valid_segs:
            best_t = None
            best_dist = 1e9
            for ti, tr in enumerate(tracks):
                if ti in used_tracks:
                    continue
                dy = tr['y_last'] - y_rel
                if dy <= 0 or dy > max_gap_dy:
                    continue
                x_pred = tr['x_last'] + tr['vx'] * dy
                dist = abs(cx - x_pred)
                tol = max_link_dx + 0.30 * dy
                if dist <= tol and dist < best_dist:
                    best_dist = dist
                    best_t = ti

            if best_t is not None:
                tr = tracks[best_t]
                dy = max(1, tr['y_last'] - y_rel)
                inst_vx = float(np.clip((cx - tr['x_last']) / dy, -2.5, 2.5))
                tr['vx'] = 0.60 * tr['vx'] + 0.40 * inst_vx
                tr['x_last'] = cx
                tr['y_last'] = y_rel
                tr['ys'].append(y_rel)
                tr['x_mins'].append(x_min)
                tr['x_maxs'].append(x_max)
                tr['x_mids'].append(cx)
                used_tracks.add(best_t)
            else:
                tracks.append({
                    'ys': [y_rel],
                    'x_mins': [x_min],
                    'x_maxs': [x_max],
                    'x_mids': [cx],
                    'x_last': cx,
                    'y_last': y_rel,
                    'vx': 0.0,
                })

    min_span = max(25, int(0.08 * roi_h))
    out = []
    for tr in tracks:
        if len(tr['ys']) >= 6 and (tr['ys'][0] - tr['ys'][-1]) >= min_span:
            ys = np.array(tr['ys'][::-1], dtype=np.float64)
            x_mins = np.array(tr['x_mins'][::-1], dtype=np.float64)
            x_maxs = np.array(tr['x_maxs'][::-1], dtype=np.float64)
            x_mids = np.array(tr['x_mids'][::-1], dtype=np.float64)
            out.append({
                'ys': ys,
                'x_mins': x_mins,
                'x_maxs': x_maxs,
                'x_mids': x_mids,
                'y_top': int(ys[0]),
                'y_bot': int(ys[-1]),
                'span': float(ys[-1] - ys[0]),
                'x_bot': float(x_mids[-1]),
                'x_mid': float(np.median(x_mids)),
            })
    return out


def _select_lane_pair(tracks, fw: int, prev_l_mid=None, prev_r_mid=None):
    """Select the ego left/right neural lane-marking pair bracketing the center."""
    if len(tracks) < 2:
        return None, None

    mid_x = 0.5 * fw
    best_pair = None
    best_score = 1e12

    for i in range(len(tracks)):
        for j in range(i + 1, len(tracks)):
            a, b = tracks[i], tracks[j]
            l_tr, r_tr = (a, b) if a['x_mid'] < b['x_mid'] else (b, a)

            y_ov_top = max(l_tr['y_top'], r_tr['y_top'])
            y_ov_bot = min(l_tr['y_bot'], r_tr['y_bot'])
            if (y_ov_bot - y_ov_top) < 10:
                continue

            l_ov = l_tr['x_maxs'][(l_tr['ys'] >= y_ov_top) & (l_tr['ys'] <= y_ov_bot)]
            r_ov = r_tr['x_mins'][(r_tr['ys'] >= y_ov_top) & (r_tr['ys'] <= y_ov_bot)]
            if len(l_ov) == 0 or len(r_ov) == 0:
                continue

            w_bot = float(r_tr['x_bot'] - l_tr['x_bot'])
            w_med = float(np.median(r_ov) - np.median(l_ov))
            if w_bot < max(45.0, 0.14 * fw) or w_med < max(30.0, 0.08 * fw) or w_bot > 1.2 * fw:
                continue

            l_ref = float(np.median(l_ov))
            r_ref = float(np.median(r_ov))
            if l_ref >= mid_x + 0.18 * fw or r_ref <= mid_x - 0.18 * fw:
                continue

            lane_mid = 0.5 * (l_ref + r_ref)
            if abs(lane_mid - mid_x) > 0.36 * fw:
                continue

            score = abs(lane_mid - mid_x) * 1.1 - 1.3 * (l_tr['span'] + r_tr['span'])
            if prev_l_mid is not None and prev_r_mid is not None:
                score += 0.6 * (abs(l_tr['x_mid'] - prev_l_mid) + abs(r_tr['x_mid'] - prev_r_mid))

            if score < best_score:
                best_score = score
                best_pair = (l_tr, r_tr)

    return best_pair if best_pair is not None else (None, None)


def _smooth_1d(vals: np.ndarray, k: int = 5) -> np.ndarray:
    if len(vals) < k:
        return vals
    pad = k // 2
    padded = np.pad(vals, (pad, pad), mode='edge')
    kernel = np.ones(k, dtype=np.float64) / float(k)
    return np.convolve(padded, kernel, mode='valid')


def render_neural_overlay(frame: np.ndarray, pred: np.ndarray = None, alpha: float = 0.45) -> np.ndarray:
    """Blend neural segmentation classes (1=road, 2=curb, 3=lane mark) onto frame."""
    vis = frame.copy()
    if pred is None:
        return vis

    fh, fw = frame.shape[:2]
    if pred.shape[:2] != (fh, fw):
        pred = cv2.resize(pred, (fw, fh), interpolation=cv2.INTER_NEAREST)

    mask = pred > 0
    if not np.any(mask):
        return vis

    color_map = np.zeros_like(frame)
    color_map[pred == 1] = (0, 200, 0)    # Road surface (green)
    color_map[pred == 2] = (0, 0, 255)    # Curb / boundary (red)
    color_map[pred == 3] = (255, 255, 0)  # Lane marking (cyan)

    blended = cv2.addWeighted(frame, 1.0 - alpha, color_map, alpha, 0)
    vis[mask] = blended[mask]
    return vis


class NeuralLaneTracker:
    """Stateful neural segmentation tracker constrained strictly between left and right lane markings."""

    def __init__(self, compiled=None, out_layer=None, cfg: TrackerConfig = None, is_video: bool = True):
        self.compiled = compiled
        self.out_layer = out_layer
        self.cfg = cfg or TrackerConfig()
        self.is_video = is_video
        self.prev_carrot = None
        self.prev_l_mid = None
        self.prev_r_mid = None
        self._prev_valid_state = None
        self.coast_count = 0

    def process_frame(self, frame: np.ndarray, pred_classes: np.ndarray = None,
                      road_mask_only: np.ndarray = None) -> dict:
        if frame is None or frame.size == 0:
            raise ValueError("Empty frame passed to NeuralLaneTracker.process_frame")

        fh, fw = frame.shape[:2]
        roi_y = max(0, min(fh - 21, int(fh * self.cfg.roi_top_frac)))
        roi_bot = min(fh - 1, max(roi_y + 20, int(fh * self.cfg.roi_bot_frac)))
        roi_h = max(1, roi_bot - roi_y + 1)
        mid_x = fw // 2

        enhanced = frame
        mean_bright = float(np.mean(frame))

        t0 = time.time()
        mark_prob = None
        if pred_classes is not None:
            pred_orig = pred_classes
            if pred_orig.shape[:2] != (fh, fw):
                pred_orig = cv2.resize(pred_orig, (fw, fh), interpolation=cv2.INTER_NEAREST)
            is_road = (pred_orig == 1)
            is_mark = (pred_orig == 3)
        elif self.compiled is not None:
            inp = cv2.resize(enhanced, (896, 512)).astype(np.float32)
            res = self.compiled([inp[np.newaxis, ...]])[self.out_layer][0]
            mark_prob = cv2.resize(res[:, :, 3].astype(np.float32), (fw, fh), interpolation=cv2.INTER_LINEAR)
            pred = np.argmax(res, axis=-1).astype(np.uint8)
            if self.cfg.mark_conf_margin > 0.0:
                low_conf_mark = (pred == 3) & ((res[:, :, 3] - res[:, :, 0]) < self.cfg.mark_conf_margin)
                pred[low_conf_mark] = 1
            pred_orig = cv2.resize(pred, (fw, fh), interpolation=cv2.INTER_NEAREST)
            is_road = (pred_orig == 1)
            is_mark = (pred_orig == 3)
        elif road_mask_only is not None:
            rm = road_mask_only
            if rm.shape[:2] != (fh, fw):
                rm = cv2.resize(rm, (fw, fh), interpolation=cv2.INTER_NEAREST)
            pred_orig = ((rm > 128).astype(np.uint8))
            is_road = rm > 128
            is_mark = rm > 200
        else:
            pred_orig = np.zeros((fh, fw), dtype=np.uint8)
            is_road = np.zeros((fh, fw), dtype=bool)
            is_mark = np.zeros((fh, fw), dtype=bool)
        dt_ms = (time.time() - t0) * 1000.0

        drivable_surface = (is_road | is_mark).astype(np.uint8) * 255
        total_road_px = int(np.count_nonzero(drivable_surface[roi_y:roi_bot + 1, :]))
        roi_luma_std = float(np.std(frame[roi_y:roi_bot + 1, :]))
        has_basic_vis = (
            mean_bright >= 6.0
            and roi_luma_std >= 4.0
            and total_road_px >= int(0.010 * fw * roi_h)
        )

        ego_road_roi = _extract_ego_road_roi(drivable_surface[roi_y:roi_bot + 1, :]) if has_basic_vis else np.zeros((roi_h, fw), dtype=np.uint8)
        lane_corridor_mask = np.zeros((fh, fw), dtype=np.uint8)

        left_profile = np.zeros(roi_h, dtype=np.float32)
        right_profile = np.zeros(roi_h, dtype=np.float32)
        mid_profile = np.zeros(roi_h, dtype=np.float32)
        valid_rows = np.zeros(roi_h, dtype=bool)
        left_source = np.full(roi_h, SRC_EXTRAPOLATED, dtype=np.uint8)
        right_source = np.full(roi_h, SRC_EXTRAPOLATED, dtype=np.uint8)

        l_tr, r_tr = None, None
        if has_basic_vis and np.any(ego_road_roi):
            road_dil = cv2.dilate(ego_road_roi, np.ones((5, 11), np.uint8)) > 0
            is_mark_roi = is_mark[roi_y:roi_bot + 1, :] & road_dil
            tracks = _extract_marking_tracks(is_mark_roi, fw, roi_h)
            l_tr, r_tr = _select_lane_pair(tracks, fw, self.prev_l_mid, self.prev_r_mid)

        if l_tr is not None and r_tr is not None:
            self.prev_l_mid = float(l_tr['x_mid'])
            self.prev_r_mid = float(r_tr['x_mid'])
            self.coast_count = 0

            # Strictly follow the overlapping span of both neural lane markings (no upward polynomial shoot-off).
            y_start = max(l_tr['y_top'], r_tr['y_top'])
            y_end = min(l_tr['y_bot'], r_tr['y_bot'])

            l_xs_s = _smooth_1d(l_tr['x_maxs'], 5)
            r_xs_s = _smooth_1d(r_tr['x_mins'], 5)

            if y_end > y_start + 8:
                ys_ov = np.arange(y_start, y_end + 1, dtype=np.float64)
                lx_ov = np.interp(ys_ov, l_tr['ys'], l_xs_s)
                rx_ov = np.interp(ys_ov, r_tr['ys'], r_xs_s)
                w_bot_ref = float(np.median(rx_ov[-min(8, len(rx_ov)):] - lx_ov[-min(8, len(lx_ov)):]))

                for idx_r, y_rel in enumerate(range(y_start, y_end + 1)):
                    lx_v = float(np.clip(lx_ov[idx_r], 0, fw - 1))
                    rx_v = float(np.clip(rx_ov[idx_r], 0, fw - 1))
                    if rx_v - lx_v >= 18.0:
                        left_profile[y_rel] = lx_v
                        right_profile[y_rel] = rx_v
                        mid_profile[y_rel] = 0.5 * (lx_v + rx_v)
                        valid_rows[y_rel] = True
                        left_source[y_rel] = SRC_OBSERVED
                        right_source[y_rel] = SRC_OBSERVED

                # Continue downward below y_end only when markings reach/exit the side edges or one side continues.
                l_exited_left = l_tr['x_bot'] <= 32.0
                r_exited_right = r_tr['x_bot'] >= (fw - 33.0)
                for y_rel in range(y_end + 1, roi_h):
                    if y_rel <= l_tr['y_bot']:
                        lx_v = float(np.interp(y_rel, l_tr['ys'], l_xs_s))
                        l_src = SRC_OBSERVED
                    elif l_exited_left:
                        lx_v = 0.0
                        l_src = SRC_EXTRAPOLATED
                    elif y_rel <= r_tr['y_bot'] and w_bot_ref >= 24.0:
                        lx_v = float(np.interp(y_rel, r_tr['ys'], r_xs_s)) - w_bot_ref
                        l_src = SRC_EXTRAPOLATED
                    else:
                        break

                    if y_rel <= r_tr['y_bot']:
                        rx_v = float(np.interp(y_rel, r_tr['ys'], r_xs_s))
                        r_src = SRC_OBSERVED
                    elif r_exited_right:
                        rx_v = float(fw - 1)
                        r_src = SRC_EXTRAPOLATED
                    elif y_rel <= l_tr['y_bot'] and w_bot_ref >= 24.0:
                        rx_v = float(np.interp(y_rel, l_tr['ys'], l_xs_s)) + w_bot_ref
                        r_src = SRC_EXTRAPOLATED
                    else:
                        break

                    lx_v = float(np.clip(lx_v, 0, fw - 1))
                    rx_v = float(np.clip(rx_v, 0, fw - 1))
                    if rx_v - lx_v >= 18.0:
                        left_profile[y_rel] = lx_v
                        right_profile[y_rel] = rx_v
                        mid_profile[y_rel] = 0.5 * (lx_v + rx_v)
                        valid_rows[y_rel] = True
                        left_source[y_rel] = l_src
                        right_source[y_rel] = r_src

            if np.any(valid_rows):
                v_idx = np.where(valid_rows)[0]
                if len(v_idx) >= 9:
                    sm_mid = _smooth_1d(mid_profile[v_idx].astype(np.float64), 9)
                    mid_profile[v_idx] = np.clip(
                        sm_mid, left_profile[v_idx] + 4.0, right_profile[v_idx] - 4.0
                    ).astype(np.float32)

                for y_rel in v_idx:
                    x0 = max(0, int(round(left_profile[y_rel])))
                    x1 = min(fw - 1, int(round(right_profile[y_rel])))
                    if x1 > x0:
                        lane_corridor_mask[roi_y + y_rel, x0:x1 + 1] = 255
                lane_corridor_mask[roi_y:roi_bot + 1, :] = cv2.bitwise_and(
                    lane_corridor_mask[roi_y:roi_bot + 1, :], ego_road_roi
                )
                self._prev_valid_state = (
                    left_profile.copy(),
                    right_profile.copy(),
                    mid_profile.copy(),
                    valid_rows.copy(),
                    lane_corridor_mask.copy(),
                )
        elif (
            self.cfg.coasting_enabled
            and self.is_video
            and self._prev_valid_state is not None
            and self.coast_count < min(3, self.cfg.max_coast_frames)
            and self._prev_valid_state[0].shape[0] == roi_h
            and self._prev_valid_state[4].shape == (fh, fw)
        ):
            left_profile, right_profile, mid_profile, valid_rows, lane_corridor_mask = [
                arr.copy() for arr in self._prev_valid_state
            ]
            left_source.fill(SRC_COASTED)
            right_source.fill(SRC_COASTED)
            self.coast_count += 1
        else:
            self.prev_l_mid = None
            self.prev_r_mid = None
            self._prev_valid_state = None

        valid_rel_idx = np.where(valid_rows)[0]
        pts_l, pts_r, pts_mid = [], [], []
        eval_ys = np.array([], dtype=np.float64)
        xl = np.array([], dtype=np.float64)
        xr = np.array([], dtype=np.float64)
        mid_xs = np.array([], dtype=np.float64)
        cx, cy, curvature_norm = None, None, 0.0
        y_road_top, y_road_bot = roi_y, roi_bot

        if len(valid_rel_idx) >= 6:
            y_road_top = int(roi_y + valid_rel_idx[0])
            y_road_bot = int(roi_y + valid_rel_idx[-1])
            mode = "LANE_CENTERING"

            sampled = valid_rel_idx[::4]
            if sampled[-1] != valid_rel_idx[-1]:
                sampled = np.append(sampled, valid_rel_idx[-1])

            eval_ys = (roi_y + sampled).astype(np.float64)
            xl = left_profile[sampled].astype(np.float64)
            xr = right_profile[sampled].astype(np.float64)
            mid_xs = mid_profile[sampled].astype(np.float64)

            pts_l = [(int(round(x)), int(round(y))) for x, y in zip(xl, eval_ys)]
            pts_r = [(int(round(x)), int(round(y))) for x, y in zip(xr, eval_ys)]
            pts_mid = [(int(round(x)), int(round(y))) for x, y in zip(mid_xs, eval_ys)]

            bend_px = abs(float(mid_xs[0] - mid_xs[-1]))
            curvature_norm = float(np.clip(bend_px / max(1.0, 0.22 * fw), 0.0, 1.0))

            target_h_px = (self.cfg.lookahead_frac - curvature_norm * self.cfg.curve_pullback) * fh
            eval_span = max(1.0, float(eval_ys[-1] - eval_ys[0]))
            target_y = float(np.clip(
                y_road_bot - max(24.0, target_h_px),
                eval_ys[0] + self.cfg.occlusion_margin_frac * eval_span,
                eval_ys[-1] - 0.12 * eval_span,
            ))
            c_idx = int(np.argmin(np.abs(eval_ys - target_y)))
            raw_cx, raw_cy = float(mid_xs[c_idx]), float(eval_ys[c_idx])

            if self.is_video and self.prev_carrot is not None:
                dx = float(np.clip(raw_cx - self.prev_carrot[0], -self.cfg.max_jump_px, self.cfg.max_jump_px))
                dy = float(np.clip(raw_cy - self.prev_carrot[1], -self.cfg.max_jump_px, self.cfg.max_jump_px))
                sm_cx = self.prev_carrot[0] + self.cfg.ema_alpha * dx
                sm_cy = self.prev_carrot[1] + self.cfg.ema_alpha * dy
            else:
                sm_cx, sm_cy = raw_cx, raw_cy

            self.prev_carrot = (sm_cx, sm_cy)
            cx, cy = int(round(sm_cx)), int(round(sm_cy))
        else:
            mode = "NO_ROAD"
            self.prev_carrot = None

        return {
            'mode': mode,
            'latency_ms': dt_ms,
            'luma': mean_bright,
            'boost': 0.0,
            'curvature': curvature_norm,
            'error_px': (mid_x - cx) if cx is not None else 0,
            'carrot_px': (cx, cy) if cx is not None else None,
            'both_visible': bool(mode == "LANE_CENTERING"),
            'poly_l': None,
            'poly_r': None,
            'left_profile': left_profile,
            'right_profile': right_profile,
            'mid_profile': mid_profile,
            'valid_rows': valid_rows,
            'left_source': left_source,
            'right_source': right_source,
            'mark_prob': mark_prob,
            'eval_ys': eval_ys,
            'xl': xl,
            'xr': xr,
            'mid_xs': mid_xs,
            'pts_l': pts_l,
            'pts_r': pts_r,
            'pts_mid': pts_mid,
            'corridor_mask': lane_corridor_mask,
            'drivable_surface': drivable_surface,
            'pred': pred_orig,
            'is_mark': is_mark,
            'enhanced': enhanced,
            'roi_y': roi_y,
            'roi_bot': roi_bot,
            'y_eval_top': int(eval_ys[0]) if len(eval_ys) > 0 else y_road_top,
            'y_eval_bot': int(eval_ys[-1]) if len(eval_ys) > 0 else y_road_bot,
        }


def compute_pinhole_intrinsics(img_w: int, img_h: int, hfov: float):
    """Return (fx, fy, cx, cy) for the given image dimensions and horizontal FOV."""
    fx = (img_w / 2.0) / float(np.tan(hfov / 2.0))
    return fx, fx, img_w / 2.0, img_h / 2.0


def build_roi_profiles(poly_l, poly_r, roi_y: int, roi_h: int, fw: int, y_eval_bot: int, y_eval_top: int = 0):
    """Sample left/right/mid x-profiles across [roi_y, roi_y + roi_h) from fitted polynomials."""
    left_profile = np.zeros(roi_h, dtype=np.float32)
    right_profile = np.zeros(roi_h, dtype=np.float32)
    mid_profile = np.zeros(roi_h, dtype=np.float32)
    nom_half_w = fw * 0.25
    img_cx = fw * 0.5
    y_start = max(roi_y, int(y_eval_top))

    for y in range(roi_h):
        full_y = roi_y + y
        if poly_l is not None and poly_r is not None and full_y <= y_eval_bot:
            eval_y = max(full_y, y_start)
            lx_raw = float(np.polyval(poly_l, eval_y))
            rx_raw = float(np.polyval(poly_r, eval_y))
            lx = float(np.clip(lx_raw, 0, fw - 1))
            rx = float(np.clip(rx_raw, 0, fw - 1))
            if rx <= lx + 20.0:
                mid = 0.5 * (lx + rx)
                lx = max(0.0, mid - nom_half_w)
                rx = min(float(fw - 1), mid + nom_half_w)
            lx_m = float(np.clip(lx_raw, -0.08 * fw, fw - 1))
            rx_m = float(np.clip(rx_raw, 0.0, 1.08 * fw))
            mid = float(np.clip(0.5 * (lx_m + rx_m), 0, fw - 1))
        elif y > 0:
            lx = float(left_profile[y - 1])
            rx = float(right_profile[y - 1])
            mid = float(mid_profile[y - 1])
        else:
            lx = img_cx - nom_half_w
            rx = img_cx + nom_half_w
            mid = img_cx

        left_profile[y] = lx
        right_profile[y] = rx
        mid_profile[y] = mid

    return left_profile, right_profile, mid_profile


def open_video_writer(path: str, fps: float, size: tuple):
    """Open a playable MP4 VideoWriter (prefers H.264 'avc1', falls back to 'mp4v')."""
    out_dir = os.path.dirname(os.path.abspath(path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    w, h = size[0] & ~1, size[1] & ~1
    for codec in ('avc1', 'mp4v'):
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), fps, (w, h))
        if writer.isOpened():
            return writer, codec, (w, h)
        writer.release()
    raise RuntimeError(f"Could not open VideoWriter for '{path}'")
