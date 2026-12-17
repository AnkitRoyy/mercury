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


def enhance_low_light(frame_bgr: np.ndarray, cfg: TrackerConfig):
    """Adaptively enhance dark / shadowed frames without washing out bright daylight."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    mean_l = float(np.mean(l_chan))

    if mean_l >= cfg.low_light_thresh:
        return frame_bgr, mean_l, 0.0

    strength = float(np.clip(
        (cfg.low_light_thresh - mean_l) / max(1.0, cfg.low_light_thresh - 20.0), 0.0, 1.0
    ))
    clip = 1.0 + strength * (cfg.clahe_clip_max - 1.0)
    l_eq = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l_chan)

    gamma = 1.0 - strength * (1.0 - cfg.gamma_min)
    if gamma < 0.98:
        lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
        l_eq = cv2.LUT(l_eq, lut)

    return cv2.cvtColor(cv2.merge((l_eq, a_chan, b_chan)), cv2.COLOR_LAB2BGR), mean_l, strength


def boost_markings(enhanced_bgr: np.ndarray, is_road: np.ndarray, is_mark: np.ndarray,
                   roi_y: int, roi_bot: int, enhance_str: float) -> np.ndarray:
    """
    Reinforce faint dashed/white/yellow markings in shadows or night headlights.
    In low light, the neural road mask shrinks to the brightest headlight patch,
    so narrow lane-stripe candidates are allowed inside the road trapezoid.
    """
    fh, fw = enhanced_bgr.shape[:2]
    hsv = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2GRAY)

    k_w = max(9, int(fw * 0.015) | 1)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((3, k_w), np.uint8))
    thin_stripe = tophat >= (24 if enhance_str > 0.25 else 34)

    is_white_or_yellow = (hsv[:, :, 2] >= (120 if enhance_str > 0.25 else 155)) & (
        (hsv[:, :, 1] <= 80) | ((hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] >= 40))
    )

    road_band = np.zeros((fh, fw), dtype=np.uint8)
    road_band[roi_y:roi_bot, :] = 1
    if enhance_str > 0.25:
        trap = np.array([
            [int(fw * 0.15), roi_y],
            [int(fw * 0.85), roi_y],
            [fw - 1, roi_bot],
            [0, roi_bot],
        ], dtype=np.int32)
        trap_mask = np.zeros((fh, fw), dtype=np.uint8)
        cv2.fillPoly(trap_mask, [trap], 1)
        allowed = (trap_mask > 0) & (road_band > 0)
        cand = (thin_stripe & is_white_or_yellow & allowed).astype(np.uint8)
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        return is_mark | (cand > 0)

    road_dil = cv2.dilate((is_road | is_mark).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    cand = thin_stripe & is_white_or_yellow & road_dil & (road_band > 0)
    return is_mark | cand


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

    return [t for t in tracks if len(t['ys']) >= 4 and (max(t['ys']) - min(t['ys'])) >= 16]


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

                if w_bot < max(55.0, 0.16 * fw) or w_bot > 1.35 * fw or w_ref < max(35.0, 0.10 * fw):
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

    if len(fitted) >= 1:
        best_tr = max(fitted, key=lambda tr: tr['span'] - 0.5 * abs(tr['x_ref'] - mid_x))
        m_ys, m_xs = best_tr['ys'], best_tr['xs']

        l_widths, r_widths, road_l_xs, road_r_xs, road_l_ys, road_r_ys = [], [], [], [], [], []
        for y, mx in zip(m_ys, m_xs):
            cols_r = np.where(drivable_surface[y, :])[0]
            if len(cols_r) >= 20:
                rl, rr = float(cols_r[0]), float(cols_r[-1])
                if rl > 6.0 and (mx - rl) >= 40.0:
                    l_widths.append(mx - rl)
                    road_l_ys.append(y)
                    road_l_xs.append(rl)
                if rr < (fw - 7.0) and (rr - mx) >= 40.0:
                    r_widths.append(rr - mx)
                    road_r_ys.append(y)
                    road_r_xs.append(rr)

        med_lw = float(np.median(l_widths)) if len(l_widths) >= 5 else 0.0
        med_rw = float(np.median(r_widths)) if len(r_widths) >= 5 else 0.0

        if med_lw >= med_rw and med_lw >= max(50.0, 0.16 * fw):
            poly_l, _ = fit_robust_poly(road_l_ys, road_l_xs, deg, fw)
            if poly_l is not None:
                return poly_l, best_tr['poly'], "LANE_CENTERING", road_l_ys, m_ys
        elif med_rw >= max(50.0, 0.16 * fw):
            poly_r, _ = fit_robust_poly(road_r_ys, road_r_xs, deg, fw)
            if poly_r is not None:
                return best_tr['poly'], poly_r, "LANE_CENTERING", m_ys, road_r_ys

    return None, None, "NO_ROAD", [], []


def _couple_poly_curvature(poly_src, poly_dst, y_mid: float):
    """Transfer quadratic curvature from poly_src to linear poly_dst while preserving midpoint & slope."""
    a = float(poly_src[0])
    x_mid = float(np.polyval(poly_dst, y_mid))
    s_mid = float(poly_dst[1])
    b_new = s_mid - 2.0 * a * y_mid
    c_new = x_mid - a * y_mid * y_mid - b_new * y_mid
    return np.array([a, b_new, c_new], dtype=np.float64)


class NeuralLaneTracker:
    """Stateful neural segmentation + curved-lane + carrot tracker for images, videos, and ROS nodes."""

    def __init__(self, compiled=None, out_layer=None, cfg: TrackerConfig = None, is_video: bool = True):
        self.compiled = compiled
        self.out_layer = out_layer
        self.cfg = cfg or TrackerConfig()
        self.is_video = is_video
        self.prev_l_poly = None
        self.prev_r_poly = None
        self.prev_carrot = None
        self.lane_width_px = None
        self.coast_count = 0

    def process_frame(self, frame: np.ndarray, pred_classes: np.ndarray = None,
                      road_mask_only: np.ndarray = None) -> dict:
        if frame is None or frame.size == 0:
            raise ValueError("Empty frame passed to NeuralLaneTracker.process_frame")

        fh, fw = frame.shape[:2]
        if self.lane_width_px is None:
            self.lane_width_px = fw * self.cfg.default_lane_width_frac

        roi_y = max(0, min(fh - 21, int(fh * self.cfg.roi_top_frac)))
        roi_bot = min(fh - 1, max(roi_y + 20, int(fh * self.cfg.roi_bot_frac)))
        mid_x = fw // 2

        # Pure neural pipeline: pass original frame directly without OpenCV CLAHE/HSV heuristics
        enhanced = frame
        mean_bright = float(np.mean(frame))
        enhance_str = 0.0

        t0 = time.time()
        if pred_classes is not None:
            pred_orig = pred_classes
            if pred_orig.shape[:2] != (fh, fw):
                pred_orig = cv2.resize(pred_orig, (fw, fh), interpolation=cv2.INTER_NEAREST)
            is_road = (pred_orig == 1)
            is_mark = (pred_orig == 3)
        elif self.compiled is not None:
            inp = cv2.resize(enhanced, (896, 512)).astype(np.float32)
            res = self.compiled([inp[np.newaxis, ...]])[self.out_layer][0]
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
            and total_road_px >= int(0.010 * fw * (roi_bot + 1 - roi_y))
        )

        road_rows = np.where(np.sum(drivable_surface[roi_y:roi_bot + 1, :], axis=1) >= max(20, int(0.05 * fw)))[0]
        if len(road_rows) > 0:
            y_road_top = int(roi_y + road_rows[0])
            y_road_bot = int(roi_y + road_rows[-1])
        else:
            y_road_top, y_road_bot = roi_y, roi_bot

        poly_l, poly_r = None, None
        mode = "NO_ROAD"
        l_ys, r_ys = [], []

        if has_basic_vis:
            mark_y_top = roi_y if enhance_str > 0.25 else y_road_top
            tracks = extract_candidate_polylines(is_mark, mark_y_top, roi_bot, fw)
            poly_l, poly_r, mode, l_ys, r_ys = select_ego_lane(
                tracks, drivable_surface, mark_y_top, y_road_bot,
                fw, self.prev_l_poly, self.prev_r_poly, self.lane_width_px, self.cfg.poly_degree
            )

            if poly_l is not None and poly_r is not None and len(l_ys) > 0 and len(r_ys) > 0:
                w_bot = float(np.polyval(poly_r, y_road_bot) - np.polyval(poly_l, y_road_bot))
                if 0.20 * fw <= w_bot <= 0.90 * fw:
                    self.lane_width_px = 0.85 * self.lane_width_px + 0.15 * w_bot

            if poly_l is None or poly_r is None:
                road_ys, road_l, road_r = [], [], []
                for y in range(y_road_bot, y_road_top, -4):
                    cols_r = np.where(drivable_surface[y, :])[0]
                    if len(cols_r) >= 25:
                        # Take largest contiguous road span on this row so isolated off-road glare blobs don't pull edges
                        splits = np.where(np.diff(cols_r) > 20)[0] + 1
                        spans = np.split(cols_r, splits)
                        main_span = max(spans, key=lambda s: int(s[-1] - s[0]))
                        if (main_span[-1] - main_span[0]) >= 35:
                            road_ys.append(y)
                            road_l.append(float(main_span[0]))
                            road_r.append(float(main_span[-1]))
                if len(road_ys) >= self.cfg.min_lane_pts and (max(road_ys) - min(road_ys)) >= self.cfg.min_span_px:
                    poly_l, _ = fit_robust_poly(road_ys, road_l, self.cfg.poly_degree, fw)
                    poly_r, _ = fit_robust_poly(road_ys, road_r, self.cfg.poly_degree, fw)
                    if poly_l is not None and poly_r is not None:
                        mode = "ROAD_CENTERING"

        if poly_l is not None and poly_r is not None:
            if self.is_video and self.prev_l_poly is not None:
                a = self.cfg.ema_alpha
                poly_l = a * poly_l + (1.0 - a) * self.prev_l_poly
                poly_r = a * poly_r + (1.0 - a) * self.prev_r_poly
            self.prev_l_poly, self.prev_r_poly = poly_l, poly_r
            self.coast_count = 0
        elif self.is_video and self.prev_l_poly is not None and self.coast_count < self.cfg.max_coast_frames:
            poly_l, poly_r = self.prev_l_poly, self.prev_r_poly
            self.coast_count += 1
            mode = "LANE_CENTERING"
        else:
            self.prev_l_poly = None
            self.prev_r_poly = None
            self.prev_carrot = None

        if poly_l is not None and poly_r is not None and self.cfg.poly_degree >= 2:
            a_l, a_r = float(poly_l[0]), float(poly_r[0])
            n_l, n_r = len(l_ys), len(r_ys)
            y_mid_e = 0.5 * (y_road_top + y_road_bot)
            if abs(a_l) > 1e-7 and abs(a_r) <= 1e-7 and n_l >= n_r:
                poly_r = _couple_poly_curvature(poly_l, poly_r, y_mid_e)
            elif abs(a_r) > 1e-7 and abs(a_l) <= 1e-7 and n_r >= n_l:
                poly_l = _couple_poly_curvature(poly_r, poly_l, y_mid_e)

        y_eval_top = y_road_top
        obs_ys = l_ys + r_ys
        if mode == "LANE_CENTERING" and len(obs_ys) >= 4:
            y_eval_top = max(roi_y if enhance_str > 0.25 else y_road_top, min(obs_ys) - 12)
        y_eval_bot = max(y_eval_top + 20, y_road_bot)
        eval_ys_all = np.linspace(y_eval_top, y_eval_bot, 70)

        pts_l, pts_r, pts_mid = [], [], []
        eval_ys = np.array([], dtype=np.float64)
        xl = np.array([], dtype=np.float64)
        xr = np.array([], dtype=np.float64)
        mid_xs = np.array([], dtype=np.float64)
        cx, cy, curvature_norm = None, None, 0.0
        lane_corridor_mask = np.zeros((fh, fw), dtype=np.uint8)

        if poly_l is not None and poly_r is not None:
            xl_all = np.polyval(poly_l, eval_ys_all)
            xr_all = np.polyval(poly_r, eval_ys_all)
            w_bot_ref = max(60.0, float(xr_all[-1] - xl_all[-1]))
            valid_idx = []
            for i in range(len(eval_ys_all) - 1, -1, -1):
                sep = float(xr_all[i] - xl_all[i])
                if sep < 26.0 or sep > 1.25 * w_bot_ref:
                    break
                valid_idx.append(i)
            valid_idx.reverse()

            if len(valid_idx) >= 6:
                eval_ys = eval_ys_all[valid_idx]
                xl_raw = xl_all[valid_idx]
                xr_raw = xr_all[valid_idx]
                # Softly bound off-screen extrapolation so a steep edge never drags the centerline into a corner
                xl_mid = np.clip(xl_raw, -0.08 * fw, fw - 1)
                xr_mid = np.clip(xr_raw, 0.0, 1.08 * fw)
                mid_xs = np.clip(0.5 * (xl_mid + xr_mid), 0, fw - 1)
                xl = np.clip(xl_raw, 0, fw - 1)
                xr = np.clip(xr_raw, 0, fw - 1)

                pts_l = [(int(round(x)), int(round(y))) for x, y in zip(xl, eval_ys)]
                pts_r = [(int(round(x)), int(round(y))) for x, y in zip(xr, eval_ys)]
                pts_mid = [(int(round(x)), int(round(y))) for x, y in zip(mid_xs, eval_ys)]

                corridor_poly = np.array(pts_l + pts_r[::-1], dtype=np.int32)
                cv2.fillPoly(lane_corridor_mask, [corridor_poly], 255)
                if enhance_str <= 0.25:
                    lane_corridor_mask = cv2.bitwise_and(lane_corridor_mask, drivable_surface)

                bend_px = abs(float(mid_xs[0] - mid_xs[-1]))
                curvature_norm = float(np.clip(bend_px / max(1.0, 0.22 * fw), 0.0, 1.0))

                target_h_px = (self.cfg.lookahead_frac - curvature_norm * self.cfg.curve_pullback) * fh
                eval_span = max(1.0, float(eval_ys[-1] - eval_ys[0]))
                target_y = float(np.clip(
                    y_eval_bot - max(24.0, target_h_px),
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
        else:
            mode = "NO_ROAD"

        return {
            'mode': mode,
            'latency_ms': dt_ms,
            'luma': mean_bright,
            'boost': enhance_str,
            'curvature': curvature_norm,
            'error_px': (mid_x - cx) if cx is not None else 0,
            'carrot_px': (cx, cy) if cx is not None else None,
            'both_visible': bool(poly_l is not None and poly_r is not None and len(l_ys) > 0 and len(r_ys) > 0),
            'poly_l': poly_l,
            'poly_r': poly_r,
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
