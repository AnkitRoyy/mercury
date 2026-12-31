"""Pure-Python probabilistic lane memory core and grid utilities (ROS-independent)."""

from dataclasses import dataclass
import math
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

LEFT = 0
RIGHT = 1

OBSERVED = 0
EXTRAPOLATED = 1
COASTED = 2


def sigmoid(log_odds: float) -> float:
    if log_odds >= 0.0:
        z = math.exp(-log_odds)
        return 1.0 / (1.0 + z)
    z = math.exp(log_odds)
    return z / (1.0 + z)


def logit(prob: float, eps: float = 1e-6) -> float:
    p = min(1.0 - eps, max(eps, float(prob)))
    return math.log(p / (1.0 - p))


def crossing_probability(e_signed: float, mu: float, sigma: float, p: float) -> float:
    """P_cross = p * Phi((e - mu) / sigma)."""
    s = max(1e-4, float(sigma))
    z = (float(e_signed) - float(mu)) / s
    phi = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return max(0.0, min(1.0, float(p) * phi))


def point_to_segment_dist(px: float, py: float,
                          ax: float, ay: float, bx: float, by: float) -> float:
    vx, vy = bx - ax, by - ay
    denom = vx * vx + vy * vy
    if denom <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / denom))
    proj_x = ax + t * vx
    proj_y = ay + t * vy
    return math.hypot(px - proj_x, py - proj_y)


def clear_oriented_footprint(
    grid: np.ndarray,
    ox: float,
    oy: float,
    res: float,
    gw: int,
    gh: int,
    robot_pos: Tuple[float, float],
    robot_fwd: Optional[Tuple[float, float]] = None,
    front_m: float = 0.345,
    rear_m: float = 0.380,
    half_w_m: float = 0.370,
    use_oriented: bool = True,
    radius_m: float = 0.80,
) -> None:
    """Clear lethal cells (100 -> -1) under the robot footprint in-place."""
    rx, ry = float(robot_pos[0]), float(robot_pos[1])
    grid_2d = grid.reshape((gh, gw))
    if use_oriented and robot_fwd is not None:
        fn = max(1e-6, math.hypot(float(robot_fwd[0]), float(robot_fwd[1])))
        fx, fy = float(robot_fwd[0]) / fn, float(robot_fwd[1]) / fn
        lx, ly = -fy, fx
        max_r = math.hypot(max(front_m, rear_m), half_w_m)
        c0 = max(0, int(math.floor((rx - max_r - ox) / res)))
        c1 = min(gw - 1, int(math.floor((rx + max_r - ox) / res)))
        r0 = max(0, int(math.floor((ry - max_r - oy) / res)))
        r1 = min(gh - 1, int(math.floor((ry + max_r - oy) / res)))
        if c1 < c0 or r1 < r0:
            return
        xs = ox + (np.arange(c0, c1 + 1, dtype=np.float64) + 0.5) * res - rx
        ys = oy + (np.arange(r0, r1 + 1, dtype=np.float64) + 0.5) * res - ry
        dx, dy = np.meshgrid(xs, ys)
        fwd = dx * fx + dy * fy
        lat = dx * lx + dy * ly
        mask = (fwd >= -rear_m) & (fwd <= front_m) & (np.abs(lat) <= half_w_m)
        sub = grid_2d[r0:r1 + 1, c0:c1 + 1]
        sub[mask & (sub == 100)] = np.int8(-1)
        return

    c0 = max(0, int(math.floor((rx - radius_m - ox) / res)))
    c1 = min(gw - 1, int(math.floor((rx + radius_m - ox) / res)))
    r0 = max(0, int(math.floor((ry - radius_m - oy) / res)))
    r1 = min(gh - 1, int(math.floor((ry + radius_m - oy) / res)))
    if c1 < c0 or r1 < r0:
        return
    xs = ox + (np.arange(c0, c1 + 1, dtype=np.float64) + 0.5) * res - rx
    ys = oy + (np.arange(r0, r1 + 1, dtype=np.float64) + 0.5) * res - ry
    dx, dy = np.meshgrid(xs, ys)
    mask = (dx * dx + dy * dy) <= (radius_m * radius_m)
    sub = grid_2d[r0:r1 + 1, c0:c1 + 1]
    sub[mask & (sub == 100)] = np.int8(-1)


def rasterize_segment(
    grid: np.ndarray,
    ox: float,
    oy: float,
    res: float,
    gw: int,
    gh: int,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    value: int = 100,
    thick_m: float = 0.08,
) -> None:
    """Draw a thick line segment onto a row-major OccupancyGrid buffer (max-preserving)."""
    length = math.hypot(bx - ax, by - ay)
    steps = max(1, int(math.ceil(length / max(0.01, 0.5 * res))))
    pad_cells = max(0, int(round(thick_m / res)))
    val = np.int8(max(-1, min(100, int(value))))
    for s in range(steps + 1):
        t = s / steps
        wx = ax + t * (bx - ax)
        wy = ay + t * (by - ay)
        cc = int(math.floor((wx - ox) / res))
        rr = int(math.floor((wy - oy) / res))
        for dr in range(-pad_cells, pad_cells + 1):
            r = rr + dr
            if not (0 <= r < gh):
                continue
            for dc in range(-pad_cells, pad_cells + 1):
                c = cc + dc
                if 0 <= c < gw:
                    idx = r * gw + c
                    if val > grid[idx]:
                        grid[idx] = val


@dataclass
class LaneMemoryConfig:
    policy: str = 'fixed'
    fixed_decay_sec: float = 1.0
    fixed_long_decay_sec: float = 5.0
    path_distance_max_m: float = 3.0
    match_dist_m: float = 0.25
    replace_lateral_band_m: float = 1.0
    sigma_0: float = 0.05
    # Calibrated in Gazebo Harmonic via eval_harness --calibrate-drift (fitted 0.00193)
    drift_linear: float = 0.002
    drift_quad: float = 0.0
    sigma_max: float = 0.60
    log_odds_init: float = 0.85
    log_odds_min: float = -3.0
    log_odds_max: float = 4.5
    obs_llr_gain: float = 2.0
    obs_llr_floor: float = 0.20
    clear_llr_penalty: float = 0.85
    min_existence_prob: float = 0.20
    max_segments: int = 30
    max_travel_dist_m: float = 5.0
    enable_keep_nearby: bool = True
    keep_nearby_dist_m: float = 1.5
    enable_clear_view_delete: bool = True
    blind_timeout_sec: float = 1.2
    blind_reset_max_dist_m: float = 5.0
    blind_reset_min_hits: int = 2
    slowdown_sigma_m: float = 0.09
    min_speed_limit_pct: float = 20.0
    max_blind_stop_dist_m: float = 4.0


@dataclass
class SegmentState:
    id: int
    side: int
    source: int
    start: Tuple[float, float]
    end: Tuple[float, float]
    confidence: float
    existence_prob: float
    log_odds: float
    sigma_m: float
    distance_since_seen_m: float
    last_seen_sec: float
    influence_now: float = 0.0
    influence_future: float = 0.0
    keep_value: float = 0.0
    hit_count: int = 1

    @property
    def midpoint(self) -> Tuple[float, float]:
        return (
            0.5 * (self.start[0] + self.end[0]),
            0.5 * (self.start[1] + self.end[1]),
        )


class LaneMemoryCore:
    """Tracks lane segments in odom with Bayesian log-odds p and drift sigma(d)."""

    def __init__(self, cfg: Optional[LaneMemoryConfig] = None):
        self.cfg = cfg or LaneMemoryConfig()
        self._segments: Dict[int, SegmentState] = {}
        self._next_id: int = 1
        self._last_robot_pos: Optional[Tuple[float, float]] = None
        self._last_observed_sec: Optional[float] = None
        self._blind_travel_m: float = 0.0
        self.max_pre_kmax_count: int = 0
        self.eviction_events: int = 0
        self.max_dfut_vs_noinf_changed: int = 0
        self.dfut_vs_noinf_events: int = 0

    @property
    def segments(self) -> List[SegmentState]:
        return list(self._segments.values())

    def reset(self) -> None:
        self._segments.clear()
        self._next_id = 1
        self._last_robot_pos = None
        self._last_observed_sec = None
        self._blind_travel_m = 0.0
        self.max_pre_kmax_count = 0
        self.eviction_events = 0
        self.max_dfut_vs_noinf_changed = 0
        self.dfut_vs_noinf_events = 0

    def _compute_sigma(self, d: float) -> float:
        if self.cfg.policy in ('fixed', 'fixed_long', 'path_distance'):
            return self.cfg.sigma_0
        var = (
            self.cfg.sigma_0 * self.cfg.sigma_0
            + max(0.0, self.cfg.drift_linear) * max(0.0, d)
            + max(0.0, self.cfg.drift_quad) * max(0.0, d) ** 2
        )
        return min(self.cfg.sigma_max, math.sqrt(var))

    def step_odometry(self, robot_x: float, robot_y: float) -> float:
        """Advance travelled distance d for every segment and recompute sigma(d)."""
        pos = (float(robot_x), float(robot_y))
        if self._last_robot_pos is None:
            self._last_robot_pos = pos
            return 0.0
        ds = math.hypot(pos[0] - self._last_robot_pos[0], pos[1] - self._last_robot_pos[1])
        self._last_robot_pos = pos
        if ds > 0.0:
            if self._last_observed_sec is not None:
                self._blind_travel_m += ds
            for seg in self._segments.values():
                seg.distance_since_seen_m += ds
                seg.sigma_m = self._compute_sigma(seg.distance_since_seen_m)
        return ds

    def _obs_llr(self, confidence: float) -> float:
        c = max(0.0, min(1.0, float(confidence)))
        return max(self.cfg.obs_llr_floor, self.cfg.obs_llr_gain * (2.0 * c - 1.0))

    def _find_best_match(self, side: int, mx: float, my: float,
                         max_dist: float,
                         exclude_ids: Optional[set] = None) -> Optional[SegmentState]:
        best_seg = None
        best_d = max_dist
        for seg in self._segments.values():
            if seg.side != side:
                continue
            if exclude_ids and seg.id in exclude_ids:
                continue
            d = point_to_segment_dist(
                mx, my, seg.start[0], seg.start[1], seg.end[0], seg.end[1])
            if d <= best_d:
                best_d = d
                best_seg = seg
        return best_seg

    def _remove_shifted_duplicate(self, side: int, start: Tuple[float, float],
                                  end: Tuple[float, float], exclude_id: int,
                                  exclude_ids: Optional[set] = None) -> None:
        """Replace older stale segments truly overlapping longitudinally on the same side (double walls)."""
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        seg_len = math.hypot(dx, dy)
        norm = max(1e-6, seg_len)
        tx, ty = dx / norm, dy / norm
        nx, ny = -ty, tx
        mx = 0.5 * (start[0] + end[0])
        my = 0.5 * (start[1] + end[1])
        to_delete = []
        for sid, seg in self._segments.items():
            if sid == exclude_id or seg.side != side:
                continue
            if exclude_ids and sid in exclude_ids:
                continue
            smx, smy = seg.midpoint
            rx, ry = smx - mx, smy - my
            across = abs(rx * nx + ry * ny)
            if across < 0.08 or across > self.cfg.replace_lateral_band_m:
                continue
            s_len = math.hypot(seg.end[0] - seg.start[0], seg.end[1] - seg.start[1])
            if seg_len <= 1e-3 or s_len <= 1e-3:
                if abs(rx * tx + ry * ty) <= 0.10:
                    to_delete.append(sid)
            else:
                p0 = (seg.start[0] - start[0]) * tx + (seg.start[1] - start[1]) * ty
                p1 = (seg.end[0] - start[0]) * tx + (seg.end[1] - start[1]) * ty
                ov = min(seg_len, max(p0, p1)) - max(0.0, min(p0, p1))
                if ov >= 0.5 * min(seg_len, s_len):
                    to_delete.append(sid)
        for sid in to_delete:
            del self._segments[sid]

    def update_observations(
        self,
        observations: Iterable[dict],
        now_sec: float,
        visibility_fn: Optional[Callable[[float, float], bool]] = None,
    ) -> None:
        """
        Ingest lane observations in odom frame.
        Only OBSERVED observations refresh last_seen_sec, reset d, and add positive log-odds.
        EXTRAPOLATED and COASTED observations NEVER refresh last_seen_sec or boost log-odds.
        """
        observed_ids = set()
        for obs in observations:
            side = int(obs['side'])
            source = int(obs['source'])
            start = (float(obs['start'][0]), float(obs['start'][1]))
            end = (float(obs['end'][0]), float(obs['end'][1]))
            conf = max(0.0, min(1.0, float(obs.get('confidence', 0.7))))
            mx = 0.5 * (start[0] + end[0])
            my = 0.5 * (start[1] + end[1])

            match = self._find_best_match(side, mx, my, self.cfg.match_dist_m, observed_ids)
            if source == OBSERVED:
                if match is not None:
                    match.start = start
                    match.end = end
                    match.source = OBSERVED
                    match.confidence = conf
                    match.distance_since_seen_m = 0.0
                    match.sigma_m = self.cfg.sigma_0
                    match.last_seen_sec = float(now_sec)
                    match.hit_count += 1
                    match.log_odds = max(
                        self.cfg.log_odds_min,
                        min(self.cfg.log_odds_max, match.log_odds + self._obs_llr(conf)),
                    )
                    match.existence_prob = (
                        1.0 if self.cfg.policy in ('fixed', 'fixed_long', 'path_distance')
                        else sigmoid(match.log_odds)
                    )
                    observed_ids.add(match.id)
                    self._remove_shifted_duplicate(side, start, end, match.id, observed_ids)
                else:
                    sid = self._next_id
                    self._next_id += 1
                    lo = max(
                        self.cfg.log_odds_min,
                        min(self.cfg.log_odds_max, self.cfg.log_odds_init + 0.5 * self._obs_llr(conf)),
                    )
                    p_val = (
                        1.0 if self.cfg.policy in ('fixed', 'fixed_long', 'path_distance')
                        else sigmoid(lo)
                    )
                    seg = SegmentState(
                        id=sid,
                        side=side,
                        source=OBSERVED,
                        start=start,
                        end=end,
                        confidence=conf,
                        existence_prob=p_val,
                        log_odds=lo,
                        sigma_m=self.cfg.sigma_0,
                        distance_since_seen_m=0.0,
                        last_seen_sec=float(now_sec),
                    )
                    self._segments[sid] = seg
                    observed_ids.add(sid)
                    self._remove_shifted_duplicate(side, start, end, sid, observed_ids)
            else:
                # EXTRAPOLATED or COASTED: never refresh last_seen_sec, reset d, or boost log-odds.
                if match is not None:
                    # Only tag source if not already a fresher observed segment.
                    pass

        # Only reset blind distance/timer on confirmed local observations (never far clutter or 1-frame fakes).
        # shortcut: blocks 1-frame fakes & clutter > blind_reset_max_dist_m; a persistent multi-frame fake within 5 m could still reset it.
        confirmed_local = False
        for sid in observed_ids:
            seg = self._segments.get(sid)
            if seg is None or seg.hit_count < self.cfg.blind_reset_min_hits:
                continue
            if self._last_robot_pos is not None:
                rx, ry = self._last_robot_pos
                d_r = point_to_segment_dist(
                    rx, ry, seg.start[0], seg.start[1], seg.end[0], seg.end[1],
                )
                if d_r > self.cfg.blind_reset_max_dist_m:
                    continue
            confirmed_local = True
            break

        if confirmed_local:
            self._last_observed_sec = float(now_sec)
            self._blind_travel_m = 0.0

        # Clear-view negative Bayesian evidence for unseen/false segments inside visible road ROI
        if (self.cfg.enable_clear_view_delete
                and visibility_fn is not None
                and self.cfg.policy not in ('fixed', 'fixed_long', 'path_distance')):
            for sid, seg in self._segments.items():
                if sid in observed_ids:
                    continue
                mx, my = seg.midpoint
                if visibility_fn(mx, my):
                    seg.log_odds = max(
                        self.cfg.log_odds_min,
                        seg.log_odds - self.cfg.clear_llr_penalty,
                    )
                    seg.existence_prob = sigmoid(seg.log_odds)

        self.prune(now_sec)

    def update_influence(self, inf_now: Dict[int, float], inf_future: Dict[int, float]) -> None:
        for sid, seg in self._segments.items():
            if sid in inf_now:
                seg.influence_now = max(0.0, float(inf_now[sid]))
            if sid in inf_future:
                seg.influence_future = max(0.0, float(inf_future[sid]))
            d_eff = (
                max(seg.influence_now, seg.influence_future)
                if self.cfg.policy == 'prob_kl_future'
                else seg.influence_now
            )
            seg.keep_value = seg.existence_prob * d_eff

    def blind_status(self, now_sec: float,
                     robot_pos: Optional[Tuple[float, float]] = None
                     ) -> Tuple[float, bool, float, float, float]:
        """
        Compute safe speed-limit (%) >= min_speed_limit_pct and blind stop flag.
        Never returns speed_limit <= 0% so Nav2 cannot lock permanently at zero speed.
        """
        if self._last_observed_sec is None:
            return 100.0, False, self.cfg.sigma_0, 0.0, 0.0

        blind_age = max(0.0, float(now_sec) - self._last_observed_sec)
        max_near_sigma = self.cfg.sigma_0
        for seg in self._segments.values():
            if robot_pos is not None:
                d_r = point_to_segment_dist(
                    robot_pos[0], robot_pos[1],
                    seg.start[0], seg.start[1], seg.end[0], seg.end[1],
                )
                if d_r > 3.0:
                    continue
            if seg.sigma_m > max_near_sigma:
                max_near_sigma = seg.sigma_m

        min_pct = max(20.0, float(self.cfg.min_speed_limit_pct))
        pct = 100.0
        if blind_age > self.cfg.blind_timeout_sec:
            # Smoothly reduce down toward 40% (clamped >= min_pct) as blind age grows
            ratio = min(1.0, (blind_age - self.cfg.blind_timeout_sec) / 2.5)
            pct = min(pct, max(min_pct, 100.0 - 60.0 * ratio))
        if max_near_sigma > self.cfg.slowdown_sigma_m and blind_age > 0.5 * self.cfg.blind_timeout_sec:
            span = max(0.05, self.cfg.sigma_max - self.cfg.slowdown_sigma_m)
            ratio_s = min(1.0, (max_near_sigma - self.cfg.slowdown_sigma_m) / span)
            pct = min(pct, max(min_pct, 100.0 - 65.0 * ratio_s))

        should_stop = self._blind_travel_m > self.cfg.max_blind_stop_dist_m
        return float(max(min_pct, min(100.0, pct))), bool(should_stop), float(max_near_sigma), float(blind_age), float(self._blind_travel_m)

    def _is_nearby(self, seg: SegmentState) -> bool:
        if not self.cfg.enable_keep_nearby or self._last_robot_pos is None:
            return False
        if seg.existence_prob < self.cfg.min_existence_prob:
            return False
        rx, ry = self._last_robot_pos
        d = point_to_segment_dist(rx, ry, seg.start[0], seg.start[1], seg.end[0], seg.end[1])
        return d <= self.cfg.keep_nearby_dist_m

    def prune(self, now_sec: float) -> None:
        pol = self.cfg.policy
        if pol == 'fixed':
            dead = [
                sid for sid, s in self._segments.items()
                if (now_sec - s.last_seen_sec) > self.cfg.fixed_decay_sec
            ]
        elif pol == 'fixed_long':
            dead = [
                sid for sid, s in self._segments.items()
                if (now_sec - s.last_seen_sec) > self.cfg.fixed_long_decay_sec
            ]
        elif pol == 'path_distance':
            dead = [
                sid for sid, s in self._segments.items()
                if s.distance_since_seen_m > self.cfg.path_distance_max_m
            ]
        else:
            dead = [
                sid for sid, s in self._segments.items()
                if (s.existence_prob < self.cfg.min_existence_prob
                    or s.distance_since_seen_m > self.cfg.max_travel_dist_m)
            ]
        for sid in dead:
            del self._segments[sid]

        pre_kmax = len(self._segments)
        if pre_kmax > self.max_pre_kmax_count:
            self.max_pre_kmax_count = pre_kmax

        if pre_kmax > self.cfg.max_segments:
            self.eviction_events += 1
            overflow = pre_kmax - self.cfg.max_segments
            segs_list = list(self._segments.values())
            # Read-only diagnostic: compare kept set under prob_kl_future vs prob_no_influence (no side effects).
            ord_future = sorted(
                segs_list,
                key=lambda s: (
                    1 if self._is_nearby(s) else 0,
                    s.existence_prob * max(s.influence_now, s.influence_future),
                    s.last_seen_sec,
                ),
            )
            ord_noinf = sorted(
                segs_list,
                key=lambda s: (
                    1 if self._is_nearby(s) else 0,
                    s.existence_prob,
                    -s.distance_since_seen_m,
                    s.last_seen_sec,
                ),
            )
            kept_fut = {s.id for s in ord_future[overflow:]}
            kept_noinf = {s.id for s in ord_noinf[overflow:]}
            diff_n = len(kept_fut - kept_noinf)
            if diff_n > self.max_dfut_vs_noinf_changed:
                self.max_dfut_vs_noinf_changed = diff_n
            if diff_n > 0:
                self.dfut_vs_noinf_events += 1

            if pol in ('prob_kl_now', 'prob_kl_future'):
                ordered = sorted(
                    segs_list,
                    key=lambda s: (1 if self._is_nearby(s) else 0, s.keep_value, s.last_seen_sec),
                )
            elif pol == 'prob_no_influence':
                ordered = ord_noinf
            else:
                ordered = sorted(
                    segs_list,
                    key=lambda s: (1 if self._is_nearby(s) else 0, s.last_seen_sec, -s.distance_since_seen_m),
                )
            for s in ordered[:overflow]:
                del self._segments[s.id]


def predict_crossing_risk(
    rx: float,
    ry: float,
    ryaw: float,
    vx: float,
    wz: float,
    segments: Iterable[dict],
    lookahead_sec: float = 0.8,
    dt: float = 0.2,
    front_m: float = 0.345,
    rear_m: float = 0.380,
    half_w_m: float = 0.370,
    endcap_margin_m: float = 0.25,
) -> float:
    """Evaluate max P_cross over Ashwini 4 padded corners along a (vx, wz) rollout."""
    ref_fx = math.cos(ryaw)
    ref_fy = math.sin(ryaw)
    prepared = []
    for seg in segments:
        sx, sy = float(seg['start'][0]), float(seg['start'][1])
        ex, ey = float(seg['end'][0]), float(seg['end'][1])
        if point_to_segment_dist(rx, ry, sx, sy, ex, ey) > 3.0 + 4.0 * float(seg['sigma']):
            continue
        dx, dy = ex - sx, ey - sy
        length = math.hypot(dx, dy)
        if length > 1e-5:
            tx, ty = dx / length, dy / length
            if tx * ref_fx + ty * ref_fy < 0.0:
                tx, ty = -tx, -ty
                sx, sy, ex, ey = ex, ey, sx, sy
        else:
            tx, ty = ref_fx, ref_fy
        side = int(seg['side'])
        nx, ny = (-ty, tx) if side == LEFT else (ty, -tx)
        prepared.append((sx, sy, length, tx, ty, nx, ny, float(seg['prob']), max(1e-4, float(seg['sigma']))))

    if not prepared:
        return 0.0

    corners_body = (
        (front_m, half_w_m),
        (front_m, -half_w_m),
        (-rear_m, -half_w_m),
        (-rear_m, half_w_m),
    )
    steps = max(1, int(round(lookahead_sec / dt)))
    x, y, yaw = float(rx), float(ry), float(ryaw)
    max_risk = 0.0
    for _ in range(steps):
        if abs(wz) < 1e-5:
            x += vx * math.cos(yaw) * dt
            y += vx * math.sin(yaw) * dt
        else:
            yaw_mid = yaw + 0.5 * wz * dt
            x += vx * math.cos(yaw_mid) * dt
            y += vx * math.sin(yaw_mid) * dt
            yaw += wz * dt
        c, s = math.cos(yaw), math.sin(yaw)
        for sx, sy, length, tx, ty, nx, ny, p, sigma in prepared:
            for bx, by in corners_body:
                wx = x + c * bx - s * by
                wy = y + s * bx + c * by
                px, py = wx - sx, wy - sy
                proj_s = px * tx + py * ty
                end_dist = 0.0
                if proj_s < 0.0:
                    end_dist = -proj_s
                elif proj_s > length:
                    end_dist = proj_s - length
                if end_dist > endcap_margin_m:
                    continue
                signed_e = px * nx + py * ny
                r = crossing_probability(signed_e, 0.0, sigma, p)
                if end_dist > 0.0 and endcap_margin_m > 1e-5:
                    r *= (1.0 - end_dist / endcap_margin_m)
                if r > max_risk:
                    max_risk = r
    return max_risk


def filter_safe_cmd(
    vx: float,
    wz: float,
    rx: float,
    ry: float,
    ryaw: float,
    segments: Iterable[dict],
    risk_threshold: float = 0.45,
    lookahead_sec: float = 0.8,
    front_m: float = 0.345,
    rear_m: float = 0.380,
    half_w_m: float = 0.370,
    vx_min: float = 0.0,
    vx_max: float = 0.12,
    wz_max: float = 0.25,
) -> Tuple[float, float, bool, float]:
    """Post-MPPI final command check: slow/steer away if rollout P_cross exceeds threshold."""
    seg_list = list(segments)
    base_risk = predict_crossing_risk(
        rx, ry, ryaw, vx, wz, seg_list,
        lookahead_sec=lookahead_sec, front_m=front_m, rear_m=rear_m, half_w_m=half_w_m,
    )
    if base_risk <= risk_threshold or not seg_list:
        return float(vx), float(wz), False, float(base_risk)

    best_safe = None
    best_safe_cost = float('inf')
    best_any = (0.0, 0.0, base_risk)

    vx_cands = sorted({
        max(vx_min, min(vx_max, vx)),
        max(vx_min, min(vx_max, 0.5 * vx)),
        max(vx_min, min(vx_max, 0.25 * vx)),
        0.0,
    })
    wz_offsets = (0.0, 0.08, -0.08, 0.16, -0.16, 0.25, -0.25)
    for cvx in vx_cands:
        for dw in wz_offsets:
            cwz = max(-wz_max, min(wz_max, wz + dw))
            r = predict_crossing_risk(
                rx, ry, ryaw, cvx, cwz, seg_list,
                lookahead_sec=lookahead_sec, front_m=front_m, rear_m=rear_m, half_w_m=half_w_m,
            )
            if r < best_any[2]:
                best_any = (cvx, cwz, r)
            if r <= risk_threshold:
                dist = math.hypot((cvx - vx) / max(0.05, vx_max), (cwz - wz) / max(0.1, wz_max))
                if dist < best_safe_cost:
                    best_safe_cost = dist
                    best_safe = (cvx, cwz, r)

    if best_safe is not None:
        return float(best_safe[0]), float(best_safe[1]), True, float(best_safe[2])
    return float(best_any[0]), float(best_any[1]), True, float(best_any[2])
