import math
import numpy as np

from lane_memory.memory_core import (
    COASTED,
    EXTRAPOLATED,
    LEFT,
    OBSERVED,
    RIGHT,
    LaneMemoryConfig,
    LaneMemoryCore,
    clear_oriented_footprint,
    crossing_probability,
    filter_safe_cmd,
    rasterize_segment,
)


def test_extrapolated_and_coasted_never_refresh_last_seen():
    core = LaneMemoryCore(LaneMemoryConfig(policy='fixed', fixed_decay_sec=1.0))
    core.update_observations(
        [{'side': RIGHT, 'source': OBSERVED, 'start': (1.0, -2.5), 'end': (1.25, -2.5), 'confidence': 0.9}],
        now_sec=10.0,
    )
    assert len(core.segments) == 1
    assert core.segments[0].last_seen_sec == 10.0

    # Extrapolated / coasted observations at t=10.6 must NOT refresh last_seen_sec or reset d
    core.step_odometry(0.5, 0.0)
    core.step_odometry(1.0, 0.0)
    core.update_observations(
        [
            {'side': RIGHT, 'source': EXTRAPOLATED, 'start': (1.0, -2.5), 'end': (1.25, -2.5), 'confidence': 0.9},
            {'side': LEFT, 'source': COASTED, 'start': (1.0, 2.5), 'end': (1.25, 2.5), 'confidence': 0.9},
        ],
        now_sec=10.6,
    )
    assert len(core.segments) == 1
    assert core.segments[0].last_seen_sec == 10.0
    assert math.isclose(core.segments[0].distance_since_seen_m, 0.5, rel_tol=1e-6)

    # At t=11.1 (> 1.0 s since 10.0), fixed policy must expire the segment
    core.prune(now_sec=11.1)
    assert len(core.segments) == 0


def test_no_double_walls_on_reobservation_or_lateral_shift():
    core = LaneMemoryCore(LaneMemoryConfig(policy='prob_no_influence', match_dist_m=0.25))
    core.update_observations(
        [{'side': LEFT, 'source': OBSERVED, 'start': (2.0, 2.50), 'end': (2.25, 2.50), 'confidence': 0.85}],
        now_sec=1.0,
    )
    # Re-observing within 0.25 m updates existing segment instead of duplicating
    core.update_observations(
        [{'side': LEFT, 'source': OBSERVED, 'start': (2.0, 2.58), 'end': (2.25, 2.58), 'confidence': 0.90}],
        now_sec=2.0,
    )
    assert len(core.segments) == 1
    assert core.segments[0].last_seen_sec == 2.0

    # Shifted lane (0.5 m laterally at same longitudinal x) replaces old stale wall
    core.update_observations(
        [{'side': LEFT, 'source': OBSERVED, 'start': (2.0, 3.05), 'end': (2.25, 3.05), 'confidence': 0.90}],
        now_sec=3.0,
    )
    assert len(core.segments) == 1
    assert math.isclose(core.segments[0].start[1], 3.05, abs_tol=1e-6)


def test_log_odds_clear_view_and_unseen_invariance():
    core = LaneMemoryCore(LaneMemoryConfig(policy='prob_no_influence'))
    core.update_observations(
        [{'side': RIGHT, 'source': OBSERVED, 'start': (3.0, -2.5), 'end': (3.25, -2.5), 'confidence': 0.9}],
        now_sec=0.0,
    )
    p_init = core.segments[0].existence_prob
    lo_init = core.segments[0].log_odds

    # Out of FOV -> log-odds unchanged
    core.update_observations([], now_sec=0.2, visibility_fn=lambda x, y: False)
    assert math.isclose(core.segments[0].log_odds, lo_init, rel_tol=1e-9)
    assert math.isclose(core.segments[0].existence_prob, p_init, rel_tol=1e-9)

    # Inside clear FOV with no paint -> drops steadily and eventually clears below min_existence_prob
    for k in range(6):
        core.update_observations([], now_sec=0.4 + 0.1 * k, visibility_fn=lambda x, y: True)
    assert len(core.segments) == 0


def test_sigma_drift_and_crossing_probability():
    core = LaneMemoryCore(LaneMemoryConfig(
        policy='prob_no_influence', sigma_0=0.05, drift_linear=0.0375, drift_quad=0.0,
    ))
    core.update_observations(
        [{'side': RIGHT, 'source': OBSERVED, 'start': (2.0, -2.5), 'end': (2.25, -2.5), 'confidence': 0.9}],
        now_sec=0.0,
    )
    core.step_odometry(0.0, 0.0)
    core.step_odometry(1.0, 0.0)
    # sigma^2 = 0.05^2 + 0.0375*1.0 = 0.0025 + 0.0375 = 0.04 => sigma = 0.20 m
    seg = core.segments[0]
    assert math.isclose(seg.sigma_m, 0.20, abs_tol=1e-6)
    assert math.isclose(crossing_probability(-0.20, 0.0, 0.05, 1.0), 3.167e-5, abs_tol=1e-5)
    assert math.isclose(crossing_probability(-0.20, 0.0, seg.sigma_m, 1.0), 0.158655, abs_tol=1e-4)


def test_rasterize_and_oriented_clear():
    grid = np.full(40 * 40, -1, dtype=np.int8)
    rasterize_segment(grid, -2.0, -2.0, 0.10, 40, 40, -0.5, 0.0, 0.5, 0.0, value=100, thick_m=0.0)
    assert np.count_nonzero(grid == 100) > 0
    clear_oriented_footprint(
        grid, -2.0, -2.0, 0.10, 40, 40,
        robot_pos=(0.0, 0.0), robot_fwd=(1.0, 0.0),
        front_m=0.345, rear_m=0.380, half_w_m=0.370, use_oriented=True,
    )
    # Center under robot cleared, point at x=0.45 m (> 0.345 m) remains lethal
    col_ahead = int(math.floor((0.45 - (-2.0)) / 0.10))
    row_mid = int(math.floor((0.0 - (-2.0)) / 0.10))
    assert grid[row_mid * 40 + col_ahead] == 100
    col_center = int(math.floor((0.0 - (-2.0)) / 0.10))
    assert grid[row_mid * 40 + col_center] == -1


def test_path_distance_and_budget_keep_nearby_and_influence_pruning():
    # path_distance expires purely on travelled distance, ignoring time
    pd_core = LaneMemoryCore(LaneMemoryConfig(policy='path_distance', path_distance_max_m=2.0))
    pd_core.update_observations(
        [{'side': RIGHT, 'source': OBSERVED, 'start': (1.0, -2.5), 'end': (1.25, -2.5), 'confidence': 0.9}],
        now_sec=0.0,
    )
    pd_core.step_odometry(0.0, 0.0)
    pd_core.step_odometry(1.5, 0.0)
    pd_core.prune(now_sec=50.0)
    assert len(pd_core.segments) == 1
    pd_core.step_odometry(2.2, 0.0)
    pd_core.prune(now_sec=51.0)
    assert len(pd_core.segments) == 0

    # Budget pruning respects enable_keep_nearby + keep_value ranking
    core = LaneMemoryCore(LaneMemoryConfig(
        policy='prob_kl_future', max_segments=4, enable_keep_nearby=True, keep_nearby_dist_m=1.5,
    ))
    core.step_odometry(0.0, 0.0)
    core.update_observations(
        [
            {'side': LEFT, 'source': OBSERVED, 'start': (0.4, 1.0), 'end': (0.6, 1.0), 'confidence': 0.9},   # nearby
            {'side': LEFT, 'source': OBSERVED, 'start': (4.0, 2.5), 'end': (4.2, 2.5), 'confidence': 0.9},   # far low D
            {'side': RIGHT, 'source': OBSERVED, 'start': (5.0, -2.5), 'end': (5.2, -2.5), 'confidence': 0.9}, # far high Dfut
        ],
        now_sec=1.0,
    )
    ids = [s.id for s in core.segments]
    assert len(ids) == 3
    core.update_influence({ids[0]: 0.0, ids[1]: 0.01, ids[2]: 0.0}, {ids[0]: 0.0, ids[1]: 0.01, ids[2]: 0.9})
    core.cfg.max_segments = 2
    core.prune(now_sec=1.5)
    kept_ids = {s.id for s in core.segments}
    assert kept_ids == {ids[0], ids[2]}


def test_clear_view_toggle_blind_slowdown_and_cmd_safety():
    # Clear-view delete disabled preserves unseen-modeled segment even in FOV
    no_cv = LaneMemoryCore(LaneMemoryConfig(policy='prob_no_influence', enable_clear_view_delete=False))
    no_cv.update_observations(
        [{'side': RIGHT, 'source': OBSERVED, 'start': (2.0, -2.5), 'end': (2.2, -2.5), 'confidence': 0.9}],
        now_sec=0.0,
    )
    for k in range(6):
        no_cv.update_observations([], now_sec=0.5 + 0.1 * k, visibility_fn=lambda x, y: True)
    assert len(no_cv.segments) == 1

    # Blind slowdown clamps >= 20% (never 0) and flags stop past max_blind_stop_dist_m
    no_cv.update_observations(
        [{'side': RIGHT, 'source': OBSERVED, 'start': (2.0, -2.5), 'end': (2.2, -2.5), 'confidence': 0.9}],
        now_sec=0.1,
    )
    no_cv.step_odometry(0.0, 0.0)
    no_cv.step_odometry(2.0, 0.0)
    pct, stop, _, _, _ = no_cv.blind_status(now_sec=3.0, robot_pos=(2.0, 0.0))
    assert 20.0 <= pct < 100.0
    assert not stop
    no_cv.step_odometry(4.5, 0.0)
    pct2, stop2, _, _, _ = no_cv.blind_status(now_sec=4.0, robot_pos=(4.5, 0.0))
    assert pct2 >= 20.0
    assert stop2

    # Post-MPPI cmd safety filter stops/steers away when aiming straight over right lane
    segs = [{'side': RIGHT, 'start': (0.0, -2.5), 'end': (3.0, -2.5), 'prob': 1.0, 'sigma': 0.05}]
    vx_s, wz_s, modified, risk = filter_safe_cmd(
        vx=0.12, wz=-0.20, rx=0.5, ry=-2.15, ryaw=-0.35, segments=segs,
    )
    assert modified
    assert vx_s < 0.12 or wz_s > -0.20
    assert risk <= 0.45 or vx_s == 0.0


def test_adjacent_segments_kept_while_overlapping_duplicate_replaced():
    core = LaneMemoryCore(LaneMemoryConfig(policy='prob_kl_future'))
    # Continuous line of adjacent ~0.20 m segments with small lateral noise
    chain = [
        {
            'side': RIGHT,
            'source': OBSERVED,
            'start': (5.0 - 0.2 * i, -2.50 - 0.005 * (i % 2)),
            'end': (4.8 - 0.2 * i, -2.50 - 0.005 * ((i + 1) % 2)),
            'confidence': 0.9,
        }
        for i in range(10)
    ]
    core.update_observations(chain, now_sec=1.0)
    assert len(core.segments) == 10

    # Shifted overlapping double-wall (> match_dist_m laterally) replaces the stale overlapping segment only
    core.update_observations(
        [{'side': RIGHT, 'source': OBSERVED, 'start': (4.0, -2.20), 'end': (3.75, -2.20), 'confidence': 0.9}],
        now_sec=2.0,
    )
    mids = [s.midpoint for s in core.segments]
    assert any(abs(mx - 3.875) < 0.05 and abs(my + 2.20) < 0.05 for mx, my in mids)
    assert not any(3.75 <= mx <= 4.0 and abs(my + 2.50) < 0.05 for mx, my in mids)
    assert len(core.segments) == 10


def test_predict_crossing_risk_endcap_taper_matches_cpp():
    from lane_memory.memory_core import predict_crossing_risk

    segs = [{'side': RIGHT, 'start': (0.0, -2.5), 'end': (1.0, -2.5), 'prob': 1.0, 'sigma': 0.05}]
    r = predict_crossing_risk(
        1.20, -2.17, 0.0, 0.0, 0.0, segs,
        lookahead_sec=0.1, dt=0.1, front_m=0.0, rear_m=0.0, half_w_m=0.33, endcap_margin_m=0.25,
    )
    assert math.isclose(r, 0.10, abs_tol=1e-4)


def test_blind_dist_ignores_far_and_single_frame_fakes():
    core = LaneMemoryCore(LaneMemoryConfig(policy='prob_kl_future'))
    core.step_odometry(0.0, 0.0)
    # Establish real local observation (2 hits)
    local_obs = [{'side': RIGHT, 'source': OBSERVED, 'start': (1.5, -2.5), 'end': (1.8, -2.5), 'confidence': 0.9}]
    core.update_observations(local_obs, now_sec=0.0)
    core.update_observations(local_obs, now_sec=0.1)
    _, _, _, _, blind_0 = core.blind_status(now_sec=0.1, robot_pos=(0.0, 0.0))
    assert math.isclose(blind_0, 0.0, abs_tol=1e-9)

    # Advance 2.0 m blind
    core.step_odometry(2.0, 0.0)
    # Far-away clutter (> 5.0 m away) repeated 4x must NOT reset blind distance
    far_clutter = [{'side': LEFT, 'source': OBSERVED, 'start': (9.0, 2.45), 'end': (9.3, 2.45), 'confidence': 0.85}]
    for k in range(4):
        core.update_observations(far_clutter, now_sec=1.0 + 0.1 * k)
    _, _, _, _, blind_far = core.blind_status(now_sec=1.4, robot_pos=(2.0, 0.0))
    assert math.isclose(blind_far, 2.0, abs_tol=1e-6)

    # Single-frame spurious local fake (hit_count == 1) must NOT reset blind distance
    core.update_observations(
        [{'side': LEFT, 'source': OBSERVED, 'start': (3.5, 0.0), 'end': (3.7, 0.0), 'confidence': 0.65}],
        now_sec=1.5,
    )
    _, _, _, _, blind_fake = core.blind_status(now_sec=1.5, robot_pos=(2.0, 0.0))
    assert math.isclose(blind_fake, 2.0, abs_tol=1e-6)

    # Confirmed local real segment (hit_count >= 2 within 5.0 m) DOES reset blind distance
    real_ahead = [{'side': RIGHT, 'source': OBSERVED, 'start': (4.0, -2.5), 'end': (4.3, -2.5), 'confidence': 0.9}]
    core.update_observations(real_ahead, now_sec=1.6)
    core.update_observations(real_ahead, now_sec=1.7)
    _, _, _, _, blind_ok = core.blind_status(now_sec=1.7, robot_pos=(2.0, 0.0))
    assert math.isclose(blind_ok, 0.0, abs_tol=1e-9)
