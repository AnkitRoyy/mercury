"""Unit tests for eval_harness metrics, T2B occlusion window, and fair scenario generator."""

import csv
import inspect
import os
import sys
from types import SimpleNamespace

import pytest

SIM_PKG_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..'))
if SIM_PKG_ROOT not in sys.path:
    sys.path.insert(0, SIM_PKG_ROOT)
LM_PKG_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..', 'lane_memory'))
if LM_PKG_ROOT not in sys.path:
    sys.path.insert(0, LM_PKG_ROOT)

from lane_memory.memory_core import (
    LEFT,
    OBSERVED,
    RIGHT,
    LaneMemoryConfig,
    LaneMemoryCore,
    filter_safe_cmd,
)
from simulation.eval_harness import (
    CSV_FIELDS,
    _SIM_PROC_RE,
    balanced_policy_order,
    build_csv_row,
    count_mppi_failures,
    has_false_segment,
    load_resume_keys,
    save_episode_log,
    scenario_start_pose,
    start_sim_with_retries,
)
from simulation.lane_fault_node import LaneFaultNode
from simulation.scenario_gen import (
    DEBUG_SEEDS,
    FINAL_SEEDS,
    LEFT_EDGE_Y,
    RANGES,
    RIGHT_EDGE_Y,
    generate_scenario,
)
from simulation.track_geometry import TrackGeometry


def _seg(x0, y0, x1, y1):
    return SimpleNamespace(
        start=SimpleNamespace(x=x0, y=y0),
        end=SimpleNamespace(x=x1, y=y1),
    )


def test_count_mppi_failures_no_double_counting():
    clean = "INFO: Goal reached\nWARN: Control loop missed its desired rate\n"
    assert count_mppi_failures(clean) == 0

    paired = (
        "[controller_server] [ERROR]: Failed to make progress\n"
        "[controller_server] [WARN]: Aborting handle.\n"
    )
    assert count_mppi_failures(paired) == 1

    two_distinct = (
        "[controller_server] [ERROR]: Failed to make progress\n"
        "[controller_server] [WARN]: Aborting handle.\n"
        "line a\n"
        "line b\n"
        "line c\n"
        "[controller_server] [WARN]: Aborting handle.\n"
    )
    assert count_mppi_failures(two_distinct) == 2

    standalone_abort = "[bt_navigator] [ERROR]: Aborting navigation\n"
    assert count_mppi_failures(standalone_abort) == 1


def test_has_false_segment_uses_gt_stripes():
    tg = TrackGeometry()
    # Near GT right stripe (~y=-2.51) and left stripe (~y=+2.48) -> NOT false
    assert tg.dist_to_stripes(3.2, -2.51) < 0.35
    assert tg.dist_to_stripes(3.2, 2.48) < 0.35
    assert not has_false_segment([_seg(2.8, -2.50, 3.6, -2.50), _seg(2.8, 2.46, 3.6, 2.46)], tg)

    # Interior corridor fake line -> IS false (even though inside old hardcoded |y|<1.8 box)
    assert tg.dist_to_stripes(3.2, -0.5) > 0.35
    assert has_false_segment([_seg(3.0, -0.5, 3.4, -0.5)], tg)

    # Far outside corridor -> IS false (missed by old hardcoded |y|<1.8 box)
    assert tg.dist_to_stripes(3.2, -4.0) > 0.35
    assert has_false_segment([_seg(3.0, -4.0, 3.4, -4.0)], tg)


def test_t2b_temporary_occlusion_window_only_2p5m():
    def _mode(scen, seed, x):
        fake = SimpleNamespace(
            _enabled=True,
            _scenario=scen,
            _seed=seed,
            _jitter=-0.24,
            _gt_x=x,
            _now_sec=lambda: 10.0,
        )
        return LaneFaultNode._is_blind_frame(fake)

    # seed=0 => jitter=-0.24 => trig = 1.5 + 0.3*(-0.24) = 1.428 m; window [1.428, 3.928]
    assert _mode('T2B', 0, 1.40) == 'none'
    assert _mode('T2B', 0, 1.50) == 'occlude_right'
    assert _mode('T2B', 0, 3.90) == 'occlude_right'
    assert _mode('T2B', 0, 4.00) == 'none'

    # T2 and T2A remain permanently occluded past trigger
    assert _mode('T2', 0, 5.50) == 'occlude_right'
    assert _mode('T2A', 0, 5.50) == 'occlude_right'


def test_scenario_gen_fairness_and_seed_separation():
    assert set(DEBUG_SEEDS).isdisjoint(set(FINAL_SEEDS))
    assert generate_scenario(0) == generate_scenario(0)

    with pytest.raises(ValueError, match='FINAL'):
        generate_scenario(100)

    samples = [generate_scenario(s, allow_final=True) for s in range(100, 140)]
    assert any(not sc.memory_needed_expected for sc in samples)
    assert any(sc.occlude_side == 'none' for sc in samples)
    assert any(sc.obs_box is None for sc in samples)
    assert any(sc.memory_needed_expected for sc in samples)

    for sc in samples:
        assert RANGES['goal_x_m'][0] <= sc.goal[0] <= RANGES['goal_x_m'][1]
        if sc.occlude_side != 'none':
            assert RANGES['occlude_start_x_m'][0] <= sc.occlude_start_x <= RANGES['occlude_start_x_m'][1]
            assert RANGES['occlude_len_m'][0] <= sc.occlude_len_m <= RANGES['occlude_len_m'][1]
            assert sc.occlude_len_m < 4.0  # stays below max_blind_stop_dist_m
        if sc.obs_box is not None:
            ox, oy, olx, oly, _ = sc.obs_box
            assert RANGES['obs_x_m'][0] <= ox <= RANGES['obs_x_m'][1]
            assert RANGES['obs_len_x_m'][0] <= olx <= RANGES['obs_len_x_m'][1]
            gap = (oy - 0.5 * oly) - RIGHT_EDGE_Y
            assert RANGES['obs_gap_m'][0] - 1e-3 <= gap <= RANGES['obs_gap_m'][1] + 1e-3
            assert (oy + 0.5 * oly) >= LEFT_EDGE_Y


def test_track_geometry_uses_real_unpadded_robot_size():
    sig = inspect.signature(TrackGeometry.crossing_depth)
    assert sig.parameters['front_m'].default == pytest.approx(0.275)
    assert sig.parameters['rear_m'].default == pytest.approx(0.310)
    assert sig.parameters['half_w_m'].default == pytest.approx(0.300)
    # Padded 0.07 m defaults in memory_core must differ cleanly
    psig = inspect.signature(filter_safe_cmd)
    assert psig.parameters['front_m'].default == pytest.approx(0.345)
    assert psig.parameters['rear_m'].default == pytest.approx(0.380)
    assert psig.parameters['half_w_m'].default == pytest.approx(0.370)


def test_random_suite_wiring_into_fault_node():
    # Pick a debug seed that occludes the right side
    occ_sc = next(generate_scenario(s) for s in range(0, 50) if generate_scenario(s).occlude_side == 'right')
    def _mode(x):
        fake = SimpleNamespace(
            _enabled=True,
            _scenario='CUSTOM',
            _seed=occ_sc.seed,
            _jitter=0.0,
            _gt_x=x,
            _now_sec=lambda: 5.0,
            _custom_occ_side=occ_sc.occlude_side,
            _custom_occ_start=occ_sc.occlude_start_x,
            _custom_occ_len=occ_sc.occlude_len_m,
        )
        return LaneFaultNode._is_blind_frame(fake)

    assert _mode(occ_sc.occlude_start_x - 0.1) == 'none'
    assert _mode(occ_sc.occlude_start_x + 0.1) == 'occlude_right'
    assert _mode(occ_sc.occlude_start_x + occ_sc.occlude_len_m + 0.1) == 'none'


def test_resume_commit_hash_and_crash_rerun(tmp_path):
    csv_file = tmp_path / 'eval.csv'
    ok_res = {
        'policy': 'fixed', 'scenario': 'T1', 'seed': 0, 'crossings': 0,
        'max_crossing_m': 0.0, 'completed': 1, 'avg_speed_mps': 0.1,
        'false_lane_time_s': 0.0, 'mppi_failures': 0, 'critic_ms_median': 2.0,
        'critic_ms_p95': 4.0, 'missed_deadlines_pct': 0.0, 'real_time_factor': 0.35,
        'notes': 'ablation=none;faults_seen=none',
    }
    crash_res = {**ok_res, 'scenario': 'T2', 'completed': 0, 'notes': 'ablation=none;crash=RuntimeError'}
    r_ok = build_csv_row('fixed', 'T1', 0, 'none', 'a172757', '2026-12-30', ok_res)
    r_cr = build_csv_row('fixed', 'T2', 0, 'none', 'a172757', '2026-12-30', crash_res)
    assert r_ok['commit'] == 'a172757' and r_cr['commit'] == 'a172757'
    assert build_csv_row('fixed', 'T1', 0, 'none', '', '2026-12-30', ok_res)['commit'] == 'unknown'

    with open(csv_file, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerow(r_ok)
        w.writerow(r_cr)

    keys = load_resume_keys(str(csv_file))
    assert ('fixed', 'T1', 0, 'ablation=none') in keys
    assert ('fixed', 'T2', 0, 'ablation=none') not in keys


def test_cleanup_regex_matches_sim_procs_not_shell():
    assert _SIM_PROC_RE.search('/opt/ros/humble/lib/nav2_controller/controller_server')
    assert _SIM_PROC_RE.search('/ws/mercury/install/perception/lib/perception/lane_costmap_node')
    assert _SIM_PROC_RE.search('python3 /ws/mercury/install/lane_memory/lib/lane_memory/lane_memory_node')
    assert _SIM_PROC_RE.search('gz sim -r -s mercury.sdf')
    assert _SIM_PROC_RE.search('/ws/mercury/install/lane_memory/lib/lane_memory/clock_throttle')
    assert _SIM_PROC_RE.search('/opt/ros/humble/lib/controller_manager/spawner joint_state_broadcaster')
    assert not _SIM_PROC_RE.search('pytest src/simulation/test/test_eval_and_scenarios.py')
    assert not _SIM_PROC_RE.search('/bin/bash -c echo hello')


def test_ablation_switches_change_behavior():
    # 1. no_keep_nearby: with K_max=1, keep_nearby protects the near low-prob segment over a far high-prob one
    def _run_keep_nearby(enable: bool) -> int:
        c = LaneMemoryCore(LaneMemoryConfig(
            policy='prob_no_influence', max_segments=1, enable_keep_nearby=enable,
            keep_nearby_dist_m=1.5, min_existence_prob=0.20,
        ))
        c.step_odometry(0.0, 0.0)
        c.update_observations([
            {'side': RIGHT, 'source': OBSERVED, 'start': (0.0, -1.0), 'end': (0.5, -1.0), 'confidence': 0.55},
            {'side': LEFT, 'source': OBSERVED, 'start': (6.0, 1.0), 'end': (6.5, 1.0), 'confidence': 0.99},
        ], now_sec=1.0)
        assert len(c.segments) == 1
        return c.segments[0].side

    assert _run_keep_nearby(True) == RIGHT
    assert _run_keep_nearby(False) == LEFT

    # 2. no_clear_view: clear-view negative evidence lowers existence_prob only when enabled
    def _run_clear_view(enable: bool) -> float:
        c = LaneMemoryCore(LaneMemoryConfig(
            policy='prob_kl_future', enable_clear_view_delete=enable,
        ))
        c.update_observations([
            {'side': RIGHT, 'source': OBSERVED, 'start': (1.0, -1.0), 'end': (1.5, -1.0), 'confidence': 0.8},
        ], now_sec=1.0)
        for t in (1.2, 1.4, 1.6):
            c.update_observations([], now_sec=t, visibility_fn=lambda _x, _y: True)
        return c.segments[0].existence_prob if c.segments else 0.0

    assert _run_clear_view(True) < _run_clear_view(False)

    # 3. no_slowdown: blind_status drops speed below 100% when blind_age > blind_timeout_sec
    c_slow = LaneMemoryCore(LaneMemoryConfig(policy='prob_kl_future', blind_timeout_sec=1.0))
    c_slow.step_odometry(0.0, 0.0)
    obs = [{'side': LEFT, 'source': OBSERVED, 'start': (0.5, 2.0), 'end': (1.5, 2.0), 'confidence': 0.9}]
    c_slow.update_observations(obs, now_sec=0.0)
    c_slow.update_observations(obs, now_sec=0.2)
    pct_slow, _, _, _, _ = c_slow.blind_status(now_sec=3.0, robot_pos=(0.0, 0.0))
    assert pct_slow < 100.0

    # 4. no_cmd_check: filter_safe_cmd modifies a risky command heading into a lane boundary
    segs = [{'side': RIGHT, 'start': (0.0, -0.35), 'end': (2.0, -0.35), 'prob': 0.99, 'sigma': 0.05}]
    vx, wz, modified, risk = filter_safe_cmd(0.12, -0.15, 0.0, 0.0, 0.0, segs, risk_threshold=0.45)
    assert modified and risk <= 0.45 or (vx, wz) != (0.12, -0.15)


def test_continuous_seed_jitter_and_t1_start_pose():
    jitters, t5s, t6s, t8s = [], [], [], []
    for s in range(100, 110):
        fake = SimpleNamespace(_seed=s)
        LaneFaultNode._sample_seed_jitter(fake)
        assert -0.24 <= fake._jitter <= 0.24
        assert 0.0 <= fake._t5_phase <= 1.05
        assert -0.15 <= fake._t6_fx_off <= 0.15
        assert 0.0 <= fake._t8_phase <= 2.0 * 3.1416
        jitters.append(fake._jitter)
        t5s.append(fake._t5_phase)
        t6s.append(fake._t6_fx_off)
        t8s.append(fake._t8_phase)
    # Continuous randomness => all 10 seeds produce distinct values (no mod-5/mod-3/mod-7 repeats)
    assert len(set(jitters)) == 10
    assert len(set(t5s)) == 10
    assert len(set(t6s)) == 10
    assert len(set(t8s)) == 10

    # T1 start pose perturbed deterministically; other scenarios unchanged
    p0 = scenario_start_pose('T1', 100)
    p1 = scenario_start_pose('T1', 101)
    assert p0 == scenario_start_pose('T1', 100)
    assert p0 != p1
    assert abs(p0[0]) <= 0.15 and abs(p0[1]) <= 0.15 and abs(p0[2]) <= 0.08
    assert scenario_start_pose('T2B', 100) == scenario_start_pose('T2B', 101)


def test_balanced_order_episode_logs_and_kmax_diag(tmp_path):
    pols = ['fixed', 'path_distance', 'prob_no_influence', 'prob_kl_future']
    o1 = balanced_policy_order(pols, 100)
    o2 = balanced_policy_order(pols, 101)
    assert sorted(o1) == sorted(pols)
    assert o1 == balanced_policy_order(pols, 100)
    assert o1 != o2 or o1 != balanced_policy_order(pols, 102)

    p1 = save_episode_log(str(tmp_path / 'logs'), 'ep', 'warn 1', ['[DEBUG] a'])
    p2 = save_episode_log(str(tmp_path / 'logs'), 'ep', 'warn 2', [])
    assert p1.endswith('_a1.log') and p2.endswith('_a2.log')
    assert '[DEBUG] a' in open(p1).read() and 'warn 2' in open(p2).read()

    # K_max diag tracks pre-eviction count and D_future vs prob_no_influence diff
    core = LaneMemoryCore(LaneMemoryConfig(policy='prob_kl_future', max_segments=2))
    core.step_odometry(0.0, 0.0)
    core.update_observations([
        {'side': RIGHT, 'source': OBSERVED, 'start': (5.0, -2.5), 'end': (5.5, -2.5), 'confidence': 0.55},
        {'side': LEFT, 'source': OBSERVED, 'start': (6.0, 2.5), 'end': (6.5, 2.5), 'confidence': 0.99},
    ], now_sec=1.0)
    right_id = next(s.id for s in core.segments if s.side == RIGHT)
    core.update_influence({right_id: 0.0}, {right_id: 10.0})
    core.cfg.max_segments = 1
    core.prune(now_sec=1.0)
    assert len(core.segments) == 1
    assert core.segments[0].id == right_id
    assert core.max_pre_kmax_count == 2
    assert core.eviction_events == 1
    assert core.max_dfut_vs_noinf_changed == 1
    assert core.dfut_vs_noinf_events == 1


def test_startup_retries_and_no_retry_on_exhaustion():
    # Succeeds on 3rd attempt (initial + 2 retries), calling cleanup after each failure
    attempts, cleanups, logs = [], [], []
    def _start_ok_on_3(a):
        attempts.append(a)
        if a < 3:
            raise RuntimeError(f'timeout {a}')
        return f'handle_{a}'

    handle, used = start_sim_with_retries(
        _start_ok_on_3, lambda: cleanups.append(1), max_retries=2, log_fn=logs.append,
    )
    assert handle == 'handle_3' and used == 3
    assert attempts == [1, 2, 3] and len(cleanups) == 2
    assert any('STARTUP OK' in m for m in logs)

    # Exhausts at exactly 3 attempts (never loops forever)
    attempts2, cleanups2 = [], []
    with pytest.raises(RuntimeError, match='after 3 attempts'):
        start_sim_with_retries(
            lambda a: (attempts2.append(a), (_ for _ in ()).throw(RuntimeError('boom')))[1],
            lambda: cleanups2.append(1),
            max_retries=2,
        )
    assert attempts2 == [1, 2, 3] and len(cleanups2) == 3
