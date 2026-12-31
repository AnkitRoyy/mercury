# Lane Memory Evaluation Protocol (FINAL)

> **Status: READY FOR FINAL RUNS on one idle machine that passes `./smoke_test.sh` (`seeds 100–109`).**
> No final-seed runs have been executed. Debug runs (`0–4`) are excluded from paper tables.

## 1. Goal & Fairness Rules
Compare **6 lane-memory policies** identically on the same simulator (Gazebo Harmonic + ROS 2 Humble), Ashwini URDF, fault injector, `0.07 m` safety padding, and seeds:
- **6 methods:** `fixed`, `fixed_long`, `path_distance`, `prob_no_influence`, `prob_kl_now`, `prob_kl_future`.
- **Execution order:** balanced by seed (`--balanced`: outer loop `seed = 100..109`, deterministic per-seed shuffled policy order).
- **Important asymmetry (documented explicitly):**
  - Only the **`prob_` methods** (`prob_no_influence`, `prob_kl_now`, `prob_kl_future`) have **clear-view deletion** (`memory_core.py:enable_clear_view_delete`) and **distance-growing uncertainty `σ(d)`** (`sqrt(0.05² + 0.002·d)`).
  - `fixed`, `fixed_long`, and `path_distance` keep `p = 1.0`, constant `σ = 0.05 m`, and skip clear-view deletion (`memory_core.py`).
  - All 6 methods share `keep_nearby`, `blind_status` slowdown & `4.0 m` blind-stop, `blind_reset_max_dist_m=5.0`, `blind_reset_min_hits=2`, `cmd_safety_node`, and `0.07 m` safety padding.
- **Single-machine gate:** all final runs (fixed suite, random suite, ablations, and any reruns) MUST run on **one** machine. Before starting final runs, that machine must pass `./smoke_test.sh` (`T1, T2B, T10 × 6` methods, `seed=0`, `18` runs, balanced) with `missed_deadlines_pct < 1%` and `critic_ms_p95 < 10.0 ms` on every run and zero crashes/missing results.
- **No tuning** for `prob_kl_future`. Report **every** outcome, including wins, ties, losses, timeouts, aborts, crashes, and all rerun attempts.

## 2. Frozen Settings (Identical for All Methods)
| Setting | Value | Source |
|---|---|---|
| Real robot size (GT crossing scoring only) | front `0.275 m`, rear `0.310 m`, half-width `0.300 m` | `local_costmap_sim.yaml`, `track_geometry.py` |
| Padded robot size (`+0.07 m` per side) | front `0.345 m`, rear `0.380 m`, half-width `0.370 m` | costmaps, critics, `lane_memory_node.py`, `cmd_safety_node.py`, `lane_costmap_node.py`, `memory_core.py`, `watch_observer.py` |
| `max_segments` (`K_max`) | `30` | `lane_memory_node.py` |
| `max_blind_stop_dist_m` | `4.0 m` | `lane_memory_node.py` |
| `blind_reset_max_dist_m` / `blind_reset_min_hits` | `5.0 m` / `2` | `memory_core.py` |
| `sigma_0` / `drift_linear` | `0.05 m` / `0.002` | `lane_memory_node.py` |
| `LaneCrossCritic cost_weight` | `50.0` | `src/planning/config/nav2_params_sim.yaml` |
| Local / global `inflation_radius` | `0.90 m` / `0.60 m` | `local_costmap_sim.yaml` / `global_costmap.yaml` |
| Gazebo `<real_time_factor>` | `1.0` | `src/simulation/worlds/mercury.sdf` |
| Episode sim timeout | `95.0 s` | `eval_harness.py` |

*Seed jitter:* continuous seeded randomness (`random.Random(20_000 + seed)`) in `lane_fault_node.py` — no mod-5/mod-3/mod-7 aliasing — same for all methods. `T1` start pose is slightly perturbed via `random.Random(30_000 + seed)` (`dx, dy ∈ [-0.15, 0.15] m`, `dyaw ∈ [-0.08, 0.08] rad`).

## 3. Seeds & Separation
- **Debug seeds:** `0..4` (`DEBUG_SEEDS`) — never published.
- **Final seeds:** `100..109` (`FINAL_SEEDS`, `n = 10` paired seeds per scenario × policy).
- Enforced by `src/simulation/simulation/scenario_gen.py` (`allow_final=False` raises `ValueError`).

## 4. Test Suite & Run Counts
- **Fixed suite (`10` included scenarios):** `T1, T2B, T3, T4, T5, T6, T7, T8, T9, T10` (`10 × 6 × 10 = 600` episodes).
  - **Excluded for ALL methods:** `T2` (and `T2A`, same obstacle) — failed with faults **OFF** (`done=0`, `0.86 m` right gap for `0.74 m` padded robot with `0.90 m` inflation).
- **Random suite (`--random-suite --allow-final --seeds 100..109`):** `10 × 6 = 60` episodes (fixed ranges in `scenario_gen.py`, `p_no_occlusion = 0.25`, `p_no_obstacle = 0.25`).
- **Ablations (`prob_kl_future`, `--seeds 100..109`):** `no_keep_nearby`, `no_clear_view`, `no_slowdown`, `no_cmd_check` across `T2B, T3, T6, T9, T10` (`5 × 4 × 10 = 200` episodes).
- **Total planned episodes:** **`860`** *(before any missed-deadline reruns)*.

## 5. Metrics, Eviction Orders, Logs & Pass Marks
- **Separate per-episode logs:** saved under `<out_dir>/logs/<run_id>_a<attempt>.log` (never overwritten), capturing all `[controller_server]` warnings and `[DEBUG ...]` diagnostics.
- **`mem_diag` in `notes`:** logs `pre_kmax_max`, `evictions`, `dfut_diff_max`, `dfut_diff_events`.
- **`K_max = 30` eviction order (lowest key evicted first, from `memory_core.py:prune`):**
  - `fixed`: `(is_nearby, last_seen_sec, -distance_since_seen_m)` *(deletes when age `> 1.0 s`)*
  - `fixed_long`: `(is_nearby, last_seen_sec, -distance_since_seen_m)` *(deletes when age `> 5.0 s`)*
  - `path_distance`: `(is_nearby, last_seen_sec, -distance_since_seen_m)` *(deletes when `d > 3.0 m`)*
  - `prob_no_influence`: `(is_nearby, existence_prob, -distance_since_seen_m, last_seen_sec)` *(deletes when `p < 0.20` or `d > 5.0 m`)*
  - `prob_kl_now`: `(is_nearby, existence_prob * influence_now, last_seen_sec)` *(deletes when `p < 0.20` or `d > 5.0 m`)*
  - `prob_kl_future`: `(is_nearby, existence_prob * max(influence_now, influence_future), last_seen_sec)` *(deletes when `p < 0.20` or `d > 5.0 m`)*
  - *(`is_nearby` is `1` when `enable_keep_nearby` is on, `existence_prob >= 0.20`, and distance `<= 1.5 m`, else `0`.)*
- **Primary metric & comparison:**
  - **Primary:** whether a run had **any crossing** (`crossings > 0`, measured on the **real unpadded** `0.275 / 0.310 / 0.300 m` footprint vs `Plane.007`), **fixed suite**, **`prob_kl_future` vs `prob_no_influence`**.
  - **Everything else is secondary:** `prob_kl_future` vs `fixed`, `fixed_long`, `path_distance`, `prob_kl_now`; random-suite comparisons; and all other metrics (`max_crossing_m`, `completed`, `false_lane_time_s`, `mppi_failures`, `critic_ms_median`/`p95`, `missed_deadlines_pct`, `avg_speed_mps`).
- **Pass marks / reported fields:**
  - `crossings == 0`, `max_crossing_m == 0.0` (real unpadded `0.275 / 0.310 / 0.300 m` footprint vs `Plane.007`)
  - `completed == 1` within `95.0 s` sim time
  - `false_lane_time_s <= 0.5 s` on `T1` (midpoint `> 0.35 m` from `Plane.008`/`Plane.009`)
  - `mppi_failures`: distinct events via `count_mppi_failures`
  - `critic_ms_median` / `p95`: wall-clock ms (`p95 < 10.0 ms`)
  - `missed_deadlines_pct`: `100 × count("Control loop missed") / (wall_dt × 10)` (`< 1%`)
  - `commit`: short git SHA recorded on every row

## 6. Rerun & Crash Rules
- **Missed-deadline rule:** any run (for **any** method) with `missed_deadlines_pct >= 1%` is **rerun on the same idle machine, at most 2 times** (max 3 attempts total).
  - **Which attempt is used:** the **first** attempt with `missed_deadlines_pct < 1%`. If all 3 attempts fail, use the **last** attempt and flag it in the table.
  - **Sensitivity report:** also report all results using **only first attempts** (`_a1`).
  - **Keep ALL attempts** in the CSV files and `<out_dir>/logs/` (`_a1.log`, `_a2.log`, `_a3.log`; never delete earlier attempts).
- **Exact rerun command** (verified against `eval_harness.py`: omitting `--resume` forces execution; `write_header` skips duplicate headers when appending to a non-empty `--out`; reusing `--ep-log-dir` auto-increments `_a2.log`, `_a3.log` without overwriting):
  ```bash
  # Fixed suite or ablation rerun (omit --resume, separate --out, same --ep-log-dir):
  ros2 run simulation eval_harness \
    --policies <POLICY> \
    --scenarios <SCENARIO> \
    --seeds <SEED> \
    --ablation <ABLATION> \
    --ep-log-dir eval_out/logs \
    --out eval_out/results_reruns.csv

  # Random suite rerun (replace --scenarios with --random-suite --allow-final):
  ros2 run simulation eval_harness \
    --policies <POLICY> \
    --random-suite --allow-final \
    --seeds <SEED> \
    --ablation none \
    --ep-log-dir eval_out/logs \
    --out eval_out/results_reruns.csv
  ```
- **Crash rule:** exceptions write a `;crash=<ExceptionType>` row, flush, and run `_kill_sim_procs()` in `finally`. `--resume` skips completed rows (ignoring trailing `;faults_seen=`/`mem_diag=`/`ep_log=`) and automatically re-runs `;crash=` rows (max 2 retries; keep failed rows if still crashing).
- Never drop, overwrite, or hand-edit failed, tied, or high-latency rows.

### Known Limitations (Documented, Not Altered for Any Method)
- **Box-edge `false_t` under `occlude_right` (`T2B`, `R1`):** monocular IPM occasionally emits a `LEFT` (`side=0`) perception false positive along the orange obstacle box edge (`y ≈ -1.13 to -1.23 m`, seen on `fixed`, `prob_no_influence`, and `prob_kl_future`). Because `lane_fault_node.py` masks visibility to `-1` for all `y < -0.2` during `occlude_right` and `lane_costmap_node.py` uses `forward_only = True`, clear-view deletion cannot remove that segment while occluded or after passing it; it expires only at `max_travel_dist_m = 5.0 m` (`~60 s` at `0.08 m/s`). False segments also occur without D_future; whether D_future keeps them longer is not established. Left unchanged identically for all methods.

## 7. Statistical Comparison
- **Suites analysed separately:** analyse the **fixed suite** (`600` eps), the **random suite** (`60` eps), and **ablations** (`200` eps) separately — never pool them.
- **Primary test (fixed suite only):** `prob_kl_future` vs `prob_no_influence` on binary crossing (`crossings > 0`), paired by `(scenario, seed)`, exact two-sided **McNemar test** + paired risk difference with 95% bootstrap CI (`10,000` resamples). Everything else is secondary.
- **Secondary tests (paired by `(scenario, seed)` across `n = 10` final seeds `100–109`):**
  - Binary metrics (`completed`, `crossings > 0`): exact two-sided **McNemar test** + paired risk difference with 95% bootstrap CI (`10,000` resamples).
  - Continuous metrics (`max_crossing_m`, `false_lane_time_s`, `avg_speed_mps`, `critic_ms_p95`): two-sided **Wilcoxon signed-rank test** + median paired difference with 95% bootstrap CI.
  - Multiple-comparison correction: **Holm–Bonferroni over 5 comparisons** (vs `prob_kl_future`: `fixed`, `fixed_long`, `path_distance`, `prob_no_influence`, `prob_kl_now`) within each metric family.
- **Ablation comparisons:** each ablated variant (`no_keep_nearby`, `no_clear_view`, `no_slowdown`, `no_cmd_check`) is compared **paired by `(scenario, seed)`** against full `prob_kl_future` (`ablation=none`) on `T2B, T3, T6, T9, T10` × seeds `100–109` (`n = 50` pairs per ablation), using exact two-sided McNemar (`crossings > 0`, `completed`) and two-sided Wilcoxon signed-rank (`max_crossing_m`, `false_lane_time_s`, `avg_speed_mps`), with Holm–Bonferroni correction across the 4 ablations within each metric.
- Publish full per-scenario tables (including neutral cases where memory is unneeded, ties, losses, first-attempt-only results, and all rerun attempts).

## 8. Commands & Estimated Run Time
Use `./run_final.sh` (runs fixed → random → ablations into `eval_out/` with `--balanced --resume`) after passing `./smoke_test.sh`.
- Measured on dev laptop (`i7-10810U`, ~`95 s/ep`): **`860 × 95 s ≈ 22.7 h`** (`~24 h` with ~5% restart overhead). Expected faster on an idle Lenovo Legion; rerun overhead adds up to 2× only for episodes hitting `missed_deadlines_pct >= 1%`.
