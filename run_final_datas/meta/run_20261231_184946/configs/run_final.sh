#!/usr/bin/env bash
set -o pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"
source /opt/ros/humble/setup.bash
if [ -f "$HOME/gz_control_ws/install/setup.bash" ]; then
  source "$HOME/gz_control_ws/install/setup.bash"
fi
source "$REPO_ROOT/install/setup.bash"

if [ -z "${__EGL_VENDOR_LIBRARY_FILENAMES:-}" ] && [ -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ]; then
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
  export __NV_PRIME_RENDER_OFFLOAD=1
  export __GLX_VENDOR_LIBRARY_NAME=nvidia
fi

OUT_DIR="${OUT_DIR:-$REPO_ROOT/run_final_datas}"
LOG_DIR="$OUT_DIR/logs"
ROS_LOG_DIR="$LOG_DIR/ros"
TRACE_DIR="$OUT_DIR/traces"
META_DIR="$OUT_DIR/meta"
SIM_LOG="$LOG_DIR/sim_latest.log"
STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_META_DIR="$META_DIR/run_${STAMP}"
mkdir -p "$LOG_DIR" "$ROS_LOG_DIR" "$TRACE_DIR" "$RUN_META_DIR/configs"
export ROS_LOG_DIR

exec > >(tee -a "$LOG_DIR/run_final_console.log") 2>&1

save_meta_snapshot() {
  {
    echo "timestamp=$(date --iso-8601=seconds)"
    echo "hostname=$(hostname)"
    echo "kernel=$(uname -a)"
    echo "python=$(python3 --version 2>&1)"
    echo "ros_distro=${ROS_DISTRO:-unknown}"
    echo "gz_version=$(gz sim --version 2>&1 | head -n 1 || true)"
    echo "--- /etc/os-release ---"
    cat /etc/os-release 2>/dev/null || true
    echo "--- lscpu ---"
    lscpu 2>/dev/null || true
    echo "--- free -h ---"
    free -h 2>/dev/null || true
    echo "--- df -h ---"
    df -h "$OUT_DIR" 2>/dev/null || true
    echo "--- nvidia-smi ---"
    nvidia-smi 2>/dev/null || echo "nvidia-smi not available"
  } > "$RUN_META_DIR/system_info.txt"

  env | grep -E '^(ROS_|GZ_|IGN_|__EGL|__NV|__GLX|AMENT_|COLCON_|RMW_|FASTRTPS|CYCLONE|PYTHONPATH|LD_LIBRARY_PATH|PATH)' | sort > "$RUN_META_DIR/env_snapshot.txt" || true

  git rev-parse HEAD > "$RUN_META_DIR/git_head.txt" 2>/dev/null || true
  git log -n 10 --oneline > "$RUN_META_DIR/git_log.txt" 2>/dev/null || true
  git status -s > "$RUN_META_DIR/git_status.txt" 2>/dev/null || true
  git diff > "$RUN_META_DIR/git_diff.patch" 2>/dev/null || true
  git ls-files --others --exclude-standard > "$RUN_META_DIR/untracked_files.txt" 2>/dev/null || true
  colcon list > "$RUN_META_DIR/colcon_list.txt" 2>/dev/null || true

  for f in run_final.sh evaluation_protocol.md lane_memory_derivations.md; do
    [ -f "$f" ] && cp --parents "$f" "$RUN_META_DIR/configs/" || true
  done
  while IFS= read -r -d '' cfg; do
    cp --parents "$cfg" "$RUN_META_DIR/configs/" || true
  done < <(find src -maxdepth 3 \( -name "*.yaml" -o -name "*.yml" \) ! -path "*/rplidar_ros/*" -print0 2>/dev/null)
  for f in \
    src/lane_memory/lane_memory/memory_core.py \
    src/simulation/simulation/lane_fault_node.py \
    src/simulation/simulation/scenario_gen.py \
    src/simulation/simulation/track_geometry.py \
    src/simulation/simulation/eval_harness.py; do
    [ -f "$f" ] && cp --parents "$f" "$RUN_META_DIR/configs/" || true
  done
  (cd "$RUN_META_DIR" && find . -type f ! -name sha256sums.txt -print0 | sort -z | xargs -0 sha256sum > sha256sums.txt) || true
}

save_meta_snapshot

CORE_POLICIES="fixed,path_distance,prob_no_influence,prob_kl_future"
DEFERRED_POLICIES="fixed_long,prob_kl_now"
FIXED_SCENS="T1,T2B,T3,T4,T5,T6,T7,T8,T9,T10"
ABL_SCENS="T2B,T3,T6,T9,T10"
FINAL_SEEDS="100..109"
FAILED_STEPS=()

run_step() {
  local label="$1"
  shift
  echo "=== $label ==="
  if ! "$@"; then
    echo "[STEP FAILED] $label (continuing with remaining steps)"
    FAILED_STEPS+=("$label")
  fi
}

echo "=== Output dir: $OUT_DIR (logs: $LOG_DIR, traces: $TRACE_DIR, meta: $RUN_META_DIR, ros: $ROS_LOG_DIR) ==="

# Priority group first (4 core methods + 4 ablations = 640 eps)
run_step "1/5 CORE FIXED SUITE (10 x 4 x 10 = 400 eps, balanced by seed)" \
  ros2 run simulation eval_harness \
    --policies "$CORE_POLICIES" \
    --scenarios "$FIXED_SCENS" \
    --seeds "$FINAL_SEEDS" \
    --balanced \
    --fresh-sim \
    --resume \
    --ep-log-dir "$LOG_DIR" \
    --sim-log "$SIM_LOG" \
    --trace-dir "$TRACE_DIR" \
    --out "$OUT_DIR/results_final_fixed.csv"

run_step "2/5 CORE RANDOM SUITE (10 x 4 = 40 eps, balanced by seed)" \
  ros2 run simulation eval_harness \
    --policies "$CORE_POLICIES" \
    --random-suite \
    --allow-final \
    --seeds "$FINAL_SEEDS" \
    --balanced \
    --fresh-sim \
    --resume \
    --ep-log-dir "$LOG_DIR" \
    --sim-log "$SIM_LOG" \
    --trace-dir "$TRACE_DIR" \
    --out "$OUT_DIR/results_final_random.csv"

for abl in no_keep_nearby no_clear_view no_slowdown no_cmd_check; do
  run_step "3/5 ABLATION $abl (5 x 10 = 50 eps, prob_kl_future)" \
    ros2 run simulation eval_harness \
      --policies prob_kl_future \
      --scenarios "$ABL_SCENS" \
      --seeds "$FINAL_SEEDS" \
      --ablation "$abl" \
      --fresh-sim \
      --resume \
      --ep-log-dir "$LOG_DIR" \
      --sim-log "$SIM_LOG" \
      --trace-dir "$TRACE_DIR" \
      --out "$OUT_DIR/results_final_ablations.csv"
done

# Deferred methods last (fixed_long, prob_kl_now = 220 eps; appended to the same CSVs via --resume)
for pol in fixed_long prob_kl_now; do
  run_step "4/5 DEFERRED FIXED SUITE ($pol, 10 x 10 = 100 eps)" \
    ros2 run simulation eval_harness \
      --policies "$pol" \
      --scenarios "$FIXED_SCENS" \
      --seeds "$FINAL_SEEDS" \
      --balanced \
      --fresh-sim \
      --resume \
      --ep-log-dir "$LOG_DIR" \
      --sim-log "$SIM_LOG" \
      --trace-dir "$TRACE_DIR" \
      --out "$OUT_DIR/results_final_fixed.csv"

  run_step "5/5 DEFERRED RANDOM SUITE ($pol, 10 eps)" \
    ros2 run simulation eval_harness \
      --policies "$pol" \
      --random-suite \
      --allow-final \
      --seeds "$FINAL_SEEDS" \
      --balanced \
      --fresh-sim \
      --resume \
      --ep-log-dir "$LOG_DIR" \
      --sim-log "$SIM_LOG" \
      --trace-dir "$TRACE_DIR" \
      --out "$OUT_DIR/results_final_random.csv"
done

echo "=== DONE (860 planned episodes: 640 core+ablations, 220 deferred) ==="
sha256sum "$OUT_DIR"/*.csv > "$META_DIR/data_sha256sums.txt" 2>/dev/null || true
ls -lh "$OUT_DIR"/*.csv 2>/dev/null || true
if [ "${#FAILED_STEPS[@]}" -gt 0 ]; then
  echo "FAILED STEPS (${#FAILED_STEPS[@]}):"
  printf '  - %s\n' "${FAILED_STEPS[@]}"
  exit 1
fi
