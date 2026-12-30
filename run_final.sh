#!/usr/bin/env bash
set -o pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"
source /opt/ros/humble/setup.bash
source "$REPO_ROOT/install/setup.bash"

OUT_DIR="${OUT_DIR:-$REPO_ROOT/eval_out}"
LOG_DIR="$OUT_DIR/logs"
mkdir -p "$LOG_DIR"

POLICIES="fixed,fixed_long,path_distance,prob_no_influence,prob_kl_now,prob_kl_future"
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

run_step "1/3 FIXED SUITE (10 x 6 x 10 = 600 eps, balanced by seed)" \
  ros2 run simulation eval_harness \
    --policies "$POLICIES" \
    --scenarios "$FIXED_SCENS" \
    --seeds "$FINAL_SEEDS" \
    --balanced \
    --resume \
    --ep-log-dir "$LOG_DIR" \
    --out "$OUT_DIR/results_final_fixed.csv"

run_step "2/3 RANDOM SUITE (10 x 6 = 60 eps, balanced by seed)" \
  ros2 run simulation eval_harness \
    --policies "$POLICIES" \
    --random-suite \
    --allow-final \
    --seeds "$FINAL_SEEDS" \
    --balanced \
    --resume \
    --ep-log-dir "$LOG_DIR" \
    --out "$OUT_DIR/results_final_random.csv"

for abl in no_keep_nearby no_clear_view no_slowdown no_cmd_check; do
  run_step "3/3 ABLATION $abl (5 x 10 = 50 eps, prob_kl_future)" \
    ros2 run simulation eval_harness \
      --policies prob_kl_future \
      --scenarios "$ABL_SCENS" \
      --seeds "$FINAL_SEEDS" \
      --ablation "$abl" \
      --resume \
      --ep-log-dir "$LOG_DIR" \
      --out "$OUT_DIR/results_final_ablations.csv"
done

echo "=== DONE (860 planned episodes) ==="
ls -lh "$OUT_DIR"/*.csv 2>/dev/null || true
if [ "${#FAILED_STEPS[@]}" -gt 0 ]; then
  echo "FAILED STEPS (${#FAILED_STEPS[@]}):"
  printf '  - %s\n' "${FAILED_STEPS[@]}"
  exit 1
fi
