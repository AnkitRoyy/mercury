#!/usr/bin/env bash
set -eo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"
source /opt/ros/humble/setup.bash
source "$REPO_ROOT/install/setup.bash"

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/eval_out/smoke_${STAMP}}"
CSV="$OUT_DIR/smoke.csv"
mkdir -p "$OUT_DIR/logs"

POLICIES="fixed,fixed_long,path_distance,prob_no_influence,prob_kl_now,prob_kl_future"
SCENS="T1,T2B,T10"

echo "=== UNIT TESTS ==="
colcon test --packages-select lane_memory
colcon test-result --all --verbose
python3 -m pytest src/simulation/test/test_eval_and_scenarios.py -v

echo "=== SMOKE TEST: T1,T2B,T10 x 6 methods, seed 0 (18 runs, balanced) ==="
EVAL_RC=0
ros2 run simulation eval_harness \
  --policies "$POLICIES" \
  --scenarios "$SCENS" \
  --seeds 0 \
  --balanced \
  --ep-log-dir "$OUT_DIR/logs" \
  --out "$CSV" || EVAL_RC=$?

python3 - "$CSV" "$EVAL_RC" << 'PY'
import csv, os, subprocess, sys

csv_path, eval_rc = sys.argv[1], int(sys.argv[2])
cpu_model = "unknown"
try:
    for line in open("/proc/cpuinfo"):
        if line.startswith("model name"):
            cpu_model = line.split(":", 1)[1].strip()
            break
except Exception:
    pass
load_str = " ".join(f"{x:.2f}" for x in os.getloadavg())

rows = []
if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
    with open(csv_path, "r", newline="") as f:
        rows = list(csv.DictReader(f))

print("\n=== SMOKE TEST SUMMARY ===")
print(f"CPU: {cpu_model}")
print(f"Load avg (1/5/15m): {load_str}")
print(f"Output CSV: {csv_path}")
print(f"{'policy':<18} {'scen':<5} {'done':>4} {'cross':>5} {'miss%':>7} {'rtf':>6} {'p95_ms':>7} {'commit':<8} {'status'}")
print("-" * 78)

expected = 18
reasons = []
if eval_rc != 0:
    reasons.append(f"eval_harness exited {eval_rc}")
if len(rows) != expected:
    reasons.append(f"expected {expected} rows, got {len(rows)}")

for r in rows:
    pol = r.get("policy", "")
    sc = r.get("scenario", "")
    done = r.get("completed", "")
    cross = r.get("crossings", "")
    miss_s = r.get("missed_deadlines_pct", "")
    rtf_s = r.get("real_time_factor", "")
    p95_s = r.get("critic_ms_p95", "")
    commit = r.get("commit", "")
    notes = r.get("notes", "")
    row_fail = []
    if ";crash=" in notes or not miss_s or not p95_s:
        row_fail.append("crash/missing")
    else:
        try:
            miss = float(miss_s)
            p95 = float(p95_s)
            if miss >= 1.0:
                row_fail.append(f"miss>={miss:.2f}%")
            if p95 >= 10.0:
                row_fail.append(f"p95>={p95:.2f}ms")
        except ValueError:
            row_fail.append("parse_err")
    if row_fail:
        reasons.append(f"{pol}_{sc}: {','.join(row_fail)}")
    print(f"{pol:<18} {sc:<5} {done:>4} {cross:>5} {miss_s:>7} {rtf_s:>6} {p95_s:>7} {commit:<8} {'FAIL(' + ','.join(row_fail) + ')' if row_fail else 'OK'}")

verdict = "PASS" if not reasons else "FAIL"
print("-" * 78)
print(f"VERDICT: {verdict}")
for msg in reasons:
    print(f"  - {msg}")
sys.exit(0 if verdict == "PASS" else 1)
PY
