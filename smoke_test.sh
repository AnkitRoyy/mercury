#!/usr/bin/env bash
set -eo pipefail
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
  --fresh-sim \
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
print(f"{'policy':<18} {'scen':<5} {'done':>4} {'spd':>6} {'gt_d':>6} {'ekf_e':>6} {'miss%':>6} {'p95_ms':>7} {'faults':<20} {'status'}")
print("-" * 102)

expected = 18
reasons = []
if eval_rc != 0:
    reasons.append(f"eval_harness exited {eval_rc}")
if len(rows) != expected:
    reasons.append(f"expected {expected} rows, got {len(rows)}")

def _note_kv(notes: str) -> dict:
    out = {}
    for part in (notes or "").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k] = v
    return out

real_done = 0
t2b_occ = 0
t10_all_faults = 0
for r in rows:
    pol = r.get("policy", "")
    sc = r.get("scenario", "")
    done = r.get("completed", "")
    spd_s = r.get("avg_speed_mps", "")
    miss_s = r.get("missed_deadlines_pct", "")
    p95_s = r.get("critic_ms_p95", "")
    notes = r.get("notes", "")
    kv = _note_kv(notes)
    faults = kv.get("faults_seen", "none")
    gt_d_s = kv.get("gt_goal_d", "na")
    ekf_e_s = kv.get("ekf_err_max", "na")
    sim_dt_s = kv.get("sim_dt", "na")
    row_fail = []
    if ";crash=" in notes or not miss_s or not p95_s:
        row_fail.append("crash/missing")
    else:
        try:
            miss = float(miss_s)
            p95 = float(p95_s)
            spd = float(spd_s) if spd_s else 0.0
            gt_d = float(gt_d_s) if gt_d_s != "na" else 999.0
            ekf_e = float(ekf_e_s) if ekf_e_s != "na" else 0.0
            sim_dt = float(sim_dt_s) if sim_dt_s != "na" else 0.0
            if miss >= 1.0:
                row_fail.append(f"miss>={miss:.2f}%")
            if p95 >= 10.0:
                row_fail.append(f"p95>={p95:.2f}ms")
            if kv.get("false_success") == "1":
                row_fail.append(f"false_success(gt_d={gt_d:.2f}m)")
            if done == "1":
                real_done += 1
                if gt_d > 1.0:
                    row_fail.append(f"gt_d={gt_d:.2f}m>1")
                if sim_dt < 2.0 or spd < 0.03:
                    row_fail.append(f"instant/zero_spd({sim_dt:.1f}s,{spd:.3f})")
            if sc == "T1":
                if done != "1" or spd < 0.05 or gt_d > 1.0:
                    row_fail.append("T1_must_complete")
            if sc == "T2B" and "occlude_right" in faults:
                t2b_occ += 1
            if sc == "T10" and all(k in faults for k in ("blackout", "clutter", "fake")):
                t10_all_faults += 1
            if done == "1" and ekf_e > 0.50:
                row_fail.append(f"ekf_err={ekf_e:.2f}m")
            reset_s = kv.get("reset_err", "")
            if "/" in reset_s:
                rg, re_ = reset_s.split("/", 1)
                if rg != "nan" and float(rg) > 0.20 or re_ != "nan" and float(re_) > 0.20:
                    row_fail.append(f"reset_err={reset_s}")
        except ValueError:
            row_fail.append("parse_err")
    if row_fail:
        reasons.append(f"{pol}_{sc}: {','.join(row_fail)}")
    print(f"{pol:<18} {sc:<5} {done:>4} {spd_s:>6} {gt_d_s:>6} {ekf_e_s:>6} {miss_s:>6} {p95_s:>7} {faults:<20} {'FAIL(' + ','.join(row_fail) + ')' if row_fail else 'OK'}")

if len(rows) == expected:
    if real_done < 12:
        reasons.append(f"real completions too low: {real_done}/{expected} (need >=12)")
    if t2b_occ < 5:
        reasons.append(f"T2B occlude_right coverage too low: {t2b_occ}/6 (need >=5)")
    if t10_all_faults < 4:
        reasons.append(f"T10 full fault coverage too low: {t10_all_faults}/6 (need >=4)")

verdict = "PASS" if not reasons else "FAIL"
print("-" * 102)
print(f"Real completions: {real_done}/{len(rows)} | T2B occlude_right: {t2b_occ}/6 | T10 blackout+clutter+fake: {t10_all_faults}/6")
print(f"VERDICT: {verdict}")
for msg in reasons:
    print(f"  - {msg}")
sys.exit(0 if verdict == "PASS" else 1)
PY
