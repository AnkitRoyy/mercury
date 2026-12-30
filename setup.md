# Lenovo Legion Final Evaluation Setup

Copy-paste guide to reproduce the exact environment and run the final `640`-episode benchmark on a fresh Ubuntu 22.04 Lenovo Legion.

## 1. Pinned Versions (captured from dev machine)
- OS: **Ubuntu 22.04.5 LTS**
- Python: **3.10.12**
- Compiler: **gcc 11.4.0** (`x86_64`, AVX2+FMA supported for `segment_risk.hpp` fast path)
- ROS 2 Humble:
  - `ros-humble-desktop=0.10.0-1jammy.20260916.003705`
  - `ros-humble-navigation2=1.1.20-1jammy.20260916.003813`
  - `ros-humble-nav2-mppi-controller=1.1.20-1jammy.20260915.232158`
  - `ros-humble-robot-localization=3.5.5-1jammy.20261110.114902`
  - `ros-humble-slam-toolbox=2.6.10-1jammy.20260916.003050`
- Gazebo Harmonic: **Gazebo Sim 8.15.0** (`ros-humble-ros-gzharmonic`)
- Python libs:
  - `numpy==1.26.4`
  - `scipy==1.15.3`
  - `opencv-python==4.11.0.*`
  - `onnxruntime==1.23.2`
  - `pytest==6.2.5`

*(Note: legacy `src/turret_vision/launch/turret_vision.launch.py` has an unused default `/home/soap/...` path; turret vision is disabled during lane-memory evaluation.)*

## 2. Clone & Install Dependencies
```bash
git clone -b lane_memory https://github.com/ugv-dtu/mercury.git
cd mercury
sudo apt update
sudo apt install -y \
  ros-humble-desktop \
  ros-humble-navigation2 \
  ros-humble-nav2-mppi-controller \
  ros-humble-robot-localization \
  ros-humble-slam-toolbox \
  ros-humble-ros-gzharmonic \
  python3-colcon-common-extensions \
  python3-pip
pip3 install --user \
  "numpy==1.26.4" \
  "scipy==1.15.3" \
  "onnxruntime==1.23.2" \
  "pytest==6.2.5"
```

## 3. Build & Unit Tests
```bash
cd /path/to/mercury
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
colcon test --packages-select lane_memory
colcon test-result --all --verbose
pytest src/simulation/test/test_eval_and_scenarios.py -v
```

## 4. Machine Preparation (Idle Run)
1. Plug in AC power, switch Legion to **Performance** mode (`Fn+Q`).
2. Close browsers/IDEs/heavy apps so `missed_deadlines_pct` stays `< 1%`.
3. Confirm clean baseline:
   ```bash
   uptime
   ./smoke_test.sh
   ```

## 5. Run Final Evaluation (`640` episodes, seeds `100–109`)
```bash
./run_final.sh
```
Outputs (all relative to repo root, safe to resume after reboot/crash):
- `eval_out/results_final_fixed.csv` (`400` eps) + `eval_out/logs/`
- `eval_out/results_final_random.csv` (`40` eps) + `eval_out/logs/`
- `eval_out/results_final_ablations.csv` (`200` eps) + `eval_out/logs/`

If any run has `missed_deadlines_pct >= 1%`, follow `evaluation_protocol.md` §6 (rerun on idle machine, max 2 retries, keep **all** attempts and `_a1/_a2/_a3` log files).
