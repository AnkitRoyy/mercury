#!/usr/bin/env python3
"""Average /gps while the robot stands still at the goal and print the final coordinates.

Usage (bringup running, robot parked on the END point):
    python3 get_goal_coords.py            # asks how many seconds to record
    python3 get_goal_coords.py 30         # record 30 s without asking
The result is also appended to ~/goal_coords.txt.
"""
import math
import os
import statistics
import sys
import time

try:
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import NavSatFix
except ImportError:
    sys.exit('ROS 2 is not sourced. Run: source install/setup.bash')


def ask_duration():
    """Recording time in seconds, from the command line or a prompt (Enter = 100)."""
    text = sys.argv[1] if len(sys.argv) > 1 else ''
    while True:
        if not text:
            try:
                text = input('How many seconds to average the GPS? [100]: ').strip() or '100'
            except (EOFError, KeyboardInterrupt):
                sys.exit('\nStopped, nothing saved.')
        if text.isdecimal() and int(text) >= 10:
            return int(text)
        print('Time must be a whole number of seconds, 10 or more.')
        text = ''


def main():
    duration = ask_duration()

    fixes, no_fix = [], 0

    def on_gps(msg):
        nonlocal no_fix
        if msg.status.status >= 0 and math.isfinite(msg.latitude) and math.isfinite(msg.longitude):
            fixes.append((msg.latitude, msg.longitude))
        else:
            no_fix += 1

    rclpy.init()
    node = rclpy.create_node('get_goal_coords')
    node.create_subscription(NavSatFix, '/gps', on_gps, qos_profile_sensor_data)

    print('Waiting for a GPS fix on /gps ... (keep the robot still)')
    try:
        t0 = time.monotonic()
        while not fixes:
            rclpy.spin_once(node, timeout_sec=0.5)
            if time.monotonic() - t0 > 60:
                sys.exit('No GPS fix: messages arrive but have no fix. Move to open sky and retry.' if no_fix
                         else 'No messages on /gps. Is bringup running and the GPS plugged in?')
        fixes.clear()
        no_fix = 0
        t0 = time.monotonic()
        while (left := duration - (time.monotonic() - t0)) > 0:
            rclpy.spin_once(node, timeout_sec=0.5)
            print(f'\rRecording: {max(0, left):4.0f} s left, {len(fixes)} samples ', end='', flush=True)
    except KeyboardInterrupt:
        sys.exit('\nStopped, nothing saved.')
    print()
    if len(fixes) < 5:
        sys.exit(f'Only {len(fixes)} valid samples: not enough. Check the GPS and retry.')

    lat = statistics.median(f[0] for f in fixes)
    lon = statistics.median(f[1] for f in fixes)
    m_lon = 111320.0 * math.cos(math.radians(lat))
    dists = sorted(math.hypot((a - lat) * 110900.0, (o - lon) * m_lon) for a, o in fixes)
    spread = dists[int(0.95 * (len(dists) - 1))]

    with open(os.path.expanduser('~/goal_coords.txt'), 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {lat:.8f} {lon:.8f}\n')

    print('\n=========== FINAL GOAL COORDINATES ===========')
    print(f'LAT = {lat:.8f}\nLON = {lon:.8f}')
    print(f'samples = {len(fixes)}, without fix = {no_fix}, spread (95%) = {spread:.2f} m')
    if spread > 2.0:
        print('WARNING: the position moved a lot. Wait for the GPS to settle and record again.')
    print('Saved to ~/goal_coords.txt')
    print('\nLater, from START (after calibration), send it with:')
    print(f'  ros2 run mission send_gps_goal --lat {lat:.8f} --lon {lon:.8f}')


if __name__ == '__main__':
    main()
