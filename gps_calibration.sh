#!/usr/bin/env bash

# Run with bringup up and the robot parked on START, facing along the lane.
# Averages /gps, asks for the heading and writes the datum into navsat_real.yaml.
# Usage: bash gps_calibration.sh [seconds]     (asks for the time if not given)

set -e

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DURATION="${1:-}"
CONFIG="$REPO_DIR/src/localization/config/navsat_real.yaml"
GPS_LOG="$HOME/gps_log.txt"
GPS_FILTERED="$HOME/gps_filtered.txt"
AVG_SCRIPT="$REPO_DIR/avg_coords.py"

if [ "$(grep -cE '^[[:space:]]*datum:[[:space:]]*\[' "$CONFIG")" != "1" ]; then
    echo "Expected exactly one 'datum: [...]' line in $CONFIG"
    exit 1
fi

echo "Checking GPS fix..."
timeout 15 ros2 topic echo /gps --once || echo "No message on /gps. Is bringup running?"

read -p "Does status show 0 or greater? (y/n): " ans

if [[ "$ans" != "y" ]]; then
    echo "GPS has no fix. Move outside and try again."
    exit 1
fi

while ! [[ "$DURATION" =~ ^[0-9]{1,5}$ ]] || (( 10#$DURATION < 10 )); do
    [ -n "$DURATION" ] && echo "Time must be a whole number of seconds, 10 or more."
    read -p "How many seconds to average the GPS? [100]: " DURATION
    DURATION="${DURATION:-100}"
done

echo
echo "Collecting GPS samples for $DURATION seconds, keep the robot still..."
timeout "$DURATION" ros2 topic echo /gps > "$GPS_LOG" || true

echo "Filtering FIX samples..."

awk '
/latitude:/ {lat=$2}
/longitude:/ {lon=$2}
/status:/ {getline; s=$2}
/---/{
    if(s>=0)
        print lat, lon
}
' "$GPS_LOG" > "$GPS_FILTERED"

COUNT=$(wc -l < "$GPS_FILTERED")

echo "Valid samples: $COUNT"

if [ "$COUNT" -eq 0 ]; then
    echo "No valid FIX samples found."
    exit 1
fi

echo
echo "Filtered samples:"
cat "$GPS_FILTERED"

echo
while true; do
    read -p "Enter TRUE_HEADING_DEG (0=north, 90=east, 180=south, 270=west): " TRUE_HEADING
    if python3 -c 'import sys; sys.exit(not 0 <= float(sys.argv[1]) <= 360)' "$TRUE_HEADING" 2>/dev/null; then
        break
    fi
    echo "Heading must be a number from 0 to 360."
done

YAW_OFFSET=$(python3 - <<EOF
import math
print((90-$TRUE_HEADING)*math.pi/180)
EOF
)

# call avg_coords.py ONCE, capture output, parse both values from it
AVG_OUT=$(python3 "$AVG_SCRIPT" "$GPS_FILTERED")
echo "$AVG_OUT"

LAT=$(echo "$AVG_OUT" | awk '/Average Lat/ {print $3}')
LON=$(echo "$AVG_OUT" | awk '/Average Lon/ {print $3}')

echo
echo "===================================="
echo "Calibration values:"
echo
echo "MEASURED_LAT    = $LAT"
echo "MEASURED_LON    = $LON"
echo "TRUE_HEADING    = $TRUE_HEADING"
echo "YAW_OFFSET_RAD  = $YAW_OFFSET"
echo
echo "datum: [$LAT, $LON, $YAW_OFFSET]"
echo "===================================="

# Write the new datum into the config
if ! [[ "$LAT" =~ ^-?[0-9]+\.[0-9]+$ && "$LON" =~ ^-?[0-9]+\.[0-9]+$ ]]; then
    echo "Could not compute the average position. Config NOT changed."
    exit 1
fi

OLD_DATUM=$(grep -E '^[[:space:]]*datum:[[:space:]]*\[' "$CONFIG")
sed -i -E "s/^([[:space:]]*)datum:[[:space:]]*\[[^]]*\]/\1datum: [$LAT, $LON, $YAW_OFFSET]/" "$CONFIG"

echo
echo "Updated $CONFIG"
echo "  old: $(echo $OLD_DATUM)"
echo "  new: $(echo $(grep -E '^[[:space:]]*datum:[[:space:]]*\[' "$CONFIG"))"
echo
echo "Now stop bringup and, with the robot still on START:"
echo "  colcon build --symlink-install --packages-select localization"
echo "  source install/setup.bash"
echo "  ros2 launch bringup bringup_real.launch.py"
