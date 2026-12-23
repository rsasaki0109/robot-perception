#!/usr/bin/env bash
# Builds the ROS 2 package with colcon, starts it with its launch file as a user
# would, and waits for its first /diagnostics message.
#
# usage: ros_launch_check.sh <factor-tracker binary> <empty workspace directory>
# Needs a sourced ROS 2 and colcon.
set -eo pipefail
engine=$(realpath "$1")
workspace=$2
package=$(realpath "$(dirname "$0")/../../ros2/factor_tracker_ros")

mkdir -p "$workspace/src"
ln -sfn "$package" "$workspace/src/factor_tracker_ros"
cd "$workspace"
colcon build --packages-select factor_tracker_ros
source install/setup.bash

# Job control: without it a background process ignores the SIGINT below.
set -m
ros2 launch factor_tracker_ros tracker.launch.py "engine_executable:=$engine" > launch.log 2>&1 &
launch=$!
set +m
trap 'kill -KILL -- -$launch 2>/dev/null || true; cat launch.log' EXIT
timeout 30 ros2 topic echo --no-daemon --once /diagnostics diagnostic_msgs/msg/DiagnosticArray | tee diagnostics.txt
grep -q "factor_tracker_node: tracking" diagnostics.txt
# Nothing is published to it, and it must say so rather than "ok".
grep -q "no tracking output yet\|no detections" diagnostics.txt

# Ctrl-C ends the node and its engine.
kill -INT -- "-$launch"
for _ in $(seq 20); do
    if ! kill -0 -- "-$launch" 2>/dev/null; then
        if grep -q "Traceback\|process has died" launch.log; then
            echo "the node did not stop cleanly"
            exit 1
        fi
        echo "stopped"
        exit 0
    fi
    sleep 0.5
done
echo "still running 10 s after Ctrl-C"
exit 1
