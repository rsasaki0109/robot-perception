#!/usr/bin/env bash
# Builds the ROS 2 packages with colcon, tests the C++ example and the Nav2 layer, starts the node
# with its launch file as a user would, and waits for its first /diagnostics
# message.
#
# usage: ros_launch_check.sh <robot-perception binary> <empty workspace directory>
# Needs a sourced ROS 2 and colcon.
set -eo pipefail
engine=$(realpath "$1")
workspace=$2
packages=$(realpath "$(dirname "$0")/../../ros2")

mkdir -p "$workspace/src"
ln -sfn "$packages"/robot_perception_{ros,examples,nav2} "$workspace/src/"
cd "$workspace"
colcon build --packages-select robot_perception_ros robot_perception_examples robot_perception_nav2
source install/setup.bash
python3 -m pytest -v -p no:cacheprovider "$packages/robot_perception_examples/test"
build/robot_perception_nav2/test_tracks_layer

# From images to tracks; its detector needs a network and onnxruntime, which are not here.
ros2 launch robot_perception_ros camera.launch.py --show-args | tee arguments.txt
for name in model image camera_info rectified engine_executable; do grep -q "'$name'" arguments.txt; done
test -x install/robot_perception_ros/lib/robot_perception_ros/detector_node
test -x install/robot_perception_ros/lib/robot_perception_ros/image_check_node
test -x install/robot_perception_ros/lib/robot_perception_ros/lidar_check_node
test -x install/robot_perception_ros/lib/robot_perception_ros/approach_node
ros2 run robot_perception_ros check_camera --help > /dev/null

# With the checks whether the LiDAR or the cameras see.
python3 "$packages/../scripts/ci/covered_launch_check.py" "$engine"
# The commands of docs/deploy.md.
python3 "$packages/../scripts/ci/deploy_guide_check.py" "$engine"

cat > params.yaml <<'YAML'
robot_perception_node:
  ros__parameters:
    class_map: ["human:2", "car:1"]
    diagnostics_hardware_id: from_params_file
YAML

# Job control: without it a background process ignores the SIGINT below.
set -m
ros2 launch robot_perception_ros tracker.launch.py "engine_executable:=$engine" \
    "params_file:=$PWD/params.yaml" > launch.log 2>&1 &
launch=$!
set +m
trap 'kill -KILL -- -$launch 2>/dev/null || true; cat launch.log' EXIT
timeout 30 ros2 topic echo --no-daemon --once /diagnostics diagnostic_msgs/msg/DiagnosticArray | tee diagnostics.txt
grep -q "robot_perception_node: tracking" diagnostics.txt
grep -q "from_params_file" diagnostics.txt
# Nothing is published to it, and it must say so rather than "ok".
grep -q "no tracking output yet\|no detections" diagnostics.txt

# A node that is killed comes back.
python3 "$packages/../scripts/ci/respawn_check.py" launch.log
lines=$(wc -l < launch.log)

# Ctrl-C ends the node and its engine, for good.
kill -INT -- "-$launch"
for _ in $(seq 20); do
    if ! kill -0 -- "-$launch" 2>/dev/null; then
        if tail -n "+$((lines + 1))" launch.log | grep -q "Traceback\|process has died"; then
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
