"""Kills the node that a launch file started, and checks that the tracks come
back with new ids.

usage: respawn_check.py <log of ros2 launch>
"""

import os
import re
import signal
import sys
import time
from pathlib import Path

import rclpy
from derived_object_msgs.msg import ObjectWithCovarianceArray
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose

log = Path(sys.argv[1])
rclpy.init()
node = rclpy.create_node("respawn_check")
publisher = node.create_publisher(Detection3DArray, "detections", 10)
arrays = []
node.create_subscription(ObjectWithCovarianceArray, "tracks", arrays.append, 10)


def publish():
    message = Detection3DArray()
    message.header.frame_id = "odom"
    message.header.stamp = node.get_clock().now().to_msg()
    for k in range(3):
        detection = Detection3D()
        detection.bbox.center.position.x = 3.0 * k
        result = ObjectHypothesisWithPose()
        result.hypothesis.class_id = "human"
        result.hypothesis.score = 0.9
        detection.results.append(result)
        message.detections.append(detection)
    publisher.publish(message)


def tracks():
    """The ids of three people, once they are tracked."""
    arrays.clear()
    end = time.monotonic() + 30.0
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
        if arrays and len(arrays[-1].objects) == 3:
            return {o.id for o in arrays[-1].objects}
    sys.exit("no tracks for 30 s")


node.create_timer(0.1, publish)
before = tracks()
pid = int(re.findall(r"process started with pid \[(\d+)\]", log.read_text())[-1])
os.kill(pid, signal.SIGKILL)
killed = time.monotonic()
# What the old node still sent.
while time.monotonic() < killed + 0.5:
    rclpy.spin_once(node, timeout_sec=0.1)
after = tracks()
print(f"tracks {time.monotonic() - killed:.1f} s after the node was killed, ids {sorted(before)} -> {sorted(after)}")
if min(after) <= max(before):
    sys.exit("ids were used again")
