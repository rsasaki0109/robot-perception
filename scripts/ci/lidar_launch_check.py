"""Starts tracker.launch.py with the LiDAR's clouds, covers a side of the LiDAR and kills the node that checks it.

usage: lidar_launch_check.py <robot-perception binary>
Needs a sourced ROS 2 with the package robot_perception_ros.
"""

import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import rclpy
from derived_object_msgs.msg import ObjectWithCovarianceArray
from diagnostic_msgs.msg import DiagnosticArray
from sensor_msgs.msg import PointCloud2
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ros2/robot_perception_ros/test"))
from test_cloud import message, scan  # noqa: E402

LAUNCH = ["ros2", "launch", "robot_perception_ros", "tracker.launch.py", f"engine_executable:={sys.argv[1]}"]
FREE, COVERED = message(scan()), message(scan(120, 90))


def refused(*arguments):
    result = subprocess.run([*LAUNCH, *arguments], capture_output=True, text=True, timeout=60)
    if result.returncode == 0 or "`stop_when_blind`" not in result.stdout + result.stderr:
        sys.exit(f"started with {arguments}:\n{result.stdout}{result.stderr}")


class Robot:
    def __init__(self):
        self.node = rclpy.create_node("robot")
        self.cloud, self.last, self.said = FREE, None, {}
        self.points = self.node.create_publisher(PointCloud2, "/lidar/points", 1)
        self.boxes = self.node.create_publisher(Detection3DArray, "/my/boxes", 10)
        self.node.create_subscription(ObjectWithCovarianceArray, "tracks", self.on_tracks, 10)
        self.node.create_subscription(DiagnosticArray, "/diagnostics", lambda m: self.said.update(
            {s.name: s.message for s in m.status}), 10)
        self.node.create_timer(0.1, self.publish)

    def on_tracks(self, tracks):
        if tracks.objects:
            self.last = time.monotonic()

    def publish(self):
        self.points.publish(self.cloud)
        boxes = Detection3DArray()
        boxes.header.frame_id = "odom"
        boxes.header.stamp = self.node.get_clock().now().to_msg()
        box = Detection3D(results=[ObjectHypothesisWithPose()])
        box.results[0].hypothesis.class_id, box.results[0].hypothesis.score = "person", 0.9
        box.bbox.center.position.x = 3.0
        boxes.detections.append(box)
        self.boxes.publish(boxes)

    def until(self, what, condition, seconds=30.0):
        """How long it took."""
        begin = time.monotonic()
        while not condition():
            if time.monotonic() - begin > seconds:
                sys.exit(f"not in {seconds:.0f} s: {what}; /diagnostics: {self.said}")
            rclpy.spin_once(self.node, timeout_sec=0.05)
        return time.monotonic() - begin

    def tracked(self):
        return self.last is not None and time.monotonic() - self.last < 0.3

    def silent(self):
        return time.monotonic() - self.last > 0.5


def run(robot, stop):
    robot.cloud, robot.last, robot.said = FREE, None, {}
    with tempfile.NamedTemporaryFile("w+") as log:
        process = subprocess.Popen([*LAUNCH, "detections:=/my/boxes", "points:=/lidar/points", f"stop_when_blind:={str(stop).lower()}"],
                                   stdout=log, stderr=log, start_new_session=True)
        try:
            robot.until("tracks", robot.tracked)
            robot.until("a good report", lambda: robot.said.get("lidar_check: points") == "ok")
            robot.cloud = COVERED
            robot.until("a report of the cover", lambda: "is the LiDAR covered" in robot.said["lidar_check: points"])
            if not stop:
                begin = time.monotonic()
                robot.until("time", lambda: time.monotonic() - begin > 1.0)
                assert robot.tracked(), "tracks without stop_when_blind"
                return
            robot.until("no tracks", robot.silent)
            held = robot.last
            robot.until("time", lambda: time.monotonic() - held > 2.0)
            assert robot.last == held, "no tracks as long as the cover is there"
            robot.cloud = FREE
            print(f"tracks {robot.until('tracks after the cover', robot.tracked):.1f} s after the cover was gone")
            pid = int(re.findall(r"\[lidar_check_node-\d+\]: process started with pid \[(\d+)\]", Path(log.name).read_text())[-1])
            os.kill(pid, signal.SIGKILL)
            killed = time.monotonic()
            robot.until("no tracks without the node", robot.silent)
            robot.until("tracks with the new node", robot.tracked)
            print(f"tracks {time.monotonic() - killed:.1f} s after lidar_check_node was killed")
        except BaseException:
            print(Path(log.name).read_text())
            raise
        finally:
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                sys.exit("still running 20 s after Ctrl-C")


refused("stop_when_blind:=true")
refused("mode:=camera_only", "stop_when_blind:=true", "points:=/lidar/points")
rclpy.init()
scene = Robot()
for with_stop in (False, True):
    run(scene, with_stop)
os._exit(0)
