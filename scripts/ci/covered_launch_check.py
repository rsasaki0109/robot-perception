"""Starts tracker.launch.py with a LiDAR, a camera and two cameras, covers them and kills the node that checks them.

usage: covered_launch_check.py <robot-perception binary>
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
from geometry_msgs.msg import TransformStamped
from rclpy.executors import SingleThreadedExecutor
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from tf2_ros import TransformBroadcaster
from vision_msgs.msg import Detection2D, Detection2DArray, Detection3D, Detection3DArray, ObjectHypothesisWithPose

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ros2/robot_perception_ros/test"))
from test_cloud import message, scan  # noqa: E402
from test_detector import image, scene  # noqa: E402


def command(launch_file, *arguments):
    return ["ros2", "launch", "robot_perception_ros", launch_file, f"engine_executable:={sys.argv[1]}", *arguments]


def refused(why, *arguments):
    result = subprocess.run(command("tracker.launch.py", *arguments), capture_output=True, text=True, timeout=60)
    if result.returncode == 0 or why not in result.stdout + result.stderr:
        sys.exit(f"started with {arguments}:\n{result.stdout}{result.stderr}")


def person(kind):
    box = kind(results=[ObjectHypothesisWithPose()])
    box.results[0].hypothesis.class_id, box.results[0].hypothesis.score = "person", 0.9
    return box


class Lidar:
    said, covered_text = "lidar_check: points", "is the LiDAR covered"

    def __init__(self, node):
        self.points = node.create_publisher(PointCloud2, "/lidar/points", 1)
        self.boxes = node.create_publisher(Detection3DArray, "/my/objects", 10)
        self.free, self.covered = message(scan()), message(scan(120, 90))

    def move(self, stamp):
        """The detections are in the tracking frame."""

    def publish(self, stamp, covered, number):
        self.points.publish(self.covered if covered else self.free)
        boxes = Detection3DArray(detections=[person(Detection3D)])
        boxes.header.frame_id, boxes.header.stamp = "odom", stamp
        boxes.detections[0].bbox.center.position.x = 3.0
        self.boxes.publish(boxes)


class People:
    """No cloud: the tracker's own `stop_when_blind`, which goes by the people. Four on the left, one on the right."""

    said, covered_text = "robot_perception_node: tracking", "no tracks are published"

    def __init__(self, node):
        self.boxes = node.create_publisher(Detection3DArray, "/my/objects", 10)

    def move(self, stamp):
        """The detections are in the tracking frame."""

    def publish(self, stamp, covered, number):
        boxes = Detection3DArray()
        boxes.header.frame_id, boxes.header.stamp = "odom", stamp
        for x, y in ((2.0, -3.0), *(() if covered else ((1.0, 4.0), (3.0, 5.0), (5.0, 4.0), (-1.0, 4.0)))):
            boxes.detections.append(person(Detection3D))
            boxes.detections[-1].bbox.center.position.x, boxes.detections[-1].bbox.center.position.y = x, y + 0.01 * (number % 5)
        self.boxes.publish(boxes)


class Cameras:
    """640 x 480 pixels, 1 m above the ground. Only the last one gets covered. Somebody stands 5 m ahead of the first."""

    def __init__(self, node, names=(), images=None):
        self.names, self.tf = names, TransformBroadcaster(node)
        prefixes = [name + "/" for name in names] or ["/my/"]
        self.said, self.covered_text = f"image_check: {names[-1] + ' ' if names else ''}image", "covered"
        self.images = images or [image("rgb8", scene(k)) for k in range(5)]
        self.black = image("rgb8", scene(0, 0.0, 90.0))
        self.publishers = [(prefix, node.create_publisher(Image, prefix + "image", 1),
                            node.create_publisher(CameraInfo, prefix + "camera_info", 10),
                            node.create_publisher(Detection2DArray, prefix + ("detections" if names else "boxes"), 10))
                           for prefix in prefixes]

    def move(self, stamp):
        for parent, child, z in (("odom", "base_link", 0.0), ("base_link", "optical", 1.0)):
            transform = TransformStamped(child_frame_id=child)
            transform.header.frame_id, transform.header.stamp = parent, stamp
            transform.transform.translation.z, q = z, transform.transform.rotation
            q.x, q.y, q.z, q.w = (-0.5, 0.5, -0.5, 0.5) if z else (0.0, 0.0, 0.0, 1.0)
            self.tf.sendTransform(transform)

    def publish(self, stamp, covered, number):
        for prefix, images, infos, boxes in self.publishers:
            last = prefix == self.publishers[-1][0]
            picture = self.black if covered and last else self.images[number % len(self.images)]
            info = CameraInfo(width=640, height=480, distortion_model="plumb_bob", d=[0.0] * 5)
            info.k = [500.0, 0.0, 320.0, 0.0, 500.0, 240.0, 0.0, 0.0, 1.0]
            info.p = [500.0, 0.0, 320.0, 0.0, 0.0, 500.0, 240.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            array = Detection2DArray()
            if prefix == self.publishers[0][0]:
                array.detections.append(person(Detection2D))
                box = array.detections[0].bbox
                box.center.position.x, box.center.position.y, box.size_x, box.size_y = 320.0, 255.0, 50.0, 170.0
            for part, publisher in ((picture, images), (info, infos), (array, boxes)):
                part.header.frame_id, part.header.stamp = "optical", stamp
                publisher.publish(part)


class Robot:
    """A new participant for each launch: once somebody who listened was killed, the old one sometimes reaches nobody any more
    (docs/operations.md, "Restarting programs")."""

    def __init__(self, sensor):
        """sensor: makes it for a node."""
        self.context = rclpy.Context()
        rclpy.init(context=self.context)
        self.node = rclpy.create_node("robot", context=self.context)
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.sensor, self.covered, self.number, self.last, self.said = sensor(self.node), False, 0, None, {}
        self.node.create_subscription(ObjectWithCovarianceArray, "tracks", self.on_tracks, 10)
        self.node.create_subscription(DiagnosticArray, "/diagnostics", lambda m: self.said.update(
            {s.name: s.message for s in m.status}), 10)
        self.node.create_timer(0.02, self.publish)

    def close(self):
        self.executor.shutdown()
        self.node.destroy_node()
        rclpy.shutdown(context=self.context)

    def on_tracks(self, tracks):
        if tracks.objects:
            self.last = time.monotonic()
            stamp = tracks.header.stamp
            self.age = self.node.get_clock().now().nanoseconds * 1e-9 - stamp.sec - stamp.nanosec * 1e-9

    def publish(self):
        """Transforms at 50 Hz, the rest at 10 Hz."""
        self.number += 1
        stamp = self.node.get_clock().now().to_msg()
        self.sensor.move(stamp)
        if self.number % 5 == 0:
            self.sensor.publish(stamp, self.covered, self.number // 5)

    def until(self, what, condition, seconds=30.0):
        """How long it took."""
        begin = time.monotonic()
        while not condition():
            if time.monotonic() - begin > seconds:
                sys.exit(f"not in {seconds:.0f} s: {what}; /diagnostics: {self.said}")
            self.executor.spin_once(timeout_sec=0.05)
        return time.monotonic() - begin

    def tracked(self):
        return self.last is not None and time.monotonic() - self.last < 0.3

    def silent(self):
        return time.monotonic() - self.last > 0.5


def run(title, sensor, stop, *arguments, launch_file="tracker.launch.py", node="_check_node", kill_covered=False):
    """kill_covered: kills the node under the cover, too."""
    def kill():
        pids = re.findall(rf"\[\w*{node}-\d+\]: process started with pid \[(\d+)\]", Path(log.name).read_text())
        os.kill(int(pids[-1]), signal.SIGKILL)
        return len(pids)

    robot = Robot(sensor)
    sensor = robot.sensor
    with tempfile.NamedTemporaryFile("w+") as log:
        process = subprocess.Popen(command(launch_file, *arguments, *(["stop_when_blind:=true"] if stop is True else [])),
                                   stdout=log, stderr=log, start_new_session=True)
        try:
            robot.until("tracks", robot.tracked)
            robot.until("a good report", lambda: robot.said.get(sensor.said) == "ok")
            begin = time.monotonic()
            robot.until("time to get to know the people", lambda: time.monotonic() - begin > 1.0)
            robot.covered = True
            robot.until("a report of the cover", lambda: sensor.covered_text in robot.said[sensor.said])
            if not stop:
                begin = time.monotonic()
                robot.until("tracks that go on without stop_when_blind", lambda: robot.last > begin + 1.0)
                return
            # Tracks may have been missing just before the report, with the last detections still on their way.
            reported = time.monotonic()
            robot.until("no tracks", lambda: robot.silent() and time.monotonic() - reported > 0.5)
            held = robot.last
            robot.until("time", lambda: time.monotonic() - held > 2.0)
            assert robot.last == held, f"tracks {robot.last - held:.2f} s later, {robot.age:.2f} s old, though the cover is there"
            if kill_covered:
                starts = kill()
                robot.until("a new node", lambda: Path(log.name).read_text().count(": process started with pid [") > starts)
                robot.said.clear()
                robot.until("a report of the cover by the new node", lambda: sensor.covered_text in robot.said.get(sensor.said, ""))
                begin = time.monotonic()
                robot.until("time", lambda: time.monotonic() - begin > 2.0)
                assert robot.last == held, "no tracks from the new node, as the cover is still there"
            robot.covered = False
            print(f"{title}: tracks {robot.until('tracks after the cover', robot.tracked):.1f} s after the cover was gone")
            kill()
            killed = time.monotonic()
            robot.until("no tracks without the node", robot.silent)
            robot.until("tracks with the new node", robot.tracked)
            print(f"{title}: tracks {time.monotonic() - killed:.1f} s after {node.strip('_')} was killed", flush=True)
        except BaseException:
            print(Path(log.name).read_text())
            raise
        finally:
            robot.close()
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                sys.exit("still running 20 s after Ctrl-C")


def main():
    refused("`stop_when_blind` needs `points`", "stop_when_blind:=true")
    refused("`stop_when_blind` needs `image`", "mode:=camera_only", "stop_when_blind:=true")
    refused("`points` is not for", "mode:=camera_only", "points:=/lidar/points")
    refused("`image` is not for", "image:=/my/image")
    lidar = Lidar, ("detections:=/my/objects", "points:=/lidar/points")
    camera = Cameras, ("mode:=camera_only", "detections:=/my/boxes", "image:=/my/image", "camera_info:=/my/camera_info")
    for title, (sensor, arguments) in (("LiDAR", lidar), ("camera", camera)):
        for stop in (False, True):
            run(title, sensor, stop, *arguments)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as file:
        file.write("robot_perception_node:\n  ros__parameters:\n    stop_when_blind: true\n")
        file.flush()
        run("people", People, "from the file", "detections:=/my/objects", f"params_file:={file.name}",
            node="tracker_node", kill_covered=True)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as file:
        file.write('/**:\n  ros__parameters:\n    cameras: ["left", "right"]\n')
        file.flush()
        run("two cameras", lambda node: Cameras(node, ("left", "right")), True, "mode:=camera_only", f"params_file:={file.name}")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
