"""Runs the commands of docs/deploy.md as they are written there, with a robot whose sensors are made up.

usage: deploy_guide_check.py <robot-perception binary> [YOLOX .onnx file]
Needs a sourced ROS 2 with the package robot_perception_ros. Not run: how to build and install, Nav2, check_camera,
and, without the network, the detector that is included.
"""

import atexit
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import rclpy
import yaml
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from vision_msgs.msg import Detection2DArray, Detection3D, Detection3DArray

import covered_launch_check as check

GUIDE = Path(__file__).resolve().parents[2] / "docs/deploy.md"


def block(kind, text):
    """The one code block with this text."""
    found = [b for b in re.findall(rf"```{kind}\n(.*?)```", GUIDE.read_text(), re.S) if text in b]
    if len(found) != 1:
        sys.exit(f"{len(found)} blocks with {text!r} in {GUIDE}")
    return found[0].strip()


class Lidar(check.Lidar):
    def __init__(self, node):
        super().__init__(node)
        self.points = node.create_publisher(PointCloud2, "/lidar/points", 1)
        self.boxes = node.create_publisher(Detection3DArray, "/lidar/detections", 10)

    def move(self, stamp):
        """`odometry` does."""

    def publish(self, stamp, covered, number):
        cloud = self.covered if covered else self.free
        cloud.header.stamp = stamp
        self.points.publish(cloud)
        boxes = Detection3DArray(detections=[check.person(Detection3D)])
        boxes.header.frame_id, boxes.header.stamp = "lidar", stamp
        position = boxes.detections[0].bbox.center.position
        position.x, position.y = 3.0, 0.01 * (number % 5)
        self.boxes.publish(boxes)


class Camera(check.Cameras):
    def __init__(self, node):
        super().__init__(node)
        self.publishers = [("/camera/", *(node.create_publisher(kind, "/camera/" + name, 10) for kind, name in (
            (Image, "image_rect"), (CameraInfo, "camera_info"), (Detection2DArray, "detections"))))]


    def move(self, stamp):
        """`odometry` does."""


def odometry():
    """In a program of its own, as on a robot: with the images in the same one, TF comes late now and then."""
    rclpy.init()
    node = rclpy.create_node("odometry")
    broadcaster = check.TransformBroadcaster(node)

    def send():
        stamp = node.get_clock().now().to_msg()
        for parent, child, z in (("odom", "base_link", 0.0), ("base_link", "lidar", 1.0), ("base_link", "optical", 1.0)):
            transform = TransformStamped(child_frame_id=child)
            transform.header.frame_id, transform.header.stamp = parent, stamp
            transform.transform.translation.z, q = z, transform.transform.rotation
            q.x, q.y, q.z, q.w = (-0.5, 0.5, -0.5, 0.5) if child == "optical" else (0.0, 0.0, 0.0, 1.0)
            broadcaster.sendTransform(transform)
    node.create_timer(0.02, send)
    rclpy.spin(node)


def listen(robot, command, enough):
    """Runs a command that does not end, until it has said `enough`."""
    # Into a file, grep would keep its lines until it ends.
    command = command.split("  #")[0].replace("| grep", "| grep --line-buffered")
    with tempfile.TemporaryFile("w+") as out:
        process = subprocess.Popen(["bash", "-c", command], stdout=out, stderr=out, start_new_session=True,
                                   env={**os.environ, "PYTHONUNBUFFERED": "1"})

        def said():
            return Path(f"/proc/self/fd/{out.fileno()}").read_text()
        robot.until("what is expected from " + command, lambda: enough(said()) or process.poll() is not None)
        text = said()
        # Not SIGKILL: the sensors would sometimes no longer reach anybody (docs/operations.md, "Restarting programs").
        os.killpg(process.pid, signal.SIGINT)
        # The sensors go on meanwhile.
        robot.until("the end of " + command, lambda: process.poll() is not None)
        assert enough(text), f"{command}\n{text}"


def good_for(robot, seconds):
    """The first reports after the start may tell of missing transforms."""
    bad = [time.monotonic()]

    def good():
        if len(robot.said) < 2 or set(robot.said.values()) != {"ok"}:
            bad[0] = time.monotonic()
        return time.monotonic() - bad[0] > seconds
    return good


def main():
    engine, network = Path(sys.argv[1]).resolve(), [Path(p).resolve() for p in sys.argv[2:3]]
    os.environ["engine"] = str(engine)
    moving = subprocess.Popen([sys.executable, __file__, "--odometry"])
    atexit.register(moving.kill)
    rclpy.init()
    robot = check.Robot()
    lidar, camera = Lidar(robot.node), Camera(robot.node)
    routes = [("LiDAR", lidar, "points:=/lidar/points"), ("camera", camera, "mode:=camera_only")]
    with tempfile.TemporaryDirectory() as directory:
        os.chdir(directory)
        settings = block("yaml", "class_map")
        assert "robot_perception_node" in yaml.safe_load(settings)
        Path("robot.yaml").write_text(settings)
        # This scene has nobody for a network: it is only started.
        if network:
            Path("yolox_s.onnx").symlink_to(network[0])

        robot.sensor = lidar
        wanted = {"tf2_echo": "Translation: [0.000, 0.000, 0.000]", "topic hz": "average rate: 10", "topic delay": "average delay: 0.0"}
        for line in block("bash", "tf2_echo").splitlines():
            text = next(text for name, text in wanted.items() if name in line)
            listen(robot, line, lambda said: text in said)

        def command(_, *more):
            return ["bash", "-c", " ".join([launch, *more])]
        check.command = command
        for title, sensor, part in routes:
            launch = block("bash", part)
            check.run(robot, title, sensor, True)
        for title, sensor, part in [*routes, *([("included detector", camera, "camera.launch.py")] if network else [])]:
            launch = block("bash", part)
            robot.sensor, robot.said = sensor, {}
            process = subprocess.Popen(command(""), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            try:
                robot.until("3 s with good reports only", good_for(robot, 3.0), 60.0)

                def all_ok(said):
                    lines = said.splitlines()
                    return all(any(name in a and b.strip() == "message: ok" for a, b in zip(lines, lines[1:])) for name in robot.said)
                listen(robot, block("bash", "topic echo /diagnostics"), all_ok)
            finally:
                os.killpg(process.pid, signal.SIGINT)
                process.wait(20)
            print(f"{title}: all ok in /diagnostics", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--odometry"]:
        odometry()
    main()
    sys.stdout.flush()
    atexit._run_exitfuncs()
    os._exit(0)
