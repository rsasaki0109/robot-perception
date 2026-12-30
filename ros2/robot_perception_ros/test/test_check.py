"""The verdicts of `check_camera`, and the command next to a real tracker (see test_node_e2e.py for what that needs)."""

import os
import random
import threading
import time
from pathlib import Path

import pytest

REQUIRED = bool(os.environ.get("REQUIRE_ROS_E2E"))
if REQUIRED:
    import rclpy
else:
    rclpy = pytest.importorskip("rclpy")

from geometry_msgs.msg import TransformStamped  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from sensor_msgs.msg import CameraInfo  # noqa: E402
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster  # noqa: E402
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose  # noqa: E402

from robot_perception_ros import check, check_camera  # noqa: E402
from robot_perception_ros.check import CHECK, OK, UNSURE  # noqa: E402
from robot_perception_ros.tracker_node import TrackerNode  # noqa: E402

CLI = os.environ.get(
    "ROBOT_PERCEPTION", str(Path(__file__).resolve().parents[3] / "target" / "release" / "robot-perception"))
OPTICAL = [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
HEIGHT = 0.6


def camera_info():
    info = CameraInfo(width=1280, height=720)
    info.p = [640.0, 0.0, 640.0, 0.0, 0.0, 640.0, 360.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    info.header.frame_id = "optical"
    return info


def good():
    values = {"camera_height camera": "0.62 m above", "camera_pitch camera": "0.002 rad further up"}
    return check.Seen(
        10.0, cameras=[check.Camera("camera_info", camera_info(), 1, (OPTICAL, [0.2, 0.0, HEIGHT]))],
        boxes=[check.Boxes("detections", 1, [0.1] * 100, 200, (("image", 1, True),))],
        track_ages=[0.12] * 100, most_tracks=2, diagnostics=[("ok", values)] * 10)


def states(seen):
    return {what: state for state, what, _ in check.verdicts(seen)}


def test_all_is_well():
    found = check.verdicts(good())
    assert {state for state, _, _ in found} == {OK}
    assert check.report(found)[1] == 0


@pytest.mark.parametrize("change, item", [
    (lambda s: setattr(s.cameras[0], "info", None), "camera_info"),
    (lambda s: setattr(s.cameras[0].info, "p", [0.0] * 12), "camera_info"),
    (lambda s: setattr(s.cameras[0], "transform", None), "place of optical"),
    (lambda s: setattr(s.cameras[0], "transform", (OPTICAL, [0.2, 0.0, 0.0])), "place of optical"),
    (lambda s: setattr(s.cameras[0], "transform", ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.2, 0.0, HEIGHT])),
     "place of optical"),
    (lambda s: setattr(s.boxes[0], "ages", [0.1] * 20), "detections"),
    (lambda s: setattr(s.boxes[0], "ages", []), "detections"),
    (lambda s: setattr(s.boxes[0], "ages", [0.7] * 100), "delay of the boxes"),
    (lambda s: setattr(s.boxes[0], "ages", [-0.7] * 100), "delay of the boxes"),
    (lambda s: setattr(s, "track_ages", [0.7] * 100), "age of the tracks"),
    (lambda s: setattr(s, "most_tracks", 0), "people"),
    (lambda s: s.diagnostics.append(("camera_height", {"camera_height camera": "0.9 m above (fault)"})), "camera_height camera"),
    (lambda s: setattr(s, "diagnostics", [("no transform to odom: 9 scans dropped", {})] * 9), "pose of the robot"),
    (lambda s: s.diagnostics.extend([("scan_rate_drop, camera_height", {})] * 4), "the tracker says"),
])
def test_only_what_is_wrong_is_to_check(change, item):
    seen = good()
    change(seen)
    found = states(seen)
    assert [what for what, state in found.items() if state == CHECK] == [item]
    assert check.report(check.verdicts(seen))[1] == 1


def test_without_people_it_does_not_know():
    seen = good()
    seen.boxes[0].boxes = seen.most_tracks = 0
    seen.diagnostics = [("ok", {})] * 10
    found = states(seen)
    assert {what for what, state in found.items() if state == UNSURE} == {"people", "camera_height", "camera_pitch"}
    assert CHECK not in found.values()
    assert check.report(check.verdicts(seen))[1] == 2


def test_a_fault_that_shows_once_is_not_reported():
    seen = good()
    seen.diagnostics.append(("tracks_missed", {}))
    assert CHECK not in states(seen).values()


def test_without_a_tracker_it_says_so(monkeypatch, capsys):
    monkeypatch.setattr(check_camera, "FIND_S", 0.5)
    rclpy.init()
    try:
        node = check_camera.CheckNode()
        assert check_camera.run(node, 1.0) == 1
        assert "no tracker" in capsys.readouterr().out
        node.destroy_node()
    finally:
        rclpy.shutdown()


class Crowd(Node):
    """Ten people who stand 3 to 12 m away, seen by a camera at HEIGHT."""

    def __init__(self, height_in_tf):
        super().__init__("crowd")
        self.tf, self.static = TransformBroadcaster(self), StaticTransformBroadcaster(self)
        self.info_pub = self.create_publisher(CameraInfo, "camera_info", 10)
        self.boxes_pub = self.create_publisher(Detection2DArray, "detections", 10)
        place = TransformStamped()
        place.header.frame_id, place.child_frame_id = "base_link", "optical"
        place.transform.translation.z = height_in_tf
        q = place.transform.rotation
        q.x, q.y, q.z, q.w = -0.5, 0.5, -0.5, 0.5
        self.static.sendTransform(place)
        self.create_timer(0.1, self.step)

    def step(self):
        now = self.get_clock().now().to_msg()
        pose = TransformStamped()
        pose.header.stamp, pose.header.frame_id, pose.child_frame_id = now, "odom", "base_link"
        pose.transform.rotation.w = 1.0
        self.tf.sendTransform(pose)
        info = camera_info()
        info.header.stamp = now
        self.info_pub.publish(info)
        message = Detection2DArray()
        message.header.stamp, message.header.frame_id = now, "optical"
        for k in range(10):
            away = 3.0 + k
            box = Detection2D()
            box.bbox.center.position.x = 640.0 + 100.0 * (k - 4.5) + random.uniform(-1.0, 1.0)  # else: a stuck detector
            top, bottom = 360.0 - 640.0 * (1.7 - HEIGHT) / away, 360.0 + 640.0 * HEIGHT / away
            box.bbox.center.position.y, box.bbox.size_y, box.bbox.size_x = (top + bottom) / 2, bottom - top, 0.25 * (bottom - top)
            result = ObjectHypothesisWithPose()
            result.hypothesis.class_id, result.hypothesis.score = "person", 0.9
            box.results.append(result)
            message.detections.append(box)
        self.boxes_pub.publish(message)


@pytest.mark.parametrize("height_in_tf, code, expected", [
    (HEIGHT, 0, "All is well"), (HEIGHT + 0.6, 1, "CHECK   camera_height camera: "), (0.0, 1, "CHECK   place of optical: 0.00 m")])
def test_the_command_finds_the_tracker_and_judges(height_in_tf, code, expected, monkeypatch, capsys):
    if not Path(CLI).exists():
        assert not REQUIRED, f"robot-perception not built at {CLI}"
        pytest.skip(f"robot-perception not built at {CLI}")
    monkeypatch.setattr(check_camera, "ENOUGH_S", 5.0)
    rclpy.init()
    try:
        # Another name than usual: it is found by its topics.
        tracker = TrackerNode(namespace="robot", parameter_overrides=[
            Parameter("engine_executable", value=CLI), Parameter("mode", value="camera_only")],
            cli_args=["--ros-args", "-r", "__node:=people", "-r", "detections:=/detections", "-r", "camera_info:=/camera_info"])
        executors = [SingleThreadedExecutor(), SingleThreadedExecutor()]
        crowd, node = Crowd(height_in_tf), check_camera.CheckNode()
        for executor, spun in zip(executors, (tracker, crowd)):
            executor.add_node(spun)
            threading.Thread(target=executor.spin, daemon=True).start()
        time.sleep(1.0)
        found = check_camera.run(node, 12.0)
        for executor in executors:
            executor.shutdown()
        for used in (node, tracker, crowd):
            used.destroy_node()
        text = capsys.readouterr().out
        assert expected in text, text
        assert found == code, text
    finally:
        rclpy.shutdown()
