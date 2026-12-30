"""The verdicts of `check_camera`, and the command next to a real tracker (see test_node_e2e.py for what that needs)."""

import dataclasses
import math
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
from rclpy.duration import Duration  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from sensor_msgs.msg import CameraInfo  # noqa: E402
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster  # noqa: E402
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose  # noqa: E402

from robot_perception_ros import check, check_camera, convert  # noqa: E402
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
        10.0, cameras=[check.Camera("camera_info", info=camera_info(), publishers=1, transform=(OPTICAL, [0.2, 0.0, HEIGHT]))],
        boxes=[check.Boxes("detections", publishers=1, ages=[0.1] * 100, boxes=200, images=(("image", 1, True),))],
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
    (lambda s: setattr(s, "track_ages", [0.7] * 100), "tracks"),
    (lambda s: setattr(s, "most_tracks", 0), "tracks"),
    (lambda s: setattr(s.boxes[0], "silent", 5.0), "detections"),
    (lambda s: s.diagnostics.append(("camera_height", {"camera_height camera": "0.9 m above (fault)"})), "camera_height"),
    (lambda s: setattr(s, "diagnostics", [("no transform to odom: 9 scans dropped", {})] * 9), "pose of the robot"),
    (lambda s: s.diagnostics.extend([("scan_rate_drop, camera_height", {})] * 4), "the tracker says"),
])
def test_only_what_is_wrong_is_to_check(change, item):
    seen = good()
    change(seen)
    found = states(seen)
    assert [what for what, state in found.items() if state == CHECK] == [item]
    assert check.report(check.verdicts(seen))[1] == 1


def test_a_height_that_may_be_wrong_is_waited_for():
    seen = good()
    seen.diagnostics.append(("camera_pitch", {"camera_height camera": "0.9 m above (not sure yet)",
                                              "camera_pitch camera": "0.06 rad further up (fault)"}))
    found = check.verdicts(seen)
    assert {what for state, what, _ in found if state == UNSURE} == {"camera_height", "camera_pitch"}
    assert not check.is_enough(found, compared=True)


def test_a_pitch_that_may_be_wrong_is_waited_for():
    seen = good()
    seen.diagnostics.append(("ok", {"camera_pitch camera": "0.06 rad further up (not sure yet)"}))
    found = check.verdicts(seen)
    assert {what for state, what, _ in found if state == UNSURE} == {"camera_pitch"}
    assert not check.is_enough(found, compared=True)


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


def test_time_stamps_of_two_cameras_are_compared_if_the_robot_turned():
    seen = good()
    seen.cameras = [dataclasses.replace(seen.cameras[0], name=name) for name in ("left", "right")]
    seen.boxes = [dataclasses.replace(seen.boxes[0], name=name) for name in ("left", "right")]
    what = "camera_time_offset left / right"
    assert what not in states(seen)
    for fault, state in (("", OK), (check.FAULT, CHECK)):
        # The others follow from it.
        seen.diagnostics = [("camera_time_offset, heading_error, position_std_too_small" if fault else "ok", {what: "52 ms" + fault})] * 10
        found = states(seen)
        assert found[what] == state
        assert check.TRACKER_SAYS not in found
    seen.diagnostics = [("heading_error", {})] * 10
    assert states(seen)[check.TRACKER_SAYS] == CHECK


def test_two_cameras_that_are_still_compared_are_told_from_those_that_see_nobody_together():
    seen = good()
    seen.cameras = [dataclasses.replace(seen.cameras[0], name=name) for name in ("left", "right")]
    seen.boxes = [dataclasses.replace(seen.boxes[0], name=name) for name in ("left", "right")]
    what = "camera_yaw left / right"

    def verdict(*values):
        seen.diagnostics = [("ok", v) for v in values]
        return next((state, text) for state, item, text in check.verdicts(seen) if item == what)

    def pending(people, needed, names="left / right"):
        health = {"camera_yaw_pending": [{"sensor_id": 2, "other_sensor_id": 3, "people": people, "needed": needed}]}
        return convert.with_camera_names(health, dict(zip((2, 3), names.split(" / "))))["camera_angles"]

    assert verdict({}) == (check.NOTE, verdict({})[1]) and "nobody was seen by both" in verdict({})[1]
    state, text = verdict(pending(3, 8))
    assert state == check.NOTE and "only 3 of the 8" in text
    for names in ("left / right", "right / left"):  # the tracker has them in its own order
        state, text = verdict(pending(3, 8, names), pending(7, 12, names))
        assert state == UNSURE and "7 people agree, 12 are needed" in text
    # An answer that was there counts, even if it is not sure any more.
    assert verdict({what: "0.001 rad"}, pending(9, 10)) == (OK, "0.001 rad")


def test_it_listens_until_two_cameras_are_compared():
    ok, note, unsure = (OK, "a", ""), (check.NOTE, "camera_yaw", ""), (UNSURE, "b", "")
    wrong, says = (CHECK, "c", ""), (CHECK, check.TRACKER_SAYS, "position_std_too_small")
    pending = (UNSURE, "camera_yaw left / right", "")
    for found, before, after in [([pending, says], False, False), ([pending, wrong], True, True), ([ok], True, True), ([ok, note], False, True), ([unsure], False, False),
                                 ([unsure, wrong], True, True), ([note, wrong], True, True), ([unsure, says], True, True),
                                 ([note, says], False, True)]:
        assert (check.is_enough(found, False), check.is_enough(found, True)) == (before, after), found


class Crowd(Node):
    """People who walk across, 3 to 11 m ahead, seen by cameras at HEIGHT, each turned to the left by its yaw. What TF
    says of a camera, and what it publishes, can be wrong."""

    def __init__(self, cameras, turns=False):
        """cameras: {name: {"yaw", "height" and "turned" in TF, "tf", "info", "stops_after", "early": its time stamps (s)}}.
        turns: the robot does, to the left and to the right."""
        super().__init__("crowd")
        self.cameras, self.begin, self.turns = cameras, time.monotonic(), turns
        self.tf, self.static = TransformBroadcaster(self), StaticTransformBroadcaster(self)
        self.pubs, places = {}, []
        for name, camera in cameras.items():
            topics = (f"cam/{name}/info", f"cam/{name}/boxes") if name else ("camera_info", "detections")
            self.pubs[name] = [self.create_publisher(kind, topic, 10)
                               for kind, topic in zip((CameraInfo, Detection2DArray), topics)]
            if not camera.get("tf", True):
                continue
            place = TransformStamped()
            place.header.frame_id, place.child_frame_id = "base_link", name + "_optical" if name else "optical"
            place.transform.translation.z = camera.get("height", HEIGHT)
            half = (camera.get("yaw", 0.0) + camera.get("turned", 0.0)) / 2
            c, d = math.cos(half) / 2, math.sin(half) / 2  # that turn, and then the one of an optical frame
            q = place.transform.rotation
            q.x, q.y, q.z, q.w = -c - d, c - d, -c + d, c + d
            places.append(place)
        self.static.sendTransform(places)
        self.create_timer(0.1, self.step)

    def step(self):
        clock, passed = self.get_clock().now(), time.monotonic() - self.begin
        now, heading = clock.to_msg(), 0.6 * math.sin(1.5 * passed) if self.turns else 0.0
        pose = TransformStamped()
        pose.header.stamp, pose.header.frame_id, pose.child_frame_id = now, "odom", "base_link"
        pose.transform.rotation.z, pose.transform.rotation.w = math.sin(heading / 2), math.cos(heading / 2)
        self.tf.sendTransform(pose)
        for name, camera in self.cameras.items():
            if passed > camera.get("stops_after", math.inf):
                continue
            info = camera_info()
            info.header.stamp = (clock - Duration(seconds=camera.get("early", 0.0))).to_msg()
            info.header.frame_id = name + "_optical" if name else "optical"
            if camera.get("info", True):
                self.pubs[name][0].publish(info)
            message = Detection2DArray(header=info.header)
            message.detections = [box for k in range(24) if (box := self.box(k, passed, camera.get("yaw", 0.0) + heading))]
            self.pubs[name][1].publish(message)

    @staticmethod
    def box(k, t, yaw):
        """Somebody in the image of a camera, or None."""
        speed = (0.5 + 0.1 * (5 * k % 8)) * (-1) ** k  # all at the same one could not be told apart
        ahead, across = 3.0 + k / 3.0, (1.7 * k + speed * t) % 16.0 - 8.0
        depth = ahead * math.cos(yaw) + across * math.sin(yaw)
        right = ahead * math.sin(yaw) - across * math.cos(yaw)
        if depth < 1.0 or abs(right) > 0.9 * depth:
            return None
        noise = lambda: random.uniform(-1.0, 1.0)  # noqa: E731
        top, bottom = 360.0 - 640.0 * (1.7 - HEIGHT) / depth + noise(), 360.0 + 640.0 * HEIGHT / depth + noise()
        box = Detection2D()
        box.bbox.center.position.x, box.bbox.center.position.y = 640.0 + 640.0 * right / depth, (top + bottom) / 2
        box.bbox.size_y, box.bbox.size_x = bottom - top, 0.25 * (bottom - top)
        result = ObjectHypothesisWithPose()
        result.hypothesis.class_id, result.hypothesis.score = "person", 0.9
        box.results.append(result)
        return box


def judged(cameras, seconds, monkeypatch, capsys, parameters=(), remaps=(), turns=False):
    """(exit code, text) of the command next to a tracker with these cameras."""
    if not Path(CLI).exists():
        assert not REQUIRED, f"robot-perception not built at {CLI}"
        pytest.skip(f"robot-perception not built at {CLI}")
    monkeypatch.setattr(check_camera, "ENOUGH_S", 5.0)
    monkeypatch.setattr(check_camera, "COMPARE_S", seconds)
    rclpy.init()
    try:
        # Another name than usual: it is found by its topics.
        tracker = TrackerNode(namespace="robot", parameter_overrides=[
            Parameter("engine_executable", value=CLI), Parameter("mode", value="camera_only"), *parameters],
            cli_args=["--ros-args", "-r", "__node:=people", *(x for remap in remaps for x in ("-r", remap))])
        executors = [SingleThreadedExecutor(), SingleThreadedExecutor()]
        crowd, node = Crowd(cameras, turns), check_camera.CheckNode()
        for executor, spun in zip(executors, (tracker, crowd)):
            executor.add_node(spun)
            threading.Thread(target=executor.spin, daemon=True).start()
        time.sleep(1.0)
        code = check_camera.run(node, seconds)
        for executor in executors:
            executor.shutdown()
        for used in (node, tracker, crowd):
            used.destroy_node()
        return code, capsys.readouterr().out
    finally:
        rclpy.shutdown()


@pytest.mark.parametrize("height_in_tf, code, expected", [
    (HEIGHT, 0, "All is well"), (HEIGHT + 0.6, 1, "CHECK   camera_height: "), (0.0, 1, "CHECK   place of optical: 0.00 m")])
def test_the_command_finds_the_tracker_and_judges(height_in_tf, code, expected, monkeypatch, capsys):
    found, text = judged({"": {"height": height_in_tf}}, 12.0, monkeypatch, capsys,
                         remaps=("detections:=/detections", "camera_info:=/camera_info"))
    assert expected in text, text
    assert found == code, text


@pytest.mark.parametrize("wrong, expected", [
    ({}, []),
    ({"height": HEIGHT + 0.6}, ["right: camera_height"]),
    ({"tf": False}, ["right: place of right_optical"]),
    ({"info": False}, ["right: /cam/right/info"]),
    ({"stops_after": 2.5}, ["right: /cam/right/boxes"]),
    ({"turned": 0.2}, ["camera_yaw left / right"]),
    ({"early": 0.1}, ["camera_time_offset left / right"]),
])
def test_of_two_cameras_the_wrong_one_is_named(wrong, expected, monkeypatch, capsys):
    both = {"left": {"yaw": 0.5}, "right": {"yaw": -0.5, **wrong}}
    remaps = [f"{name}/{ours}:=/cam/{name}/{theirs}" for name in ("left", "right")
              for ours, theirs in (("camera_info", "info"), ("detections", "boxes"))]
    # It ends once it knows; two cameras take about 5 to 15 s to compare.
    found, text = judged(both, 40.0, monkeypatch, capsys, [Parameter("cameras", value=["left", "right"])], remaps,
                         turns="early" in wrong)
    named = [line for line in text.splitlines() if line.startswith("CHECK")]
    assert text.count("camera_yaw left / right") == 1, text
    assert len(named) == len(expected) and all(line.startswith(f"CHECK   {what}: ") for line, what in zip(named, expected)), text
    assert (found == 1) == bool(expected), text
