"""Camera-only input: the lens model, and people followed end to end from the
2D boxes of a camera on a moving robot."""

import contextlib
import json
import math
import os
import threading
import time
from pathlib import Path

import pytest

REQUIRED = bool(os.environ.get("REQUIRE_ROS_E2E"))
if REQUIRED:
    import rclpy
else:
    rclpy = pytest.importorskip("rclpy")

from derived_object_msgs.msg import ObjectWithCovarianceArray  # noqa: E402
from diagnostic_msgs.msg import DiagnosticArray  # noqa: E402
from geometry_msgs.msg import TransformStamped  # noqa: E402
from rclpy.duration import Duration  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image  # noqa: E402
from tf2_ros import TransformBroadcaster  # noqa: E402
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose  # noqa: E402

from robot_perception_ros.camera import Camera, Source  # noqa: E402
from robot_perception_ros.tracker_node import TrackerNode  # noqa: E402

CLI = os.environ.get(
    "ROBOT_PERCEPTION", str(Path(__file__).resolve().parents[3] / "target" / "release" / "robot-perception"))
ROBOT_SPEED, CAMERA_HEIGHT = 0.5, 0.6
WIDTH, HEIGHT, F = 1280, 720, 640.0


def camera_info(model="plumb_bob", d=(0.0,) * 5):
    info = CameraInfo(width=WIDTH, height=HEIGHT, distortion_model=model, d=list(d))
    info.header.frame_id = "camera_optical"
    info.k = [F, 0.0, WIDTH / 2, 0.0, F, HEIGHT / 2, 0.0, 0.0, 1.0]
    info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    info.p = [F, 0.0, WIDTH / 2, 0.0, 0.0, F, HEIGHT / 2, 0.0, 0.0, 0.0, 1.0, 0.0]
    return info


@pytest.mark.parametrize("model, d", [
    ("plumb_bob", (-0.28, 0.07, 0.0002, 0.00002, 0.0)),
    ("rational_polynomial", (0.4, 0.05, 0.0001, -0.0001, 0.001, 0.7, 0.1, 0.005)),
    ("equidistant", (-0.01, 0.02, -0.01, 0.002)),
])
def test_distortion_is_removed(model, d):
    camera = Camera(camera_info(model, d), rectified=False)
    for x, y in ((0.0, 0.0), (0.5, -0.3), (-0.7, 0.4)):
        u, v = camera.distort(x, y)
        u, v = camera.undistort(F * u + camera.cx, F * v + camera.cy)
        assert math.hypot((u - camera.cx) / F - x, (v - camera.cy) / F - y) < 1e-3


def test_edges_at_the_border_stay_there():
    camera = Camera(camera_info("plumb_bob", (-0.28, 0.07, 0.0, 0.0, 0.0)), rectified=False)
    box = camera.box((640.0, 460.0), (200.0, 520.0))
    assert box[3] == HEIGHT and box[1] < 200.0


def test_unusable_cameras_are_refused():
    with pytest.raises(ValueError, match="not calibrated"):
        Camera(CameraInfo(width=640, height=480), rectified=True)
    with pytest.raises(ValueError, match="unknown distortion"):
        Camera(camera_info("something", (0.1,)), rectified=False)
    for field, index, value, problem in (("p", 2, math.nan, "not numbers"), ("r", 4, math.inf, "not numbers"),
                                         ("r", 0, 3.0, "not a rotation"), ("p", 0, 1e308, "impossible"), ("p", 6, 1e9, "impossible")):
        info = camera_info()
        if field == "r":
            info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        getattr(info, field)[index] = value
        with pytest.raises(ValueError, match=problem):
            Camera(info, rectified=True)


class Scene(Node):
    """A robot that drives at 0.5 m/s, a standing and a walking person."""

    def __init__(self, cameras=None):
        super().__init__("camera_scene")
        self.tf = TransformBroadcaster(self)
        # name: where it looks, degrees to the left
        self.cameras = {name + "/" if name else "": math.radians(yaw) for name, yaw in (cameras or {"": 0.0}).items()}
        self.pub = {c: self.create_publisher(Detection2DArray, c + "detections", 10) for c in self.cameras}
        self.colors = {c: self.create_publisher(Image, c + "colors", 10) for c in self.cameras}
        self.info = {c: self.create_publisher(CameraInfo, c + "camera_info", 10) for c in self.cameras}
        self.tracks, self.diagnostics = [], []
        self.create_subscription(ObjectWithCovarianceArray, "tracks", self.tracks.append, 10)
        self.create_subscription(DiagnosticArray, "/diagnostics", self.diagnostics.append, 10)
        self.t0 = self.get_clock().now()

    def step(self, calibrated=True, people=None, silent=(), change=None):
        now = self.get_clock().now()
        t = (now - self.t0).nanoseconds * 1e-9
        robot = TransformStamped()
        robot.header.stamp, robot.header.frame_id, robot.child_frame_id = now.to_msg(), "odom", "base_link"
        robot.transform.translation.x = ROBOT_SPEED * t
        robot.transform.rotation.w = 1.0
        transforms, messages = [robot], []
        for name, yaw in self.cameras.items():
            camera = TransformStamped()
            camera.header.stamp, camera.header.frame_id = now.to_msg(), "base_link"
            camera.child_frame_id = name.replace("/", "_") + "camera_optical"
            camera.transform.translation.z = CAMERA_HEIGHT
            # An optical frame that looks ahead, turned to the left.
            c, s = math.cos(yaw / 2) / 2, math.sin(yaw / 2) / 2
            q = camera.transform.rotation
            q.x, q.y, q.z, q.w = -c - s, c - s, s - c, c + s
            transforms.append(camera)
            msg = Detection2DArray()
            msg.header.stamp, msg.header.frame_id = now.to_msg(), camera.child_frame_id
            for x, y in people(t) if people else ((8.0, 1.0), (7.0, -2.0 + 1.0 * t)):
                dx = x - ROBOT_SPEED * t
                ahead, left = dx * math.cos(yaw) + y * math.sin(yaw), y * math.cos(yaw) - dx * math.sin(yaw)
                if ahead < 0.3 or abs(left) > ahead:  # sees 90 degrees
                    continue
                u = WIDTH / 2 - F * left / ahead
                top, bottom = (HEIGHT / 2 + F * (CAMERA_HEIGHT - z) / ahead for z in (1.7, 0.0))
                detection = Detection2D()
                detection.bbox.center.position.x, detection.bbox.center.position.y = u, (top + bottom) / 2
                detection.bbox.size_x, detection.bbox.size_y = F * 0.5 / ahead, bottom - top
                hypothesis = ObjectHypothesisWithPose()
                hypothesis.hypothesis.class_id, hypothesis.hypothesis.score = "person", 0.9
                detection.results.append(hypothesis)
                msg.detections.append(detection)
            if change is not None:
                change(msg)
            messages.append((name, msg))
        self.tf.sendTransform(transforms)
        for name, msg in messages:
            if calibrated:
                info = camera_info()
                info.header.frame_id = msg.header.frame_id
                self.info[name].publish(info)
            if name == "left/":  # takes its image before the others and sends it after them
                msg.header.stamp = (now - Duration(seconds=0.01)).to_msg()
                late = msg
            elif name not in silent:
                self.pub[name].publish(msg)
        if "left/" in self.cameras:
            time.sleep(0.02)
            self.pub["left/"].publish(late)


@contextlib.contextmanager
def tracked(scene_cameras=None, **parameters):
    """A scene and the tracker node, both running."""
    if not Path(CLI).exists():
        if REQUIRED:
            pytest.fail(f"robot-perception not built at {CLI}")
        pytest.skip(f"robot-perception not built at {CLI}")
    rclpy.init()
    try:
        tracker = TrackerNode(parameter_overrides=[
            Parameter(name, value=value) for name, value in
            {"engine_executable": CLI, "mode": "camera_only", **parameters}.items()])
        scene = Scene(scene_cameras)
        executors = []
        for node in (tracker, scene):
            executor = SingleThreadedExecutor()
            executor.add_node(node)
            threading.Thread(target=executor.spin, daemon=True).start()
            executors.append(executor)
        yield scene
        time.sleep(1.2)
        for executor in executors:
            executor.shutdown()
        tracker.destroy_node()
        scene.destroy_node()
    finally:
        rclpy.shutdown()


@pytest.mark.parametrize("cameras", [[""], ["front", "back"]])
def test_strange_boxes_cost_nothing_but_themselves(cameras):
    def add(x, height):
        def change(message):
            box = Detection2D(results=[ObjectHypothesisWithPose()])
            box.results[0].hypothesis.class_id, box.results[0].hypothesis.score = "person", 0.9
            box.bbox.center.position.x, box.bbox.center.position.y = x, 200.0
            box.bbox.size_x, box.bbox.size_y = 50.0, height
            message.detections.append(box)
        return change

    changes = {10: add(1e308, 100.0), 13: add(1e12, 100.0), 16: add(300.0, 1e-320), 19: add(math.nan, 100.0),
               22: lambda message: setattr(message.header.stamp, "sec", -5)}
    with tracked({name: 180.0 * k for k, name in enumerate(cameras)}, cameras=cameras) as scene:
        for k in range(30):
            scene.step(change=changes.get(k))
            time.sleep(0.1)
    assert len(scene.tracks) >= 27 * len(cameras), len(scene.tracks)
    messages = " ".join(s.message for a in scene.diagnostics for s in a.status)
    assert "invalid detections left out" in messages and "could not be used" in messages, messages
    assert "engine" not in messages


def test_a_person_walks_from_one_camera_into_the_next():
    """Also with cameras whose images arrive in the wrong order."""
    cameras = {"front": 0.0, "left": 90.0, "right": -90.0}

    def people(t):  # past the left side of the robot, to behind it
        return [(5.0 - 1.2 * t, 2.0)]

    with tracked(cameras, cameras=list(cameras)) as scene:
        for k in range(50):
            scene.step(people=people, silent=("right/",) if k >= 25 else ())
            time.sleep(0.1)
        messages = [s.message for a in scene.diagnostics for s in a.status]
    assert any("right: no detections" in m for m in messages), messages
    assert all(m in ("ok", "") or m.startswith("right: no detections") for m in messages[1:]), messages
    assert len(scene.tracks) >= 90
    ids = {o.id for m in scene.tracks for o in m.objects}
    assert len(ids) == 1, ids
    last = scene.tracks[-1]
    t = last.header.stamp.sec + last.header.stamp.nanosec * 1e-9 - scene.t0.nanoseconds * 1e-9
    p, (x, y) = last.objects[0].pose.pose.position, people(t)[0]
    assert math.hypot(p.x - x, p.y - y) < 0.35, (p.x, p.y, t)
    stamps = [m.header.stamp.sec * 10**9 + m.header.stamp.nanosec for m in scene.tracks]
    assert stamps == sorted(stamps)


def test_the_colors_reach_the_engine(tmp_path):
    """Those of the same image, for every box, and boxes without any are fine, too."""
    said, engine = tmp_path / "input.jsonl", tmp_path / "engine"
    engine.write_text(f'#!/bin/sh\ntee "{said}" | "{CLI}" "$@"\n')
    engine.chmod(0o755)
    with tracked(engine_executable=str(engine)) as scene:
        publish = scene.pub[""].publish

        def with_colors(message):
            if len(stamps) % 2 == 0:
                rows = bytes([10, 0, 0, 0, 0, 20])  # two boxes, three numbers each
                scene.colors[""].publish(Image(header=message.header, height=2, width=3, step=3, encoding="mono8", data=rows))
                even.add(message.header.stamp.sec * 10**9 + message.header.stamp.nanosec)
            stamps.append(message.header.stamp)
            publish(message)

        stamps, even = [], set()
        scene.pub[""].publish = with_colors
        for _ in range(40):
            scene.step()
            time.sleep(0.05)
    batches = [json.loads(line) for line in said.read_text().splitlines()]
    assert len(batches) >= 20 and scene.tracks
    sent = [([d.get("appearance") for d in b["detections"]], b["event_time_ns"] in even) for b in batches]
    assert all(colors == [None, None] for colors, colored in sent if not colored)
    came = [colors == [[10, 0, 0], [0, 0, 20]] for colors, colored in sent if colored]
    assert sum(came) >= 0.8 * len(came) > 5, came


def test_people_from_the_boxes_of_a_moving_camera():
    with tracked() as scene:
        for k in range(55):
            scene.step(calibrated=k >= 15)
            time.sleep(0.1)
    messages = [s.message for a in scene.diagnostics for s in a.status]
    assert any("no camera_info" in m for m in messages), messages
    assert len(scene.tracks) >= 30
    last = scene.tracks[-1]
    assert last.header.frame_id == "odom" and len(last.objects) == 2
    t = last.header.stamp.sec + last.header.stamp.nanosec * 1e-9 - scene.t0.nanoseconds * 1e-9
    standing, walking = sorted(last.objects, key=lambda o: abs(o.twist.twist.linear.y))
    for person, x, y, speed in ((standing, 8.0, 1.0, 0.0), (walking, 7.0, -2.0 + t, 1.0)):
        p, v = person.pose.pose.position, person.twist.twist.linear
        assert math.hypot(p.x - x, p.y - y) < 0.3, (p.x, p.y, t)
        assert math.hypot(v.x, v.y - speed) < 0.35, (v.x, v.y)
        # Along the view less certain than across.
        assert person.pose.covariance[0] > person.pose.covariance[7]


def play(arrivals, wait=0.15):
    """Feeds (arrival, camera, stamp) in seconds as the node does; (images lost, mean time waited) after the first 10 s."""
    sources, queue, taken, lost, waits = {name: Source(name, k) for k, name in enumerate("ab")}, [], -1.0, 0, []
    events = sorted(arrivals)
    now, end = 0.0, events[-1][0] + 1.0
    while now < end:
        while events and events[0][0] <= now:
            at, name, stamp = events.pop(0)
            others = [s for s in sources.values() if s.name != name]
            sources[name].arrive(int(stamp * 1e9), at, others, wait)
            queue.append((stamp, at, name))
            queue.sort()
        while queue:
            stamp, at, name = queue[0]
            if any(now - at < s.worth_waiting(int(stamp * 1e9), now, wait) for s in sources.values() if s.name != name):
                break
            queue.pop(0)
            if at > 10.0:
                waits.append(now - at)
                lost += stamp < taken
            taken = max(taken, stamp)
        now += 0.002
    return lost, sum(waits) / len(waits)


def two_cameras(phase, delay, seconds=40):
    """Images of 10 a second; the second camera is `phase` behind the first and takes `delay` longer."""
    return [(k / 10 + shift + 0.03 + more, name, k / 10 + shift)
            for name, shift, more in (("a", 0.0, 0.0), ("b", phase, delay)) for k in range(seconds * 10)]


def in_turn(arrivals, busy):
    """The same after one detector that needs `busy` seconds for an image, takes the newest, and the cameras in turn."""
    out, free, turn, waiting = [], 0.0, {"a": -1.0, "b": -1.0}, {}
    events = sorted(arrivals)
    while events or waiting:
        if not waiting:
            free = max(free, events[0][0])
        while events and events[0][0] <= free:
            _, name, stamp = events.pop(0)
            waiting[name] = stamp
        name = min(waiting, key=turn.get)
        turn[name] = free
        free += busy
        out.append((free, name, waiting.pop(name)))
    return out


def test_waits_only_for_cameras_that_send_too_late():
    # The images of one detector on a slow CPU come in order: no waiting.
    for phase in (0.0, 0.03, 0.07):
        lost, waited = play(in_turn(two_cameras(phase, 0.0), 0.11))
        assert lost == 0 and waited < 0.005, (phase, lost, waited)
    # With a faster one a few may come in the wrong order: not worth a delay of all.
    for busy in (0.037, 0.06, 0.08):
        for phase in (0.0, 0.03, 0.05, 0.07):
            lost, waited = play(in_turn(two_cameras(phase, 0.0), busy))
            assert lost < 40 and waited < 0.05, (busy, phase, lost, waited)  # of 370 to 600
    # The second camera's images are older than those of the first that came before them.
    for phase, delay in ((0.0, 0.0), (0.09, 0.03), (0.08, 0.05), (0.05, 0.0)):
        lost, _ = play(two_cameras(phase, delay))
        assert lost <= 1, (phase, delay, lost)
    assert play(two_cameras(0.09, 0.03))[1] > 0.005


def test_images_that_begin_to_come_late_are_waited_for_but_not_a_single_one():
    def late(seconds):
        """From 20 s on, this camera needs 60 ms more for some time."""
        return [(at + (0.06 if name == "b" and 20.0 <= stamp < 20.0 + seconds else 0.0), name, stamp)
                for at, name, stamp in two_cameras(0.05, 0.0)]

    lost, waited = play(late(0.1))
    assert lost == 1 and waited < 0.002
    lost, waited = play(late(20.0))
    assert 1 <= lost <= 15 and waited > 0.005


def test_a_camera_that_was_silent_is_new_again():
    source, other = Source("a", 2), Source("b", 3)
    for k in range(100):
        source.arrive(k * 10**8, k / 10, [other], 0.05)
    assert source.worth_waiting(10**11, 9.95, 0.05) == 0.0
    source.arrive(120 * 10**8, 12.0, [other], 0.05)
    assert source.worth_waiting(13 * 10**9, 12.05, 0.05) == 0.05
