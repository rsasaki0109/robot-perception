"""End-to-end: a moving robot sees one standing and one walking person.

Detections are published in the robot frame (`base_link`) while `base_link`
moves through `odom` at 0.5 m/s, and `odom` is placed in `map` by a
localization that may jump. The tracks must come out in the tracking frame
with the standing person at rest and the walker at 1 m/s, which only holds if
the node applies TF at each detection's stamp. The other tests break the
scene (localization jump, no detections, engine crash) and check that the
tracks go on and `/diagnostics` tells.

Needs ROS 2 and a built robot-perception (ROBOT_PERCEPTION, default: the
workspace's target/release binary). Without them the tests are skipped, or
fail if REQUIRE_ROS_E2E is set (CI).
"""

import contextlib
import copy
import functools
import math
import os
import signal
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
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus  # noqa: E402
from geometry_msgs.msg import TransformStamped  # noqa: E402
from rclpy.duration import Duration  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from rclpy.time import Time  # noqa: E402
from tf2_ros import TransformBroadcaster  # noqa: E402
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose  # noqa: E402
from visualization_msgs.msg import MarkerArray  # noqa: E402

from robot_perception_ros.tracker_node import TrackerNode  # noqa: E402

CLI = os.environ.get(
    "ROBOT_PERCEPTION", str(Path(__file__).resolve().parents[3] / "target" / "release" / "robot-perception"))
ROBOT_SPEED = 0.5
JUMP_M = 3.0
STANDING, WALKING = (5.0, 1.0), (3.0, -2.0)
CAR, CAR_SPEED = (-20.0, -8.0), 12.0


def people_at(t):
    """Positions in `odom` at time t (s): a standing and a walking person."""
    return [(*STANDING, 0.9), (WALKING[0], WALKING[1] + 1.0 * t, 0.9)]


def car_at(t):
    return (CAR[0] + CAR_SPEED * t, CAR[1], 0.8)


class Scene(Node):
    def __init__(self, car=False):
        super().__init__("scene")
        self.car = car
        self.tf = TransformBroadcaster(self)
        self.pub = self.create_publisher(Detection3DArray, "detections", 10)
        self.tracks, self.smoothed, self.jumps, self.diagnostics, self.markers = [], [], [], [], []
        self.corrections = []
        self.create_subscription(ObjectWithCovarianceArray, "tracks", self.tracks.append, 10)
        self.create_subscription(ObjectWithCovarianceArray, "tracks/smoothed", self.smoothed.append, 10)
        self.create_subscription(TransformStamped, "tracks/pose_jump", self.jumps.append, 10)
        self.create_subscription(TransformStamped, "tracks/pose_correction", self.corrections.append, 10)
        self.create_subscription(DiagnosticArray, "/diagnostics", self.diagnostics.append, 10)
        self.create_subscription(MarkerArray, "tracks/markers", self.markers.append, 10)
        self.t0 = self.get_clock().now()

    def step(self, publish_detections, map_x=0.0, change=None):
        now = self.get_clock().now()
        t = (now - self.t0).nanoseconds * 1e-9
        robot_x = ROBOT_SPEED * t
        transforms = []
        for parent, child, x in (("map", "odom", map_x), ("odom", "base_link", robot_x)):
            tf = TransformStamped()
            tf.header.stamp = now.to_msg()
            tf.header.frame_id = parent
            tf.child_frame_id = child
            tf.transform.translation.x = x
            tf.transform.rotation.w = 1.0
            transforms.append(tf)
        self.tf.sendTransform(transforms)
        if not publish_detections:
            return
        msg = Detection3DArray()
        msg.header.stamp = now.to_msg()
        msg.header.frame_id = "base_link"
        objects = [("person", *p) for p in people_at(t)] + ([("car", *car_at(t)), ("truck", *car_at(t))] if self.car else [])
        for name, x, y, z in objects:
            detection = Detection3D()
            detection.bbox.center.position.x = x - robot_x
            detection.bbox.center.position.y = y
            detection.bbox.center.position.z = z
            size = detection.bbox.size
            size.x, size.y, size.z = (0.6, 0.6, 1.7) if name == "person" else (4.5, 1.9, 1.6)
            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id = name
            hypothesis.hypothesis.score = 0.6 if name == "truck" else 0.9
            detection.results.append(hypothesis)
            msg.detections.append(detection)
        if change is not None:
            change(msg)
        self.pub.publish(msg)

    def messages(self):
        """Every distinct text in /diagnostics, with its level."""
        return {(s.level, s.message) for a in self.diagnostics for s in a.status}


@contextlib.contextmanager
def running(*parameters, frame="odom", car=False):
    """The node and the scene, both spinning; yields (tracker, scene)."""
    if not Path(CLI).exists():
        if REQUIRED:
            pytest.fail(f"robot-perception not built at {CLI}")
        pytest.skip(f"robot-perception not built at {CLI}")
    rclpy.init()
    try:
        tracker = TrackerNode(parameter_overrides=[
            Parameter("engine_executable", value=CLI),
            Parameter("tracking_frame", value=frame),
            *parameters,
        ])
        scene = Scene(car)
        executors = []
        for node in (tracker, scene):
            executor = SingleThreadedExecutor()
            executor.add_node(node)
            threading.Thread(target=executor.spin, daemon=True).start()
            executors.append(executor)
        yield tracker, scene
        time.sleep(1.2)  # the last scans and one more /diagnostics
        for executor in executors:
            executor.shutdown()
        tracker.destroy_node()
        scene.destroy_node()
    finally:
        rclpy.shutdown()


def run_scene(*parameters, scans=40, frame="odom", jump_at=None, silent=range(0), crash_at=None,
              frozen=None, car=False, changes=None):
    """Runs the node for `scans` scans (10 Hz) and returns the scene with the
    messages it received. From scan `jump_at` on the localization is off by
    `JUMP_M`; the scans in `silent` are not published; at scan `crash_at` the
    engine process is killed; it is stopped during the scans `frozen`.
    `changes` maps scans to a function that alters their detection array."""
    with running(*parameters, frame=frame, car=car) as (tracker, scene):
        # TF at 50 Hz; detections at 10 Hz, stamped after the latest TF (as on
        # a real robot, where odometry lags the sensor slightly).
        start = time.monotonic()
        for tick in range(5 * scans):
            time.sleep(max(start + 0.02 * tick - time.monotonic(), 0.0))
            scan, phase = divmod(tick, 5)
            map_x = JUMP_M if jump_at is not None and scan >= jump_at else 0.0
            scene.step(phase == 4 and scan not in silent, map_x, (changes or {}).get(scan))
            if scan == crash_at and phase == 0:
                tracker.engine.kill()
            if frozen and phase == 0 and scan in (frozen.start, frozen.stop):
                tracker.engine.send_signal(signal.SIGSTOP if scan == frozen.start else signal.SIGCONT)
    return scene


def ids(message):
    return {o.id for o in message.objects}


def test_tracks_are_in_odom_with_velocity():
    scene = run_scene()
    assert len(scene.tracks) > 30, f"only {len(scene.tracks)} track messages"
    last = scene.tracks[-1]
    assert last.header.frame_id == "odom"
    assert len(last.objects) == 2, [o.id for o in last.objects]
    standing = min(last.objects, key=lambda o: abs(o.pose.pose.position.x - STANDING[0]))
    walking = min(last.objects, key=lambda o: abs(o.pose.pose.position.x - WALKING[0]))
    assert abs(standing.pose.pose.position.y - STANDING[1]) < 0.2
    assert abs(standing.twist.twist.linear.x) < 0.15 and abs(standing.twist.twist.linear.y) < 0.15
    assert abs(walking.twist.twist.linear.y - 1.0) < 0.15
    assert abs(walking.twist.twist.linear.x) < 0.15
    assert standing.classification == standing.CLASSIFICATION_PEDESTRIAN
    # Identities stay the same over the run.
    seen = set().union(*(ids(m) for m in scene.tracks[len(scene.tracks) // 2:]))
    assert len(seen) == 2, seen
    assert not scene.jumps and not scene.corrections
    assert len(scene.markers) > 30


def test_a_car_is_tracked_next_to_people():
    """The detector reports the car as a truck too: it is published once."""
    scene = run_scene(Parameter("class_map", value=["person:2", "car:1", "truck:5"]), car=True)
    cars = [o for m in scene.tracks[len(scene.tracks) // 2:] for o in m.objects
            if o.classification == o.CLASSIFICATION_CAR]
    assert len(cars) > 10 and len({o.id for o in cars}) == 1, [o.id for o in cars]
    assert abs(cars[-1].twist.twist.linear.x - CAR_SPEED) < 0.5
    assert len(scene.tracks[-1].objects) == 3
    # The detections carry no covariance: a car's centre is taken as less certain.
    last = {o.classification: o.pose.covariance[0] for o in scene.tracks[-1].objects}
    assert last[cars[-1].CLASSIFICATION_CAR] > 1.5 * last[cars[-1].CLASSIFICATION_PEDESTRIAN]


def test_smoothed_tracks_are_published_late_with_the_same_ids():
    scene = run_scene(Parameter("smooth_lag", value=5))
    assert len(scene.tracks) > 30 and len(scene.smoothed) > 25, (len(scene.tracks), len(scene.smoothed))
    # Real-time messages keep coming; smoothed ones trail by five scans.
    stamps = [(m.header.stamp.sec, m.header.stamp.nanosec) for m in scene.tracks]
    last_smoothed = max((m.header.stamp.sec, m.header.stamp.nanosec) for m in scene.smoothed)
    assert 4 <= len(stamps) - 1 - stamps.index(last_smoothed) <= 6
    by_stamp = {(m.header.stamp.sec, m.header.stamp.nanosec): m for m in scene.tracks}
    compared = 0
    for message in scene.smoothed:
        realtime = by_stamp.get((message.header.stamp.sec, message.header.stamp.nanosec))
        if realtime is not None:
            assert ids(message) == ids(realtime)
            compared += 1
    assert compared > 10
    walking = min(scene.smoothed[-1].objects, key=lambda o: abs(o.pose.pose.position.x - WALKING[0]))
    assert abs(walking.twist.twist.linear.y - 1.0) < 0.15


def test_a_localization_jump_moves_the_tracks_and_keeps_the_ids():
    # At scan 23 so that the fault lies between two diagnostics.
    scene = run_scene(frame="map", jump_at=23)
    assert ids(scene.tracks[15]) == ids(scene.tracks[-1]) and len(ids(scene.tracks[-1])) == 2
    standing = min(scene.tracks[-1].objects, key=lambda o: abs(o.pose.pose.position.y - STANDING[1]))
    assert abs(standing.pose.pose.position.x - STANDING[0] - JUMP_M) < 0.2
    assert abs(standing.twist.twist.linear.x) < 0.3
    # TF interpolates, so a scan stamped within the jump may get a part of it.
    assert 1 <= len(scene.jumps) <= 2
    assert abs(sum(j.transform.translation.x for j in scene.jumps) - JUMP_M) < 0.1
    assert all(j.header.frame_id == "map" for j in scene.jumps)
    warnings = [m for level, m in scene.messages() if level == DiagnosticStatus.WARN]
    assert any("pose_jump" in m for m in warnings), scene.messages()


def test_ids_survive_two_seconds_without_detections():
    scene = run_scene(scans=55, silent=range(20, 40))
    assert ids(scene.tracks[15]) == ids(scene.tracks[-1]) and len(ids(scene.tracks[-1])) == 2
    errors = [m for level, m in scene.messages() if level == DiagnosticStatus.ERROR]
    assert any("no detections" in m for m in errors), scene.messages()


def test_a_crashed_engine_is_restarted_with_new_ids():
    scene = run_scene(scans=45, crash_at=20)
    before, after = ids(scene.tracks[15]), ids(scene.tracks[-1])
    assert len(after) == 2 and not before & after, (before, after)
    errors = [m for level, m in scene.messages() if level == DiagnosticStatus.ERROR]
    assert any("engine" in m for m in errors), scene.messages()


@pytest.mark.parametrize("failing", [{20}, set(range(20, 30))])
def test_tracks_that_cannot_be_published_cost_only_their_scan(monkeypatch, failing):
    """An error in the thread that reads the engine must not end it: nothing else brings the tracks back."""
    publish, count = TrackerNode.publish, [0]

    def broken(self, frame):
        count[0] += 1
        if count[0] in failing:
            raise RuntimeError("something unexpected")
        publish(self, frame)

    monkeypatch.setattr(TrackerNode, "publish", broken)
    scene = run_scene(scans=45)
    assert len(scene.tracks) >= 42 - len(failing)
    assert ids(scene.tracks[15]) == ids(scene.tracks[-1]) and len(ids(scene.tracks[-1])) == 2
    last = scene.tracks[-1].header.stamp
    assert abs(last.sec + 1e-9 * last.nanosec - scene.t0.nanoseconds * 1e-9 - 4.48) < 0.15
    errors = [m for level, m in scene.messages() if level == DiagnosticStatus.ERROR]
    assert any("something unexpected" in m for m in errors), scene.messages()
    assert not any("engine" in m for m in errors), "it goes on"


def test_a_hanging_engine_is_restarted():
    # Stopped for good, with so much waiting that writing to it blocks.
    def crowd(message):
        message.detections.extend(copy.deepcopy(message.detections[0]) for _ in range(400))

    scene = run_scene(Parameter("engine_timeout", value=1.0), scans=60, frozen=range(20, 1000),
                      changes={scan: crowd for scan in range(20, 30)})
    before, after = ids(scene.tracks[15]), ids(scene.tracks[-1])
    assert len(after) == 2 and not before & after, (before, after)
    last_scan = scene.t0.nanoseconds * 1e-9 + 5.98
    assert abs(scene.tracks[-1].header.stamp.sec + 1e-9 * scene.tracks[-1].header.stamp.nanosec - last_scan) < 0.15
    errors = [m for level, m in scene.messages() if level == DiagnosticStatus.ERROR]
    assert any("did not answer" in m for m in errors), scene.messages()


def test_an_engine_that_rejects_everything_is_not_restarted():
    def invalid(message):
        for detection in message.detections:
            covariance = [0.0] * 36
            covariance[0] = covariance[7] = covariance[14] = 1.0
            covariance[1] = covariance[6] = 5.0  # not positive definite
            detection.results[0].pose.covariance = covariance

    scene = run_scene(Parameter("engine_timeout", value=1.0), scans=55, changes={scan: invalid for scan in range(20, 40)})
    assert ids(scene.tracks[15]) == ids(scene.tracks[-1]) and len(ids(scene.tracks[-1])) == 2
    assert not any("engine" in m for _, m in scene.messages()), scene.messages()


def test_a_slow_engine_costs_scans_but_the_tracks_catch_up():
    # Stopped for 0.8 s: at most 2 scans wait in the engine and 1 in the node.
    scene = run_scene(frozen=range(21, 29))
    assert ids(scene.tracks[15]) == ids(scene.tracks[-1]) and len(ids(scene.tracks[-1])) == 2
    assert 32 <= len(scene.tracks) <= 37, len(scene.tracks)
    stamps = [m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec for m in scene.tracks]
    assert stamps == sorted(stamps)
    last_scan = scene.t0.nanoseconds * 1e-9 + 3.98
    assert abs(stamps[-1] - last_scan) < 0.15
    warnings = [m for level, m in scene.messages() if level == DiagnosticStatus.WARN]
    assert any("scans skipped" in m for m in warnings) and any("late" in m for m in warnings), scene.messages()


def test_the_age_of_the_tracks_includes_the_time_before_the_node():
    def seen_earlier(message):  # a detector that takes 0.3 s
        message.header.stamp = (Time.from_msg(message.header.stamp) - Duration(seconds=0.3)).to_msg()

    scene = run_scene(changes=dict.fromkeys(range(5, 40), seen_earlier))
    values = [{v.key: float(v.value) for v in s.values if v.key in ("processing_delay_ms", "track_age_ms")}
              for a in scene.diagnostics for s in a.status]
    slow = [v for v in values if v.get("track_age_ms", 0.0) >= 300.0]
    assert slow and all(v["track_age_ms"] - v["processing_delay_ms"] > 280.0 for v in slow), values


def test_a_pause_of_the_node_costs_no_scan_that_it_still_gets():
    # Afterwards the transforms wait to be read, as the detections do.
    with running() as (tracker, scene):
        start = time.monotonic()
        for tick in range(150):
            time.sleep(max(start + 0.02 * tick - time.monotonic(), 0.0))
            scene.step(tick % 5 == 4)
            if tick in (60, 100):
                tracker.executor.create_task(time.sleep, 0.35)
    assert not any("no transform" in m for _, m in scene.messages()), scene.messages()
    # The node uses the newest three arrays, so one of the four may go.
    assert len(scene.tracks) >= 27, len(scene.tracks)


@pytest.mark.parametrize("max_backlog", [2, 0])
def test_scans_that_come_during_a_long_pause_are_counted(max_backlog):
    with running(Parameter("max_backlog", value=max_backlog)) as (tracker, scene):
        start = time.monotonic()
        for tick in range(150):
            time.sleep(max(start + 0.02 * tick - time.monotonic(), 0.0))
            scene.step(tick % 5 == 4)
            if tick == 60:
                tracker.executor.create_task(time.sleep, 0.95)
    skipped = sum(int(m.split("overloaded: ")[1].split()[0]) for a in scene.diagnostics for s in a.status
                  for m in [s.message] if "overloaded: " in m)
    assert skipped + len(scene.tracks) == 30, (skipped, len(scene.tracks))
    assert skipped >= 5 if max_backlog else skipped == 0, skipped
    stamps = [m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec for m in scene.tracks]
    assert stamps == sorted(stamps)


def test_a_stamp_far_in_the_future_costs_only_its_scan():
    def hour_ahead(message):
        message.header.stamp.sec += 3600

    scene = run_scene(changes={20: hour_ahead})
    assert len(scene.tracks) >= 36, len(scene.tracks)
    assert ids(scene.tracks[15]) == ids(scene.tracks[-1]) and len(ids(scene.tracks[-1])) == 2
    assert any("no transform to odom: 1 scans dropped" in m for _, m in scene.messages()), scene.messages()


def test_a_missing_transform_is_an_error():
    def other_frame(message):
        message.header.frame_id = "nowhere"

    scene = run_scene(changes={scan: other_frame for scan in range(20, 40)})
    errors = [m for level, m in scene.messages() if level == DiagnosticStatus.ERROR]
    assert any("no transform to odom" in m for m in errors), scene.messages()


def test_a_class_map_without_the_detectors_classes_is_a_warning():
    def human(message):
        for detection in message.detections:
            detection.results[0].hypothesis.class_id = "human"

    scene = run_scene(scans=15, changes={scan: human for scan in range(15)})
    warnings = [m for level, m in scene.messages() if level == DiagnosticStatus.WARN]
    assert any("no detection has a class of class_map, only 'human'" in m for m in warnings), scene.messages()


def test_a_nan_costs_only_its_detection():
    def nan(message):
        broken = Detection3D(results=message.detections[0].results)
        broken.bbox.center.position.x = math.nan
        message.detections.append(broken)

    scene = run_scene(changes={scan: nan for scan in range(10, 40)})
    assert len(scene.tracks) >= 36, len(scene.tracks)
    assert len(ids(scene.tracks[-1])) == 2
    warnings = [m for level, m in scene.messages() if level == DiagnosticStatus.WARN]
    assert any("invalid detections left out" in m for m in warnings), scene.messages()


def test_strange_detections_cost_nothing_but_themselves():
    def add(change):
        def broken(message):
            detection = copy.deepcopy(message.detections[0])
            change(detection.bbox.center)
            message.detections.append(detection)
        return broken

    changes = {
        10: add(lambda center: setattr(center.position, "x", 1e308)),
        15: add(lambda center: setattr(center.orientation, "w", 1e-200)),
        20: add(lambda center: setattr(center.orientation, "w", math.nan)),
        25: lambda message: setattr(message.header.stamp, "sec", -5),
        30: lambda message: [setattr(d.results[0].pose, "covariance", [1e308] * 36) for d in message.detections[:1]],
    }
    scene = run_scene(scans=40, changes=changes)
    assert len(scene.tracks) >= 37, len(scene.tracks)
    assert ids(scene.tracks[8]) == ids(scene.tracks[-1]) and len(ids(scene.tracks[-1])) == 2
    messages = " ".join(m for _, m in scene.messages())
    assert "detections_rejected" in messages and "could not be used" in messages, scene.messages()


def test_of_too_many_detections_the_best_are_used():
    def crowd(message):
        for k in range(300):
            detection = copy.deepcopy(message.detections[0])
            detection.bbox.center.position.x, detection.bbox.center.position.y = 20.0 + k % 20, 20.0 + k // 20
            detection.results[0].hypothesis.score = 0.3
            message.detections.insert(0, detection)

    scene = run_scene(Parameter("max_detections", value=50), changes={scan: crowd for scan in range(10, 20)})
    assert len(scene.tracks) >= 37, len(scene.tracks)
    assert ids(scene.tracks[8]) <= ids(scene.tracks[-1])
    warnings = [m for level, m in scene.messages() if level == DiagnosticStatus.WARN]
    assert any("detections left out: more than 50 at once" in m for m in warnings), scene.messages()


def test_late_poses_are_corrected_and_the_correction_is_published():
    # The robot stands and turns left and right; TF is 0.15 s late. Stamps run
    # four times as fast as the clock, as the delay takes 20 s to find.
    late, people = 0.15, [(5.0, 1.0), (3.0, -4.0), (-4.0, 3.0), (-3.0, -5.0)]

    def heading(t):
        return 0.8 * math.sin(1.3 * t)

    def from_robot(yaw, x, y):
        c, s = math.cos(yaw), math.sin(yaw)
        return c * x + s * y, -s * x + c * y

    with running(Parameter("follow_pose_delay", value=True)) as (_, scene):
        first = scene.t0.nanoseconds
        start = time.monotonic()
        for scan in range(500):
            time.sleep(max(start + 0.025 * scan - time.monotonic(), 0.0))
            t = 0.1 * scan
            stamp = Time(nanoseconds=first + scan * 100_000_000).to_msg()
            tf = TransformStamped()
            tf.header.stamp, tf.header.frame_id, tf.child_frame_id = stamp, "odom", "base_link"
            yaw = heading(t - late)
            tf.transform.rotation.z, tf.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            scene.tf.sendTransform(tf)
            message = Detection3DArray()
            message.header.stamp, message.header.frame_id = stamp, "base_link"
            for person in people:
                detection = Detection3D()
                position = detection.bbox.center.position
                position.x, position.y = from_robot(heading(t), *person)
                hypothesis = ObjectHypothesisWithPose()
                hypothesis.hypothesis.class_id, hypothesis.hypothesis.score = "person", 0.9
                detection.results.append(hypothesis)
                message.detections.append(detection)
            scene.pub.publish(message)

    def time_of(header):
        return (Time.from_msg(header.stamp).nanoseconds - first) * 1e-9

    corrections = {time_of(m.header): m.transform for m in scene.corrections}
    # One for every scan; nothing is corrected before the delay is known.
    assert len(scene.tracks) > 400 and set(corrections) == {time_of(m.header) for m in scene.tracks}
    assert all(c.rotation.w == 1.0 for t, c in corrections.items() if t < 20.0)

    def largest_error(apply):
        """Of the tracks as seen from the robot, by TF alone or corrected."""
        worst = 0.0
        for message in scene.tracks:
            t = time_of(message.header)
            if t < 40.0:
                continue
            q = corrections[t].rotation
            assert q.w < 1.0 or abs(heading(t) - heading(t - late)) < 0.02
            yaw = heading(t - late) + (2.0 * math.atan2(q.z, q.w) if apply else 0.0)
            for person in people:
                seen = from_robot(heading(t), *person)
                worst = max(worst, min(math.dist(seen, from_robot(yaw, o.pose.pose.position.x, o.pose.pose.position.y))
                                       for o in message.objects))
        return worst

    assert largest_error(True) < 0.3 < 0.6 < largest_error(False)
    warnings = [v for a in scene.diagnostics for s in a.status for v in s.values]
    assert any(v.key == "pose_delay_corrected_ms" and abs(float(v.value) - 150) < 15 for v in warnings)


def four_on_the_left(message, covered):
    """The standing person and three more; not with a cover on the left."""
    for k in range(3):
        detection = copy.deepcopy(message.detections[0])
        detection.bbox.center.position.x = 1.0 + 2 * k
        detection.bbox.center.position.y = 4.0 + k % 2
        message.detections.append(detection)
    if covered:
        message.detections = [d for d in message.detections if d.bbox.center.position.y < 0.0]


def longest_gap(scene):
    times = [m.header.stamp.sec + m.header.stamp.nanosec * 1e-9 for m in scene.tracks]
    return max(b - a for a, b in zip(times, times[1:]))


@pytest.mark.parametrize("stop", [True, False])
def test_no_tracks_while_a_side_of_the_lidar_is_covered(stop):
    """Four people on the left. It is covered from scan 20 to 45, 2.5 s."""
    changes = {k: functools.partial(four_on_the_left, covered=20 <= k < 45) for k in range(70)}
    scene = run_scene(Parameter("stop_when_blind", value=stop), scans=70, changes=changes)
    gap = longest_gap(scene)
    said = any("no tracks are published" in text for _, text in scene.messages())
    if stop:
        # 2.5 s of cover, found after half a second; and 0.3 s more, as a single detection may be false.
        assert 1.9 < gap < 2.8 and said, "after half a second, until they are seen again"
    else:
        assert gap < 1.0 and not said


@pytest.mark.parametrize("covered", [True, False])
def test_a_crash_of_the_engine_does_not_end_a_cover(covered):
    """The cover: from scan 20 to 80. The engine is killed at scan 35 and runs again about 1 s later."""
    changes = {k: functools.partial(four_on_the_left, covered=covered and 20 <= k < 80) for k in range(105)}
    scene = run_scene(Parameter("stop_when_blind", value=True), scans=105, crash_at=35, changes=changes)
    assert any("engine exited" in text for _, text in scene.messages())
    gap = longest_gap(scene)
    if covered:
        assert 5.4 < gap < 6.3, "from half a second after it came until they are seen again"
    else:
        assert gap < 3.0, "only until the engine runs again"
