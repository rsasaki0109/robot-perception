"""ROS 2 node: 3D detections in, tracked objects (position, velocity, ID) out.

The tracking runs in `robot-perception stream`, started as a child process.
This node only moves data: it transforms each detection array into the
tracking frame with TF (at the array's stamp), writes it to the engine's
stdin, and publishes every frame the engine writes back. Arrays whose
transform has not arrived yet wait in a queue (in order) for up to
`tf_timeout` seconds instead of blocking the callback.

Subscribes:  detections (vision_msgs/Detection3DArray)
Publishes:   tracks (derived_object_msgs/ObjectWithCovarianceArray)
             tracks/markers (visualization_msgs/MarkerArray)
             tracks/smoothed (with smooth_lag > 0: the same tracks re-estimated
             with the next smooth_lag scans, published that many scans late)
             tracks/pose_jump (geometry_msgs/TransformStamped, only when the ego
             pose jumped: the transform that moved the tracks of this scan)
             tracks/pose_correction (geometry_msgs/TransformStamped, with
             follow_pose_delay or pose_correction: what the ego pose of this
             scan was corrected by, the identity if by nothing)
             /diagnostics (diagnostic_msgs/DiagnosticArray, 1 Hz: the engine's
             per-frame health, plus the node's own checks: engine process
             running, detections arriving)

The engine process is supervised: if it exits, or hangs for `engine_timeout`
seconds (it is killed then), the node restarts it with an
exponential back-off (tracks start afresh; published ids stay unique).
"""

import json
import math
import os
import signal
import subprocess
import tempfile
import threading
import time
from collections import deque

import rclpy
from derived_object_msgs.msg import ObjectWithCovariance, ObjectWithCovarianceArray
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import Point, TransformStamped
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.serialization import deserialize_message
from rclpy.subscription import Subscription
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection3DArray
from visualization_msgs.msg import Marker, MarkerArray

from robot_perception_ros import convert


def stamp_to_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def ns_to_stamp(ns):
    return Time(nanoseconds=ns).to_msg()


class TrackObject:
    """The message of one track. Building the nested messages costs far more
    than filling them, so they are kept for the next scan."""

    def __init__(self):
        self.message = ObjectWithCovariance(detection_level=ObjectWithCovariance.OBJECT_TRACKED)
        pose, twist = self.message.pose, self.message.twist
        pose.covariance = twist.covariance = convert.COVARIANCE_36
        self.linear = ((pose.pose.position, pose.covariance, "position", "position_covariance"),
                       (twist.twist.linear, twist.covariance, "velocity", "velocity_covariance"))

    def fill(self, header, track):
        message = self.message
        message.header = header
        message.id = track["id"] % (1 << 31)  # also a Marker id (int32)
        message.object_classified = track["classification"] != convert.CLASSIFICATION_UNKNOWN
        message.classification = track["classification"]
        for vector, covariance, value, block in self.linear:
            vector.x, vector.y, vector.z = track[value]
            covariance[0:3], covariance[6:9], covariance[12:15] = track[block]
        return message


class TrackMarkers:
    """The markers of one track, kept for the next scan like `TrackObject`."""

    def __init__(self):
        def marker(ns, kind, scale, color):
            out = Marker(ns=ns, type=kind, action=Marker.ADD)
            out.pose.orientation.w = 1.0
            out.scale.x, out.scale.y, out.scale.z = scale
            out.color.r, out.color.g, out.color.b, out.color.a = color
            return out

        self.body = marker("position", Marker.CYLINDER, (0.5, 0.5, 1.7), (0.2, 0.6, 1.0, 0.6))
        self.arrow = marker("velocity", Marker.ARROW, (0.08, 0.16, 0.2), (1.0, 0.5, 0.0, 1.0))
        self.arrow.points = [Point(), Point()]
        self.label = marker("label", Marker.TEXT_VIEW_FACING, (0.0, 0.0, 0.3), (1.0, 1.0, 1.0, 1.0))
        # Horizontal 95 % position ellipse, flat on the ground.
        self.disc = marker("covariance", Marker.CYLINDER, (0.0, 0.0, 0.02), (1.0, 1.0, 0.2, 0.35))
        self.all = [self.body, self.arrow, self.label, self.disc]

    def fill(self, header, track_id, track):
        (x, y, z), (vx, vy, vz) = track["position"], track["velocity"]
        for marker in self.all:
            marker.header, marker.id = header, track_id
        tail, tip = self.arrow.points
        for point, height in ((self.body.pose.position, z), (self.label.pose.position, z + 1.1),
                              (self.disc.pose.position, z - 0.85), (tail, z)):
            point.x, point.y, point.z = x, y, height
        tip.x, tip.y, tip.z = x + vx, y + vy, z + vz
        self.label.text = convert.track_label(track_id, track["id_change_probability"])
        major, minor, yaw = track["ellipse_95"]
        turn, scale = self.disc.pose.orientation, self.disc.scale
        turn.z, turn.w = math.sin(yaw / 2), math.cos(yaw / 2)
        scale.x, scale.y = max(2 * major, 0.01), max(2 * minor, 0.01)
        return self.all


class TrackerNode(Node):
    def __init__(self, **kwargs):
        super().__init__("robot_perception_node", **kwargs)
        p = self.declare_parameter
        self.tracking_frame = p("tracking_frame", "odom").value
        executable = p("engine_executable", "robot-perception").value
        mode = p("mode", "lidar_only").value
        # Pedestrian motion prior, association by distance, and no new track within
        # 0.8 m of a confirmed one (absorbs duplicate boxes; docs/evaluation.md).
        engine_args = list(p("engine_args", ["--initial-velocity-variance", "1",
                                             "--accel-spectral-density", "0.5",
                                             "--max-association-distance-m", "1.0",
                                             "--recent-track-window-ns", "0",
                                             "--min-birth-distance-m", "0.8"]).value)
        fgo_lag = p("fgo_lag", 0).value
        if fgo_lag > 0:
            engine_args += ["--fgo-lag", str(fgo_lag)]
        smooth_lag = p("smooth_lag", 0).value
        if smooth_lag > 0:
            engine_args += ["--smooth-lag", str(smooth_lag), "--smooth-realtime"]
        if p("pose_correction", False).value:
            engine_args += ["--pose-correction"]
        if p("follow_pose_delay", False).value:
            engine_args += ["--follow-pose-delay"]
        if p("reacquire", False).value:
            engine_args += ["--reacquire"]
        if p("adaptive_noise", False).value:
            engine_args += ["--adaptive-noise"]
        noise_calibration = p("noise_calibration", "").value
        if noise_calibration:
            engine_args += ["--noise-calibration", noise_calibration]
        max_speed = p("max_speed_mps", 4.0).value
        if max_speed > 0.0:
            engine_args += ["--max-speed-mps", str(max_speed)]
        # Vehicles brake harder and drive faster than people walk: with the
        # values above, a car faster than 10 m/s never gets a confirmed track
        # (docs/operations.md, "Objects other than people").
        for name, defaults in convert.CLASS_MOTION.items():
            values = ",".join(v for v in p(name, defaults).value if v)
            if values:
                engine_args += ["--" + name.replace("_", "-"), values]
        # Detector classes of static objects (poles, trees, ...): sent as
        # landmarks for pose_correction, never tracked.
        self.landmark_classes = set(p("landmark_classes", [""]).value) - {""}
        self.class_map = convert.parse_class_map(
            p("class_map", ["person:2", "pedestrian:2", "Pedestrian:2"]).value)
        self.keep_unmapped = p("keep_unmapped_classes", False).value
        # One object that the detector reports as two classes: publish it once.
        self.include_duplicates = p("publish_duplicates", False).value
        self.min_score = p("min_score", 0.0).value
        self.default_std = p("default_position_std", 0.15).value
        self.class_std = convert.parse_class_values(
            p("class_position_std", convert.CLASS_POSITION_STD).value)
        self.include_tentative = p("publish_tentative", False).value
        self.tf_timeout = Duration(seconds=p("tf_timeout", 0.1).value)
        self.input_timeout = Duration(seconds=p("input_timeout", 1.0).value)
        self.restart_engine = p("restart_engine", True).value
        self.engine_timeout = p("engine_timeout", 5.0).value
        self.hardware_id = p("diagnostics_hardware_id", "robot_perception").value

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.queue = deque()
        # Runs only while an array waits.
        self.queue_timer = self.create_timer(0.02, self.drain_queue)
        self.queue_timer.cancel()
        self.tracks_pub = self.create_publisher(ObjectWithCovarianceArray, "tracks", 10)
        self.smoothed_pub = (self.create_publisher(ObjectWithCovarianceArray, "tracks/smoothed", 10)
                             if smooth_lag > 0 else None)
        self.markers_pub = self.create_publisher(MarkerArray, "tracks/markers", 10)
        self.jump_pub = self.create_publisher(TransformStamped, "tracks/pose_jump", 10)
        corrects = {"--follow-pose-delay", "--pose-correction"} & set(engine_args)
        self.correction_pub = (self.create_publisher(TransformStamped, "tracks/pose_correction", 10)
                               if corrects else None)
        self.diagnostics_pub = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        # Short, so that old arrays do not pile up unseen before `on_message`.
        # Raw, so that the arrays skipped under overload are not decoded.
        # Humble's rclpy cannot tell when an array was received.
        on_message = self.on_message if hasattr(Subscription, "CallbackType") else lambda msg: self.on_message(msg, {})
        self.create_subscription(Detection3DArray, "detections", on_message, 3, raw=True)

        self.setup_file = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(convert.setup_document(self.tracking_frame), self.setup_file)
        self.setup_file.close()
        # So that the engine answers a scan it rejects, too: see `watch_engine`.
        if "--emit-diagnostics" not in engine_args:
            engine_args += ["--emit-diagnostics"]
        self.command = [executable, "stream", "--setup", self.setup_file.name, "--mode", mode, *engine_args]
        self.sequence = 0
        self.objects, self.markers = [], []  # reused for every scan
        self.last_marker_ids = set()
        self.last_markers_time = float("-inf")
        self.ids = convert.IdRemapper()
        self.engine_lock = threading.Lock()
        self.shutting_down = False
        self.engine_failures = 0
        self.restart_at = None
        self.health = convert.HealthSummary()
        # Since the last /diagnostics: arrays without a transform, detections
        # with a NaN or infinity.
        self.untransformed = 0
        self.invalid = 0
        self.ignored_classes = convert.IgnoredClasses()
        self.backlog = convert.Backlog(p("max_backlog", 2).value)
        self.last_message_time = None
        self.start_time = self.get_clock().now()
        self.start_engine()
        if self.engine_timeout > 0.0:
            threading.Thread(target=self.watch_engine, daemon=True).start()
        self.create_timer(1.0, self.publish_diagnostics)
        self.create_timer(0.2, self.supervise_engine)

    def start_engine(self):
        self.get_logger().info("starting engine: " + " ".join(self.command))
        # In its own session, so that Ctrl-C reaches only this node; the engine
        # ends when its input closes, also if the node is killed.
        engine = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1, start_new_session=True)
        with self.engine_lock:
            self.engine = engine
        threading.Thread(target=self.read_engine, args=(engine,), daemon=True).start()

    def supervise_engine(self):
        """Restarts the engine once its back-off delay has passed."""
        if self.restart_at is None or self.shutting_down:
            return
        if self.get_clock().now() < self.restart_at:
            return
        self.restart_at = None
        self.ids.engine_restarted()
        self.health.clear()
        self.backlog.clear()
        self.start_engine()

    def watch_engine(self, period=0.25):
        """Kills an engine that has stopped answering, so that it is restarted.
        In its own thread, as writing to such an engine blocks the others once
        the pipe is full."""
        since, silent = None, 0.0
        while not self.shutting_down:
            time.sleep(period)
            # Counted in periods: a pause of the whole computer is no hang.
            before, since = since, self.backlog.unanswered()
            silent = silent + period if since is not None and since == before else 0.0
            if silent < self.engine_timeout:
                continue
            silent = 0.0
            engine = self.engine  # without the lock, which a blocked write holds
            if engine.poll() is not None:
                continue
            text = f"engine did not answer for {self.engine_timeout:.1f} s"
            self.health.add_problem(convert.DIAGNOSTIC_ERROR, text)
            self.get_logger().error(text + "; " + ("killing it" if self.restart_engine else "restart_engine is off"))
            if self.restart_engine:
                engine.kill()

    def engine_running(self):
        with self.engine_lock:
            return self.engine.poll() is None

    def on_message(self, msg, info):
        self.last_message_time = self.get_clock().now()
        # When it reached this process, which is earlier if the node is busy.
        received = info.get("received_timestamp")
        waited = max(time.time() - received * 1e-9, 0.0) if received else 0.0
        self.queue.append((msg, time.monotonic() - waited))
        self.drain_queue()
        if self.queue and self.queue_timer.is_canceled():
            self.queue_timer.reset()

    def drain_queue(self):
        """Processes queued arrays in arrival order while their transform is
        available; drops the oldest once it has waited longer than
        `tf_timeout`. While the engine or this node is behind, only the
        newest array waits; the older ones are skipped."""
        while self.queue:
            if self.backlog.busy(time.monotonic()):
                self.backlog.skip(len(self.queue) - 1)
                while len(self.queue) > 1:
                    self.queue.popleft()
                return
            msg, received = self.queue[0]
            if isinstance(msg, bytes):
                msg = deserialize_message(msg, Detection3DArray)
                self.queue[0] = (msg, received)
            transform = self.lookup(msg)
            if transform is None:
                age = (self.get_clock().now() - Time.from_msg(msg.header.stamp)).nanoseconds
                # A stamp far ahead of the clock never gets old: it must not
                # hold up the arrays behind it.
                ahead = age < 0 and (time.monotonic() - received) * 1e9 > self.tf_timeout.nanoseconds
                if age < self.tf_timeout.nanoseconds and not ahead:
                    return
                self.queue.popleft()
                self.untransformed += 1
                self.get_logger().warning(
                    f"detections dropped: no transform {msg.header.frame_id} -> {self.tracking_frame} "
                    f"within {self.tf_timeout.nanoseconds * 1e-9:.2f} s", throttle_duration_sec=2.0)
                continue
            self.queue.popleft()
            self.on_detections(msg, received, *transform)
        self.queue_timer.cancel()

    def lookup(self, msg):
        """(rotation, translation) from the array's frame to the tracking
        frame at its stamp, or None when TF cannot answer yet."""
        if msg.header.frame_id == self.tracking_frame:
            return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0, 0.0, 0.0]
        try:
            tf = self.tf_buffer.lookup_transform(self.tracking_frame, msg.header.frame_id,
                                                 Time.from_msg(msg.header.stamp))
        except TransformException:
            return None
        q, t = tf.transform.rotation, tf.transform.translation
        return convert.quaternion_to_matrix(q.x, q.y, q.z, q.w), [t.x, t.y, t.z]

    def on_detections(self, msg, received, rotation, translation):
        detections, landmarks = [], []
        for detection in msg.detections:
            best = max(detection.results, key=lambda r: r.hypothesis.score, default=None)
            if best is not None and best.hypothesis.class_id in self.landmark_classes:
                center = detection.bbox.center.position
                position = [center.x, center.y, center.z]
                if best.hypothesis.score >= self.min_score and convert.is_finite(position):
                    landmarks.append(convert.transform_point(rotation, translation, position))
                continue
            label, score = None, 1.0
            if best is not None:
                score = best.hypothesis.score
                label = self.class_map.get(best.hypothesis.class_id)
                if label is None and not self.keep_unmapped:
                    if self.ignored_classes.ignored(best.hypothesis.class_id):
                        self.get_logger().info(f"class {best.hypothesis.class_id!r} is not in class_map: ignored")
                    continue
                self.ignored_classes.known()
            if score < self.min_score:
                continue
            center = detection.bbox.center.position
            covariance = convert.position_covariance(
                best.pose.covariance.tolist() if best is not None else [0.0] * 36,
                self.class_std.get(label, self.default_std))
            position = [center.x, center.y, center.z]
            if not convert.is_finite(position, covariance, score):
                self.invalid += 1
                continue
            detections.append({
                "position": convert.transform_point(rotation, translation, position),
                "covariance": convert.rotate_covariance(rotation, covariance),
                "class_label": label,
                "score": score,
                "shape": self.box_shape(detection.bbox, rotation),
            })

        self.sequence += 1
        line = convert.lidar_batch_record(detections, self.tracking_frame, self.sequence,
                                          stamp_to_ns(msg.header.stamp),
                                          self.get_clock().now().nanoseconds, landmarks,
                                          # Unknown when the detector already uses the tracking frame.
                                          None if msg.header.frame_id == self.tracking_frame
                                          else (rotation, translation))
        self.backlog.sent(stamp_to_ns(msg.header.stamp), received, time.monotonic())
        try:
            with self.engine_lock:
                self.engine.stdin.write(line + "\n")
                self.engine.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            self.get_logger().error("engine process is not running; detections dropped",
                                    throttle_duration_sec=2.0)

    @staticmethod
    def box_shape(bbox, rotation):
        q, size = bbox.center.orientation, bbox.size
        if q.x == q.y == q.z == q.w == 0.0:
            return None  # an orientation never set
        return convert.box_shape((size.x, size.y, size.z), convert.matmul(
            rotation, convert.quaternion_to_matrix(q.x, q.y, q.z, q.w)))

    def handle_output(self, line):
        record = convert.parse_output(line)
        if record is None:
            return
        if record.get("type") == "health":
            self.health.add(record)
            return
        frame = convert.tracks_from_record(record, self.include_tentative, self.include_duplicates)
        if frame is None:
            return
        for track in frame["tracks"]:
            track["id"] = self.ids(track["id"])
        if frame["smoothed"]:
            if self.smoothed_pub is not None:
                self.smoothed_pub.publish(self.tracks_message(frame))
        else:
            self.engine_failures = 0
            if frame["health"] is not None:
                self.health.add(frame["health"])
            if frame["pose_jump_shift"] is not None:
                self.jump_pub.publish(self.transform_message(frame, frame["pose_jump_shift"]))
            if self.correction_pub is not None:
                self.correction_pub.publish(
                    self.transform_message(frame, frame["pose_correction"] or convert.IDENTITY_4X4))
            self.publish(frame)
            self.backlog.published(frame["timestamp_ns"], time.monotonic())

    def read_engine(self, engine):
        for line in engine.stdout:
            self.backlog.output(True, time.monotonic())
            self.handle_output(line)
            self.backlog.output(False, time.monotonic())
        code = engine.wait()
        if self.shutting_down:
            return
        self.engine_failures += 1
        delay = convert.restart_delay(self.engine_failures)
        self.health.add_problem(convert.DIAGNOSTIC_ERROR, f"engine exited with code {code}")
        if self.restart_engine:
            self.get_logger().error(f"engine exited with code {code}; restarting in {delay:.1f} s")
            self.restart_at = self.get_clock().now() + Duration(seconds=delay)
        else:
            self.get_logger().error(f"engine exited with code {code}")

    def publish_diagnostics(self):
        health, problems = self.health.take()
        overload, delay_values = self.backlog.take()
        problems.extend(overload)
        unknown, class_values = self.ignored_classes.report()
        problems.extend(unknown)
        if self.untransformed:
            problems.append((convert.DIAGNOSTIC_ERROR, f"no transform to {self.tracking_frame}: "
                             f"{self.untransformed} scans dropped"))
        if self.invalid:
            problems.append((convert.DIAGNOSTIC_WARN, f"{self.invalid} invalid detections left out"))
        self.untransformed = self.invalid = 0
        if not self.engine_running():
            problems.append((convert.DIAGNOSTIC_ERROR, "engine process not running"
                             + (", restarting" if self.restart_engine else "")))
        now = self.get_clock().now()
        silent_since = self.last_message_time or self.start_time
        if now - silent_since > self.input_timeout:
            silent = (now - silent_since).nanoseconds * 1e-9
            problems.append((convert.DIAGNOSTIC_ERROR, f"no detections for {silent:.1f} s"))
        level, message, values = convert.diagnostic_status(health, problems)
        status = DiagnosticStatus(level=bytes([level]), name=f"{self.get_name()}: tracking",
                                  message=message, hardware_id=self.hardware_id,
                                  values=[KeyValue(key=k, value=v) for k, v in values + delay_values + class_values])
        array = DiagnosticArray(status=[status])
        array.header.stamp = now.to_msg()
        self.diagnostics_pub.publish(array)

    def transform_message(self, frame, matrix):
        """A row-major 4x4 transform within the tracking frame at the scan."""
        msg = TransformStamped()
        msg.header.stamp = ns_to_stamp(frame["timestamp_ns"])
        msg.header.frame_id = msg.child_frame_id = self.tracking_frame
        t, q = msg.transform.translation, msg.transform.rotation
        t.x, t.y, t.z = matrix[3], matrix[7], matrix[11]
        q.x, q.y, q.z, q.w = convert.matrix_to_quaternion(matrix)
        return msg

    def tracks_message(self, frame):
        """Valid until the next call: the objects in it are used again."""
        tracks = frame["tracks"]
        while len(self.objects) < len(tracks):
            self.objects.append(TrackObject())
        array = ObjectWithCovarianceArray()
        array.header.stamp = ns_to_stamp(frame["timestamp_ns"])
        array.header.frame_id = self.tracking_frame
        array.objects = [obj.fill(array.header, track) for obj, track in zip(self.objects, tracks)]
        return array

    def publish(self, frame):
        array = self.tracks_message(frame)
        self.tracks_pub.publish(array)
        # Markers cost more than all the rest: only for someone who looks at
        # them, and once per second while behind.
        now = time.monotonic()
        if self.markers_pub.get_subscription_count() and (
                not self.backlog.behind() or now - self.last_markers_time >= 1.0):
            self.last_markers_time = now
            self.publish_markers(frame, array)

    def publish_markers(self, frame, array):
        tracks = frame["tracks"]
        while len(self.markers) < len(tracks):
            self.markers.append(TrackMarkers())
        markers = MarkerArray()
        ids = set()
        for obj, own, track in zip(array.objects, self.markers, tracks):
            ids.add(obj.id)
            markers.markers += own.fill(array.header, obj.id, track)
        for stale in self.last_marker_ids - ids:
            for ns in ("position", "velocity", "label", "covariance"):
                marker = Marker(header=array.header, ns=ns, id=stale, action=Marker.DELETE)
                markers.markers.append(marker)
        self.last_marker_ids = ids
        self.markers_pub.publish(markers)

    def destroy_node(self):
        self.shutting_down = True
        if self.engine.poll() is None:
            self.engine.stdin.close()
            try:
                self.engine.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.engine.kill()
        os.unlink(self.setup_file.name)
        super().destroy_node()


def main():
    rclpy.init()
    node = TrackerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # On Ctrl-C both the terminal and `ros2 launch` send SIGINT; the second
        # one must not interrupt the cleanup.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
