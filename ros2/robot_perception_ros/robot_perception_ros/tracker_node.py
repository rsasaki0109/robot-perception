"""ROS 2 node: 3D detections in, tracked objects (position, velocity, ID) out.

The tracking runs in `robot-perception stream`, started as a child process.
This node only moves data: it transforms each detection array into the
tracking frame with TF (at the array's stamp), writes it to the engine's
stdin, and publishes every frame the engine writes back. Arrays whose
transform has not arrived yet wait in a queue (in order) for up to
`tf_timeout` seconds instead of blocking the callback.

Subscribes:  detections (vision_msgs/Detection3DArray)
             or, with mode camera_only, detections (vision_msgs/Detection2DArray)
             and camera_info (sensor_msgs/CameraInfo): people are placed where
             their boxes say they stand on the ground. Several `cameras`:
             <name>/detections and <name>/camera_info for each. If the detector
             node sends `colors` for the boxes, people who cross are told apart
             by them, too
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
import subprocess
import tempfile
import threading
import time
import traceback
from collections import deque

from derived_object_msgs.msg import ObjectWithCovarianceArray
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import TransformStamped
from rclpy.clock import ClockType
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.subscription import Subscription
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection2DArray, Detection3DArray
from visualization_msgs.msg import MarkerArray

from robot_perception_ros import blind, camera, convert, detections, markers, tracks
from robot_perception_ros.running import run
from robot_perception_ros.templates import ArrayWriter


def ns_to_stamp(ns):
    return Time(nanoseconds=ns).to_msg()


class TrackerNode(Node):
    MAX_WAITING = 50  # arrays in the subscription; more in one pause are lost without being counted
    MAX_ARRIVED = 3  # of those the newest that are used, unless `max_backlog` is 0
    GIVE_UP_S, GIVE_UP = 3.0, 5  # without any tracks that could be published, and with so many that could not, the node ends

    def __init__(self, **kwargs):
        super().__init__("robot_perception_node", **kwargs)
        p = self.declare_parameter
        self.tracking_frame = p("tracking_frame", "odom").value
        executable = p("engine_executable", "robot-perception").value
        mode = p("mode", "lidar_only").value
        # Pedestrian motion prior, association by distance, and no new track within
        # 0.8 m of a confirmed one (absorbs duplicate boxes; docs/evaluation.md).
        # From a camera the distance is much less certain than the direction:
        # there the association goes by the covariance (docs/camera-only.md).
        self.camera_only = mode in ("camera_only", "camera-only")
        defaults = ["--initial-velocity-variance", "1",
                    "--accel-spectral-density", "0.5",
                    "--max-association-distance-m", "1.0",
                    "--recent-track-window-ns", "0",
                    "--min-birth-distance-m", "0.8"]
        if self.camera_only:
            # Less acceleration than with a LiDAR: the noise of the distance is taken for speed otherwise.
            defaults = defaults[:3] + ["0.2"] + defaults[8:] + ["--coasting-penalty", "2", "--appearance-weight", "40"]
        engine_args = list(p("engine_args", defaults).value)
        # Mode camera_only: the robot's frame, z up; how high the ground is in
        # it; whether the detector sees the rectified image.
        self.base_frame = p("base_frame", "base_link").value
        ground_z = p("ground_z", 0.0).value
        person_height = p("person_height", 1.7).value
        pitch_std = p("camera_pitch_std", 0.01).value
        self.rectified = p("rectified", True).value
        # Several cameras: their names. Each has the topics <name>/detections
        # and <name>/camera_info. An image waits for older ones of the others
        # for up to `camera_wait` seconds, if they have come late before: the
        # engine takes them in order.
        names = [name for name in p("cameras", [""]).value if name]
        self.camera_wait = p("camera_wait", 0.15).value
        if names and not self.camera_only:
            raise ValueError("`cameras` needs mode camera_only")
        if len(set(names)) < len(names):
            raise ValueError("`cameras` has a name twice")
        self.sources = [camera.Source(name, camera.CAMERA_SENSOR_ID + k) for k, name in enumerate(names or [""])]
        if self.camera_only:
            engine_args += ["--ground-z", str(ground_z), "--person-height", str(person_height),
                            "--camera-pitch-std", str(pitch_std)]
        # Without tracks the Nav2 layer stops the robot. In camera_only the detector node does this.
        self.stop_when_blind = p("stop_when_blind", False).value and not self.camera_only
        if self.stop_when_blind:
            engine_args += ["--health-blind-sector-hold-ms", "0"]
        state_file = p("state_file", "").value
        self.blind = blind.BlindDirection(state_file if self.stop_when_blind else "")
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
        self.queue = deque()  # (array, when it was received, `self.waiting` at that time, its source)
        self.waiting = convert.AwakeClock()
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
        # Long, so that `on_message` can count what came while the node was
        # busy; it leaves out all but the newest. Raw, so that those are not
        # decoded.
        # Humble's rclpy cannot tell when an array was received.
        self.array_type, self.read_array = ((Detection2DArray, camera.read) if self.camera_only
                                            else (Detection3DArray, detections.read))
        self.camera_names = {source.sensor_id: source.name for source in self.sources}
        for source in self.sources:
            self.subscribe(source)

        # With several cameras: which topic is whose.
        self.topic_values = [(f"{what} {source.name}", subscription.topic_name) for source in self.sources if source.name
                             for what, subscription in (("camera_info", source.info_subscription), ("detections", source.subscription))]

        self.setup_file = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump((camera if self.camera_only else convert).setup_document(self.tracking_frame), self.setup_file)
        self.setup_file.close()
        # So that the engine answers a scan it rejects, too: see `watch_engine`.
        if "--emit-diagnostics" not in engine_args:
            engine_args += ["--emit-diagnostics"]
        self.command = [executable, "stream", "--setup", self.setup_file.name, "--mode", mode, *engine_args]
        self.objects = ArrayWriter(tracks.Objects(), self.tracking_frame)
        self.markers = ArrayWriter(markers.Markers(), self.tracking_frame)
        self.last_marker_ids = set()
        self.last_markers_time = float("-inf")
        self.ids = convert.IdRemapper(p("ids_since", 0.0).value, time.monotonic())
        self.engine_lock = threading.Lock()
        self.engine = None
        self.shutting_down = False
        self.engine_failures = 0
        self.restart_at = None
        self.failing, self.gave_up = None, None  # (since when no tracks could be published, how many frames); the last error
        self.health = convert.HealthSummary()
        # Since the last /diagnostics: arrays without a transform, detections
        # with a NaN or infinity.
        self.untransformed = 0
        self.invalid = 0
        self.unusable = 0
        self.too_many = 0  # left out because of `max_detections`
        self.max_detections = p("max_detections", 500).value
        self.ignored_classes = convert.IgnoredClasses()
        self.max_backlog = p("max_backlog", 2).value
        self.backlog = convert.Backlog(self.max_backlog * len(self.sources), p("max_age", 0.5).value)
        self.start_time = self.get_clock().now()
        self.start_engine()
        if self.engine_timeout > 0.0:
            threading.Thread(target=self.watch_engine, daemon=True).start()
        self.create_timer(1.0, self.publish_diagnostics)
        self.create_timer(0.2, self.supervise_engine)

    def start_engine(self):
        command = self.command + self.blind.engine_args()
        self.get_logger().info("starting engine: " + " ".join(command))
        # In its own session, so that Ctrl-C reaches only this node; the engine
        # ends when its input closes, also if the node is killed.
        engine = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1, start_new_session=True)
        with self.engine_lock:
            self.engine = engine
        threading.Thread(target=self.read_engine, args=(engine,), daemon=True).start()

    def supervise_engine(self):
        """Restarts the engine once its back-off delay has passed."""
        if self.gave_up is not None:
            raise RuntimeError(f"no tracks could be published for more than {self.GIVE_UP_S:.0f} s") from self.gave_up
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
            if silent >= self.engine_timeout:
                silent = 0.0
                self.engine_hangs()

    def engine_hangs(self):
        engine = self.engine  # without the lock, which a blocked write holds
        if engine is None or engine.poll() is not None:
            return
        text = f"engine did not answer for {self.engine_timeout:.1f} s"
        self.health.add_problem(convert.DIAGNOSTIC_ERROR, text)
        self.get_logger().error(text + "; " + ("killing it" if self.restart_engine else "restart_engine is off"))
        if self.restart_engine:
            engine.kill()

    def engine_running(self):
        with self.engine_lock:
            return self.engine is not None and self.engine.poll() is None

    def subscribe(self, source):
        def with_info(msg, info):
            self.on_message(msg, info, source)

        prefix = source.name + "/" if source.name else ""
        if self.camera_only:  # before the detections: the executor takes them in this order
            source.colors_subscription = self.create_subscription(Image, prefix + "colors", source.colors_arrive, 10)
        source.subscription = self.create_subscription(
            self.array_type, prefix + "detections",
            with_info if hasattr(Subscription, "CallbackType") else lambda msg: with_info(msg, {}),
            self.MAX_WAITING, raw=True)
        if self.camera_only:
            source.info_subscription = self.create_subscription(
                CameraInfo, prefix + "camera_info", lambda info: setattr(source, "info", info),
                qos_profile_sensor_data)

    def place_camera(self, source):
        """Whether the calibration of the camera and its place on the robot are
        known; `source.problem` says what is missing."""
        info = source.info
        if source.camera is not None:
            return True
        if info is None:
            return False
        try:
            model = camera.Camera(info, self.rectified)
            tf = self.tf_buffer.lookup_transform(self.base_frame, info.header.frame_id, Time())
        except ValueError as error:
            source.problem = str(error)
            return False
        except TransformException:
            source.problem = f"no transform {info.header.frame_id} -> {self.base_frame}"
            return False
        q, t = tf.transform.rotation, tf.transform.translation
        model.place(convert.quaternion_to_matrix(q.x, q.y, q.z, q.w), [t.x, t.y, t.z])
        source.camera = model
        return True

    def on_message(self, msg, info, source):
        source.last_message_time = self.get_clock().now()
        arrays = [(msg, info), *self.arrived(source)]
        keep = self.MAX_ARRIVED if self.max_backlog else len(arrays)
        self.backlog.skip(max(len(arrays) - keep, 0))
        for msg, info in arrays[-keep:]:
            # When it reached this process, which is earlier if the node is busy.
            received = info.get("received_timestamp")
            waited = max(time.time() - received * 1e-9, 0.0) if received else 0.0
            entry = (msg, time.monotonic() - waited, self.waiting.read(time.monotonic()), source)
            if len(self.sources) == 1:
                self.queue.append(entry)
            else:
                self.sort_in(entry)
        self.drain_queue()
        if self.queue and self.queue_timer.is_canceled():
            self.queue_timer.reset()

    def read_usable(self, data):
        """The `Detections` of a serialized array, or None if it cannot be used at all."""
        try:
            array = self.read_array(data)
        except Exception as error:  # other languages can send texts that are not UTF-8, for example
            problem = f"{type(error).__name__}: {error}"
        else:
            if array.stamp_ns >= 0:
                return array
            problem = "its time stamp is negative"  # ROS has no such times
        self.unusable += 1
        self.get_logger().error(f"detections not used: {problem}", throttle_duration_sec=5.0)
        return None

    def sort_in(self, entry):
        """Several cameras: the queue is in the order of the stamps."""
        msg, received, since, source = entry
        msg = self.read_usable(msg)
        if msg is None:
            return
        source.arrive(msg.stamp_ns, received, [s for s in self.sources if s is not source], self.camera_wait)
        at = len(self.queue)
        while at > 0 and self.queue[at - 1][0].stamp_ns > msg.stamp_ns:
            at -= 1
        self.queue.insert(at, (msg, received, since, source))

    def arrived(self, source):
        """Takes the arrays that wait in the subscription: [(serialized, info)]."""
        arrays, handle = [], source.subscription.handle
        with handle:
            while len(arrays) < self.MAX_WAITING and (taken := handle.take_message(self.array_type, True)):
                arrays.append(taken)
        return arrays

    def keep_newest(self):
        """Leaves only the newest waiting array of each source; how many went."""
        newest = {entry[3].sensor_id: entry for entry in self.queue}
        kept = [entry for entry in self.queue if newest[entry[3].sensor_id] is entry]
        gone = len(self.queue) - len(kept)
        self.queue = deque(kept)
        return gone

    def drain_queue(self):
        """Processes queued arrays in order while their transform is
        available; drops the oldest once it has waited longer than
        `tf_timeout`. That is counted from when this node got to it, without
        times when the node stood still: after those its transform may have
        arrived but not been read yet. While the engine or this node is behind,
        only the newest array of each camera waits; the older ones are skipped."""
        if self.camera_only:
            unplaced = [s.sensor_id for s in self.sources if not self.place_camera(s)]
            if unplaced:
                if len(self.sources) == 1:
                    self.keep_newest()  # it waits for its camera
                    return
                self.queue = deque(e for e in self.queue if e[3].sensor_id not in unplaced)
        while self.queue:
            if self.backlog.busy(time.monotonic()):
                self.backlog.skip(self.keep_newest())
                return
            msg, received, since, source = self.queue[0]
            if isinstance(msg, bytes):
                msg = self.read_usable(msg)
                if msg is None:
                    self.queue.popleft()
                    continue
                self.queue[0] = (msg, received, since, source)
            waited = self.waiting.read(time.monotonic()) - since
            if any(waited < other.worth_waiting(msg.stamp_ns, time.monotonic(), self.camera_wait)
                   for other in self.sources if other is not source):
                return
            transform = self.lookup(msg)
            if transform is None:
                if waited < self.tf_timeout.nanoseconds * 1e-9:
                    return
                self.queue.popleft()
                self.untransformed += 1
                self.get_logger().warning(
                    f"detections dropped: no transform {self.source_frame(msg)} -> {self.tracking_frame} "
                    f"within {self.tf_timeout.nanoseconds * 1e-9:.2f} s", throttle_duration_sec=2.0)
                continue
            self.queue.popleft()
            self.on_detections(msg, received, source, *transform)
        self.queue_timer.cancel()

    def source_frame(self, msg):
        return self.base_frame if self.camera_only else msg.frame_id

    def lookup(self, msg):
        """(rotation, translation) from the array's frame (`camera_only`: the
        robot's) to the tracking frame at its stamp, or None when TF cannot
        answer yet."""
        frame = self.source_frame(msg)
        if frame == self.tracking_frame:
            return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0, 0.0, 0.0]
        try:
            tf = self.tf_buffer.lookup_transform(self.tracking_frame, frame,
                                                 Time(nanoseconds=msg.stamp_ns, clock_type=ClockType.ROS_TIME))
        except TransformException:
            return None
        q, t = tf.transform.rotation, tf.transform.translation
        return convert.quaternion_to_matrix(q.x, q.y, q.z, q.w), [t.x, t.y, t.z]

    def on_detections(self, msg, received, source, rotation, translation):
        accepted, landmarks = [], []
        colors = source.colors_of(msg.stamp_ns, len(msg.items)) if self.camera_only else [None] * len(msg.items)
        for (name, score, covariance, position, orientation, size), color in zip(msg.items, colors):
            if name is not None and name in self.landmark_classes:
                if score >= self.min_score and convert.is_finite(position):
                    landmarks.append(convert.transform_point(rotation, translation, position))
                continue
            label = None
            if name is not None:
                label = self.class_map.get(name)
                if label is None and not self.keep_unmapped:
                    if self.ignored_classes.ignored(name):
                        self.get_logger().info(f"class {name!r} is not in class_map: ignored")
                    continue
                self.ignored_classes.known()
            if score < self.min_score:
                continue
            if self.camera_only:
                box = source.camera.box(position, size) if convert.is_finite((*position, *size), (), score) and min(size) > 0.0 else None
                # Not all numbers are left apart by the lens, or if they are large.
                if box is not None and convert.is_finite(box) and box[0] < box[2] and box[1] < box[3]:
                    accepted.append((box, label, score, color))
                else:
                    self.invalid += 1
                continue
            covariance = convert.position_covariance(covariance, self.class_std.get(label, self.default_std))
            if not convert.is_finite(position, covariance, score):
                self.invalid += 1
                continue
            position, covariance = convert.transform_point(rotation, translation, position), convert.rotate_covariance(rotation, covariance)
            if not convert.is_finite(position, covariance):  # too large
                self.invalid += 1
                continue
            accepted.append({
                "position": position,
                "covariance": covariance,
                "class_label": label,
                "score": score,
                "shape": self.box_shape(orientation, size, rotation),
            })

        if 0 < self.max_detections < len(accepted):
            self.too_many += len(accepted) - self.max_detections
            score_of = (lambda d: d[2]) if self.camera_only else (lambda d: d["score"])
            accepted = sorted(accepted, key=score_of, reverse=True)[:self.max_detections]

        source.sequence += 1
        now_ns = self.get_clock().now().nanoseconds
        if self.camera_only:
            line = camera.batch_record(accepted, source, msg.stamp_ns, now_ns, (rotation, translation))
        else:
            line = convert.lidar_batch_record(accepted, self.tracking_frame, source.sequence, msg.stamp_ns,
                                              now_ns, landmarks,
                                              # Unknown when the detector already uses the tracking frame.
                                              None if msg.frame_id == self.tracking_frame
                                              else (rotation, translation))
        self.backlog.sent(msg.stamp_ns, received, time.monotonic())
        try:
            with self.engine_lock:
                self.engine.stdin.write(line + "\n")
                self.engine.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            self.get_logger().error("engine process is not running; detections dropped",
                                    throttle_duration_sec=2.0)

    @staticmethod
    def box_shape(orientation, size, rotation):
        if not 1e-6 < sum(v * v for v in orientation) < 1e6:
            return None  # never set, or not a number
        return convert.box_shape(size, convert.matmul(rotation, convert.quaternion_to_matrix(*orientation)))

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
            track["id"] = self.ids(track["id"]) % (1 << 31)  # also a Marker id (int32)
        if frame["smoothed"]:
            if self.smoothed_pub is not None:
                self.publish_tracks(self.smoothed_pub, frame)
        else:
            self.engine_failures = 0
            if frame["health"] is not None:
                health = convert.with_camera_names(frame["health"], self.camera_names)
                self.health.add(health)
                for key, text in (health.get("camera_angles") or {}).items():
                    if key.startswith("camera_no_position"):  # else there are just no tracks
                        self.get_logger().warning(f"{key}: {text}", throttle_duration_sec=10.0)
            if frame["pose_jump_shift"] is not None:
                self.jump_pub.publish(self.transform_message(frame, frame["pose_jump_shift"]))
            if self.correction_pub is not None:
                self.correction_pub.publish(
                    self.transform_message(frame, frame["pose_correction"] or convert.IDENTITY_4X4))
            direction = (frame["health"] or {}).get("blind_direction_deg") if self.stop_when_blind else None
            self.blind.set(direction)
            if direction is None:
                self.publish(frame)
            else:
                text = f"no tracks are published: people around {direction:.0f} deg were lost at once, is the LiDAR covered?"
                self.health.add_problem(convert.DIAGNOSTIC_ERROR, text)
                self.get_logger().error(text, throttle_duration_sec=5.0)
            self.failing = None
            stamp_ns = frame["timestamp_ns"]
            self.backlog.published(stamp_ns, time.monotonic(),
                                   (self.get_clock().now().nanoseconds - stamp_ns) * 1e-9)

    def output_failed(self, error, now):
        """A frame whose tracks could not be published is left out. If no other gets through, the node ends, so that the
        launch file starts it again."""
        self.backlog.clear()  # nothing waits for this one
        text = f"tracks not published: {type(error).__name__}: {error}"
        self.health.add_problem(convert.DIAGNOSTIC_ERROR, text)
        self.get_logger().error(f"{text}\n{traceback.format_exc()}", throttle_duration_sec=5.0)
        since, count = self.failing or (now, 0)
        self.failing = since, count + 1
        if now - since > self.GIVE_UP_S and count >= self.GIVE_UP:
            self.gave_up = error  # raised where it ends the node

    def read_engine(self, engine):
        for line in engine.stdout:
            self.backlog.output(True, time.monotonic())
            try:
                self.handle_output(line)
            except Exception as error:
                # Goes on reading in any case: without this thread there are no tracks any more, and the engine cannot end.
                if self.context.ok() and not self.shutting_down:  # else told to end meanwhile, which is no error
                    self.output_failed(error, time.monotonic())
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
        if self.blind.degrees is not None:
            self.blind.save()
        if self.blind.problem:
            problems.append((convert.DIAGNOSTIC_WARN, f"after a restart the robot would not know what is blind: {self.blind.problem}"))
        overload, delay_values = self.backlog.take(time.monotonic())
        problems.extend(overload)
        unknown, class_values = self.ignored_classes.report()
        problems.extend(unknown)
        if self.untransformed:
            problems.append((convert.DIAGNOSTIC_ERROR, f"no transform to {self.tracking_frame}: "
                             f"{self.untransformed} scans dropped"))
        if self.invalid:
            problems.append((convert.DIAGNOSTIC_WARN, f"{self.invalid} invalid detections left out"))
        if self.unusable:
            problems.append((convert.DIAGNOSTIC_ERROR, f"{self.unusable} arrays of detections could not be used, see the log"))
        if self.too_many:
            problems.append((convert.DIAGNOSTIC_WARN, f"{self.too_many} detections left out: more than {self.max_detections} at once (max_detections)"))
        self.untransformed = self.invalid = self.unusable = self.too_many = 0
        if self.camera_only:
            problems.extend((convert.DIAGNOSTIC_ERROR, s.label(s.problem)) for s in self.sources if s.camera is None)
        if not self.engine_running():
            problems.append((convert.DIAGNOSTIC_ERROR, "engine process not running"
                             + (", restarting" if self.restart_engine else "")))
        now = self.get_clock().now()
        for source in self.sources:
            silent_since = source.last_message_time or self.start_time
            if now - silent_since > self.input_timeout:
                silent = (now - silent_since).nanoseconds * 1e-9
                problems.append((convert.DIAGNOSTIC_ERROR, source.label(f"no detections for {silent:.1f} s")))
        level, message, values = convert.diagnostic_status(health, problems)
        status = DiagnosticStatus(level=bytes([level]), name=f"{self.get_name()}: tracking",
                                  message=message, hardware_id=self.hardware_id,
                                  values=[KeyValue(key=k, value=v) for k, v in values + delay_values + class_values + self.topic_values])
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

    def publish_tracks(self, publisher, frame):
        """Returns the time stamp of the message."""
        stamp = ns_to_stamp(frame["timestamp_ns"])
        publisher.publish(self.objects.array(stamp, [tracks.values(t["id"], t) for t in frame["tracks"]]))
        return stamp

    def publish(self, frame):
        stamp = self.publish_tracks(self.tracks_pub, frame)
        # Only for someone who looks at them, and once per second while behind.
        now = time.monotonic()
        if self.markers_pub.get_subscription_count() and (
                not self.backlog.behind() or now - self.last_markers_time >= 1.0):
            self.last_markers_time = now
            self.publish_markers(stamp, frame)

    def publish_markers(self, stamp, frame):
        ids = {track["id"] for track in frame["tracks"]}
        shown = [markers.values(t["id"], t) for t in frame["tracks"]]
        shown += [markers.gone(track_id) for track_id in self.last_marker_ids - ids]
        self.markers_pub.publish(self.markers.array(stamp, shown))
        self.last_marker_ids = ids

    def destroy_node(self):
        self.shutting_down = True
        if self.engine_running():
            self.engine.stdin.close()
            try:
                self.engine.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.engine.kill()
        os.unlink(self.setup_file.name)
        super().destroy_node()


def main():
    run(TrackerNode)


if __name__ == "__main__":
    main()
