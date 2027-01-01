"""Checks a camera that was just mounted: `ros2 run robot_perception_ros check_camera`, while the tracker runs with
mode camera_only and people walk in front of the camera. Only listens, and finds the topics by itself."""

import argparse
import sys
import time

import rclpy
import yaml
from derived_object_msgs.msg import ObjectWithCovarianceArray
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
from rcl_interfaces.srv import GetParameters
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import ReliabilityPolicy, qos_profile_sensor_data
from rclpy.parameter import parameter_value_to_python
from rclpy.time import Time
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import CameraInfo
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection2DArray

from robot_perception_ros import check, convert

PARAMETERS = ("base_frame", "tracking_frame", "ground_z", "rectified", "max_age", "min_score")
FIND_S = 8.0  # for the discovery of the nodes
ENOUGH_S = 15.0  # it ends sooner than asked if everything is known by then ...
COMPARE_S = 45.0  # ... and waits so long if hardly anybody is seen by two cameras at once: their images may not overlap


def pose_of(tf):
    """(rotation as rows, translation)"""
    q, t = tf.rotation, tf.translation
    return convert.quaternion_to_matrix(q.x, q.y, q.z, q.w), [t.x, t.y, t.z]


class CheckNode(Node):
    def __init__(self, **options):
        super().__init__("check_camera", **options)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.tracker = None  # (name, namespace)
        self.min_score = 0.0
        self.seen = None
        self.last = {}  # topic of boxes: when the last ones came

    def topics(self, of_node, kind):
        """Names of the topics with messages of the type that a node subscribes to (`of_node` is bound to it)."""
        return sorted(name for name, types in of_node if kind in types)

    def find_tracker(self):
        """The node that takes boxes and `camera_info` and publishes tracks."""
        for name, namespace in self.get_node_names_and_namespaces():
            try:
                takes = self.get_subscriber_names_and_types_by_node(name, namespace)
                gives = self.get_publisher_names_and_types_by_node(name, namespace)
            except Exception:  # it has just ended
                continue
            infos, boxes = self.topics(takes, "sensor_msgs/msg/CameraInfo"), self.topics(takes, "vision_msgs/msg/Detection2DArray")
            tracks = self.topics(gives, "derived_object_msgs/msg/ObjectWithCovarianceArray")
            if infos and boxes and tracks:
                self.tracker = name, namespace
                return infos, boxes, min(tracks, key=len)
        return None

    def detector_images(self, topic):
        """The images of the node that publishes `topic`, if it is ours: (name, publishers, best effort)."""
        found = []
        for p in self.get_publishers_info_by_topic(topic):
            try:
                takes = self.get_subscriber_names_and_types_by_node(p.node_name, p.node_namespace)
            except Exception:
                continue
            for kind in ("sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage"):
                for name in self.topics(takes, kind):
                    publishers = self.get_publishers_info_by_topic(name)
                    found.append((name, len(publishers), any(
                        q.qos_profile.reliability == ReliabilityPolicy.BEST_EFFORT for q in publishers)))
        return tuple(found)

    def start(self, infos, boxes, tracks):
        self.seen = seen = check.Seen(0.0)
        for topic in infos:
            c = check.Camera(topic)
            seen.cameras.append(c)
            self.create_subscription(CameraInfo, topic, lambda m, c=c: setattr(c, "info", m), qos_profile_sensor_data)
        for topic in boxes:
            b = check.Boxes(topic)
            seen.boxes.append(b)
            self.create_subscription(Detection2DArray, topic, lambda m, b=b: self.on_boxes(m, b), qos_profile_sensor_data)
        self.create_subscription(ObjectWithCovarianceArray, tracks, self.on_tracks, qos_profile_sensor_data)
        self.create_subscription(DiagnosticArray, "/diagnostics", self.on_diagnostics, 10)

    def age(self, header):
        now = self.get_clock().now()
        return (now - Time.from_msg(header.stamp, clock_type=now.clock_type)).nanoseconds * 1e-9

    def on_boxes(self, message, boxes):
        boxes.ages.append(self.age(message.header))
        self.last[boxes.topic] = time.monotonic()
        boxes.boxes += sum(any(r.hypothesis.score >= self.min_score for r in d.results) for d in message.detections)

    def on_tracks(self, message):
        self.seen.track_ages.append(self.age(message.header))
        self.seen.most_tracks = max(self.seen.most_tracks, len(message.objects))

    def on_diagnostics(self, message):
        for status in message.status:
            if status.name == f"{self.tracker[0]}: tracking":
                self.seen.diagnostics.append((status.message, {v.key: v.value for v in status.values}))
            elif status.name.endswith("image"):  # of the detector node
                topic = next((v.value for v in status.values if v.key == "detections"), None)
                for b in self.seen.boxes:
                    if b.topic == topic:
                        b.looks = status.level != DiagnosticStatus.OK, status.message

    def ask_parameters(self):
        """The tracker's parameters. A future."""
        name, namespace = self.tracker
        client = self.create_client(GetParameters, f"{namespace.rstrip('/')}/{name}/get_parameters")
        client.wait_for_service(timeout_sec=3.0)
        return client.call_async(GetParameters.Request(names=list(PARAMETERS)))

    def use_parameters(self, response):
        for name, value in zip(PARAMETERS, response.values):
            value = parameter_value_to_python(value)
            if value is not None:
                setattr(self if name == "min_score" else self.seen, name, value)

    def joints(self, frame):
        """The transforms from the base frame to `frame`, [] if that is not below the base frame."""
        parents = {name: about["parent"] for name, about in (yaml.safe_load(self.tf_buffer.all_frames_as_yaml()) or {}).items()}
        found = []
        while frame != self.seen.base_frame:
            parent = parents.get(frame)
            if parent is None or len(found) > len(parents):
                return []
            try:
                tf = self.tf_buffer.lookup_transform(parent, frame, Time()).transform
            except TransformException:
                return []
            found.insert(0, (parent, frame, *pose_of(tf)))
            frame = parent
        return found

    def finish(self, seconds):
        """What there is to know at the end."""
        self.seen.seconds = seconds
        names = {}
        for _, values in self.seen.diagnostics:
            for key, topic in values.items():
                what, _, name = key.partition(" ")
                if what in ("camera_info", "detections"):
                    names[topic] = name
        for topic in (*self.seen.cameras, *self.seen.boxes):
            topic.name = names.get(topic.topic, "")
        for c in self.seen.cameras:
            c.publishers = self.count_publishers(c.topic)
            if c.info is None:
                continue
            try:
                tf = self.tf_buffer.lookup_transform(self.seen.base_frame, c.info.header.frame_id, Time()).transform
            except TransformException as error:
                c.transform_error = str(error)
                continue
            c.transform = pose_of(tf)
            c.joints = self.joints(c.info.header.frame_id)
        for b in self.seen.boxes:
            b.silent = time.monotonic() - self.last.get(b.topic, float("-inf"))
            b.publishers, b.images = self.count_publishers(b.topic), self.detector_images(b.topic)
        return self.seen


def run(node, seconds):
    """The exit code."""
    until = time.monotonic() + FIND_S
    while (found := node.find_tracker()) is None:
        if time.monotonic() > until:
            print("CHECK   no tracker for a camera is running. Start it first, for example with camera.launch.py")
            return 1
        rclpy.spin_once(node, timeout_sec=0.2)
    node.start(*found)
    answer = node.ask_parameters()
    rclpy.spin_until_future_complete(node, answer, timeout_sec=3.0)
    if answer.done() and answer.result() is not None:
        node.use_parameters(answer.result())
    else:
        print(f"{node.tracker[0]} does not tell its parameters; its defaults are assumed")
    print(f"Listening for up to {seconds:.0f} s. Walk in front of the camera, near and far, out of the image and back, so that it sees head and feet.", flush=True)
    # What came until now may have waited, and says nothing about the rate.
    for b in node.seen.boxes:
        b.ages.clear()
    begin = time.monotonic()
    done, look_at = False, ENOUGH_S
    while not done and (passed := time.monotonic() - begin) < seconds:
        rclpy.spin_once(node, timeout_sec=min(seconds - passed, 0.2))
        if passed >= look_at:  # is everything known?
            look_at = passed + 1.0
            done = check.is_enough(check.verdicts(node.finish(passed)), passed >= COMPARE_S)
    text, code = check.report(check.verdicts(node.finish(time.monotonic() - begin)))
    print("\n" + text)
    return code


def main():
    parser = argparse.ArgumentParser(prog="check_camera", description=__doc__)
    parser.add_argument("--seconds", type=float, default=120.0, help="how long to listen at most (default: 120)")
    arguments = parser.parse_args(remove_ros_args(sys.argv)[1:])
    if not arguments.seconds > 0.0:
        parser.error("--seconds must be more than 0")
    rclpy.init()
    node, code = CheckNode(), 1
    try:
        code = run(node, arguments.seconds)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return code


if __name__ == "__main__":
    sys.exit(main())
