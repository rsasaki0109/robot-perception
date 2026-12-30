"""Finds people in camera images with YOLOX on the CPU, for the tracker node's
mode camera_only.

Subscribes:  image (sensor_msgs/Image), or with `compressed`
             image/compressed (sensor_msgs/CompressedImage). Several `cameras`:
             <name>/image for each
Publishes:   detections (vision_msgs/Detection2DArray), for every image that was
             looked at, also if nobody is in it. Several cameras:
             <name>/detections
             colors (sensor_msgs/Image, mono8), with the parameter `colors`: not a
             picture, but one row of numbers for each of the detections with the
             same stamp, by which the tracker node tells people apart who cross
             /diagnostics (diagnostic_msgs/DiagnosticArray, 1 Hz): a status for
             each camera, whether its images can show people at all (lens.py)

If images come faster than the CPU can look at them, it always takes the newest
one and leaves out the others.
"""

import signal
import time

import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from robot_perception_ros import colors, images, lens, yolox

TIMED = 20  # images
MAX_SILENT_S = 2.0


def message_of(header, found):
    """`Detection2DArray` of [(class index, (x_min, y_min, x_max, y_max), score)]."""
    message = Detection2DArray(header=header)
    for index, (left, top, right, bottom), score in found:
        detection = Detection2D(header=header)
        detection.bbox.center.position.x = (left + right) / 2
        detection.bbox.center.position.y = (top + bottom) / 2
        detection.bbox.size_x, detection.bbox.size_y = right - left, bottom - top
        result = ObjectHypothesisWithPose()
        result.hypothesis.class_id, result.hypothesis.score = yolox.CLASSES[index], score
        detection.results.append(result)
        message.detections.append(detection)
    return message


def colors_of(header, pixels, found):
    """An `Image` with a row for each box."""
    rows = colors.describe(pixels, [box for _, box, _ in found])
    return Image(header=header, height=len(rows), width=colors.LENGTH, step=colors.LENGTH, encoding="mono8", data=rows.tobytes())


class View:
    """What there is to say about the images of a camera."""

    def __init__(self, name, detections):
        self.name, self.detections = name, detections  # topic
        self.watch, self.problem, self.last = lens.Watch(), None, None

    def report(self, now):
        """(whether something is wrong, text)"""
        if self.last is None:
            return True, "no image yet"
        if now - self.last > MAX_SILENT_S:
            return True, f"no image for {now - self.last:.1f} s"
        if self.problem:
            return True, f"image not used: {self.problem}"
        wrong = self.watch.wrong()
        return bool(wrong), lens.SAYS[wrong] if wrong else "ok"


class DetectorNode(Node):
    def __init__(self, detector=None, **options):
        """detector: instead of the network of the parameter `model`."""
        super().__init__("person_detector", **options)
        p = self.declare_parameter
        model, min_score = p("model", "").value, p("min_score", 0.3).value
        threads, classes = p("threads", 2).value, p("classes", ["person"]).value
        compressed, with_colors = p("compressed", False).value, p("colors", True).value
        names = [name for name in p("cameras", [""]).value if name] or [""]
        unknown = set(classes) - set(yolox.CLASSES.values())
        if unknown:
            raise ValueError(f"unknown `classes` {sorted(unknown)}, known are {list(yolox.CLASSES.values())}")
        if detector is None:
            if not model:
                raise ValueError("the parameter `model` needs the path of a YOLOX .onnx file")
            detector = yolox.Detector(model, min_score, threads=threads,
                                      classes=[k for k, name in yolox.CLASSES.items() if name in classes])
        self.detector = detector
        self.read = (lambda m: images.rgb_of_file(m.data)) if compressed else images.rgb
        self.times, self.views = [], []
        self.check_images = p("check_images", True).value
        # Without detections there are no tracks, and without tracks the Nav2 layer stops the robot.
        self.stop_when_blind, self.blind = p("stop_when_blind", False).value, []
        if self.stop_when_blind and not self.check_images:
            raise ValueError("`stop_when_blind` needs `check_images`")
        self.type, self.inputs = (CompressedImage if compressed else Image), {}
        for name in names:
            prefix = name + "/" if name else ""
            publisher = self.create_publisher(Detection2DArray, prefix + "detections", 10)
            colors_publisher = self.create_publisher(Image, prefix + "colors", 10) if with_colors else None
            topic = prefix + ("image/compressed" if compressed else "image")
            view = View(name, publisher.topic_name)
            self.views.append(view)
            self.inputs[topic] = (lambda message, to=(view, publisher, colors_publisher): self.look(message, *to)), None, None
        self.connect()
        self.create_timer(0.5, self.connect)
        if self.check_images:
            self.diagnostics_pub = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
            self.create_timer(1.0, self.publish_diagnostics)

    def connect(self):
        """Subscribes to the images the way they are published. Best effort fits every
        publisher, but most of the images of 1 MB and more then get lost on the way."""
        for topic, (callback, subscription, reliability) in self.inputs.items():
            publishers = self.get_publishers_info_by_topic(self.resolve_topic_name(topic))
            if not publishers:
                continue
            best_effort = any(p.qos_profile.reliability == ReliabilityPolicy.BEST_EFFORT for p in publishers)
            wanted = ReliabilityPolicy.BEST_EFFORT if best_effort else ReliabilityPolicy.RELIABLE
            if wanted == reliability:
                continue
            if subscription is not None:
                self.destroy_subscription(subscription)
            # One image waits, the newest.
            newest = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST, reliability=wanted)
            self.inputs[topic] = callback, self.create_subscription(self.type, topic, callback, newest), wanted

    def is_blind(self):
        """Whether a camera cannot see, which stops the detections of all: the tracks of
        the others would look as if nobody were on its side."""
        now = time.monotonic()
        blind = [view.name or "the camera" for view in self.views if view.report(now)[0]]
        if blind != self.blind:
            if blind:
                self.get_logger().error(f"no detections are published: {', '.join(blind)} cannot see")
            else:
                self.get_logger().info("every camera sees: detections are published")
            self.blind = blind
        return bool(blind)

    def publish_diagnostics(self):
        array = DiagnosticArray()
        array.header.stamp = self.get_clock().now().to_msg()
        held = self.stop_when_blind and self.is_blind()
        for view in self.views:
            wrong, text = view.report(time.monotonic())
            if held:
                wrong, text = True, (text if wrong else f"not used while {', '.join(self.blind)} cannot see")
            values = {"detections": view.detections, "share without anything to see": f"{view.watch.flat:.2f}",
                      "sharpness": f"{view.watch.sharp:.2f}"}
            array.status.append(DiagnosticStatus(
                level=DiagnosticStatus.WARN if wrong else DiagnosticStatus.OK, message=text,
                name=f"{self.get_name()}: " + (f"{view.name} image" if view.name else "image"),
                values=[KeyValue(key=k, value=v) for k, v in values.items()]))
        self.diagnostics_pub.publish(array)

    def look(self, message, view, publisher, colors_publisher=None):
        started = view.last = time.monotonic()
        try:
            pixels = self.read(message)
        except ValueError as error:
            # Nothing is published: "nobody there" would be wrong.
            if str(error) != view.problem:
                self.get_logger().error(f"image not used: {error}")
            view.problem = str(error)
            return
        view.problem = None
        if self.check_images:
            view.watch.add(pixels, started)
        if self.stop_when_blind and self.is_blind():
            return
        found = self.detector(pixels)
        if found and colors_publisher is not None and colors_publisher.get_subscription_count():
            # First, so that they are there when the detections are.
            colors_publisher.publish(colors_of(message.header, pixels, found))
        publisher.publish(message_of(message.header, found))
        view.last = time.monotonic()
        if self.times is not None:
            self.times.append(time.monotonic() - started)
            if len(self.times) == TIMED:
                typical = sorted(self.times)[TIMED // 2]
                self.get_logger().info(f"{pixels.shape[1]}x{pixels.shape[0]} images take {1e3 * typical:.0f} ms each: "
                                       f"at most {1 / typical:.0f} a second")
                self.times = None


def main():
    rclpy.init()
    node = DetectorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        # Told to end while it looked at an image: there is nobody to publish to any more.
        if rclpy.ok():
            raise
    finally:
        # As in the tracker node: `ros2 launch` and the terminal both send SIGINT.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
