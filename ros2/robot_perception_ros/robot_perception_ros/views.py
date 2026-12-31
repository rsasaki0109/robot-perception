"""What the nodes that take images or point clouds have in common: the subscriptions; and for camera images /diagnostics
on whether they can show people at all (lens.py)."""

import time
from collections import deque

from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image

from robot_perception_ros import images, lens

MAX_SILENT_S = 2.0
HOLD_SILENT_S = 1.0  # without data nobody knows whether the sensor still sees
SURE_S, SURE, MOSTLY = 0.5, 3, 0.8


class Gate:
    """Whether detections may pass, for `stop_when_blind`. Closed at the start and after every fault, until most of the data of
    SURE_S have been good. The end of a fault alone does not show that: the sensor may have been covered during it."""

    def __init__(self):
        self.last, self.data, self.open = None, deque(), False  # data: (time, good)

    def touch(self, now):
        """Something has come."""
        if self.last is not None and now - self.last > HOLD_SILENT_S:
            self.data.clear()
            self.open = False
        self.last = now

    def add(self, good, now):
        self.data.append((now, good))
        while len(self.data) > SURE and now - self.data[1][0] >= SURE_S:
            self.data.popleft()

    def passes(self, wrong, now):
        """wrong: what is known to be wrong now, if anything."""
        if wrong or self.last is None or now - self.last > HOLD_SILENT_S:
            self.open = False
        elif len(self.data) >= SURE and self.data[-1][0] - self.data[0][0] >= SURE_S:
            self.open = self.open or sum(good for _, good in self.data) >= MOSTLY * len(self.data)
        return self.open


class View:
    """What there is to say about the images of a camera."""

    def __init__(self, name, detections):
        self.name, self.detections = name, detections  # topic
        self.watch, self.spots, self.problem, self.last = lens.Watch(), lens.Spots(), None, None
        self.gate = Gate()

    def touch(self, now):
        self.last = now
        self.gate.touch(now)

    def look(self, pixels, now):
        self.watch.add(pixels, now)
        # An image that is the same as the last one tells nothing new, but nothing bad either.
        self.gate.add(self.watch.history[-1][1] in (None, "frozen"), now)
        if not self.watch.history[-1][1]:
            self.spots.add(pixels, now)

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

    def is_blind(self, now):
        return not self.gate.passes(self.report(now)[0], now)


class InputNode(Node):
    """Subscribes to big messages of the type `self.type` on the topics of `self.inputs`: {topic: (callback, None, None)}."""

    def connect(self):
        """Subscribes the way they are published. Best effort fits every
        publisher, but most of the messages of 1 MB and more then get lost on the way."""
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
            # One message waits, the newest.
            newest = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST, reliability=wanted)
            self.inputs[topic] = callback, self.create_subscription(self.type, topic, callback, newest), wanted


class ImageNode(InputNode):
    """Parameters: `cameras`, `compressed` and `stop_when_blind`."""

    def __init__(self, name, **options):
        super().__init__(name, **options)
        p = self.declare_parameter
        self.names = [name for name in p("cameras", [""]).value if name] or [""]
        self.compressed = p("compressed", False).value
        # Without detections there are no tracks, and without tracks the Nav2 layer stops the robot.
        self.stop_when_blind, self.blind = p("stop_when_blind", False).value, []
        self.type = CompressedImage if self.compressed else Image
        self.views, self.inputs = [], {}

    def watch(self, name, detections, look, *more):
        """Calls look(message, view, *more) with the images of a camera, whose boxes come on the topic `detections`."""
        view = View(name, detections)
        self.views.append(view)
        topic = (name + "/" if name else "") + ("image/compressed" if self.compressed else "image")
        self.inputs[topic] = (lambda message: look(message, view, *more)), None, None

    def start(self, diagnostics=True):
        self.connect()
        self.create_timer(0.5, self.connect)
        if diagnostics:
            self.diagnostics_pub = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
            self.create_timer(1.0, self.publish_diagnostics)

    def pixels(self, message, view):
        """As RGB, or None if the image cannot be read."""
        try:
            pixels = images.rgb_of_file(message.data) if self.compressed else images.rgb(message)
        except ValueError as error:
            if str(error) != view.problem:
                self.get_logger().error(f"image not used: {error}")
            view.problem = str(error)
            view.gate.add(False, time.monotonic())
            return None
        view.problem = None
        return pixels

    def is_blind(self):
        """Whether a camera cannot see, which stops the detections of all: the tracks of
        the others would look as if nobody were on its side."""
        now = time.monotonic()
        blind = [view.name or "the camera" for view in self.views if view.is_blind(now)]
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
            if held and not wrong:
                own = (view.name or "the camera") in self.blind
                wrong, text = True, "not used until it has seen well for a while" if own else f"not used while {', '.join(self.blind)} cannot see"
            elif view.spots.found and not wrong:
                wrong, text = True, str(view.spots)  # sees enough to go on: no reason to hold the detections
            values = {"detections": view.detections, "share without anything to see": f"{view.watch.flat:.2f}",
                      "sharpness": f"{view.watch.sharp:.2f}"}
            array.status.append(DiagnosticStatus(
                level=DiagnosticStatus.WARN if wrong else DiagnosticStatus.OK, message=text,
                name=f"{self.get_name()}: " + (f"{view.name} image" if view.name else "image"),
                values=[KeyValue(key=k, value=v) for k, v in values.items()]))
        self.diagnostics_pub.publish(array)
