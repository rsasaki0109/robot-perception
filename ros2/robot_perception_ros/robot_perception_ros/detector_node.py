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
one and leaves out the others. Of several cameras, it looks next at the one it has
not looked at for the longest time.
"""

import os
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import rclpy
from rclpy.executors import ExternalShutdownException
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from robot_perception_ros import colors, yolox
from robot_perception_ros.views import ImageNode

TIMED = 20  # images
NICE = 5  # priority of the network below everything else: whoever takes big images too late loses them, and Nav2 has deadlines
CHECK_EVERY_S = 0.18  # five images a second of each camera are enough to tell, and JPEGs take time to read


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


def step_back():
    if sys.platform == "linux":  # elsewhere it would be the whole process
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), min(19, os.getpriority(os.PRIO_PROCESS, 0) + NICE))


class DetectorNode(ImageNode):
    def __init__(self, detector=None, **options):
        """detector: instead of the network of the parameter `model`."""
        super().__init__("person_detector", **options)
        p = self.declare_parameter
        model, min_score = p("model", "").value, p("min_score", 0.3).value
        threads, classes = p("threads", 2).value, p("classes", ["person"]).value
        with_colors, self.times = p("colors", True).value, []
        unknown = set(classes) - set(yolox.CLASSES.values())
        if unknown:
            raise ValueError(f"unknown `classes` {sorted(unknown)}, known are {list(yolox.CLASSES.values())}")
        if detector is None:
            if not model:
                raise ValueError("the parameter `model` needs the path of a YOLOX .onnx file")
            detector = yolox.Detector(model, min_score, threads=threads,
                                      classes=[k for k, name in yolox.CLASSES.items() if name in classes])
        self.detector = detector
        self.check_images = p("check_images", True).value
        if self.stop_when_blind and not self.check_images:
            raise ValueError("`stop_when_blind` needs `check_images`")
        for name in self.names:
            prefix = name + "/" if name else ""
            publisher = self.create_publisher(Detection2DArray, prefix + "detections", 10)
            colors_publisher = self.create_publisher(Image, prefix + "colors", 10) if with_colors else None
            self.watch(name, publisher.topic_name, self.keep, publisher, colors_publisher)
        self.waiting, self.turns = {}, {}  # name of the camera -> its newest image; number of its last turn
        self.checked = {}  # name of the camera -> when
        # Only the network runs in the other thread. With `stop_when_blind` this one goes on taking and checking images
        # meanwhile: those that come while nobody takes them get lost, and a camera would seem to be silent. That slows the
        # network down, so without it this one waits.
        self.worker, self.busy = ThreadPoolExecutor(1, initializer=step_back if self.stop_when_blind else None), None  # busy: (result to come, its publishers)
        # The executor calls it after the subscriptions: then the newest image of every camera is here.
        self.next = self.create_guard_condition(self.go_on)
        self.start(self.check_images)

    def keep(self, message, view, *more):
        """Checks images before the network has time for them: with three cameras and a slow network, one camera may
        have to wait for its turn for more than a second."""
        now = time.monotonic()
        view.touch(now)
        pixels = None
        if self.check_images and now - self.checked.get(view.name, -CHECK_EVERY_S) >= CHECK_EVERY_S:
            self.checked[view.name] = now
            pixels = self.pixels(message, view)
            if pixels is None:
                return
            view.look(pixels, now)
        self.waiting[view.name] = message, pixels, view, *more
        self.next.trigger()

    def go_on(self):
        """Publishes what the network has found, and gives it the next image."""
        if self.busy is not None:
            if not self.busy[0].done():
                return
            self.publish_found()
        self.look_at_next()

    def look_at_next(self):
        """In the order in which the images come, one camera could get twice as many looks as another."""
        if not self.waiting:
            return
        if self.stop_when_blind and self.is_blind():
            self.waiting.clear()
            return
        name = min(self.waiting, key=lambda name: self.turns.get(name, 0))
        self.turns[name] = max(self.turns.values(), default=0) + 1
        message, pixels, view, publisher, colors_publisher = self.waiting.pop(name)
        if pixels is None:
            pixels = self.pixels(message, view)
        if pixels is None:
            self.next.trigger()
            return  # Nothing is published: "nobody there" would be wrong.
        header = message.header
        with_colors = colors_publisher is not None and colors_publisher.get_subscription_count() > 0
        result = self.worker.submit(self.look, header, pixels, with_colors)
        self.busy = result, publisher, colors_publisher
        result.add_done_callback(lambda _: self.next.trigger())
        if not self.stop_when_blind:
            self.publish_found()

    def look(self, header, pixels, with_colors):
        """In the other thread: (detections, colors or None)."""
        started = time.monotonic()
        found = self.detector(pixels)
        result = message_of(header, found), colors_of(header, pixels, found) if found and with_colors else None
        if self.times is not None:
            self.times.append(time.monotonic() - started)
            if len(self.times) == TIMED:
                typical = sorted(self.times)[TIMED // 2]
                self.get_logger().info(f"{pixels.shape[1]}x{pixels.shape[0]} images take {1e3 * typical:.0f} ms each: "
                                       f"at most {1 / typical:.0f} a second")
                self.times = None
        return result

    def publish_found(self):
        """Waits for the network if it is not ready. Its errors are raised here."""
        (result, publisher, colors_publisher), self.busy = self.busy, None
        detections, its_colors = result.result()
        if self.stop_when_blind and self.is_blind():
            return  # since the network began
        if its_colors is not None:
            colors_publisher.publish(its_colors)  # First, so that they are there when the detections are.
        publisher.publish(detections)

    def destroy_node(self):
        self.worker.shutdown()  # It would trigger what is gone.
        super().destroy_node()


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
