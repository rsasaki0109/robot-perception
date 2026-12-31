"""Tells when a camera cannot see, for those who have their own detector; `detector_node` does it by itself.

Subscribes:  image (sensor_msgs/Image), or with `compressed`
             image/compressed (sensor_msgs/CompressedImage)
             detections_in (vision_msgs/Detection2DArray), with `stop_when_blind`: what the detector finds
Publishes:   /diagnostics (diagnostic_msgs/DiagnosticArray, 1 Hz): a status for
             each camera, whether its images can show people at all (lens.py)
             detections, with `stop_when_blind`: detections_in, but nothing while a camera cannot see

Several `cameras`: <name>/image, <name>/detections_in and <name>/detections for each.
"""

import signal
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from vision_msgs.msg import Detection2DArray

from robot_perception_ros.views import ImageNode

EVERY_S = 0.08  # more images than about 10 a second tell nothing new


class ImageCheckNode(ImageNode):
    def __init__(self, **options):
        super().__init__("image_check", **options)
        for name in self.names:
            prefix = name + "/" if name else ""
            topic = self.resolve_topic_name(prefix + "detections")
            if self.stop_when_blind:
                publisher = self.create_publisher(Detection2DArray, prefix + "detections", 10)
                topic = publisher.topic_name
                # Bytes in, bytes out: nobody has to read them here.
                self.create_subscription(Detection2DArray, prefix + "detections_in",
                                         lambda data, publisher=publisher: self.pass_on(data, publisher), 10, raw=True)
            self.watch(name, topic, self.look)
        self.looked = {}
        self.start()

    def pass_on(self, data, publisher):
        if not self.is_blind():
            publisher.publish(data)

    def look(self, message, view):
        now = time.monotonic()
        view.touch(now)
        if now - self.looked.get(view.name, -EVERY_S) < EVERY_S:
            return
        self.looked[view.name] = now
        pixels = self.pixels(message, view)
        if pixels is not None:
            view.look(pixels, now)


def main():
    rclpy.init()
    node = ImageCheckNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # As in the tracker node: `ros2 launch` and the terminal both send SIGINT.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
