"""Tells when a LiDAR cannot see in some direction, from its point cloud; it needs no people there, unlike the `blind_sector`
of the tracker.

Subscribes:  points (sensor_msgs/PointCloud2): the LiDAR's own, a whole turn in each message, with the ground
             detections_in (vision_msgs/Detection3DArray), with `stop_when_blind`: what the detector finds
Publishes:   /diagnostics (diagnostic_msgs/DiagnosticArray, 1 Hz): whether something covers it (cloud.py)
             detections, with `stop_when_blind`: detections_in, but nothing while the LiDAR cannot see
"""

import signal
import time

import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from sensor_msgs.msg import PointCloud2
from vision_msgs.msg import Detection3DArray

from robot_perception_ros import cloud
from robot_perception_ros.views import MAX_SILENT_S, Gate, InputNode

EVERY_S = 0.08  # more scans than about 10 a second tell nothing new
UNSURE = "not used until the LiDAR has seen well for a while"


class LidarCheckNode(InputNode):
    def __init__(self, **options):
        super().__init__("lidar_check", **options)
        p = self.declare_parameter
        self.stop_when_blind, self.blind = p("stop_when_blind", False).value, False
        self.min_range = p("min_range", 0.5).value
        ignore = p("ignore", [""], ParameterDescriptor(
            description='where the robot itself is in the way, in degrees of the cloud\'s frame: ["150:-150"]')).value
        self.state = cloud.Watch([text for text in ignore if text])
        self.problem, self.last, self.looked, self.frame = None, None, None, ""
        self.gate = Gate()
        if self.stop_when_blind:
            publisher = self.create_publisher(Detection3DArray, "detections", 10)
            # Bytes in, bytes out: nobody has to read them here.
            self.create_subscription(Detection3DArray, "detections_in",
                                     lambda data: None if self.is_blind() else publisher.publish(data), 10, raw=True)
        self.type, self.inputs = PointCloud2, {"points": (self.look, None, None)}
        self.connect()
        self.create_timer(0.5, self.connect)
        self.diagnostics_pub = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.create_timer(1.0, self.publish_diagnostics)

    def look(self, message):
        self.last = now = time.monotonic()
        self.gate.touch(now)
        if self.looked is not None and now - self.looked < EVERY_S:
            return
        self.looked, self.frame = now, message.header.frame_id
        try:
            points = cloud.positions(message)
        except ValueError as error:
            if str(error) != self.problem:
                self.get_logger().error(f"cloud not used: {error}")
            self.problem = str(error)
            self.gate.add(False, now)
            return
        self.problem = None
        self.state.add(cloud.directions(points, self.min_range), now)
        self.gate.add(not self.state.empty, now)

    def report(self, now):
        """What is wrong, or ""."""
        if self.last is None:
            return "no cloud yet"
        if now - self.last > MAX_SILENT_S:
            return f"no cloud for {now - self.last:.1f} s"
        return f"cloud not used: {self.problem}" if self.problem else self.state.says()

    def is_blind(self):
        now = time.monotonic()
        wrong = self.report(now)
        blind = not self.gate.passes(wrong, now)
        if blind != self.blind:
            self.blind = blind
            if blind:
                self.get_logger().error(f"no detections are published: {wrong or UNSURE}")
            else:
                self.get_logger().info("the LiDAR sees: detections are published")
        return self.blind

    def publish_diagnostics(self):
        if self.stop_when_blind:
            self.is_blind()
        wrong = self.report(time.monotonic()) or (UNSURE if self.stop_when_blind and self.blind else "")
        array = DiagnosticArray()
        array.header.stamp = self.get_clock().now().to_msg()
        values = {"frame": self.frame, "share of the usual points in the worst direction": f"{self.state.share:.2f}"}
        array.status.append(DiagnosticStatus(
            level=DiagnosticStatus.WARN if wrong else DiagnosticStatus.OK, message=wrong or "ok",
            name=f"{self.get_name()}: points", values=[KeyValue(key=k, value=v) for k, v in values.items()]))
        self.diagnostics_pub.publish(array)


def main():
    rclpy.init()
    node = LidarCheckNode()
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
