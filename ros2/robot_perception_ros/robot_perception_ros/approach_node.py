"""Says when somebody walks towards the robot and will soon be too close, for a horn, a light or a voice.

Takes `tracks` and TF. Publishes for every array of tracks `approach/warning` (Bool) and `approach/details`
(who, in how many seconds, from where). A help to be noticed, not a safety function."""

import math
import signal

import rclpy
from derived_object_msgs.msg import ObjectWithCovarianceArray
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import Bool
from tf2_ros import Buffer, TransformException, TransformListener

from robot_perception_ros.approach import Watch


class ApproachNode(Node):
    SPEED_OVER = 0.3  # s; the robot's speed is how far it came in this time

    def __init__(self, **kwargs):
        super().__init__("approach", **kwargs)
        p = self.declare_parameter
        self.base_frame = p("base_frame", "base_link").value
        self.watch = Watch(
            distance=p("distance", 0.6).value, horizon=p("horizon", 3.0).value,
            min_speed=p("min_speed", 0.3).value, deviations=p("min_speed_deviations", 1.5).value,
            on_after=p("on_after", 0.3).value, off_after=p("off_after", 0.5).value)
        self.max_age = p("max_age", 0.8).value
        self.used = None  # when tracks were used last
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.warning_pub = self.create_publisher(Bool, "approach/warning", 10)
        self.details_pub = self.create_publisher(DiagnosticArray, "approach/details", 10)
        self.create_subscription(ObjectWithCovarianceArray, "tracks", self.on_tracks, 1)
        self.create_timer(0.2, self.check)

    def robot(self, frame, now):
        """(x, y, vx, vy, heading) in `frame`, moved on to `now`, or None."""
        try:
            last = self.tf_buffer.lookup_transform(frame, self.base_frame, Time())
        except TransformException as error:
            self.get_logger().warning(f"nobody is watched: {error}", throttle_duration_sec=5.0)
            return None
        place, q, vx, vy = last.transform.translation, last.transform.rotation, 0.0, 0.0
        stamp = Time.from_msg(last.header.stamp, clock_type=now.clock_type)
        try:
            before = self.tf_buffer.lookup_transform(
                frame, self.base_frame, stamp - Duration(seconds=self.SPEED_OVER)).transform.translation
            vx, vy = (place.x - before.x) / self.SPEED_OVER, (place.y - before.y) / self.SPEED_OVER
        except (TransformException, ValueError):
            pass  # just started, or a robot that never moves (static transform)
        # A static transform has no time.
        age = min(max((now - stamp).nanoseconds * 1e-9, 0.0), 0.5) if stamp.nanoseconds else 0.0
        heading = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        return place.x + age * vx, place.y + age * vy, vx, vy, heading

    def on_tracks(self, message):
        now = self.get_clock().now()
        age = (now - Time.from_msg(message.header.stamp, clock_type=now.clock_type)).nanoseconds * 1e-9
        if abs(age) > self.max_age:
            return
        robot = self.robot(message.header.frame_id, now)
        if robot is None:
            return
        self.used = now
        tracks, places = [], {}
        for o in message.objects:
            v, c = o.twist.twist.linear, o.twist.covariance
            x, y = o.pose.pose.position.x + age * v.x, o.pose.pose.position.y + age * v.y
            places[o.id] = x, y
            tracks.append((o.id, x, y, v.x, v.y, c[0], c[1], c[7]))
        found = self.watch.update(now.nanoseconds * 1e-9, robot[:4], tracks)
        self.warning_pub.publish(Bool(data=bool(found)))
        array = DiagnosticArray()
        array.header.stamp, array.header.frame_id = message.header.stamp, message.header.frame_id
        for a in found:
            x, y = places[a.track_id]
            direction = math.degrees(math.remainder(math.atan2(y - robot[1], x - robot[0]) - robot[4], math.tau))
            array.status.append(DiagnosticStatus(
                level=DiagnosticStatus.WARN, name=f"approach: {a.track_id}",
                message=f"closer than {self.watch.distance:.1f} m in {a.seconds:.1f} s",
                values=[KeyValue(key=key, value=value) for key, value in (
                    ("id", str(a.track_id)), ("seconds", f"{a.seconds:.2f}"), ("closest_m", f"{a.closest:.2f}"),
                    ("distance_m", f"{a.distance:.2f}"), ("direction_deg", f"{direction:.0f}"))]))
        self.details_pub.publish(array)

    def check(self):
        """Without tracks nobody is watched: that is no warning, but no all-clear either."""
        now = self.get_clock().now()
        if self.used is not None and (now - self.used).nanoseconds * 1e-9 <= self.max_age:
            return
        self.watch.since.clear()
        self.warning_pub.publish(Bool(data=False))
        text = "no tracks yet" if self.used is None else f"no tracks for more than {self.max_age:.1f} s"
        array = DiagnosticArray(status=[DiagnosticStatus(level=DiagnosticStatus.ERROR, name="approach", message=text)])
        array.header.stamp = now.to_msg()
        self.details_pub.publish(array)


def main():
    rclpy.init()
    node = ApproachNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        # Told to end at the wrong moment, which is no error.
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
