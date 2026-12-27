#!/usr/bin/env python3
"""A program that uses the tracks: a template to copy, and a check of how old
the tracks are when a program gets to them.

    source /opt/ros/$ROS_DISTRO/setup.bash
    python3 track_receiver.py --ros-args -p queue:=1

It takes only the newest tracks (queue 1), moves them on to the present with
their velocities, notices when none arrive, and says once per second where the
time went if they are too old. Put your work into `use`.
"""

import time

import rclpy
from derived_object_msgs.msg import ObjectWithCovarianceArray
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.subscription import Subscription
from rclpy.time import Time


class TrackReceiver(Node):
    def __init__(self):
        super().__init__("track_receiver")
        # Arrays that wait while `use` runs; when it is full the oldest goes.
        queue = self.declare_parameter("queue", 1).value
        # Older tracks are not used, and no tracks for so long are an error (s).
        self.max_age = self.declare_parameter("max_age", 0.5).value
        self.worst = None  # (age, wait and decoding here, or None) since the last report
        self.tracker_delay = None
        self.last_array = time.monotonic()
        # Humble's rclpy cannot tell when a message arrived.
        on_tracks = self.on_tracks if hasattr(Subscription, "CallbackType") else lambda m: self.on_tracks(m, {})
        self.create_subscription(ObjectWithCovarianceArray, "tracks", on_tracks, queue)
        self.create_subscription(DiagnosticArray, "/diagnostics", self.on_diagnostics, 10)
        self.create_timer(1.0, self.report)

    def on_tracks(self, tracks, info):
        self.last_array = time.monotonic()
        # The stamp is that of the detections: when the sensor saw the people.
        age = (self.get_clock().now() - Time.from_msg(tracks.header.stamp)).nanoseconds * 1e-9
        arrived = info.get("received_timestamp")
        wait = max(time.time() - arrived * 1e-9, 0.0) if arrived else None
        if self.worst is None or age > self.worst[0]:
            self.worst = (age, wait)
        if age > self.max_age:
            return
        present = []
        for track in tracks.objects:
            position, velocity = track.pose.pose.position, track.twist.twist.linear
            present.append((track.id, position.x + age * velocity.x, position.y + age * velocity.y,
                            velocity.x, velocity.y))
        self.use(present)

    def use(self, people):
        """Your work, with [(id, x, y, vx, vy)] of now in the tracking frame.
        The list is empty when the tracker sees nobody."""

    def on_diagnostics(self, message):
        for status in message.status:
            for value in status.values:
                if value.key == "processing_delay_ms":
                    self.tracker_delay = float(value.value) * 1e-3

    def report(self):
        silent = time.monotonic() - self.last_array
        if silent > self.max_age:
            self.get_logger().error(f"no tracks for {silent:.1f} s; see /diagnostics")
        if self.worst is None:
            return
        (age, wait), self.worst = self.worst, None
        text = f"tracks up to {age:.2f} s old: "
        text += "wait in this program unknown" if wait is None else f"{wait:.2f} s waiting for this program"
        if self.tracker_delay is not None:
            text += f", at most {self.tracker_delay:.2f} s in the tracker"
        text += ", the rest before the tracker or on the way"
        # One statement each: rclpy ties the level to the line.
        if age > self.max_age:
            self.get_logger().warning(text + "; not used")
        else:
            self.get_logger().info(text)


def main():
    rclpy.init()
    node = TrackReceiver()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
