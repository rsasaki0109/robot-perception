"""The example program that receives the tracks. Needs ROS 2, no engine."""

import os
import sys
import threading
import time
from pathlib import Path

import pytest

if os.environ.get("REQUIRE_ROS_E2E"):
    import rclpy
else:
    rclpy = pytest.importorskip("rclpy")

from derived_object_msgs.msg import ObjectWithCovariance, ObjectWithCovarianceArray  # noqa: E402
from rclpy.duration import Duration  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.subscription import Subscription  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from track_receiver import TrackReceiver  # noqa: E402


@pytest.fixture
def ros():
    rclpy.init()
    yield
    rclpy.shutdown()


class Receiver(TrackReceiver):
    """Notes what it was given and how old that was, and takes `busy` seconds for it."""

    busy = 0.0

    def __init__(self):
        super().__init__()
        self.used, self.seen = [], []

    def on_tracks(self, tracks, info):
        self.worst = None
        super().on_tracks(tracks, info)
        self.seen.append(self.worst)

    def use(self, people):
        self.used.append(people)
        time.sleep(self.busy)


def walker(node, age=0.0):
    """One person at (1, 2), walking at 1 m/s along x, seen `age` s ago."""
    message = ObjectWithCovarianceArray()
    message.header.stamp = (node.get_clock().now() - Duration(seconds=age)).to_msg()
    track = ObjectWithCovariance(id=7)
    track.pose.pose.position.x, track.pose.pose.position.y = 1.0, 2.0
    track.twist.twist.linear.x = 1.0
    message.objects.append(track)
    return message


def test_tracks_are_moved_on_to_the_present(ros):
    node = Receiver()
    node.on_tracks(walker(node, age=0.3), {})
    (track_id, x, y, vx, vy), = node.used[0]
    assert (track_id, y, vx, vy) == (7, 2.0, 1.0, 0.0)
    assert x == pytest.approx(1.3, abs=0.05)
    node.destroy_node()


def test_tracks_that_are_too_old_are_not_used(ros):
    node = Receiver()
    node.on_tracks(walker(node, age=0.8), {})
    assert node.used == [] and node.worst[0] > 0.8
    node.destroy_node()


def test_a_busy_program_gets_the_newest_tracks_and_sees_its_own_delay(ros):
    receiver, sender = Receiver(), Node("sender")
    receiver.busy = 0.2
    publisher = sender.create_publisher(ObjectWithCovarianceArray, "tracks", 10)
    executor = SingleThreadedExecutor()
    executor.add_node(receiver)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10.0
    while not publisher.get_subscription_count() and time.monotonic() < deadline:
        time.sleep(0.02)
    for _ in range(60):  # 3 s at 20 Hz, four times what the receiver can take
        publisher.publish(walker(sender))
        time.sleep(0.05)
    executor.shutdown()
    thread.join(5.0)
    assert 8 <= len(receiver.used) <= 25
    # With a queue of 10 the last ones would be more than 0.5 s old.
    assert max(age for age, _ in receiver.seen) < 0.4
    if hasattr(Subscription, "CallbackType"):
        assert all(age - wait < 0.1 for age, wait in receiver.seen)
    else:  # Humble
        assert all(wait is None for _, wait in receiver.seen)
    receiver.destroy_node()
    sender.destroy_node()
