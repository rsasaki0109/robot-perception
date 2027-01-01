"""Who comes too close: the rule, and the node from tracks and TF to the warning. Needs no engine."""

import math
import os
import time

import pytest

from robot_perception_ros.approach import Watch, meets


def test_when_somebody_meets_the_robot():
    seconds, closest = meets(4.0, 0.0, -1.0, 0.0, 0.5, 5.0)
    assert seconds == pytest.approx(3.5) and closest == pytest.approx(0.0)
    seconds, closest = meets(3.0, 0.3, -1.0, 0.0, 0.5, 5.0)
    assert seconds == pytest.approx(2.6) and closest == pytest.approx(0.3)
    assert meets(4.0, 0.0, -1.0, 0.0, 0.5, 3.0) is None  # later
    assert meets(3.0, 0.8, -1.0, 0.0, 0.5, 5.0) is None  # past it
    assert meets(3.0, 0.0, 1.0, 0.0, 0.5, 5.0) is None  # away
    assert meets(3.0, 0.0, 0.0, 0.0, 0.5, 5.0) is None
    assert meets(0.3, 0.0, -1.0, 0.0, 0.5, 5.0)[0] == 0.0


def person(x, y, vx, vy, track_id=1, variance=0.04):
    return track_id, x, y, vx, vy, variance, 0.0, variance


def warned(watch, state, robot=(0.0, 0.0, 0.0, 0.0), ticks=20, start=0.0):
    """How many of the last ticks somebody was warned of, 10 a second; `state(t)` gives the tracks."""
    return [bool(watch.update(start + 0.1 * k, robot, state(0.1 * k))) for k in range(ticks)]


def test_who_is_warned_of():
    comes = warned(Watch(), lambda t: [person(3.5 - t, 0.1, -1.0, 0.0)])
    assert not any(comes[:3]) and all(comes[3:])
    assert not any(warned(Watch(), lambda t: [person(2.0, 0.0, 0.0, 0.0)], robot=(0.0, 0.0, 0.8, 0.0)))  # stands
    assert not any(warned(Watch(), lambda t: [person(3.0 - t, 1.5, -1.0, 0.0)]))  # walks past
    assert not any(warned(Watch(), lambda t: [person(2.0 + t, 0.0, 1.0, 0.0)]))  # walks away
    # A robot that goes away as fast is not reached, one that comes is reached sooner.
    assert not any(warned(Watch(), lambda t: [person(2.0, 0.0, -1.0, 0.0)], robot=(0.0, 0.0, -1.0, 0.0)))
    assert any(warned(Watch(), lambda t: [person(4.8, 0.0, -1.0, 0.0)], robot=(0.0, 0.0, 0.8, 0.0)))
    assert not any(warned(Watch(), lambda t: [person(4.8, 0.0, -1.0, 0.0)]))


def test_an_uncertain_speed_is_none():
    assert not any(warned(Watch(), lambda t: [person(2.0, 0.0, -0.8, 0.0, variance=0.36)]))
    assert any(warned(Watch(), lambda t: [person(2.0, 0.0, -0.8, 0.0, variance=0.16)]))
    # Uncertain across only: it still comes.
    assert any(warned(Watch(), lambda t: [(1, 2.0, 0.0, -0.8, 0.0, 0.04, 0.0, 0.36)]))


def test_single_wrong_speeds_neither_start_nor_stop_it():
    assert not any(warned(Watch(), lambda t: [person(2.0, 0.0, -1.0 if round(10 * t) % 5 < 2 else 0.0, 0.0)]))
    watch = Watch()
    assert warned(watch, lambda t: [person(3.0 - t, 0.0, -1.0, 0.0)], ticks=8)[-1]
    assert all(warned(watch, lambda t: [person(2.2, 0.0, 0.0, 0.0)], ticks=4, start=0.8))
    assert not watch.update(1.5, (0.0, 0.0, 0.0, 0.0), [person(2.2, 0.0, 0.0, 0.0)])
    # Somebody whose track is gone is not warned of any more.
    assert warned(watch, lambda t: [person(3.0 - t, 0.0, -1.0, 0.0)], ticks=8, start=2.0)[-1]
    assert not watch.update(2.8, (0.0, 0.0, 0.0, 0.0), [])


def test_the_soonest_comes_first():
    watch = Watch()
    for k in range(5):
        found = watch.update(0.1 * k, (0.0, 0.0, 0.0, 0.0),
                             [person(3.0 - 0.1 * k, 0.0, -1.0, 0.0, 1), person(0.0, 2.0 - 0.1 * k, 0.0, -1.0, 2)])
    assert [a.track_id for a in found] == [2, 1]
    assert found[0].seconds == pytest.approx(1.0) and found[0].distance == pytest.approx(1.6)


if os.environ.get("REQUIRE_ROS_E2E"):
    import rclpy
else:
    rclpy = pytest.importorskip("rclpy")


def test_the_node():
    """Somebody walks from the left towards a robot that drives; then the tracks stop."""
    from derived_object_msgs.msg import ObjectWithCovariance, ObjectWithCovarianceArray
    from diagnostic_msgs.msg import DiagnosticArray
    from geometry_msgs.msg import TransformStamped
    from rclpy.executors import SingleThreadedExecutor
    from std_msgs.msg import Bool
    from tf2_ros import TransformBroadcaster

    from robot_perception_ros.approach_node import ApproachNode

    rclpy.init()
    try:
        node, scene = ApproachNode(), rclpy.create_node("scene")
        executor = SingleThreadedExecutor()
        for one in (node, scene):
            executor.add_node(one)
        broadcaster, tracks = TransformBroadcaster(scene), scene.create_publisher(ObjectWithCovarianceArray, "tracks", 1)
        warnings, details = [], []
        scene.create_subscription(Bool, "approach/warning", lambda m: warnings.append(m.data), 10)
        scene.create_subscription(DiagnosticArray, "approach/details", details.append, 10)

        def spin(seconds):
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                executor.spin_once(timeout_sec=0.01)

        spin(1.0)
        assert details[-1].status[0].message == "no tracks yet" and not any(warnings)

        def drive(seconds, comes):
            """The robot drives along y with 0.5 m/s, heading there; somebody 4 m to its left stays or comes to meet it."""
            start = time.monotonic()
            while (t := time.monotonic() - start) < seconds:
                stamp = scene.get_clock().now().to_msg()
                robot = TransformStamped()
                robot.header.stamp, robot.header.frame_id, robot.child_frame_id = stamp, "odom", "base_link"
                robot.transform.translation.y = 0.5 * t
                robot.transform.rotation.z = robot.transform.rotation.w = math.sqrt(0.5)
                broadcaster.sendTransform(robot)
                message = ObjectWithCovarianceArray()
                message.header.stamp, message.header.frame_id = stamp, "odom"
                track = ObjectWithCovariance(id=7)
                track.pose.pose.position.x, track.pose.pose.position.y = -4.0, 0.5 * t
                if comes:
                    track.pose.pose.position.x = -4.0 + 1.5 * t
                    track.twist.twist.linear.x, track.twist.twist.linear.y = 1.5, 0.5
                track.twist.covariance[0] = track.twist.covariance[7] = 0.04
                message.objects = [track]
                tracks.publish(message)
                spin(0.1)

        broken = ObjectWithCovarianceArray()
        broken.header.stamp.sec = -5  # no time in ROS
        tracks.publish(broken)
        drive(1.0, False)
        assert not any(warnings) and not details[-1].status
        details.clear()
        drive(1.8, True)
        assert warnings[-1], warnings
        told = {pair.key: pair.value for pair in details[-1].status[0].values}
        assert told["id"] == "7" and float(told["direction_deg"]) == pytest.approx(90, abs=15), told
        # At most 2.7 m left with 1.5 m/s, 0.6 of it is the distance.
        assert 0.0 < float(told["seconds"]) < 1.5 and float(told["distance_m"]) < 2.0, told
        spin(1.5)
        assert not warnings[-1] and details[-1].status[0].message.startswith("no tracks for more than")
        node.destroy_node()
        scene.destroy_node()
    finally:
        rclpy.shutdown()
