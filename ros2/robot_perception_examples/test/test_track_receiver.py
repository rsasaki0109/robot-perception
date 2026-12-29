"""The built C++ example: what it says about tracks sent to it.

Run with the workspace sourced: python3 -m pytest test/
"""

import os
import re
import signal
import subprocess
import time
from pathlib import Path

import pytest
import rclpy
from derived_object_msgs.msg import ObjectWithCovariance, ObjectWithCovarianceArray
from rclpy.duration import Duration
from rclpy.node import Node


def executable():
    for prefix in os.environ.get("AMENT_PREFIX_PATH", "").split(os.pathsep):
        path = Path(prefix) / "lib" / "robot_perception_examples" / "track_receiver"
        if path.exists():
            return str(path)
    pytest.fail("robot_perception_examples is not built, or its workspace not sourced")


def receive(tmp_path, *parameters, age=0.0, seconds=2.5):
    """What the program writes when it gets, 20 times per second, one person
    at (1, 2) who walks at 1 m/s along x and was seen `age` seconds ago."""
    arguments = [word for parameter in parameters for word in ("-p", parameter)]
    rclpy.init()
    node = Node("sender")
    publisher = node.create_publisher(ObjectWithCovarianceArray, "tracks", 10)
    message = ObjectWithCovarianceArray(objects=[ObjectWithCovariance(id=7)])
    message.objects[0].pose.pose.position.x, message.objects[0].pose.pose.position.y = 1.0, 2.0
    message.objects[0].twist.twist.linear.x = 1.0
    with open(tmp_path / "log", "w+") as log:
        program = subprocess.Popen([executable(), "--ros-args", *arguments], stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 10.0
            while not publisher.get_subscription_count():
                assert program.poll() is None and time.monotonic() < deadline
                time.sleep(0.02)
            # The program may find this publisher later than the other way round;
            # it then gets the first arrays late, 0.5 s in 2 of 3 runs after a build.
            time.sleep(1.0)
            for _ in range(int(seconds * 20)):
                message.header.stamp = (node.get_clock().now() - Duration(seconds=age)).to_msg()
                publisher.publish(message)
                time.sleep(0.05)
            program.send_signal(signal.SIGINT)
            assert program.wait(10.0) == 0
        finally:
            program.kill()
            program.wait()
            node.destroy_node()
            rclpy.shutdown()
        log.seek(0)
        return log.read()


def test_tracks_are_moved_on_to_the_present(tmp_path):
    text = receive(tmp_path, age=0.3)
    x, y = map(float, re.search(r"1 people now, number 7 at \((.+), (.+)\)", text).groups())
    assert 1.29 < x < 1.45 and y == 2.0, text


def test_tracks_that_are_too_old_are_not_used(tmp_path):
    text = receive(tmp_path, age=0.8)
    assert "; not used" in text and "people now" not in text, text


def slow_program(tmp_path, *parameters):
    """[(age, wait)] of each second of a program that takes 0.2 s per array."""
    text = receive(tmp_path, "work_ms:=200", "max_age:=10.0", *parameters, seconds=4.0)
    reports = [tuple(map(float, r)) for r in re.findall(r"up to ([\d.]+) s old: ([\d.]+) s waiting", text)]
    assert len(reports) >= 2, text
    return reports


def test_a_slow_program_gets_the_newest_tracks(tmp_path):
    reports = slow_program(tmp_path)
    assert all(age < 0.25 for age, _ in reports), reports


def test_a_slow_program_with_a_long_queue_sees_its_own_delay(tmp_path):
    reports = slow_program(tmp_path, "queue:=10")
    assert reports[-1][0] > 0.4 and all(age - wait < 0.1 for age, wait in reports), reports


def test_silence_is_an_error(tmp_path):
    assert "no tracks for" in receive(tmp_path, "max_age:=0.01", seconds=2.5)
