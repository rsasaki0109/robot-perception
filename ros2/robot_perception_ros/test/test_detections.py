"""Needs ROS 2; skipped without it unless REQUIRE_ROS_E2E=1."""

import os
import random

import pytest

if os.environ.get("REQUIRE_ROS_E2E") != "1":
    pytest.importorskip("rclpy")
    pytest.importorskip("vision_msgs")

from rclpy.serialization import deserialize_message, serialize_message  # noqa: E402
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose  # noqa: E402

from robot_perception_ros import detections  # noqa: E402


def random_message(r):
    """Strings of every length, as they shift the alignment of what follows."""
    text = lambda: "".join(r.choice("abcé歩") for _ in range(r.randrange(6)))
    message = Detection3DArray()
    message.header.frame_id = text()
    message.header.stamp.sec, message.header.stamp.nanosec = r.randrange(2**31), r.randrange(10**9)
    for _ in range(r.randrange(6)):
        detection = Detection3D(id=text())
        detection.header.frame_id = text()
        for _ in range(r.randrange(4)):
            result = ObjectHypothesisWithPose()
            result.hypothesis.class_id = text()
            result.hypothesis.score = r.choice([r.random(), 0.5, float("inf")])
            result.pose.covariance = [r.random() for _ in range(36)]
            result.pose.pose.position.x = r.random()
            detection.results.append(result)
        center, size = detection.bbox.center, detection.bbox.size
        for part, names in ((center.position, "xyz"), (center.orientation, "xyzw"), (size, "xyz")):
            for name in names:
                setattr(part, name, r.uniform(-9.0, 9.0))
        message.detections.append(detection)
    return message


def test_the_bytes_give_the_same_as_the_message():
    # Otherwise every message takes the slow way, and nobody notices.
    assert detections.LAYOUT_KNOWN
    r = random.Random(1)
    for _ in range(300):
        message = random_message(r)
        assert detections.parse(serialize_message(message)) == detections.from_message(message)


def test_other_bytes_are_refused_and_read_the_slow_way(monkeypatch):
    message = random_message(random.Random(3))
    assert message.detections
    data = serialize_message(message)
    for other in (data[:-9], data + bytes(8), b"\x00\x00" + data[2:], b"", data[:4] + bytes(len(data) - 4)):
        with pytest.raises((ValueError, detections.struct.error)):
            detections.parse(other)
    expected = detections.from_message(message)
    assert detections.read(data) == expected
    monkeypatch.setattr(detections, "LAYOUT_KNOWN", False)
    monkeypatch.setattr(detections, "parse", None)
    assert detections.read(data) == expected


def test_a_message_without_results_has_no_class():
    message = Detection3DArray(detections=[Detection3D()])
    (item,), = [detections.read(serialize_message(message)).items]
    assert (item.class_id, item.score, item.covariance) == (None, 1.0, detections.NO_COVARIANCE)
    assert deserialize_message(serialize_message(message), Detection3DArray) == message
