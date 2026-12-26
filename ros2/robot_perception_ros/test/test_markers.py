"""Needs ROS 2; skipped without it unless REQUIRE_ROS_E2E=1."""

import os
import random

import pytest

if os.environ.get("REQUIRE_ROS_E2E") != "1":
    pytest.importorskip("rclpy")
    pytest.importorskip("visualization_msgs")

from builtin_interfaces.msg import Time  # noqa: E402
from rclpy.serialization import deserialize_message, serialize_message  # noqa: E402
from visualization_msgs.msg import Marker, MarkerArray  # noqa: E402

from robot_perception_ros import markers  # noqa: E402


def random_tracks(r, count):
    ids = r.sample([*range(1, 200), *(r.randrange(10 ** r.randrange(3, 10)) for _ in range(200)), 2**31 - 1], count)
    vector = lambda size: [r.choice([0.0, r.uniform(-size, size)]) for _ in range(3)]
    return [markers.values(i, {"position": vector(9000.0), "velocity": vector(9.0),
                               "ellipse_95": (r.random(), r.random() / 9, r.uniform(-3.0, 3.0)),
                               "id_change_probability": r.choice([None, 0.0, 1.0])}) for i in ids]


# The length of the name moves everything behind it.
@pytest.mark.parametrize("frame", ["", "m", "map", "odom", "world", "a/longer/name~"])
def test_the_bytes_say_the_same_as_the_message(frame):
    r = random.Random(1)
    writer = markers.MarkerWriter(frame)
    for scan in range(60):
        stamp = Time(sec=r.randrange(2**31), nanosec=r.randrange(10**9))
        tracks = random_tracks(r, r.choice([0, 1, 2, 30]))
        stale = set(r.sample(range(1000, 2000), r.choice([0, 0, 1, 3])))
        data = writer.serialized(stamp, tracks, stale)
        expected = serialize_message(writer.message(stamp, tracks, stale))
        # The padding between the values is whatever was in memory.
        assert deserialize_message(data, MarkerArray) == deserialize_message(expected, MarkerArray)
        assert len(data) == len(expected)
        # Otherwise the slow way is taken, and nobody notices.
        assert isinstance(writer.array(stamp, tracks, stale), bytes)


def test_an_unknown_encoding_falls_back_to_messages(monkeypatch):
    writer = markers.MarkerWriter("odom")
    tracks, stamp = random_tracks(random.Random(2), 3), Time(sec=1)
    expected = writer.message(stamp, tracks, {7})
    monkeypatch.setattr(markers, "serialize_message", lambda message: b"\x00\x00" + serialize_message(message)[2:])
    assert writer.array(stamp, tracks, {7}) == expected
    assert not writer.use_templates


def test_a_track_has_four_markers_and_a_stale_one_is_deleted():
    track = markers.values(5, {"position": [1.0, 2.0, 0.9], "velocity": [1.0, 0.0, 0.0],
                               "ellipse_95": (0.4, 0.2, 0.0), "id_change_probability": 1.0})
    array = deserialize_message(markers.MarkerWriter("odom").array(Time(), [track], {3}), MarkerArray)
    gone, shown = array.markers[:4], array.markers[4:]
    assert {(m.ns, m.id, m.action) for m in gone} == {(ns, 3, Marker.DELETE) for ns in markers.NAMESPACES}
    body, arrow, label, disc = shown
    assert [(m.ns, m.id, m.action, m.header.frame_id) for m in shown] == [
        (ns, 5, Marker.ADD, "odom") for ns in markers.NAMESPACES]
    assert (body.pose.position.x, body.pose.position.y, body.pose.position.z) == (1.0, 2.0, 0.9)
    assert arrow.points[1].x == 2.0
    assert label.text == "5?"
    assert (disc.scale.x, disc.scale.y) == (0.8, 0.4)
