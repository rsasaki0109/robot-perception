"""Needs ROS 2; skipped without it unless REQUIRE_ROS_E2E=1."""

import os
import random

import pytest

if os.environ.get("REQUIRE_ROS_E2E") != "1":
    pytest.importorskip("rclpy")
    pytest.importorskip("derived_object_msgs")
    pytest.importorskip("visualization_msgs")

from builtin_interfaces.msg import Time  # noqa: E402
from derived_object_msgs.msg import ObjectWithCovarianceArray  # noqa: E402
from rclpy.serialization import deserialize_message, serialize_message  # noqa: E402
from visualization_msgs.msg import Marker, MarkerArray  # noqa: E402

from robot_perception_ros import markers, templates, tracks  # noqa: E402

KINDS = {"tracks": (tracks.Objects, tracks.values), "markers": (markers.Markers, markers.values)}


def random_tracks(r, count):
    ids = r.sample([*range(1, 200), *(r.randrange(10 ** r.randrange(3, 10)) for _ in range(200)), 2**31 - 1], count)

    def vector(size):
        return [r.choice([0.0, r.uniform(-size, size)]) for _ in range(3)]

    return [(i, {"position": vector(9000.0), "velocity": vector(9.0), "classification": r.randrange(12),
                 "position_covariance": [vector(1.0) for _ in range(3)],
                 "velocity_covariance": [vector(1.0) for _ in range(3)],
                 "ellipse_95": (r.random(), r.random() / 9, r.uniform(-3.0, 3.0)),
                 "id_change_probability": r.choice([None, 0.0, 1.0])}) for i in ids]


# The length of the name moves everything behind it.
@pytest.mark.parametrize("frame", ["", "m", "map", "odom", "world", "a/longer/name~"])
@pytest.mark.parametrize("kind", KINDS)
def test_the_bytes_say_the_same_as_the_message(kind, frame):
    make, values = KINDS[kind]
    r = random.Random(1)
    writer = templates.ArrayWriter(make(), frame)
    for _ in range(60):
        stamp = Time(sec=r.randrange(2**31), nanosec=r.randrange(10**9))
        shown = [values(*track) for track in random_tracks(r, r.choice([0, 1, 2, 30]))]
        if kind == "markers":
            shown += [markers.gone(i) for i in r.sample(range(1000, 2000), r.choice([0, 0, 1, 3]))]
            r.shuffle(shown)
        message = writer.message(stamp, shown)
        expected = serialize_message(message)
        data = writer.serialized(stamp, shown)
        # The padding between the values is whatever was in memory.
        assert deserialize_message(data, type(message)) == deserialize_message(expected, type(message))
        # Otherwise the slow way is taken, and nobody notices.
        assert isinstance(writer.array(stamp, shown), bytes)


@pytest.mark.parametrize("kind", KINDS)
def test_an_unknown_encoding_falls_back_to_messages(kind, monkeypatch):
    make, values = KINDS[kind]
    writer = templates.ArrayWriter(make(), "odom")
    shown, stamp = [values(*track) for track in random_tracks(random.Random(2), 3)], Time(sec=1)
    monkeypatch.setattr(templates, "serialize_message", lambda message: b"\x00\x00" + serialize_message(message)[2:])
    result = writer.array(stamp, shown)
    assert not writer.use_templates
    assert result == templates.ArrayWriter(make(), "odom").message(stamp, shown)


TRACK = {"position": [1.0, 2.0, 0.9], "velocity": [1.0, 0.0, 0.5], "classification": 4,
         "position_covariance": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]],
         "velocity_covariance": [[1.1, 1.2, 1.3], [1.4, 1.5, 1.6], [1.7, 1.8, 1.9]],
         "ellipse_95": (0.4, 0.2, 0.0), "id_change_probability": 1.0}


def test_the_values_of_a_track_are_where_they_belong():
    writer = templates.ArrayWriter(tracks.Objects(), "odom")
    unknown = {**TRACK, "classification": 0}
    array = deserialize_message(writer.array(Time(sec=3), [tracks.values(5, TRACK), tracks.values(6, unknown)]),
                                ObjectWithCovarianceArray)
    assert (array.header.frame_id, array.header.stamp.sec) == ("odom", 3)
    first, second = array.objects
    assert (first.id, first.classification, first.object_classified) == (5, 4, True)
    assert (second.id, second.classification, second.object_classified) == (6, 0, False)
    assert first.header == array.header
    assert first.detection_level == first.OBJECT_TRACKED
    for vector, covariance, name in ((first.pose.pose.position, first.pose.covariance, "position"),
                                     (first.twist.twist.linear, first.twist.covariance, "velocity")):
        assert [vector.x, vector.y, vector.z] == TRACK[name]
        assert [list(covariance[6 * row:6 * row + 3]) for row in range(3)] == TRACK[name + "_covariance"]


def test_a_track_has_four_markers_and_a_stale_one_is_deleted():
    writer = templates.ArrayWriter(markers.Markers(), "odom")
    array = deserialize_message(writer.array(Time(), [markers.values(5, TRACK), markers.gone(3)]), MarkerArray)
    shown, gone = array.markers[:4], array.markers[4:]
    assert {(m.ns, m.id, m.action) for m in gone} == {(ns, 3, Marker.DELETE) for ns in markers.NAMESPACES}
    body, arrow, label, disc = shown
    assert [(m.ns, m.id, m.action, m.header.frame_id) for m in shown] == [
        (ns, 5, Marker.ADD, "odom") for ns in markers.NAMESPACES]
    assert (body.pose.position.x, body.pose.position.y, body.pose.position.z) == (1.0, 2.0, 0.9)
    assert arrow.points[1].x == 2.0
    assert label.text == "5?"
    assert (disc.scale.x, disc.scale.y) == (0.8, 0.4)
