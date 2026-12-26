"""The markers of the tracks, for RViz.

Turning 800 `Marker` objects into bytes takes rclpy most of the time that the
markers cost. `MarkerWriter` lets it do that once for one track and keeps the
result as a template, into which it writes what differs from track to track.
"""

import math
import struct
from operator import itemgetter

from geometry_msgs.msg import Point
from rclpy.serialization import deserialize_message, serialize_message
from std_msgs.msg import Header
from visualization_msgs.msg import Marker, MarkerArray

from robot_perception_ros import convert

NAMESPACES = ("position", "velocity", "label", "covariance")
# What differs between tracks, in the order of `values`.
NUMBERS = 12


def values(track_id, track):
    """(id, 12 numbers, text) that the markers of a track are made of."""
    (x, y, z), (vx, vy, vz) = track["position"], track["velocity"]
    major, minor, yaw = track["ellipse_95"]
    return (track_id, x, y, z, z + 1.1, z - 0.85, x + vx, y + vy, z + vz, math.sin(yaw / 2), math.cos(yaw / 2),
            max(2 * major, 0.01), max(2 * minor, 0.01), convert.track_label(track_id, track["id_change_probability"]))


class TrackMarkers:
    """The markers of one track. Building them costs far more than filling
    them, so they are kept for the next scan."""

    def __init__(self):
        def marker(ns, kind, scale, color):
            out = Marker(ns=ns, type=kind, action=Marker.ADD)
            out.pose.orientation.w = 1.0
            out.scale.x, out.scale.y, out.scale.z = scale
            out.color.r, out.color.g, out.color.b, out.color.a = color
            return out

        self.body = marker("position", Marker.CYLINDER, (0.5, 0.5, 1.7), (0.2, 0.6, 1.0, 0.6))
        self.arrow = marker("velocity", Marker.ARROW, (0.08, 0.16, 0.2), (1.0, 0.5, 0.0, 1.0))
        self.arrow.points = [Point(), Point()]
        self.label = marker("label", Marker.TEXT_VIEW_FACING, (0.0, 0.0, 0.3), (1.0, 1.0, 1.0, 1.0))
        # Horizontal 95 % position ellipse, flat on the ground.
        self.disc = marker("covariance", Marker.CYLINDER, (0.0, 0.0, 0.02), (1.0, 1.0, 0.2, 0.35))
        self.all = [self.body, self.arrow, self.label, self.disc]

    def fill(self, header, of_track):
        """`of_track` comes from `values`."""
        (track_id, x, y, z, label_z, disc_z, tip_x, tip_y, tip_z, turn_z, turn_w, major, minor, text) = of_track
        for marker in self.all:
            marker.header, marker.id = header, track_id
        tail, tip = self.arrow.points
        for point, height in ((self.body.pose.position, z), (self.label.pose.position, label_z),
                              (self.disc.pose.position, disc_z), (tail, z)):
            point.x, point.y, point.z = x, y, height
        tip.x, tip.y, tip.z = tip_x, tip_y, tip_z
        self.label.text = text
        self.disc.pose.orientation.z, self.disc.pose.orientation.w = turn_z, turn_w
        self.disc.scale.x, self.disc.scale.y = major, minor
        return self.all


def deleted(header, track_ids):
    return [Marker(header=header, ns=ns, id=track_id, action=Marker.DELETE)
            for track_id in sorted(track_ids) for ns in NAMESPACES]


class Unknown(Exception):
    """The serialized markers do not look as `Template` needs them."""


def aligned(length):
    return (length + 3) & ~3


def body(markers):
    """The serialized array without the 4 bytes that tell the encoding; all
    alignment counts from there."""
    data = serialize_message(MarkerArray(markers=markers))
    if data[:2] != b"\x00\x01":
        raise Unknown("not plain little-endian CDR")
    return data[4:]


class Template:
    """The bytes of a track's markers with gaps for the values.

    They depend on the length of the text, and on whether they start at a
    multiple of 8 bytes, which decides about padding before the numbers.
    """

    def __init__(self, frame_id, start, text_length):
        # Values that are easy to find in the result; the bytes of each occur
        # nowhere else.
        numbers = [1234.5678 * (i + 1.0123) for i in range(NUMBERS)]
        marks = (0x51525354, *numbers, "\x7f" * text_length)
        sec, nanosec = 0x31323334, 0x21222324
        header = Header(frame_id=frame_id)
        header.stamp.sec, header.stamp.nanosec = sec, nanosec
        before = self.markers_up_to(start)
        found = body(before + TrackMarkers().fill(header, marks))
        found = found[aligned(len(body(before))):]
        self.padding = aligned(len(found)) - len(found)
        found += bytes(self.padding)
        patterns = [struct.pack("<i", marks[0]), *(struct.pack("<d", v) for v in numbers),
                    marks[-1].encode(), struct.pack("<i", sec), struct.pack("<I", nanosec)]
        gaps = []
        for index, (pattern, code) in enumerate(zip(patterns, ["i", *"d" * NUMBERS, f"{text_length}s", "i", "I"])):
            at = found.find(pattern)
            while at >= 0:
                gaps.append((at, len(pattern), code, index))
                at = found.find(pattern, at + len(pattern))
        # One struct for all of it: the bytes between the gaps are values, too.
        layout, order, self.fixed, at = "<", [], [], 0
        for gap_at, length, code, index in sorted(gaps):
            if gap_at < at:
                raise Unknown("values overlap")
            layout += f"{gap_at - at}s{code}"
            order += [len(patterns) + len(self.fixed), index]
            self.fixed.append(found[at:gap_at])
            at = gap_at + length
        layout += f"{len(found) - at}s"
        order.append(len(patterns) + len(self.fixed))
        self.fixed = (*self.fixed, found[at:])
        self.pack, self.order = struct.Struct(layout).pack, itemgetter(*order)
        self.check(frame_id, before, text_length)

    @staticmethod
    def markers_up_to(start):
        """Any markers after which the next one starts at `start` modulo 8."""
        if start == 4:
            return []  # after the length of the array
        for length in range(8):
            markers = [Marker(text="." * length)]
            if aligned(len(body(markers))) % 8 == start:
                return markers
        raise Unknown("the text does not move what follows it")

    def fill(self, of_track, stamp):
        """`stamp` is (sec, nanosec)."""
        return self.pack(*self.order((*of_track[:-1], of_track[-1].encode(), *stamp, *self.fixed)))

    def check(self, frame_id, before, text_length):
        """That other values can be read back from it. The bytes themselves
        differ: the serializer leaves the padding as it was in memory."""
        other = (7, *(-0.25 * i for i in range(NUMBERS)), "x" * text_length)
        header = Header(frame_id=frame_id)
        header.stamp.sec, header.stamp.nanosec = 5, 6
        array = MarkerArray(markers=before + TrackMarkers().fill(header, other))
        data = join(body(before), len(array.markers), [self.fill(other, (5, 6))], self.padding)
        if deserialize_message(data, MarkerArray) != deserialize_message(serialize_message(array), MarkerArray):
            raise Unknown("the values cannot be read back")


def join(first, count, parts, padding):
    """The serialized array of `count` markers: those in `first` (see `body`),
    then `parts`, of which the last ends with `padding` bytes too many."""
    last = parts[-1]
    return b"".join([b"\x00\x01\x00\x00", struct.pack("<I", count), first[4:], bytes(aligned(len(first)) - len(first)),
                     *parts[:-1], last[:len(last) - padding]])


class MarkerWriter:
    """Makes the `MarkerArray` of a scan, serialized if possible: a publisher
    takes either."""

    def __init__(self, frame_id):
        self.frame_id = frame_id
        self.templates = {}
        self.markers = []  # used again for every scan
        self.use_templates = True

    def array(self, stamp, tracks, stale):
        """`tracks` come from `values`; `stale` are ids to take off the screen."""
        if self.use_templates:
            try:
                return self.serialized(stamp, tracks, stale)
            except Unknown:
                self.use_templates = False
        return self.message(stamp, tracks, stale)

    def message(self, stamp, tracks, stale):
        header = Header(frame_id=self.frame_id, stamp=stamp)
        while len(self.markers) < len(tracks):
            self.markers.append(TrackMarkers())
        array = deleted(header, stale)
        for own, track in zip(self.markers, tracks):
            array += own.fill(header, track)
        return MarkerArray(markers=array)

    def serialized(self, stamp, tracks, stale):
        gone = deleted(Header(frame_id=self.frame_id, stamp=stamp), stale)
        if not tracks:
            return serialize_message(MarkerArray(markers=gone))
        first = body(gone)
        count = len(NAMESPACES) * (len(stale) + len(tracks))
        at, stamp = aligned(len(first)), (stamp.sec, stamp.nanosec)
        parts = []
        for track in tracks:
            key = at % 8, len(track[-1])
            template = self.templates.get(key)
            if template is None:
                template = self.templates[key] = Template(self.frame_id, *key)
            parts.append(template.fill(track, stamp))
            at += len(parts[-1])
        return join(first, count, parts, template.padding)
