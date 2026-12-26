"""The markers of the tracks, for RViz."""

import math

from geometry_msgs.msg import Point
from visualization_msgs.msg import Marker, MarkerArray

from robot_perception_ros import convert

NAMESPACES = ("position", "velocity", "label", "covariance")


def values(track_id, track):
    """(length of the text, (id, 12 numbers, text)) for `Markers`."""
    text = convert.track_label(track_id, track["id_change_probability"]).encode()
    (x, y, z), (vx, vy, vz) = track["position"], track["velocity"]
    major, minor, yaw = track["ellipse_95"]
    return len(text), (track_id, x, y, z, z + 1.1, z - 0.85, x + vx, y + vy, z + vz,
                       math.sin(yaw / 2), math.cos(yaw / 2), max(2 * major, 0.01), max(2 * minor, 0.01), text)


def gone(track_id):
    """The same for a track to be taken off the screen."""
    return None, (track_id,)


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

    def fill(self, header, values):
        (track_id, x, y, z, label_z, disc_z, tip_x, tip_y, tip_z, turn_z, turn_w, major, minor, text) = values
        for marker in self.all:
            marker.header, marker.id = header, track_id
        tail, tip = self.arrow.points
        for point, height in ((self.body.pose.position, z), (self.label.pose.position, label_z),
                              (self.disc.pose.position, disc_z), (tail, z)):
            point.x, point.y, point.z = x, y, height
        tip.x, tip.y, tip.z = tip_x, tip_y, tip_z
        self.label.text = text.decode()
        self.disc.pose.orientation.z, self.disc.pose.orientation.w = turn_z, turn_w
        self.disc.scale.x, self.disc.scale.y = major, minor
        return self.all


class Markers:
    """The markers as `templates.ArrayWriter` needs them."""

    def __init__(self):
        self.tracks = []

    @staticmethod
    def array(header, messages):
        return MarkerArray(markers=messages)

    def messages(self, slot, header, text_length, values):
        if text_length is None:
            return [Marker(header=header, ns=ns, id=values[0], action=Marker.DELETE) for ns in NAMESPACES]
        while len(self.tracks) <= slot:
            self.tracks.append(TrackMarkers())
        return self.tracks[slot].fill(header, values)

    @staticmethod
    def codes(text_length):
        return ["i"] if text_length is None else ["i", *"d" * 12, f"{text_length}s"]

    @staticmethod
    def before(header):
        # What follows a text moves with its length.
        return [[], *([Marker(text="." * length)] for length in range(8))]
