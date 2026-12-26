"""Reads the detections out of a `vision_msgs/Detection3DArray`.

`deserialize_message` builds about 15 Python objects for each detection, which
took more time than anything else in the node. `parse` picks the values that the
node needs out of the serialized message instead, and leaves whatever it does
not know to `deserialize_message`.
"""

import struct
from collections import namedtuple

from rclpy.serialization import deserialize_message
from vision_msgs.msg import (BoundingBox3D, Detection3D, Detection3DArray, ObjectHypothesis,
                             ObjectHypothesisWithPose)

# `items` holds a `Detection` for each detection.
Detections = namedtuple("Detections", "stamp_ns frame_id items")
# Of the hypothesis with the highest score, `class_id` None without any;
# `covariance` is that of its pose (36 values, row by row), `orientation` the
# quaternion (x, y, z, w) of the box.
Detection = namedtuple("Detection", "class_id score covariance position orientation size")

NO_COVARIANCE = (0.0,) * 36

# What `parse` relies on; geometry_msgs and std_msgs have not changed in ROS 2.
LAYOUT = {
    Detection3DArray: [("header", "std_msgs/Header"), ("detections", "sequence<vision_msgs/Detection3D>")],
    Detection3D: [("header", "std_msgs/Header"),
                  ("results", "sequence<vision_msgs/ObjectHypothesisWithPose>"),
                  ("bbox", "vision_msgs/BoundingBox3D"), ("id", "string")],
    ObjectHypothesisWithPose: [("hypothesis", "vision_msgs/ObjectHypothesis"),
                               ("pose", "geometry_msgs/PoseWithCovariance")],
    ObjectHypothesis: [("class_id", "string"), ("score", "double")],
    BoundingBox3D: [("center", "geometry_msgs/Pose"), ("size", "geometry_msgs/Vector3")],
}
LAYOUT_KNOWN = all(list(message.get_fields_and_field_types().items()) == fields
                   for message, fields in LAYOUT.items())

PLAIN_CDR_LITTLE_ENDIAN = b"\x00\x01"
_uint32 = struct.Struct("<I").unpack_from
_stamp_and_length = struct.Struct("<iII").unpack_from
_score = struct.Struct("<d").unpack_from
_covariance = struct.Struct("<36d").unpack_from
_box = struct.Struct("<10d").unpack_from  # position, orientation, size
_RESULT_BYTES = 8 * (1 + 7 + 36)  # score, pose, covariance
_COVARIANCE_AT = 8 * (1 + 7)


def read(data):
    """The `Detections` of a serialized `Detection3DArray`."""
    if LAYOUT_KNOWN:
        try:
            return parse(data)
        except (ValueError, struct.error):
            pass
    return from_message(deserialize_message(data, Detection3DArray))


def from_message(message):
    items = []
    for detection in message.detections:
        best = max(detection.results, key=lambda r: r.hypothesis.score, default=None)
        p, q, size = detection.bbox.center.position, detection.bbox.center.orientation, detection.bbox.size
        items.append(Detection(
            best.hypothesis.class_id if best is not None else None,
            best.hypothesis.score if best is not None else 1.0,
            tuple(best.pose.covariance.tolist()) if best is not None else NO_COVARIANCE,
            (p.x, p.y, p.z), (q.x, q.y, q.z, q.w), (size.x, size.y, size.z)))
    stamp = message.header.stamp
    return Detections(stamp.sec * 1_000_000_000 + stamp.nanosec, message.header.frame_id, items)


def parse(data):
    """As `from_message`, straight from the bytes. ValueError or struct.error if
    they are not laid out as expected."""
    if data[:2] != PLAIN_CDR_LITTLE_ENDIAN:
        raise ValueError("not plain little-endian CDR")
    # Numbers are aligned to their size, counted from here on.
    data = memoryview(data)[4:]
    end = len(data)
    sec, nanosec, length = _stamp_and_length(data, 0)
    at = 12 + length
    frame_id = _text(data, 12, length)
    at = (at + 3) & ~3
    count, = _uint32(data, at)
    at += 4
    items = []
    for _ in range(count):
        # The detection's own header is not used.
        at = (at + 3) & ~3
        at = (at + 12 + _uint32(data, at + 8)[0] + 3) & ~3
        results, = _uint32(data, at)
        at += 4
        class_id, score, covariance = None, 1.0, NO_COVARIANCE
        for _ in range(results):
            at = (at + 3) & ~3
            length, = _uint32(data, at)
            name_at = at + 4
            at = (name_at + length + 7) & ~7
            own, = _score(data, at)
            if class_id is None or own > score:
                class_id, score = _text(data, name_at, length), own
                covariance = _covariance(data, at + _COVARIANCE_AT)
            at += _RESULT_BYTES
        at = (at + 7) & ~7
        box = _box(data, at)
        at += 80
        items.append(Detection(class_id, score, covariance, box[0:3], box[3:7], box[7:10]))
        at += 4 + _uint32(data, at)[0]  # id
        if at > end:
            raise ValueError("shorter than its contents")
    if end - at > 3:
        raise ValueError("longer than its contents")
    return Detections(sec * 1_000_000_000 + nanosec, frame_id, items)


def _text(data, at, length):
    if length == 0 or data[at + length - 1] != 0:
        raise ValueError("not a string")
    return str(data[at:at + length - 1], "utf-8")
