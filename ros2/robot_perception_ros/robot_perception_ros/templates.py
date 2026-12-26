"""Arrays with a few messages for every track, serialized quickly.

Turning hundreds of message objects into bytes takes rclpy most of the time
that publishing costs. `ArrayWriter` lets it do that once for one track and
keeps the result as a template, into which it writes what differs from track to
track. If the bytes do not look as expected, rclpy serializes everything.

What the arrays are made of comes from a "kind" (`tracks.Objects`,
`markers.Markers`):

- `array(header, messages)`: the array message.
- `messages(slot, header, shape, values)`: the list of messages of one track. Those of
  the same `slot` may be used again.
- `codes(shape)`: the `struct` codes of `values`, each of 4 bytes or more. All
  that decides about the other bytes or their number belongs to `shape`.
- `before(header)`: lists of messages, one of them empty, after which a track starts
  at each place modulo 8 bytes at which it can start.
"""

import struct
from operator import itemgetter

from rclpy.serialization import deserialize_message, serialize_message
from std_msgs.msg import Header


class Unknown(Exception):
    """The serialized messages do not look as `Template` needs them."""


class ArrayWriter:
    def __init__(self, kind, frame_id):
        self.kind = kind
        self.frame_id = frame_id
        self.templates = {}
        self.use_templates = True

    def array(self, stamp, tracks):
        """The array, serialized if possible: a publisher takes either.
        `tracks` are (shape, values). A message is valid until the next call."""
        if self.use_templates:
            try:
                return self.serialized(stamp, tracks)
            except Unknown:
                self.use_templates = False
        return self.message(stamp, tracks)

    def message(self, stamp, tracks):
        header = Header(frame_id=self.frame_id, stamp=stamp)
        messages = []
        for slot, track in enumerate(tracks):
            messages += self.kind.messages(slot, header, *track)
        return self.kind.array(header, messages)

    def serialized(self, stamp, tracks):
        # An empty array ends with the number of its messages.
        start = body(self.kind.array(Header(frame_id=self.frame_id, stamp=stamp), []))[:-4]
        at, stamp = len(start) + 4, (stamp.sec, stamp.nanosec)
        parts, count = [], 0
        for shape, values in tracks:
            key = at % 8, shape
            template = self.templates.get(key)
            if template is None:
                template = self.templates[key] = Template(self.kind, self.frame_id, *key)
            parts.append(template.fill(values, stamp))
            at += len(parts[-1])
            count += template.messages
        return b"".join((ENCODING, start, struct.pack("<I", count), *parts))


ENCODING = b"\x00\x01\x00\x00"  # plain little-endian CDR


def body(array):
    """The serialized array without the 4 bytes that tell the encoding; all
    alignment counts from there. It can have more bytes at the end than its
    messages need."""
    data = serialize_message(array)
    if data[:2] != ENCODING[:2]:
        raise Unknown("not plain little-endian CDR")
    return data[4:]


def positions(data, pattern):
    at = data.find(pattern) if pattern else -1
    while at >= 0:
        yield at
        at = data.find(pattern, at + len(pattern))


class Template:
    """The bytes of a track's messages with gaps for the values, up to where
    the next track starts.

    They depend on the shape, and on whether they start at a multiple of 8
    bytes, which decides about padding before the numbers.
    """

    def __init__(self, kind, frame_id, start, shape):
        self.codes = [*kind.codes(shape), "i", "I"]
        # Values that are easy to find in the result; the bytes of each occur
        # nowhere else. The last two are the time stamp.
        marks = [{"i": 0x51525354 + i, "I": 0x21222324, "d": 1234.5678 * (i + 1.0123)}.get(
            code, b"\x7f" * struct.calcsize(code)) for i, code in enumerate(self.codes)]
        for before in kind.before(Header(frame_id=frame_id)):
            array, self.messages = self.example(kind, frame_id, before, shape, marks)
            data = body(array)
            # Every message starts with its header, and that with the stamp.
            starts = list(positions(data, struct.pack("<iI", *marks[-2:])))
            if len(starts) == 2 * self.messages and starts[0] % 8 == start:
                break
        else:
            raise Unknown("a track does not start where it should")
        found = data[starts[0]:starts[self.messages]]
        gaps = sorted((at, struct.calcsize("<" + code), code, index)
                      for index, (value, code) in enumerate(zip(marks, self.codes))
                      for at in positions(found, struct.pack("<" + code, value)))
        # One struct for all of it: the bytes between the gaps are values, too.
        layout, order, fixed, at = "<", [], [], 0
        for gap_at, length, code, index in gaps:
            if gap_at < at:
                raise Unknown("values overlap")
            layout += f"{gap_at - at}s{code}"
            order += [len(self.codes) + len(fixed), index]
            fixed.append(found[at:gap_at])
            at = gap_at + length
        layout += f"{len(found) - at}s"
        order.append(len(self.codes) + len(fixed))
        self.fixed = (*fixed, found[at:])
        self.pack, self.order = struct.Struct(layout).pack, itemgetter(*order)

        # Other values must be read back from it. The bytes themselves differ:
        # the serializer leaves the padding as it was in memory.
        other = [{"i": 7 + i, "I": 6, "d": -0.25 * i}.get(code, b"x" * struct.calcsize(code))
                 for i, code in enumerate(self.codes)]
        array, _ = self.example(kind, frame_id, before, shape, other)
        data = serialize_message(array)
        at = len(ENCODING) + starts[0]
        filled = data[:at] + self.fill(other[:-2], other[-2:]) + data[at + len(found):]
        if deserialize_message(filled, type(array)) != deserialize_message(data, type(array)):
            raise Unknown("the values cannot be read back")

    @staticmethod
    def example(kind, frame_id, before, shape, values):
        """An array with two such tracks behind the messages `before`, and the
        number of messages of one track."""
        header = Header(frame_id=frame_id)
        header.stamp.sec, header.stamp.nanosec = values[-2:]
        first, second = (kind.messages(slot, header, shape, values[:-2]) for slot in (0, 1))
        return kind.array(Header(frame_id=frame_id), [*before, *first, *second]), len(first)

    def fill(self, values, stamp):
        """`stamp` is (sec, nanosec)."""
        return self.pack(*self.order((*values, *stamp, *self.fixed)))
