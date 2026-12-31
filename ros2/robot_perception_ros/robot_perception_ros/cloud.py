"""Whether a LiDAR sees in every direction. What covers it gives no points, or only some that are very close, while
the ground, walls and trees give many. The limits are from docs/operations.md#a-lidar-that-cannot-see. No ROS in here."""

from collections import deque

import numpy as np

PART_DEG = 10
PARTS = 360 // PART_DEG
WIDE = 3  # so many parts next to each other have to be blind
MIN_SHARE = 0.2  # of the usual number of points in a part
LASTS_S, LASTS_SCANS = 1.0, 3
USUAL_S = 60.0
POINTS = 20000  # about so many are looked at
FEW = 5  # points in a usual part: no LiDAR has so few

TYPES = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}  # of sensor_msgs/PointField


def positions(message):
    """x and y and z of some of the points of a PointCloud2. ValueError if it has none or data are missing."""
    fields = {field.name: field for field in message.fields}
    if not all(name in fields and fields[name].datatype in TYPES for name in "xyz"):
        raise ValueError("a cloud without x, y and z")
    order = ">" if message.is_bigendian else "<"
    kind = np.dtype({"names": list("xyz"), "formats": [order + TYPES[fields[n].datatype] for n in "xyz"],
                     "offsets": [fields[n].offset for n in "xyz"], "itemsize": message.point_step})
    count, step = message.width, message.row_step
    if len(message.data) < step * message.height or step < count * message.point_step:
        raise ValueError(f"a cloud of {message.width}x{message.height} with {len(message.data)} bytes")
    if message.height == 1 or step == count * message.point_step:
        points = np.frombuffer(message.data, kind, count * message.height)
    else:
        points = np.concatenate([np.frombuffer(message.data, kind, count, k * step) for k in range(message.height)])
    # An odd step takes points of every ring and every direction, however they are ordered.
    points = points[:: len(points) // POINTS // 2 * 2 + 1]
    return np.stack([points[name].astype(np.float32) for name in "xyz"])


def directions(points, min_range):
    """How many points each part of PART_DEG around has, from -180 degrees on, that are further away than `min_range`."""
    x, y, z = points
    square = x * x + y * y + z * z
    far = (square > min_range * min_range) & (square < np.inf)  # False for nan
    angle = np.degrees(np.arctan2(y[far], x[far]))
    return np.bincount(((angle + 180.0) / PART_DEG).astype(int) % PARTS, minlength=PARTS)


def ignored(ranges):
    """Which parts lie in one of the ranges "from:to" (degrees, counterclockwise)."""
    middle = -180.0 + PART_DEG * (np.arange(PARTS) + 0.5)
    result = np.zeros(PARTS, bool)
    for text in ranges:
        try:
            begin, end = (float(value) for value in text.split(":"))
        except ValueError:
            raise ValueError(f"`ignore` needs from:to in degrees, not {text!r}") from None
        result |= (middle - begin) % 360.0 <= (end - begin) % 360.0 if (end - begin) % 360.0 else True
    return result


class Watch:
    """The scans of one LiDAR."""

    def __init__(self, ignore=()):
        self.checked = ~ignored(ignore)
        if not self.checked.any():
            raise ValueError("`ignore` leaves no direction")
        self.usual = deque()  # (time, points in the middle one of the checked parts) of scans without a blind part
        self.empty_since = [None] * PARTS  # (time, scans)
        self.blind = np.zeros(PARTS, bool)
        self.empty = False  # whether the last scan alone looks covered
        self.share = 1.0  # of the usual points, in the worst checked direction

    def add(self, counts, now):
        """counts: from `directions`."""
        middle = float(np.median(counts[self.checked]))
        # At the start more than half may be covered already: then the best parts show what is usual.
        best = float(np.percentile(counts[self.checked], 90)) / 2
        usual = max([middle, best, float(FEW), *(value for _, value in self.usual)])
        empty = (counts < MIN_SHARE * usual) & self.checked
        # Only where enough of them are next to each other. Ignored ones count as neighbours: the
        # robot's own mast may be in the middle of a cover.
        alike = empty | ~self.checked
        starts = np.logical_and.reduce([np.roll(alike, -k) for k in range(WIDE)])
        wide = np.logical_or.reduce([np.roll(starts, k) for k in range(WIDE)]) & empty
        self.empty = bool(wide.any())
        for k in range(PARTS):
            if not wide[k]:
                self.empty_since[k] = None
            else:
                since, scans = self.empty_since[k] or (now, 0)
                self.empty_since[k] = since, scans + 1
        self.blind = np.array([s is not None and now - s[0] >= LASTS_S and s[1] >= LASTS_SCANS for s in self.empty_since])
        around = np.maximum.reduce([np.roll(np.where(self.checked, counts, 0), -k) for k in range(WIDE)])
        around = around[np.logical_and.reduce([np.roll(self.checked, -k) for k in range(WIDE)])]
        self.share = float(around.min() / usual) if len(around) else 1.0
        if not wide.any():
            self.usual.append((now, middle))
        while self.usual and now - self.usual[0][0] > USUAL_S and not wide.any():
            self.usual.popleft()

    def says(self):
        """What is wrong, or ""."""
        if not self.blind.any():
            return ""
        if self.blind[self.checked].all():
            return "nothing is seen in any direction: is the LiDAR covered?"
        angles = np.radians(-180.0 + PART_DEG * (np.flatnonzero(self.blind) + 0.5))
        middle = np.degrees(np.arctan2(np.sin(angles).sum(), np.cos(angles).sum()))
        side = ("ahead", "left", "behind", "right")[int(((middle + 45.0) % 360.0) // 90.0)]
        return (f"nothing is seen in {PART_DEG * int(self.blind.sum())} degrees around {middle:.0f} ({side}): is the LiDAR covered? "
                "What is always there, like the robot itself, belongs into `ignore`")
