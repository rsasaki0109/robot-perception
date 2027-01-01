"""Conversions between ROS-side data and robot-perception stream records.

Pure Python (no ROS imports) so it can be tested without a ROS install.
Matrices are plain nested lists or flat row-major lists.
"""

import json
import math
import threading
from collections import deque

SCHEMA_VERSION = 1
LIDAR_SENSOR_ID = 1

# Engine class ids (see scripts/grandtour/grandtour.py) -> derived_object_msgs
# Object.CLASSIFICATION_* values.
CLASSIFICATION = {1: 6, 2: 4, 3: 5, 4: 6, 5: 7, 6: 4, 7: 9, 10: 9, 11: 9, 12: 8}
CLASSIFICATION_UNKNOWN = 0
# Motion settings of the engine classes that are not people, `class=value`: car,
# bicycle, van, truck, tram, bus, trailer, motorcycle. The association distance
# is for detections at 10 Hz (20 m/s).
_VEHICLES = (1, 4, 5, 7, 10, 11, 12)
CLASS_MOTION = {
    name: [f"{c}={vehicle}" for c in _VEHICLES] + [f"3={bicycle}"]
    for name, vehicle, bicycle in (
        ("class_accel_spectral_density", 10, 10),
        ("class_initial_velocity_variance", 100, 25),
        ("class_max_association_distance_m", 2.0, 1.5),
        ("class_max_speed_mps", 40, 15),
    )
}

# Position std (m) assumed for a detection without a covariance: the centre of
# a long box is less certain than a person's (docs/evaluation.md, "Vehicles at
# 10 Hz").
CLASS_POSITION_STD = [f"{c}=0.3" for c in (*_VEHICLES, 3)]


def quaternion_to_matrix(x, y, z, w):
    """Rotation matrix (3x3 nested list) of a unit quaternion."""
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


# Written out, as these run for every detection and are several times as slow
# with loops.
def matmul(a, b):
    (b00, b01, b02), (b10, b11, b12), (b20, b21, b22) = b
    return [[x * b00 + y * b10 + z * b20, x * b01 + y * b11 + z * b21, x * b02 + y * b12 + z * b22]
            for x, y, z in a]


def transform_point(rotation, translation, point):
    """`rotation * point + translation`."""
    x, y, z = point
    return [a * x + b * y + c * z + t for (a, b, c), t in zip(rotation, translation)]


def rotate_covariance(rotation, covariance):
    """`R C R^T` for a 3x3 covariance."""
    return matmul(matmul(rotation, covariance), list(zip(*rotation)))


def position_covariance(pose_covariance_36, default_std):
    """The 3x3 position block of a ROS 6x6 covariance, or `default_std^2 I`
    when the publisher left it empty."""
    c = pose_covariance_36
    if c[0] > 0.0 and c[7] > 0.0 and c[14] > 0.0:
        return [list(c[0:3]), list(c[6:9]), list(c[12:15])]
    variance = default_std * default_std
    return [[variance, 0.0, 0.0], [0.0, variance, 0.0], [0.0, 0.0, variance]]


def is_finite(position, covariance=(), score=0.0):
    """Whether every number is finite. The engine reads JSON, which has no NaN:
    one in a detection would cost the whole scan."""
    # A sum is finite only if all its terms are.
    return math.isfinite(sum(position) + sum(map(sum, covariance)) + score)


def parse_class_values(entries):
    """`["1=0.3", "3=0.3"]` -> `{1: 0.3, 3: 0.3}`; empty entries are skipped."""
    out = {}
    for entry in filter(None, entries):
        name, _, value = entry.partition("=")
        try:
            out[int(name)] = float(value)
        except ValueError:
            raise ValueError(f"entry '{entry}' is not 'class id=value'") from None
        if not (math.isfinite(out[int(name)]) and out[int(name)] > 0.0):
            raise ValueError(f"entry '{entry}': the value must be positive")
    return out


def parse_class_map(entries):
    """`["person:2", "pedestrian:2"]` -> `{"person": 2, "pedestrian": 2}`."""
    out = {}
    for entry in entries:
        name, _, value = entry.rpartition(":")
        if not name:
            raise ValueError(f"class_map entry '{entry}' is not 'name:id'")
        out[name] = int(value)
    return out


def box_shape(size, rotation):
    """Engine shape of a box: `size` (length, width, height) along its own axes
    and `rotation` (3x3) of the box in the tracking frame. None without a
    usable size (detectors that report positions only)."""
    if not all(math.isfinite(v) and v > 0.0 for v in size):
        return None
    length, width, height = size
    (a, b, c), (d, e, f), (g, h, i) = rotation
    corners = []
    for x in (-length / 2, length / 2):
        for y in (-width / 2, width / 2):
            for z in (-height / 2, height / 2):
                corners += (a * x + b * y + c * z, d * x + e * y + f * z, g * x + h * y + i * z)
    return {"height": height, "width": width, "length": length, "rotation_y": 0.0, "corners": corners}


def lidar_batch_record(detections, frame_id, sequence, event_time_ns, arrival_time_ns, landmarks=(),
                       sensor_pose=None):
    """One `lidar_batch` input line.

    `detections` holds dicts with `position` (3 floats, already in
    `frame_id`), `covariance` (3x3), `class_label` (int or None), `score` and optionally
    `shape` (`box_shape`).
    `landmarks` are positions of static objects in `frame_id`, for the
    engine's --pose-correction.
    """
    records = []
    for d in detections:
        record = {
            "position": list(d["position"]),
            "covariance": [v for row in d["covariance"] for v in row],
            "score": d["score"],
        }
        if d["class_label"] is not None:
            record["class"] = d["class_label"]
        if d.get("shape") is not None:
            record["shape"] = d["shape"]
        records.append(record)
    batch = {
        "type": "lidar_batch",
        "schema_version": SCHEMA_VERSION,
        "sensor_id": LIDAR_SENSOR_ID,
        "sequence": sequence,
        "event_time_ns": event_time_ns,
        "arrival_time_ns": arrival_time_ns,
        "frame_id": frame_id,
        "detections": records,
    }
    if landmarks:
        batch["landmarks"] = [{"position": list(p)} for p in landmarks]
    if sensor_pose is not None:
        rotation, translation = sensor_pose
        batch["sensor_pose"] = [v for row, t in zip(rotation, translation) for v in (*row, t)] + [0.0, 0.0, 0.0, 1.0]
    return json.dumps(batch)


def setup_document(tracking_frame):
    """An engine setup whose LiDAR frame is the tracking frame.

    The node transforms detections into the tracking frame itself (with TF,
    at each detection's stamp), so the engine needs no extrinsics or ego
    poses. The camera entries are placeholders: the node runs LiDAR-only.
    """
    identity = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    return {
        "tracking_frame": tracking_frame,
        "lidar_frame": tracking_frame,
        "camera_frame": "unused_camera",
        "lidar_to_reference": identity,
        "camera_to_reference": identity,
        "intrinsics": {"fx": 1.0, "fy": 1.0, "cx": 0.5, "cy": 0.5, "skew": 0.0,
                       "image_width": 1, "image_height": 1},
        "near_plane": 0.1,
    }


def parse_output(line):
    """The JSON record of one engine output line, or None if it is not one."""
    try:
        record = json.loads(line)
    except ValueError:
        return None
    return record if isinstance(record, dict) else None


def tracks_from_output(line, include_tentative=False):
    """Tracks of one `lidar_frame` output line, or None for other records.
    See `tracks_from_record`."""
    record = parse_output(line)
    return None if record is None else tracks_from_record(record, include_tentative)


IDENTITY_4X4 = [1.0 if i % 5 == 0 else 0.0 for i in range(16)]


def tracks_from_record(record, include_tentative=False, include_duplicates=False):
    """Tracks of one `lidar_frame` record, or None for other records.

    Each track: `id`, `timestamp_ns`, `position`, `velocity`,
    `position_covariance` and `velocity_covariance` (3x3), `ellipse_95`
    (horizontal 95 % position ellipse: semi-major, semi-minor in m, yaw in
    rad), `classification`, `prediction_only`, `id_change_probability` (that
    the track moved to another person within the last second, or None).
    `smoothed` is true for a frame
    re-estimated with later scans (engine --smooth-lag), which arrives that
    many scans late; `health` is the frame's pipeline health (or None).
    `pose_jump_shift` is the row-major 4x4 transform the tracks were moved by
    because the ego pose jumped at this scan (or None), and `pose_correction`
    the one from the tracking frame as TF gives it to the one the tracks are in,
    if the pose of this scan was corrected (or None).

    A track that duplicates another one listed here (one object that the
    detector reported as two classes) is left out unless `include_duplicates`.
    """
    if record.get("type") != "lidar_frame":
        return None
    keep = {"confirmed", "tentative"} if include_tentative else {"confirmed"}
    # Somebody the sensor cannot see now has not left.
    kept = [t for t in record["tracks"] if t["lifecycle"] in keep or t.get("out_of_sight")]
    listed = {t["track_id"] for t in kept}
    tracks = []
    for track in kept:
        if not include_duplicates and track.get("duplicate_of") in listed:
            continue
        c = track["covariance"]
        ellipse = (track.get("uncertainty") or {}).get("position_ellipse_95")
        tracks.append(
            {
                "id": track["track_id"],
                "timestamp_ns": track["state_timestamp_ns"],
                "position": track["position"],
                "velocity": track["velocity"],
                "position_covariance": [c[0:3], c[6:9], c[12:15]],
                "velocity_covariance": [c[21:24], c[27:30], c[33:36]],
                "ellipse_95": ((ellipse["semi_major_m"], ellipse["semi_minor_m"], ellipse["yaw_rad"])
                               if ellipse else ellipse_95(c[0], c[1], c[7])),
                "classification": CLASSIFICATION.get(track["class_label"], CLASSIFICATION_UNKNOWN),
                "prediction_only": track["prediction_only"],
                "id_change_probability": track.get("id_change_probability"),
            }
        )
    return {"timestamp_ns": record["timestamp_ns"], "tracks": tracks,
            "smoothed": record.get("smoothed", False), "health": record.get("health"),
            "pose_jump_shift": record.get("pose_jump_shift"),
            "pose_correction": record.get("pose_correction")}


def matrix_to_quaternion(m):
    """(x, y, z, w) of the rotation in the upper left of a row-major 4x4."""
    w = 0.5 * math.sqrt(max(1.0 + m[0] + m[5] + m[10], 0.0))
    x = 0.5 * math.copysign(math.sqrt(max(1.0 + m[0] - m[5] - m[10], 0.0)), m[9] - m[6])
    y = 0.5 * math.copysign(math.sqrt(max(1.0 - m[0] + m[5] - m[10], 0.0)), m[2] - m[8])
    z = 0.5 * math.copysign(math.sqrt(max(1.0 - m[0] - m[5] + m[10], 0.0)), m[4] - m[1])
    return x, y, z, w


ID_CHANGE_WARNING = 0.1


def track_label(track_id, id_change_probability):
    """Marker text: the id, with a "?" while it may belong to someone else."""
    doubtful = id_change_probability is not None and id_change_probability >= ID_CHANGE_WARNING
    return f"{track_id}?" if doubtful else str(track_id)


CHI2_2DOF_95 = 5.991464547107979


def ellipse_95(xx, xy, yy):
    """(semi-major, semi-minor, yaw) of the 95 % ellipse of the horizontal
    covariance [[xx, xy], [xy, yy]]."""
    mean = 0.5 * (xx + yy)
    radius = math.sqrt(0.25 * (xx - yy) ** 2 + xy * xy)
    return (math.sqrt(CHI2_2DOF_95 * max(mean + radius, 0.0)),
            math.sqrt(CHI2_2DOF_95 * max(mean - radius, 0.0)),
            0.5 * math.atan2(2.0 * xy, xx - yy))


# diagnostic_msgs/DiagnosticStatus levels.
DIAGNOSTIC_OK, DIAGNOSTIC_WARN, DIAGNOSTIC_ERROR, DIAGNOSTIC_STALE = 0, 1, 2, 3
HEALTH_LEVEL = {"ok": DIAGNOSTIC_OK, "degraded": DIAGNOSTIC_WARN, "failed": DIAGNOSTIC_ERROR}


class HealthSummary:
    """Collects what happens between two diagnostics, so that a fault of a
    single frame, or a crash the node recovered from, is reported once."""

    def __init__(self):
        self.lock = threading.Lock()
        self.clear()

    def clear(self):
        """Forgets the engine's health (it was restarted), not the problems."""
        with self.lock:
            self.latest = None
            self.pending = None
            self.problems = getattr(self, "problems", [])

    def add(self, health):
        """The health of the next frame."""
        with self.lock:
            self.latest = health
            self.pending = health if self.pending is None else merge_health(self.pending, health)

    def add_problem(self, level, text):
        with self.lock:
            if (level, text) not in self.problems:
                self.problems.append((level, text))

    def take(self):
        """(health, problems) since the last call; without a new frame, the
        health of the latest one again."""
        with self.lock:
            health, problems = self.pending or self.latest, self.problems
            self.pending, self.problems = None, []
            return health, problems


class IgnoredClasses:
    """Detections left out because `class_map` does not know their class. Some
    are meant to be, but when it knows none of the detector's names, nothing
    is ever tracked."""

    MAX_NAMES = 10

    def __init__(self):
        self.any_known = False
        self.names = {}  # in the order they were first seen

    def known(self):
        self.any_known = True

    def ignored(self, name):
        """Whether the name is new."""
        if name in self.names or len(self.names) >= self.MAX_NAMES:
            return False
        self.names[name] = None
        return True

    def report(self):
        """(problems, values) for `diagnostic_status`."""
        if not self.names:
            return [], []
        names = ", ".join(repr(name) for name in self.names)
        problems = [] if self.any_known else [
            (DIAGNOSTIC_WARN, f"no detection has a class of class_map, only {names}")]
        return problems, [("ignored_classes", names)]


class AwakeClock:
    """A clock that stands still while its program does. It has to be read
    more often than every `MAX_STEP_S` to go on at full speed."""

    MAX_STEP_S = 0.04  # the node reads it every 0.02 s while an array waits

    def __init__(self):
        self.time, self.last = 0.0, float("-inf")

    def read(self, now):
        self.time += min(now - self.last, self.MAX_STEP_S)
        self.last = now
        return self.time


class Backlog:
    """Scans sent to the engine whose tracks are not published yet, so that
    the node can skip scans instead of falling ever further behind.

    Times are seconds of any steady clock.
    """

    # When the engine writes nothing for this long, it rejected the scans.
    NO_OUTPUT_S = 1.0
    LATE_S = 0.5
    # How old the newest tracks get: judged over OVER_S, without the oldest 1 %, and from SURE of them on. Older than
    # BROKEN_S, they did not come slowly but not at all.
    OVER_S, SURE, BROKEN_S = 30.0, 50, 3.0

    def __init__(self, limit, max_age=LATE_S):
        self.limit = limit  # 0: never busy
        self.max_age = max_age  # of who uses the tracks (s), 0: unknown
        self.newest, self.oldest = None, deque()  # (time, age) of the last tracks; (time, age that the ones before had reached)
        self.lock = threading.Lock()
        self.scans = deque()
        self.progress = float("-inf")
        self.reading = False
        self.unanswered_since = None
        self.skipped, self.worst_delay, self.worst_age = 0, None, None

    def clear(self):
        """The engine was restarted."""
        with self.lock:
            self.scans.clear()
            self.unanswered_since = None

    def sent(self, stamp_ns, received, now):
        """A scan stamped `stamp_ns`, received at `received`, goes to the engine."""
        with self.lock:
            if not self.scans:
                self.progress = now
            self.scans.append((stamp_ns, received))
            if self.unanswered_since is None:
                self.unanswered_since = now

    def output(self, reading, now):
        """The node starts (`reading`) or has finished handling one line of
        engine output; meanwhile a silent engine means nothing."""
        with self.lock:
            self.reading, self.progress = reading, now
            self.unanswered_since = None

    def unanswered(self):
        """When the first scan was sent that the engine has not reacted to by
        any output since, or None. It reacts to every scan, also to one it
        rejects (--emit-diagnostics)."""
        with self.lock:
            return self.unanswered_since

    def published(self, stamp_ns, now, age):
        """The tracks of the scan are out, `age` seconds after its stamp; so
        are those of all scans before it, or they were rejected."""
        with self.lock:
            self.worst_age = age if self.worst_age is None else max(self.worst_age, age)
            if self.newest is not None and (reached := self.newest[1] + now - self.newest[0]) < self.BROKEN_S:
                self.oldest.append((now, reached))
            self.newest = now, age
            if all(stamp != stamp_ns for stamp, _ in self.scans):
                return
            while True:
                stamp, received = self.scans.popleft()
                if stamp == stamp_ns:
                    break
            self.worst_delay = max(self.worst_delay or 0.0, now - received)

    def busy(self, now):
        """Whether to wait before sending another scan."""
        with self.lock:
            if self.scans and not self.reading and now - self.progress > self.NO_OUTPUT_S:
                self.scans.clear()
            return 0 < self.limit <= len(self.scans)

    def behind(self):
        """Whether more scans wait after the one being published."""
        with self.lock:
            return len(self.scans) > 1

    def skip(self, count):
        with self.lock:
            self.skipped += count

    def take(self, now):
        """(problems, values) for `diagnostic_status` since the last call."""
        with self.lock:
            while self.oldest and now - self.oldest[0][0] > self.OVER_S:
                self.oldest.popleft()
            reached = sorted(reached for _, reached in self.oldest)
            skipped, delay, age = self.skipped, self.worst_delay, self.worst_age
            self.skipped, self.worst_delay, self.worst_age = 0, None, None
        problems, values = [], []
        if skipped:
            problems.append((DIAGNOSTIC_WARN, f"overloaded: {skipped} scans skipped"))
        if delay is not None:
            values.append(("processing_delay_ms", f"{delay * 1e3:.1f}"))
            if delay > self.LATE_S:
                problems.append((DIAGNOSTIC_WARN, f"tracks published {delay:.1f} s late"))
        if age is not None:
            values.append(("track_age_ms", f"{age * 1e3:.1f}"))
        slow = False
        if len(reached) >= self.SURE:
            reached = reached[int(0.99 * (len(reached) - 1))]
            # Somebody who uses them gets them a little later.
            needed = math.ceil(10 * (1.2 * reached + 0.05)) / 10
            values.append(("max_age_needed_s", f"{needed:.1f}"))
            slow = 0 < self.max_age < reached
            if slow:
                problems.append((DIAGNOSTIC_WARN, f"tracks get {reached:.2f} s old before the next ones come: max_age has to be {needed:.1f} s"))
        if not slow and age is not None and 0 < self.max_age < age and (delay or 0.0) <= self.LATE_S:
            problems.append((DIAGNOSTIC_WARN, f"tracks {age:.1f} s old when published"))
        return problems, values


FAULT = " (fault)"  # at the end of a value that is one
SUSPECTED = " (not sure yet)"  # at the end of a value that may become one within seconds


def with_camera_names(health, names):
    """The health of one camera's image with `camera_angles`, {key: text} for
    the diagnostics. names: {sensor id of the engine: name of the camera}."""
    def name(sensor):
        return names.get(sensor) or "camera"

    def fault(code):
        return FAULT if code in health.get("faults", []) else ""

    def said(found, code):
        return SUSPECTED if found.get("suspected") else fault(code)

    angles = {}
    pitch = health.get("camera_pitch")
    if pitch:
        angles[f"camera_pitch {name(pitch['sensor_id'])}"] = (
            f"{abs(pitch['error_rad']):.3f} rad further {'down' if pitch['error_rad'] > 0 else 'up'} than TF says "
            f"(+- {pitch['std_rad']:.3f}, {pitch['people']} people), if its height is right{said(pitch, 'camera_pitch')}")
    height = health.get("camera_height")
    if height:
        angles[f"camera_height {name(height['sensor_id'])}"] = (
            f"{height['height_m']:.2f} m above the ground (+- {height['std_m']:.2f}, {height['people']} people), "
            f"TF and ground_z say {height['setup_m']:.2f} m{said(height, 'camera_height')}")
    for yaw in health.get("camera_yaw") or []:
        # The same for both cameras: say it once.
        if yaw["sensor_id"] < yaw["other_sensor_id"]:
            angles[f"camera_yaw {name(yaw['sensor_id'])} / {name(yaw['other_sensor_id'])}"] = (
                f"{abs(yaw['error_rad']):.3f} rad: the first looks further {'right' if yaw['error_rad'] > 0 else 'left'} "
                f"or the second further {'left' if yaw['error_rad'] > 0 else 'right'} than TF says "
                f"(+- {yaw['std_rad']:.3f}, {yaw['people']} people){fault('camera_yaw')}")
    for pending in health.get("camera_yaw_pending") or []:
        if pending["sensor_id"] < pending["other_sensor_id"]:
            angles[f"camera_yaw_pending {name(pending['sensor_id'])} / {name(pending['other_sensor_id'])}"] = (
                f"{pending['people']} people agree on an angle, {pending['needed']} needed")
    for offset in health.get("camera_time_offset") or []:
        if offset["sensor_id"] < offset["other_sensor_id"]:
            first, second = name(offset["sensor_id"]), name(offset["other_sensor_id"])
            angles[f"camera_time_offset {first} / {second}"] = (
                f"for the same moment the time stamps of {first} are {1e3 * abs(offset['offset_s']):.0f} ms "
                f"{'later' if offset['offset_s'] > 0 else 'earlier'} than those of {second} "
                f"(+- {1e3 * offset['std_s']:.0f}, {offset['people']} people){fault('camera_time_offset')}")
    unplaced = health.get("unplaced_people")
    if unplaced:
        angles[f"camera_no_position {name(unplaced['sensor_id'])}"] = (
            f"{unplaced['without_position']} of {unplaced['boxes']} boxes of people nearby tell no position. TF and ground_z put "
            f"the camera {unplaced['camera_height_m']:.2f} m above the ground: if that is wrong, correct TF, or set ground_z to the "
            "height of the ground in the base frame. If it is right, check that the frame of camera_info is an optical one "
            "(z ahead, y down)")
    return {**health, "camera_angles": angles} if angles else health


def merge_health(before, after):
    """The later health with the worst status, all faults and the summed
    events of both."""
    def level(health):
        return HEALTH_LEVEL.get(health.get("status"), DIAGNOSTIC_ERROR)

    events = dict(before.get("events") or {})
    for key, count in (after.get("events") or {}).items():
        events[key] = events.get(key, 0) + count
    for key in ("blind_direction_deg", "heading_error_deg", "pose_delay_ms", "pose_delay_std_ms",
                "pose_delay_corrected_ms", "understated_position_std", "overstated_position_std"):
        if after.get(key) is None and before.get(key) is not None:
            after = {**after, key: before[key]}
    angles = {**(before.get("camera_angles") or {}), **(after.get("camera_angles") or {})}
    if angles:  # each image has those of its own camera
        after = {**after, "camera_angles": angles}
    return {**after, "status": max(before, after, key=level).get("status"),
            "faults": list(dict.fromkeys([*before.get("faults", []), *after.get("faults", [])])),
            "events": events}


def diagnostic_status(health, problems=()):
    """A DiagnosticStatus as (level, message, [(key, value)]) from the engine's
    latest frame health (or None) and the node's own `problems`, a list of
    (level, text) such as the engine not running or no detections arriving.
    The level is the worst of the two; the message lists every fault."""
    level, messages, values = DIAGNOSTIC_OK, [], []
    if health is not None:
        level = HEALTH_LEVEL.get(health.get("status"), DIAGNOSTIC_ERROR)
        messages.extend(health.get("faults", []))
        for key in ("epoch", "detections", "established_tracks", "all_missed_streak"):
            if key in health:
                values.append((key, str(health[key])))
        for key in ("latency_ns", "scan_gap_ns"):
            if health.get(key) is not None:
                values.append((key.replace("_ns", "_ms"), f"{health[key] * 1e-6:.1f}"))
        if health.get("blind_direction_deg") is not None:
            values.append(("blind_direction_deg", f"{health['blind_direction_deg']:.0f}"))
        if health.get("heading_error_deg") is not None:
            values.append(("heading_error_deg", f"{health['heading_error_deg']:.1f}"))
        if health.get("heading_errors"):
            values.append(("heading_errors", str(health["heading_errors"])))
        if health.get("pose_delay_ms") is not None:
            values.append(("pose_delay_ms", f"{health['pose_delay_ms']:.0f}"))
        if health.get("pose_delay_std_ms") is not None:
            values.append(("pose_delay_std_ms", f"{health['pose_delay_std_ms']:.0f}"))
        if health.get("pose_delay_corrected_ms") is not None:
            values.append(("pose_delay_corrected_ms", f"{health['pose_delay_corrected_ms']:.0f}"))
        for item in health.get("understated_position_std") or []:
            values.append((f"position_std class {item.get('class_label')}",
                           f"needs {item['suggested_std_m']:.2f} m ({100 * item['refused_share']:.1f} % refused)"))
        for item in health.get("overstated_position_std") or []:
            values.append((f"position_std class {item.get('class_label')}",
                           f"{item['suggested_std_m']:.2f} m is enough ({item['claimed_std_m']:.2f} m given)"))
        values.extend(sorted((health.get("camera_angles") or {}).items()))
        for item in health.get("detection_gaps") or []:
            reach = f"above {item['from_m']:.0f}" if item.get("to_m") is None else f"{item['from_m']:.0f}-{item['to_m']:.0f}"
            values.append((f"detection_gaps class {item.get('class_label')} {reach} m", f"{item['gaps_per_minute']:.1f} per minute"))
        if health.get("nis_average") is not None:
            values.append(("nis_average", f"{health['nis_average']:.2f}"))
        if health.get("noise_scale") is not None:
            horizontal, vertical = health["noise_scale"]
            values.append(("noise_scale", f"{horizontal:.3g} / {vertical:.3g}"))
        for key, count in sorted((health.get("events") or {}).items()):
            if count:
                values.append((key, str(count)))
    elif not problems:
        level, messages = DIAGNOSTIC_STALE, ["no tracking output yet"]
    for problem_level, text in problems:
        level = max(level, problem_level)
        messages.append(text)
    return level, ", ".join(messages) if messages else "ok", values


class IdRemapper:
    """Keeps published ids unique when the engine process restarts (its ids
    start again from 1): ids of each new engine run are shifted past every id
    published before.

    A node that is started again knows no old ids. With `since`, a time before
    its first start, it begins at 100 ids for every second since then, which is
    more than it gives to new objects."""

    def __init__(self, since=0.0, now=0.0):
        self.offset = int(100 * max(now - since, 0.0)) if since > 0 else 0
        self.max_published = self.offset

    def __call__(self, engine_id):
        published = engine_id + self.offset
        self.max_published = max(self.max_published, published)
        return published

    def engine_restarted(self):
        self.offset = self.max_published


def restart_delay(failures, base=0.5, maximum=10.0):
    """Seconds to wait before restarting the engine after `failures`
    consecutive failures (exponential back-off)."""
    return min(base * 2 ** max(failures - 1, 0), maximum)


# A ROS 6x6 covariance of a position or velocity, whose block goes into the
# upper left: the tracker estimates no orientation, so the angular part has a
# large variance.
COVARIANCE_36 = [1e6 if i in (21, 28, 35) else 0.0 for i in range(36)]
