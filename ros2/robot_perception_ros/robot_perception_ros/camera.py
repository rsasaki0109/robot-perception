"""Input of the node in `camera_only` mode: 2D boxes, the camera's calibration
and its place on the robot. Where the people are is worked out by the engine."""

import json
import math
from bisect import bisect_left
from collections import deque
from operator import neg

from rclpy.serialization import deserialize_message
from vision_msgs.msg import Detection2DArray

from robot_perception_ros import convert
from robot_perception_ros.detections import NO_COVARIANCE, Detection, Detections

CAMERA_SENSOR_ID = 2  # of the first camera
CAMERA_FRAME = "camera"


def read(data):
    """The `Detections` of a serialized `Detection2DArray`: `position` is the
    middle of the box and `size` its width and height, in pixels."""
    message = deserialize_message(data, Detection2DArray)
    items = []
    for detection in message.detections:
        best = max(detection.results, key=lambda r: r.hypothesis.score, default=None)
        middle, box = detection.bbox.center.position, detection.bbox
        items.append(Detection(
            best.hypothesis.class_id if best is not None else None,
            best.hypothesis.score if best is not None else 1.0,
            NO_COVARIANCE, (middle.x, middle.y), None, (box.size_x, box.size_y)))
    stamp = message.header.stamp
    return Detections(stamp.sec * 1_000_000_000 + stamp.nanosec, message.header.frame_id, items)


class Source:
    """One camera of the node: what arrived from it and what is known about it."""

    SILENT_S = 1.0  # as in the engine
    LEARN_S = 5.0  # a camera that is new, or was silent, is watched so long
    REMEMBER_S = 30.0  # how long an image in the wrong order counts
    MARGIN_S = 0.01
    LOSS_S = 0.4  # losing all images is as bad as a delay of so much, losing some in proportion

    def __init__(self, name, sensor_id):
        self.name, self.sensor_id = name, sensor_id  # name "" for the only one
        self.subscription = self.info = self.camera = self.last_message_time = None
        self.problem = "no camera_info"
        self.sequence = 0
        self.newest_ns, self.arrived_at = -1, float("-inf")
        self.since = float("-inf")
        self.needs = deque()  # (when, how long the others would have had to wait), of every image
        self.need = 0.0
        self.recent = deque(maxlen=32)  # (stamp, when it arrived)
        self.colors = deque(maxlen=16)  # (stamp, rows)

    def label(self, text):
        return f"{self.name}: {text}" if self.name else text

    def colors_arrive(self, image):
        """Keeps a `colors` message of the detector node until its boxes are used."""
        width, data = image.width, bytes(image.data)
        if width > 0 and image.step == width and len(data) == width * image.height:
            rows = [data[k:k + width] for k in range(0, len(data), width)]
            self.colors.append((image.header.stamp.sec * 1_000_000_000 + image.header.stamp.nanosec, rows))

    def colors_of(self, stamp_ns, count):
        """The rows for the `count` boxes with this stamp; None for each if they did not come."""
        for stamp, rows in self.colors:
            if stamp == stamp_ns and len(rows) == count:
                return rows
        return [None] * count

    def arrive(self, stamp_ns, now, others, wait):
        """Takes note of an image that came `now` (monotonic seconds), and how long a newer one of
        another camera had to wait for it. More than `wait` does not count: that is too long."""
        if now - self.arrived_at >= self.SILENT_S:
            self.since = now
        newer = [at for other in others for stamp, at in other.recent if stamp > stamp_ns]
        needed = now - min(newer) + self.MARGIN_S if newer else 0.0
        self.needs.append((now, needed if needed <= wait + self.MARGIN_S else 0.0))  # else it is lost anyway
        while now - self.needs[0][0] > self.REMEMBER_S:
            self.needs.popleft()
        needs, count = sorted((needed for _, needed in self.needs), reverse=True), len(self.needs)
        # Waiting for the k-th longest loses k images.
        self.need = min((*needs, 0.0), key=lambda needed: needed + self.LOSS_S * bisect_left(needs, -needed, key=neg) / count)
        self.newest_ns, self.arrived_at = stamp_ns, now
        self.recent.append((stamp_ns, now))

    def worth_waiting(self, stamp_ns, now, wait):
        """How long an image of another camera with `stamp_ns` waits for an older one of this: so long that
        the delay and the images that come even later cost least, at most `wait`. 0 if the images have been coming in order, like
        those of one detector that takes the cameras in turn."""
        if self.newest_ns >= stamp_ns or now - self.arrived_at >= self.SILENT_S:
            return 0.0
        if now - self.since < self.LEARN_S:
            return wait
        return min(self.need, wait)


class Camera:
    """Pinhole model for the pixels of the boxes, from a `CameraInfo`.

    rectified: the detector ran on the rectified image (`P` and `R` count).
    Otherwise it ran on the raw image, and the distortion is removed from the
    boxes. ValueError with an explanation if the camera is not calibrated or
    its distortion is unknown.
    """

    def __init__(self, info, rectified):
        self.width, self.height = int(info.width), int(info.height)
        k, p, r = list(info.k), list(info.p), list(info.r)
        if rectified:
            self.fx, self.fy, self.cx, self.cy = p[0], p[5], p[2], p[6]
        else:
            self.fx, self.fy, self.cx, self.cy = k[0], k[4], k[2], k[5]
        if not (self.fx > 0.0 and self.fy > 0.0 and self.width > 0 and self.height > 0):
            raise ValueError("camera_info is not calibrated")
        if not all(math.isfinite(v) for v in (*k, *p, *r, *info.d)):
            raise ValueError("camera_info has values that are not numbers")
        if rectified and any(r) and any(abs(math.hypot(*row) - 1.0) > 0.01 for row in (r[:3], r[3:6], r[6:])):
            raise ValueError("R in camera_info is not a rotation")
        # Turns a direction of the rectified camera into one of the raw camera.
        self.rotation = ([[r[0], r[3], r[6]], [r[1], r[4], r[7]], [r[2], r[5], r[8]]] if rectified and any(r)
                         else [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        self.d = [] if rectified or not any(info.d) else list(info.d)
        self.fisheye = info.distortion_model == "equidistant"
        if self.d and not self.fisheye and info.distortion_model not in ("plumb_bob", "rational_polynomial"):
            raise ValueError(f"unknown distortion model {info.distortion_model!r}: run the detector on the rectified image")
        self.d += [0.0] * (8 - len(self.d))
        self.distorted = any(self.d)
        # The camera is kept once it is known: values that cannot be right would stay.
        middle = self.undistort(self.width / 2, self.height / 2)
        if not (all(0.01 < f / self.width < 1000.0 for f in (self.fx, self.fy))
                and all(abs(at - size / 2) < 10.0 * size
                        for at, size in ((self.cx, self.width), (self.cy, self.height), (middle[0], self.width), (middle[1], self.height)))):
            raise ValueError("camera_info has impossible values")

    def distort(self, x, y):
        """Where the lens puts the direction (x, y, 1)."""
        d, r2 = self.d, x * x + y * y
        if self.fisheye:
            r = math.sqrt(r2)
            angle = math.atan(r)
            a2 = angle * angle
            factor = angle * (1 + a2 * (d[0] + a2 * (d[1] + a2 * (d[2] + a2 * d[3])))) / r if r > 1e-9 else 1.0
            return x * factor, y * factor
        radial = (1 + r2 * (d[0] + r2 * (d[1] + r2 * d[4]))) / (1 + r2 * (d[5] + r2 * (d[6] + r2 * d[7])))
        return (x * radial + 2 * d[2] * x * y + d[3] * (r2 + 2 * x * x),
                y * radial + d[2] * (r2 + 2 * y * y) + 2 * d[3] * x * y)

    def undistort(self, u, v):
        """The pixel where the point would be without distortion."""
        if not self.distorted:
            return u, v
        x0, y0 = (u - self.cx) / self.fx, (v - self.cy) / self.fy
        x, y = x0, y0
        for _ in range(20):
            xd, yd = self.distort(x, y)
            x, y = x + x0 - xd, y + y0 - yd
        return self.fx * x + self.cx, self.fy * y + self.cy

    def box(self, middle, size):
        """[x_min, y_min, x_max, y_max] for the engine. An edge at the border of
        the image stays there, so that the engine knows it as cut off."""
        (u, v), (w, h) = middle, size
        left, _ = self.undistort(u - w / 2, v)
        right, _ = self.undistort(u + w / 2, v)
        _, top = self.undistort(u, v - h / 2)
        _, bottom = self.undistort(u, v + h / 2)
        inside = 3.0  # pixels; as in the engine
        return [0.0 if u - w / 2 < inside else left,
                0.0 if v - h / 2 < inside else top,
                float(self.width) if u + w / 2 > self.width - inside else right,
                float(self.height) if v + h / 2 > self.height - inside else bottom]

    def place(self, rotation, translation):
        """The camera is at (rotation, translation) on the robot."""
        self.record = {
            "camera_to_reference": pose_values(convert.matmul(rotation, self.rotation), translation),
            "intrinsics": {"fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy, "skew": 0.0,
                           "image_width": self.width, "image_height": self.height},
        }


def setup_document(tracking_frame):
    """The engine's setup; every batch says which camera it is from."""
    return {**convert.setup_document(tracking_frame), "camera_frame": CAMERA_FRAME}


def pose_values(rotation, translation):
    """Row-major 4x4."""
    return [v for row, t in zip(rotation, translation) for v in (*row, t)] + [0.0, 0.0, 0.0, 1.0]


def batch_record(boxes, source, event_time_ns, arrival_time_ns, base_pose):
    """One `camera_batch` input line of a `Source`. `boxes` holds (box, class id, score, colors or None);
    `base_pose` is the robot's (rotation, translation) in the tracking frame."""
    return json.dumps({
        "type": "camera_batch",
        "schema_version": convert.SCHEMA_VERSION,
        "sensor_id": source.sensor_id,
        "sequence": source.sequence,
        "event_time_ns": event_time_ns,
        "arrival_time_ns": arrival_time_ns,
        "frame_id": CAMERA_FRAME,
        "detections": [{"detection_id": k, "bbox": box, "class": label, "score": score,
                        **({"appearance": list(colors)} if colors and any(colors) else {})}
                       for k, (box, label, score, colors) in enumerate(boxes)],
        "reference_pose": pose_values(*base_pose),
        "camera": source.camera.record,
    })
