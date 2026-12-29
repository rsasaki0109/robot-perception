"""Input of the node in `camera_only` mode: 2D boxes, the camera's calibration
and its place on the robot. Where the people are is worked out by the engine."""

import json
import math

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

    def __init__(self, name, sensor_id):
        self.name, self.sensor_id = name, sensor_id  # name "" for the only one
        self.subscription = self.info = self.camera = self.last_message_time = None
        self.problem = "no camera_info"
        self.sequence = 0
        self.newest_ns, self.arrived_at = -1, float("-inf")

    def label(self, text):
        return f"{self.name}: {text}" if self.name else text

    def may_send_older(self, stamp_ns, now):
        """Whether an image from before `stamp_ns` may still come, `now` in monotonic seconds."""
        return self.newest_ns < stamp_ns and now - self.arrived_at < self.SILENT_S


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
        # Turns a direction of the rectified camera into one of the raw camera.
        self.rotation = ([[r[0], r[3], r[6]], [r[1], r[4], r[7]], [r[2], r[5], r[8]]] if rectified and any(r)
                         else [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        self.d = [] if rectified or not any(info.d) else list(info.d)
        self.fisheye = info.distortion_model == "equidistant"
        if self.d and not self.fisheye and info.distortion_model not in ("plumb_bob", "rational_polynomial"):
            raise ValueError(f"unknown distortion model {info.distortion_model!r}: run the detector on the rectified image")
        self.d += [0.0] * (8 - len(self.d))
        self.distorted = any(self.d)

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
    """One `camera_batch` input line of a `Source`. `boxes` holds (box, class id, score);
    `base_pose` is the robot's (rotation, translation) in the tracking frame."""
    return json.dumps({
        "type": "camera_batch",
        "schema_version": convert.SCHEMA_VERSION,
        "sensor_id": source.sensor_id,
        "sequence": source.sequence,
        "event_time_ns": event_time_ns,
        "arrival_time_ns": arrival_time_ns,
        "frame_id": CAMERA_FRAME,
        "detections": [{"detection_id": k, "bbox": box, "class": label, "score": score}
                       for k, (box, label, score) in enumerate(boxes)],
        "reference_pose": pose_values(*base_pose),
        "camera": source.camera.record,
    })
