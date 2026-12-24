#!/usr/bin/env python3
"""Convert CrowdBot_v2 recordings to robot-perception inputs.

CrowdBot_v2 (https://zenodo.org/records/17694140, CC BY 4.0): a personal
mobility robot (Qolo) in the crowds of a street market, 20 Hz. Its
processed_*.zip archives hold 3D pedestrian detections and the robot's pose per
scan, which is all the tracker needs. There are no manual labels.

The published detections (and point clouds) are already in the map frame. They
are moved back to the robot with the published pose, as a live detector would
give them.

    python3 scripts/crowdbot/convert_crowdbot.py --root <..._processed> \
        --run defaced_2021-12-03-19-27-16_filtered_lidar_odom --out <dir>
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1
PEDESTRIAN = 2
FRAME = "robot"


class _ArraysOnly(pickle.Unpickler):
    """The files are pickled dictionaries: load arrays, refuse everything else."""

    MODULES = {"numpy", "numpy.core.multiarray", "numpy._core.multiarray"}
    NAMES = {"ndarray", "dtype", "_reconstruct", "scalar"}

    def find_class(self, module, name):
        if module in self.MODULES and name in self.NAMES:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused {module}.{name}")


def load_dict(path: Path) -> dict:
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        read = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}[version]
        shape, _, dtype = read(f)
        if shape != () or not dtype.hasobject:
            raise ValueError(f"{path}: expected a pickled dictionary")
        return _ArraysOnly(f).load().item()


def pose_matrix(position: np.ndarray, quaternion_xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = quaternion_xyzw / np.linalg.norm(quaternion_xyzw)
    out = np.eye(4)
    out[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    out[:3, 3] = position
    return out


def box_corners(length: float, width: float, height: float, yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c * x - s * y, s * x + c * y, z] for z in (-height / 2, height / 2)
                     for x, y in ((length / 2, width / 2), (length / 2, -width / 2),
                                  (-length / 2, -width / 2), (-length / 2, width / 2))])


def convert(detections: dict, poses: dict, variance: float) -> tuple[dict, list[dict]]:
    stamps = np.rint(np.asarray(poses["timestamp"]) * 1e9).astype(np.int64)
    if len(detections) != len(stamps):
        raise ValueError(f"{len(detections)} scans but {len(stamps)} poses")
    if np.any(np.diff(stamps) <= 0):
        raise ValueError("time stamps do not increase")
    transforms, inputs = [], []
    for i, stamp in enumerate(stamps):
        world_robot = pose_matrix(poses["position"][i], poses["orientation"][i])
        transforms.append({"timestamp_ns": int(stamp), "transform": world_robot.reshape(-1).tolist()})
        rotation, origin = world_robot[:3, :3], world_robot[:3, 3]
        heading = np.arctan2(rotation[1, 0], rotation[0, 0])
        out = []
        # x, y, z, length, width, height, yaw, score in the map frame
        for x, y, z, l, w, h, yaw, score in np.asarray(detections[i], float).reshape(-1, 8):
            out.append({
                "position": (rotation.T @ (np.array([x, y, z]) - origin)).tolist(),
                "covariance": (np.eye(3) * variance).reshape(-1).tolist(),
                "class": PEDESTRIAN, "score": round(float(score), 4),
                "shape": {"height": h, "width": w, "length": l, "rotation_y": 0.0,
                          "corners": box_corners(l, w, h, yaw - heading).reshape(-1).tolist()},
            })
        inputs.append({"type": "lidar_batch", "schema_version": SCHEMA_VERSION, "sensor_id": 1, "sequence": i,
                       "event_time_ns": int(stamp), "arrival_time_ns": int(stamp), "frame_id": FRAME,
                       "detections": out})
    identity = np.eye(4).reshape(-1).tolist()
    setup = {
        "tracking_frame": "world", "lidar_frame": FRAME, "camera_frame": "camera_unused",
        "lidar_to_reference": identity, "camera_to_reference": identity,
        "intrinsics": {"fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 240.0, "skew": 0.0,
                       "image_width": 640, "image_height": 480},
        "near_plane": 0.3, "poses": transforms, "pose_max_gap_ns": 200_000_000,
    }
    return setup, inputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="extracted <date>_<mode>_defaced_processed directory")
    parser.add_argument("--run", required=True, help="recording, e.g. defaced_<stamp>_filtered_lidar_odom")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--default-covariance", type=float, default=0.04, help="position variance (m^2)")
    args = parser.parse_args()
    setup, inputs = convert(load_dict(args.root / "alg_res/detections" / f"{args.run}.npy"),
                            load_dict(args.root / "source_data/tf_qolo" / f"{args.run}_tfqolo_sampled.npy"),
                            args.default_covariance)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "setup.json").write_text(json.dumps(setup))
    with open(args.out / "inputs.jsonl", "w") as f:
        for line in inputs:
            f.write(json.dumps(line) + "\n")
    print(f"{len(inputs)} scans, {sum(len(l['detections']) for l in inputs)} detections -> {args.out}")


if __name__ == "__main__":
    main()
