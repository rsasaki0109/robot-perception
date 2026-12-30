#!/usr/bin/env python3
r"""The measurement of scripts/camera/two_cameras.py on Argoverse 2, whose
cameras look about 45 degrees apart and overlap by about 9 degrees.

First each recording of 15 s alone, then all of them one after the other, in
every rotation of their order: one long drive, as if the car had been moved to
another street in between. For that all need the same two cameras.

The dataset is under CC BY-NC-SA 4.0 (non-commercial). A detector's boxes are
expected per image, with the time stamp as the name:
    <boxes>/<model>/<recording>/<camera>/<time stamp in ns>.txt
as scripts/camera/detect_yolox.py writes them, and per recording the poses and
calibration/{intrinsics,egovehicle_SE3_sensor}.feather below <root>.

usage: two_cameras.py --root av2 --boxes boxes <recording>:ring_front_center:ring_front_right [...]
Requires numpy and pyarrow.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pyarrow.feather as feather

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "camera"))
from two_cameras import LEFT, RIGHT, Recording, common, tables, transform  # noqa: E402


# Between two recordings that are joined (s), and how far apart they are put (m).
PAUSE_S = 1.0
APART_M = 3000.0


class Ring(Recording):
    margin = (2.2, 1.5)
    # The frame of the vehicle is at its rear axle, one wheel radius up.
    ground_z = "-0.33"


class Joined:
    """Recordings one after the other."""

    ground_z = Ring.ground_z

    def __init__(self, recordings):
        self.recordings, self.setup = recordings, recordings[0].setup

    def images(self, *wrong):
        records, start = [], 10**9
        for number, recording in enumerate(self.recordings):
            part = recording.images(*wrong)
            shift = start - part[0]["event_time_ns"]
            for record in part:
                record["sequence"] += 100_000 * number
                record["event_time_ns"] += shift
                record["arrival_time_ns"] += shift
                record["reference_pose"][3] += APART_M * number
            records += part
            start = records[-1]["event_time_ns"] + round(PAUSE_S * 1e9)
        return records


def placed(row):
    w, x, y, z = (row[k] for k in ("qw", "qx", "qy", "qz"))
    rotation = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    return transform(rotation, [row[k] for k in ("tx_m", "ty_m", "tz_m")])


def argoverse(args, entry, model):
    name, *cameras = entry.split(":")
    folder = args.root / name
    calibration = {row["sensor_name"]: row for row in feather.read_table(folder / "calibration/intrinsics.feather").to_pylist()}
    mounted = {row["sensor_name"]: placed(row) for row in feather.read_table(folder / "calibration/egovehicle_SE3_sensor.feather").to_pylist()}
    rows = sorted(feather.read_table(folder / "city_SE3_egovehicle.feather").to_pylist(), key=lambda r: r["timestamp_ns"])
    start = rows[0]["timestamp_ns"]
    poses = [placed(row) for row in rows]
    origin = poses[0][:3, 3].copy()
    for pose in poses:
        pose[:3, 3] -= origin
    intrinsics, images = {}, {}
    for side, camera in zip((LEFT, RIGHT), cameras, strict=True):
        k = calibration[camera]
        # The published images have their distortion taken out.
        intrinsics[side] = {"fx": k["fx_px"], "fy": k["fy_px"], "cx": k["cx_px"], "cy": k["cy_px"], "skew": 0.0,
                            "image_width": k["width_px"], "image_height": k["height_px"]}
        files = sorted((args.boxes / model / name / camera).glob("*.txt"), key=lambda p: int(p.stem))
        images[side] = [((int(p.stem) - start) * 1e-9, Recording.people(p, args.score)) for p in files]
    left = mounted[cameras[0]]
    setup = {"tracking_frame": "city", "lidar_frame": "vehicle", "camera_frame": "camera", "lidar_to_reference": np.eye(4).ravel().tolist(),
             "camera_to_reference": left.ravel().tolist(), "intrinsics": intrinsics[LEFT], "near_plane": 0.3}
    return Ring(setup, [(row["timestamp_ns"] - start) * 1e-9 for row in rows], poses,
                {LEFT: left, RIGHT: mounted[cameras[1]]}, intrinsics, images)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recordings", nargs="+", help="<recording>:<camera>:<camera to its right>")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--boxes", type=Path, required=True)
    common(parser)
    args = parser.parse_args()
    by_model = [[argoverse(args, entry, model) for entry in args.recordings] for model in args.models]
    print("Each recording alone\n")
    tables(args, [recording for recordings in by_model for recording in recordings])
    print("\nAll one after the other\n")
    tables(args, [Joined(recordings[i:] + recordings[:i]) for recordings in by_model for i in range(len(recordings))])


if __name__ == "__main__":
    main()
