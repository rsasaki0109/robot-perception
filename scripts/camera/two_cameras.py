#!/usr/bin/env python3
r"""Measures on KITTI's left and right images how well `camera_yaw` and
`camera_time_offset` find a camera that is turned, or whose time stamps are off.

The boxes of people come from a detector on real images of both cameras; the
right camera's setup or time stamps are made wrong on purpose. KITTI's car hardly
turns where many people are, and an offset shows only while the robot turns. So
for the offset both cameras are panned in calculation: every box is moved
exactly as a rotation about the centre of its camera moves it. People cut off by
the border of the image are left out there.

A run counts as "found" if the fault was raised at any time.

usage (after measure_kitti.py, whose --out has the setup of the sequences):
    for s in "0013 0 150" "0016 0 150" "0019 150 300"; do set -- $s
        python3 scripts/kitti/fetch_frames.py --kitti-root kitti --sequence $1 --first $2 --last $3 --parts image_2 image_3
        for side in 2 3; do for m in s tiny; do python3 scripts/camera/detect_yolox.py --model yolox_$m.onnx \
            --image-dir kitti/training/image_0$side/$1 --out boxes/$side/$m/$1; done; done
    done
    python3 scripts/camera/two_cameras.py --kitti-root kitti --setups out --boxes boxes 0013:0:150 0016:0:150 0019:150:300
"""

import argparse
import json
import math
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from measure_kitti import OPTIONS, PEDESTRIAN

LEFT, RIGHT = 2, 3
# (amplitude in rad, period in s) of the pan that is added.
PANS = [(0.7, 5.0), (0.4, 5.0), (0.25, 3.0), (1.0, 12.0)]


def transform(rotation, translation=(0.0, 0.0, 0.0)):
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = rotation, translation
    return result


def about_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def about_y(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])


class Recording:
    """People in the images of two cameras, and where the cameras were."""

    # How much larger the virtual image is than the real one on each side (focal lengths).
    margin = (1.98, 0.566)
    ground_z = "-1.73"

    def __init__(self, setup, times, poses, cameras, intrinsics, images):
        """times and poses: of the robot in the world. cameras, intrinsics and images by side;
        images are pairs of the time and the people of `people`."""
        self.setup, self.times, self.poses = setup, np.asarray(times), poses
        self.cameras, self.intrinsics, self.seen = cameras, intrinsics, images

    @staticmethod
    def people(path, score):
        rows = [line.split() for line in path.read_text().splitlines()]
        return [([float(x) for x in row[4:8]], float(row[-1])) for row in rows if row[0] == "Pedestrian" and float(row[-1]) >= score]

    def pose(self, time):
        i = int(np.clip(np.searchsorted(self.times, time) - 1, 0, len(self.times) - 2))
        part = float(np.clip((time - self.times[i]) / (self.times[i + 1] - self.times[i]), 0, 1))
        mean = (1 - part) * self.poses[i] + part * self.poses[i + 1]
        u, _, v = np.linalg.svd(mean[:3, :3])
        return transform(u @ v, mean[:3, 3])

    def images(self, pan, turned, late):
        """The input of the engine. turned: the right camera in the setup, to the left (rad);
        late: its time stamps (s)."""
        def heading(time):
            return pan[0] * math.sin(2 * math.pi * time / pan[1]) if pan else 0.0

        def base(time):
            return self.pose(time) @ transform(about_z(heading(time)))

        records = []
        for side in (LEFT, RIGHT):
            k = self.intrinsics[side]
            focal, cx, cy = k["fx"], k["cx"], k["cy"]
            margin = [round(m * focal) if pan else 0 for m in self.margin]
            intrinsics = {**k, "cx": cx + margin[0], "cy": cy + margin[1], "image_width": k["image_width"] + 2 * margin[0],
                          "image_height": k["image_height"] + 2 * margin[1]}
            for number, (time, people) in enumerate(self.seen[side]):
                rotation = about_y(heading(time))

                def moved(u, v):
                    x, y, z = rotation @ [(u - cx) / focal, (v - cy) / focal, 1.0]
                    return focal * x / z + cx + margin[0], focal * y / z + cy + margin[1]

                detections = []
                for (x0, y0, x1, y1), score in people:
                    middle = (x0 + x1) / 2
                    if pan and (x0 < 2 or x1 > k["image_width"] - 3 or abs(math.atan((middle - cx) / focal) + heading(time)) > 1.2):
                        continue
                    detections.append({"detection_id": len(detections), "class": PEDESTRIAN, "score": score, "bbox": [
                        moved(x0, cy)[0], moved(middle, y0)[1], moved(x1, cy)[0], moved(middle, y1)[1]]})
                place = np.linalg.inv(base(time)) @ self.pose(time) @ self.cameras[side] @ transform(rotation.T)
                stamp = time
                if side == RIGHT:
                    place[:3, :3] = about_z(turned) @ place[:3, :3]
                    stamp = time + late
                nanos = round(stamp * 1e9) + 10**9
                records.append({"type": "camera_batch", "schema_version": 1, "sensor_id": side, "sequence": number,
                                "event_time_ns": nanos, "arrival_time_ns": nanos, "frame_id": self.setup["camera_frame"],
                                "detections": detections, "reference_pose": base(stamp).ravel().tolist(),
                                "camera": {"camera_to_reference": place.ravel().tolist(), "intrinsics": intrinsics}})
        return sorted(records, key=lambda r: (r["arrival_time_ns"], r["sequence"], r["sensor_id"]))


def kitti(args, entry, model):
    """<sequence>:<first frame>:<last frame> with KITTI's left and right camera."""
    name, first, last = entry.split(":")
    setup = json.loads((args.setups / name / "setup.json").read_text())
    poses = setup.pop("poses")
    times = [p["timestamp_ns"] * 1e-9 for p in poses]
    projection = {}
    for line in (args.kitti_root / "training/calib" / f"{name}.txt").read_text().splitlines():
        key, *values = line.split() or [""]
        if key in ("P2:", "P3:"):
            projection[key] = np.array(values, float).reshape(3, 4)
    apart = (projection["P2:"][0, 3] - projection["P3:"][0, 3]) / projection["P2:"][0, 0]
    left = np.array(setup["camera_to_reference"]).reshape(4, 4)
    images = {side: [(times[k], Recording.people(args.boxes / str(side) / model / name / f"{k:06d}.txt", args.score))
                     for k in range(int(first), int(last) + 1)] for side in (LEFT, RIGHT)}
    return Recording(setup, times, [np.array(p["transform"]).reshape(4, 4) for p in poses],
                     {LEFT: left, RIGHT: left @ transform(np.eye(3), (apart, 0, 0))},
                     {side: setup["intrinsics"] for side in (LEFT, RIGHT)}, images)

def health(binary, recording, *wrong):
    """The engine's health for every image."""
    with tempfile.NamedTemporaryFile("w", suffix=".json") as setup:
        json.dump(recording.setup, setup)
        setup.flush()
        lines = "".join(json.dumps(r) + "\n" for r in recording.images(*wrong))
        options = OPTIONS[:OPTIONS.index("--appearance-weight")]
        options[options.index("--ground-z") + 1] = recording.ground_z
        done = subprocess.run([binary, "stream", "--setup", setup.name, *options],
                              input=lines, capture_output=True, text=True, check=True)
    return [r["health"] for r in map(json.loads, done.stdout.splitlines()) if r["type"] == "lidar_frame"]


def row(label, runs, key, value, std, wrong):
    """One line of the table. wrong: what should be found."""
    found = sum(any(key in h["faults"] for h in run) for run in runs)
    last = [next((x for h in reversed(run) for x in h.get(key, []) if x["sensor_id"] == RIGHT), None) for run in runs]
    off = np.array([x[value] - wrong for x in last if x])
    ratio = np.array([(x[value] - wrong) / max(x[std], 1e-9) for x in last if x])
    if not len(off):
        return f"| {label} | {found} of {len(runs)} | not known | |"
    return (f"| {label} | {found} of {len(runs)} | {np.sqrt((off**2).mean()):.3f}, at worst {np.abs(off).max():.3f} "
            f"({len(off)} runs) | {np.sqrt((ratio**2).mean()):.1f} |")


def tables(args, recordings):
    with ThreadPoolExecutor(args.jobs) as pool:
        def runs(cases):
            return list(pool.map(lambda case: health(args.binary, *case), cases))

        head = "| {} | Runs with the fault | Error at the end (root mean square) | Error / reported deviation |\n| --- | --- | --- | --- |"
        print(head.format("Right camera turned by"))
        for turned in (0.0, 0.05, -0.05, 0.1, -0.2):
            found = runs([(r, None, turned, 0.0) for r in recordings])
            print(row(f"{turned:+.2f} rad", found, "camera_yaw", "error_rad", "std_rad", turned), flush=True)
        print("\n" + head.format("Its time stamps late by"))
        for late in (0.0, 0.05, -0.05, 0.1):
            found = runs([(r, pan, turned, late) for pan in PANS for turned in (0.0, 0.05) for r in recordings])
            print(row(f"{late:+.2f} s", found, "camera_time_offset", "offset_s", "std_s", late), flush=True)


def common(parser):
    parser.add_argument("--models", nargs="+", default=["s", "tiny"])
    parser.add_argument("--binary", default="target/release/robot-perception")
    parser.add_argument("--score", type=float, default=0.5)
    parser.add_argument("--jobs", type=int, default=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sequences", nargs="+", help="<sequence>:<first frame>:<last frame>")
    parser.add_argument("--kitti-root", type=Path, required=True)
    parser.add_argument("--setups", type=Path, required=True, help="output of measure_kitti.py")
    parser.add_argument("--boxes", type=Path, required=True, help="<2 or 3>/<model>/<sequence>/<frame>.txt")
    common(parser)
    args = parser.parse_args()
    tables(args, [kitti(args, entry, model) for entry in args.sequences for model in args.models])


if __name__ == "__main__":
    main()
