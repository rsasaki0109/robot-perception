#!/usr/bin/env python3
"""How often there is a track, but nobody: looks for the tracks of measure_kitti.py in the
image and compares them with KITTI's labels.

A track counts as false in an image if its place is inside the image (20 pixels from the sides) and no
labelled person is there, whether walking, sitting or on a bicycle, nor a DontCare region, where KITTI
has not labelled people. People outside the image are remembered on purpose and do not count.

usage:
    python3 scripts/camera/measure_kitti.py --sequences-root seq --out out 0019:150:300
    python3 scripts/camera/false_tracks.py --labels training/label_02 out/0019
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from measure_kitti import OPTIONS, records

PEOPLE = ("Pedestrian", "Person", "Person_sitting", "Cyclist")
GROUND = float(OPTIONS[OPTIONS.index("--ground-z") + 1])
HEIGHT, FRAME_NS, EDGE = 1.73, 100_000_000, 20


def part(a, b):
    """The part of box `a` that lies in `b`."""
    width, height = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(width, 0) * max(height, 0) / max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)


def someone(box, labels):
    """Whether a label explains the box. Loose: a track may be a bit beside its person."""
    return any(part(box, other) > 0.3 if name == "DontCare" else max(part(box, other), part(other, box)) > 0.6
               or (name in PEOPLE and part(box, other) * part(other, box) > 0.11)
               for name, other in labels if name in (*PEOPLE, "DontCare"))


def read_labels(path):
    found = defaultdict(list)
    for line in path.read_text().splitlines():
        words = line.split()
        found[int(words[0])].append((words[2], [float(w) for w in words[6:10]]))
    return found


def box_of(position, to_robot, to_camera, k):
    """Where somebody at `position` is in the image, or None behind the camera; and the distance."""
    x, y = (to_robot @ [*position, 1])[:2]
    feet, head = (to_camera @ [x, y, GROUND + z, 1] for z in (0, HEIGHT))
    if feet[2] < 0.5:
        return None, 0.0
    u = k["fx"] * feet[0] / feet[2] + k["cx"]
    bottom, top = (k["fy"] * p[1] / p[2] + k["cy"] for p in (feet, head))
    half = 0.2 * (bottom - top)
    return [u - half, top, u + half, bottom], float(np.hypot(x, y))


def false_tracks(directory, labels):
    """(false boxes, all boxes, {track: [distance in every image in which it is false]}, tracks in all images)."""
    setup = json.loads((directory / "setup.json").read_text())
    k, to_camera = setup["intrinsics"], np.linalg.inv(np.array(setup["camera_to_reference"]).reshape(4, 4))
    to_robot = {p["timestamp_ns"]: np.linalg.inv(np.array(p["transform"]).reshape(4, 4)) for p in setup["poses"]}
    boxes = [(round(r["event_time_ns"] / FRAME_NS), d["bbox"]) for r in records(directory / "inputs.jsonl")
             for d in r["detections"]]
    false, count = defaultdict(list), 0
    for frame in records(directory / "tracks.jsonl"):
        if frame["type"] != "lidar_frame":
            continue
        for track in frame["tracks"]:
            if track["lifecycle"] != "confirmed":
                continue
            count += 1
            box, distance = box_of(track["position"], to_robot[frame["timestamp_ns"]], to_camera, k)
            if box and box[0] > EDGE and box[2] < k["image_width"] - EDGE \
                    and not someone(box, labels[round(frame["timestamp_ns"] / FRAME_NS)]):
                false[track["track_id"]].append(distance)
    return sum(not someone(box, labels[frame]) for frame, box in boxes), len(boxes), false, count


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directories", nargs="+", type=Path, help="<out>/<sequence> of measure_kitti.py")
    parser.add_argument("--labels", type=Path, required=True, help="KITTI's training/label_02")
    args = parser.parse_args()
    wrong = boxes = count = 0
    runs = []
    for directory in args.directories:
        one, some, false, tracks = false_tracks(directory, read_labels(args.labels / f"{directory.name}.txt"))
        wrong, boxes, count = wrong + one, boxes + some, count + tracks
        runs += false.values()
    distances = [d for run in runs for d in run]
    print(f"boxes: {wrong} of {boxes} on nobody\n"
          f"tracks, summed over the images: {len(distances)} of {count} on nobody, {sum(d < 10 for d in distances)} within 10 m; "
          f"the longest {max(map(len, runs), default=0)} images")


if __name__ == "__main__":
    main()
