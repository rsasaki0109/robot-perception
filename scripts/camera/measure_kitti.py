#!/usr/bin/env python3
r"""Tracks people in KITTI tracking images from their 2D boxes alone and measures
the positions against the 3D labels.

For every sequence: `robot-perception prepare`, only the camera's boxes of people
with a score of at least --score, the world turned so that z points up, and
`robot-perception stream --mode camera_only`. Leaves <out>/<seq>/{setup.json,
inputs.jsonl,truth.jsonl,tracks.jsonl}.

A confirmed track that was detected in the image is matched to the nearest label
within 3 m, one to one. `along` is the error along the view, `across` that
across it, `inside 95 %` how often the label is inside the reported 95 % ellipse.
Labels farther than 25 m are left out.

usage:
    python3 scripts/kitti/fetch_frames.py --kitti-root kitti --sequence 0019 --first 150 --last 300 --parts image_2
    python3 scripts/camera/detect_yolox.py --model yolox_l.onnx --image-dir kitti/training/image_02/0019 --out det/camera/0019
    python3 scripts/kitti/convert_tracking.py --kitti-root kitti --out seq --oracle --detections-root det --sequences 0019
    python3 scripts/camera/measure_kitti.py --sequences-root seq --out out 0019:150:300
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

# KITTI's world is that of the first camera image: x right, y down, z ahead.
UP = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1.0]])
OPTIONS = ["--mode", "camera_only", "--ground-z", "-1.73", "--initial-velocity-variance", "1",
           "--accel-spectral-density", "0.2", "--min-birth-distance-m", "0.8",
           "--coasting-penalty", "2", "--appearance-weight", "40"]
RANGES = [(0, 5), (5, 10), (10, 15), (15, 25)]
PEDESTRIAN = 2


def records(path):
    with open(path) as lines:
        return [json.loads(line) for line in lines]


def write(path, items):
    path.write_text("".join(json.dumps(item) + "\n" for item in items))


def prepare(binary, source, out, first, last, score):
    out.mkdir(parents=True, exist_ok=True)
    setup, inputs, truth = out / "setup.json", out / "inputs.jsonl", out / "truth.jsonl"
    subprocess.run([binary, "prepare", "--calib", source / "calib.txt", "--times", source / "times.txt",
                    "--poses", source / "poses.txt", "--lidar-detections", source / "detections_lidar",
                    "--camera-detections", source / "detections_camera", "--lidar-labels", source / "labels_lidar",
                    "--out-setup", setup, "--out-inputs", inputs, "--out-truth", truth],
                   check=True, stdout=subprocess.DEVNULL)
    document = json.loads(setup.read_text())
    start, end = (document["poses"][k]["timestamp_ns"] for k in (first, last))
    for pose in document["poses"]:
        pose["transform"] = (UP @ np.array(pose["transform"]).reshape(4, 4)).ravel().tolist()
    setup.write_text(json.dumps(document))
    images = [r for r in records(inputs) if r["type"] == "camera_batch" and start <= r["event_time_ns"] <= end]
    for image in images:
        image["detections"] = [d for d in image["detections"] if d.get("class") == PEDESTRIAN and d["score"] >= score]
    write(inputs, images)
    labels = [r for r in records(truth) if r["type"] == "truth3d" and start <= r["timestamp_ns"] <= end]
    for scene in labels:
        for thing in scene["objects"]:
            thing["position"] = (UP[:3, :3] @ thing["position"]).tolist()
    write(truth, labels)


def look_down(setup, angle):
    """Turns the camera of the setup down by `angle` (rad), as if it had been measured so."""
    document = json.loads(setup.read_text())
    c, s = np.cos(angle), np.sin(angle)
    camera = np.array(document["camera_to_reference"]).reshape(4, 4)
    camera[:3, :3] = camera[:3, :3] @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    document["camera_to_reference"] = camera.ravel().tolist()
    setup.write_text(json.dumps(document))


def pitch_found(tracks):
    """The last `camera_pitch` of the engine as text, and whether it is a fault."""
    health = [frame["health"] for frame in records(tracks) if frame["type"] == "lidar_frame"]
    found = [h["camera_pitch"] for h in health if "camera_pitch" in h]
    if not found:
        return "not known"
    last = found[-1]
    fault = "camera_pitch" in health[-1]["faults"]
    return (f"{last['error_rad']:+.4f} +- {last['std_rad']:.4f} rad from {last['people']} people"
            f"{', reported as a fault' if fault else ''}")


def stream(binary, setup, inputs, out, options=()):
    with open(inputs) as source, open(out, "w") as target:
        subprocess.run([binary, "stream", "--setup", setup, *OPTIONS, *options], stdin=source, stdout=target,
                       stderr=subprocess.DEVNULL, check=True)


def errors(directory):
    """(distance, along, across, inside the ellipse) of every match, and the
    distances of all labels. Labels marked as `hidden` count in neither, but a track
    may belong to one of them."""
    setup = json.loads((directory / "setup.json").read_text())
    camera = np.array(setup["camera_to_reference"]).reshape(4, 4)
    poses = {p["timestamp_ns"]: np.array(p["transform"]).reshape(4, 4) for p in setup["poses"]}
    labels = {r["timestamp_ns"]: r["objects"] for r in records(directory / "truth.jsonl")}
    found, all_labels = [], []
    for frame in records(directory / "tracks.jsonl"):
        if frame["type"] != "lidar_frame":
            continue
        time = frame["timestamp_ns"]
        eye = (poses[time] @ camera)[:2, 3]
        there = [o for o in labels.get(time, []) if o["class"] == PEDESTRIAN]
        people, hidden = [np.array(o["position"][:2]) for o in there], [o.get("hidden", False) for o in there]
        all_labels += [np.linalg.norm(p - eye) for p, h in zip(people, hidden) if not h]
        tracks = [t for t in frame["tracks"] if t["lifecycle"] == "confirmed" and not t["prediction_only"]]
        pairs = sorted((np.linalg.norm(np.array(t["position"][:2]) - p), i, j)
                       for i, t in enumerate(tracks) for j, p in enumerate(people))
        used, matched = set(), set()
        for distance, i, j in pairs:
            if distance > 3 or i in used or j in matched:
                continue
            used.add(i)
            matched.add(j)
            if hidden[j]:
                continue
            view = people[j] - eye
            reach = np.linalg.norm(view)
            view = view / reach
            error = np.array(tracks[i]["position"][:2]) - people[j]
            covariance = np.array(tracks[i]["covariance"]).reshape(6, 6)[:2, :2]
            found.append((reach, error @ view, error @ [-view[1], view[0]],
                          error @ np.linalg.solve(covariance, error) < 5.991))
    return found, all_labels


def table(found, labels):
    """The errors by distance, as Markdown."""
    found, labels = np.array(found, float), np.array(labels)
    lines = ["| Distance | Along: median / 90 % | Mean, + is too far | Across: median | Inside 95 % | Labels found |",
             "| --- | --- | --- | --- | --- | --- |"]
    for low, high in RANGES:
        part = found[(found[:, 0] >= low) & (found[:, 0] < high)]
        total = int(((labels >= low) & (labels < high)).sum())
        if len(part):
            along = np.abs(part[:, 1])
            lines.append(f"| {low} to {high} m | {np.median(along):.2f} / {np.percentile(along, 90):.2f} m "
                         f"| {part[:, 1].mean():+.2f} m | {np.median(np.abs(part[:, 2])):.2f} m "
                         f"| {100 * part[:, 3].mean():.0f} % | {len(part)} of {total} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sequences", nargs="+", help="<sequence>:<first frame>:<last frame>")
    parser.add_argument("--sequences-root", type=Path, required=True, help="output of convert_tracking.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary", default="target/release/robot-perception")
    parser.add_argument("--score", type=float, default=0.5)
    parser.add_argument("--look-down", type=float, nargs="+", default=[0.0],
                        help="turn the camera of the setup down by this (rad), for all or each sequence")
    args = parser.parse_args()
    turns = args.look_down * len(args.sequences) if len(args.look_down) == 1 else args.look_down
    found, labels = [], []
    for entry, turn in zip(args.sequences, turns, strict=True):
        name, first, last = entry.split(":")
        directory = args.out / name
        prepare(args.binary, args.sequences_root / name, directory, int(first), int(last), args.score)
        look_down(directory / "setup.json", turn)
        stream(args.binary, directory / "setup.json", directory / "inputs.jsonl", directory / "tracks.jsonl")
        print(f"{name}: the camera looks further down than the setup by {pitch_found(directory / 'tracks.jsonl')}")
        one, all_labels = errors(directory)
        found += one
        labels += all_labels
    print(table(found, labels))


if __name__ == "__main__":
    main()
