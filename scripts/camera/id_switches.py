#!/usr/bin/env python3
r"""How often people change their id with a camera alone, on what measure_kitti.py or
measure_coda.py prepared, with and without the colors of what they wear.

A person is matched to a box in the image, and the box to the track that took it.
Matching by position on the ground would mix up people who stand behind each other,
as the distance is much less certain than the direction. Where a second person or
box fits nearly as well (within 0.15 of the overlap), nobody can tell who the box
belongs to: that image is left out for this person.

usage:
    python3 scripts/camera/id_switches.py kitti --labels training/label_02 --images training/image_02 out/0019 out/0016
    python3 scripts/camera/id_switches.py coda --coda-root CODa --image-late-ms 60 out/20_8640
Without --images (kitti) or with --no-colors, tracks are told apart by their place only.
Requires numpy, scipy and, for the colors, Pillow.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import measure_coda
import measure_kitti
import numpy as np
from measure_kitti import records
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ros2" / "robot_perception_ros"))
from robot_perception_ros import colors  # noqa: E402

MIN_IOU, CLEAR_BY = 0.4, 0.15
MAX_DISTANCE = 15.0  # m, of the people who count
HALF_HEIGHT = 0.85  # m, of a position above the ground


def overlaps(a, b):
    """Intersection over union of every box in `a` with every one in `b`."""
    a, b = np.reshape(a, (-1, 1, 4)), np.reshape(b, (1, -1, 4))
    sides = np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])
    both = np.prod(np.clip(sides, 0, None), -1)
    return both / (np.prod(a[..., 2:] - a[..., :2], -1) + np.prod(b[..., 2:] - b[..., :2], -1) - both)


def clear_matches(people, boxes):
    """{person: index of the box} where no other person and no other box fits nearly as well."""
    if not people or not boxes:
        return {}
    names, fit = list(people), overlaps(list(people.values()), boxes)
    found = {}
    for i, j in zip(*linear_sum_assignment(-np.where(fit >= MIN_IOU, fit, -1))):
        others = np.concatenate([np.delete(fit[i], j), np.delete(fit[:, j], i), [0.0]])
        if fit[i, j] >= MIN_IOU and others.max() <= fit[i, j] - CLEAR_BY:
            found[names[i]] = j
    return found


def boxes_of(observations, boxes, camera, k):
    """Index of the box that each observation was made from. The engine leaves out boxes that tell no
    position and keeps the order of the others, so this is the cheapest assignment in order."""
    if not observations:
        return []
    places = np.c_[np.array(observations) - [0, 0, HALF_HEIGHT], np.ones(len(observations))]
    x, _, z, _ = np.linalg.inv(camera) @ places.T
    column = k["fx"] * x / z + k["cx"]
    middle = np.array([(b[0] + b[2]) / 2 for b in boxes])
    cost = np.minimum(abs(column[:, None] - middle), 1e3)
    n, m = cost.shape
    total = np.full((n + 1, m + 1), np.inf)
    total[0] = 0
    for i in range(1, n + 1):
        for j in range(i, m + 1):
            total[i, j] = min(total[i, j - 1], total[i - 1, j - 1] + cost[i - 1, j - 1])
    result, j = [0] * n, m
    for i in range(n, 0, -1):
        while total[i, j] == total[i, j - 1]:
            j -= 1
        j -= 1
        result[i - 1] = j
    return result


def switches(images):
    """(changes of the id, matches) of [({person: index of the box}, {index of the box: track})]."""
    last, changed, count = {}, 0, 0
    for people, tracks in images:
        for person, box in people.items():
            if box not in tracks:
                continue
            changed += last.get(person, tracks[box]) != tracks[box]
            count += 1
            last[person] = tracks[box]
    return changed, count


def kitti_people(directory, batches, labels):
    """({person: (box, distance)}) of every image."""
    by_frame = defaultdict(dict)
    for line in (labels / f"{directory.name}.txt").read_text().splitlines():
        word = line.split()
        if word[2] == "Pedestrian":
            box = [float(v) for v in word[6:10]]
            by_frame[int(word[0])][word[1]] = box, float(np.hypot(float(word[13]), float(word[15])))
    return [by_frame[batch["sequence"]] for batch in batches]


def coda_people(directory, batches, root, setup, late):
    """The same; `late` (of a frame's 0.1 s) after the labels, between those of two frames."""
    sequence = directory.name.split("_")[0]
    camera, lidar = (np.array(setup[name]).reshape(4, 4) for name in ("camera_to_reference", "lidar_to_reference"))

    class Exact:
        @staticmethod
        def normal(_mean, _std, count):
            return np.zeros(count)

    def frame(number):
        path = root / "3d_bbox" / "os1" / sequence / f"3d_bbox_os1_{sequence}_{number}.json"
        people = {}
        for box in json.loads(path.read_text())["3dbbox"] if path.exists() else []:
            # Also who is hidden: somebody else's box may be theirs.
            found = measure_coda.label_boxes([{**box, "labelAttributes": {}}], np.linalg.inv(camera) @ lidar,
                                             setup["intrinsics"], Exact)
            if found:
                people[box["instanceId"]] = np.array(found[0]["bbox"]), float(np.hypot(box["cX"], box["cY"]))
        return people

    result = []
    for batch in batches:
        now, then = frame(batch["sequence"]), frame(batch["sequence"] + 1) if late else {}
        result.append({name: ((1 - late) * box + late * then[name][0] if name in then else box, distance)
                       for name, (box, distance) in now.items()})
    return result


def add_colors(batches, image_of):
    from PIL import Image

    for batch in batches:
        pixels = np.asarray(Image.open(image_of(batch["sequence"])).convert("RGB"))
        rows = colors.describe(pixels, [d["bbox"] for d in batch["detections"]])
        for detection, row in zip(batch["detections"], rows):
            detection["appearance"] = row.tolist()


def follow(directory, args):
    """[(the engine's frame, {person: (index of the box, distance)}, {index of the box: track id})] of every image,
    with the people whose box is clear."""
    setup = json.loads((directory / "setup.json").read_text())
    batches = records(directory / "inputs.jsonl")
    if args.data == "kitti":
        options, people = measure_kitti.OPTIONS, kitti_people(directory, batches, args.labels)
        folder, pattern = args.images / directory.name if args.images else None, "{:06d}.png"
    else:
        options = measure_coda.OPTIONS
        people = coda_people(directory, batches, args.coda_root, setup, args.image_late_ms / 100)
        sequence = directory.name.split("_")[0]
        folder = args.coda_root / "2d_rect" / "cam0" / sequence
        pattern = f"2d_rect_cam0_{sequence}_{{}}.png"
    if folder is not None and not args.no_colors:
        add_colors(batches, lambda frame: folder / pattern.format(frame))
    with tempfile.TemporaryDirectory() as work:
        inputs, output = Path(work) / "inputs.jsonl", Path(work) / "tracks.jsonl"
        measure_kitti.write(inputs, batches)
        with open(inputs) as source, open(output, "w") as target:
            subprocess.run([args.binary, "stream", "--setup", directory / "setup.json", *options, *args.options],
                           stdin=source, stdout=target, stderr=subprocess.DEVNULL, check=True)
        frames = {f["timestamp_ns"]: f for f in records(output) if f["type"] == "lidar_frame"}
    camera = np.array(setup["camera_to_reference"]).reshape(4, 4)
    poses = {p["timestamp_ns"]: np.array(p["transform"]).reshape(4, 4) for p in setup["poses"]}
    images = []
    for batch, there in zip(batches, people, strict=True):
        time, boxes = batch["event_time_ns"], [d["bbox"] for d in batch["detections"]]
        if time not in frames:
            continue
        origin = boxes_of(frames[time]["observations"], boxes, poses[time] @ camera, setup["intrinsics"])
        tracks = {origin[a["observation_index"]]: a["track_id"] for a in frames[time]["associations"]
                  if a.get("track_id") is not None}
        found = clear_matches({name: box for name, (box, _) in there.items()}, boxes)
        images.append((frames[time], {name: (box, there[name][1]) for name, box in found.items()}, tracks))
    return images


def count(directory, args):
    return switches([({name: box for name, (box, distance) in people.items() if distance <= MAX_DISTANCE}, tracks)
                     for _, people, tracks in follow(directory, args)])


def arguments(doc):
    parser = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", choices=("kitti", "coda"))
    parser.add_argument("directories", nargs="+", type=Path, help="with setup.json and inputs.jsonl")
    parser.add_argument("--labels", type=Path, help="kitti: label_02")
    parser.add_argument("--images", type=Path, help="kitti: image_02")
    parser.add_argument("--coda-root", type=Path)
    parser.add_argument("--image-late-ms", type=float, default=0.0, help="coda: as given to measure_coda.py")
    parser.add_argument("--no-colors", action="store_true")
    parser.add_argument("--binary", default="target/release/robot-perception")
    parser.add_argument("--options", nargs=argparse.REMAINDER, default=[], help="more options for the engine")
    args = parser.parse_args()
    if (args.labels if args.data == "kitti" else args.coda_root) is None:
        parser.error("kitti needs --labels, coda needs --coda-root")
    return args


def main():
    args = arguments(__doc__)
    total = np.zeros(2, int)
    for directory in args.directories:
        result = count(directory, args)
        total += result
        print(f"{directory.name}: {result[0]} changes of the id in {result[1]} clear matches")
    print(f"together: {total[0]} in {total[1]}")


if __name__ == "__main__":
    main()
