#!/usr/bin/env python3
r"""The same measurement as measure_kitti.py for CODa: a camera 0.66 m above the ground
on a Clearpath Husky among people on a campus.

The robot's frame is made from the labels: level with the plane through the feet of the
people within 15 m, and on it. That is what a well measured TF would say. With
--as-given it is only put on the ground there, so that the LiDAR's own tilt stays in as
an error of the camera's place.

Labels count if their middle is in the image and they are not marked as fully or
heavily occluded; tracks of those people are left out, too.

usage:
    python3 scripts/coda/fetch_coda.py --coda-root CODa --sequence 20 --first 8640 --last 8739
    python3 scripts/camera/detect_yolox.py --model yolox_l.onnx --image-dir CODa/2d_rect/cam0/20 --out det/20_8640
    python3 scripts/camera/measure_coda.py --coda-root CODa --detections-root det --out out 20:8640:8739
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from measure_kitti import errors, look_down, pitch_found, records, table, write

CODA = Path(__file__).resolve().parents[1] / "coda"
sys.path.insert(0, str(CODA))
from convert_coda import CODA_CLASSES, box_corners, truth_id  # noqa: E402

OPTIONS = ["--mode", "camera_only", "--ground-z", "0", "--initial-velocity-variance", "1",
           "--accel-spectral-density", "0.5", "--min-birth-distance-m", "0.8",
           "--coasting-penalty", "2", "--appearance-weight", "40"]
PEDESTRIAN = 2


def ground(boxes):
    """(a, b, c) of the ground z = a x + b y + c under the people, in the LiDAR's frame."""
    feet = np.array([[b["cX"], b["cY"], b["cZ"] - b["h"] / 2] for b in boxes
                     if b["classId"] == "Pedestrian" and 2 < np.hypot(b["cX"], b["cY"]) < 15])
    a, weight = np.c_[feet[:, :2], np.ones(len(feet))], np.ones(len(feet))
    for _ in range(20):  # least absolute deviations
        plane = np.linalg.lstsq(a * weight[:, None], feet[:, 2] * weight, rcond=None)[0]
        weight = np.maximum(np.abs(feet[:, 2] - a @ plane), 0.02) ** -0.5
    return plane


def base_in_lidar(plane, level):
    """Pose of the robot's frame on the ground, below the LiDAR."""
    up = np.array([-plane[0], -plane[1], 1.0]) if level else np.array([0, 0, 1.0])
    up /= np.linalg.norm(up)
    ahead = np.array([1.0, 0, 0]) - up[0] * up
    ahead /= np.linalg.norm(ahead)
    pose = np.eye(4)
    pose[:3, :3] = np.c_[ahead, np.cross(up, ahead), up]
    pose[2, 3] = plane[2]
    return pose


def label_boxes(boxes, from_lidar, k, noise):
    """2D detections as the labels would give them, cut off at the border of the image, with 2 % of the
    height as noise at every edge. A box reaches from the middle of the label's bottom to that of its
    top: its corners are nearer and farther than the person. It is as wide as the label's shorter side."""
    size, found = np.array([k["image_width"], k["image_height"]] * 2, float), []
    for box in boxes:
        hidden = (box.get("labelAttributes") or {}).get("isOccluded") in ("Heavy", "Full")
        corners = box_corners(box) + [box["cX"], box["cY"], box["cZ"]]
        seen = corners @ from_lidar[:3, :3].T + from_lidar[:3, 3]
        if box["classId"] != "Pedestrian" or hidden or seen[:, 2].min() < 0.3:
            continue
        u, v = k["fx"] * seen[:, 0] / seen[:, 2] + k["cx"], k["fy"] * seen[:, 1] / seen[:, 2] + k["cy"]
        bottom, top = v[:4].mean(), v[4:].mean()  # corners 0 to 3 are the lower ones
        half = k["fx"] * min(box["l"], box["w"]) / 2 / seen[:, 2].mean()
        whole = np.array([u.mean() - half, top, u.mean() + half, bottom])
        cut = np.clip(whole + noise.normal(0, 0.02 * (whole[3] - whole[1]), 4), 0, size)
        if np.prod(cut[2:] - cut[:2]) > 0.3 * np.prod(whole[2:] - whole[:2]) and cut[2] > cut[0] and cut[3] > cut[1] + 20:
            found.append({"detection_id": len(found), "bbox": cut.tolist(), "class": PEDESTRIAN, "score": 0.9})
    return found


def between(a, b, part):
    """The pose `part` of the way from pose `a` to pose `b`, which is close."""
    pose = (1 - part) * a + part * b
    u, _, v = np.linalg.svd(pose[:3, :3])
    pose[:3, :3] = u @ v
    return pose


def move_to_images(setup, truth, late_ns):
    """Poses and labels at the time when the images were really taken, `late_ns` after their stamps."""
    poses = [np.array(pose["transform"]).reshape(4, 4) for pose in setup["poses"]]
    for k, (pose, after) in enumerate(zip(setup["poses"], setup["poses"][1:])):
        part = late_ns / (after["timestamp_ns"] - pose["timestamp_ns"])
        pose["transform"] = between(poses[k], poses[k + 1], part).ravel().tolist()
    for scene, after in zip(truth, truth[1:]):
        there = {o["truth_id"]: o["position"] for o in after["objects"]}
        part = late_ns / (after["timestamp_ns"] - scene["timestamp_ns"])
        for o in scene["objects"]:
            later = there.get(o["truth_id"], o["position"])
            o["position"] = [(1 - part) * p + part * q for p, q in zip(o["position"], later)]


def prepare(args, sequence, first, last, out):
    subprocess.run([sys.executable, CODA / "convert_coda.py", "--coda-root", args.coda_root, "--sequence", sequence,
                    "--first", str(first), "--last", str(last), "--out", out,
                    "--camera-detections", (args.detections_root or args.out) / f"{sequence}_{first}"],
                   check=True, stdout=subprocess.DEVNULL)
    folder = args.coda_root / "3d_bbox" / "os1" / sequence
    names = [folder / f"3d_bbox_os1_{sequence}_{k}.json" for k in range(first, last + 1)]
    labels = [json.loads(name.read_text())["3dbbox"] if name.exists() else [] for name in names]
    plane = ground([box for frame in labels for box in frame])
    base = base_in_lidar(plane, not args.as_given)
    setup = json.loads((out / "setup.json").read_text())
    to_lidar = np.array(setup["camera_to_reference"]).reshape(4, 4)
    setup["lidar_to_reference"] = np.linalg.inv(base).ravel().tolist()
    setup["camera_to_reference"] = (np.linalg.inv(base) @ to_lidar).ravel().tolist()
    for pose in setup["poses"]:
        pose["transform"] = (np.array(pose["transform"]).reshape(4, 4) @ base).ravel().tolist()
    truth = records(out / "truth.jsonl")
    if args.image_late_ms:
        move_to_images(setup, truth, args.image_late_ms * 1e6)
    (out / "setup.json").write_text(json.dumps(setup))
    inputs = [r for r in records(out / "inputs.jsonl") if r["type"] == "camera_batch"]
    for image in inputs:
        image["detections"] = [d for d in image["detections"]
                               if d.get("class") == PEDESTRIAN and d["score"] >= args.score]
    k, from_lidar = setup["intrinsics"], np.linalg.inv(to_lidar)
    if args.detections_root is None:
        noise = np.random.default_rng(1)
        for image, boxes in zip(inputs, labels, strict=True):
            image["detections"] = label_boxes(boxes, from_lidar, k, noise)
    write(out / "inputs.jsonl", inputs)
    for scene, boxes in zip(truth, labels, strict=True):
        seen = {}
        for box in boxes:
            x, y, z = (from_lidar @ [box["cX"], box["cY"], box["cZ"], 1])[:3]
            hidden = (box.get("labelAttributes") or {}).get("isOccluded") in ("Heavy", "Full")
            if (box["classId"] in CODA_CLASSES and z > 0.3
                    and 0 < k["fx"] * x / z + k["cx"] < k["image_width"]
                    and 0 < k["fy"] * y / z + k["cy"] < k["image_height"]):
                seen[truth_id(box)] = hidden
        scene["objects"] = [{**o, "hidden": seen[o["truth_id"]]} for o in scene["objects"] if o["truth_id"] in seen]
    write(out / "truth.jsonl", truth)
    height = (np.linalg.inv(base) @ to_lidar)[2, 3]
    return f"camera at {height:.2f} m, ground rises {plane[0]:+.3f} ahead and {plane[1]:+.3f} to the left in the LiDAR's frame"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("windows", nargs="+", help="<sequence>:<first frame>:<last frame>")
    parser.add_argument("--coda-root", type=Path, required=True)
    parser.add_argument("--detections-root", type=Path, 
                        help="with <sequence>_<first frame>/ for each; without it, boxes are made from the labels")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary", default="target/release/robot-perception")
    parser.add_argument("--score", type=float, default=0.5)
    parser.add_argument("--image-late-ms", type=float, default=0.0,
                        help="with --detections-root: the images were taken so long after the labels; 60 fits (see docs)")
    parser.add_argument("--as-given", action="store_true", help="keep the tilt of the LiDAR as an error")
    parser.add_argument("--look-down", type=float, default=0.0, help="turn the camera of the setup down by this (rad)")
    parser.add_argument("--options", nargs=argparse.REMAINDER, default=[], help="more options for the engine")
    args = parser.parse_args()
    if args.image_late_ms and args.detections_root is None:
        parser.error("--image-late-ms needs --detections-root: boxes from labels are not late")
    found, labels = [], []
    for entry in args.windows:
        sequence, first, last = entry.split(":")
        out = args.out / f"{sequence}_{first}"
        place = prepare(args, sequence, int(first), int(last), out)
        look_down(out / "setup.json", args.look_down)
        with open(out / "inputs.jsonl") as source, open(out / "tracks.jsonl", "w") as target:
            subprocess.run([args.binary, "stream", "--setup", out / "setup.json", *OPTIONS, *args.options], stdin=source,
                           stdout=target, stderr=subprocess.DEVNULL, check=True)
        print(f"{entry}: {place}\n  looks further down than the setup by {pitch_found(out / 'tracks.jsonl')}")
        one, all_labels = errors(out)
        found += one
        labels += all_labels
    print(table(found, labels))


if __name__ == "__main__":
    main()
