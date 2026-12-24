#!/usr/bin/env python3
"""Simulated detections at 10 Hz: Argoverse 2 labels with a real detector's errors.

    python3 scripts/argoverse2/simulate_detections.py <labels> <out> --errors rough

Every labelled object is found, scored and displaced as detector_model.json says
for its class and distance, and false boxes are added. The model was measured
every 0.5 s, so it does not tell how errors change within that time. Two
versions agree with it (docs/evaluation.md compares them with a real detector):

  rough   a constant part, and noise that is new at every scan
  smooth  errors that drift

Writes for each recording setup.json and inputs.jsonl (for `robot-perception
replay`) and labels.json (for measure_tracking.py). The same command gives the
same detections. Needs pyarrow.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nuscenes"))
from nuscenes_tracking import CLASSES, LIDAR_SENSOR, SCHEMA_VERSION, SETUP  # noqa: E402

CATEGORIES = {
    "REGULAR_VEHICLE": "car", "PEDESTRIAN": "pedestrian", "BICYCLE": "bicycle", "MOTORCYCLE": "motorcycle",
    "LARGE_VEHICLE": "truck", "BOX_TRUCK": "truck", "TRUCK": "truck", "TRUCK_CAB": "truck",
    "BUS": "bus", "SCHOOL_BUS": "bus", "ARTICULATED_BUS": "bus", "VEHICULAR_TRAILER": "trailer",
}
SCAN_S = 0.1
MODEL_S = 0.5  # time between two samples of the model
MIN_SCORE = 0.2
DETECTED_WITHIN_M = 60.0
SCORED_WITHIN_M = 50.0


def rotation(w, x, y, z) -> np.ndarray:
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def error_series(rng, scans: int, similarity: float, errors: str) -> np.ndarray:
    """Standard normal numbers, one per scan, whose correlation after 0.5 s is
    `similarity`."""
    fresh = rng.standard_normal(scans)
    # rough: the part that stays changes within 5 s
    keep = similarity ** (SCAN_S / MODEL_S) if errors == "smooth" else np.exp(-SCAN_S / 5)
    series = fresh.copy()
    for i in range(1, scans):
        series[i] = keep * series[i - 1] + np.sqrt(1 - keep * keep) * fresh[i]
    if errors == "smooth":
        return series
    constant = min(1.0, similarity / np.exp(-MODEL_S / 5))
    return np.sqrt(constant) * series + np.sqrt(1 - constant) * rng.standard_normal(scans)


def false_boxes(rng, model: dict, ego: list[np.ndarray], errors: str):
    """Per scan [(position, score)]: boxes that stand in the world for a while
    and, with `rough`, others that show up once."""
    def new():
        r = rng.choice(len(model["range_share"]), p=np.array(model["range_share"]) / sum(model["range_share"]))
        distance, angle = rng.choice(model["distance_quantiles_m"][r]), rng.uniform(0, 2 * np.pi)
        offset = np.array([distance * np.cos(angle), distance * np.sin(angle), 0.0])
        return ego[i] + offset, float(rng.choice(model["score_quantiles"][r]))

    rate, again = model["per_scan"], model["again_after_0.5_s"]
    shown = 1.0 if errors == "smooth" else 0.5  # chance of a standing box to show at a scan
    if errors == "smooth":
        standing_rate, stay = rate, max(0.02, again) ** (SCAN_S / MODEL_S)
    else:
        stay = np.exp(-SCAN_S / 2)
        standing_rate = rate * again / (np.exp(-MODEL_S / 2) * shown)
    standing, out = [], []
    for i in range(len(ego)):
        standing = [box for box in standing if rng.random() < stay]
        standing += [new() for _ in range(rng.poisson(standing_rate * (1 - stay if i else 1)))]
        boxes = [box for box in standing if rng.random() < shown]
        boxes += [new() for _ in range(rng.poisson(max(0.0, rate - standing_rate * shown)))]
        out.append([(position + np.append(rng.normal(0, 0.1, 2), 0), score) for position, score in boxes])
    return out


def scan_labels(times, objects) -> list:
    """Per scan [object, class (0: not scored), x, y, vx, vy] of each label."""
    labels = [[] for _ in times]
    for number, (category, seen) in enumerate(objects):
        name = CATEGORIES.get(category)
        for i, (position, distance, _, points) in seen.items():
            near = [j for j in (i - 3, i + 3) if j in seen] or [i]
            first, last = min(near[0], i), max(near[-1], i)
            velocity = np.zeros(3)
            if first != last:
                velocity = (seen[last][0] - seen[first][0]) / ((times[last] - times[first]) * 1e-9)
            scored = name is not None and distance <= SCORED_WITHIN_M and points > 0
            labels[i].append([number, CLASSES[name] if scored else 0,
                              *position[:2].round(3).tolist(), *velocity[:2].round(3).tolist()])
    return labels


def simulate(times, ego, objects, model: dict, errors: str, rng):
    """(detections, labels) per scan. `objects`: [(category, {scan: (position,
    distance to the ego vehicle, yaw, LiDAR points)})]."""
    detections, labels = [[] for _ in times], scan_labels(times, objects)
    ranges = model["ranges_m"]
    for category, seen in objects:
        name = CATEGORIES.get(category)
        if name is None:
            continue
        of_class = model["classes"][name]
        score_series, along, across = (error_series(rng, len(times), of_class["similarity_after_0.5_s"][k], errors)
                                       for k in ("score", "along", "across"))
        for i, (position, distance, yaw, points) in seen.items():
            if distance > DETECTED_WITHIN_M or points == 0:
                continue
            r = min(int(np.searchsorted(ranges, distance, "right")) - 1, len(ranges) - 2)
            scores = of_class["score_quantiles"][r]
            score = scores[min(len(scores) - 1, int(normal_cdf(score_series[i]) * len(scores)))]
            if score < MIN_SCORE:
                continue
            u, v = np.clip([along[i], across[i]], -3, 3) * of_class["error_std_m"][r]
            c, s = np.cos(yaw), np.sin(yaw)
            detections[i].append((CLASSES[name], position + [c * u - s * v, s * u + c * v, 0.0], score))
    for name, of_class in model["classes"].items():
        for i, boxes in enumerate(false_boxes(rng, of_class["false_boxes"], ego, errors)):
            detections[i] += [(CLASSES[name], position, score) for position, score in boxes]
    return detections, labels


def normal_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2))


def load(recording: Path):
    """(scan times in ns, ego positions, objects) of a recording."""
    import pyarrow.feather as feather

    boxes = feather.read_table(recording / "annotations.feather").to_pydict()
    poses = feather.read_table(recording / "city_SE3_egovehicle.feather").to_pydict()
    row = {t: i for i, t in enumerate(poses["timestamp_ns"])}
    times = sorted(set(boxes["timestamp_ns"]))
    scan = {t: i for i, t in enumerate(times)}
    turn = [rotation(*(poses[k][row[t]] for k in ("qw", "qx", "qy", "qz"))) for t in times]
    ego = [np.array([poses[k][row[t]] for k in ("tx_m", "ty_m", "tz_m")]) for t in times]
    objects = {}
    for k, t in enumerate(boxes["timestamp_ns"]):
        i = scan[t]
        position = np.array([boxes[key][k] for key in ("tx_m", "ty_m", "tz_m")])
        ahead = turn[i] @ rotation(*(boxes[key][k] for key in ("qw", "qx", "qy", "qz")))[:, 0]
        objects.setdefault((boxes["track_uuid"][k], boxes["category"][k]), {})[i] = (
            turn[i] @ position + ego[i], np.hypot(*position[:2]), np.arctan2(ahead[1], ahead[0]),
            boxes["num_interior_pts"][k])
    return times, ego, [(category, seen) for (_, category), seen in sorted(objects.items(), key=lambda o: o[0])]


def write_recording(out: Path, times, ego, detections, labels) -> None:
    """`detections`: per scan [(class, position, score)], or with more fields of
    the engine's input as a fourth item."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "setup.json").write_text(json.dumps(SETUP))
    with (out / "inputs.jsonl").open("w") as f:
        for i, t in enumerate(times):
            f.write(json.dumps({
                "type": "lidar_batch", "schema_version": SCHEMA_VERSION, "sensor_id": LIDAR_SENSOR, "sequence": i,
                "event_time_ns": t, "arrival_time_ns": t, "frame_id": SETUP["lidar_frame"],
                "detections": [{"position": [round(float(x), 3) for x in position], "class": label, "score": score,
                                "covariance": [0.01, 0, 0, 0, 0.01, 0, 0, 0, 0.01], **(more[0] if more else {})}
                               for label, position, score, *more in detections[i]]}) + "\n")
    (out / "labels.json").write_text(json.dumps(
        {"times_ns": times, "ego": [e[:2].round(3).tolist() for e in ego], "objects": labels}))


def convert(job) -> int:
    recording, out, errors, seed = job
    model = json.loads(Path(__file__).with_name("detector_model.json").read_text())
    times, ego, objects = load(recording)
    rng = np.random.default_rng([seed, zlib.crc32(recording.name.encode())])
    detections, labels = simulate(times, ego, objects, model, errors, rng)
    write_recording(out / recording.name, times, ego, detections, labels)
    return sum(map(len, detections))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("labels", type=Path, help="from fetch_labels.py")
    parser.add_argument("out", type=Path)
    parser.add_argument("--errors", choices=["rough", "smooth"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    a = parser.parse_args()
    jobs = [(d, a.out, a.errors, a.seed) for d in sorted(a.labels.iterdir()) if (d / "annotations.feather").exists()]
    with ProcessPoolExecutor() as pool:
        counts = list(pool.map(convert, jobs))
    print(f"{len(counts)} recordings, {sum(counts)} detections in {a.out}")


if __name__ == "__main__":
    main()
