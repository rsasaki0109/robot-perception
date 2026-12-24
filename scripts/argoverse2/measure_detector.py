#!/usr/bin/env python3
"""Measure what a real detector does to labelled objects: detector_model.json.

Compares the MEGVII detections of the nuScenes validation split with the labels,
per class and distance: scores (0 for a missed object), position errors along and
across the heading, how similar both are at the next sample 0.5 s later, and
false boxes. Only these statistics go into the model, no single detections.

    python3 scripts/argoverse2/measure_detector.py <dataroot> <megvii_val.json> [out.json]

<dataroot> and the detections as in scripts/nuscenes/nuscenes_benchmark.sh. Needs
nuscenes-devkit and scipy. The result is in the repository; this is only needed
for another detector.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CLASSES = ("car", "truck", "bus", "trailer", "motorcycle", "bicycle", "pedestrian")
# Distance ranges from the ego vehicle (m): 0-15, 15-30, 30-60.
RANGES = (0, 15, 30, 60)
MIN_SCORE = 0.2
MATCH_M = 2.0
FALSE_BOX_RANGE_M = 50.0
SCORE_QUANTILES = 101
FALSE_QUANTILES = 21


def range_index(distance: float) -> int:
    return min(int(np.searchsorted(RANGES, distance, "right")) - 1, len(RANGES) - 2)


def load_labels(dataroot: Path):
    """[(scene, sample index, sample token)] and the labels per sample."""
    from nuscenes import NuScenes
    from nuscenes.eval.common.config import config_factory
    from nuscenes.eval.common.loaders import add_center_dist, filter_eval_boxes, load_gt
    from nuscenes.eval.tracking.data_classes import TrackingBox

    config = config_factory("tracking_nips_2019")  # also sets the classes that TrackingBox accepts
    nusc = NuScenes("v1.0-trainval", str(dataroot), verbose=False)
    labels = add_center_dist(nusc, load_gt(nusc, "val", TrackingBox))
    labels = filter_eval_boxes(nusc, labels, config.class_range)
    tokens, order = set(labels.sample_tokens), []
    for scene in nusc.scene:
        token, index = scene["first_sample_token"], 0
        while token in tokens:
            order.append((scene["name"], index, token))
            token, index = nusc.get("sample", token)["next"], index + 1
    return order, labels


def normal_score(sorted_values, value, rng):
    """The value's rank as a standard normal number; ties are spread evenly."""
    from scipy.stats import norm

    low, high = np.searchsorted(sorted_values, value, "left"), np.searchsorted(sorted_values, value, "right")
    return norm.ppf((low + rng.random() * (high - low) + 0.5e-3) / (len(sorted_values) + 1e-3))


def measure(order, labels, detections) -> dict:
    from scipy.optimize import linear_sum_assignment

    scores, errors = defaultdict(list), defaultdict(list)
    objects = defaultdict(dict)  # (scene, object) -> sample index -> (class, range, score, error)
    false_boxes = {c: [] for c in CLASSES}  # (score, distance)
    false_again = {c: [0, 0] for c in CLASSES}
    previous_false, ego = {}, np.zeros(2)
    for scene, index, token in order:
        everything = labels[token]
        centres = np.array([o.translation[:2] for o in everything]).reshape(-1, 2)
        if len(everything):
            ego = np.median(centres - np.array([o.ego_translation[:2] for o in everything]), 0)
        for name in CLASSES:
            truth = [o for o in everything if o.tracking_name == name]
            boxes = [b for b in detections[token] if b["detection_name"] == name and b["detection_score"] >= 0.05]
            box_xy = np.array([b["translation"][:2] for b in boxes]).reshape(-1, 2)
            truth_xy = np.array([o.translation[:2] for o in truth]).reshape(-1, 2)
            matched = {}
            if truth and boxes:
                distance = np.linalg.norm(truth_xy[:, None] - box_xy[None], axis=2)
                # Of the boxes on an object, the one with the best score.
                cost = np.where(distance < MATCH_M, distance - 3 * np.array([b["detection_score"] for b in boxes]), 1e3)
                matched = {i: j for i, j in zip(*linear_sum_assignment(cost)) if cost[i, j] < 999}
            for i, o in enumerate(truth):
                r = range_index(np.hypot(*o.ego_translation[:2]))
                score, error = 0.0, None
                if i in matched:
                    score = boxes[matched[i]]["detection_score"]
                    w, x, y, z = o.rotation
                    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
                    dx, dy = box_xy[matched[i]] - truth_xy[i]
                    error = (dx * np.cos(yaw) + dy * np.sin(yaw), -dx * np.sin(yaw) + dy * np.cos(yaw))
                    if score >= MIN_SCORE:
                        errors[name, r].append(error)
                scores[name, r].append(score)
                objects[scene, o.tracking_id][index] = (name, r, score, error)
            false_xy = []
            for j, box in enumerate(boxes):
                if j in matched.values() or box["detection_score"] < MIN_SCORE:
                    continue
                if len(centres) and np.linalg.norm(centres - box_xy[j], axis=1).min() < MATCH_M:
                    continue
                distance = np.hypot(*(box_xy[j] - ego))
                if distance <= FALSE_BOX_RANGE_M:
                    false_boxes[name].append((box["detection_score"], distance))
                    false_xy.append(box_xy[j])
            false_xy = np.array(false_xy).reshape(-1, 2)
            for p in previous_false.get((scene, index - 1, name), ()):
                false_again[name][1] += 1
                false_again[name][0] += len(false_xy) > 0 and np.linalg.norm(false_xy - p, axis=1).min() < 1
            previous_false[scene, index, name] = false_xy

    rng = np.random.default_rng(0)
    scores = {key: np.sort(values) for key, values in scores.items()}
    model = {}
    for name in CLASSES:
        ranks, offsets = [], []
        for samples in objects.values():
            for i, now in samples.items():
                later = samples.get(i + 1)
                if later is None or now[0] != name:
                    continue
                ranks.append([normal_score(scores[name, s[1]], s[2], rng) for s in (now, later)])
                if now[3] and later[3] and min(now[2], later[2]) >= MIN_SCORE:
                    offsets.append([*now[3], *later[3]])
        ranks, offsets = np.array(ranks), np.array(offsets)
        ranks = ranks[np.isfinite(ranks).all(1)]
        offsets = offsets[(np.abs(offsets) < 1.5).all(1)]
        similar = [np.corrcoef(ranks.T)[0, 1], *(np.corrcoef(offsets[:, k], offsets[:, k + 2])[0, 1] for k in (0, 1))]
        false = np.array(false_boxes[name])
        false_range = np.array([range_index(d) for d in false[:, 1]])
        n = len(RANGES) - 1
        model[name] = {
            "score_quantiles": [quantiles(scores[name, r], SCORE_QUANTILES, 3) for r in range(n)],
            "error_std_m": [np.std(errors[name, r], 0).round(3).tolist() for r in range(n)],
            "similarity_after_0.5_s": dict(zip(("score", "along", "across"), np.round(similar, 3).tolist())),
            "false_boxes": {
                "per_scan": round(len(false) / len(order), 3),
                "again_after_0.5_s": round(false_again[name][0] / max(1, false_again[name][1]), 3),
                "range_share": [round(float(np.mean(false_range == r)), 3) for r in range(n)],
                "score_quantiles": [quantiles(false[false_range == r, 0], FALSE_QUANTILES, 3) for r in range(n)],
                "distance_quantiles_m": [quantiles(false[false_range == r, 1], FALSE_QUANTILES, 1) for r in range(n)],
            },
        }
    return {"detector": "MEGVII on the nuScenes validation split", "ranges_m": RANGES, "classes": model}


def quantiles(values, count, digits) -> list[float]:
    return np.quantile(values, np.linspace(0, 1, count)).round(digits).tolist()


def write(model: dict, out: Path) -> None:
    """JSON with one line per list of numbers."""
    text = json.dumps(model, indent=1)
    lines, joined = text.split("\n"), []
    for line in lines:  # fold the innermost lists
        value = line.strip()
        if joined and (value.rstrip(",").replace(".", "", 1).isdigit() or value.rstrip(",") == "]" and joined[-1][-1].isdigit()):
            joined[-1] += ("" if joined[-1].endswith("[") or value.startswith("]") else " ") + value
        else:
            joined.append(line)
    out.write_text("\n".join(joined) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataroot", type=Path)
    parser.add_argument("detections", type=Path)
    parser.add_argument("out", type=Path, nargs="?", default=Path(__file__).with_name("detector_model.json"))
    a = parser.parse_args()
    order, labels = load_labels(a.dataroot)
    write(measure(order, labels, json.loads(a.detections.read_text())["results"]), a.out)


if __name__ == "__main__":
    main()
