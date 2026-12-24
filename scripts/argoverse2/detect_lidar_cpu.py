#!/usr/bin/env python3
"""A real detector on the point clouds of Argoverse 2, on the CPU.

    curl -L -o pointpillars.safetensors https://huggingface.co/torch-pointcloud/\
pointpillars-multihead.nuscenes.openpcdet/resolve/main/model.safetensors
    python3 scripts/argoverse2/detect_lidar_cpu.py <labels> <out> --weights pointpillars.safetensors

The detector is OpenPCDet's PointPillars with multiple heads (Apache-2.0),
trained on nuScenes (non-commercial). It has not seen Argoverse 2, whose LiDAR
is another one. The network is written out here in plain PyTorch and needs no
CUDA. Each scan is joined with the five before it, as in training.

<labels> is from fetch_labels.py. The point clouds, 150 MB per recording, are
downloaded one recording at a time and deleted after use, unless --lidar names
a directory to keep them in. A recording takes about 6 minutes on one core.

Writes what simulate_detections.py writes: setup.json, inputs.jsonl and
labels.json for each recording. Recordings already in <out> are skipped.
Needs torch and pyarrow.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_labels import BUCKET, PREFIX  # noqa: E402
from simulate_detections import CLASSES, load, rotation, scan_labels, write_recording  # noqa: E402

# Name, anchor size (length, width, height) and height of the anchor's bottom.
ANCHORS = [
    ("car", (4.63, 1.97, 1.74), -0.95), ("truck", (6.93, 2.51, 2.84), -0.6),
    ("construction_vehicle", (6.37, 2.85, 3.19), -0.225), ("bus", (10.5, 2.94, 3.47), -0.085),
    ("trailer", (12.29, 2.9, 3.87), 0.115), ("barrier", (0.5, 2.53, 0.98), -1.33),
    ("motorcycle", (2.11, 0.77, 1.47), -1.085), ("bicycle", (1.7, 0.6, 1.28), -1.18),
    ("pedestrian", (0.73, 0.67, 1.77), -0.935), ("traffic_cone", (0.41, 0.41, 1.07), -1.285),
]
HEADS = [[0], [1, 2], [3, 4], [5], [6, 7], [8, 9]]  # the classes of each head
RANGE_M, LOWEST_M, HIGHEST_M = 51.2, -5.0, 3.0
PILLAR_M, GRID, OUTPUT_GRID = 0.2, 512, 128
POINTS_PER_PILLAR = 20
BOX_VALUES = (("reg", 2), ("height", 1), ("size", 3), ("angle", 2), ("velo", 2))
NMS_IOU = 0.2

# The detector expects x to the right, y ahead and its LiDAR at the origin,
# 1.84 m above the ground. In Argoverse 2 x is ahead, and the origin 0.33 m
# above the ground below the rear axle.
LIDAR_AHEAD_M, LIDAR_ABOVE_M = 1.35, 1.51
SCANS_JOINED, JOINED_WITHIN_S = 6, 0.55
# Argoverse 2 gives higher intensities than nuScenes.
INTENSITY_SCALE = 0.25


def read_weights(path: Path) -> dict:
    import torch

    data = path.read_bytes()
    size = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8:8 + size])
    header.pop("__metadata__", None)
    types = {"F32": np.float32, "I64": np.int64}
    return {name: torch.from_numpy(np.frombuffer(
        data, types[v["dtype"]], count=int(np.prod(v["shape"])), offset=8 + size + v["data_offsets"][0],
    ).reshape(v["shape"]).copy()) for name, v in header.items()}


def group_pillars(points: np.ndarray):
    """(cells, points per cell, cell of each point, features of each point).
    `points`: x, y, z, intensity, age in s; the first ones of a cell are kept."""
    points = points[(np.abs(points[:, :2]) < RANGE_M).all(1)
                    & (points[:, 2] >= LOWEST_M) & (points[:, 2] < HIGHEST_M)]
    x, y = np.clip(((points[:, :2] + RANGE_M) / PILLAR_M).astype(int), 0, GRID - 1).T
    cell = y * GRID + x
    order = np.argsort(cell, kind="stable")
    points, cell = points[order], cell[order]
    cells, first, count = np.unique(cell, return_index=True, return_counts=True)
    kept = np.arange(len(cell)) - np.repeat(first, count) < POINTS_PER_PILLAR
    points, pillar = points[kept], np.searchsorted(cells, cell[kept])
    count = np.minimum(count, POINTS_PER_PILLAR)
    mean = np.stack([np.bincount(pillar, points[:, k], len(cells)) for k in range(3)], 1) / count[:, None]
    centre = np.stack([(cells % GRID + 0.5) * PILLAR_M - RANGE_M, (cells // GRID + 0.5) * PILLAR_M - RANGE_M,
                       np.full(len(cells), (LOWEST_M + HIGHEST_M) / 2)], 1)
    features = np.concatenate([points[:, :5], points[:, :3] - mean[pillar], points[:, :3] - centre[pillar]], 1)
    return cells, count, pillar, features.astype(np.float32)


def head_anchors(classes: list[int]) -> np.ndarray:
    """x, y, z, length, width, height, yaw; two yaws per class and output cell."""
    y, x = np.meshgrid(*[np.linspace(-RANGE_M, RANGE_M, OUTPUT_GRID)] * 2, indexing="ij")
    one = np.ones_like(x)
    return np.concatenate([
        np.stack([x, y, one * (bottom + size[2] / 2), *(one * s for s in size), one * yaw], -1).reshape(-1, 7)
        for _, size, bottom in (ANCHORS[c] for c in classes) for yaw in (0, 1.57)]).astype(np.float32)


def corners(box: np.ndarray) -> list[tuple[float, float]]:
    x, y, half_length, half_width = box[0], box[1], box[3] / 2, box[4] / 2
    c, s = np.cos(box[6]), np.sin(box[6])
    return [(x + u * half_length * c - v * half_width * s, y + u * half_length * s + v * half_width * c)
            for u, v in ((1, 1), (-1, 1), (-1, -1), (1, -1))]


def common_area(a: list, b: list) -> float:
    """Of two convex polygons, corners counter-clockwise: `a` cut along each side of `b`."""
    for (x0, y0), (x1, y1) in zip(b, b[1:] + b[:1]):
        inside = [(x1 - x0) * (y - y0) - (y1 - y0) * (x - x0) for x, y in a]
        cut = []
        for p, q, dp, dq in zip(a, a[1:] + a[:1], inside, inside[1:] + inside[:1]):
            if dp >= 0:
                cut.append(p)
            if dp * dq < 0:
                t = dp / (dp - dq)
                cut.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
        a = cut
    return sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(a, a[1:] + a[:1])) / 2


def suppress(boxes: np.ndarray) -> list[int]:
    """Indices of the boxes that overlap no better one; best box first."""
    boxes = boxes.astype(float)
    shapes, area = [corners(box) for box in boxes], boxes[:, 3] * boxes[:, 4]
    reach, dropped, kept = np.hypot(boxes[:, 3], boxes[:, 4]) / 2, np.zeros(len(boxes), bool), []
    for i in range(len(boxes)):
        if dropped[i]:
            continue
        kept.append(i)
        near = np.hypot(*(boxes[i + 1:, :2] - boxes[i, :2]).T) < reach[i] + reach[i + 1:]
        for j in np.nonzero(near & ~dropped[i + 1:])[0] + i + 1:
            common = common_area(shapes[i], shapes[j])
            dropped[j] = common / (area[i] + area[j] - common) > NMS_IOU
    return kept


class PointPillars:
    def __init__(self, weights: dict):
        self.weights = weights
        self.anchors = [head_anchors(classes) for classes in HEADS]

    def norm(self, x, name: str):
        import torch.nn.functional as F

        w = self.weights
        return F.relu(F.batch_norm(x, w[name + ".running_mean"], w[name + ".running_var"],
                                   w[name + ".weight"], w[name + ".bias"], eps=1e-3))

    def conv(self, x, name: str, up: int = 0, **options):
        import torch.nn.functional as F

        w = self.weights[name + ".conv.weight"]
        x = F.conv_transpose2d(x, w, stride=up) if up else F.conv2d(x, w, **options)
        return self.norm(x, name + ".norm")

    def image(self, points: np.ndarray):
        import torch

        cells, count, pillar, features = group_pillars(points)
        norm = "vfe.pfn_layers.0.mlp.norms.0.module"
        values = self.norm(torch.from_numpy(features) @ self.weights["vfe.pfn_layers.0.mlp.lins.0.weight"].T, norm)
        pillars = torch.zeros(len(cells), 64).index_reduce(
            0, torch.from_numpy(pillar), values, "amax", include_self=False)
        # In training, pillars were filled up with points of zeros.
        filled = torch.from_numpy(count < POINTS_PER_PILLAR)
        pillars[filled] = torch.maximum(pillars[filled], self.norm(torch.zeros(1, 64), norm))
        image = torch.zeros(64, GRID * GRID)
        image[:, torch.from_numpy(cells)] = pillars.T
        return image.view(1, 64, GRID, GRID)

    def __call__(self, points: np.ndarray, min_score: float):
        """[(class name, score, [x, y, z, length, width, height, yaw, vx, vy])]"""
        import torch
        import torch.nn.functional as F

        with torch.no_grad():
            x, scales = self.image(points), []
            for block, layers in enumerate((3, 5, 5)):
                name = f"backbone.blocks.{block}."
                x = self.conv(F.pad(x, (1, 1, 1, 1)), name + "1", stride=2)
                for i in range(layers):
                    x = self.conv(x, f"{name}{i + 2}", padding=1)
                name = f"backbone.deblocks.{block}"
                scales.append(self.conv(x, name, stride=2) if block == 0 else self.conv(x, name, up=block))
            x = self.conv(torch.cat(scales, 1), "head.shared_conv", padding=1)
            return [box for head in range(len(HEADS)) for box in self.boxes(x, head, min_score)]

    def boxes(self, x, head: int, min_score: float):
        import torch
        import torch.nn.functional as F

        def output(name):
            name = f"head.rpn_heads.{head}.{name}"
            return F.conv2d(self.conv(x, name + ".0", padding=1), self.weights[name + ".1.weight"],
                            self.weights[name + ".1.bias"], padding=1)

        def per_anchor(values, size):
            return values.view(-1, size, OUTPUT_GRID, OUTPUT_GRID).permute(0, 2, 3, 1).reshape(-1, size)

        classes = HEADS[head]
        scores = torch.sigmoid(per_anchor(output("conv_cls"), len(classes))).numpy()
        likely = np.nonzero(scores.max(1) > min_score)[0]
        # As in the published head: the values of all anchors are joined first and then divided.
        t = per_anchor(torch.cat([output("conv_box.conv_" + name) for name, _ in BOX_VALUES], 1),
                       sum(size for _, size in BOX_VALUES)).numpy()[likely]
        a, scores = self.anchors[head][likely], scores[likely]
        found = np.column_stack([
            t[:, :2] * np.hypot(a[:, 3], a[:, 4])[:, None] + a[:, :2], t[:, 2] * a[:, 5] + a[:, 2],
            np.exp(t[:, 3:6]) * a[:, 3:6], np.arctan2(t[:, 7] + np.sin(a[:, 6]), t[:, 6] + np.cos(a[:, 6])),
            t[:, 8:10]])
        for k, label in enumerate(classes):
            best = np.argsort(-scores[:, k])[:1000]
            best = best[scores[best, k] > min_score]
            for i in best[suppress(found[best])]:
                yield ANCHORS[label][0], float(scores[i, k]), found[i]


def to_detector(points: np.ndarray, turn: np.ndarray, ego: np.ndarray, now_turn: np.ndarray, now_ego: np.ndarray):
    """Points in the ego frame of their scan -> the detector's frame now."""
    p = ((points @ turn.T + ego) - now_ego) @ now_turn
    return np.column_stack([-p[:, 1], p[:, 0] - LIDAR_AHEAD_M, p[:, 2] - LIDAR_ABOVE_M])


def to_world(position: np.ndarray, turn: np.ndarray, ego: np.ndarray) -> np.ndarray:
    x, y, z = position
    return turn @ np.array([y + LIDAR_AHEAD_M, -x, z + LIDAR_ABOVE_M]) + ego


def box_record(box: np.ndarray, turn: np.ndarray) -> dict:
    """The engine's shape and velocity fields of a detection."""
    length, width, height, yaw, vx, vy = box[3:9]
    c, s = np.cos(yaw), np.sin(yaw)
    corners = np.array([[u * length * c - v * width * s, u * length * s + v * width * c, w * height]
                        for w in (-0.5, 0.5) for u, v in ((0.5, 0.5), (0.5, -0.5), (-0.5, -0.5), (-0.5, 0.5))])
    to_ego = np.array([[0.0, 1, 0], [-1, 0, 0], [0, 0, 1]])  # x is to the right for the detector
    return {"shape": {"height": round(float(height), 3), "width": round(float(width), 3),
                      "length": round(float(length), 3), "rotation_y": 0.0,  # the corners are turned
                      "corners": (corners @ (turn @ to_ego).T).round(3).reshape(-1).tolist()},
            "velocity": (turn @ to_ego @ [vx, vy, 0])[:2].round(3).tolist()}


def read_scan(path: Path) -> np.ndarray:
    """x, y, z, intensity without the points on the ego vehicle."""
    import pyarrow.feather as feather

    table = feather.read_table(path)
    p = np.stack([table[k].to_numpy().astype(np.float64) for k in ("x", "y", "z", "intensity")], 1)
    return p[(np.abs(p[:, 0] - LIDAR_AHEAD_M) > 2.6) | (np.abs(p[:, 1]) > 1.2)]


def download(url: str) -> bytes:
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as reply:
                return reply.read()
        except OSError:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def fetch_lidar(recording: str, out: Path) -> None:
    folder = f"{PREFIX}{recording}/sensors/lidar/"
    listing = download(f"{BUCKET}/?list-type=2&prefix={folder}&max-keys=1000").decode()
    names = [n for n in re.findall(rf"<Key>{folder}(\d+\.feather)</Key>", listing) if not (out / n).exists()]
    out.mkdir(parents=True, exist_ok=True)

    def fetch(name):
        partly = out / (name + ".partial")
        partly.write_bytes(download(f"{BUCKET}/{folder}{name}"))
        partly.rename(out / name)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, names))


def detect(recording: Path, lidar: Path, model: PointPillars, min_score: float):
    """Detections [(class, position, score, box)] for each scan with labels, and
    what simulate_detections.load returns."""
    import pyarrow.feather as feather

    times, ego, objects = load(recording)
    poses = feather.read_table(recording / "city_SE3_egovehicle.feather").to_pydict()
    row = {t: i for i, t in enumerate(poses["timestamp_ns"])}
    scans = sorted(int(p.stem) for p in lidar.glob("*.feather"))
    pose = {t: (rotation(*(poses[k][row[t]] for k in ("qw", "qx", "qy", "qz"))),
                np.array([poses[k][row[t]] for k in ("tx_m", "ty_m", "tz_m")])) for t in scans}
    recent, detections = {}, {}
    for i, now in enumerate(scans):
        recent[now] = read_scan(lidar / f"{now}.feather")
        recent = {t: p for t, p in recent.items()
                  if t in scans[max(0, i + 1 - SCANS_JOINED):i + 1] and (now - t) * 1e-9 <= JOINED_WITHIN_S}
        if now not in times:
            continue
        points = np.concatenate([np.column_stack([
            to_detector(recent[t][:, :3], *pose[t], *pose[now]), recent[t][:, 3] * INTENSITY_SCALE,
            np.full(len(recent[t]), (now - t) * 1e-9)]) for t in sorted(recent, reverse=True)])
        detections[now] = [(CLASSES[name], to_world(box[:3], *pose[now]), round(score, 4), box_record(box, pose[now][0]))
                           for name, score, box in model(points, min_score) if name in CLASSES]
    return [detections[t] for t in times], times, ego, objects


def convert(recording: Path, out: Path, weights: Path, lidar: Path | None, min_score: float) -> str:
    import torch

    torch.set_num_threads(1)
    out = out / recording.name
    if (out / "inputs.jsonl").exists():
        return f"{recording.name}: already there"
    start = time.time()
    with tempfile.TemporaryDirectory(prefix="av2-lidar-") as temporary:
        scans = (lidar or Path(temporary)) / recording.name
        fetch_lidar(recording.name, scans)
        detections, times, ego, objects = detect(recording, scans, PointPillars(read_weights(weights)), min_score)
    write_recording(out, times, ego, detections, scan_labels(times, objects))
    return f"{recording.name}: {sum(map(len, detections))} detections in {len(times)} scans, {time.time() - start:.0f} s"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("labels", type=Path, help="from fetch_labels.py")
    parser.add_argument("out", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--lidar", type=Path, help="keep the point clouds here")
    parser.add_argument("--recordings", type=int, metavar="N", help="N recordings, evenly over the names")
    parser.add_argument("--without", metavar="NAME", help="leave out this recording")
    parser.add_argument("--min-score", type=float, default=0.2)
    parser.add_argument("--jobs", type=int, default=1, help="recordings at a time, one core each")
    a = parser.parse_args()
    recordings = sorted(d for d in a.labels.iterdir() if (d / "annotations.feather").exists() and d.name != a.without)
    if a.recordings:
        picked = np.linspace(0, len(recordings) - 1, min(a.recordings, len(recordings))).round().astype(int)
        recordings = [recordings[i] for i in np.unique(picked)]
    job = partial(convert, out=a.out, weights=a.weights, lidar=a.lidar, min_score=a.min_score)
    with ProcessPoolExecutor(a.jobs) as pool:
        for line in pool.map(job, recordings):
            print(line, flush=True)


if __name__ == "__main__":
    main()
