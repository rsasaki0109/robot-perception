#!/usr/bin/env python3
r"""How right the velocity of a track from a camera alone is, and whether it helps to know where
somebody will be. For Nav2, which draws the way ahead of people from it.

Takes the same input and arguments as id_switches.py, and knows who is who in the same way.
The true velocity is the slope of a line through a person's labels within 0.5 s. Only tracks that
were detected in the image and at least 1 s before count.

usage: python3 scripts/camera/velocity.py coda --coda-root CODa --image-late-ms 60 out/20_8640
"""

import json
from collections import defaultdict

import measure_coda
import numpy as np
from id_switches import arguments, follow
from measure_kitti import RANGES, records

SECOND = 1_000_000_000
AHEAD = (0.5, 1.0, 1.5)  # s
STANDS, WALKS = 0.2, 0.6  # m/s


class Path:
    """Where somebody was, from the labels."""

    def __init__(self, places):
        self.times = np.array([t for t, _ in places], float) / SECOND
        self.places = np.array([p[:2] for _, p in places], float)

    def velocity(self, time):
        near = abs(self.times - time) < 0.55
        if near.sum() < 5 or not near[self.times < time].any() or not near[self.times > time].any():
            return None
        return np.polyfit(self.times[near] - time, self.places[near], 1)[0]

    def at(self, time):
        k = np.searchsorted(self.times, time)
        if k == 0 or k == len(self.times) or self.times[k] - self.times[k - 1] > 0.35:
            return None
        part = (time - self.times[k - 1]) / (self.times[k] - self.times[k - 1])
        return (1 - part) * self.places[k - 1] + part * self.places[k]


def samples(directory, args):
    """[(distance, true velocity, that of the track, its covariance, direction of the view, [(error if they go on, if they stay)])]"""
    labels = defaultdict(list)
    for scene in records(directory / "truth.jsonl"):
        for thing in scene["objects"]:
            labels[thing["truth_id"]].append((scene["timestamp_ns"], thing["position"]))
    paths = {name: Path(places) for name, places in labels.items() if len(places) > 5}
    setup = json.loads((directory / "setup.json").read_text())
    camera = np.array(setup["camera_to_reference"]).reshape(4, 4)
    poses = {p["timestamp_ns"]: np.array(p["transform"]).reshape(4, 4) for p in setup["poses"]}
    since, result = {}, []
    for frame, people, boxes in follow(directory, args):
        time = frame["timestamp_ns"]
        for track in boxes.values():
            since.setdefault(track, time)
        tracks = {t["track_id"]: t for t in frame["tracks"] if t["lifecycle"] == "confirmed"}
        for name, (box, distance) in people.items():
            track = tracks.get(boxes.get(box))
            path = paths.get(int(name) if args.data == "kitti" else measure_coda.truth_id({"instanceId": name, "classId": "Pedestrian"}))
            if track is None or path is None or time - since[track["track_id"]] < SECOND:
                continue
            truth = path.velocity(time / SECOND)
            if truth is None:
                continue
            place, velocity = np.array(track["position"][:2]), np.array(track["velocity"][:2])
            view = path.at(time / SECOND)
            view = (place if view is None else view) - (poses[time] @ camera)[:2, 3]
            later = [path.at(time / SECOND + s) for s in AHEAD]
            result.append((distance, truth, velocity, np.array(track["covariance"]).reshape(6, 6)[3:5, 3:5], view / np.linalg.norm(view),
                           [(np.nan, np.nan) if p is None else (np.linalg.norm(place + s * velocity - p), np.linalg.norm(place - p))
                            for s, p in zip(AHEAD, later)]))
    return result


def share(values):
    return f"{100 * np.mean(values):.0f} %" if len(values) else "-"


def middle(values):
    values = np.asarray(values)[np.isfinite(values)] if len(values) else values
    return f"{np.median(values):.2f}" if len(values) else "-"


def tables(found):
    first = ["| Distance | n | Error along: median / 90 % | Across: median / 90 % | Inside 95 % | Standing: faster than 0.2 / 0.5 m/s | Walking: speed against the truth | More than 45 degrees off |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    second = ["| Distance | Walking: " + " | ".join(f"{s} s ahead, goes on / stays" for s in AHEAD) + " | Standing: " + " | ".join(f"{s} s ahead" for s in AHEAD) + " |",
              "| --- |" + " --- |" * 2 * len(AHEAD)]
    for low, high in RANGES:
        part = [f for f in found if low <= f[0] < high]
        if not part:
            continue
        error = np.array([v - t for _, t, v, *_ in part])
        view = np.array([f[4] for f in part])
        along, across = abs((error * view).sum(1)), abs(error[:, 0] * view[:, 1] - error[:, 1] * view[:, 0])
        inside = [e @ np.linalg.solve(f[3], e) < 5.991 for e, f in zip(error, part)]
        true, speed = np.array([np.linalg.norm(f[1]) for f in part]), np.array([np.linalg.norm(f[2]) for f in part])
        dot = np.array([f[1] @ f[2] for f in part])
        stands, walks = true < STANDS, true > WALKS
        off = dot[walks] < np.cos(np.pi / 4) * true[walks] * speed[walks]
        first.append(f"| {low} to {high} m | {len(part)} | {np.median(along):.2f} / {np.quantile(along, 0.9):.2f} m/s | {np.median(across):.2f} / {np.quantile(across, 0.9):.2f} m/s "
                     f"| {share(inside)} | {share(speed[stands] > 0.2)} / {share(speed[stands] > 0.5)} of {stands.sum()} | {middle(speed[walks] / true[walks])} | {share(off)} of {walks.sum()} |")
        ahead = np.array([f[5] for f in part])
        cells = [f"{middle(ahead[who, k, 0])} / {middle(ahead[who, k, 1])} m" for who in (walks, stands) for k in range(len(AHEAD))]
        second.append(f"| {low} to {high} m | " + " | ".join(cells) + " |")
    return "\n".join(first + [""] + second)


def main():
    args = arguments(__doc__)
    print(tables([sample for directory in args.directories for sample in samples(directory, args)]))


if __name__ == "__main__":
    main()
