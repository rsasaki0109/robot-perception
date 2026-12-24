#!/usr/bin/env python3
"""Track simulated or real detections with the ROS 2 node's settings and score them.

    python3 scripts/argoverse2/measure_tracking.py score <simulated> --half test
    python3 scripts/argoverse2/measure_tracking.py score <simulated> --half test --position-std 1=0.15,3=0.15
    python3 scripts/argoverse2/measure_tracking.py health <simulated> --half test --position-std all=0.1

`score`   MOTA and id switches per class of the confirmed tracks within 50 m,
          matched within 2 m (1 m for people and two-wheelers). Tracks marked as
          the duplicate of another are left out, as the node does.
`health`  recordings joined to runs of 5 minutes: how long the fault
          position_std_too_small is raised, for which classes, and what it suggests.

The recordings are halved alternately in name order: `tune` to choose settings,
`test` to report them. --position-std changes the declared position error of the
classes named (engine class ids), otherwise the node's defaults are used;
--replay-args adds or overrides engine options. Needs scipy and a release build.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "nuscenes"))
sys.path.insert(0, str(REPO / "ros2" / "robot_perception_ros"))
from nuscenes_tracking import CLASSES  # noqa: E402
from robot_perception_ros.convert import CLASS_MOTION, CLASS_POSITION_STD  # noqa: E402

NAMES = {number: name for name, number in CLASSES.items()}
VEHICLES = [CLASSES[name] for name in ("car", "truck", "bus", "trailer")]
SPEEDS = (0, 1, 5, 10, 15)  # m/s
SCORED_WITHIN_M = 50.0
RUN_RECORDINGS = 20
PEDESTRIAN = CLASSES["pedestrian"]
FAULT = "position_std_too_small"
# engine_args, max_speed_mps and default_position_std of tracker_node.py.
NODE_ARGS = {"--initial-velocity-variance": "1", "--accel-spectral-density": "0.5", "--max-association-distance-m": "1.0",
             "--recent-track-window-ns": "0", "--min-birth-distance-m": "0.8", "--max-speed-mps": "4.0"}
DEFAULT_POSITION_STD = 0.15


def engine_args(vehicle_settings: bool, extra: str) -> list[str]:
    args = dict(NODE_ARGS)
    if vehicle_settings:
        args.update({"--" + name.replace("_", "-"): ",".join(values) for name, values in CLASS_MOTION.items()})
    words = extra.split()
    args.update(zip(words[::2], words[1::2]))
    return [word for item in args.items() for word in item]


def position_stds(text: str) -> dict[int, float]:
    """`class=metres,...` over the node's defaults; `all` stands for every class."""
    stds = dict.fromkeys(NAMES, DEFAULT_POSITION_STD)
    stds.update((int(c), float(v)) for c, v in (item.split("=") for item in CLASS_POSITION_STD) if int(c) in NAMES)
    for item in filter(None, text.split(",")):
        key, value = item.split("=")
        stds.update(dict.fromkeys(NAMES, float(value)) if key == "all" else {int(key): float(value)})
    return stds


def replay(recordings: list[Path], stds: dict[int, float], args: list[str], binary: Path) -> list[dict]:
    """The engine's LiDAR frames for the recordings, joined 1 s apart."""
    with tempfile.TemporaryDirectory() as work:
        inputs, output = Path(work) / "inputs.jsonl", Path(work) / "output.jsonl"
        end, sequence = None, 0
        with inputs.open("w") as f:
            for recording in recordings:
                shift = None
                for line in (recording / "inputs.jsonl").open():
                    scan = json.loads(line)
                    if shift is None:
                        shift = 0 if end is None else end + 1_000_000_000 - scan["event_time_ns"]
                    end = scan["event_time_ns"] + shift
                    scan.update(event_time_ns=end, arrival_time_ns=end, sequence=sequence)
                    sequence += 1
                    for d in scan["detections"]:
                        v = stds[d["class"]] ** 2
                        d["covariance"] = [v, 0, 0, 0, v, 0, 0, 0, v]
                    f.write(json.dumps(scan) + "\n")
        subprocess.run([binary, "replay", "--setup", recordings[0] / "setup.json", "--inputs", inputs, "--mode",
                        "lidar_only", "--output", output, "--diagnostics", "/dev/null", *args],
                       check=True, stdout=subprocess.DEVNULL)
        frames = (json.loads(line) for line in output.open())
        return [frame for frame in frames if frame["type"] == "lidar_frame"]


def objects_shown(objects, tracks, last: dict) -> np.ndarray:
    """Labelled objects; those with a track of their kind (person or not)
    nearby, whatever its class; those with tracks of two or more classes; and id
    changes of the most confident track. `last`: the id at the previous scan."""
    counts = np.zeros(4)
    for number, label, x, y, *_ in objects:
        if label == 0:
            continue
        person, limit = label == PEDESTRIAN, 2.0 if label in VEHICLES else 1.0
        near = [t for t in tracks if (t["class_label"] == PEDESTRIAN) == person
                and np.hypot(t["position"][0] - x, t["position"][1] - y) < limit]
        counts[0] += 1
        if near:
            best = max(near, key=lambda t: t.get("confidence") or 0.0)["track_id"]
            counts[1:] += 1, len({t["class_label"] for t in near}) > 1, last.get(number, best) != best
            last[number] = best
    return counts


def score(recording: Path, stds, args, binary, all_tracks: bool = False) -> dict:
    """Per class: labels, found, false tracks, id switches, squared velocity
    error; the same for vehicles by speed; and `objects_shown`."""
    from scipy.optimize import linear_sum_assignment

    truth = json.loads((recording / "labels.json").read_text())
    tracks = {frame["timestamp_ns"]: [t for t in frame["tracks"] if t["lifecycle"] == "confirmed"
                                      and (all_tracks or t.get("duplicate_of") is None)]
              for frame in replay([recording], stds, args, binary)}
    total, last, last_shown = defaultdict(lambda: np.zeros(5)), {}, {}
    total["objects"] = np.zeros(4)
    for time, ego, objects in zip(truth["times_ns"], truth["ego"], truth["objects"]):
        ignored = np.array([o[2:4] for o in objects if o[1] == 0]).reshape(-1, 2)
        total["objects"] += objects_shown(objects, tracks.get(time, []), last_shown)
        for label in NAMES:
            limit = 2.0 if label in VEHICLES else 1.0
            labels = [o for o in objects if o[1] == label]
            found = [t for t in tracks.get(time, []) if t["class_label"] == label]
            matched = {}
            if labels and found:
                distance = np.linalg.norm(np.array([o[2:4] for o in labels])[:, None]
                                          - np.array([t["position"][:2] for t in found])[None], axis=2)
                same = np.array([[last.get(o[0]) == t["track_id"] for t in found] for o in labels])
                cost = np.where(distance < limit, distance - 10 * same, 1e3)
                matched = {i: j for i, j in zip(*linear_sum_assignment(cost)) if cost[i, j] < 999}
            of_class = total[label]
            of_class[0] += len(labels)
            of_class[1] += len(matched)
            for i, o in enumerate(labels):
                speed = int(np.searchsorted(SPEEDS, np.hypot(*o[4:6]), "right")) - 1
                if label in VEHICLES:
                    total["speed", speed][:2] += [1, i in matched]
                if i in matched:
                    track = found[matched[i]]
                    of_class[3] += last.get(o[0], track["track_id"]) != track["track_id"]
                    error = np.sum((np.array(track["velocity"][:2]) - o[4:6]) ** 2)
                    of_class[4] += error
                    if label in VEHICLES:
                        total["speed", speed][4] += error
                    last[o[0]] = track["track_id"]
            for j, track in enumerate(found):
                position = np.array(track["position"][:2])
                if j not in matched.values() and np.linalg.norm(position - ego) <= SCORED_WITHIN_M \
                        and not (len(ignored) and np.linalg.norm(ignored - position, axis=1).min() < limit):
                    of_class[2] += 1
    return dict(total)


def health(recordings: list[Path], stds, args, binary):
    """(seconds, share of the scans with the fault, {class: (first after,
    refused share, suggested std)})"""
    frames = replay(recordings, stds, args, binary)
    start, classes, raised = frames[0]["timestamp_ns"], {}, 0
    for frame in frames:
        raised += FAULT in frame["health"]["faults"]
        for item in frame["health"].get("understated_position_std", []):
            first = classes.get(item["class_label"], [(frame["timestamp_ns"] - start) * 1e-9])[0]
            classes[item["class_label"]] = (first, item["refused_share"], item["suggested_std_m"])
    return (frames[-1]["timestamp_ns"] - start) * 1e-9, raised / len(frames), classes


def print_score(results: list[dict]) -> None:
    total = defaultdict(lambda: np.zeros(5))
    for result in results:
        for key, value in result.items():
            total[key] = total[key] + value if key in total else value

    def line(name, t):
        mota = 1 - (t[0] - t[1] + t[2] + t[3]) / max(1, t[0])
        print(f"{name:12} {mota:6.3f} {t[3]:9.0f} {t[1] / max(1, t[0]):7.3f} {t[2] / max(1, t[0]):13.3f}"
              f" {np.sqrt(t[4] / max(1, t[1])):15.2f}")

    print(f"{'':12} {'MOTA':>6} {'switches':>9} {'found':>7} {'false/object':>13} {'velocity (m/s)':>15}")
    line("vehicles", sum(total[c] for c in VEHICLES))
    for label, name in NAMES.items():
        line(name, total[label])
    line("all", sum(total[c] for c in NAMES))
    labels, found, several, changes = total["objects"]
    print(f"objects: {found / max(1, labels):.3f} found as any class of their kind, {100 * several / max(1, found):.1f} %"
          f" of these with tracks of several classes, {changes:.0f} id changes of the most confident track")
    print("vehicles by speed, found / velocity error:", ", ".join(
        f"{speed}+ m/s {t[1] / max(1, t[0]):.2f} / {np.sqrt(t[4] / max(1, t[1])):.1f}"
        for speed, t in ((speed, total["speed", i]) for i, speed in enumerate(SPEEDS))))


def print_health(results) -> None:
    seconds = sum(r[0] for r in results)
    print(f"{len(results)} runs, {seconds / 60:.0f} min: {FAULT} raised in {sum(r[1] > 0 for r in results)} runs,"
          f" {100 * sum(r[0] * r[1] for r in results) / seconds:.1f} % of the time")
    for label, name in NAMES.items():
        of_class = [r[2][label] for r in results if label in r[2]]
        if of_class:
            first, share, std = np.median(of_class, 0)
            print(f"  {name:11} {len(of_class)} runs, first after {first:4.0f} s, {100 * share:5.2f} % refused, needs {std:.2f} m")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["score", "health"])
    parser.add_argument("simulated", type=Path, help="from simulate_detections.py or detect_lidar_cpu.py")
    parser.add_argument("--half", choices=["tune", "test", "all"], default="tune")
    parser.add_argument("--position-std", default="", metavar="CLASS=M,...")
    parser.add_argument("--replay-args", default="", help="engine options with one value each")
    parser.add_argument("--pedestrian-settings", action="store_true", help="the settings for people for every class")
    parser.add_argument("--all-tracks", action="store_true", help="score duplicates as well")
    parser.add_argument("--binary", type=Path, default=REPO / "target" / "release" / "robot-perception")
    a = parser.parse_args()
    recordings = sorted(d for d in a.simulated.iterdir() if (d / "labels.json").exists())
    recordings = {"tune": recordings[0::2], "test": recordings[1::2], "all": recordings}[a.half]
    settings = dict(stds=position_stds(a.position_std), args=engine_args(not a.pedestrian_settings, a.replay_args),
                    binary=a.binary)
    with ProcessPoolExecutor() as pool:
        if a.what == "score":
            print_score(list(pool.map(partial(score, all_tracks=a.all_tracks, **settings), recordings)))
        else:
            runs = [recordings[i:i + RUN_RECORDINGS] for i in range(0, len(recordings), RUN_RECORDINGS)]
            print_health(list(pool.map(partial(health, **settings), [r for r in runs if len(r) > RUN_RECORDINGS // 2])))


if __name__ == "__main__":
    main()
