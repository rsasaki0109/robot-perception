#!/usr/bin/env python3
"""Breaks a recording on purpose and measures detection and recovery.

usage: fault_injection.py --binary target/release/robot-perception <window-dir>...
           [--start 80] [--scans 20] [--faults a,b] [--jobs 4] [--json out.json]
           [-- <replay flags>]
  window-dir  setup.json, inputs.jsonl and truth.jsonl (e.g. from
              scripts/coda/convert_coda.py)

Each fault starts at scan --start and lasts --scans scans (the ones marked
"permanent" stay). The frames' `health` is compared with it:

- found: windows in which a frame was not `ok` between the start of the fault
  and 3 scans after it (permanent: within --scans + 3), beyond what the
  undisturbed run reports there; delay: scans until the first such frame;
- after: share of the frames later than that which are not `ok`;
- F1: agreement of the tracks updated in a scan with the labelled people
  (1 m, in the LiDAR's frame, so a wrong ego pose does not count as such),
  during the fault and afterwards, minus the undisturbed run;
- recovery: scans after the end of the fault until F1 stays within 0.05 of
  the undisturbed run for 3 scans;
- ids: of the people tracked before the fault and labelled 1 s after it, the
  share with the same track id, against the undisturbed run;
- wrong: of the people tracked 1 s after the fault, the share whose track id
  belonged to someone else before it.
"""

import argparse
import json
import math
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

HOUR = 3600 * 10**9


class Run:
    """An editable copy of a window: per scan its record (or None), pose and stamp."""

    def __init__(self, directory):
        self.setup = json.loads((directory / "setup.json").read_text())
        self.poses = {p["timestamp_ns"]: np.array(p["transform"]).reshape(4, 4) for p in self.setup["poses"]}
        self.scans = [r for r in map(json.loads, open(directory / "inputs.jsonl")) if r["type"] == "lidar_batch"]
        self.stamps = [r["event_time_ns"] for r in self.scans]
        self.pose = [self.poses[t] for t in self.stamps]  # None: no pose for the scan
        truth = {r["timestamp_ns"]: r["objects"] for r in map(json.loads, open(directory / "truth.jsonl"))}
        self.truth = []  # per scan {person: position in the LiDAR's frame}
        for t, pose in zip(self.stamps, self.pose):
            inverse = np.linalg.inv(pose)
            self.truth.append({o["truth_id"]: (inverse @ np.array([*o["position"], 1.0]))[:2] for o in truth.get(t, [])})
        self.rng = np.random.default_rng(0)

    def write(self, directory):
        poses = [{"timestamp_ns": t, "transform": p.reshape(-1).tolist()}
                 for t, p in sorted(((t, p) for t, p in zip(self.stamps, self.pose) if p is not None), key=lambda x: x[0])]
        (directory / "setup.json").write_text(json.dumps({**self.setup, "poses": poses}))
        with open(directory / "inputs.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in self.scans if r is not None)


def restamp(run, k, shift):
    # The arrival time stays: replay processes the records in arrival order.
    run.stamps[k] += shift
    run.scans[k]["event_time_ns"] += shift


def each_detection(change):
    def fault(run, scans):
        for k in scans:
            for d in [*run.scans[k]["detections"], *run.scans[k].get("landmarks", [])]:
                d["position"] = [float(v) for v in change(run, d["position"])]
    return fault


def drop_scans(share):
    def fault(run, scans):
        for k in scans:
            if run.rng.random() < share:
                run.scans[k] = None
    return fault


def keep_detections(keep):
    def fault(run, scans):
        for k in scans:
            for key in {"detections", "landmarks"} & run.scans[k].keys():
                run.scans[k][key] = [d for d in run.scans[k][key] if keep(run, d["position"])]
    return fault


def clutter(count):
    def fault(run, scans):
        for k in scans:
            template = next((d for r in run.scans if r for d in r["detections"]), None)
            for _ in range(count):
                x, y = run.rng.uniform(-20, 20, 2)
                run.scans[k]["detections"].append({**template, "position": [x, y, template["position"][2]], "score": 0.7})
    return fault


def frozen_detections(run, scans):
    for k in scans:
        for key in {"detections", "landmarks"} & run.scans[k].keys():
            run.scans[k][key] = json.loads(json.dumps(run.scans[scans[0] - 1].get(key, [])))


def frozen_pose(run, scans):
    for k in scans:
        run.pose[k] = run.pose[scans[0] - 1]


def pose_jump(x, yaw_deg, scans_long=None):
    """Every pose from the start on is wrong; with scans_long, only so many."""
    def fault(run, scans):
        c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        step = np.array([[c, -s, 0, x], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        end = len(run.scans) if scans_long is None else scans[0] + scans_long
        for k in range(scans[0], end):
            run.pose[k] = run.pose[k] @ step
    return fault


def noisy_pose(sigma):
    def fault(run, scans):
        for k in scans:
            step = np.eye(4)
            step[:2, 3] = run.rng.normal(0, sigma, 2)
            run.pose[k] = run.pose[k] @ step
    return fault


def missing_pose(run, scans):
    for k in scans:
        run.pose[k] = None


def clock_back(run, scans):
    for k in range(scans[0], len(run.scans)):
        restamp(run, k, -HOUR)


def clock_spike(run, scans):
    restamp(run, scans[0], 60 * 10**9)


def late_arrival(run, scans):
    # Every later record arrives in event order, so only the delay is wrong.
    for k in scans:
        run.scans[k]["arrival_time_ns"] += 10**9
    last = run.scans[scans[-1]]["arrival_time_ns"]
    for r in run.scans[scans[-1] + 1:]:
        r["arrival_time_ns"] = max(r["arrival_time_ns"], last)


def bad_covariance(run, scans):
    for k in scans:
        for d in run.scans[k]["detections"][:1]:
            d["covariance"] = [-1.0, 0, 0, 0, 1, 0, 0, 0, 1]


# name -> (function, permanent)
FAULTS = {
    "none": (lambda run, scans: None, False),
    "all scans lost": (drop_scans(1.0), False),
    "half the scans lost": (drop_scans(0.5), False),
    "no detections": (keep_detections(lambda run, p: False), False),
    "half the detections lost": (keep_detections(lambda run, p: run.rng.random() < 0.5), False),
    "one side blind": (keep_detections(lambda run, p: p[1] < 0), False),
    "noise 0.5 m": (each_detection(lambda run, p: np.array(p) + [*run.rng.normal(0, 0.5, 2), 0]), False),
    "30 false detections": (clutter(30), False),
    "frozen detections": (frozen_detections, False),
    "frozen pose": (frozen_pose, False),
    "pose jump 1 m": (pose_jump(1.0, 0), True),
    "pose jump 3 m": (pose_jump(3.0, 0), True),
    "pose jump 10 deg": (pose_jump(0, 10), True),
    "pose 3 m off then corrected": (pose_jump(3.0, 0, 20), False),
    "pose 3 m off for 1 scan": (pose_jump(3.0, 0, 1), False),
    "pose noise 0.1 m": (noisy_pose(0.1), False),
    "pose noise 0.3 m": (noisy_pose(0.3), False),
    "no pose": (missing_pose, False),
    "clock back 1 h": (clock_back, True),
    "clock spike 60 s": (clock_spike, False),
    "1 s late": (late_arrival, False),
    "invalid covariance": (bad_covariance, False),
}


def matches(distances):
    """Pairs (row, column) at most 1 m apart. All pairs further apart cost the
    same: their distances would otherwise shift the pairs next to them."""
    pairs = zip(*linear_sum_assignment(np.where(distances <= 1, distances, 1e3)))
    return [(i, j) for i, j in pairs if distances[i, j] <= 1]


def execute(binary, directory, name, scans, flags):
    """Per scan (None without output): health, F1, {person: track id}."""
    run = Run(directory)
    FAULTS[name][0](run, scans)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        run.write(tmp)
        subprocess.run([binary, "replay", "--setup", tmp / "setup.json", "--inputs", tmp / "inputs.jsonl", "--mode",
                        "lidar_only", "--output", tmp / "out.jsonl", "--diagnostics", tmp / "diagnostics.jsonl", *flags],
                       check=True, stdout=subprocess.DEVNULL)
        frames = [f for f in map(json.loads, open(tmp / "out.jsonl")) if f["type"] == "lidar_frame"]
    index = {t: k for k, t in enumerate(run.stamps)}
    result = [None] * len(run.scans)
    for f in frames:
        k = index[f["timestamp_ns"]]
        correction = np.array(f.get("pose_correction") or np.eye(4)).reshape(4, 4)
        inverse = np.linalg.inv(correction @ run.pose[k])
        tracks = [t for t in f["tracks"] if t["lifecycle"] == "confirmed" and not t["prediction_only"]]
        people, owner = run.truth[k], {}
        if tracks and people:
            p = np.array([(inverse @ np.array([*t["position"], 1.0]))[:2] for t in tracks])
            d = np.linalg.norm(p[:, None] - np.array(list(people.values()))[None], axis=2)
            ids = list(people)
            owner = {ids[j]: tracks[i]["track_id"] for i, j in matches(d)}
        result[k] = (f["health"], 2 * len(owner) / max(len(tracks) + len(people), 1), owner)
    return result


def score(run, base, scans, permanent):
    end = scans[-1] + 1
    start, flagged = scans[0], lambda r, k: r[k] is not None and r[k][0]["status"] != "ok"
    # A batch dropped on arrival is reported on the next output frame, which the
    # reorder window lets be up to 5 scans older.
    early = lambda k: run[k] is not None and "time_outlier" in run[k][0]["faults"]
    hits = [k for k in range(start - 5, end + 3) if flagged(run, k) and not flagged(base, k) and (k >= start or early(k))]
    f1 = lambda r, k: 0.0 if r[k] is None else r[k][1]
    loss = [f1(run, k) - f1(base, k) for k in range(len(run))]
    origin = start if permanent else end
    recovery = next((k - origin for k in range(origin, len(run) - 2) if min(loss[k:k + 3]) > -0.05), None)

    def kept(r):
        a, b = (r[k][2] if r[k] else {} for k in (start - 1, end + 10))
        return a, b
    (a, b), (a0, b0) = kept(run), kept(base)
    both = [g for g in a0 if g in b0]
    owner = {i: g for g, i in a.items()}
    late = [k for k in range(end + 3, len(run)) if run[k] is not None]
    return {
        "found": bool(hits), "delay": max(hits[0] - start, 0) if hits else None,
        "codes": sorted({c for k in hits for c in run[k][0]["faults"]}),
        "after": float(np.mean([flagged(run, k) and not flagged(base, k) for k in late])),
        "loss_during": float(np.mean(loss[start:end])), "loss_after": float(np.mean(loss[end:end + 30])),
        "recovery": recovery,
        "ids": [sum(a.get(g) is not None and a.get(g) == b.get(g) for g in both), sum(a0[g] == b0[g] for g in both)],
        "wrong": [sum(owner.get(i, g) != g for g, i in b.items()), len(b)],
    }


def main():
    argv, flags = sys.argv[1:], []
    if "--" in argv:
        argv, flags = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("windows", nargs="+", type=Path)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--start", type=int, default=80)
    ap.add_argument("--scans", type=int, default=20)
    ap.add_argument("--faults", help="comma-separated subset")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    names = a.faults.split(",") if a.faults else [n for n in FAULTS if n != "none"]
    scans = list(range(a.start, a.start + a.scans))
    with ProcessPoolExecutor(a.jobs) as pool:
        jobs = {(n, w): pool.submit(execute, a.binary, w, n, scans, flags) for n in ["none", *names] for w in a.windows}
        runs = {key: job.result() for key, job in jobs.items()}
    quiet = [r[0] for w in a.windows for r in runs["none", w] if r is not None]
    alarms = [h for h in quiet if h["status"] != "ok"]
    print(f"undisturbed: {len(alarms)} of {len(quiet)} frames not ok {sorted({c for h in alarms for c in h['faults']})}")
    print(f"{'fault':26s} found  delay  after  F1 during / after   recovery  ids   wrong  codes")
    results = {}
    for n in names:
        r = [score(runs[n, w], runs["none", w], scans, FAULTS[n][1]) for w in a.windows]
        results[n] = {str(w): x for w, x in zip(a.windows, r)}
        delay = [x["delay"] for x in r if x["found"]]
        recovery = [math.inf if x["recovery"] is None else x["recovery"] for x in r]
        same, possible = (sum(x["ids"][i] for x in r) for i in (0, 1))
        wrong, tracked = (sum(x["wrong"][i] for x in r) for i in (0, 1))
        print(f"{n:26s} {sum(x['found'] for x in r)}/{len(r)}   {np.median(delay) if delay else '-':>4}   {np.mean([x['after'] for x in r]):4.0%}  "
              f"{np.mean([x['loss_during'] for x in r]):+.2f} / {np.mean([x['loss_after'] for x in r]):+.2f}     {np.median(recovery):5.1f}     {same / max(possible, 1):4.0%}  {wrong / max(tracked, 1):4.0%}   "
              f"{','.join(sorted({c for x in r for c in x['codes']}))}")
    if a.json:
        a.json.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
