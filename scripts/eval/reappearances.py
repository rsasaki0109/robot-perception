#!/usr/bin/env python3
"""What happens to the ids of people who go undetected and reappear.

usage: reappearances.py <output.jsonl> <truth.jsonl> [<output.jsonl> <truth.jsonl> ...]

Detections are matched to the labelled people scan by scan (Hungarian,
horizontal, 1 m). Printed over all the given pairs:

- reappearances: a person detected again after a gap of at least 0.25 s, by
  what the detection got: the id it had before, a new track, a track that
  already existed (another person's), or no track;
- re-acquisitions (`--reacquire`, outcome `reacquired`): whether the detected
  person is the one the track followed before (majority of its last five
  detections), where both are labelled.
"""

import collections
import json
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

MIN_GAP_S = 0.25
MATCH_M = 1.0


def labelled_detections(observations, people):
    """Observation index -> truth id."""
    if not observations or not people:
        return {}
    points = np.array([o[:2] for o in observations])
    truth = np.array([p["position"][:2] for p in people])
    d = np.linalg.norm(points[:, None] - truth[None], axis=2)
    pairs = zip(*linear_sum_assignment(np.where(d > MATCH_M, 1e6, d)))
    return {int(i): people[j]["truth_id"] for i, j in pairs if d[i, j] <= MATCH_M}


def analyse(frames, truth):
    """Counters of reappearance outcomes and of re-acquisition verdicts."""
    reappeared, reacquired = collections.Counter(), collections.Counter()
    last_seen = {}  # person -> (time, track id)
    history = collections.defaultdict(list)  # track id -> persons
    for frame in frames:
        t = frame["timestamp_ns"]
        person_of = labelled_detections(frame["observations"], truth.get(t, []))
        for a in frame["associations"]:
            track, outcome = a.get("track_id"), a["outcome"]
            person = person_of.get(a["observation_index"])
            if person is not None and person in last_seen:
                t0, before = last_seen[person]
                if (t - t0) * 1e-9 >= MIN_GAP_S and before is not None:
                    key = ("same id" if track == before else "no track" if track is None else
                           "new track" if outcome == "spawned" else "another track")
                    reappeared[key] += 1
            if outcome == "reacquired":
                known = [p for p in history[track][-5:] if p is not None]
                if person is None or not known:
                    reacquired["unlabelled"] += 1
                else:
                    majority = collections.Counter(known).most_common(1)[0][0]
                    reacquired["right" if person == majority else "wrong"] += 1
            if track is not None:
                history[track].append(person)
            if person is not None:
                kept = last_seen.get(person, (t, None))[1]
                last_seen[person] = (t, track if track is not None else kept)
    return reappeared, reacquired


def read(path, kind):
    with open(path) as f:
        return [r for r in map(json.loads, f) if r.get("type") == kind]


def main():
    paths = sys.argv[1:]
    if not paths or len(paths) % 2:
        raise SystemExit(__doc__)
    totals = collections.Counter(), collections.Counter()
    for output, truth in zip(paths[::2], paths[1::2]):
        people = {r["timestamp_ns"]: r["objects"] for r in read(truth, "truth3d")}
        for total, counter in zip(totals, analyse(read(output, "lidar_frame"), people)):
            total.update(counter)
    for name, total in zip(("reappearances", "re-acquisitions"), totals):
        n = sum(total.values())
        print(f"{name}: {n}  " + "  ".join(f"{k} {v} ({v / n:.0%})" for k, v in total.most_common()))


if __name__ == "__main__":
    main()
