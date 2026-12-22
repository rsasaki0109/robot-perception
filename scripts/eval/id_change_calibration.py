#!/usr/bin/env python3
"""Is `id_change_probability` right? Compares it with labelled people.

usage: id_change_calibration.py <output.jsonl> <truth.jsonl> [<output.jsonl> <truth.jsonl> ...]

Detections are matched to the labelled people scan by scan (Hungarian,
horizontal, 1 m). Whenever a track is updated by a labelled person's
detection, the person is compared with the one the track had 1 s earlier.
Printed per probability band: mean probability, how often the person had
changed, share of all updates and of all changes.
"""

import collections
import json
import sys

import numpy as np

from reappearances import labelled_detections, read

BANDS = [0.0, 0.05, 0.1, 0.2, 0.3, 1.01]
HORIZON_S = 1.0
TOLERANCE_S = 0.15


def samples(frames, truth):
    """(probability, changed) of every update that can be judged."""
    history = collections.defaultdict(list)  # track id -> [(time, person)]
    result = []
    for frame in frames:
        t = frame["timestamp_ns"] * 1e-9
        person_of = labelled_detections(frame["observations"], truth.get(frame["timestamp_ns"], []))
        probability = {k["track_id"]: k.get("id_change_probability") for k in frame["tracks"]}
        for a in frame["associations"]:
            track, person = a.get("track_id"), person_of.get(a["observation_index"])
            if track is None:
                continue
            before = [p for s, p in history[track] if 0 <= t - s - HORIZON_S + 0.02 <= TOLERANCE_S]
            p = probability.get(track)
            if before and before[-1] is not None and person is not None and p is not None:
                result.append((p, before[-1] != person))
            history[track].append((t, person))
    return result


def main():
    paths = sys.argv[1:]
    if not paths or len(paths) % 2:
        raise SystemExit(__doc__)
    rows = []
    for output, truth in zip(paths[::2], paths[1::2]):
        people = {r["timestamp_ns"]: r["objects"] for r in read(truth, "truth3d")}
        rows += samples(read(output, "lidar_frame"), people)
    if not rows:
        raise SystemExit("no update could be judged")
    p, changed = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    print(f"updates {len(p)}  person changed {changed.mean():.1%}  predicted {p.mean():.1%}")
    for low, high in zip(BANDS[:-1], BANDS[1:]):
        band = (p >= low) & (p < high)
        if band.any():
            print(f"  {low:.2f}-{min(high, 1):.2f}: predicted {p[band].mean():.0%}, changed {changed[band].mean():.0%}, "
                  f"{band.mean():.0%} of updates, {changed[band].sum() / max(changed.sum(), 1):.0%} of changes")


if __name__ == "__main__":
    main()
