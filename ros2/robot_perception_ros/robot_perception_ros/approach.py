"""Who will soon be too close to the robot if everybody goes on as now."""

import math
from dataclasses import dataclass


@dataclass
class Approach:
    track_id: int
    seconds: float  # until somebody is `distance` away
    closest: float  # smallest distance after that, between the centres (m)
    distance: float  # now (m)


def meets(px, py, vx, vy, distance, horizon):
    """(seconds until something at (px, py) that moves with (vx, vy) is `distance` from the origin,
    smallest distance within `horizon`), or None if that takes longer or does not happen."""
    away, speed2, closing = math.hypot(px, py), vx * vx + vy * vy, -(px * vx + py * vy)
    if closing <= 0.0:
        return None
    nearest = min(closing / speed2, horizon)
    closest = math.hypot(px + nearest * vx, py + nearest * vy)
    if away <= distance:
        return 0.0, closest
    if closest > distance:
        return None
    # |p + t v| = distance, the earlier time; closest <= distance, so it is there
    root = math.sqrt(max(closing * closing - speed2 * (away * away - distance * distance), 0.0))
    return (closing - root) / speed2, closest


class Watch:
    """Follows who approaches. Somebody counts once that was so for `on_after` seconds, until it was not for `off_after`."""

    def __init__(self, distance=0.6, horizon=3.0, min_speed=0.3, deviations=1.5, on_after=0.3, off_after=0.5):
        self.distance, self.horizon, self.min_speed, self.deviations = distance, horizon, min_speed, deviations
        self.on_after, self.off_after = on_after, off_after
        self.since = {}  # id -> [first time in a row, last time, whether it counts, the last Approach]

    def update(self, now, robot, tracks):
        """[Approach], the soonest first.

        robot: (x, y, vx, vy); tracks: (id, x, y, vx, vy, variance of vx, covariance, variance of vy), all in one
        frame and moved on to `now` (s)."""
        rx, ry, rvx, rvy = robot
        there = set()
        for track_id, x, y, vx, vy, vxx, vxy, vyy in tracks:
            there.add(track_id)
            px, py = x - rx, y - ry
            away = math.hypot(px, py)
            if away < 1e-6:
                continue
            # The person has to come, not only the robot: Nav2 takes care of who stands. How fast towards the robot, and how sure.
            ux, uy = -px / away, -py / away
            towards = vx * ux + vy * uy
            deviation = math.sqrt(max(ux * ux * vxx + 2.0 * ux * uy * vxy + uy * uy * vyy, 0.0))
            if towards < max(self.min_speed, self.deviations * deviation):
                continue
            meeting = meets(px, py, vx - rvx, vy - rvy, self.distance, self.horizon)
            if meeting is None:
                continue
            entry = self.since.setdefault(track_id, [now, now, False, None])
            entry[1], entry[3] = now, Approach(track_id, *meeting, away)
            entry[2] = entry[2] or now - entry[0] >= self.on_after - 1e-6
        for track_id, (_, last, counts, _) in list(self.since.items()):
            if track_id not in there or now - last > (self.off_after if counts else 0.15):
                del self.since[track_id]
        return sorted((entry[3] for entry in self.since.values() if entry[2]), key=lambda a: a.seconds)
