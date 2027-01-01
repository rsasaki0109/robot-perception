#!/usr/bin/env python3
"""Drives a simulated robot with Nav2 past people who do not look out,
and measures how close they come.

The tracker node, the costmap layer and Nav2 are the real ones. The robot, the
people and what the detector finds are simulated, in real time:

    lidar   3D detections all around with 5 cm of noise
    camera  the 2D boxes of one camera 0.5 m above the ground that sees 90 degrees ahead (--view),
            or of several that look in the directions --yaws
    none    no layer, for comparison

Both sensors run at 10 Hz, miss every 20th person and arrive 80 ms after their
time stamp. The boxes have 2 % of their height as noise at each edge, are cut off at the
border of the image, and the people are 1.7 +- 0.1 m tall. The camera is not
quite where the robot thinks: its pitch is wrong by 0.01 rad (standard deviation, new for
every run) and shakes by 0.005 rad.

With --detector the camera's boxes are as late, as few and as bad as those of person_detector on
a CPU: one image after the other, the newest first, each camera in turn, 37 ms (yolox_tiny) or 109 ms
(yolox_s) for each; 4 % of the height as noise; people missed for several images in a row, and more often
when they are small in the network's input (see MISSES).

With --network the times are not assumed: the real person_detector looks at real images (--images) while the
robot drives, on the same CPU cores as the tracker and Nav2 (--cpus), and the simulated boxes of an
image are published when its result comes. The simulation itself runs on the other cores.

With --cover the lens of one camera is covered 2 s after the start of a run, for 8 s (black images to the real
person_detector, which then has no boxes), and nobody is in the way: when does the robot stand, and drive on? --stop-when-blind is
the parameter of person_detector; with --own-detector that of image_check_node, through which the boxes then go.
With --sensor lidar --cover 0, everything on the left of the LiDAR is covered instead, where four people stand along the way, and
--stop-when-blind is the parameter of the tracker node.

With --cloud the LiDAR also gives point clouds (the ground, two walls and the people), and the detections go through
lidar_check_node, which then has --stop-when-blind instead. With --cover 0 nobody is around at all.

With --layers obstacles or both the clouds also go to Nav2's obstacle layer, as on most robots, and --things puts posts beside the way.
Only the obstacle layer knows them.

With --people N the way leads through N people at once: some walk along the corridor in both directions, some across, some stand together.
They walk straight on, along the wall for a while when they come to one, and do not look at the robot, so they also walk into one that stands. With --yield 1.0 those who walk
make way for the robot and for each other, with 0.5 half of them. That is made up, not measured.

With --tree the goal goes to Nav2's bt_navigator, with its default behaviour tree or the given one, and to its behaviour
server, which may turn and back up when the controller fails. Without it the paths are planned and followed from here.

Every run goes to a point 8 m straight ahead of the robot, with one person who
crosses, stands in the way or comes towards the robot. As Nav2's behaviour tree
does by default, the path is planned again every second.

usage: drive.py --sensor camera --runs 12 [--seed 1] [--json out.json]
Needs a sourced ROS 2 with nav2_controller, nav2_mppi_controller, nav2_planner,
nav2_navfn_planner, nav2_lifecycle_manager and the packages of ros2/ built. Runs at the same time
need different values of ROS_DOMAIN_ID.
"""

import argparse
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
KINDS = ("crosses", "stands", "comes")
COVERED = 2.0, 10.0  # seconds after the start
WIDTH, HEIGHT = 1280, 720
CAMERA_X, CAMERA_Z = 0.2, 0.5
MISSED, DELAY, CONTACT = 0.05, 0.08, 0.5
WARNED = 0.6  # `distance` of approach_node
BODY, THING = 0.5, 0.3
LIDAR_Z, WALLS = 0.6, 5.0
# Seconds per image with 2 threads of a 2.1 GHz Xeon, and width of the network's input.
DETECTORS = {"yolox_tiny": (0.037, 416), "yolox_s": (0.109, 640)}
ARRIVES = 0.03  # until an image has reached the detector
# How often somebody is missed who was found in the image 0.1 s before, and who was missed there, by
# the height in the network's input. Measured with both networks on KITTI (3 x 15 s), people
# whom nothing hides. Nobody was found below 16 pixels.
MISSES = ((24, 0.12, 0.83), (32, 0.08, 0.75), (48, 0.045, 0.67), (64, 0.04, 0.73), (math.inf, 0.01, 0.85))
# So many more are missed so many degrees from the middle of the image, where a wide lens stretches
# people sideways and the border cuts them. Measured with scripts/camera/wide_lens.py.
STRETCHED = ((48, 0.0), (55, 0.07), (58, 0.2), (60, 0.3))


def scenario(kind, rng):
    """(x, y, vx, vy) of a person relative to the robot at the start."""
    side = rng.choice((-1, 1))
    if kind == "beside":
        return rng.uniform(8, 10), side * 4.0, 0.0, 0.0
    if kind == "stands":
        return rng.uniform(3, 5), side * rng.uniform(0, 0.2), 0.0, 0.0
    if kind == "comes":
        return rng.uniform(9, 11), side * rng.uniform(0, 0.2), -rng.uniform(0.6, 1.0), 0.0
    # On the path when the robot comes there, +- 0.5 s.
    x, speed = rng.uniform(3, 5), rng.uniform(0.9, 1.4)
    return x, side * speed * (x / 0.7 + 0.5 + rng.uniform(-0.5, 0.5)), 0.0, -side * speed


def crowd(count, half, rng):
    """[(x, y, vx, vy)] of people at the start as in scenario(), in a corridor of 2 * half; nobody closer than 2 m."""
    people, middle = [], None
    for number in range(count):
        side, part = rng.choice((-1, 1)), number % 3
        x, y, speed = rng.uniform(2, 11), rng.uniform(0.4 - half, half - 0.4), rng.uniform(0.6, 1.4)
        if part == 0:  # towards the robot, or the way it goes, in turn
            people.append((x, y, speed * (1 if number % 6 else -1), 0.0))
        elif part == 1:
            people.append((x, y, 0.0, side * speed))
        elif middle:  # with the last one who stands, 0.8 m apart
            people.append((middle[0] + 0.8, middle[1], 0.0, 0.0))
            middle = None
        else:
            middle = rng.uniform(3, 6), rng.uniform(0.5 - half, half - 0.5)
            people.append((*middle, 0.0, 0.0))
    return people


def walked(person, seconds, half):
    """(x, y) of one of crowd() later. Along: turns 2 m behind the robot's start and 12 m ahead of it. Across: 0.4 m before the wall goes on
    along it for 4 m, comes back there, and so on. Somebody who only went to and fro would close a narrow corridor like a door."""
    x, y, vx, vy = person
    if not vy:
        way = (x + vx * seconds + 2.0) % 28.0
        return min(way, 28.0 - way) - 2.0, y
    side, depth = half - 0.4, 4.0 if x < 5 else -4.0
    way = (math.copysign(1, vy) * y + side + abs(vy) * seconds) % (4 * side + 8.0)
    for length, place in ((2 * side, lambda w: (0.0, w - side)), (4.0, lambda w: (w / 4.0, side)), (2 * side, lambda w: (1.0, side - w)),
                          (4.0, lambda w: (1.0 - w / 4.0, -side))):
        if way <= length:
            break
        way -= length
    part, across = place(min(way, length))
    return x + depth * part, math.copysign(1, vy) * across


class Walkers:
    """Moves a crowd() in its frame. A part of those who walk make way: ten times a second each takes the direction and speed closest to
    where they want to go that keeps 0.7 to 0.9 m (between the middles) from everybody they see during the next 1.5 to 3 s."""

    def __init__(self, people, share, half, rng):
        self.people, self.half, self.seconds = people, half, 0.0
        walk = [n for n, p in enumerate(people) if p[2] or p[3]]
        self.polite = {n: {"at": people[n][:2], "v": people[n][2:], "goal": 0.0, "waited": 0, "ahead": rng.uniform(1.5, 3.0), "room": rng.uniform(0.7, 0.9)}
                       for n in rng.sample(walk, round(share * len(walk)))}

    def step(self, seconds, robot, choose):
        """robot: (x, y, vx, vy). choose: whether they look now. Returns where everybody is."""
        self.seconds += seconds
        places = self.places()
        if choose:
            all_ = [(*place, *self.velocity(n)) for n, place in enumerate(places)]
            for n, one in self.polite.items():
                one["v"] = self.choice(one, self.people[n], [robot] + all_[:n] + all_[n + 1:])
        for one in self.polite.values():
            one["at"] = one["at"][0] + one["v"][0] * seconds, one["at"][1] + one["v"][1] * seconds
        return self.places()

    def places(self):
        return [self.polite[n]["at"] if n in self.polite else walked(p, self.seconds, self.half) for n, p in enumerate(self.people)]

    def velocity(self, n):
        if n in self.polite:
            return self.polite[n]["v"]
        (x, y), (x1, y1) = (walked(self.people[n], s, self.half) for s in (self.seconds, self.seconds + 0.01))
        return (x1 - x) / 0.01, (y1 - y) / 0.01

    def choice(self, one, person, others):
        x, y = one["at"]
        side, speed = self.half - 0.4, math.hypot(*person[2:])
        # Towards a point 2 m on along their way.
        for _ in range(200):
            to = walked(person, one["goal"], self.half)
            if math.dist(to, (x, y)) >= 2.0:
                break
            one["goal"] += 0.05
        wanted = math.atan2(to[1] - y, to[0] - x)
        near = [(ox - x, oy - y, ovx, ovy) for ox, oy, ovx, ovy in others if math.hypot(ox - x, oy - y) < 6.0
                and abs(math.remainder(math.atan2(oy - y, ox - x) - wanted, 2 * math.pi)) < math.radians(100)]
        best = None
        for turn in (0, 12, -12, 25, -25, 40, -40, 60, -60, 85, -85, 120, -120):
            for part in (1.0, 0.6, 0.0) if turn else (1.0, 0.6, 0.3, 0.0):
                vx, vy = part * speed * math.cos(wanted + math.radians(turn)), part * speed * math.sin(wanted + math.radians(turn))
                cost = abs(turn) / 60 + (1.2 + 0.1 * one["waited"]) * (1 - part) + 0.5 * math.hypot(vx - one["v"][0], vy - one["v"][1])
                if abs(y + 0.5 * vy) > side + 0.05:
                    cost += 5.0
                for ox, oy, ovx, ovy in near:
                    rx, ry = ovx - vx, ovy - vy
                    when = min(max(-(ox * rx + oy * ry) / max(rx * rx + ry * ry, 1e-6), 0.0), one["ahead"])
                    gap = math.hypot(ox + when * rx, oy + when * ry)
                    if gap < one["room"]:  # the sooner and closer, the worse
                        cost += (one["room"] - gap) / one["room"] * 8.0 / (0.5 + when)
                if best is None or cost < best[0]:
                    best = cost, (vx, vy)
        # Who has to wait goes a longer way around, or closer past, the sooner the longer it takes.
        one["waited"] = one["waited"] + 1 if math.hypot(*best[1]) < 0.3 * speed + 1e-9 else max(one["waited"] - 2, 0)
        return best[1]


def hidden(person, people, robot):
    """Whether somebody stands in the line from the robot to the middle of this person."""
    dx, dy = person[0] - robot["x"], person[1] - robot["y"]
    far = math.hypot(dx, dy)
    for other in people:
        ox, oy = other[0] - robot["x"], other[1] - robot["y"]
        along = (ox * dx + oy * dy) / max(far, 1e-6)
        if other is not person and 0 < along < far - 0.1 and abs(ox * dy - oy * dx) / far < BODY / 2:
            return True
    return False


def image_box(ahead, left, tall, pitch, noise, focal, rough=0.02):
    """(x0, y0, x1, y1) of somebody `ahead` and `left` of the camera, or None if not in the image.

    pitch: how far the camera looks further down than the robot thinks.
    rough: noise of each edge, as a part of the height.
    """
    if ahead < 0.3:
        return None
    edges = [WIDTH / 2 - focal * (left + BODY / 2) / ahead, 0.0, WIDTH / 2 - focal * (left - BODY / 2) / ahead, 0.0]
    for index, z in ((1, tall), (3, 0.0)):
        edges[index] = HEIGHT / 2 - focal * math.tan(math.atan2(z - CAMERA_Z, ahead) + pitch)
    error = rough * (edges[3] - edges[1])
    limits = (WIDTH, HEIGHT) * 2
    x0, y0, x1, y1 = (min(max(e + noise.gauss(0, error), 0.0), limit) for e, limit in zip(edges, limits))
    # A detector needs to see a good part of somebody.
    if x1 - x0 < 0.4 * focal * BODY / ahead or y1 - y0 < 20:
        return None
    return x0, y0, x1, y1


def cloud(robot, walls, people, covered, rings=16, columns=1024, things=(), beside=WALLS):
    """Points (n, 3) as float32 in the frame of a LiDAR in the middle of the robot, LIDAR_Z above the ground, nan where it
    gets none. walls: (x, y, heading) of the middle between two endless ones; people: [(x, y)], and things, which are thinner; covered: its left."""
    import numpy as np

    turn = np.arange(columns) * 2 * math.pi / columns
    # Horizontal distance to the walls, or to somebody in front of them.
    x, y, heading = walls
    across = math.cos(heading) * (robot["y"] - y) - math.sin(heading) * (robot["x"] - x)
    sideways = np.sin(turn + robot["a"] - heading)
    with np.errstate(divide="ignore", invalid="ignore"):
        flat = np.maximum((beside - across) / sideways, (-beside - across) / sideways)
        for other, radius in [(p, BODY / 2) for p in people] + [(t, THING / 2) for t in things]:
            dx, dy = other[0] - robot["x"], other[1] - robot["y"]
            along = dx * np.cos(turn + robot["a"]) + dy * np.sin(turn + robot["a"])
            half = np.sqrt(radius ** 2 - (dx * dx + dy * dy - along * along))  # nan: beside them
            flat = np.where((half >= 0) & (along > half), np.minimum(flat, along - half), flat)
        up = np.radians(np.linspace(-20, 10, rings))[:, None]
        flat = np.where(up < 0, np.minimum(flat, LIDAR_Z / np.tan(-up)), flat)
    flat = np.where(flat < 50, flat, np.nan)
    if covered:
        flat[:, 1:columns // 2] = np.nan
    return np.stack([flat * np.cos(turn), flat * np.sin(turn), flat * np.tan(up)], axis=-1).reshape(-1, 3).astype("<f4")


class Misses:
    """Whether a detector finds somebody, image by image (0.1 s apart)."""

    def __init__(self):
        self.missed = None

    def found(self, pixels, noise, degrees=0.0):
        """pixels: height in the network's input. degrees: from the middle of the image, sideways."""
        if pixels < 16:
            self.missed = True
            return False
        _, after_hit, after_miss = next(row for row in MISSES if pixels < row[0])
        share = after_hit / (1 + after_hit - after_miss)
        for (low, few), (high, many) in zip(STRETCHED, STRETCHED[1:]):
            if low < abs(degrees) and (abs(degrees) <= high or high == STRETCHED[-1][0]):
                share = 1 - (1 - share) * (1 - few - (many - few) * min((abs(degrees) - low) / (high - low), 1.0))
                after_hit = min(share * (1 - after_miss) / (1 - share), 1.0)
                break
        if self.missed is None:  # comes into the image
            after_hit = after_miss = share
        self.missed = noise.random() < (after_miss if self.missed else after_hit)
        return not self.missed


class Detector:
    """When results come out of a detector that looks at one image after the other."""

    def __init__(self, seconds, names):
        self.seconds, self.free_at = seconds, 0.0
        self.waiting = {}  # camera -> (arrival, result), the newest only
        self.turn = dict.fromkeys(names, 0.0)  # when each camera was looked at last

    def add(self, name, arrival, result):
        self.waiting.setdefault(name, []).append((arrival, result))

    def results(self, now):
        """[(when it is ready, camera, result)] of the image it starts with now, if any."""
        if now < self.free_at:
            return []
        for name, images in self.waiting.items():
            there = [image for image in images if image[0] <= now]
            self.waiting[name] = there[-1:] + images[len(there):]
        ready = [name for name, images in self.waiting.items() if images and images[0][0] <= now]
        if not ready:
            return []
        name = min(ready, key=self.turn.get)
        self.turn[name], self.free_at = now, now + self.seconds
        return [(self.free_at, name, self.waiting[name].pop(0)[1])]


def spread(values):
    """median / 95 % / largest, in ms."""
    values = sorted(values)
    return " / ".join(f"{1e3 * values[int(part * (len(values) - 1))]:.0f}" for part in (0.5, 0.95, 1)) if values else "-"


def warned(runs):
    """How long before the closest moment approach_node warned: of the people who came near, and how many of the others."""
    near = sorted(r.get("warned_s") or 0.0 for r in runs if r["closest_m"] < WARNED)
    rest = [r for r in runs if r["closest_m"] >= WARNED]
    times = f"{near[len(near) // 2]:.1f} / {near[0]:.1f} of {len(near)}" if near else "-"
    return f"{times} | {sum(bool(r.get('warned_s')) for r in rest)} of {len(rest)}"


def stop(run):
    """From the lens being covered until the robot stood (s, m), how long it stood while the lens was covered (s), and
    from the end of the cover until it drove (s). None: did not happen."""
    covered, free = run["covered"]
    x0 = next((x for t, x, *_ in run["motion"] if t >= covered), 0.0)
    stood = next(((t, x) for t, x, v, _ in run["motion"] if t >= covered and abs(v) < 0.02), None)
    still = [v for t, _, v, _ in run["motion"] if stood and stood[0] <= t < free]
    if not still:
        return None, None, 0.0, None
    drove = next((t for t, _, v, _ in run["motion"] if t >= free and abs(v) > 0.1), None)
    return (round(stood[0] - covered, 1), round(stood[1] - x0, 1), round(0.02 * sum(abs(v) < 0.02 for v in still), 1),
            drove and round(drove - free, 1))


def moved_blind(run):
    """How far the robot drove (m) and turned (degrees) while the sensor was covered, after it had stood for the first time."""
    covered, free = run["covered"]
    stood = next((t for t, _, v, w in run["motion"] if t >= covered and abs(v) < 0.02 and abs(w) < 0.02), free)
    later = [(abs(v), abs(w)) for t, _, v, w in run["motion"] if stood <= t < free]
    return round(0.02 * sum(v for v, _ in later), 2), round(math.degrees(0.02 * sum(w for _, w in later)))


def why(history, number):
    """What the robot knew of a person of the crowd in the last 2 s, from [(detected, tracks off by m, outside every
    image, hidden by others)] per person at 10 Hz: the part of the time with a detection, outside, hidden, and with a track closer than 0.5 m, and
    how far off the nearest track was 1 s ago."""
    last = [row[number] for row in history[-20:]]
    part = lambda values: round(sum(values) / max(len(last), 1), 2)  # noqa: E731
    return {"detected": part(p[0] for p in last), "outside": part(p[2] for p in last), "hidden": part(p[3] for p in last),
            "tracked": part(p[1] < 0.5 for p in last),
            "off_m": last[-min(10, len(last))][1] if last else None}


def crowd_summary(runs):
    near, took, stood = (sorted(r[k] for r in runs) for k in ("closest_m", "seconds", "stood_s"))
    middle = len(runs) // 2
    return ("| people | runs | arrived | time, median / longest | stood, median / longest | closest, median / worst | drove into somebody | somebody walked into it |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
            f"| {runs[0]['people']} | {len(runs)} | {sum(r['arrived'] for r in runs)} | {took[middle]:.0f} / {took[-1]:.0f} s | {stood[middle]:.1f} / {stood[-1]:.1f} s "
            f"| {near[middle]:.2f} / {near[0]:.2f} m | {sum(r['drove_into'] for r in runs)} | {sum(r['walked_into'] for r in runs)} |")


def summary(runs):
    if "people" in runs[0]:
        return crowd_summary(runs)
    lines = ["| the person | runs | closest: median / worst | under 0.5 m | of these moving | time, median | arrived | warned under 0.6 m: s before, median / least | warned otherwise |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for kind in KINDS:
        part = [r for r in runs if r["kind"] == kind]
        if part:
            near, took = sorted(r["closest_m"] for r in part), sorted(r["seconds"] for r in part)
            lines.append(f"| {kind} | {len(part)} | {near[len(near) // 2]:.2f} / {near[0]:.2f} m "
                         f"| {sum(n < CONTACT for n in near)} "
                         f"| {sum(r['closest_m'] < CONTACT and abs(r['speed']) > 0.1 for r in part)} | {took[len(took) // 2]:.0f} s "
                         f"| {sum(r['arrived'] for r in part)} | {warned(part)} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sensor", choices=("lidar", "camera", "none"), required=True)
    parser.add_argument("--runs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS)
    parser.add_argument("--engine", default=str(HERE.parents[1] / "target/release/robot-perception"))
    parser.add_argument("--json", type=Path, help="also write every run here, with a trace at 10 Hz: "
                        "robot x, y, heading, speed; person x, y; nearest track x, y, vx, vy")
    parser.add_argument("--log", type=Path, default=Path(os.devnull), help="output of the nodes")
    parser.add_argument("--view", type=float, default=90.0, help="what the camera sees from left to right, degrees")
    parser.add_argument("--yaws", type=float, nargs="+", default=[0.0],
                        help="where each camera looks, degrees to the left; 0 70 -70: one ahead and one on each side")
    parser.add_argument("--detector", choices=DETECTORS, help="the camera's boxes as from this network on a CPU")
    parser.add_argument("--network", type=Path, help="with --detector: its .onnx file, to run it for real")
    parser.add_argument("--images", type=Path, help="with --network: directory of images with people")
    parser.add_argument("--threads", type=int, default=2, help="with --network: of the detector")
    parser.add_argument("--nice", type=int, default=0, help="with --network: gives the detector a lower priority (up to 19)")
    parser.add_argument("--cpus", type=int, help="cores for Nav2, the tracker and the detector together")
    parser.add_argument("--max-age", type=float, default=0.5, help="of the tracks in the costmap layer (s)")
    parser.add_argument("--layer", default="", help="more parameters of the costmap layer, as in \"prediction_time: 0.0\"")
    parser.add_argument("--cover", type=int, metavar="K", help="covers the lens of camera K (0: the first; needs --network) or the left of the LiDAR in every run")
    parser.add_argument("--stop-when-blind", action="store_true", help="with --cover: parameter of the detector or the tracker node")
    parser.add_argument("--own-detector", action="store_true", help="with --network: like a detector without that parameter")
    parser.add_argument("--cloud", action="store_true", help="with --sensor lidar: point clouds, and lidar_check_node")
    parser.add_argument("--layers", choices=("tracks", "obstacles", "both"), default="tracks", help="of the costmaps; the obstacle layer needs --cloud")
    parser.add_argument("--things", type=int, default=0, help="with --cloud: so many posts, 0.3 m thick, 0.7 to 1.5 m beside the way of every run")
    parser.add_argument("--people", type=int, default=0, metavar="N", help="so many people at once in every run, instead of --kinds")
    parser.add_argument("--yield", type=float, default=0.0, dest="polite", metavar="PART", help="with --people: so many of those who walk make way (0 to 1)")
    parser.add_argument("--width", type=float, default=2 * WALLS, help="between the walls (m); without --cloud only the people turn there")
    parser.add_argument("--open", action="store_true", help="with --cloud: no walls, so that many rays never come back")
    parser.add_argument("--no-ground", action="store_true", help="the obstacle layer does not clear with points on the ground")
    parser.add_argument("--speed", type=float, default=0.8, help="of the robot, at most (m/s)")
    parser.add_argument("--no-reverse", action="store_true", help="the controller does not drive backwards")
    parser.add_argument("--tree", nargs="?", const="", metavar="XML", help="drive with bt_navigator and behavior_server: Nav2's default behaviour tree, or this one")
    parser.add_argument("--local-only", action="store_true", help="the layer in the local costmap only, as its README advises")
    parser.add_argument("--covered", type=float, default=COVERED[1] - COVERED[0], help="with --cover: for how long (s)")
    args = parser.parse_args()
    if args.cloud and args.sensor != "lidar":
        parser.error("--cloud needs --sensor lidar")
    if (args.layers != "tracks" or args.things or args.open) and not args.cloud:
        parser.error("--layers, --things and --open need --cloud")
    if args.people and args.cover is not None:
        parser.error("--people goes without --cover")
    half = args.width / 2
    if args.cover is not None and args.sensor != "lidar" and not (args.network and 0 <= args.cover < len(args.yaws)):
        parser.error("--cover needs --network and the number of a camera, or --sensor lidar")
    if args.network and not (args.detector and args.images):
        parser.error("--network needs --detector and --images")
    if args.cpus and args.cpus >= os.cpu_count():
        parser.error("--cpus has to leave a core for the simulation")
    if args.cpus:
        os.sched_setaffinity(0, range(args.cpus, os.cpu_count()))
    if args.detector and args.sensor != "camera":
        parser.error("--detector needs --sensor camera")
    focal = WIDTH / 2 / math.tan(math.radians(args.view / 2))

    import rclpy
    from diagnostic_msgs.msg import DiagnosticArray
    from derived_object_msgs.msg import ObjectWithCovarianceArray
    from geometry_msgs.msg import PoseStamped, TransformStamped, Twist, TwistStamped
    from nav2_msgs.action import ComputePathToPose, FollowPath, NavigateToPose
    from nav_msgs.msg import Odometry
    from rclpy.action import ActionClient
    from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
    from std_msgs.msg import Bool
    from tf2_ros import TransformBroadcaster
    from vision_msgs.msg import (Detection2D, Detection2DArray, Detection3D, Detection3DArray,
                                 ObjectHypothesisWithPose)

    distro = os.environ["ROS_DISTRO"]
    rclpy.init()
    node = rclpy.create_node("simulation")
    tf = TransformBroadcaster(node)
    odometry = node.create_publisher(Odometry, "odom", 10)
    camera = args.sensor == "camera"
    # Topic prefix and direction of each camera; the only one has no name.
    names = [f"camera{k}" for k in range(len(args.yaws))] if len(args.yaws) > 1 else []
    sensors = list(zip([name + "/" for name in names] or [""], map(math.radians, args.yaws))) if camera else [("", 0.0)]
    calibration = {name: node.create_publisher(CameraInfo, name + "camera_info", 10) for name, _ in sensors}
    detections = {name: node.create_publisher(Detection2DArray if camera else Detection3DArray, name + ("detections_in" if args.cloud and args.stop_when_blind else "detections"), 10)
                  for name, _ in sensors}
    clouds = node.create_publisher(PointCloud2, "points", 1) if args.cloud else None
    noise = random.Random(args.seed + 1000)
    robot = {"x": 0.0, "y": 0.0, "a": 0.0, "v": 0.0, "w": 0.0, "commanded": 0.0}
    world = {"person": None, "closest": math.inf, "speed": 0.0, "tall": 1.7, "pitch": 0.0, "trace": [], "tracks": [],
             "warned": None, "ahead": None, "needed": [], "covered": (math.inf, math.inf), "motion": [], "group": [], "crowd": [], "walk": None, "into": {}, "why": {}, "history": [], "seen": set(), "failed": [], "things": [], "thing": math.inf, "walls": (0.0, 0.0, 0.0)}
    waiting = []  # (when to publish, camera, detections)
    detector = Detector(DETECTORS[args.detector][0], [name for name, _ in sensors]) if args.detector else None
    misses = {}
    # With --network: boxes by camera and time stamp, until the real detector has done that image.
    undone, looked, photos, times = {}, {}, [], {"boxes": [], "looks": [], "tracks": [], "commands": []}
    if args.network:
        import numpy as np
        from PIL import Image as Photo

        for path in sorted(args.images.iterdir())[:40]:
            photo = np.asarray(Photo.open(path).convert("RGB").resize((640, 480)))
            photos.append(photo.tobytes())
        # Its own participant: large images must not hold up the transforms.
        context = rclpy.Context()
        rclpy.init(context=context)
        driver = rclpy.create_node("camera_driver", context=context)
        photographs = {name: driver.create_publisher(Image, f"load/{name}image", 1) for name, _ in sensors}

        def done(message, name):
            stamp = message.header.stamp
            array = undone.pop((name, stamp.sec, stamp.nanosec), None)
            if array:
                detections[name].publish(array)
                times["boxes"].append(age(stamp))
                now = time.monotonic()
                if name in looked:
                    times["looks"].append(now - looked[name])
                looked[name] = now

        for name, _ in sensors:
            node.create_subscription(Detection2DArray, f"load/{name}detections", lambda m, name=name: done(m, name), 10)

    def age(stamp):
        return node.get_clock().now().nanoseconds * 1e-9 - stamp.sec - stamp.nanosec * 1e-9

    def command(message):
        twist = getattr(message, "twist", message)
        now = time.monotonic()
        if now - robot["commanded"] < 1.0:  # longer: it was not driving
            times["commands"].append(now - robot["commanded"])
        robot.update(v=twist.linear.x, w=twist.angular.z, commanded=now)

    # Newer versions of Nav2 send stamped commands.
    node.create_subscription(Twist if distro in ("humble", "jazzy") else TwistStamped, "cmd_vel", command, 10)

    def on_tracks(message):
        world.update(tracks=message.objects)
        times["tracks"].append(age(message.header.stamp))

    node.create_subscription(ObjectWithCovarianceArray, "tracks", on_tracks, 2)

    def on_diagnostics(message):
        for status in message.status:
            if status.name.endswith(": tracking"):
                needed = next((float(v.value) for v in status.values if v.key == "max_age_needed_s"), None)
                if needed:
                    world["needed"].append((round(time.monotonic(), 1), needed, "max_age has to be" in status.message))

    node.create_subscription(DiagnosticArray, "/diagnostics", on_diagnostics, 10)

    def on_warning(message):
        if message.data and world["warned"] is None:
            world["warned"] = time.monotonic()

    node.create_subscription(Bool, "approach/warning", on_warning, 10)

    def tracked(person):
        """x, y, vx, vy of the track nearest to the person, as the robot has it; [] without tracks."""
        states = [(o.pose.pose.position, o.twist.twist.linear) for o in world["tracks"]]
        near = min(states, key=lambda t: math.hypot(t[0].x - person[0], t[0].y - person[1]), default=None)
        return [near[0].x, near[0].y, near[1].x, near[1].y] if near else []

    def optical(name):
        return name.replace("/", "_") + "camera_optical"

    def sense(stamp, person, name, yaw):
        array = (Detection2DArray if camera else Detection3DArray)()
        array.header.stamp, array.header.frame_id = stamp, optical(name) if camera else "odom"
        in_view = [(None, person, world["tall"])] if person else []
        if camera and world["crowd"]:
            lens = lens_place()
            in_view = [(number, p, tall) for number, (p, tall) in enumerate(zip(world["crowd"], world["talls"])) if not hidden(p, world["crowd"], lens)]
        # The camera shakes as a whole.
        shake = noise.gauss(0, 0.005) if len(in_view) > 1 else None
        for number, person, tall in in_view:
            if not detector and noise.random() < MISSED:
                continue
            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id, hypothesis.hypothesis.score = "person", 0.9
            if camera:
                dx, dy = person[0] - robot["x"], person[1] - robot["y"]
                c, s = math.cos(robot["a"]), math.sin(robot["a"])
                ahead, left = c * dx + s * dy - CAMERA_X, c * dy - s * dx
                c, s = math.cos(yaw), math.sin(yaw)
                ahead, left = c * ahead + s * left, c * left - s * ahead
                box = image_box(ahead, left, tall,
                                world["pitch"] + (noise.gauss(0, 0.005) if shake is None else shake), noise, focal,
                                0.04 if detector else 0.02)
                if detector and box:
                    pixels = (box[3] - box[1]) * DETECTORS[args.detector][1] / WIDTH
                    if not misses.setdefault((name, number), Misses()).found(pixels, noise, math.degrees(math.atan2(left, ahead))):
                        box = None
                if box:
                    detection = Detection2D(results=[hypothesis])
                    middle = detection.bbox.center.position
                    middle.x, middle.y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                    detection.bbox.size_x, detection.bbox.size_y = box[2] - box[0], box[3] - box[1]
                    array.detections.append(detection)
                    world["seen"].add(number)
            else:
                add(array, hypothesis, person)
        for number, other in [(None, p) for p in world["group"]] + ([] if camera else [
                (number, p) for number, p in enumerate(world["crowd"]) if not hidden(p, world["crowd"], robot)]):
            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id, hypothesis.hypothesis.score = "person", 0.9
            left = math.sin(math.atan2(other[1] - robot["y"], other[0] - robot["x"]) - robot["a"]) > 0
            covered = world["covered"][0] <= time.monotonic() < world["covered"][1]
            if noise.random() >= MISSED and not (left and covered):
                add(array, hypothesis, other)
                world["seen"].add(number)
        return array

    def lens_place():
        return {"x": robot["x"] + CAMERA_X * math.cos(robot["a"]), "y": robot["y"] + CAMERA_X * math.sin(robot["a"])} if camera else robot

    def unseen(person):
        """Whether somebody is outside every image, and if not, whether others hide them."""
        lens = lens_place()
        left = math.atan2(person[1] - lens["y"], person[0] - lens["x"]) - robot["a"]
        outside = camera and all(abs(math.remainder(left - yaw, 2 * math.pi)) > math.radians(args.view / 2) for _, yaw in sensors)
        return outside, not outside and hidden(person, world["crowd"], lens)

    def add(array, hypothesis, person):
        detection = Detection3D(results=[hypothesis])
        middle = detection.bbox.center.position
        middle.x, middle.y = person[0] + noise.gauss(0, 0.05), person[1] + noise.gauss(0, 0.05)
        array.detections.append(detection)

    period, ticks = 0.02, [0]

    def step():
        now = time.monotonic()
        if now - robot["commanded"] > 0.5:
            robot["v"] = robot["w"] = 0.0
        robot["a"] += robot["w"] * period
        robot["x"] += robot["v"] * math.cos(robot["a"]) * period
        robot["y"] += robot["v"] * math.sin(robot["a"]) * period
        stamp = node.get_clock().now().to_msg()
        body, lenses = TransformStamped(), [TransformStamped() for _ in sensors]
        for transform, parent, child in ((body, "odom", "base_link"),
                                         *((lens, "base_link", optical(name)) for lens, (name, _) in zip(lenses, sensors))):
            transform.header.stamp, transform.header.frame_id, transform.child_frame_id = stamp, parent, child
        body.transform.translation.x, body.transform.translation.y = robot["x"], robot["y"]
        body.transform.rotation.z, body.transform.rotation.w = math.sin(robot["a"] / 2), math.cos(robot["a"] / 2)
        for lens, (_, yaw) in zip(lenses, sensors):
            lens.transform.translation.x, lens.transform.translation.z = CAMERA_X, CAMERA_Z
            c, s = math.cos(yaw / 2) / 2, math.sin(yaw / 2) / 2
            q = lens.transform.rotation
            q.x, q.y, q.z, q.w = -c - s, c - s, s - c, c + s
        lidar = TransformStamped(child_frame_id="lidar")
        lidar.header.stamp, lidar.header.frame_id = stamp, "base_link"
        lidar.transform.translation.z, lidar.transform.rotation.w = LIDAR_Z, 1.0
        tf.sendTransform([body, *lenses, lidar])
        odom = Odometry(header=body.header, child_frame_id="base_link")
        odom.pose.pose.position.x, odom.pose.pose.position.y = robot["x"], robot["y"]
        odom.pose.pose.orientation = body.transform.rotation
        odom.twist.twist.linear.x, odom.twist.twist.angular.z = robot["v"], robot["w"]
        odometry.publish(odom)
        person = None
        if world["person"]:
            x, y, vx, vy, start = world["person"]
            person = x + vx * (now - start), y + vy * (now - start)
            distance = math.hypot(person[0] - robot["x"], person[1] - robot["y"])
            if distance < world["closest"]:
                world.update(closest=distance, speed=robot["v"], ahead=world["warned"] and now - world["warned"])
        if world["walk"]:
            walkers, start, (x0, y0, a0) = world["walk"]
            c, s = math.cos(a0), math.sin(a0)
            dx, dy, heading = robot["x"] - x0, robot["y"] - y0, robot["a"] - a0
            places = walkers.step(now - start - walkers.seconds, (c * dx + s * dy, c * dy - s * dx, robot["v"] * math.cos(heading),
                                                                  robot["v"] * math.sin(heading)), ticks[0] % 5 == 0)
            world["crowd"] = [(x0 + c * x - s * y, y0 + s * x + c * y) for x, y in places]
            for number, (x, y) in enumerate(world["crowd"]):
                distance = math.hypot(x - robot["x"], y - robot["y"])
                if distance < world["closest"]:
                    world.update(closest=distance, speed=robot["v"])
                if distance < CONTACT:
                    towards = robot["v"] * math.cos(math.atan2(y - robot["y"], x - robot["x"]) - robot["a"])
                    if towards > 0.1 and number not in world["why"]:
                        world["why"][number] = {
                            **why(world["history"], number), "speed": round(robot["v"], 2),
                            "left_deg": round(math.degrees(math.remainder(math.atan2(y - robot["y"], x - robot["x"]) - robot["a"], 2 * math.pi)))}
                    world["into"][number] = max(world["into"].get(number, 0.0), towards)
            if ticks[0] % 5 == 0:
                offs = [tracked(p) for p in world["crowd"]]
                world["history"].append([(number in world["seen"], round(math.dist(p, off[:2]), 2) if off else 99.0, *unseen(p))
                                         for number, (p, off) in enumerate(zip(world["crowd"], offs))])
                world["seen"] = set()
            if ticks[0] % 25 == 0:
                world["trace"].append([round(v, 2) for v in (now - start, robot["x"], robot["y"], robot["a"], robot["v"], *(v for p in world["crowd"] for v in p))])
        for thing in world["things"]:
            world["thing"] = min(world["thing"], math.hypot(thing[0] - robot["x"], thing[1] - robot["y"]) - THING / 2)
        world["motion"].append((round(now, 2), round(robot["x"], 3), round(robot["v"], 3), round(robot["w"], 3)))
        if ticks[0] % 5 == 0:
            for number, (name, yaw) in enumerate(sensors):
                covered = number == args.cover and world["covered"][0] <= now < world["covered"][1]
                array = sense(stamp, None if covered else person, name, yaw)
                if photos:
                    undone[(name, stamp.sec, stamp.nanosec)] = array
                    while len(undone) > 100:
                        del undone[next(iter(undone))]  # left out by the detector
                    image = Image(width=640, height=480, step=640 * 3, encoding="rgb8", 
                                  data=bytes(640 * 480 * 3) if covered else photos[ticks[0] // 5 % len(photos)])
                    image.header.stamp, image.header.frame_id = stamp, optical(name)
                    photographs[name].publish(image)
                elif detector:
                    detector.add(name, now + ARRIVES, array)
                else:
                    waiting.append((now + DELAY, name, array))
            if clouds:
                points = cloud(robot, world["walls"], ([person] if person else []) + world["crowd"], world["covered"][0] <= now < world["covered"][1],
                               things=world["things"], beside=1e6 if args.open else half)
                message = PointCloud2(height=1, width=len(points), point_step=12, row_step=12 * len(points), data=points.tobytes())
                message.header.stamp, message.header.frame_id = stamp, "lidar"
                message.fields = [PointField(name=n, offset=4 * k, datatype=PointField.FLOAT32, count=1) for k, n in enumerate("xyz")]
                clouds.publish(message)
            if person:
                world["trace"].append([round(v, 2) for v in (
                    robot["x"], robot["y"], robot["a"], robot["v"], *person, *tracked(person))])
            for name in calibration if camera else ():
                info = CameraInfo(width=WIDTH, height=HEIGHT, distortion_model="plumb_bob", d=[0.0] * 5)
                info.header.stamp, info.header.frame_id = stamp, optical(name)
                info.k = [focal, 0.0, WIDTH / 2, 0.0, focal, HEIGHT / 2, 0.0, 0.0, 1.0]
                info.p = [focal, 0.0, WIDTH / 2, 0.0, 0.0, focal, HEIGHT / 2, 0.0, 0.0, 0.0, 1.0, 0.0]
                calibration[name].publish(info)
        if detector and not photos:
            waiting.extend(detector.results(now))
        while waiting and waiting[0][0] <= now:
            _, name, array = waiting.pop(0)
            detections[name].publish(array)
        ticks[0] += 1

    node.create_timer(period, step)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    def wait(condition, seconds):
        end = time.monotonic() + seconds
        while not condition() and time.monotonic() < end:
            time.sleep(0.01)
        return condition()

    settings = (HERE / "nav2.yaml").read_text()
    settings = settings.replace('::TracksLayer"}', f'::TracksLayer", max_age: {args.max_age}{args.layer and ', ' + args.layer}}}')
    if args.sensor == "none":
        settings = settings.replace("[tracks_layer, inflation_layer]", "[inflation_layer]")
    if args.layers != "tracks":
        settings = settings.replace("[tracks_layer, inflation_layer]", f"[obstacle_layer, {'tracks_layer, ' * (args.layers == 'both')}inflation_layer]")
    settings = settings.replace("vx_max: 0.8", f"vx_max: {args.speed}")
    if args.no_reverse:
        settings = settings.replace("vx_min: -0.35", "vx_min: 0.0")
    if args.no_ground:
        settings = settings.replace("observation_sources: points ground", "observation_sources: points")
    if args.local_only:
        local, planner = settings.split("planner_server:")
        settings = local + "planner_server:" + planner.replace("tracks_layer, inflation_layer]", "inflation_layer]")
    share = Path(f"/opt/ros/{distro}/lib")
    processes, runs = [], []
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as parameters, open(args.log, "w") as log:
        parameters.write(settings)
        parameters.flush()

        def start(*command):
            if args.cpus:
                command = ("taskset", "-c", f"0-{args.cpus - 1}", *command)
            processes.append(subprocess.Popen(command, stdout=log, stderr=log))

        try:
            start(sys.executable, "-m", "robot_perception_ros.tracker_node", "--ros-args",
                  "-p", f"engine_executable:={args.engine}", "-p", f"mode:={'camera_only' if camera else 'lidar_only'}", "-p", f"max_age:={args.max_age}",
                  "-p", f"stop_when_blind:={str(args.stop_when_blind and not args.cloud).lower()}",
                  *(("-p", f"cameras:={json.dumps(names)}") if camera and names else ()))
            if args.cloud:
                # It passes the detections on only with stop_when_blind.
                start(sys.executable, "-m", "robot_perception_ros.lidar_check_node", "--ros-args",
                      "-p", f"stop_when_blind:={str(args.stop_when_blind).lower()}")
            if photos:
                start("nice", "-n", str(args.nice), sys.executable, "-m", "robot_perception_ros.detector_node", "--ros-args",
                      "-r", "__ns:=/load", "-p", f"model:={args.network}", "-p", f"threads:={args.threads}",
                      *(("-p", "check_images:=false", *(part for name, _ in sensors for part in (
                          "-r", f"{name}detections:={name}detections_in"))) if args.own_detector else
                        ("-p", f"stop_when_blind:={str(args.stop_when_blind).lower()}")),
                      *(("-p", f"cameras:={json.dumps(names)}") if names else ()))
            if photos and args.own_detector:
                start(sys.executable, "-m", "robot_perception_ros.image_check_node", "--ros-args", "-r", "__ns:=/load",
                      "-p", f"stop_when_blind:={str(args.stop_when_blind).lower()}",
                      *(("-p", f"cameras:={json.dumps(names)}") if names else ()))
            start(sys.executable, "-m", "robot_perception_ros.approach_node", "--ros-args", "-p", f"max_age:={args.max_age + 0.3}")
            for server in ("controller", "planner"):
                start(str(share / f"nav2_{server}/{server}_server"), "--ros-args", "--params-file", parameters.name)
            servers = ["controller_server", "planner_server"]
            if args.tree is not None:
                servers += ["behavior_server", "bt_navigator"]
                start(str(share / "nav2_behaviors/behavior_server"), "--ros-args", "--params-file", parameters.name)
                start(str(share / "nav2_bt_navigator/bt_navigator"), "--ros-args", "--params-file", parameters.name)
            time.sleep(2)
            start(str(share / "nav2_lifecycle_manager/lifecycle_manager"), "--ros-args", "-p", "autostart:=true",
                  "-p", f"node_names:=[{', '.join(servers)}]")
            follow = ActionClient(node, FollowPath, "follow_path")
            plan = ActionClient(node, ComputePathToPose, "compute_path_to_pose")
            navigate = ActionClient(node, NavigateToPose, "navigate_to_pose")
            if not all(client.wait_for_server(20) for client in (follow, plan, *([navigate] if args.tree is not None else []))):
                sys.exit("Nav2 did not start; see --log")

            def call(client, goal, seconds):
                """Handle of an accepted goal, or None."""
                sent = client.send_goal_async(goal)
                return sent.result() if wait(sent.done, seconds) and sent.result().accepted else None

            def drive(goal, seconds):
                """Goes to `goal` with a new path every second; whether it arrived."""
                end, driving, result = time.monotonic() + seconds, None, None
                while args.tree is not None and time.monotonic() < end:
                    # As a program that gives the robot its tasks would: once more when it failed.
                    driving = call(navigate, NavigateToPose.Goal(pose=goal, behavior_tree=args.tree and str(Path(args.tree).resolve())), 5)
                    result = driving and driving.get_result_async()
                    if result and wait(result.done, end - time.monotonic()):
                        if result.result().status == 4:
                            return True
                        world["failed"].append(round(time.monotonic(), 2))
                    wait(lambda: False, 1)
                while time.monotonic() < end:
                    again = time.monotonic() + 1.0
                    planning = call(plan, ComputePathToPose.Goal(goal=goal, planner_id="GridBased"), 2)
                    planned = planning and planning.get_result_async()
                    # Without a new path the robot goes on with the last one.
                    if planned and wait(planned.done, 2) and planned.result().status == 4:
                        if result and result.done() and result.result().status == 4:
                            return True
                        driving = call(follow, FollowPath.Goal(
                            path=planned.result().result.path, controller_id="FollowPath",
                            goal_checker_id="goal_checker"), 2) or driving
                        result = driving and driving.get_result_async()
                    if wait(lambda: (result and result.done()) or time.monotonic() > again, 2) and result \
                            and result.done() and result.result().status == 4:
                        return True
                    wait(lambda: time.monotonic() > again, 2)
                if driving:
                    driving.cancel_goal_async()
                return False

            time.sleep(3)
            for values in times.values():
                values.clear()
            rng = random.Random(args.seed)
            for number in range(args.runs):
                kind = args.kinds[number % len(args.kinds)] if args.cover is None else "beside"
                x, y, vx, vy = scenario(kind, rng)
                misses.clear()
                world.update(tall=rng.gauss(1.7, 0.1), pitch=rng.gauss(0, 0.01), closest=math.inf, trace=[],
                             warned=None, ahead=None)
                x0, y0, c, s = robot["x"], robot["y"], math.cos(robot["a"]), math.sin(robot["a"])
                goal = PoseStamped()
                goal.header.frame_id = "odom"
                goal.pose.position.x, goal.pose.position.y = x0 + 8 * c, y0 + 8 * s
                goal.pose.orientation.z, goal.pose.orientation.w = math.sin(robot["a"] / 2), math.cos(robot["a"] / 2)
                world["person"] = (x0 + c * x - s * y, y0 + s * x + c * y, c * vx - s * vy, s * vx + c * vy,
                                   time.monotonic())
                world["walls"] = x0, y0, robot["a"]
                world["things"] = [(x0 + c * a - s * b, y0 + s * a + c * b) for a, b in (
                    (rng.uniform(2, 7), rng.choice((-1, 1)) * rng.uniform(0.7, 1.5)) for _ in range(args.things))]
                world["thing"] = math.inf
                if args.people:
                    kind, world["person"] = "crowd", None
                    world["talls"] = [noise.gauss(1.7, 0.1) for _ in range(args.people)]
                    world["into"], world["why"], world["history"], world["walk"] = {}, {}, [], (
                        Walkers(crowd(args.people, half, rng), args.polite, half, random.Random(1000 * args.seed + number)), time.monotonic(), world["walls"])
                if args.cloud and args.cover is not None:
                    world["person"] = None
                elif args.cover is not None and not camera:  # the person on the right
                    world["person"] = (*(x0 + c * x + s * abs(y), y0 + s * x - c * abs(y)), 0.0, 0.0, time.monotonic())
                    # Those of the last run stay: gone at once, they would look like covered ones.
                    world["group"] = world["group"][-4:] + [(x0 + c * a - s * b, y0 + s * a + c * b) for a, b in ((2, 3), (4, 4), (6, 3), (8, 4))]
                time.sleep(0.8)
                began = time.monotonic()
                world["motion"], world["failed"] = [], []
                if args.cover is not None:
                    world["covered"] = (began + COVERED[0], began + COVERED[0] + args.covered)
                arrived = drive(goal, 40 + (args.covered if args.cover is not None else 0))
                runs.append({"kind": kind, "closest_m": round(min(world["closest"], 99.0), 3), "speed": round(world["speed"], 2),
                             "arrived": arrived, "warned_s": world["ahead"] and round(world["ahead"], 1),
                             "seconds": round(time.monotonic() - began, 1), "tall": round(world["tall"], 2),
                             "pitch": round(world["pitch"], 4), "trace": world["trace"]})
                if args.people:
                    into = [towards > 0.1 for towards in world["into"].values()]
                    runs[-1].update(people=args.people, drove_into=sum(into), walked_into=len(into) - sum(into),
                                    why=list(world["why"].values()),
                                    stood_s=round(period * sum(abs(v) < 0.05 for _, _, v, _ in list(world["motion"])), 1))
                    world["walk"], world["crowd"] = None, []
                if args.things:
                    runs[-1]["thing_m"] = round(world["thing"], 2)
                if args.cover is not None:
                    runs[-1].update(covered=world["covered"], motion=list(world["motion"]))
                    runs[-1]["stood_after_s_m_for_s_drove_after_s"] = stop(runs[-1])
                    runs[-1]["blind_m_deg"] = moved_blind(runs[-1])
                    if args.tree is not None:
                        runs[-1]["failed_after_s"] = [round(t - began - COVERED[0], 1) for t in world["failed"]]
                print({k: v for k, v in runs[-1].items() if k not in ("trace", "motion", "covered")}, flush=True)
                world["person"] = None
                time.sleep(2.5)  # until the tracks of this person are gone
        finally:
            for process in processes:
                process.terminate()
            for process in processes:
                try:
                    process.wait(5)
                except subprocess.TimeoutExpired:
                    process.kill()
    if args.json:
        args.json.write_text(json.dumps({"sensor": args.sensor, "ros": distro, "seed": args.seed, "view": args.view,
                                         "detector": args.detector, "times": times, "needed": world["needed"], "runs": runs}))
    print(f"{args.sensor}{f' with {args.detector}' if args.detector else ''}, {distro}\n{summary(runs)}\n"
          "ms, median / 95 % / largest: "
          f"boxes {spread(times['boxes'])} old and from each camera {spread(times['looks'])} apart, tracks {spread(times['tracks'])} old, commands {spread(times['commands'])} apart\n"
          f"max_age {args.max_age:g} s, the tracker says it has to be {world['needed'][-1][1] if world['needed'] else '-'} s",
          flush=True)
    os._exit(0)  # rclpy's threads do not matter any more


if __name__ == "__main__":
    main()
