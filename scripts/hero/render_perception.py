#!/usr/bin/env python3
r"""Renders the README's opening animation: one recording of a robot in a crowd,
from the raw points to what the robot can act on.

1. the LiDAR points as they come;
2. the people in them, each with a colour (their id) and the way they go;
3. the costmap that robot_perception_nav2 makes of that;
4. the left half of the LiDAR is covered for 2 s (detections and points are
   removed): the health says so, and people there are held and found again.

Everything drawn is output of the tracker for this recording, but the
costmap, which is drawn with the formulas of the Nav2 layer (`costmap`).

Input: CrowdBot_v2 (CC BY 4.0, docs/datasets.md) converted with
scripts/crowdbot/convert_crowdbot.py, and the point clouds of the scans as
<lidar-dir>/<scan, five digits>.npy (map frame).

usage: render_perception.py <converted-dir> <lidar-dir> <out.webp> --first SCAN --start SCAN
Requires NumPy, Pillow and Inter (fonts-inter).

The README's animation was produced with:

    python3 scripts/hero/render_perception.py crowdbot/1203_18-43-36 lidar assets/perception.webp \
        --first 930 --start 1030 --quality 42
"""

import argparse
import colorsys
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from render_fault import font, replay

W, H, SCALE = 960, 540, 2
# Seconds at which the steps begin.
UNDERSTAND, AVOID, COVER, UNCOVER, END = 1.6, 4.0, 6.0, 8.0, 9.95
BACKGROUND = np.array([9, 13, 24], float)
INK, MUTED, ACCENT, WARNING, GOOD = (240, 244, 250), (140, 152, 172), (96, 205, 255), (255, 176, 66), (92, 214, 148)
STEPS = (
    (0.0, "See", "Raw LiDAR points, 20 times a second"),
    (UNDERSTAND, "Understand", "Who is there, and where they are going"),
    (AVOID, "Avoid", "Where the robot should not drive, now and next"),
    (COVER, "Doubt", "Half of the LiDAR is covered. It notices, and remembers"),
    (UNCOVER, "Recover", "The view is back, and so are the same people"),
)
HOLD_S = 1.2


def color_of(track_id):
    """A bright colour of its own for every id."""
    hue = (track_id * 0.61803398875) % 1.0
    return tuple(int(255 * c) for c in colorsys.hls_to_rgb(hue, 0.66, 0.85))


def ramp(t, start, length=0.5):
    return float(np.clip((t - start) / length, 0.0, 1.0))


class Camera:
    """Behind and above the robot, turning slowly."""

    def __init__(self, robot, heading, t):
        angle = heading + math.pi + math.radians(-26 + 5.0 * t)
        distance, height = 10.8 - 0.12 * t, 7.4
        ahead = np.array([math.cos(heading), math.sin(heading), 0.0])
        target = robot + 2.6 * ahead + [0, 0, 0.2]
        self.eye = target + [distance * math.cos(angle), distance * math.sin(angle), height]
        forward = target - self.eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        self.axes = np.stack([right, np.cross(right, forward), forward])
        self.focal = 0.98 * W * SCALE / 2 / math.tan(math.radians(33))

    def project(self, points):
        """World -> pixels and depth."""
        local = (np.asarray(points, float).reshape(-1, 3) - self.eye) @ self.axes.T
        depth = np.maximum(local[:, 2], 1e-3)
        x = W * SCALE / 2 + self.focal * local[:, 0] / depth
        y = H * SCALE * 0.52 - self.focal * local[:, 1] / depth
        return np.stack([x, y], 1), local[:, 2]

    def ground(self, z, step):
        """World x, y of every `step`th pixel on the plane at height z (nan above the horizon)."""
        x, y = np.meshgrid(np.arange(0, W * SCALE, step) + step / 2, np.arange(0, H * SCALE, step) + step / 2)
        rays = np.stack([(x - W * SCALE / 2) / self.focal, (H * SCALE * 0.52 - y) / self.focal, np.ones_like(x)], -1)
        rays = rays @ self.axes
        with np.errstate(divide="ignore", invalid="ignore"):
            reach = (z - self.eye[2]) / rays[..., 2]
        reach[~((reach > 0) & (reach < 60))] = np.nan
        return self.eye[0] + reach * rays[..., 0], self.eye[1] + reach * rays[..., 1]


def costmap(x, y, tracks, prediction_time=1.5, inscribed=0.25, inflation=0.7, scaling=3.0):
    """Cost at the points (x, y): robot_perception_nav2 with its defaults, then
    Nav2's inflation layer."""
    cost, nearest = np.zeros_like(x), np.full_like(x, np.inf)
    for t in tracks:
        p, v = np.array(t["position"][:2]), np.array(t["velocity"][:2])
        covariance = np.array(t["covariance"]).reshape(6, 6)
        p_var, v_var = max(covariance[0, 0], covariance[1, 1]), max(covariance[3, 3], covariance[4, 4])
        speed = float(np.hypot(*v))
        steps = min(100, math.ceil(speed * prediction_time / 0.175)) if speed >= 0.2 else 0
        for k in range(steps + 1):
            part = k / steps if steps else 0.0
            ahead = part * prediction_time
            radius = 0.35 + min(math.sqrt(p_var + ahead**2 * v_var), 0.5)
            away = np.hypot(x - p[0] - ahead * v[0], y - p[1] - ahead * v[1])
            if k == 0:
                nearest = np.minimum(nearest, away - radius)
            else:
                cost = np.where(away <= radius, np.maximum(cost, 200 * (1 - 0.75 * part)), cost)
    inflated = np.where(nearest <= inflation, 252 * np.exp(-scaling * np.maximum(nearest - inscribed, 0)), 0)
    return np.maximum(cost, np.where(nearest <= 0, 254, inflated))


class Scene:
    def __init__(self, args):
        setup = args.converted / "setup.json"
        poses = json.loads(setup.read_text())["poses"]
        self.poses = {p["timestamp_ns"]: np.array(p["transform"]).reshape(4, 4) for p in poses}
        lines = (args.converted / "inputs.jsonl").read_text().splitlines()
        records = [json.loads(line) for line in lines[args.first : args.start + 230]]
        self.times = [r["event_time_ns"] for r in records]
        self.lidar, self.first = args.lidar, args.first
        t0 = self.times[args.start - args.first]
        self.clock = [(t - t0) * 1e-9 for t in self.times]
        for t, r in zip(self.clock, records):
            if COVER <= t < UNCOVER:
                # LiDAR frame: x forward, y to the left.
                r["detections"] = [d for d in r["detections"] if d["position"][1] < 0]
        frames = replay(args.binary, setup, records, [])
        self.frames = [frames[t] for t in self.times]
        shown = [i for i, t in enumerate(self.clock) if 0 <= t <= END]
        self.shown = [i for i in shown if self.path(i).exists()]
        self.heading = self.smooth_heading()
        clouds = [np.load(self.path(i), allow_pickle=False)[:, :3] for i in self.shown]
        around = [c[np.hypot(*(c[:, :2] - self.robot(i)[:2]).T) < 8] for i, c in zip(self.shown, clouds)]
        self.floor = float(np.percentile(np.concatenate(around)[:, 2], 4))
        self.background = self.static(clouds)

    def path(self, i):
        return self.lidar / f"{self.first + i:05d}.npy"

    def robot(self, i):
        return self.poses[self.times[i]][:3, 3]

    def smooth_heading(self):
        yaw = np.unwrap([math.atan2(self.poses[t][1, 0], self.poses[t][0, 0]) for t in self.times])
        kernel = np.hanning(61) / np.hanning(61).sum()
        return np.convolve(np.pad(yaw, 30, mode="edge"), kernel, mode="valid")

    def static(self, clouds):
        """Voxels that are hit in many scans: walls, stalls and the ground."""
        count = {}
        for cloud in clouds[::3]:
            for key in set(map(tuple, np.floor(cloud / 0.12).astype(int).tolist())):
                count[key] = count.get(key, 0) + 1
        enough = 0.3 * len(clouds[::3])
        return (np.array([k for k, n in count.items() if n >= enough], float).reshape(-1, 3) + 0.5) * 0.12

    def tracks(self, i):
        return [t for t in self.frames[i]["tracks"] if t["lifecycle"] == "confirmed" or (
            t["lifecycle"] != "tentative" and t["prediction_only"] and t["track_id"] in self.held(i))]

    def held(self, i):
        """Tracks that were there when the LiDAR was covered."""
        if not COVER <= self.clock[i] < UNCOVER:
            return set()
        k = next(k for k, t in enumerate(self.clock) if t >= COVER) - 1
        return {t["track_id"] for t in self.frames[k]["tracks"] if t["lifecycle"] == "confirmed"}

    def left(self, i, points):
        """Which points are on the left of the robot."""
        pose = self.poses[self.times[i]]
        return ((np.asarray(points)[:, :3] - pose[:3, 3]) @ pose[:3, :3])[:, 1] > 0


def splat(canvas, pixels, depth, colors, size):
    """Adds points as small squares, dimmer far away."""
    good = (depth > 0.5) & (pixels[:, 0] >= 2) & (pixels[:, 0] < W * SCALE - 3) & (pixels[:, 1] >= 2) & (pixels[:, 1] < H * SCALE - 3)
    x, y = pixels[good].astype(int).T
    light = colors[good] * np.clip(15.0 / depth[good], 0.25, 1.35)[:, None]
    for dx in range(size):
        for dy in range(size):
            np.maximum.at(canvas, (y + dy, x + dx), light)


def render(scene, i):
    t = scene.clock[i]
    robot = scene.robot(i)
    camera = Camera(np.array([robot[0], robot[1], scene.floor]), scene.heading[i], t)
    known, plan = ramp(t, UNDERSTAND), ramp(t, AVOID) * (1.0 - 0.45 * ramp(t, COVER))
    covered = COVER <= t < UNCOVER
    tracks = scene.tracks(i)
    canvas = np.zeros((H * SCALE, W * SCALE, 3)) + BACKGROUND

    # The ground: a faint grid, the costmap, and the covered side.
    step = 2
    gx, gy = camera.ground(scene.floor, step)
    away = np.hypot(gx - robot[0], gy - robot[1])
    fade = np.nan_to_num(np.clip(1.2 - away / 16, 0, 1))
    line = np.nan_to_num(np.minimum(np.abs(gx / 2 - np.round(gx / 2)), np.abs(gy / 2 - np.round(gy / 2))) * 2, nan=1.0)
    layer = np.zeros((*gx.shape, 3))
    layer += (np.clip(1 - line / 0.03, 0, 1) * fade * 0.17)[..., None] * np.array([120, 150, 200.0])
    if plan > 0:
        reach = np.nan_to_num(np.clip((7.0 - np.maximum(np.abs(gx - robot[0]), np.abs(gy - robot[1]))) / 0.4, 0, 1))
        cost = np.nan_to_num(costmap(np.nan_to_num(gx, nan=1e6), np.nan_to_num(gy, nan=1e6), tracks)) / 254.0
        hot = np.stack([np.interp(cost, [0, 0.2, 0.75, 1], c) for c in ([20, 90, 235, 255], [52, 60, 90, 70], [96, 170, 70, 80])], -1)
        layer += (reach * plan * np.clip(0.16 + 0.72 * cost, 0, 0.8))[..., None] * hot
    if covered:
        pose = scene.poses[scene.times[i]]
        side = (gx - robot[0]) * pose[0, 1] + (gy - robot[1]) * pose[1, 1]
        stripe = 0.10 + 0.05 * (np.sin(6.0 * (np.nan_to_num(gx) + np.nan_to_num(gy))) > 0)
        layer += (np.nan_to_num(np.clip(side / 0.15, 0, 1)) * fade * stripe)[..., None] * np.array(WARNING, float)
    canvas += layer.repeat(step, 0).repeat(step, 1)

    # Points: the scenery of all scans, then this scan.
    cloud = np.load(scene.path(i), allow_pickle=False)[:, :3]
    if covered:
        cloud = cloud[~scene.left(i, cloud)]
    height = np.clip((scene.background[:, 2] - scene.floor) / 3.5, 0, 1)[:, None]
    pixels, depth = camera.project(scene.background)
    splat(canvas, pixels, depth, (0.20 + 0.12 * (1 - known)) * (np.array([90, 130, 200.0]) * (1 - height) + np.array([170, 150, 230.0]) * height), 2)
    height = np.clip((cloud[:, 2] - scene.floor) / 2.6, 0, 1)[:, None]
    raw = np.array([70, 150, 235.0]) * (1 - height) + np.array([190, 235, 255.0]) * height
    colors = raw * (1.0 - 0.52 * known)
    body = np.zeros(len(cloud), bool)
    if known > 0:
        upright = (cloud[:, 2] > scene.floor + 0.12) & (cloud[:, 2] < scene.floor + 2.1)
        for track in tracks:
            near = upright & (np.hypot(*(cloud[:, :2] - np.array(track["position"][:2])).T) < 0.5)
            colors[near] = (1 - known) * raw[near] + known * np.array(color_of(track["track_id"]), float)
            body |= near
    pixels, depth = camera.project(cloud)
    splat(canvas, pixels[~body], depth[~body], colors[~body], 2)
    splat(canvas, pixels[body], depth[body], colors[body], 4)

    image = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    overlay = Image.new("RGBA", image.size)
    draw = ImageDraw.Draw(overlay)
    circle = np.array([[math.cos(a), math.sin(a), 0] for a in np.linspace(0, 2 * math.pi, 41)])
    flat = lambda p, z=0.03: np.array([p[0], p[1], scene.floor + z])  # noqa: E731

    def path(points, color, alpha, width):
        pixels, depth = camera.project(points)
        for k in range(len(points) - 1):
            if min(depth[k], depth[k + 1]) > 0.5:
                a = int(255 * (alpha[k] if hasattr(alpha, "__len__") else alpha))
                draw.line([tuple(pixels[k]), tuple(pixels[k + 1])], fill=(*color, a), width=width)

    # The robot.
    yaw = math.atan2(scene.poses[scene.times[i]][1, 0], scene.poses[scene.times[i]][0, 0])
    turn = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    shape = np.array([[0.55, 0], [-0.35, 0.36], [-0.18, 0], [-0.35, -0.36]]) @ turn.T + robot[:2]
    pixels, _ = camera.project([flat(p, 0.06) for p in shape])
    draw.polygon([tuple(p) for p in pixels], fill=(255, 255, 255, 245))
    path(flat(robot) + 0.75 * circle, (255, 255, 255), 0.55, 3)

    if known > 0:
        history = {}
        for k in range(max(0, i - 40), i + 1, 2):
            for old in scene.frames[k]["tracks"]:
                history.setdefault(old["track_id"], []).append(old["position"][:2])
        for track in sorted(tracks, key=lambda t: -np.linalg.norm(np.array(t["position"]) - camera.eye)):
            p, v = np.array(track["position"][:2]), np.array(track["velocity"][:2])
            if np.hypot(*(p - robot[:2])) > 13:
                continue
            color, lost = color_of(track["track_id"]), track["prediction_only"] and covered
            trail = history.get(track["track_id"], [])
            if len(trail) > 1:
                path([flat(q) for q in trail], color, known * 0.5 * np.linspace(0.1, 1, len(trail)), 3)
            low, high = camera.project(flat(p) + 0.36 * circle)[0], camera.project(flat(p, 1.75) + 0.30 * circle)[0]
            if lost:
                for ring in (low, high):
                    for k in range(0, 40, 2):
                        draw.line([tuple(ring[k]), tuple(ring[k + 1])], fill=(*color, 255), width=4)
                for k in (0, 10, 20, 30):
                    draw.line([tuple(low[k]), tuple(high[k])], fill=(*color, 110), width=2)
            else:
                draw.polygon([tuple(q) for q in low], fill=(*color, int(70 * known)))
                draw.line([tuple(q) for q in low], fill=(*color, int(255 * known)), width=4)
            if np.hypot(*v) >= 0.25:
                end = p + 1.5 * v
                path([flat(p + a * 1.5 * v) for a in np.linspace(0, 1, 13)], color, known * np.linspace(1, 0.75, 13), 5)
                u = v / np.hypot(*v)
                n = np.array([-u[1], u[0]])
                tip = camera.project([flat(end + 0.26 * u), flat(end + 0.15 * n), flat(end - 0.15 * n)])[0]
                draw.polygon([tuple(q) for q in tip], fill=(*color, int(240 * known)))
    glow = overlay.filter(ImageFilter.GaussianBlur(9))
    image = Image.alpha_composite(image.convert("RGBA"), Image.blend(Image.new("RGBA", image.size), glow, 0.55))
    image = Image.alpha_composite(image, overlay).convert("RGB").resize((W, H), Image.LANCZOS)
    return titles(image, scene, i, t, tracks)


def titles(image, scene, i, t, tracks):
    shade = np.asarray(image, float)
    rows = np.arange(H)[:, None, None]
    dark = np.clip(1 - rows / 130, 0, 1) * 0.75 + np.clip((rows - H + 84) / 40, 0, 1) * 0.86
    image = Image.fromarray((shade * (1 - dark) + BACKGROUND * dark).astype(np.uint8))
    draw = ImageDraw.Draw(image, "RGBA")
    now = max(k for k, s in enumerate(STEPS) if t >= s[0])
    alpha = int(255 * ramp(t, STEPS[now][0], 0.25)) if now else 255
    draw.text((32, 24), STEPS[now][1], font=font(38, True), fill=(*INK, alpha))
    draw.text((33, 72), STEPS[now][2], font=font(18), fill=(*MUTED, alpha))

    if t >= UNDERSTAND:
        health = scene.frames[i]["health"]
        good = health["status"] == "ok"
        color = GOOD if good else WARNING
        lines = [("health", "ok" if good else health["status"], color)]
        if not good:
            lines += [("reason" if k == 0 else "", fault, color) for k, fault in enumerate(health["faults"])]
        lines.append(("people", str(len(tracks)), INK))
        width, y = 216, 26
        draw.rounded_rectangle([W - 32 - width, y, W - 32, y + 16 + 24 * len(lines)], 10, fill=(18, 26, 44, 225), outline=(*color, 150))
        for k, (name, value, tint) in enumerate(lines):
            draw.text((W - 32 - width + 14, y + 10 + 24 * k), name, font=font(14), fill=MUTED)
            draw.text((W - 32 - 14, y + 9 + 24 * k), value, font=font(15, True), fill=tint, anchor="ra")

    gap, left = 10, 32
    width = (W - 2 * left - gap * (len(STEPS) - 1)) / len(STEPS)
    for k, (start, name, _) in enumerate(STEPS):
        end = STEPS[k + 1][0] if k + 1 < len(STEPS) else END
        x = left + k * (width + gap)
        draw.text((x, H - 42), name, font=font(13, True), fill=INK if k == now else MUTED)
        draw.rounded_rectangle([x, H - 21, x + width, H - 18], 2, fill=(70, 82, 104, 255))
        part = np.clip((t - start) / (end - start), 0, 1)
        if part > 0.01:
            draw.rounded_rectangle([x, H - 21, x + width * part, H - 18], 2, fill=(*(WARNING if k == 3 else ACCENT), 255))
    return image


def _init(args):
    global SCENE
    SCENE = Scene(args)


def _frame(i):
    return render(SCENE, i)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("converted", type=Path)
    parser.add_argument("lidar", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--first", type=int, required=True, help="first scan given to the tracker")
    parser.add_argument("--start", type=int, required=True, help="first scan shown")
    parser.add_argument("--binary", default="target/release/robot-perception")
    parser.add_argument("--quality", type=int, default=60)
    parser.add_argument("--every", type=int, default=1, help="show every Nth scan")
    parser.add_argument("--stills", type=float, nargs="*", help="write only the frames at these seconds, as PNG")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    _init(args)
    if args.stills:
        for t in args.stills:
            i = min(SCENE.shown, key=lambda k: abs(SCENE.clock[k] - t))
            render(SCENE, i).save(args.out.with_name(f"{args.out.stem}_{t:g}.png"))
        return
    scans = SCENE.shown[:: args.every]
    with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(args,)) as pool:
        frames = list(pool.map(_frame, scans, chunksize=4))
    durations = [round(1000 * (SCENE.clock[b] - SCENE.clock[a])) for a, b in zip(scans, scans[1:])] + [int(1000 * HOLD_S)]
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=durations, loop=0,
                   quality=args.quality, method=4)
    before = {t["track_id"] for t in SCENE.tracks(max(k for k in SCENE.shown if SCENE.clock[k] < COVER))}
    after = {t["track_id"] for t in SCENE.tracks(scans[-1])}
    print(f"{len(frames)} frames, {args.out.stat().st_size / 1e6:.1f} MB; "
          f"{len(before)} people before the cover, {len(before & after)} of them at the end")


if __name__ == "__main__":
    main()
