#!/usr/bin/env python3
r"""Renders the README's camera animation: people followed in space from the
images of one camera, without a LiDAR.

Above the image with what the tracks say, drawn back into it; below the same
scene as the robot has it. For --cover the image is black and its detections are
left out. The costmap is drawn with the formulas of the Nav2 layer.

Input: a directory of scripts/camera/measure_kitti.py (KITTI tracking,
CC BY-NC-SA 3.0) and the images. Requires NumPy, Pillow and Inter (fonts-inter).

The README's animation was produced, after the commands in measure_kitti.py, with:

    python3 scripts/hero/render_camera.py out/0019 kitti/training/image_02/0019 assets/camera.webp --start 165
"""

import argparse
import json
import math
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "camera"))

from measure_kitti import records, stream, write  # noqa: E402
from render_fault import font  # noqa: E402
from render_perception import ACCENT, BACKGROUND, GOOD, INK, MUTED, WARNING, color_of, costmap, ramp  # noqa: E402

W, TOP, PICTURE, BELOW, FOOT, SCALE = 960, 84, 290, 262, 40, 2
H = TOP + PICTURE + BELOW + FOOT
UNDERSTAND, AVOID, COVER, UNCOVER, END = 1.6, 4.4, 7.2, 8.7, 11.2
STEPS = (
    (0.0, "See", "One camera. No LiDAR"),
    (UNDERSTAND, "Understand", "Who is there, how far away, and where they are going"),
    (AVOID, "Avoid", "Where the robot should not drive, now and next"),
    (COVER, "Doubt", "The camera is covered. It notices, and remembers"),
    (UNCOVER, "Recover", "The view is back, and most people keep their identity"),
)
GROUND, HOLD_S = -1.73, 1.2
CIRCLE = np.array([[math.cos(a), math.sin(a)] for a in np.linspace(0, 2 * math.pi, 37)])


class View:
    """A pinhole camera at `pose` (camera to world, optical axes) over a part of the canvas."""

    def __init__(self, pose, focal, middle, size):
        self.inverse, self.pose = np.linalg.inv(pose), pose
        self.focal, self.middle, self.size = focal, middle, size

    def project(self, points):
        p = np.asarray(points, float).reshape(-1, 3) @ self.inverse[:3, :3].T + self.inverse[:3, 3]
        depth = np.maximum(p[:, 2], 1e-3)
        return p[:, :2] / depth[:, None] * self.focal + self.middle, p[:, 2]

    def ground(self, origin, normal, step):
        """Where the rays of every `step`th pixel meet a plane; nan above the horizon."""
        u, v = np.meshgrid(np.arange(0, self.size[0], step) + step / 2, np.arange(0, self.size[1], step) + step / 2)
        rays = np.stack([(u - self.middle[0]) / self.focal, (v - self.middle[1]) / self.focal, np.ones_like(u)], -1)
        rays = rays @ self.pose[:3, :3].T
        with np.errstate(divide="ignore", invalid="ignore"):
            reach = ((origin - self.pose[:3, 3]) @ normal) / (rays @ normal)
        reach[~((reach > 0) & (reach < 45))] = np.nan
        return self.pose[:3, 3] + reach[..., None] * rays


def look(eye, target):
    """Pose of a camera at `eye` that looks at `target`."""
    ahead = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(ahead, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([right, np.cross(ahead, right), ahead], 1)
    pose[:3, 3] = eye
    return pose


class Scene:
    def __init__(self, args):
        setup = json.loads((args.converted / "setup.json").read_text())
        poses = {p["timestamp_ns"]: np.array(p["transform"]).reshape(4, 4) for p in setup["poses"]}
        images = records(args.converted / "inputs.jsonl")
        self.numbers = [image["sequence"] for image in images]
        start = images[self.numbers.index(args.start)]["event_time_ns"]
        self.clock = [(image["event_time_ns"] - start) * 1e-9 for image in images]
        for t, image in zip(self.clock, images):
            if COVER <= t < UNCOVER:
                image["detections"] = []
        with tempfile.TemporaryDirectory() as folder:
            inputs, tracks = Path(folder) / "inputs.jsonl", Path(folder) / "tracks.jsonl"
            write(inputs, images)
            stream(args.binary, args.converted / "setup.json", inputs, tracks)
            frames = {f["timestamp_ns"]: f for f in records(tracks) if f["type"] == "lidar_frame"}
        self.frames = [frames[image["event_time_ns"]] for image in images]
        self.poses = [poses[image["event_time_ns"]] for image in images]
        self.camera = np.array(setup["camera_to_reference"]).reshape(4, 4)
        self.lens = setup["intrinsics"]
        self.images = args.images
        self.shown = [i for i, t in enumerate(self.clock) if 0 <= t <= END]

    def tracks(self, i):
        """Confirmed tracks in front of the camera, and while it is covered those that were."""
        covered = COVER <= self.clock[i] < UNCOVER
        states = ("confirmed", "lost") if covered else ("confirmed",)
        return [t for t in self.frames[i]["tracks"] if t["lifecycle"] in states]


def draw_people(draw, view, tracks, eye, known, covered, labels):
    def line(points, color, alpha, width):
        pixels, depth = view.project(points)
        for a, b, near in zip(pixels, pixels[1:], np.minimum(depth[:-1], depth[1:])):
            if near > 0.6:
                draw.line([tuple(a), tuple(b)], fill=(*color, int(255 * alpha)), width=width)

    texts = []
    for track in sorted(tracks, key=lambda t: -np.linalg.norm(np.array(t["position"][:2]) - eye[:2])):
        p, v = np.array(track["position"]), np.array(track["velocity"][:2])
        foot, color = p - [0, 0, 0.85], color_of(track["track_id"])
        distance = float(np.linalg.norm(p[:2] - eye[:2]))
        ring = lambda z, r: np.concatenate([foot[:2] + r * CIRCLE, np.full((37, 1), foot[2] + z)], 1)  # noqa: E731
        pixels, depth = view.project(ring(0, 0.38))
        if depth.min() < 0.6 or distance > 28:
            continue
        lost = covered and track["prediction_only"]
        if not lost:
            draw.polygon([tuple(q) for q in pixels], fill=(*color, int(90 * known)))
        line(ring(0, 0.38), color, known, 4)
        if lost:
            for z in (0.0, 1.7):
                circle = ring(z, 0.32)
                for k in range(0, 36, 2):
                    line(circle[k:k + 2], color, 1.0, 4)
            for k in (0, 9, 18, 27):
                line([ring(0, 0.32)[k], ring(1.7, 0.32)[k]], color, 0.5, 2)
        elif not labels:
            for z in np.linspace(0.12, 1.7, 9):
                line(ring(z, 0.24), color, 0.75 * known, 3)
        speed = float(np.hypot(*v))
        if speed >= 0.3:
            tip, u = foot[:2] + 1.5 * v, v / speed
            across = np.array([-u[1], u[0]])
            path = np.linspace(foot[:2] + 0.38 * u, tip, 10)
            line(np.concatenate([path, np.full((10, 1), foot[2])], 1), color, known, 5)
            head = np.array([[*q, foot[2]] for q in (tip + 0.3 * u, tip + 0.17 * across, tip - 0.17 * across)])
            pixels, depth = view.project(head)
            if depth.min() > 0.6:
                draw.polygon([tuple(q) for q in pixels], fill=(*color, int(245 * known)))
        if labels and distance < 14 and known > 0.5:
            (u0, v0), = view.project([foot + [0, 0, 1.98]])[0]
            covariance = np.array(track["covariance"]).reshape(6, 6)[:2, :2]
            to = (p[:2] - eye[:2]) / distance
            text = f"{distance:.0f} m ±{math.sqrt(to @ covariance @ to):.1f}"
            texts.append(((u0, v0), text, color))
    # The nearest first; a text that would cover another one is left out.
    taken = []
    for at, text, color in reversed(texts):
        x0, y0, x1, y1 = draw.textbbox(at, text, font=font(25, True), anchor="mm")
        box = (x0 - 8, y0 - 6, x1 + 8, y1 + 6)
        if box[0] < 0 or box[1] < 0 or box[2] > view.size[0] or any(
                box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in taken):
            continue
        taken.append(box)
        draw.rounded_rectangle(box, 7, fill=(9, 13, 24, 205))
        draw.text(at, text, font=font(25, True), fill=(*color, 255), anchor="mm")


def paint_cost(view, origin, normal, eye, tracks, step, reach=22.0):
    """Colour and opacity of the costmap on the ground, for every pixel of the view."""
    points = view.ground(origin, normal, step)
    x, y = np.nan_to_num(points[..., 0], nan=1e6), np.nan_to_num(points[..., 1], nan=1e6)
    cost = costmap(x, y, tracks) / 254.0
    away = np.hypot(x - eye[0], y - eye[1])
    color = np.stack([np.interp(cost, [0, 0.2, 0.75, 1], c)
                      for c in ([20, 90, 235, 255], [52, 60, 90, 70], [96, 170, 70, 80])], -1)
    opacity = np.clip(cost * 1.3, 0, 1) * np.clip((reach - away) / 3, 0, 1)
    return color.repeat(step, 0).repeat(step, 1), opacity.repeat(step, 0).repeat(step, 1)[..., None], points


def render(scene, i):
    t = scene.clock[i]
    known, plan, covered = ramp(t, UNDERSTAND), ramp(t, AVOID), COVER <= t < UNCOVER
    pose, tracks = scene.poses[i], scene.tracks(i)
    camera = pose @ scene.camera
    eye, normal = camera[:3, 3], pose[:3, 2]
    origin = pose[:3, 3] + GROUND * normal

    # The image.
    picture = Image.open(scene.images / f"{scene.numbers[i]:06d}.png").convert("RGB")
    zoom, size = W * SCALE / picture.width, (W * SCALE, PICTURE * SCALE)
    view = View(camera, scene.lens["fx"] * zoom, np.array([scene.lens["cx"], scene.lens["cy"]]) * zoom, size)
    canvas = np.asarray(picture.resize((size[0], round(picture.height * zoom)), Image.LANCZOS), float)[: size[1]]
    canvas = canvas * (1 - 0.22 * known)
    if covered:
        u, v = np.meshgrid(np.arange(size[0]), np.arange(size[1]))
        stripe = ((u + v) % 56 < 28)[..., None] * np.array(WARNING, float)
        canvas = 0.05 * canvas + 0.09 * stripe + 0.9 * BACKGROUND
    if plan > 0:
        color, opacity, _ = paint_cost(view, origin, normal, eye, tracks, 4)
        canvas = canvas * (1 - 0.42 * plan * opacity) + color * 0.42 * plan * opacity
    upper = overlay(canvas, view, tracks, eye, known, covered, labels=True)

    # The same from behind and above.
    heading = np.array([camera[0, 2], camera[1, 2], 0.0])
    heading /= np.linalg.norm(heading)
    side = np.cross(heading, [0, 0, 1.0])
    size = (W * SCALE, BELOW * SCALE)
    behind = origin - 6.0 * heading + [0, 0, 6.4] + (2.6 * math.sin(0.28 * t - 1.2)) * side
    view = View(look(behind, origin + 7.0 * heading), 1.42 * size[1], np.array([size[0] / 2, size[1] * 0.40]), size)
    color, opacity, points = paint_cost(view, origin, np.array([0, 0, 1.0]), eye, tracks, 2)
    flat = points[..., :2]
    fade = np.nan_to_num(np.clip(1.25 - np.linalg.norm(flat - eye[:2], axis=-1) / 26, 0, 1))
    line = np.nan_to_num(np.abs(flat / 2 - np.round(flat / 2)).min(-1) * 2, nan=1.0)
    grid = (np.clip(1 - line / 0.035, 0, 1) * fade * 0.2)[..., None] * np.array([120, 150, 200.0])
    ahead = (flat - eye[:2]) @ heading[:2]
    beside = np.abs((flat - eye[:2]) @ side[:2])
    wedge = np.nan_to_num((beside < ahead * 0.5 * scene.lens["image_width"] / scene.lens["fx"]) * fade)
    tint = np.array(WARNING if covered else (80, 130, 200), float)
    ground = grid + wedge[..., None] * tint * (0.16 if covered else 0.13)
    canvas = BACKGROUND + ground.repeat(2, 0).repeat(2, 1)
    canvas = canvas * (1 - 0.8 * plan * opacity) + color * 0.8 * plan * opacity
    lower = overlay(canvas, view, tracks if known > 0 else [], eye, known, covered, labels=False,
                    robot=(np.array([origin[0], origin[1], origin[2]]), heading, side))

    image = Image.new("RGB", (W, H), tuple(int(c) for c in BACKGROUND))
    image.paste(upper.resize((W, PICTURE), Image.LANCZOS), (0, TOP))
    image.paste(lower.resize((W, BELOW), Image.LANCZOS), (0, TOP + PICTURE))
    return titles(image, scene, i, t, tracks)


def overlay(canvas, view, tracks, eye, known, covered, labels, robot=None):
    image = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8)).convert("RGBA")
    layer = Image.new("RGBA", image.size)
    draw = ImageDraw.Draw(layer)
    if robot is not None:
        place, heading, side = robot
        shape = [place + a * heading + b * side for a, b in ((0.7, 0), (-0.5, 0.45), (-0.25, 0), (-0.5, -0.45))]
        draw.polygon([tuple(p) for p in view.project(shape)[0]], fill=(255, 255, 255, 245))
    if known > 0:
        draw_people(draw, view, tracks, eye, known, covered, labels)
    glow = Image.blend(Image.new("RGBA", image.size), layer.filter(ImageFilter.GaussianBlur(8)), 0.45)
    return Image.alpha_composite(Image.alpha_composite(image, glow), layer).convert("RGB")


def titles(image, scene, i, t, tracks):
    draw = ImageDraw.Draw(image, "RGBA")
    now = max(k for k, step in enumerate(STEPS) if t >= step[0])
    alpha = int(255 * ramp(t, STEPS[now][0], 0.25)) if now else 255
    draw.text((28, 9), STEPS[now][1], font=font(34, True), fill=(*INK, alpha))
    draw.text((29, 52), STEPS[now][2], font=font(17), fill=(*MUTED, alpha))
    if t >= UNDERSTAND:
        health = scene.frames[i]["health"]
        good = health["status"] == "ok"
        color = GOOD if good else WARNING
        text = "health ok" if good else f"health {health['status']}: {health['faults'][0]}"
        draw.text((W - 28, 17), text, font=font(17, True), fill=color, anchor="ra")
        draw.text((W - 28, 46), f"{len(tracks)} people", font=font(17), fill=MUTED, anchor="ra")
    gap, left = 10, 28
    width = (W - 2 * left - gap * (len(STEPS) - 1)) / len(STEPS)
    for k, (start, name, _) in enumerate(STEPS):
        end = STEPS[k + 1][0] if k + 1 < len(STEPS) else END
        x = left + k * (width + gap)
        draw.text((x, H - 34), name, font=font(13, True), fill=INK if k == now else MUTED)
        draw.rounded_rectangle([x, H - 14, x + width, H - 11], 2, fill=(70, 82, 104, 255))
        part = np.clip((t - start) / (end - start), 0, 1)
        if part > 0.01:
            draw.rounded_rectangle([x, H - 14, x + width * part, H - 11], 2,
                                   fill=(*(WARNING if k == 3 else ACCENT), 255))
    return image


def _init(args):
    global SCENE
    SCENE = Scene(args)


def _frame(i):
    return render(SCENE, i)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("converted", type=Path)
    parser.add_argument("images", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--start", type=int, required=True, help="first image shown")
    parser.add_argument("--binary", default="target/release/robot-perception")
    parser.add_argument("--quality", type=int, default=50)
    parser.add_argument("--stills", type=float, nargs="*", help="write only the frames at these seconds, as PNG")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    _init(args)
    if args.stills:
        for t in args.stills:
            i = min(SCENE.shown, key=lambda k: abs(SCENE.clock[k] - t))
            render(SCENE, i).save(args.out.with_name(f"{args.out.stem}_{t:g}.png"))
        return
    with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(args,)) as pool:
        frames = list(pool.map(_frame, SCENE.shown, chunksize=4))
    durations = [100] * (len(frames) - 1) + [int(1000 * HOLD_S)]
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=durations, loop=0,
                   quality=args.quality, method=4)
    ids = [{t["track_id"] for t in SCENE.tracks(k)} for k in
           (max(k for k in SCENE.shown if SCENE.clock[k] < COVER), next(k for k in SCENE.shown if SCENE.clock[k] >= UNCOVER + 1))]
    print(f"{len(frames)} frames, {args.out.stat().st_size / 1e6:.1f} MB; "
          f"{len(ids[0])} people before the cover, {len(ids[0] & ids[1])} of them 1 s after it")


if __name__ == "__main__":
    main()
