#!/usr/bin/env python3
r"""Renders a GIF of a LiDAR that is covered on its left for 2 s: the same
recording tracked without (left) and with (right) `--outage-hold-ms`.

A third run without the fault says who is who: a person keeps the id if their
detections after the fault belong to the same track as before it. There are no
labels, so mistakes of that run count as true.

Input: CrowdBot_v2 (CC BY 4.0, docs/datasets.md) converted with
scripts/crowdbot/convert_crowdbot.py, and the point clouds of the scans as
<lidar-dir>/<scan, five digits>.npy (map frame).

usage: render_fault.py <converted-dir> <lidar-dir> <out.gif> --first SCAN --fault SCAN
Requires NumPy, Pillow and ffmpeg.

The README's animation was produced with the command below. The piece is a typical one:
the same fault in 74 pieces of 10 s (60 drawn at random, the others around heading
errors) leaves 10 % of 566 people on the covered side their id without holding and 80 %
with it, one second after the fault.

    python3 scripts/hero/render_fault.py crowdbot/1203_18-43-36 lidar assets/blind_side.gif \
        --first 930 --fault 1090
"""

import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FAULT_S = 2.0
BEFORE_S, AFTER_S, HOLD_S = 1.5, 2.5, 2.0
VIEW_M = 11.0
SIZE, HEADER, TOP, FOOTER = 480, 74, 76, 46
FLAGS = (
    "--mode lidar_only --initial-velocity-variance 1 --accel-spectral-density 0.5 --max-association-distance-m 1.0 "
    "--recent-track-window-ns 0 --min-birth-distance-m 0.8 --max-speed-mps 4"
).split()
BACKGROUND, PANEL, INK, MUTED = (250, 250, 248), (255, 255, 255), (28, 32, 38), (105, 112, 122)
POINT, COVER, OTHER = (176, 182, 190), (255, 236, 214), (168, 176, 186)
SAME, CHANGED, WARNING = (22, 110, 190), (208, 52, 44), (176, 92, 0)


def font(size, bold=False):
    for name in (("Inter-Bold.otf" if bold else "Inter-Regular.otf"), "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def replay(binary, setup, records, extra):
    with tempfile.TemporaryDirectory() as directory:
        d = Path(directory)
        (d / "in").write_text("".join(json.dumps(r) + "\n" for r in records))
        command = [binary, "replay", "--setup", setup, "--inputs", d / "in", "--output", d / "out"]
        subprocess.run([*command, "--diagnostics", d / "diag", *FLAGS, *extra], check=True, stdout=subprocess.DEVNULL)
        frames = [json.loads(line) for line in (d / "out").read_text().splitlines()]
    return {f["timestamp_ns"]: f for f in frames if f["type"] == "lidar_frame"}


def track_of(frame):
    """Detection index -> track id."""
    return {a["observation_index"]: a["track_id"] for a in frame["associations"] if a.get("track_id") is not None}


class Scene:
    def __init__(self, args):
        setup = args.converted / "setup.json"
        poses = json.loads(setup.read_text())["poses"]
        self.poses = {p["timestamp_ns"]: np.array(p["transform"]).reshape(4, 4) for p in poses}
        lines = (args.converted / "inputs.jsonl").read_text().splitlines()
        self.first, self.lidar = args.first, args.lidar
        records = [json.loads(line) for line in lines[args.first : args.fault + 120]]
        self.times = [r["event_time_ns"] for r in records]
        self.start = args.fault - args.first
        t0 = self.times[self.start]
        self.end = next(i for i, t in enumerate(self.times) if t - t0 >= FAULT_S * 1e9)
        # The detections are in the LiDAR frame, x forward and y to the left.
        covered, self.index = [], {}
        for i, r in enumerate(records):
            keep = [k for k, d in enumerate(r["detections"]) if not self.start <= i < self.end or d["position"][1] < 0]
            self.index[i] = keep
            covered.append({**r, "detections": [r["detections"][k] for k in keep]})
        self.free = replay(args.binary, setup, records, [])
        self.runs = [
            replay(args.binary, setup, covered, ["--outage-hold-ms", "0"]),
            replay(args.binary, setup, covered, []),
        ]
        self.people = self.hidden_people()
        self.before = [self.ids(run, range(self.start - 10, self.start)) for run in self.runs]

    def ids(self, run, scans):
        """Reference track -> (latest) id in this run."""
        result = {}
        for i in scans:
            free, own = track_of(self.free[self.times[i]]), track_of(run[self.times[i]])
            for k, original in enumerate(self.index[i]):
                if original in free and k in own:
                    result[free[original]] = own[k]
        return result

    def local(self, i, points):
        """Map points -> robot frame, x forward, y left."""
        pose = self.poses[self.times[i]]
        return (np.asarray(points, float).reshape(-1, 3) - pose[:3, 3]) @ pose[:3, :3]

    def hidden_people(self):
        """Confirmed tracks in the covered half of the picture at the start of the fault."""
        frame = self.free[self.times[self.start - 1]]
        tracks = [t for t in frame["tracks"] if t["lifecycle"] == "confirmed" and not t["prediction_only"]]
        at = self.local(self.start - 1, [t["position"] for t in tracks])
        return {t["track_id"] for t, p in zip(tracks, at) if 0 < p[1] < VIEW_M and abs(p[0]) < VIEW_M}

    def judge(self, panel, i):
        """People of the covered side seen again until scan `i`: reference -> kept?"""
        now = self.ids(self.runs[panel], range(self.end, i + 1))
        return {p: now[p] == self.before[panel].get(p) for p in self.people if p in now}


def draw_panel(scene, i, panel, points):
    image = Image.new("RGB", (SIZE, SIZE), PANEL)
    draw = ImageDraw.Draw(image)
    scale = SIZE / 2 / VIEW_M
    at = lambda p: (SIZE / 2 - p[1] * scale, SIZE / 2 - p[0] * scale)  # noqa: E731
    fault = scene.start <= i < scene.end
    if fault:
        draw.rectangle([0, 0, SIZE / 2, SIZE], fill=COVER)
        points = points[points[:, 1] < 0]
    for p in points:
        x, y = at(p)
        if 0 <= x < SIZE and 0 <= y < SIZE:
            image.putpixel((int(x), int(y)), POINT)
    if fault:
        draw.text((12, SIZE - 30), "LiDAR covered here", font=font(15, True), fill=WARNING)
    draw.polygon([(SIZE / 2, SIZE / 2 - 13), (SIZE / 2 - 8, SIZE / 2 + 9), (SIZE / 2 + 8, SIZE / 2 + 9)], fill=INK)

    frame = scene.runs[panel][scene.times[i]]
    judged = scene.judge(panel, i) if i >= scene.end else {}
    person = {own: ref for ref, own in scene.ids(scene.runs[panel], range(max(0, i - 10), i + 1)).items()}
    hidden = {own: ref for ref, own in scene.before[panel].items() if ref in scene.people}
    shown = [t for t in frame["tracks"] if t["lifecycle"] != "tentative"]
    for t, p in zip(shown, scene.local(i, [t["position"] for t in shown])):
        x, y = at(p)
        if not (6 < x < SIZE - 6 and 6 < y < SIZE - 6):
            continue
        ref = person.get(t["track_id"])
        predicted = t["prediction_only"]
        if i < scene.start:
            color = SAME if ref in scene.people else OTHER
        elif i < scene.end or predicted:
            color = SAME if t["track_id"] in hidden else OTHER
        else:
            color = {True: SAME, False: CHANGED}.get(judged.get(ref), OTHER)
        box = [x - 7, y - 7, x + 7, y + 7]
        if predicted:
            if color == OTHER:
                continue
            draw.ellipse(box, outline=color, width=2)
        else:
            draw.ellipse(box, fill=color)
        if color != OTHER:
            draw.text((x + 9, y - 9), str(t["track_id"] % 1000), font=font(13, True), fill=color, stroke_width=2, stroke_fill=PANEL)
    return image, frame["health"], judged


def render(scene, i, titles):
    path = scene.lidar / f"{scene.first + i:05d}.npy"
    points = scene.local(i, np.load(path, allow_pickle=False))
    near = points[np.hypot(points[:, 0], points[:, 1]) < VIEW_M]
    ground = np.percentile(near[:, 2], 5)
    points = points[(points[:, 2] > ground + 0.25) & (points[:, 2] < ground + 2.2)]
    gap = 16
    image = Image.new("RGB", (2 * SIZE + 3 * gap, HEADER + TOP + SIZE + FOOTER), BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.text((gap, 12), "One side of the LiDAR is covered for 2 s: who keeps their id?", font=font(23, True), fill=INK)
    since = (scene.times[i] - scene.times[scene.start]) * 1e-9
    phase = "all in view" if since < 0 else f"covered for {since:.1f} s" if i < scene.end else "all in view again"
    draw.text((gap, 44), f"{phase}", font=font(16), fill=WARNING if 0 <= since and i < scene.end else MUTED)
    for panel, title in enumerate(titles):
        left = gap + panel * (SIZE + gap)
        picture, health, judged = draw_panel(scene, i, panel, points)
        image.paste(picture, (left, HEADER + TOP))
        draw.rectangle([left - 1, HEADER + TOP - 1, left + SIZE, HEADER + TOP + SIZE], outline=(214, 218, 222))
        draw.text((left, HEADER + 2), title, font=font(17, True), fill=INK)
        if i >= scene.end:
            kept = sum(judged.values())
            text = f"{kept} of {len(judged)} people seen again keep their id"
            draw.text((left, HEADER + 28), text, font=font(16, True), fill=SAME if 2 * kept >= len(judged) else CHANGED)
        else:
            text = f"{len(scene.people)} people on the left"
            draw.text((left, HEADER + 28), text, font=font(16), fill=MUTED)
        bad = health["status"] != "ok"
        text = "health: " + health["status"] + (f" ({', '.join(health['faults'])})" if health["faults"] else "")
        draw.text((left, HEADER + 50), text, font=font(14), fill=WARNING if bad else MUTED)
    y = HEADER + TOP + SIZE + 15
    x = gap
    for color, filled, text in (
        (SAME, True, "same id as before"),
        (SAME, False, "predicted while hidden"),
        (CHANGED, True, "new or somebody else's id"),
        (OTHER, True, "never hidden, or came later"),
    ):
        draw.ellipse([x, y, x + 13, y + 13], fill=color if filled else None, outline=color, width=2)
        draw.text((x + 20, y - 2), text, font=font(14), fill=MUTED)
        x += 20 + draw.textlength(text, font=font(14)) + 26
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("converted", type=Path)
    parser.add_argument("lidar", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--first", type=int, required=True, help="first scan given to the tracker")
    parser.add_argument("--fault", type=int, required=True, help="first covered scan")
    parser.add_argument("--binary", default="target/release/robot-perception")
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--colors", type=int, default=48)
    parser.add_argument("--stills", type=Path, help="also write the frames as PNG into this directory")
    args = parser.parse_args()
    scene = Scene(args)
    t0, t1 = scene.times[scene.start], scene.times[scene.end]
    wanted = np.arange(t0 - BEFORE_S * 1e9, t1 + AFTER_S * 1e9, 1e9 / args.fps)
    scans = [int(np.argmin(np.abs(np.array(scene.times, float) - t))) for t in wanted]
    with tempfile.TemporaryDirectory() as directory:
        frames = args.stills or Path(directory)
        frames.mkdir(parents=True, exist_ok=True)
        for n, i in enumerate(scans):
            render(scene, i, ["Holding turned off (--outage-hold-ms 0)", "robot-perception, default"]).save(frames / f"{n:04d}.png")
        palette = f"tpad=stop_mode=clone:stop_duration={HOLD_S},split[a][b];[a]palettegen=max_colors={args.colors}[p];"
        source = ["-framerate", str(args.fps), "-i", str(frames / "%04d.png")]
        filters = palette + "[b][p]paletteuse=dither=none:diff_mode=rectangle"
        subprocess.run(["ffmpeg", "-v", "error", "-y", *source, "-vf", filters, str(args.out)], check=True)
    for panel, name in enumerate(("without", "with")):
        judged = scene.judge(panel, scans[-1])
        print(f"{name} holding tracks: {sum(judged.values())} of {len(judged)} keep their id ({len(scene.people)} hidden)")


if __name__ == "__main__":
    main()
