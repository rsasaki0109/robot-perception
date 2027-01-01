#!/usr/bin/env python3
r"""Measures how well YOLOX finds people at the edge of a wide image.

A rectified image stretches what is far from its middle: at 55 degrees people
come out 1.7 times as wide for their height. Here people from usual images
are put to that place of a wide image, by calculation, exactly as a camera that
looks past them would show them, all with the same height in the network's
input. Beyond the usual image everything is grey. Blur and darkness at the edge
of a real wide lens are not included.

Who is there comes from a larger network (detect_yolox.py), so people whom that
one misses are not counted. Only people who are whole and stand free are taken.

usage: detect_yolox.py --model yolox_l.onnx --image-dir IMAGES --out BOXES --score 0.6
       wide_lens.py --image-dir IMAGES --boxes BOXES --camera FX CX CY --model yolox_tiny.onnx
"""

import argparse
import math
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ros2" / "robot_perception_ros"))

FINE = 4  # so many times finer is an image drawn before it gets its size


def free(boxes, size, edge=6):
    """Those of the boxes of people that nothing cuts or hides."""
    kept = []
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        if x0 < edge or y0 < edge or x1 > size[0] - edge or y1 > size[1] - edge or x1 - x0 > 0.65 * (y1 - y0):
            continue
        shared = [max(min(x1, b[2]) - max(x0, b[0]), 0) * max(min(y1, b[3]) - max(y0, b[1]), 0)
                  for j, b in enumerate(boxes) if j != i]
        if max(shared, default=0) < 0.15 * (x1 - x0) * (y1 - y0):
            kept.append((x0, y0, x1, y1))
    return kept


def place(box, camera, degrees, height, side, view, stretch=True):
    """(3 x 3 matrix from the usual to the wide image, box there) for a person `degrees` from the middle of an image
    `side` pixels wide that shows `view` degrees, `height` pixels high. Without stretch: only moved there and scaled."""
    f, cx, cy = camera
    x0, y0, x1, y1 = box
    to, now = math.radians(degrees), math.atan2((x0 + x1) / 2 - cx, f)
    turned = (to if stretch else 0.0) - now
    c, s = math.cos(turned), math.sin(turned)
    ray = np.array([[1 / f, 0, -cx / f], [0, 1 / f, -cy / f], [0, 0, 1.0]])
    turn = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ ray

    def edges(matrix):
        x, y = (x0 + x1) / 2, (y0 + y1) / 2
        points = [matrix @ (*p, 1.0) for p in ((x0, y), (x, y0), (x1, y), (x, y1))]
        return [points[k][k % 2] / points[k][2] for k in range(4)]

    flat = edges(turn)
    zoom = height / (flat[3] - flat[1])
    middle = side / 2 + side / 2 / math.tan(math.radians(view / 2)) * math.tan(to) - zoom * (flat[0] + flat[2]) / 2
    top = min(max(side * 0.375 + zoom * flat[1], 2.0), side * 0.75 - 2 - height)  # the image is 4:3
    matrix = np.array([[zoom, 0, middle], [0, zoom, top - zoom * flat[1]], [0, 0, 1.0]]) @ turn
    x0, y0, x1, y1 = edges(matrix)
    return matrix, (max(x0, 0.0), y0, min(x1, side), y1)


def draw(image, matrix, side, box_scale):
    """The wide image on a grey square, as the network gets it."""
    from PIL import Image

    shrink = min(1.0, FINE * box_scale * 1.3)
    if shrink < 0.9:
        size = round(image.width * shrink), round(image.height * shrink)
        matrix = matrix @ np.diag([image.width / size[0], image.height / size[1], 1.0])
        image = image.resize(size, Image.BOX)
    back = np.linalg.inv(np.diag([FINE, FINE, 1.0]) @ matrix)
    size = side * FINE, side * 3 // 4 * FINE
    # Nothing from behind the camera.
    ahead = back[2, 0] * np.arange(size[0])[None] + back[2, 1] * np.arange(size[1])[:, None] + back[2, 2]
    back = back / back[2, 2]
    seen = image.transform(size, Image.PERSPECTIVE, back.ravel()[:8].tolist(), Image.BILINEAR, fillcolor=(114, 114, 114))
    pixels = np.array(seen)
    pixels[ahead <= 0] = 114
    square = Image.new("RGB", (side, side), (114, 114, 114))
    square.paste(Image.fromarray(pixels).resize((side, side * 3 // 4), Image.BOX))
    return np.asarray(square)


def overlap(a, b):
    both = max(min(a[2], b[2]) - max(a[0], b[0]), 0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0)
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def _init(model, score):
    global DETECTOR
    from robot_perception_ros.yolox import Detector

    DETECTOR = Detector(model, score, threads=1, classes=(0,))


def look(path, box, camera, cases, view, stretch):
    """For each (degrees, height): whether the person is found, or None if too small in the usual image."""
    from PIL import Image

    image, side, found = Image.open(path).convert("RGB"), DETECTOR.size[0], []
    for degrees, height in cases:
        if box[3] - box[1] < height:
            found.append(None)
            continue
        matrix, there = place(box, camera, degrees, height, side, view, stretch)
        square = draw(image, matrix, side, height / (box[3] - box[1]))
        found.append(any(overlap(there, b) > 0.45 for _, b, _ in DETECTOR(square)))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image-dir", type=Path, required=True, help="rectified images")
    parser.add_argument("--boxes", type=Path, required=True, help="detect_yolox.py's --out for them")
    parser.add_argument("--camera", type=float, nargs=3, required=True, metavar=("FX", "CX", "CY"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--score", type=float, default=0.3)
    parser.add_argument("--view", type=float, default=120.0, help="of the wide image, degrees")
    parser.add_argument("--degrees", type=float, nargs="+", default=[0, 30, 45, 50, 55, 58])
    parser.add_argument("--heights", type=float, nargs="+", default=[28, 40, 56, 90, 150], help="in the network's input")
    parser.add_argument("--people", type=int, default=400, help="at most so many")
    parser.add_argument("--no-stretch", action="store_true", help="for comparison: at the same place, not stretched")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    from PIL import Image

    people, images = [], {}
    for path in sorted(p for p in args.image_dir.iterdir() if p.suffix in (".png", ".jpg")):
        number = int(re.findall(r"[0-9]+", path.stem)[-1])
        if number in images:  # the boxes of one have overwritten those of the other
            sys.exit(f"{images[number].name} and {path.name} have the same number: rename one and detect again")
        images[number] = path
        lines = (args.boxes / f"{number:06d}.txt").read_text().splitlines()
        boxes = [tuple(map(float, line.split()[4:8])) for line in lines if line.startswith("Pedestrian")]
        people += [(path, box) for box in free(boxes, Image.open(path).size) if box[3] - box[1] >= max(args.heights)]
    people = random.Random(1).sample(people, min(args.people, len(people)))
    cases = [(degrees, height) for height in args.heights for degrees in args.degrees]
    with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(args.model, args.score)) as pool:
        jobs = [pool.submit(look, path, box, args.camera, [(d * (-1) ** k, h) for d, h in cases], args.view, not args.no_stretch)
                for k, (path, box) in enumerate(people)]
        found = [job.result() for job in jobs]
    print(f"{len(people)} people, found of them:\n\n| height | " + " | ".join(f"{d:g} degrees" for d in args.degrees) + " |")
    print("| --- |" + " --- |" * len(args.degrees))
    for height in args.heights:
        row = [[f[k] for f in found] for k, case in enumerate(cases) if case[1] == height]
        print(f"| {height:g} px | " + " | ".join(f"{100 * sum(r) / max(len(r), 1):.0f} %" for r in row) + " |")


if __name__ == "__main__":
    main()
