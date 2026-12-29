#!/usr/bin/env python3
r"""Finds people (and vehicles) in images with YOLOX on the CPU, without PyTorch.

Writes one KITTI 2D detection file per image, <out>/<frame, six digits>.txt,
with the score last. The frame number is the last number in the image's name.

The weights are YOLOX's own ONNX exports (Apache-2.0):
    curl -LO https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_l.onnx

usage: detect_yolox.py --model yolox_l.onnx --image-dir IMAGES --out OUT [--jobs 4]
Requires numpy, Pillow and onnxruntime.
"""

import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

# The ROS 2 node for people in images uses the same code.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ros2" / "robot_perception_ros"))
from robot_perception_ros.yolox import Detector  # noqa: E402

# COCO class index -> KITTI class name.
KITTI = {0: "Pedestrian", 1: "Cyclist", 2: "Car", 3: "Cyclist", 5: "Truck", 7: "Truck"}


def _init(*settings):
    global DETECTOR
    model, score, iou, whole, scale = settings
    DETECTOR = Detector(model, score, iou, threads=1, whole=whole, scale=scale)


def detect(path: Path, out: Path) -> int:
    found = sorted((KITTI[index], box, score) for index, box, score in DETECTOR(np.asarray(Image.open(path).convert("RGB"))))
    lines = [f"{name} -1 -1 -10 {b[0]:.2f} {b[1]:.2f} {b[2]:.2f} {b[3]:.2f} "
             f"-1 -1 -1 -1000 -1000 -1000 -10 {score:.4f}\n" for name, b, score in found]
    frame = int(re.findall(r"\d+", path.stem)[-1])
    (out / f"{frame:06d}.txt").write_text("".join(lines))
    return len(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--score", type=float, default=0.3)
    parser.add_argument("--iou", type=float, default=0.6, help="overlap above which two boxes are one object")
    parser.add_argument("--scale", type=float, help="image scale (default: the image height fills the input)")
    parser.add_argument("--whole", action="store_true",
                        help="look once at the whole image, as the ROS 2 node does, not at windows of a wide one")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    images = sorted(p for p in args.image_dir.iterdir() if p.suffix in (".png", ".jpg"))
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(args.model, args.score, args.iou, args.whole, args.scale)) as pool:
        counts = list(pool.map(detect, images, [args.out] * len(images)))
    print(f"{len(images)} images, {sum(counts)} objects")


if __name__ == "__main__":
    main()
