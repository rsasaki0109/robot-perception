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
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

# COCO class index -> KITTI class name.
CLASSES = {0: "Pedestrian", 1: "Cyclist", 2: "Car", 3: "Cyclist", 5: "Truck", 7: "Truck"}


def grid(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Cell corner and stride of every prediction of a `height` x `width` input."""
    cells, strides = [], []
    for stride in (8, 16, 32):
        y, x = np.mgrid[: height // stride, : width // stride]
        cells.append(np.stack([x, y], -1).reshape(-1, 2))
        strides.append(np.full((x.size, 1), stride))
    return np.concatenate(cells), np.concatenate(strides)


def suppress(boxes: np.ndarray, scores: np.ndarray, iou: float) -> list[int]:
    """Indices that non-maximum suppression keeps, best first."""
    order, kept = np.argsort(-scores), []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order.size:
        i, order = order[0], order[1:]
        kept.append(int(i))
        low, high = np.maximum(boxes[i, :2], boxes[order, :2]), np.minimum(boxes[i, 2:], boxes[order, 2:])
        both = np.prod(np.maximum(high - low, 0), axis=1)
        order = order[both <= iou * (area[i] + area[order] - both)]
    return kept


def decode(output: np.ndarray, size: tuple[int, int], scale: float, threshold: float, iou: float):
    """(class, box in image pixels, score) of the network's raw output."""
    cells, strides = grid(*size)
    middle, extent = (output[:, :2] + cells) * strides, np.exp(output[:, 2:4]) * strides
    boxes = np.concatenate([middle - extent / 2, middle + extent / 2], 1) / scale
    found = []
    for index, name in CLASSES.items():
        scores = output[:, 4] * output[:, 5 + index]
        good = scores >= threshold
        found += [(name, boxes[good][k], float(scores[good][k])) for k in suppress(boxes[good], scores[good], iou)]
    return found


def tiles(width: int, side: int, scale: float) -> list[int]:
    """Left edges of the square windows that cover a wide image."""
    reach = int(side / scale)
    if width <= reach:
        return [0]
    count = int(np.ceil((width - 0.15 * reach) / (0.85 * reach)))
    return [round(k * (width - reach) / (count - 1)) for k in range(count)]


def _init(model, threshold, iou, scale):
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    global SESSION, SETTINGS
    SESSION = onnxruntime.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    SETTINGS = threshold, iou, scale


def detect(path: Path, out: Path) -> int:
    threshold, iou, scale = SETTINGS
    image = Image.open(path).convert("RGB")
    entry = SESSION.get_inputs()[0]
    height, width = entry.shape[2:]
    scale = scale or height / image.height if image.width > image.height else height / image.height
    scale = min(scale, height / image.height)
    found = []
    for left in tiles(image.width, width, scale):
        window = image.crop((left, 0, min(image.width, left + int(width / scale)), image.height))
        small = window.resize((round(window.width * scale), round(window.height * scale)), Image.BILINEAR)
        padded = np.full((height, width, 3), 114, np.float32)
        padded[: small.height, : small.width] = np.asarray(small)[..., ::-1]  # BGR
        output = SESSION.run(None, {entry.name: padded.transpose(2, 0, 1)[None]})[0][0]
        for name, box, score in decode(output, (height, width), scale, threshold, iou):
            # A box cut by a window's inner edge is whole in the next window.
            if (left > 0 and box[0] < 4) or (left + window.width < image.width and box[2] > window.width - 4):
                continue
            found.append((name, box + [left, 0, left, 0], score))
    lines = []
    for name in sorted({f[0] for f in found}):
        boxes = np.array([f[1] for f in found if f[0] == name])
        scores = np.array([f[2] for f in found if f[0] == name])
        for k in suppress(boxes, scores, iou):
            b = np.clip(boxes[k], 0, [image.width, image.height] * 2)
            lines.append(f"{name} -1 -1 -10 {b[0]:.2f} {b[1]:.2f} {b[2]:.2f} {b[3]:.2f} "
                         f"-1 -1 -1 -1000 -1000 -1000 -10 {scores[k]:.4f}\n")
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
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    images = sorted(p for p in args.image_dir.iterdir() if p.suffix in (".png", ".jpg"))
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(args.model, args.score, args.iou, args.scale)) as pool:
        counts = list(pool.map(detect, images, [args.out] * len(images)))
    print(f"{len(images)} images, {sum(counts)} objects")


if __name__ == "__main__":
    main()
