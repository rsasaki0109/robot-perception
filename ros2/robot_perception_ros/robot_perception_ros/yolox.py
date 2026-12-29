"""Finds people (and vehicles) in images with YOLOX on the CPU, without PyTorch
and without ROS. Needs numpy, Pillow and onnxruntime.

The weights are YOLOX's own ONNX exports (Apache-2.0):
https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0
"""

import math

import numpy as np

# COCO class index -> name.
CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def grid(height, width):
    """Cell corner and stride of every prediction of a `height` x `width` input."""
    cells, strides = [], []
    for stride in (8, 16, 32):
        y, x = np.mgrid[: height // stride, : width // stride]
        cells.append(np.stack([x, y], -1).reshape(-1, 2))
        strides.append(np.full((x.size, 1), stride))
    return np.concatenate(cells), np.concatenate(strides)


def suppress(boxes, scores, iou):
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


def decode(output, size, scale, threshold, iou, classes=tuple(CLASSES)):
    """(class index, box in image pixels, score) of the network's raw output."""
    cells, strides = grid(*size)
    middle, extent = (output[:, :2] + cells) * strides, np.exp(output[:, 2:4]) * strides
    boxes = np.concatenate([middle - extent / 2, middle + extent / 2], 1) / scale
    found = []
    for index in classes:
        scores = output[:, 4] * output[:, 5 + index]
        good = scores >= threshold
        found += [(index, boxes[good][k], float(scores[good][k])) for k in suppress(boxes[good], scores[good], iou)]
    return found


def tiles(width, side, scale):
    """Left edges of the square windows that cover a wide image."""
    reach = int(side / scale + 1e-6)
    if width <= reach:
        return [0]
    count = math.ceil((width - 0.15 * reach) / (0.85 * reach))
    return [round(k * (width - reach) / (count - 1)) for k in range(count)]


class Detector:
    """A YOLOX network from an ONNX file.

    whole: one look at the whole image, however wide. Otherwise a wide image is
    cut into windows that fill the network's input, which finds people farther
    away and takes a multiple of the time.
    scale: of the image, instead of the one that fits.
    """

    def __init__(self, model, threshold=0.3, iou=0.6, threads=0, whole=True, scale=None, classes=tuple(CLASSES)):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads  # 0: all cores
        # Threads that wait would otherwise keep their cores busy.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = onnxruntime.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        entry = self.session.get_inputs()[0]
        self.input, self.size = entry.name, tuple(entry.shape[2:])
        self.threshold, self.iou, self.whole, self.scale = threshold, iou, whole, scale
        self.classes = tuple(classes)

    def __call__(self, image):
        """[(class index, (x_min, y_min, x_max, y_max), score)] in an RGB image, a height x width x 3 array."""
        from PIL import Image

        image = Image.fromarray(np.ascontiguousarray(image))
        height, width = self.size
        fit = height / image.height
        if self.whole:
            fit = min(fit, width / image.width)
        scale = min(self.scale or fit, fit)
        found = []
        for left in tiles(image.width, width, scale):
            window = image.crop((left, 0, min(image.width, left + int(width / scale + 1e-6)), image.height))
            small = window.resize((min(round(window.width * scale), width), min(round(window.height * scale), height)),
                                  Image.BILINEAR)
            padded = np.full((height, width, 3), 114, np.float32)
            padded[: small.height, : small.width] = np.asarray(small)[..., ::-1]  # BGR
            output = self.session.run(None, {self.input: padded.transpose(2, 0, 1)[None]})[0][0]
            for index, box, score in decode(output, self.size, scale, self.threshold, self.iou, self.classes):
                # A box cut by a window's inner edge is whole in the next window.
                if (left > 0 and box[0] < 4) or (left + window.width < image.width and box[2] > window.width - 4):
                    continue
                found.append((index, box + [left, 0, left, 0], score))
        result = []
        for index in sorted({f[0] for f in found}):
            boxes = np.array([f[1] for f in found if f[0] == index])
            scores = np.array([f[2] for f in found if f[0] == index])
            for k in suppress(boxes, scores, self.iou):
                box = np.clip(boxes[k], 0, [image.width, image.height] * 2)
                result.append((index, tuple(box.tolist()), float(scores[k])))
        return result
