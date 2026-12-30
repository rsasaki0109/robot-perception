"""What people wear, as a few numbers: the tracker keeps two who cross apart by them.
Without ROS; needs numpy."""

import numpy as np

BINS = (4, 5, 5)  # brightness, red and blue against it
PARTS = ((0.15, 0.5), (0.5, 0.85))  # of the box's height: chest, legs
LENGTH = len(PARTS) * BINS[0] * BINS[1] * BINS[2]
ROWS, COLUMNS = 24, 12  # points looked at in each part


def soft_bins(values, count):
    """Lower bin of each value in 0..1, and the share that belongs to the next one."""
    place = np.clip(values, 0, 1) * (count - 1)
    low = np.minimum(place.astype(int), count - 2)
    return low, place - low


def histogram(pixels):
    """Root of the share of every colour in an n x 3 array of RGB pixels."""
    rgb = pixels.astype(np.float32) / 255
    bright = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    channels = [soft_bins(value, count) for value, count in zip(
        (bright, (rgb[:, 0] - bright) * 1.6 + 0.5, (rgb[:, 2] - bright) * 1.3 + 0.5), BINS)]
    total = np.zeros(BINS[0] * BINS[1] * BINS[2])
    for corner in np.ndindex(2, 2, 2):
        index, weight = 0, 1.0
        for (low, share), up, count in zip(channels, corner, BINS):
            index, weight = index * count + low + up, weight * (share if up else 1 - share)
        total += np.bincount(index, weight, total.size)
    return np.sqrt(total / len(rgb))


def describe(image, boxes):
    """One row of `LENGTH` bytes for each box (x_min, y_min, x_max, y_max) in a height x width x 3 RGB image.
    Rows are compared by their angle."""
    height, width = image.shape[:2]
    result = np.zeros((len(boxes), LENGTH), np.uint8)
    for row, (left, top, right, bottom) in zip(result, boxes):
        # The middle half: beside it is mostly background.
        x = left + (right - left) * np.linspace(0.25, 0.75, COLUMNS)
        x = np.clip(x, 0, width - 1).astype(int)
        parts = []
        for start, end in PARTS:
            y = np.clip(top + (bottom - top) * np.linspace(start, end, ROWS), 0, height - 1).astype(int)
            parts.append(histogram(image[y[:, None], x].reshape(-1, 3)))
        row[:] = np.round(255 * np.concatenate(parts))
    return result
