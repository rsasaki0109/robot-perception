"""Pixels of `sensor_msgs` images, without cv_bridge and OpenCV."""

import io

import numpy as np

# Encoding -> channels, and which of them are red, green and blue.
ENCODINGS = {
    "rgb8": (3, (0, 1, 2)), "bgr8": (3, (2, 1, 0)), "8UC3": (3, (2, 1, 0)),
    "rgba8": (4, (0, 1, 2)), "bgra8": (4, (2, 1, 0)),
    "mono8": (1, (0, 0, 0)), "8UC1": (1, (0, 0, 0)),
}


def rgb(message):
    """Height x width x 3 array of an `Image`. ValueError if its encoding is unknown or data are missing."""
    if message.encoding not in ENCODINGS:
        raise ValueError(f"encoding {message.encoding!r} is not supported, only {', '.join(ENCODINGS)}")
    channels, order = ENCODINGS[message.encoding]
    height, width, step = message.height, message.width, message.step
    if not (height > 0 and width > 0 and step >= width * channels and len(message.data) >= step * height):
        raise ValueError(f"an image of {width}x{height} with {len(message.data)} bytes")
    rows = np.frombuffer(message.data, np.uint8, step * height).reshape(height, step)
    return rows[:, : width * channels].reshape(height, width, channels)[..., list(order)]


def rgb_of_file(data):
    """The same of the JPEG or PNG in a `CompressedImage`."""
    from PIL import Image

    try:
        return np.asarray(Image.open(io.BytesIO(bytes(data))).convert("RGB"))
    except Exception as error:  # Each format has its own errors for broken files, and there is one for huge images.
        raise ValueError(f"not a readable image: {error}") from None
