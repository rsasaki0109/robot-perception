"""Whether a camera's images can show people at all. A covered, dark, blurred or frozen camera finds nobody, just
like an empty room. The limits are from docs/camera-only.md#a-camera-that-cannot-see. No ROS in here."""

from collections import Counter, deque

import numpy as np

ROWS, COLUMNS = 96, 640  # about so many are looked at
TILES = 8, 12
FLAT_STD = 3.0  # of the brightness in a tile, little more than the noise of a camera
MAX_FLAT = 0.45  # share of such tiles; at most 0.11 in 2326 usable images
MIN_SHARP = 0.3  # contrast over 1/320 of the width against that over 1/20; at least 0.55 in usable images
DARK, BRIGHT = 25, 230
LASTS_S = 3.0  # somebody may walk past the lens, and a turn blurs
MOSTLY = 0.8  # of the images in that time
BLANK = 0.7  # share of flat tiles from which on hardly anybody is found any more
BLANK_LASTS_S = 1.0  # then there is nothing to wait for but somebody right in front of the lens


def sample(pixels):
    """Some of the green pixels of an RGB image, in rows."""
    height, width = pixels.shape[:2]
    return pixels[:: max(1, height // ROWS), :: max(1, round(width / COLUMNS)), 1].astype(np.int16)


def judge(seen):
    """(what is wrong or None, share of tiles without anything in them, sharpness) of a `sample`."""
    (rows, columns), (down, across) = seen.shape, TILES
    if rows < 4 * down or columns < 8 * across:
        return None, 0.0, 1.0  # too small to tell
    height, width = rows // down, columns // across
    tiles = seen[: height * down, : width * across].reshape(down, height, across, width).swapaxes(1, 2).reshape(down * across, -1)
    empty = tiles.std(axis=1) < FLAT_STD
    near, far = max(1, round(columns / 320)), max(2, round(columns / 20))
    fine = np.percentile(np.abs(seen[:, near:] - seen[:, :-near]), 99)
    coarse = np.percentile(np.abs(seen[:, far:] - seen[:, :-far]), 95)
    flat, sharp = float(empty.mean()), float(fine / max(coarse, 1.0))
    if flat >= MAX_FLAT:
        level = np.median(tiles[empty])
        return "dark" if level < DARK else "bright" if level > BRIGHT else "covered", flat, sharp
    return ("blurred" if sharp < MIN_SHARP else None), flat, sharp


SAYS = {
    "dark": "too dark: is the lens covered, or the light off?",
    "bright": "too bright: does the camera look into the sun, or is its exposure wrong?",
    "covered": "nothing to see in much of it: is the lens covered, or right in front of a wall?",
    "blurred": "blurred: is the lens dirty, wet or out of focus?",
    "frozen": "always exactly the same: does the camera still run?",
}


class Watch:
    """The images of one camera."""

    def __init__(self):
        self.last = None  # the last sample
        self.history = deque()  # (time, what is wrong, whether there is next to nothing in the image)
        self.flat, self.sharp = 0.0, 1.0

    def add(self, pixels, now):
        seen = sample(pixels)
        same = self.last is not None and np.array_equal(seen, self.last)
        self.last = seen
        if self.history and now - self.history[-1][0] > LASTS_S:
            self.history.clear()
        wrong, self.flat, self.sharp = judge(seen)
        self.history.append((now, wrong or ("frozen" if same else None), self.flat >= BLANK))
        # One that is at least as old stays, to know that the time has passed.
        while len(self.history) > 1 and now - self.history[1][0] >= LASTS_S:
            self.history.popleft()

    def wrong(self):
        """What has been wrong with most images for LASTS_S, or for BLANK_LASTS_S if they show nothing; or None."""
        if not self.history:
            return None
        images, now = list(self.history), self.history[-1][0]
        begin = next((k for k in range(len(images) - 1, -1, -1) if now - images[k][0] >= BLANK_LASTS_S), len(images))
        return _most([wrong for _, wrong, blank in images[begin:] if blank], len(images) - begin) or (
            _most([wrong for _, wrong, _ in images if wrong], len(images)) if now - images[0][0] >= LASTS_S else None)


def _most(wrong, images):
    """The most common of `wrong`, if it is most of so many images."""
    return Counter(wrong).most_common(1)[0][0] if images >= 3 and len(wrong) >= MOSTLY * images else None
