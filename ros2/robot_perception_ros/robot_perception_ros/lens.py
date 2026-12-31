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
        self.before = None  # what was wrong until the last image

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
        # After a gap there are few images. As long as they are no better, it does not see again.
        self.before = self._lasting() or (self.before and self.history[-1][1])

    def wrong(self):
        """What has been wrong with most images for LASTS_S, or for BLANK_LASTS_S if they show nothing; or None."""
        return self.before

    def _lasting(self):
        images, now = list(self.history), self.history[-1][0]
        begin = next((k for k in range(len(images) - 1, -1, -1) if now - images[k][0] >= BLANK_LASTS_S), len(images))
        return _most([wrong for _, wrong, blank in images[begin:] if blank], len(images) - begin) or (
            _most([wrong for _, wrong, _ in images if wrong], len(images)) if now - images[0][0] >= LASTS_S else None)


def _most(wrong, images):
    """The most common of `wrong`, if it is most of so many images."""
    return Counter(wrong).most_common(1)[0][0] if images >= 3 and len(wrong) >= MOSTLY * images else None


SPOT_COLUMNS = 320  # about so many are looked at
SPOT_EVERY_S = 1.0
SPOT_IMAGES = 120  # with another view each: what is in the same place for that long is on the lens, or drives ahead
SPOT_BLOCK = 40
MOVED = 6.0  # brightness by which half of the image has to change to be another view
SPOT_RADII = 6, 11, 20, 32  # of SPOT_COLUMNS
SPOT_RATIO = 0.35  # change in a spot against that on its calmest side; at least 0.6 in usable images
SPOT_AROUND = 8.0  # so much has to change around it


def _box(values, size):
    """Mean of size x size values around each; the border repeats."""
    before, after = size // 2, size - size // 2 - 1
    for axis in (0, 1):
        width = [(0, 0), (0, 0)]
        width[axis] = before + 1, after
        total = np.cumsum(np.pad(values, width, mode="edge"), axis=axis, dtype=np.float64)
        low, high = [slice(None)] * 2, [slice(None)] * 2
        low[axis], high[axis] = slice(None, -size), slice(size, None)
        values = (total[tuple(high)] - total[tuple(low)]) / size
    return values


def spot(deviation, mean):
    """The clearest place that stays the same while all around it changes: (x, y, radius) as parts of the width and
    height (the radius: of the width), or None. deviation, mean: of each pixel over time."""
    height, width = deviation.shape
    found = None
    for radius in SPOT_RADII:
        far, near = 2 * radius, round(1.42 * radius)
        if min(height, width) <= 2 * far:
            continue
        inside = _box(deviation, 2 * (radius // 2) + 1)
        middle = np.s_[far:height - far, far:width - far]
        around = np.minimum.reduce([
            inside[far + dy:height - far + dy, far + dx:width - far + dx]
            for dy, dx in ((0, far), (0, -far), (far, 0), (-far, 0), (near, near), (near, -near), (-near, near), (-near, -near))])
        ratio = np.where((around < SPOT_AROUND) | (mean[middle] > 245), 1.0, inside[middle] / np.maximum(around, 1.0))
        y, x = np.unravel_index(ratio.argmin(), ratio.shape)
        if found is None or ratio[y, x] < found[0]:
            found = float(ratio[y, x]), (float(x + far) / width, float(y + far) / height, radius / width)
    return found[1] if found and found[0] < SPOT_RATIO else None


class Spots:
    """Dirt on a part of the lens, found while the camera moves."""

    def __init__(self):
        self.last, self.time = None, None  # the last image that was used
        self.blocks = deque(maxlen=SPOT_IMAGES // SPOT_BLOCK)  # [images, sum, sum of squares]
        self.found = None

    def add(self, pixels, now):
        if self.time is not None and now - self.time < SPOT_EVERY_S:
            return
        step = max(1, round(pixels.shape[1] / SPOT_COLUMNS))
        seen = pixels[::step, ::step, 1].astype(np.float32)
        if self.last is not None and seen.shape != self.last.shape:
            self.__init__()
        if self.last is not None and np.median(np.abs(seen - self.last)) < MOVED:
            return  # stands: the time goes on when it moves again
        self.last, self.time = seen, now
        if not self.blocks or self.blocks[-1][0] == SPOT_BLOCK:
            self.blocks.append([0, np.zeros_like(seen), np.zeros_like(seen)])
        block = self.blocks[-1]
        block[0] += 1
        block[1] += seen
        block[2] += seen * seen
        if sum(b[0] for b in self.blocks) == SPOT_IMAGES:
            mean = sum(b[1] for b in self.blocks) / SPOT_IMAGES
            self.found = spot(np.sqrt(np.maximum(sum(b[2] for b in self.blocks) / SPOT_IMAGES - mean * mean, 0.0)), mean)

    def __str__(self):
        if not self.found:
            return ""
        x, y, radius = self.found
        place = f"{('upper', 'middle', 'lower')[min(2, int(3 * y))]} {('left', 'centre', 'right')[min(2, int(3 * x))]}"
        return f"always the same in one place ({place}, about {200 * radius:.0f} % of the width): is there dirt on the lens?"
