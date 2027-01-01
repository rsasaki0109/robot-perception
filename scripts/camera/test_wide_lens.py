import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from wide_lens import draw, free, overlap, place  # noqa: E402

CAMERA = (700.0, 600.0, 500.0)


class WideLensTest(unittest.TestCase):
    def test_who_stands_free(self):
        alone, pair = (100, 100, 150, 250), [(300, 100, 350, 250), (320, 100, 370, 250)]
        self.assertEqual(free([alone, *pair, (0, 100, 50, 250), (500, 100, 700, 200)], (1200, 1000)), [alone])

    def test_people_get_wider_towards_the_edge(self):
        box, side = (560, 420, 600, 540), 416
        width = {}
        for degrees in (0, 45, -45, 55):
            _, (x0, y0, x1, y1) = place(box, CAMERA, degrees, 60, side, 120)
            self.assertAlmostEqual(y1 - y0, 60)
            where = side / 2 + side / 2 / math.tan(math.radians(60)) * math.tan(math.radians(degrees))
            self.assertAlmostEqual((x0 + x1) / 2, where, delta=0.5)
            width[degrees] = x1 - x0
        self.assertAlmostEqual(width[0], 20, delta=0.3)
        self.assertAlmostEqual(width[45] / width[0], 1 / math.cos(math.radians(45)), delta=0.02)
        self.assertAlmostEqual(width[-45], width[45], delta=0.3)
        self.assertAlmostEqual(width[55] / width[0], 1 / math.cos(math.radians(55)), delta=0.03)
        _, (x0, _, x1, _) = place(box, CAMERA, 55, 60, side, 120, stretch=False)
        self.assertAlmostEqual(x1 - x0, width[0], delta=0.3)
        self.assertLess(place((400, 300, 460, 480), CAMERA, 58, 150, side, 120)[1][2], side + 0.1)  # cut by the border

    def test_the_image_shows_the_person_there(self):
        from PIL import Image

        pixels = np.full((1000, 1200, 3), 200, np.uint8)
        pixels[420:540, 800:840] = (250, 0, 0)
        for degrees in (0, -30, 55):
            matrix, there = place((800, 420, 840, 540), CAMERA, degrees, 60, 416, 120)
            seen = draw(Image.fromarray(pixels), matrix, 416, 0.5)
            self.assertEqual(seen.shape, (416, 416, 3))
            rows, columns = np.nonzero(seen[..., 1] < 60)
            self.assertGreater(overlap(there, (columns.min(), rows.min(), columns.max() + 1, rows.max() + 1)), 0.85)
            self.assertTrue((seen[312:] == 114).all())


if __name__ == "__main__":
    unittest.main()
