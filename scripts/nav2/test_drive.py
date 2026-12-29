import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from drive import HEIGHT, KINDS, WIDTH, image_box, scenario, summary  # noqa: E402


class Still:
    def gauss(self, mean, deviation):
        return mean


class SimulationTest(unittest.TestCase):
    def test_boxes_of_the_camera(self):
        # 5 m ahead of a camera at 0.5 m: feet 64 pixels below the middle, head 153.6 above.
        box = image_box(5.0, 0.0, 1.7, 0.0, Still(), 640.0)
        for value, expected in zip(box, (608, 206.4, 672, 424)):
            self.assertAlmostEqual(value, expected)
        # Somebody to the left is left in the image; a camera that looks down sees everything higher.
        self.assertLess(image_box(5.0, 2.0, 1.7, 0.0, Still(), 640.0)[2], WIDTH / 2)
        self.assertLess(image_box(5.0, 0.0, 1.7, 0.02, Still(), 640.0)[3], box[3])

    def test_what_the_camera_does_not_see(self):
        near = image_box(0.8, 0.0, 1.7, 0.0, Still(), 640.0)
        self.assertEqual((near[1], near[3]), (0.0, HEIGHT))
        self.assertIsNone(image_box(-2.0, 0.0, 1.7, 0.0, Still(), 640.0))
        self.assertIsNone(image_box(3.0, 3.5, 1.7, 0.0, Still(), 640.0))

    def test_who_crosses_meets_the_path_of_the_robot(self):
        rng = random.Random(1)
        for _ in range(50):
            x, y, vx, vy = scenario("crosses", rng)
            meets = -y / vy
            self.assertEqual(vx, 0.0)
            self.assertLessEqual(abs(meets - x / 0.7 - 0.5), 0.5 + 1e-9)

    def test_summary(self):
        run = {"kind": "stands", "closest_m": 0.4, "speed": 0.0, "seconds": 12.2, "arrived": True}
        text = summary([run, {**run, "speed": 0.5}, {**run, "closest_m": 0.9}])
        self.assertIn("| stands | 3 | 0.40 / 0.40 m | 2 | 1 | 12 s | 3 |", text)
        self.assertEqual(len(text.splitlines()), 3)
        self.assertIn("stands", KINDS)


if __name__ == "__main__":
    unittest.main()
