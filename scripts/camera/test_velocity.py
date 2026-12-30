"""Run with: python3 -m unittest discover -s scripts/camera"""

import unittest

import numpy as np
from velocity import SECOND, Path


class PathTest(unittest.TestCase):
    def setUp(self):
        # 1 m/s along x, labelled 10 times a second, unseen from 2 to 3 s
        self.path = Path([(int(t * SECOND), (t, 2.0, 0.9)) for t in np.arange(0, 5.05, 0.1) if not 2.05 < t < 2.95])

    def test_velocity(self):
        np.testing.assert_allclose(self.path.velocity(1.0), (1.0, 0.0), atol=1e-6)
        self.assertIsNone(self.path.velocity(0.0))  # needs both sides
        self.assertIsNone(self.path.velocity(2.5))

    def test_place(self):
        np.testing.assert_allclose(self.path.at(1.04), (1.04, 2.0), atol=1e-6)
        self.assertIsNone(self.path.at(2.5))
        self.assertIsNone(self.path.at(6.0))


if __name__ == "__main__":
    unittest.main()
