#!/usr/bin/env python3
"""Tests of convert_coda.py's label deskewing and pose interpolation (numpy only)."""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_coda import deskew_box, interpolate_pose, sweep_fraction  # noqa: E402


def pose(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1.0]])


class DeskewTest(unittest.TestCase):
    def test_sweep_runs_clockwise_from_behind(self):
        self.assertAlmostEqual(sweep_fraction(0, 1), 0.25)
        self.assertAlmostEqual(sweep_fraction(1, 0), 0.5)
        self.assertAlmostEqual(sweep_fraction(0, -1), 0.75)

    def test_static_object_keeps_its_world_position(self):
        # The sensor turns and drives during the sweep; a static object seen
        # part-way through must land on its true place in the start frame.
        start, end = pose(3, 1, 0.4), pose(3.1, 1.05, 0.44)
        for target in ([13, 1, 0], [3, 12, 0], [5, -9, 0]):
            target = np.array([*target, 1.0])
            fraction = 0.5
            for _ in range(20):
                seen = np.linalg.inv(pose(3 + 0.1 * fraction, 1 + 0.05 * fraction, 0.4 + 0.04 * fraction)) @ target
                fraction = sweep_fraction(seen[0], seen[1])
            box = {"cX": seen[0], "cY": seen[1], "cZ": seen[2], "y": 0.0}
            moved = deskew_box(box, start, end)
            truth = np.linalg.inv(start) @ target
            self.assertLess(math.hypot(moved["cX"] - truth[0], moved["cY"] - truth[1]), 2e-3)

    def test_no_motion_changes_nothing(self):
        box = {"cX": 4.0, "cY": -2.0, "cZ": 0.5, "y": 0.3}
        moved = deskew_box(box, pose(1, 2, 0.5), pose(1, 2, 0.5))
        for key in box:
            self.assertAlmostEqual(moved[key], box[key])


class InterpolatePoseTest(unittest.TestCase):
    def test_ends_and_middle(self):
        a, b = pose(1, 2, 0.3), pose(1.4, 2.2, 0.9)
        np.testing.assert_allclose(interpolate_pose(a, b, 0.0), a, atol=1e-12)
        np.testing.assert_allclose(interpolate_pose(a, b, 1.0), b, atol=1e-12)
        middle = interpolate_pose(a, b, 0.5)
        np.testing.assert_allclose(middle, pose(1.2, 2.1, 0.6), atol=1e-12)

    def test_same_pose(self):
        a = pose(1, 2, 0.3)
        np.testing.assert_allclose(interpolate_pose(a, a, 0.65), a, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
