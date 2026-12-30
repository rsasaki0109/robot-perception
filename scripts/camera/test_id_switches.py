import unittest

import numpy as np
from id_switches import boxes_of, clear_matches, switches


class IdSwitches(unittest.TestCase):
    def test_only_clear_matches_count(self):
        people = {"a": [0, 0, 10, 20], "b": [50, 0, 60, 20], "c": [52, 0, 62, 20]}
        self.assertEqual(clear_matches(people, [[51, 0, 61, 20], [1, 0, 11, 20]]), {"a": 1})
        self.assertEqual(clear_matches(people, []), {})

    def test_a_box_without_a_position_is_skipped(self):
        k = {"fx": 100.0, "cx": 100.0}
        camera = np.eye(4)
        camera[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]  # looks along x, z up
        boxes = [[u - 5, 0, u + 5, 50] for u in (20, 90, 150)]
        places = [[10.0, (100 - u) / 10, 0.85] for u in (20, 150)]
        self.assertEqual(boxes_of(places, boxes, camera, k), [0, 2])

    def test_changes_are_counted_over_gaps(self):
        images = [({"a": 0, "b": 1}, {0: 7, 1: 8}), ({"a": 0}, {}), ({"a": 1, "b": 0}, {0: 8, 1: 9}), ({"a": 0}, {0: 9})]
        self.assertEqual(switches(images), (1, 5))


if __name__ == "__main__":
    unittest.main()
