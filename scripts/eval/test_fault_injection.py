import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import fault_injection  # noqa: E402


def distances(tracks, people):
    return np.abs(np.array(tracks)[:, None] - np.array(people)[None])


class Matches(unittest.TestCase):
    def test_a_track_far_from_everyone_does_not_shift_the_others(self):
        # A queue of people 1.2 m apart, each tracked, except that the track of
        # the last one is at the other end.
        people = [0.0, 1.2, 2.4, 3.6]
        tracks = [0.1, 1.3, 2.5, -1.3]
        self.assertEqual(fault_injection.matches(distances(tracks, people)), [(0, 0), (1, 1), (2, 2)])

    def test_nobody_within_one_metre_is_no_match(self):
        self.assertEqual(fault_injection.matches(distances([5.0], [0.0])), [])


if __name__ == "__main__":
    unittest.main()
