import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from convert_crowdbot import convert, load_dict  # noqa: E402


class Evil:
    def __reduce__(self):
        return os.system, ("true",)


class ConvertTest(unittest.TestCase):
    def test_detections_move_from_the_map_to_the_robot(self):
        poses = {"timestamp": np.array([10.0, 10.05]), "position": np.array([[0, 0, 0], [5.0, 1.0, 0.5]]),
                 "orientation": np.array([[0, 0, 0, 1], [0, 0, np.sqrt(0.5), np.sqrt(0.5)]])}
        detections = {0: np.zeros((0, 8)), 1: np.array([[5.0, 4.0, 1.5, 0.9, 0.5, 1.8, np.pi / 2, 0.8]])}
        setup, inputs = convert(detections, poses, 0.04)
        self.assertEqual([len(i["detections"]) for i in inputs], [0, 1])
        self.assertEqual(inputs[1]["event_time_ns"], setup["poses"][1]["timestamp_ns"])
        # 3 m north of a robot that faces north: straight ahead
        det = inputs[1]["detections"][0]
        np.testing.assert_allclose(det["position"], [3, 0, 1], atol=1e-9)
        world = np.array(setup["poses"][1]["transform"]).reshape(4, 4) @ [*det["position"], 1]
        np.testing.assert_allclose(world[:3], [5, 4, 1.5], atol=1e-9)
        corners = np.array(det["shape"]["corners"]).reshape(8, 3)
        np.testing.assert_allclose(np.ptp(corners, axis=0), [0.9, 0.5, 1.8], atol=1e-9)

    def test_mismatched_lengths_are_refused(self):
        poses = {"timestamp": np.array([1.0]), "position": np.zeros((1, 3)), "orientation": np.array([[0, 0, 0, 1.0]])}
        with self.assertRaises(ValueError):
            convert({}, poses, 0.04)

    def test_only_arrays_are_unpickled(self):
        with tempfile.TemporaryDirectory() as d:
            good, bad = Path(d) / "good.npy", Path(d) / "bad.npy"
            np.save(good, {0: np.ones((1, 8), np.float32)})
            np.save(bad, {0: Evil()})
            self.assertEqual(load_dict(good)[0].shape, (1, 8))
            with self.assertRaisesRegex(Exception, "refused"):
                load_dict(bad)


if __name__ == "__main__":
    unittest.main()
