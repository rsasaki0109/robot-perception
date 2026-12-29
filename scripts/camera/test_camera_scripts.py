import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ros2" / "robot_perception_ros"))
from measure_kitti import errors, write  # noqa: E402
from robot_perception_ros.yolox import decode, grid, suppress, tiles  # noqa: E402


class DetectorTest(unittest.TestCase):
    def test_the_better_of_two_boxes_on_one_person_stays(self):
        boxes = np.array([[0, 0, 10, 20], [1, 0, 11, 20], [30, 0, 40, 20]], float)
        self.assertEqual(suppress(boxes, np.array([0.6, 0.9, 0.7]), 0.5), [1, 2])

    def test_raw_output_becomes_boxes_in_the_image(self):
        cells, strides = grid(64, 64)
        output = np.zeros((len(cells), 85))
        k = int(np.flatnonzero((strides[:, 0] == 8) & (cells == [3, 2]).all(1))[0])
        output[k, :6] = [0.5, 0.5, np.log(2), np.log(4), 0.9, 1.0]
        (index, box, score), = decode(output, (64, 64), 2.0, 0.3, 0.6)
        self.assertEqual((index, round(score, 3)), (0, 0.9))
        np.testing.assert_allclose(box, [10, 2, 18, 18])

    def test_windows_cover_a_wide_image(self):
        lefts = tiles(1242, 640, 640 / 375)
        self.assertEqual((lefts[0], lefts[-1]), (0, 1242 - 375))
        self.assertTrue(all(b - a < 375 for a, b in zip(lefts, lefts[1:])))
        self.assertEqual(tiles(300, 640, 640 / 375), [0])
        for width in range(600, 1300):  # one look at the whole image
            self.assertEqual(tiles(width, 640, 640 / width), [0])


class MeasureTest(unittest.TestCase):
    def test_errors_along_and_across_the_view(self):
        identity = np.eye(4).ravel().tolist()
        track = {"track_id": 1, "lifecycle": "confirmed", "prediction_only": False, "position": [10.5, 0.1, 0.0],
                 "covariance": np.diag([0.25, 0.01, 1, 1, 1, 1]).ravel().tolist()}
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "setup.json").write_text(json.dumps(
                {"camera_to_reference": identity, "poses": [{"timestamp_ns": 0, "transform": identity}]}))
            write(folder / "truth.jsonl", [{"type": "truth3d", "timestamp_ns": 0, "objects": [
                {"class": 2, "position": [10, 0, 0]}, {"class": 2, "position": [20, 0, 0]}]}])
            write(folder / "tracks.jsonl", [{"type": "lidar_frame", "timestamp_ns": 0, "tracks": [track]}])
            found, labels = errors(folder)
        (reach, along, across, inside), = found
        np.testing.assert_allclose([reach, along, across], [10, 0.5, 0.1])
        self.assertTrue(inside)
        self.assertEqual(labels, [10, 20])


if __name__ == "__main__":
    unittest.main()
