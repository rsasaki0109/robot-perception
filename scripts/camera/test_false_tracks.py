import json
import sys
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from false_tracks import GROUND, box_of, false_tracks, someone  # noqa: E402
from measure_kitti import write  # noqa: E402

K = {"fx": 700.0, "fy": 700.0, "cx": 600.0, "cy": 180.0, "image_width": 1200, "image_height": 370}
AHEAD = np.array([[0, 0, 1.0, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]])  # camera in the robot's frame


class FalseTracksTest(unittest.TestCase):
    def test_a_box_and_its_labels(self):
        box = [100, 100, 140, 200]
        self.assertTrue(someone(box, [("Pedestrian", [105, 102, 145, 205])]))
        self.assertTrue(someone(box, [("Person_sitting", [105, 150, 135, 200])]))
        self.assertTrue(someone(box, [("DontCare", [60, 100, 120, 200])]))
        self.assertFalse(someone(box, [("Car", [90, 90, 200, 210]), ("Pedestrian", [160, 100, 200, 200])]))

    def test_only_who_should_be_seen_counts(self):
        box, distance = box_of([10, 0, GROUND], np.eye(4), np.linalg.inv(AHEAD), K)
        np.testing.assert_allclose(box, [575.8, 180, 624.2, 301.1], atol=0.1)
        self.assertEqual(distance, 10)
        tracks = [{"track_id": i, "lifecycle": "confirmed", "position": [x, y, GROUND]}
                  for i, (x, y) in enumerate([(10, 0), (8, 3), (8, 20), (-5, 0)])]
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "setup.json").write_text(json.dumps({
                "intrinsics": K, "camera_to_reference": AHEAD.ravel().tolist(),
                "poses": [{"timestamp_ns": 300_000_000, "transform": np.eye(4).ravel().tolist()}]}))
            write(folder / "inputs.jsonl", [{"event_time_ns": 300_000_000, "detections": [{"bbox": box}, {"bbox": [0, 0, 9, 9]}]}])
            write(folder / "tracks.jsonl", [{"type": "lidar_frame", "timestamp_ns": 300_000_000, "tracks": tracks}])
            wrong, boxes, false, count = false_tracks(folder, defaultdict(list, {3: [("Pedestrian", box)]}))
        self.assertEqual((wrong, boxes, count, list(false)), (1, 2, 4, [1]))


if __name__ == "__main__":
    unittest.main()
