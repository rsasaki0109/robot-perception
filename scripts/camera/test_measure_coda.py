import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from measure_coda import base_in_lidar, ground, label_boxes, move_to_images  # noqa: E402


def person(x, y, z=0.0, occluded="None"):
    return {"classId": "Pedestrian", "instanceId": "Pedestrian:1", "labelAttributes": {"isOccluded": occluded},
            "cX": x, "cY": y, "cZ": z, "l": 0.8, "w": 0.5, "h": 1.7, "r": 0.0, "p": 0.0, "y": 0.0}


class Quiet:
    def normal(self, mean, deviation, count):
        return np.full(count, mean, float)


class MeasureCodaTest(unittest.TestCase):
    def test_the_robot_stands_on_the_ground_of_the_people(self):
        # The ground rises by 0.03 ahead in the LiDAR's frame, 0.8 m below it.
        boxes = [person(x, y, -0.8 + 0.03 * x + 0.85) for x in (3, 6, 9) for y in (-4, 0, 4)]
        boxes.append(person(5, 1, 3.0))  # on a balcony
        plane = ground(boxes)
        np.testing.assert_allclose(plane, (0.03, 0.0, -0.8), atol=5e-3)
        to_base = np.linalg.inv(base_in_lidar(plane, True))
        for x in (0.0, 10.0):
            self.assertAlmostEqual((to_base @ [x, 0, -0.8 + 0.03 * x, 1])[2], 0.0, places=2)
        self.assertAlmostEqual((np.linalg.inv(base_in_lidar(plane, False)) @ [10, 0, -0.5, 1])[2], 0.3, places=2)

    def test_boxes_from_labels(self):
        k = {"fx": 600.0, "fy": 600.0, "cx": 600.0, "cy": 500.0, "image_width": 1200, "image_height": 1000}
        ahead = np.array([[0, -1.0, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]])
        boxes = [person(6, 0), person(6, 1, occluded="Heavy"), person(-6, 0), person(6, 9)]
        found = label_boxes(boxes, ahead, k, Quiet())
        self.assertEqual(len(found), 1)
        np.testing.assert_allclose(found[0]["bbox"], (575, 414.8, 625, 585.2), atol=0.5)

    def test_labels_and_poses_move_to_the_time_of_the_image(self):
        ahead = np.eye(4)
        ahead[0, 3] = 0.1
        setup = {"poses": [{"timestamp_ns": k * 10**8, "transform": p.ravel().tolist()} for k, p in enumerate((np.eye(4), ahead))]}
        truth = [{"timestamp_ns": k * 10**8, "objects": [{"truth_id": 1, "position": [5, k, 0]}, {"truth_id": 2 + k, "position": [1, 1, 1]}]}
                 for k in range(2)]
        move_to_images(setup, truth, 6e7)
        self.assertAlmostEqual(setup["poses"][0]["transform"][3], 0.06)
        self.assertAlmostEqual(truth[0]["objects"][0]["position"][1], 0.6)
        self.assertEqual(truth[0]["objects"][1]["position"], [1, 1, 1])


if __name__ == "__main__":
    unittest.main()
