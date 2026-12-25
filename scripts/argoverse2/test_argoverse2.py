import json
import re
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import detect_lidar_cpu as lidar  # noqa: E402
import measure_tracking  # noqa: E402
import simulate_detections as sim  # noqa: E402

MODEL = json.loads((HERE / "detector_model.json").read_text())
CAR = MODEL["classes"]["car"]


def parked_cars(errors, scans=600, cars=20):
    """Detections of cars parked 10 m apart, 20 m from the ego vehicle, heading along y."""
    times = [i * 100_000_000 for i in range(scans)]
    places = [np.array([1000.0 * n, 0.0, 1.0]) for n in range(cars)]
    objects = [("REGULAR_VEHICLE", {i: (p, 20.0, np.pi / 2, 50) for i in range(scans)}) for p in places]
    ego = [np.array([0.0, 1e6, 0.0])] * scans  # the false boxes go elsewhere
    detections, labels = sim.simulate(times, ego, objects, MODEL, errors, np.random.default_rng(1))
    found = np.full((cars, scans, 2), np.nan)
    for i, scan in enumerate(detections):
        for label, position, _ in scan:
            if label == 1 and abs(position[1]) < 1e3:
                n = round(position[0] / 1000)
                found[n, i] = position[:2] - places[n][:2]
    return found, labels, detections


class SimulationTest(unittest.TestCase):
    def test_both_versions_have_the_errors_of_the_model(self):
        for errors in ("rough", "smooth"):
            found, labels, _ = parked_cars(errors)
            seen = ~np.isnan(found[..., 0])
            expected = np.mean(np.array(CAR["score_quantiles"][1]) >= sim.MIN_SCORE)
            self.assertAlmostEqual(seen.mean(), expected, delta=0.05)
            # Heading along y: the error along the car is the one in y.
            along, across = CAR["error_std_m"][1]
            self.assertAlmostEqual(np.nanstd(found[..., 1]), along, delta=0.15 * along)
            self.assertAlmostEqual(np.nanstd(found[..., 0]), across, delta=0.15 * across)
            y = found[..., 1]
            both = seen[:, 5:] & seen[:, :-5]
            similarity = np.corrcoef(y[:, 5:][both], y[:, :-5][both])[0, 1]
            self.assertAlmostEqual(similarity, CAR["similarity_after_0.5_s"]["along"], delta=0.1)
            self.assertEqual(labels[0][3], [3, 1, 3000.0, 0.0, 0.0, 0.0])
            # From scan to scan the rough errors jump more.
            step = np.nanstd(np.diff(y, axis=1)) / along
            self.assertTrue(step > 0.7 if errors == "rough" else step < 0.5, (errors, step))

    def test_false_boxes_come_at_the_rate_of_the_model(self):
        for errors in ("rough", "smooth"):
            ego = [np.zeros(3)] * 3000
            boxes = sim.false_boxes(np.random.default_rng(2), CAR["false_boxes"], ego, errors)
            self.assertAlmostEqual(np.mean([len(b) for b in boxes]), CAR["false_boxes"]["per_scan"], delta=0.25)
            self.assertLess(max(np.hypot(*p[:2]) for b in boxes for p, _ in b), 51)

    def test_the_same_seed_gives_the_same_detections(self):
        first, second = (parked_cars("rough", scans=20)[2] for _ in range(2))
        self.assertEqual(str(first), str(second))

    def test_velocity_labels_and_objects_that_are_not_scored(self):
        times = [i * 100_000_000 for i in range(9)]
        moving = {i: (np.array([1.5 * i, 0.0, 0.0]), 20.0, 0.0, 5) for i in range(9)}
        objects = [("REGULAR_VEHICLE", moving), ("BOLLARD", moving)]
        _, labels = sim.simulate(times, [np.zeros(3)] * 9, objects, MODEL, "rough", np.random.default_rng(0))
        for scan in labels:
            self.assertAlmostEqual(scan[0][4], 15.0, places=2)
            self.assertEqual([o[1] for o in scan], [1, 0])


class DetectorTest(unittest.TestCase):
    """The parts around the network; the network itself needs torch and the weights."""

    def test_points_are_grouped_by_cell_and_the_newest_are_kept(self):
        many = np.tile([10.05, -20.05, 0.0, 7.0, 0.0], (lidar.POINTS_PER_PILLAR + 5, 1))
        many[:, 4] = np.arange(len(many)) * 0.01
        points = np.vstack([many, [[-30.0, 5.0, 1.0, 1.0, 0.0], [60.0, 0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 9.0, 1.0, 0.0]]])
        cells, count, pillar, features = lidar.group_pillars(points)
        x, y = int((10.05 + 51.2) / 0.2), int((-20.05 + 51.2) / 0.2)
        self.assertEqual(sorted(count), [1, lidar.POINTS_PER_PILLAR])
        full = int(np.argmax(count))
        self.assertEqual(cells[full], y * lidar.GRID + x)
        self.assertAlmostEqual(features[pillar == full][:, 4].max(), (lidar.POINTS_PER_PILLAR - 1) * 0.01, places=5)
        np.testing.assert_allclose(features[pillar == full][:, 5:8], 0, atol=1e-5)  # offset from the mean
        self.assertLess(np.abs(features[:, 8:10]).max(), lidar.PILLAR_M / 2 + 1e-5)  # offset from the cell's centre

    def test_a_worse_box_on_the_same_place_is_dropped(self):
        boxes = np.array([[0, 0, 0, 4.5, 2, 1.5, 0], [0.5, 0, 0, 4.5, 2, 1.5, np.pi], [0, 2.5, 0, 4.5, 2, 1.5, 0]])
        self.assertEqual(lidar.suppress(boxes), [0, 2])

    def test_common_area_of_turned_boxes(self):
        square = lidar.corners(np.array([0, 0, 0, 2.0, 2.0, 1, 0]))
        turned = lidar.corners(np.array([0, 0, 0, 2.0, 2.0, 1, np.pi / 4]))
        self.assertAlmostEqual(lidar.common_area(square, turned), 8 * (np.sqrt(2) - 1))  # an octagon
        self.assertEqual(lidar.common_area(square, lidar.corners(np.array([5, 0, 0, 2.0, 2.0, 1, 1.0]))), 0)

    def test_a_standing_point_keeps_its_place_while_the_vehicle_moves(self):
        place = np.array([12.0, 34.0, 1.0])
        poses = [(sim.rotation(np.cos(a / 2), 0, 0, np.sin(a / 2)), np.array([x, 2.0, 0.5]))
                 for a, x in ((0.3, 1.0), (0.5, 3.0))]
        seen = [(turn.T @ (place - ego))[None] for turn, ego in poses]
        joined = lidar.to_detector(seen[0], *poses[0], *poses[1])
        np.testing.assert_allclose(joined, lidar.to_detector(seen[1], *poses[1], *poses[1]), atol=1e-9)
        np.testing.assert_allclose(lidar.to_world(joined[0], *poses[1]), place, atol=1e-9)

    def test_a_box_is_turned_with_the_vehicle(self):
        turn = sim.rotation(np.cos(0.2), 0, 0, np.sin(0.2))  # the vehicle heads 0.4 rad from x
        # 4 by 2 m, heading along the detector's y: straight ahead, at 5 m/s.
        record = lidar.box_record(np.array([0, 0, 0, 4, 2, 1.5, np.pi / 2, 0, 5.0]), turn)
        ahead = np.array([np.cos(0.4), np.sin(0.4)])
        np.testing.assert_allclose(record["velocity"], 5 * ahead, atol=1e-3)
        corners = np.array(record["shape"]["corners"]).reshape(8, 3)
        np.testing.assert_allclose(sorted(np.abs(corners[:, :2] @ ahead)), [2.0] * 8, atol=2e-3)
        np.testing.assert_allclose(sorted(corners[:, 2]), [-0.75] * 4 + [0.75] * 4, atol=1e-3)

    def test_the_detector_looks_ahead_along_y(self):
        still = (np.eye(3), np.zeros(3))
        ahead = lidar.to_detector(np.array([[11.35, 0.0, 1.51]]), *still, *still)
        np.testing.assert_allclose(ahead, [[0, 10, 0]], atol=1e-9)


class ObjectsTest(unittest.TestCase):
    def test_an_object_tracked_as_two_classes_and_its_id_changes(self):
        def track(number, label, x, confidence):
            return {"track_id": number, "class_label": label, "position": [x, 0, 0], "confidence": confidence}

        objects = [[7, 1, 0.0, 0.0, 0, 0], [8, 2, 0.5, 0.0, 0, 0], [9, 0, 0.0, 0.0, 0, 0]]
        last = {}
        first = measure_tracking.objects_shown(objects, [track(1, 1, 0.1, 0.6), track(2, 5, 0.2, 0.5)], last)
        self.assertEqual(first.tolist(), [2, 1, 1, 0])  # nobody is found by the tracks of vehicles
        second = measure_tracking.objects_shown(objects, [track(1, 1, 0.1, 0.4), track(2, 5, 0.2, 0.5)], last)
        self.assertEqual(second.tolist(), [2, 1, 1, 1])
        third = measure_tracking.objects_shown(objects, [track(2, 5, 0.2, 0.5), track(3, 2, 0.6, 0.9)], last)
        self.assertEqual(third.tolist(), [2, 2, 0, 0])


class SettingsTest(unittest.TestCase):
    def test_the_settings_are_those_of_the_ros_node(self):
        node = (measure_tracking.REPO / "ros2/robot_perception_ros/robot_perception_ros/tracker_node.py").read_text()
        engine_args = re.findall(r'"([^"]+)"', re.search(r'p\("engine_args", \[(.*?)\]\)', node, re.S).group(1))
        expected = dict(zip(engine_args[::2], engine_args[1::2]))
        expected["--max-speed-mps"] = re.search(r'p\("max_speed_mps", ([\d.]+)\)', node).group(1)
        self.assertEqual(measure_tracking.NODE_ARGS, expected)
        self.assertEqual(measure_tracking.DEFAULT_POSITION_STD,
                         float(re.search(r'p\("default_position_std", ([\d.]+)\)', node).group(1)))

    def test_position_std_and_engine_options_can_be_overridden(self):
        stds = measure_tracking.position_stds("")
        self.assertEqual((stds[1], stds[2], stds[3]), (0.3, 0.15, 0.3))
        stds = measure_tracking.position_stds("all=0.1,2=0.2")
        self.assertEqual((stds[1], stds[2]), (0.1, 0.2))
        args = measure_tracking.engine_args(True, "--max-speed-mps 5")
        self.assertEqual(args[args.index("--max-speed-mps") + 1], "5")
        self.assertIn("--class-max-speed-mps", args)
        self.assertNotIn("--class-max-speed-mps", measure_tracking.engine_args(False, ""))


if __name__ == "__main__":
    unittest.main()
