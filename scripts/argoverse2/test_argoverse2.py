import json
import re
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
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
