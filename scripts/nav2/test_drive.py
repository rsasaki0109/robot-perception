import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from drive import HEIGHT, KINDS, WIDTH, Detector, Misses, Walkers, cloud, crowd, hidden, image_box, moved_blind, scenario, stop, summary, walked, why  # noqa: E402


class Still:
    def gauss(self, mean, deviation):
        return mean


class SimulationTest(unittest.TestCase):
    def test_boxes_of_the_camera(self):
        # 5 m ahead of a camera at 0.5 m: feet 64 pixels below the middle, head 153.6 above.
        box = image_box(5.0, 0.0, 1.7, 0.0, Still(), 640.0)
        for value, expected in zip(box, (608, 206.4, 672, 424)):
            self.assertAlmostEqual(value, expected)
        # Somebody to the left is left in the image; a camera that looks down sees everything higher.
        self.assertLess(image_box(5.0, 2.0, 1.7, 0.0, Still(), 640.0)[2], WIDTH / 2)
        self.assertLess(image_box(5.0, 0.0, 1.7, 0.02, Still(), 640.0)[3], box[3])

    def test_what_the_camera_does_not_see(self):
        near = image_box(0.8, 0.0, 1.7, 0.0, Still(), 640.0)
        self.assertEqual((near[1], near[3]), (0.0, HEIGHT))
        self.assertIsNone(image_box(-2.0, 0.0, 1.7, 0.0, Still(), 640.0))
        self.assertIsNone(image_box(3.0, 3.5, 1.7, 0.0, Still(), 640.0))

    def test_when_the_robot_stood_and_drove_on(self):
        speed = lambda t: 0.8 if t < 5 or t > 11 else 0.0  # noqa: E731
        motion = [(k / 50, 0.8 * min(k / 50, 5.0), speed(k / 50), 0.0) for k in range(700)]
        self.assertEqual(stop({"covered": (2.0, 10.0), "motion": motion}), (3.0, 2.4, 5.0, 1.0))
        motion = [(k / 50, 0.8 * k / 50, 0.8, 0.0) for k in range(700)]
        self.assertEqual(stop({"covered": (2.0, 10.0), "motion": motion}), (None, None, 0.0, None))
        self.assertEqual(moved_blind({"covered": (2.0, 10.0), "motion": motion}), (0.0, 0))
        # Stands from 4 s on, backs up from 5 to 6 s and turns from 7 to 8 s; what comes after the cover does not count.
        motion = [(k / 50, 0.0, 0.8 if k < 200 else -0.15 if 250 <= k < 300 else 0.0, 1.0 if 350 <= k < 400 or k >= 500 else 0.0) for k in range(700)]
        self.assertEqual(moved_blind({"covered": (2.0, 10.0), "motion": motion}), (0.15, 57))

    def test_who_crosses_meets_the_path_of_the_robot(self):
        rng = random.Random(1)
        for _ in range(50):
            x, y, vx, vy = scenario("crosses", rng)
            meets = -y / vy
            self.assertEqual(vx, 0.0)
            self.assertLessEqual(abs(meets - x / 0.7 - 0.5), 0.5 + 1e-9)

    def test_a_slow_detector_takes_the_newest_image_and_each_camera_in_turn(self):
        detector, looked = Detector(0.11, ["left", "right"]), []
        for tick in range(100):
            now = tick * 0.02
            if tick % 5 == 0:
                for name in ("left", "right"):
                    detector.add(name, now + 0.03, now)
            looked += [(ready, name, taken) for ready, name, taken in detector.results(now + 1e-9)]
        self.assertEqual([name for _, name, _ in looked[:4]], ["left", "right", "left", "right"])
        self.assertAlmostEqual(looked[0][0], 0.04 + 0.11, places=6)
        ages = [ready - taken for ready, _, taken in looked]
        self.assertTrue(0.14 - 1e-6 <= min(ages) and max(ages) <= 0.03 + 0.1 + 0.02 + 0.11 + 1e-6, ages)
        for one in ("left", "right"):
            taken = [t for _, name, t in looked if name == one]
            self.assertEqual(taken, sorted(set(taken)))

    def test_people_are_missed_for_several_images(self):
        misses, noise = Misses(), random.Random(1)
        seen = [misses.found(70, noise) for _ in range(20000)]
        self.assertAlmostEqual(seen.count(False) / len(seen), 0.01 / (0.01 + 0.15), delta=0.02)
        after = [b for a, b in zip(seen, seen[1:]) if not a]
        self.assertAlmostEqual(after.count(False) / len(after), 0.85, delta=0.03)
        self.assertFalse(any(misses.found(15, noise) for _ in range(20)))

    def test_point_clouds(self):
        import numpy as np

        def horizontal(points):
            """Of the ring that looks up the most."""
            return np.hypot(points[-1024:, 0], points[-1024:, 1])

        robot, walls = {"x": 3.0, "y": 1.0, "a": math.pi / 2}, (0.0, 0.0, 0.0)
        free = cloud(robot, walls, [], False)
        self.assertEqual(free.shape, (16 * 1024, 3))
        self.assertAlmostEqual(np.nanmin(free[:, 2]), -0.6, places=5)  # the ground
        flat = horizontal(free)
        self.assertAlmostEqual(flat[0], 4.0, places=4)  # it looks at the left wall
        self.assertAlmostEqual(flat[512], 6.0, places=4)
        self.assertTrue(np.isnan(flat[256]))  # along the corridor
        # Somebody 2 m to the right.
        flat = horizontal(cloud(robot, walls, [(5.0, 1.0)], False))
        self.assertAlmostEqual(flat[768], 1.75, places=4)
        self.assertTrue(np.isnan(flat[256]))
        left = cloud(robot, walls, [], True).reshape(16, 1024, 3)
        self.assertTrue(np.isnan(left[:, 1:512]).all())
        np.testing.assert_array_equal(left[:, 513:], free.reshape(16, 1024, 3)[:, 513:])

    def test_a_crowd(self):
        people = crowd(10, 2.0, random.Random(1))
        self.assertEqual(len(people), 10)
        self.assertEqual({(vx > 0) - (vx < 0) for _, _, vx, vy in people if not vy}, {-1, 0, 1})
        for person in people:
            places = [walked(person, k / 10, 2.0) for k in range(600)]
            for (x, y), (x1, y1) in zip(places, places[1:]):
                self.assertTrue(-2 <= x <= 12 and abs(y) <= 1.6)
                self.assertLessEqual(math.hypot(x1 - x, y1 - y), 0.14 + 1e-9)
            self.assertAlmostEqual(math.dist(places[0], person[:2]), 0.0)
        robot, near, far = {"x": 0.0, "y": 0.0}, (2.0, 0.1), (4.0, 0.0)
        self.assertTrue(hidden(far, [near, far], robot))
        self.assertFalse(hidden(near, [near, far], robot))
        self.assertFalse(hidden((4.0, 2.0), [near], robot))
        run = {"kind": "crowd", "people": 3, "closest_m": 0.4, "seconds": 12.2, "arrived": True, "stood_s": 1.0, "drove_into": 1, "walked_into": 2}
        self.assertIn("| 3 | 2 | 2 | 12 / 12 s | 1.0 / 1.0 s | 0.40 / 0.40 m | 2 | 4 |", summary([run, run]))

    def test_people_who_make_way(self):
        rng = random.Random(3)
        people = crowd(6, 5.0, rng)
        away = (100.0, 0.0, 0.0, 0.0)
        # Nobody does: as walked() says.
        walkers = Walkers(people, 0.0, 5.0, rng)
        for k in range(500):
            places = walkers.step(0.02, away, k % 5 == 0)
        for person, place in zip(people, places):
            self.assertLess(math.dist(walked(person, 10.0, 5.0), place), 1e-6)

        def nearest(share, robot):
            """Somebody walks 1 m/s straight at a robot that stands."""
            walkers = Walkers([(6.0, 0.1, -1.0, 0.0)], share, 5.0, random.Random(1))
            return [walkers.step(0.02, robot, k % 5 == 0)[0] for k in range(400)]
        robot = (2.0, 0.0, 0.0, 0.0)
        self.assertLess(min(math.dist(p, robot[:2]) for p in nearest(0.0, robot)), 0.2)
        path = nearest(1.0, robot)
        self.assertGreater(min(math.dist(p, robot[:2]) for p in path), 0.6)
        path = path[:[p[0] < 0.2 for p in path].index(True)]  # went on
        self.assertLess(abs(path[-1][1] - 0.1), 0.35)  # and came back to their way
        for a, b in zip(path, path[1:]):
            self.assertLess(math.dist(a, b), 0.0201)

        # Nobody closes the corridor by going to and fro: they come back 4 m farther on.
        places = [walked((4.0, 0.0, 0.0, 1.0), k / 10, 2.0) for k in range(145)]
        self.assertEqual({round(x, 6) for x, y in places if abs(y) < 1.5}, {4.0, 8.0})
        self.assertLess(math.dist(places[144], places[0]), 0.11)
        # Across, there and back.
        walkers = Walkers([(4.0, 0.0, 0.0, 1.0)], 1.0, 2.0, rng)
        ways = [walkers.step(0.02, away, k % 5 == 0)[0][1] for k in range(1500)]
        self.assertGreater(sum((a > 0) != (b > 0) for a, b in zip(ways, ways[1:])), 8)
        self.assertLess(max(map(abs, ways)), 1.7)

    def test_people_at_the_edge_of_a_wide_image(self):
        share = {}
        for degrees in (0, 45, -58, 58, 60):
            misses, noise = Misses(), random.Random(1)
            share[degrees] = sum(misses.found(100, noise, degrees) for _ in range(20000)) / 20000
        self.assertEqual(share[0], share[45])
        self.assertAlmostEqual(share[58] / share[0], 0.8, delta=0.03)
        self.assertEqual(share[-58], share[58])
        self.assertLess(share[60], share[58])

    def test_what_the_robot_knew(self):
        history = [[(False, 0.1, True, False), (k >= 15, 3.0 if k < 20 else 0.2, False, k < 10)] for k in range(25)]
        self.assertEqual(why(history, 1), {"detected": 0.5, "outside": 0.0, "hidden": 0.25, "tracked": 0.25, "off_m": 3.0})
        self.assertEqual(why(history, 0), {"detected": 0.0, "outside": 1.0, "hidden": 0.0, "tracked": 1.0, "off_m": 0.1})
        self.assertEqual(why([], 0)["off_m"], None)

    def test_summary(self):
        run = {"kind": "stands", "closest_m": 0.4, "speed": 0.0, "seconds": 12.2, "arrived": True}
        text = summary([run, {**run, "speed": 0.5}, {**run, "closest_m": 0.9}])
        self.assertIn("| stands | 3 | 0.40 / 0.40 m | 2 | 1 | 12 s | 3 | 0.0 / 0.0 of 2 | 0 of 1 |", text)
        text = summary([{**run, "warned_s": 2.0}, {**run, "warned_s": 3.0}, {**run, "closest_m": 0.9, "warned_s": 1.0}])
        self.assertIn("| 3.0 / 2.0 of 2 | 1 of 1 |", text)
        self.assertEqual(len(text.splitlines()), 3)
        self.assertIn("stands", KINDS)


if __name__ == "__main__":
    unittest.main()
