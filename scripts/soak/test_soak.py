"""The judgement of `soak.py`; running the node needs ROS 2."""

import copy
import math
import unittest

import soak


def run(minutes=5, hz=10):
    end = int(minutes * 60)
    sent = [k / hz for k in range(end * hz)]
    return {
        "samples": [{"t": float(t), "node_mb": 75.0, "threads": 16, "files": 18, "cpu_s": 0.04 * t}
                    for t in range(end)],
        "sent": sent,
        # The engine is killed at 100 s and hangs at 200 s; the node pauses at 250 s.
        "delays": [(t, 0.005) for t in sent if not (100 <= t < 100.7 or 200 <= t < 205.7 or 250 <= t < 250.4)],
        "faults": [{"t": 100.0, "kind": "killed", "recovered_s": 0.7, "old_id": 40, "new_id": 41},
                   {"t": 200.0, "kind": "hanging", "recovered_s": 5.7, "old_id": 80, "new_id": 81},
                   {"t": 250.0, "kind": "paused", "recovered_s": 0.45, "old_id": 90, "new_id": None, "kept_ids": 0.95}],
        "people": {"true": 20, "tracks": [19, 20, 21]},
        "max_growth_mb": 5.0,
        "speed": [(float(t), 0.007) for t in range(end)],
        "untransformed": 0,
    }


class JudgeTest(unittest.TestCase):
    def failed(self, change):
        measured = copy.deepcopy(run())
        change(measured)
        return [text for ok, text in soak.judge(**measured) if not ok]

    def only(self, change, start):
        failed = self.failed(change)
        self.assertEqual(len(failed), 1, failed)
        self.assertTrue(failed[0].startswith(start), failed)

    def test_a_steady_run_passes(self):
        self.assertEqual(self.failed(lambda m: None), [])

    def test_what_grows_is_found(self):
        def leak(m):
            for s in m["samples"]:
                s["node_mb"] += 0.03 * s["t"]

        def files(m):
            m["samples"][-1]["files"] += 1

        def cpu(m):
            for s in m["samples"]:
                s["cpu_s"] = 0.04 * s["t"] * (1 + s["t"] / 900)  # +31 % from the second fifth to the last

        self.only(leak, "memory")
        self.only(files, "open files")
        self.only(cpu, "CPU time")

    def test_a_computer_that_becomes_slower_is_not_the_nodes_fault(self):
        def slower(m):
            for s in m["samples"]:
                s["cpu_s"] = 0.04 * s["t"] + 0.02 * max(s["t"] - 150, 0)
            m["speed"] = [(t, 0.007 if t < 150 else 0.0105) for t, _ in m["speed"]]

        def faster(m):  # and hides that the node becomes slower
            m["speed"] = [(t, 0.007 if t < 150 else 0.0050) for t, _ in m["speed"]]

        self.assertEqual(self.failed(slower), [])
        self.only(faster, "CPU time")
        self.only(lambda m: m.update(speed=[]), "CPU time")

    def test_what_a_pause_costs_is_found(self):
        self.only(lambda m: m.update(untransformed=1), "scans dropped")
        self.only(lambda m: m["faults"][2].update(recovered_s=2.0), "node paused")
        self.only(lambda m: m["faults"][2].update(kept_ids=0.3), "ids kept")

    def test_the_start_may_grow(self):
        def change(m):
            for s in m["samples"][:60]:
                s["node_mb"] = 40.0

        self.assertEqual(self.failed(change), [])

    def test_missing_and_late_tracks_are_found(self):
        def missing(m):
            m["delays"] = [d for k, d in enumerate(m["delays"]) if k % 40]

        def late(m):
            m["delays"] = [(t, 0.4 if k % 50 == 0 else d) for k, (t, d) in enumerate(m["delays"])]

        def none(m):
            m["delays"] = []

        self.only(missing, "scans with tracks")
        self.only(late, "detections to tracks")
        self.only(none, "scans with tracks")

    def test_an_engine_that_does_not_come_back_is_found(self):
        def slowly(m):
            m["faults"][0]["recovered_s"] = 3.0

        def never(m):
            m["faults"][1].update(recovered_s=None, new_id=None)

        def same_ids(m):
            m["faults"][1]["new_id"] = 3

        self.only(slowly, "engine killed")
        self.assertTrue(any(text.startswith("engine hanging: tracks again 0 of 1") for text in self.failed(never)))
        self.only(same_ids, "old ids")

    def test_a_wrong_number_of_tracks_is_found(self):
        self.only(lambda m: m["people"].update(tracks=[10, 10]), "tracks per simulated person")
        self.only(lambda m: m["people"].update(tracks=[]), "tracks per simulated person")


class SceneTest(unittest.TestCase):
    def test_the_robot_ends_where_it_starts_and_people_stay_visible(self):
        scans = soak.scene(people=30, hz=5)
        self.assertEqual(len(scans), 600)
        self.assertLess(math.dist(scans[0][:2], scans[-1][:2]), 0.1)
        self.assertAlmostEqual(sum(len(found) for *_, found in scans) / len(scans), 27, delta=1)
        self.assertEqual(scans, soak.scene(people=30, hz=5))


if __name__ == "__main__":
    unittest.main()
