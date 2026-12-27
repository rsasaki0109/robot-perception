#!/usr/bin/env python3
"""Runs the ROS 2 node for a long time with simulated people, stops its engine
now and then, and checks that nothing gets worse.

    source /opt/ros/<version>/setup.bash
    cargo build --release
    scripts/soak/soak.py                                # 5 min
    scripts/soak/soak.py --minutes 120 --people 200 --hz 10
    scripts/soak/soak.py -- -p smooth_lag:=5 -p reacquire:=true

What follows `--` goes to the node. It runs from the source tree with the engine
in target/release (or $ROBOT_PERCEPTION), on this computer only and in a ROS
domain of its own. Every --fault-every seconds something is stopped, by turns:
the engine is killed, the engine is made to hang, the whole node stands still
for a moment.

The last fifth of the run is compared with its second fifth, after the warm-up.
A leak shows only if it adds up to --max-growth-mb between them, so a change
that may leak needs a run of hours. The CPU time also follows the speed of the
computer: a fixed calculation that runs next to the node takes that out, to
about 15 %.

Exit code: 0 all checks passed, 1 one failed, 2 it could not run.
"""

import argparse
from bisect import bisect
from collections import deque
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = Path(os.environ.get("SOAK_PACKAGE", ROOT / "ros2" / "robot_perception_ros"))  # another copy to compare
LOOP_S = 120.0  # the simulated scene repeats after this time
WARM_UP = 0.2  # share of the run that is not compared with its end
MAX_CPU_GROWTH = 1.25  # on a computer that stays as fast
MIN_ANSWERED = 0.99
MAX_P99_S = 0.25
# Until tracks come again after the engine is gone (the node waits 0.5 s before
# it starts another), and until the node kills an engine that hangs.
MAX_RECOVERY_S = 2.0
ENGINE_TIMEOUT_S = 5.0
FAULTS = ("killed", "hanging", "paused")
PAUSE_S = 0.4
MIN_KEPT_IDS = 0.5  # some people come and go in the meantime, of few people a large share


def scene(people, hz, seconds=LOOP_S, seed=0):
    """[(robot x, robot y, robot yaw, [detections in the robot frame])] for every
    scan. The robot drives a circle. People cross the
    area on straight lines and others come for those who leave; 10 % of the
    detections are missing."""
    r = random.Random(seed)
    half = max(8.0, math.sqrt(people / 0.1) / 2)

    def person(start):
        angle, speed = r.uniform(-math.pi, math.pi), r.uniform(0.5, 1.6)
        return [start, start + r.uniform(20.0, 60.0), r.uniform(-half, half), r.uniform(-half, half),
                speed * math.cos(angle), speed * math.sin(angle)]

    crowd = [person(-r.uniform(0.0, 20.0)) for _ in range(people)]
    scans = []
    for k in range(int(seconds * hz)):
        t = k / hz
        yaw = 2 * math.pi * t / seconds
        x, y = 3 * math.sin(yaw), 3 - 3 * math.cos(yaw)
        found = []
        for i, (start, end, px, py, vx, vy) in enumerate(crowd):
            if t > end:
                crowd[i] = person(t)
            if r.random() < 0.1:
                continue
            dx = px + vx * (t - start) + r.gauss(0, 0.05) - x
            dy = py + vy * (t - start) + r.gauss(0, 0.05) - y
            found.append((dx * math.cos(yaw) + dy * math.sin(yaw), dy * math.cos(yaw) - dx * math.sin(yaw), 0.9))
        scans.append((x, y, yaw, found))
    return scans


def reference():
    """Prints every second when it is and how much CPU time a fixed calculation
    took, of the kind the node does. It is done in small pieces 20 times per
    second, as the node works: a piece takes up to twice as long as another,
    depending on what the processor did before. Ends with the program that
    reads it."""
    r = random.Random(0)
    line = json.dumps([{"id": i, "position": [r.random() for _ in range(3)],
                        "covariance": [[r.random() for _ in range(6)] for _ in range(6)]} for i in range(40)])
    while True:
        start = time.thread_time()
        for _ in range(20):
            time.sleep(0.05)
            tracks = json.loads(line)
            [2.0 * x for track in tracks for row in track["covariance"] for x in row]
            json.dumps(tracks)
        print(time.monotonic(), time.thread_time() - start, flush=True)


def percentile(values, share):
    ordered = sorted(values)
    return ordered[min(int(len(ordered) * share), len(ordered) - 1)]


def judge(samples, delays, faults, sent, people, max_growth_mb, speed, untransformed):
    """[(ok, text)] of a run.

    samples: per second {"t", "node_mb", "threads", "files", "cpu_s"}
    delays: [(t of the scan, s until its tracks)]; sent: [t] of all scans
    faults: [{"t", "kind", "recovered_s" or None, "old_id", "new_id"}], with
        "kept_ids" (a share) in place of the ids for a pause of the node
    people: {"true": number of simulated people, "tracks": [numbers of tracks]}
    speed: [(t, CPU time of the fixed calculation)]
    untransformed: scans that the node dropped for want of a transform
    """
    results = []

    def check(ok, text):
        results.append((bool(ok), text))

    end = samples[-1]["t"]
    first = [s for s in samples if WARM_UP * end <= s["t"] < 2 * WARM_UP * end]
    last = [s for s in samples if s["t"] >= (1 - WARM_UP) * end]

    def mean(part, key):
        return statistics.fmean(s[key] for s in part)

    growth, apart = mean(last, "node_mb") - mean(first, "node_mb"), mean(last, "t") - mean(first, "t")
    check(growth <= max_growth_mb, f"memory of the node: {mean(first, 'node_mb'):.1f} MB, at the end "
          f"{mean(last, 'node_mb'):.1f} MB ({growth:+.1f} MB in {apart / 60:.0f} min)")
    for key, name in (("threads", "threads"), ("files", "open files")):
        a, b = max(s[key] for s in first), max(s[key] for s in last)
        check(b <= a, f"{name} of the node: {a}, at the end {b}")

    # Scans while the engine is away have no tracks, or late ones, and cost less.
    def undisturbed(t):
        return t > 2.0 and not any(-0.5 <= t - f["t"] <= (f["recovered_s"] or math.inf) + 1.0 for f in faults)

    def cpu(part):
        steps = [(a, b) for a, b in zip(part, part[1:]) if undisturbed(a["t"]) and undisturbed(b["t"])]
        scans = sum(bisect(sent, b["t"]) - bisect(sent, a["t"]) for a, b in steps)
        return sum(b["cpu_s"] - a["cpu_s"] for a, b in steps) / max(scans, 1) * 1e3

    def fixed(part):
        return statistics.fmean([s for t, s in speed if part[0]["t"] <= t <= part[-1]["t"]] or [math.nan])

    a, b, slower = cpu(first), cpu(last), fixed(last) / fixed(first)
    check(b <= MAX_CPU_GROWTH * slower * a, f"CPU time of the node per scan: {a:.1f} ms, at the end {b:.1f} ms; "
          f"{100 * (b / a / slower - 1):+.0f} % without the change of the computer's speed ({100 * (slower - 1):+.0f} %)")

    expected = sum(map(undisturbed, sent))
    kept = [d for t, d in delays if undisturbed(t)]
    check(len(kept) >= MIN_ANSWERED * expected and expected,
          f"scans with tracks: {len(kept)} of {expected} (without those around a fault)")
    check(untransformed == 0, f"scans dropped for want of a transform: {untransformed}")
    if kept:
        p99 = percentile(kept, 0.99)
        check(p99 <= MAX_P99_S, f"detections to tracks: median {statistics.median(kept) * 1e3:.0f} ms, "
              f"99 % within {p99 * 1e3:.0f} ms, worst {max(kept) * 1e3:.0f} ms")
    for name, kind, limit in (("engine", "killed", MAX_RECOVERY_S),
                              ("engine", "hanging", MAX_RECOVERY_S + ENGINE_TIMEOUT_S),
                              ("node", "paused", 1.0 + PAUSE_S)):
        times = [f["recovered_s"] for f in faults if f["kind"] == kind]
        if times:
            back = [t for t in times if t is not None]
            check(len(back) == len(times) and max(back) <= limit,
                  f"{name} {kind}: tracks again {len(back)} of {len(times)} times"
                  + (f", after at most {max(back):.1f} s" if back else ""))
    stops = [f for f in faults if f["kind"] != "paused"]
    reused = [f for f in stops if f["new_id"] is not None and f["new_id"] <= f["old_id"]]
    check(not reused, f"old ids used again after {len(reused)} of {len(stops)} stops of the engine")
    kept_ids = [f["kept_ids"] for f in faults if f.get("kept_ids") is not None]
    if kept_ids:
        check(min(kept_ids) >= MIN_KEPT_IDS, f"ids kept in a pause of the node: at least {100 * min(kept_ids):.0f} %")
    share = statistics.median(people["tracks"]) / people["true"] if people["tracks"] else 0.0
    check(0.8 <= share <= 1.2, f"tracks per simulated person (median): {share:.2f}")
    return results


def process(pid):
    """Memory, threads, open files and CPU time of a process."""
    status = dict(line.split(":", 1) for line in Path(f"/proc/{pid}/status").read_text().splitlines())
    times = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return {"node_mb": int(status["VmRSS"].split()[0]) / 1024, "threads": int(status["Threads"]),
            "files": len(os.listdir(f"/proc/{pid}/fd")),
            "cpu_s": (int(times[11]) + int(times[12])) / os.sysconf("SC_CLK_TCK")}


def child(pid):
    """The engine: the only child of the node."""
    for task in Path(f"/proc/{pid}/task").glob("*/children"):
        children = task.read_text().split()
        if children:
            return int(children[0])
    return None


class Run:
    """Feeds the node and writes down what comes back."""

    def __init__(self, args, node_process):
        import rclpy
        from derived_object_msgs.msg import ObjectWithCovarianceArray
        from diagnostic_msgs.msg import DiagnosticArray
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from tf2_ros import TransformBroadcaster
        from vision_msgs.msg import Detection3DArray
        from visualization_msgs.msg import MarkerArray

        self.args, self.process = args, node_process
        self.waiting, self.delays, self.sent = {}, [], []
        self.samples, self.faults, self.track_counts = [], [], []
        self.fault, self.highest_id, self.received = None, 0, 0
        self.ids, self.untransformed, self.speed, self.start = set(), 0, [], math.inf
        self.lock = threading.Lock()
        rclpy.init()
        self.node = Node("soak")
        self.tf = TransformBroadcaster(self.node)
        self.publisher = self.node.create_publisher(Detection3DArray, "detections", 10)
        # Raw: decoding every message would take longer than making it, and the
        # delay of this program would count as the node's.
        self.node.create_subscription(ObjectWithCovarianceArray, "tracks", self.on_tracks, 50, raw=True)
        self.node.create_subscription(MarkerArray, "tracks/markers", lambda data: None, 10, raw=True)
        self.node.create_subscription(DiagnosticArray, "/diagnostics", self.on_diagnostics, 10)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        threading.Thread(target=self.executor.spin, daemon=True).start()

    def on_diagnostics(self, message):
        if time.monotonic() - self.start > 3.0:  # the first transforms may come late
            for found in re.findall(r"no transform to \S+: (\d+)", " ".join(s.message for s in message.status)):
                self.untransformed += int(found)

    def read_speed(self, lines):
        for line in lines:
            now, seconds = map(float, line.split())
            if now > self.start:
                self.speed.append((now - self.start, seconds))

    def on_tracks(self, data):
        from derived_object_msgs.msg import ObjectWithCovarianceArray
        from rclpy.serialization import deserialize_message
        now = time.monotonic()
        with self.lock:
            scan = self.waiting.pop(struct.unpack_from("<iI", data, 4), None)
        if scan is None:
            return
        self.delays.append((scan - self.start, now - scan))
        self.received += 1
        fault = self.fault
        # Scans sent before the stop can still come out just after it.
        restarted = fault is not None and scan - self.start > fault["t"]
        if self.received % int(self.args.hz) and not restarted:
            return
        ids = [o.id for o in deserialize_message(data, ObjectWithCovarianceArray).objects]
        if restarted:
            if not ids:
                return
            fault["recovered_s"] = now - self.start - fault["t"]
            if fault["kind"] == "paused":
                fault["kept_ids"] = len(self.ids.intersection(ids)) / max(len(self.ids), 1)
            else:
                fault["new_id"] = min(ids)
            self.fault = None
        elif fault is None and ids:
            self.track_counts.append(len(ids))
        self.highest_id = max([self.highest_id, *ids])
        self.ids = set(ids)

    def messages(self):
        """The scans of `scene`: (pose, serialized detections), to be stamped."""
        from rclpy.serialization import serialize_message
        from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose
        out = []
        for x, y, yaw, found in scene(self.args.people, self.args.hz):
            array = Detection3DArray()
            array.header.frame_id = "base_link"
            for position in found:
                detection, hypothesis = Detection3D(), ObjectHypothesisWithPose()
                center = detection.bbox.center.position
                center.x, center.y, center.z = position
                hypothesis.hypothesis.class_id, hypothesis.hypothesis.score = "person", 0.9
                detection.results.append(hypothesis)
                array.detections.append(detection)
            out.append(((x, y, yaw), bytearray(serialize_message(array))))
        return out

    def cause_fault(self, t):
        engine = child(self.process.pid)
        if engine is None:
            return
        kind = FAULTS[len(self.faults) % len(FAULTS)]
        self.fault = {"t": t, "kind": kind, "recovered_s": None, "old_id": self.highest_id, "new_id": None}
        self.faults.append(self.fault)
        if kind == "paused":
            self.process.send_signal(signal.SIGSTOP)
            threading.Timer(PAUSE_S, self.process.send_signal, [signal.SIGCONT]).start()
        else:
            os.kill(engine, signal.SIGSTOP if kind == "hanging" else signal.SIGKILL)

    def feed(self):
        from geometry_msgs.msg import TransformStamped
        scans = self.messages()
        deadline = time.monotonic() + 20.0
        while not self.publisher.get_subscription_count():
            if self.process.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("the node did not start")
            time.sleep(0.05)
        time.sleep(1.0)
        end, hz = self.args.minutes * 60.0, self.args.hz
        next_sample, next_fault, next_line = 0.0, self.args.fault_every or math.inf, 60.0
        self.start = time.monotonic()
        for k in range(int(end * hz)):
            time.sleep(max(0.0, self.start + k / hz - time.monotonic()))
            t = time.monotonic() - self.start
            if self.process.poll() is not None:
                return
            (x, y, yaw), data = scans[k % len(scans)]
            stamp = self.node.get_clock().now()
            transform = TransformStamped()
            transform.header.stamp, transform.header.frame_id = stamp.to_msg(), "odom"
            transform.child_frame_id = "base_link"
            transform.transform.translation.x, transform.transform.translation.y = x, y
            transform.transform.rotation.z, transform.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            self.tf.sendTransform(transform)
            key = divmod(stamp.nanoseconds, 10**9)
            struct.pack_into("<iI", data, 4, *key)
            with self.lock:
                self.waiting[key] = time.monotonic()
            self.sent.append(self.waiting[key] - self.start)
            self.publisher.publish(bytes(data))
            if t >= next_sample:
                next_sample += 1.0
                self.samples.append({"t": t, **process(self.process.pid)})
                with self.lock:
                    old = [key for key, sent in self.waiting.items() if time.monotonic() - sent > 30.0]
                    for key in old:
                        del self.waiting[key]
            # Long enough before the end to see the tracks come again.
            if t >= next_fault and t < end - 2 * (ENGINE_TIMEOUT_S + MAX_RECOVERY_S):
                next_fault += self.args.fault_every
                self.cause_fault(t)
            if t >= next_line:
                next_line += 60.0
                print(f"{t / 60:.0f} min: {self.samples[-1]['node_mb']:.1f} MB, {len(self.delays)} of "
                      f"{len(self.sent)} scans with tracks", flush=True)
        time.sleep(1.0)

    def close(self):
        import rclpy
        self.executor.shutdown()
        self.node.destroy_node()
        rclpy.shutdown()


def shut_down(node_process):
    """(ok, text): whether Ctrl-C ends the node and its engine."""
    if node_process.poll() is not None:
        return False, f"the node ended by itself with code {node_process.returncode}"
    engine = child(node_process.pid)
    node_process.send_signal(signal.SIGINT)
    try:
        code = node_process.wait(10.0)
    except subprocess.TimeoutExpired:
        node_process.kill()
        node_process.wait()
        return False, "the node did not end within 10 s after Ctrl-C"
    left = engine is not None and Path(f"/proc/{engine}").exists()
    return code == 0 and not left, f"the node ended after Ctrl-C with code {code}" + (", its engine did not" if left else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--minutes", type=float, default=5.0)
    parser.add_argument("--people", type=int, default=40)
    parser.add_argument("--hz", type=float, default=20.0, help="scans per second")
    parser.add_argument("--fault-every", type=float, default=60.0, metavar="SECONDS",
                        help="kill or stop the engine or pause the node this often; 0: never")
    parser.add_argument("--max-growth-mb", type=float, default=5.0)
    parser.add_argument("--json", type=Path, help="write the measurements to this file")
    parser.add_argument("node_args", nargs="*", metavar="-- -p name:=value")
    args = parser.parse_args()
    if args.minutes < 1 or args.hz < 1 or args.people < 1:
        parser.error("needs at least 1 minute, 1 scan/s and 1 person")
    if 0 < args.fault_every < 20:
        parser.error("--fault-every: at least 20 s, or 0")
    engine = Path(os.environ.get("ROBOT_PERCEPTION", ROOT / "target" / "release" / "robot-perception"))
    if not engine.exists():
        print(f"no engine at {engine}: cargo build --release", file=sys.stderr)
        return 2
    os.environ.update(ROS_LOCALHOST_ONLY="1", ROS_DOMAIN_ID=str(1 + os.getpid() % 100))
    try:
        import rclpy  # noqa: F401
    except ImportError:
        print("ROS 2 is not sourced", file=sys.stderr)
        return 2
    paths = [str(PACKAGE), *filter(None, [os.environ.get("PYTHONPATH")])]
    command = [sys.executable, "-m", "robot_perception_ros.tracker_node", "--ros-args",
               "-p", f"engine_executable:={engine}", "-p", f"engine_timeout:={ENGINE_TIMEOUT_S}", *args.node_args]
    with tempfile.NamedTemporaryFile("w+", prefix="soak-", suffix=".log") as log:
        # In its own session: Ctrl-C reaches it only through `shut_down`.
        node = subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True,
                                env={**os.environ, "PYTHONPATH": os.pathsep.join(paths)})
        run = Run(args, node)
        fixed = subprocess.Popen([sys.executable, "-c", "import soak; soak.reference()"], stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, text=True, cwd=Path(__file__).parent)
        threading.Thread(target=run.read_speed, args=[fixed.stdout], daemon=True).start()
        try:
            run.feed()
            ended = shut_down(node)
        except RuntimeError as error:
            log.seek(0)
            print(f"{error}:\n{log.read()[-2000:]}", file=sys.stderr)
            return 2
        finally:
            if node.poll() is None:
                node.kill()
                node.wait()
            fixed.kill()
            fixed.wait()
            run.close()
        results = [ended]
        if len(run.samples) >= 30:
            results += judge(run.samples, run.delays, run.faults, run.sent,
                             {"true": args.people, "tracks": run.track_counts}, args.max_growth_mb,
                             run.speed, run.untransformed)
        for ok, text in results:
            print("ok    " if ok else "FAILED", text)
        if args.json:
            args.json.write_text(json.dumps({"results": results, "samples": run.samples, "faults": run.faults,
                                             "delays": run.delays, "tracks": run.track_counts, "speed": run.speed}))
        if all(ok for ok, _ in results):
            return 0
        log.seek(0)
        print("\nend of the node's log:\n" + "".join(deque(log, 20)))
        return 1


if __name__ == "__main__":
    sys.exit(main())
