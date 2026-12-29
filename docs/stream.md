# Tracking your own detections

`robot-perception stream` reads detections as JSON, one record per line, from
stdin and writes the tracks of every scan to stdout at once. `replay` does the
same with files. In ROS 2, use the [node](../ros2/robot_perception_ros) instead:
it writes these records itself.

You need a detector that gives 3D positions. The examples below are run by the
tests as they stand here.

## 1. The setup file

Save this as `setup.json`. For a LiDAR alone nothing has to be measured: the
tracks come out in the frame of the detections. The camera entries must be there,
but are not used.

```json
{
  "tracking_frame": "map",
  "lidar_frame": "map",
  "lidar_to_reference": [1, 0, 0, 0,  0, 1, 0, 0,  0, 0, 1, 0,  0, 0, 0, 1],
  "camera_frame": "unused",
  "camera_to_reference": [1, 0, 0, 0,  0, 1, 0, 0,  0, 0, 1, 0,  0, 0, 0, 1],
  "intrinsics": {"fx": 1, "fy": 1, "cx": 0.5, "cy": 0.5, "skew": 0, "image_width": 1, "image_height": 1},
  "near_plane": 0.1
}
```

For a camera without a LiDAR see [camera-only.md](camera-only.md).
With a camera, put in the real frames, extrinsics (row-major 4x4, sensor to
vehicle) and intrinsics; see [camera-lidar.md](camera-lidar.md#calibration-and-frames).

## 2. One record per scan

Save this as `detections.jsonl`: a person who walks past at 1 m/s, seen in four
scans.

```jsonl
{"type":"lidar_batch","schema_version":1,"sensor_id":1,"sequence":0,"event_time_ns":0,"arrival_time_ns":0,"frame_id":"map","detections":[{"position":[5.0,2.0,0.9],"covariance":[0.02,0,0,0,0.02,0,0,0,0.02],"class":2,"score":0.9}]}
{"type":"lidar_batch","schema_version":1,"sensor_id":1,"sequence":1,"event_time_ns":100000000,"arrival_time_ns":100000000,"frame_id":"map","detections":[{"position":[5.1,2.0,0.9],"covariance":[0.02,0,0,0,0.02,0,0,0,0.02],"class":2,"score":0.9}]}
{"type":"lidar_batch","schema_version":1,"sensor_id":1,"sequence":2,"event_time_ns":200000000,"arrival_time_ns":200000000,"frame_id":"map","detections":[{"position":[5.2,2.0,0.9],"covariance":[0.02,0,0,0,0.02,0,0,0,0.02],"class":2,"score":0.9}]}
{"type":"lidar_batch","schema_version":1,"sensor_id":1,"sequence":3,"event_time_ns":300000000,"arrival_time_ns":300000000,"frame_id":"map","detections":[{"position":[5.3,2.0,0.9],"covariance":[0.02,0,0,0,0.02,0,0,0,0.02],"class":2,"score":0.9}]}
```

| field | meaning |
| --- | --- |
| `schema_version` | 1 |
| `sensor_id` | any number, the same for every scan of the sensor |
| `sequence` | must grow with every scan |
| `event_time_ns` | when the scan was taken, in nanoseconds |
| `arrival_time_ns` | when the detections were ready, on the same clock; take `event_time_ns` if you do not know. `health` reports the difference as latency |
| `frame_id` | exactly the setup's `lidar_frame` |
| `detections` | may be empty. Send scans without detections too: otherwise they look like an outage of the sensor |
| `position` | centre of the box, metres |
| `covariance` | of the position, row-major 3x3, m². Unknown? 0.02 on the diagonal (0.15 m) for people, 0.09 (0.3 m) for vehicles; `health` tells when it is [too small](operations.md#too-small-position-errors) or [far too large](operations.md#too-large-position-errors) |
| `score` | the detector's confidence, 0 to 1 |
| `class` | optional number. The settings below that name classes, as in the ROS 2 node, take 1 car, 2 pedestrian, 3 bicycle, 4 van, 5 truck, 7 tram, 10 bus, 11 trailer, 12 motorcycle |
| `sensor_pose` | optional, for a robot that moves, see below |

Also possible: `shape` (needed for a camera and to find
[one object reported as two classes](operations.md#one-object-as-two-classes)),
[`velocity`](camera-lidar.md#measured-velocities), and
[`landmarks`](camera-lidar.md#ego-pose-correction-from-static-landmarks).

### If the robot moves

Track in a fixed frame (map or odometry). Otherwise standing people seem to
move whenever the robot does. Transform the detections into that frame with the
robot's pose at `event_time_ns`, and add the LiDAR's pose in it as `sensor_pose`
(row-major 4x4). Then the tracker also notices a pose that
[jumps](operations.md#ego-pose-jumps), freezes or is [late](operations.md#late-poses),
and knows distances and directions from the sensor. For recordings, the setup
can hold the poses instead: `"poses": [{"timestamp_ns": 0, "transform": [...]}, ...]`
(vehicle to world, interpolated); the detections then stay in the LiDAR's frame.

## 3. Track

```sh
robot-perception stream --setup setup.json \
  --initial-velocity-variance 1 --accel-spectral-density 0.5 --max-association-distance-m 1.0 \
  --recent-track-window-ns 0 --min-birth-distance-m 0.8 --max-speed-mps 4 \
  < detections.jsonl > tracks.jsonl
```

These are the ROS 2 node's settings for people at about 10 Hz; vehicles need
[others](operations.md#objects-other-than-people). The program is
`target/release/robot-perception` after `cargo build --release -p robot-perception`.

Each scan gives a `lidar_frame` record. The fields to start with:

| field | meaning |
| --- | --- |
| `tracks[].track_id` | stable id |
| `tracks[].lifecycle` | `tentative` (seen once: better ignored), `confirmed`, `lost` (not seen for a while, kept for its id) |
| `tracks[].position`, `velocity` | metres and m/s in the tracking frame |
| `tracks[].prediction_only` | no detection in this scan: the position is predicted |
| `tracks[].out_of_sight` | `true`: not seen because the sensor cannot see there now (covered, or outside the camera's image). Take it as still there, also when it is `lost`; for up to 3 s. Otherwise the field is missing |
| `tracks[].uncertainty` | standard deviations and the 95 % ellipse |
| `tracks[].id_change_probability` | how likely the id [moved to somebody else](operations.md#is-the-id-still-the-same-person) lately |
| `health.status`, `health.faults` | whether to trust the frame, see [operations.md](operations.md#frame-health) |

## From a program

Keep the process running, write one line per scan and flush:

```python
import json, subprocess, sys

FLAGS = ("--initial-velocity-variance 1 --accel-spectral-density 0.5 --max-association-distance-m 1.0 "
         "--recent-track-window-ns 0 --min-birth-distance-m 0.8 --max-speed-mps 4").split()
program = sys.argv[1] if len(sys.argv) > 1 else "robot-perception"
tracker = subprocess.Popen([program, "stream", "--setup", "setup.json", *FLAGS],
                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

def track(sequence, time_ns, positions):
    """Positions of the people in one scan -> the confirmed tracks."""
    detections = [{"position": p, "covariance": [0.02, 0, 0, 0, 0.02, 0, 0, 0, 0.02], "class": 2, "score": 0.9}
                  for p in positions]
    record = {"type": "lidar_batch", "schema_version": 1, "sensor_id": 1, "sequence": sequence,
              "event_time_ns": time_ns, "arrival_time_ns": time_ns, "frame_id": "map", "detections": detections}
    tracker.stdin.write(json.dumps(record) + "\n")
    tracker.stdin.flush()
    frame = json.loads(tracker.stdout.readline())
    if frame["health"]["status"] != "ok":
        print("check:", frame["health"]["faults"], file=sys.stderr)
    return [t for t in frame["tracks"] if t["lifecycle"] == "confirmed"]

for i in range(10):
    for t in track(i, i * 100_000_000, [[5 + 0.1 * i, 2.0, 0.9]]):
        print(t["track_id"], [round(x, 2) for x in t["position"]], [round(v, 2) for v in t["velocity"]])
```

A record that is refused gives no output line, and this loop would wait for
ever. That happens only with invalid records (next section); with
`--emit-diagnostics` each of them gives a `diagnostic` record instead, except for
lines that cannot be read at all.

## If nothing comes out

The reason is on stderr:

| message | meaning |
| --- | --- |
| `skipped: missing field ...` | the record lacks a required field |
| `frame_mismatch` | `frame_id` is not the setup's `lidar_frame` |
| `duplicate_batch` | `sequence` did not grow |
| `late_batch` | `event_time_ns` is older than that of the scan before |
| tracks stay `tentative` | all scans have the same time, or times in seconds or milliseconds instead of nanoseconds |
