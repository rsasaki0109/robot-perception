# Robot Perception

[![CI](https://github.com/rsasaki0109/robot-perception/actions/workflows/ci.yml/badge.svg)](https://github.com/rsasaki0109/robot-perception/actions/workflows/ci.yml)
![Rust 1.89+](https://img.shields.io/badge/Rust-1.89%2B-orange)
[![MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

**Multi-object tracking for robots, in Rust.** Feed `robot-perception` timestamped detections from a LiDAR or camera detector. Get track IDs, positions, velocities, and covariance in a common frame for 3D LiDAR tracking, or tracked image boxes in 2D. Camera detections can associate with 3D LiDAR tracks and supply class evidence.

[Try the camera demo](https://rsasaki0109.github.io/robot-perception/) · [CLI and Rust API](docs/usage.md) · [ROS 2](ros2/robot_perception_ros) · [Benchmark reproduction](docs/evaluation.md)

![Bird’s-eye comparison of two trackers on the same 16 seconds of CODa sequence 20. Red rings mark ID switches and arrows show estimated velocity.](assets/compare_ab3dmot.gif)

On this CODa clip, the AB3DMOT-style baseline made 25 ID switches with a median velocity error of 0.17 m/s. `robot-perception` with 0.5 s smoothing made 6 switches with 0.13 m/s error. Both use CODa PV-RCNN detections, with their detection settings selected on development data. See [Results](#results) for the full evaluation and its limits.

## Quick start

**Without Rust:** the [releases](https://github.com/rsasaki0109/robot-perception/releases) have the program ready to run for Linux with glibc 2.28 or newer (Ubuntu 20.04, Debian 10, JetPack 5), for `x86_64` and `aarch64` (Jetson, 64-bit Raspberry Pi OS):

```sh
tar xzf robot-perception-0.1.0-linux-$(uname -m).tar.gz
cd robot-perception-0.1.0-linux-$(uname -m)
./robot-perception cam-demo --out-dir cam-demo-out
```

**From source:** Clone the repository with Rust 1.89 or newer. The synthetic examples run on CPU.

```sh
git clone https://github.com/rsasaki0109/robot-perception.git
cd robot-perception
cargo run --release -p robot-perception -- cam-demo --out-dir cam-demo-out
```

Open `cam-demo-out/report.html` to compare LiDAR-only, camera-associated, and camera-assisted tracking. The run also generates a calibration file and a JSONL recording you can feed through the live interface.

```sh
cargo run --release -p robot-perception -- stream --setup cam-demo-out/setup.json \
  < cam-demo-out/inputs.jsonl > cam-demo-out/live-tracks.jsonl
```

Use the same stdin/stdout interface from a simulator or a detector process. Robot Native Engine's Go2 people example uses it in a closed-loop simulation. See [how to track your own detections](docs/stream.md), the [camera modes](docs/camera-lidar.md) and the [Go2 integration](https://github.com/rsasaki0109/RobotNativeEngine/blob/claude/relaxed-cerf-z71crt/examples/151_go2_people/README.md).

For standalone 2D and 3D tracking examples, run `cargo run -p robot-perception -- demo --out-dir demo-out` and open the generated HTML views.

## Ways to integrate

| Interface | Use it for |
| --- | --- |
| [CLI](docs/usage.md) | Live JSONL tracking, deterministic replay, evaluation, and HTML reports |
| [Rust crates](docs/architecture.md) | Embed the CPU-only tracker in a Rust application. The core depends on `nalgebra` and `thiserror`. |
| [ROS 2 node](ros2/robot_perception_ros) | Consume detections with TF and publish live tracks and optional delayed smoothed tracks |
| [Browser demo](https://rsasaki0109.github.io/robot-perception/) | Track people in image coordinates with the WebAssembly 2D tracker |

## Tracking options

- **Per-scan tracking** uses constant-velocity Kalman prediction, gated Hungarian assignment, and a timestamp-based track lifecycle.
- **Fixed-lag smoothing** estimates positions and velocities using subsequent scans. On the CODa evaluation, a five-scan lag (0.5 s) lowered median velocity error from 0.218 to 0.155 m/s on development windows and from 0.129 to 0.099 m/s on held-out windows.
- **Fixed-lag re-association** revisits recent assignment decisions to correct track identities.
- **Ego-pose correction** uses static landmarks supplied by the detector to reduce pose jitter. On the CODa pose-noise test (1° and 0.1 m), held-out HOTA was 0.767 with correction and 0.688 without.
- **Camera association** projects 3D track boxes into the image. Camera-assisted mode uses the associated detections as class evidence. The 3D position and its covariance are estimated from LiDAR measurements.

## Operating it on a robot

![Bird's-eye view of a crowd around a robot, tracked twice. The left half of the LiDAR is covered for 2 seconds. Without holding tracks everybody there gets a new id afterwards, with it 19 of 25 people keep theirs.](assets/blind_side.gif)

The left half of the view is removed from a CrowdBot recording for 2 s. The tracker reports `blind_sector` and holds the tracks there. Over 74 such pieces, 80 % of the people on the covered side have the same id one second later, 10 % without holding; 9 % have somebody else's. Who is who comes from tracking the same recording undisturbed, not from labels.

Every output frame says whether to trust it, and every track how uncertain it is:

```json
"health": {"status": "degraded", "faults": ["pose_delay"], "pose_delay_ms": 104.2, ...}
```

`status` is `ok`, `degraded` or `failed`. The ROS 2 node publishes the same as `/diagnostics`. What the tracker notices, and what it does about it:

| What goes wrong | Reported as | What the tracker does | What you can do |
| --- | --- | --- | --- |
| The detector or LiDAR stalls | `scan_gap`, `scan_rate_drop`, `high_latency`; without any input `input_timeout` (`stream --input-timeout-ms`) | [Holds the tracks](docs/operations.md#outages) for up to 5 s. After a 2 s outage 77 to 93 % of the people on CODa have the same id | Check the driver and the load |
| Detections are missing, false or frozen | `all_tracks_missed`, `tracks_missed`, `unmatched_detections`, `repeated_detections` | Goes on with what it gets | Check the detector |
| The detector often loses people, for example far away | no fault, but [`detection_gaps`](docs/operations.md#gaps-in-the-detections): pauses per minute, by distance | Bridges most of them | Improve the detector there rather than the tracker |
| One side of the LiDAR is covered | `blind_sector`, with its direction | Goes on with the rest | Clean or uncover the sensor |
| The ego pose jumps (relocalization, loop closure) | `pose_jump` | [Moves the tracks along](docs/operations.md#ego-pose-jumps): 97 to 100 % of the people keep their id | Apply `pose_jump_shift` to positions you remember |
| The heading is off for a moment, or the pose freezes | `heading_error`, `pose_frozen` | [Turns the tracks along](docs/operations.md#small-heading-errors) with a heading error | Check the localization |
| The ego poses are late or early | `pose_delay`, with the delay | Only reports it, unless you turn the [correction](docs/operations.md#correcting-late-poses) on: `--follow-pose-delay` | Put the time stamps right; until then use the correction |
| The position error you configured is too small, which costs ids | `position_std_too_small`, with the [value to use](docs/operations.md#too-small-position-errors) per class | Only reports it | Use that value |
| ... or far too large, which mixes people up and exaggerates the covariance | `position_std_too_large`, with a [value that is enough](docs/operations.md#too-large-position-errors) per class | Only reports it | Compare that value with measured positions, then lower yours |
| A detection, scan or time stamp is invalid | `detections_rejected`, `batch_rejected`, `time_outlier` | Skips it and goes on | Look at the stream's warnings |
| The clock goes back, or a log is played again | `timeline_reset` | [Starts afresh](docs/operations.md#timeline-resets) with new ids | Look for the people you follow again |
| The engine crashes, or is too slow (ROS 2 node) | an error or warning in `/diagnostics` | [Restarts it](docs/operations.md#engine-process-supervision-ros-2), or [skips scans](docs/operations.md#overload) instead of falling behind | Check the node's log and the load |

The faults were checked by [breaking recordings on purpose](docs/operations.md#does-it-notice-real-faults) and by counting [reports without a fault](docs/operations.md#how-often-does-it-report-without-a-fault). They need something to go by: `blind_sector` needs people who were tracked on that side, and `pose_delay` a robot that turns or changes its speed near tracked objects.

**Uncertainty.** Every track has its 6x6 covariance, standard deviations, a 95 % position ellipse, and `id_change_probability`: how likely it moved to another person within the last second. `robot-perception calibrate` scales the reported covariance to labelled data, so that the 95 % ellipse holds 95 % of the true positions, without changing the tracking.

**Off by default.** `--follow-pose-delay` corrects late poses, `--reacquire` gives a person who reappears the old id, `--adaptive-noise` learns the detection noise, and `--max-speed-mps` resets implausible velocities (on in the ROS 2 node).

**Vehicles and bicycles** need [their own motion settings and position error](docs/operations.md#objects-other-than-people). The ROS 2 node has them; add the classes to its `class_map`.

The whole list, the limits and the measurements are in [`docs/operations.md`](docs/operations.md).

## Results

### nuScenes (standard benchmark)

Pedestrians on the nuScenes validation split with the MEGVII detections
(nuScenes' official tracking baseline input), scored by the official devkit.
robot-perception's settings were chosen on half of the scenes and the other
half scored once; Chiu et al. ran with their published setting.

| tracker | held-out half AMOTA | AMOTP (m) | recall | MOTA | ID switches | whole split AMOTA |
| --- | --- | --- | --- | --- | --- | --- |
| AB3DMOT (official baseline results) | 0.109 | 1.738 | 0.242 | 0.135 | 448 | 0.094 |
| Chiu et al. (challenge winner, NeurIPS 2019) | 0.721 | 0.570 | 0.780 | 0.622 | 143 | 0.754 |
| **robot-perception** | **0.768** | **0.417** | **0.804** | **0.643** | **124** | **0.798** |

The detections' velocities are used as measurements (`--velocity-std`).
Vehicles, bicycles and pedestrians tracked together in one run: mean AMOTA
0.601 over the seven classes on the held-out half (0.573 without measured
velocities), with motion settings per class. An object the detector reports as two classes
is marked, so that it can be counted once.
Reproduction and the tuning steps: [`docs/evaluation.md`](docs/evaluation.md).

### Vehicles at 10 Hz (Argoverse 2)

PointPillars, trained on nuScenes, on 40 Argoverse 2 recordings (11 minutes)
that it has not seen: the vehicle settings of the ROS 2 node make 144 ID switches of vehicles,
the pedestrian settings 3269. A position error of 0.3 m for vehicles, now the
node's default, makes 42 % fewer switches than the 0.15 m used for people. The
detector's velocities, which help at nuScenes' 2 Hz, hardly do at 10 Hz. Details:
[`docs/evaluation.md`](docs/evaluation.md#vehicles-at-10-hz).

### CODa (robot)

Pedestrian tracking on 8 CODa windows, **same detector for every tracker**
(CODa PV-RCNN first stage on CPU). Velocity: median error against the
labels.

| tracker | detections (NMS IoU, score) | dev HOTA | dev IDF1 | dev ID switches | dev velocity (m/s) | held-out HOTA | held-out IDF1 | held-out ID switches | held-out velocity (m/s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Kalman + Mahalanobis gate | 0.1, >= 0.4 | 0.600 | 0.722 | 1151 | 0.224 | 0.745 | 0.888 | 22 | 0.129 |
| AB3DMOT-style | 0.1, >= 0.4 | 0.618 | 0.746 | 987 | 0.227 | 0.764 | 0.882 | 28 | 0.133 |
| robot-perception | 0.3, >= 0.5 | 0.628 | 0.772 | 773 | 0.218 | 0.777 | 0.902 | **18** | 0.129 |
| + 0.5 s smoothing | 0.3, >= 0.5 | 0.638 | 0.773 | 767 | 0.155 | **0.782** | 0.905 | **18** | **0.099** |
| **+ 0.5 s smoothing + pose correction** | 0.3, >= 0.5 | **0.640** | **0.793** | **562** | **0.153** | 0.774 | **0.908** | **18** | 0.102 |

robot-perception runs with distance association and no new track within 0.8 m
of a confirmed one, which absorbs the duplicate boxes of the looser NMS.
Each tracker uses the detection setting that is best for it on dev (5
windows); held-out (3 windows) was scored once per setting. Pose correction
helps where the given poses jitter (two dev windows) and costs a little where
they are clean (held-out). The detector was trained on most of these scans,
so absolute numbers are optimistic for every tracker. Details:
[`docs/evaluation.md`](docs/evaluation.md).

## How it works

Per LiDAR scan (details: [`docs/algorithms.md`](docs/algorithms.md),
[`docs/camera-lidar.md`](docs/camera-lidar.md)):

```mermaid
flowchart TD
  L["LiDAR detections<br/>(any 3D detector)"] --> N["Reorder by event time,<br/>transform to the tracking frame<br/>(calibration + ego pose)"]
  N --> P["Predict every track<br/>(constant-velocity Kalman, dt from timestamps)"]
  N -.->|"optional (pose-correction)"| PC["Pose correction: align the scan's static<br/>detections (poles, trees, bins) with a<br/>landmark map, robust least squares"]
  PC -.-> P
  P --> C["Cost per track × detection:<br/>distance to the prediction, 1 m gate<br/>(or squared Mahalanobis gate)<br/>+ optional class-prior and appearance terms"]
  C --> H["Hungarian assignment"]
  H -->|matched| U["Kalman update"]
  H -->|unmatched detection| B["Birth<br/>(score threshold, optional suppression<br/>next to confirmed tracks)"]
  H -->|unmatched track| M["Coast on the prediction"]
  U --> LC
  B --> LC
  M --> LC["Lifecycle, time based:<br/>tentative → confirmed → lost → deleted"]
  LC --> O["Tracks: stable ID, position,<br/>velocity, covariance"]
  LC -.->|"optional (smooth-lag)"| SM["Fixed-lag smoothing: each scan's states<br/>re-estimated with the next N scans<br/>(RTS pass over the track's factor graph)"]
  SM -.-> O2["Smoothed tracks, N scans later"]
  LC -.->|"optional (fgo-lag)"| F["Fixed-lag factor-graph re-association<br/>over the last N scans: swap / merge /<br/>split / drop when the cost drops"]
  F -.-> O
  CAM["Camera 2D detections"] --> A["Project track boxes into the image,<br/>match them to 2D detections"]
  LC --> A
  A -.->|"class evidence (soft prior)"| C
```

## Demos

<p align="center">
  <img src="assets/hero.gif" alt="robot-perception on a Clearpath Husky robot driving through a campus crowd (CODa sequence 20): camera frames with projected 3D track boxes (left), Ouster OS1-128 scan with pedestrian tracks in a bird's-eye view (right)" width="100%">
</p>
<p align="center"><em>Camera + LiDAR on a wheeled robot (CODa seq 20, Ouster OS1-128).</em></p>

<p align="center">
  <img src="assets/hero_mid360.gif" alt="robot-perception on GrandTour ETH-2: ANYmal quadruped with a Livox Mid-360 and a front camera among people in the ETH main hall" width="100%">
</p>
<p align="center"><em>Livox Mid-360 + camera on a quadruped (GrandTour ETH-2); see <a href="docs/mid360.md"><code>docs/mid360.md</code></a>.</em></p>

## Documentation

- [`docs/usage.md`](docs/usage.md): CLI, Rust API, input/output, algorithm overview
- [`docs/stream.md`](docs/stream.md): tracking your own detections, step by step
- [`docs/operations.md`](docs/operations.md): failure detection, uncertainty output, recovery, vehicles
- [`docs/architecture.md`](docs/architecture.md): design, scope, assumptions, limitations, references
- [`docs/algorithms.md`](docs/algorithms.md), [`docs/data-format.md`](docs/data-format.md), [`docs/camera-lidar.md`](docs/camera-lidar.md)
- [`docs/datasets.md`](docs/datasets.md), [`docs/evaluation.md`](docs/evaluation.md), [`docs/detector_training.md`](docs/detector_training.md)
- [`ROADMAP.md`](ROADMAP.md)

## License

Code: MIT OR Apache-2.0, at your option ([LICENSE-MIT](LICENSE-MIT),
[LICENSE-APACHE](LICENSE-APACHE)). The animations contain dataset images:
CODa ([CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/),
Zhang et al.) and [GrandTour](https://grand-tour.leggedrobotics.com) (MIT).
`assets/blind_side.gif` shows point clouds and detections of
[CrowdBot_v2](https://zenodo.org/records/17694140) by Wojcikiewicz, Billard and
Paez-Granados ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), with half of the view removed
and our tracks added.
