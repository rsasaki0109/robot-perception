# Robot Perception

[![CI](https://github.com/rsasaki0109/robot-perception/actions/workflows/ci.yml/badge.svg)](https://github.com/rsasaki0109/robot-perception/actions/workflows/ci.yml)
![Rust 1.89+](https://img.shields.io/badge/Rust-1.89%2B-orange)
![ROS 2 Humble | Jazzy | Kilted](https://img.shields.io/badge/ROS%202-Humble%20%7C%20Jazzy%20%7C%20Kilted-22314E)
[![MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

**Who is around the robot, where are they going, and can it trust what it sees?**

![A robot in a street market, seen from behind and above. First its raw LiDAR points; then every person gets a colour and an arrow; then the ground around them turns red where the robot should not drive; then the left half of the LiDAR is covered, a panel says "degraded, blind_sector", and the people there stay as dashed outlines; then the view comes back and they have the same colours as before.](assets/perception.webp)

Robot Perception stands between your detector and your robot's decisions. It turns single detections
from LiDAR and camera into a steady picture of the people and vehicles around the robot, says how
certain that picture is, notices when a sensor or the localization fails, and hands the result to
[Nav2](ros2/robot_perception_nav2) or to your own program. It runs on the CPU, in Rust.

> **What you see:** 10 seconds of a real recording, a Qolo robot in a street market (CrowdBot), with the detections published with it.
> The colours, arrows and the panel are the output of this repository; the red areas are drawn with the formulas of its Nav2 layer, not by Nav2 itself. The cover is not real: we removed the left half of the data for 2 s.
> Of the 21 people there who were seen again, 20 kept their identity; [over 74 such pieces](docs/operations.md#one-side-blind) it is 80 %, and 9 % got somebody else's. Who is who comes from tracking the same recording undisturbed, not from labels.

[Quick start](#quick-start) · [ROS 2 and Nav2](#on-a-ros-2-robot) · [What it does when things break](#when-things-break) · [How good is it?](#how-good-is-it) · [Browser demo](https://rsasaki0109.github.io/robot-perception/) · [Documentation](#documentation)

## What your robot gets

| The robot asks | It gets |
| --- | --- |
| **Who is there?** | People, bicycles and vehicles, each with an id that stays the same while they are around, and through [outages of the sensor](docs/operations.md#outages) |
| **Where are they going?** | Position and velocity in a fixed frame while the robot itself moves; [smoothed](docs/evaluation.md#fixed-lag-smoothing-coda) half a second later if you want it more exact |
| **Where should I not drive?** | A [Nav2 costmap layer](ros2/robot_perception_nav2) with the people now and in the next 1.5 s |
| **How sure is that?** | [Covariance](docs/operations.md#uncertainty-output) for every object, which can be calibrated against your data, and the probability that two people were mixed up |
| **Can I trust my sensors?** | [`health`](docs/operations.md#failure-detection) with every scan: a covered LiDAR, a frozen detector, late or jumping poses, and what to do about it |

```mermaid
flowchart LR
  L["LiDAR detections"] --> RP
  C["Camera detections<br/>(optional)"] --> RP
  T["Ego pose"] --> RP
  subgraph RP["Robot Perception"]
    direction TB
    A["Align in time and space"] --> B["Follow every object"] --> D["Estimate motion<br/>and uncertainty"]
    H["Watch sensors, poses<br/>and itself"]
  end
  RP --> N["Nav2 costmap"]
  RP --> O["Your program<br/>(ROS 2, JSON, Rust)"]
  RP --> G["Health and /diagnostics"]
```

**What it is not:** it has no detector and no localization of its own. You bring 3D detections, for example from
CenterPoint or PV-RCNN, and the robot's pose. It is not a safety function either: keep a certified sensor for that.

## Quick start

### Without a robot

With Rust 1.89 or newer; the data is synthetic:

```sh
git clone https://github.com/rsasaki0109/robot-perception.git
cd robot-perception
cargo run --release -p robot-perception -- cam-demo --out-dir cam-demo-out
```

Open `cam-demo-out/report.html`. The run also writes a calibration file and a recording, which you can
feed through the live interface: detections go in as JSON lines, and each scan's objects and health come out.

```sh
cargo run --release -p robot-perception -- stream --setup cam-demo-out/setup.json \
  < cam-demo-out/inputs.jsonl > cam-demo-out/live-tracks.jsonl
```

[Your own detections, step by step](docs/stream.md) works the same way, from any language.

### On a ROS 2 robot

The node takes `vision_msgs/Detection3DArray` and TF:

```sh
cargo build --release -p robot-perception
ln -s "$PWD"/ros2/robot_perception_{ros,nav2} ~/ros2_ws/src/
sudo apt install ros-$ROS_DISTRO-{vision-msgs,derived-object-msgs,nav2-costmap-2d}
engine=$PWD/target/release/robot-perception
cd ~/ros2_ws
colcon build --packages-select robot_perception_ros robot_perception_nav2
source install/setup.bash
ros2 launch robot_perception_ros tracker.launch.py \
  detections:=/your/detector/output engine_executable:=$engine
```

To let Nav2 drive around the people, add the layer to its parameters:

```yaml
local_costmap:
  local_costmap:
    ros__parameters:
      plugins: ["obstacle_layer", "tracks_layer", "inflation_layer"]
      tracks_layer:
        plugin: "robot_perception_nav2::TracksLayer"
```

If the picture is older than half a second, the layer makes Nav2 stop instead of driving on as if nobody were there.
More: [the node](ros2/robot_perception_ros), [the Nav2 layer](ros2/robot_perception_nav2),
[example programs](ros2/robot_perception_ros#using-the-tracks-in-your-program) in Python and C++.

## When things break

Sensors get covered, detectors stall, localization jumps. Every scan comes with a verdict:

```json
"health": {"status": "degraded", "faults": ["pose_delay"], "pose_delay_ms": 104.2, ...}
```

| What happens | What it does |
| --- | --- |
| The LiDAR or detector is silent for 2 s | Remembers everybody; 77 to 93 % have the same id afterwards |
| One side of the LiDAR is covered | Says which side, and remembers the people there |
| The localization jumps | Moves the picture along: 97 to 100 % keep their id |
| Poses arrive late | Measures the delay, and corrects it if you like |
| Your error model is wrong | Says which value fits |
| The engine or the node crashes, or cannot keep up | Starts again, or skips scans instead of falling behind |

These were measured by [breaking recordings on purpose](docs/operations.md#does-it-notice-real-faults).
All faults, their codes and remedies: [what goes wrong, and what to do](docs/operations.md#what-goes-wrong-and-what-to-do).

## How good is it?

- **nuScenes**, pedestrians, with the official baseline's detections and scoring: AMOTA **0.798** on the validation split,
  0.754 for the winner of the 2019 challenge (Chiu et al.), 0.094 for AB3DMOT. On the half that was not used for
  choosing settings: 0.768, 0.721 and 0.109.
- **CODa**, a robot on a campus: 18 identity switches on held-out data, 28 for an AB3DMOT-style tracker with the same detector,
  each with its best detection threshold. Velocity error 0.13 m/s for both, 0.10 m/s if the output may come 0.5 s later (smoothing).
- **With Nav2**, simulated: a person crossed the robot's way in 23 runs. The robot came closer than 0.5 m in 7 of them without the layer
  and no other sensor, in none with it.
- **Speed**: 200 simulated people at 10 scans/s come out of the ROS 2 node about 20 ms after their detections, on 4 CPU cores.

Tables, limits and how to repeat them: [evaluation](docs/evaluation.md), [Nav2 runs](ros2/robot_perception_nav2#measured),
[load](docs/operations.md#overload).

## On other robots

<p align="center">
  <img src="assets/hero.webp" alt="A Clearpath Husky drives through a campus crowd: the camera image with 3D boxes around people on the left, the LiDAR scan from above on the right" width="100%">
</p>
<p align="center"><em>Camera and LiDAR on a wheeled robot (Clearpath Husky, Ouster OS1-128; CODa)</em></p>

<p align="center">
  <img src="assets/hero_mid360.webp" alt="An ANYmal quadruped among people in the ETH main hall: camera image with 3D boxes on the left, LiDAR scan from above on the right" width="100%">
</p>
<p align="center"><em>A Livox Mid-360 and a camera on a quadruped (ANYmal; GrandTour), see <a href="docs/mid360.md">its page</a></em></p>

## Documentation

| | |
| --- | --- |
| **Use it** | [Your own detections](docs/stream.md) · [CLI and Rust API](docs/usage.md) · [ROS 2 node](ros2/robot_perception_ros) · [Nav2 layer](ros2/robot_perception_nav2) · [Go2 simulation](https://github.com/rsasaki0109/RobotNativeEngine/blob/claude/relaxed-cerf-z71crt/examples/151_go2_people/README.md) |
| **Operate it** | [Faults, uncertainty, recovery, vehicles, load](docs/operations.md) |
| **Understand it** | [Architecture](docs/architecture.md) · [Algorithms](docs/algorithms.md) · [Camera and LiDAR](docs/camera-lidar.md) · [Data format](docs/data-format.md) |
| **Check it** | [Evaluation](docs/evaluation.md) · [Datasets](docs/datasets.md) · [Training a detector](docs/detector_training.md) |
| **What is next** | [Roadmap](ROADMAP.md) · [Changelog](CHANGELOG.md) |

## License

Code: MIT OR Apache-2.0, at your option ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)).

The animations contain data of others: `perception.webp` and `blind_side.gif` show point clouds and detections of
[CrowdBot_v2](https://zenodo.org/records/17694140) by Wojcikiewicz, Billard and Paez-Granados
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), with half of the view removed for a while and our output added;
`hero.webp` and `compare_ab3dmot.gif` images of CODa ([CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), Zhang et al.);
`hero_mid360.webp` images of [GrandTour](https://grand-tour.leggedrobotics.com) (MIT).
