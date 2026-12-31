# Robot Perception

[![CI](https://github.com/rsasaki0109/robot-perception/actions/workflows/ci.yml/badge.svg)](https://github.com/rsasaki0109/robot-perception/actions/workflows/ci.yml)
![Rust 1.89+](https://img.shields.io/badge/Rust-1.89%2B-orange)
![ROS 2 Humble | Jazzy | Kilted](https://img.shields.io/badge/ROS%202-Humble%20%7C%20Jazzy%20%7C%20Kilted-22314E)
[![MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

**Who is around the robot, where are they going, and can it trust what it sees?**

![A shopping street from a camera. Every person gets a ring on the ground with an arrow, and their distance; below, the same people in space, seen from behind the robot. Then the ground around them turns red where the robot should not drive. Then the camera is covered, health says "degraded", and the people stay as dashed outlines until the view is back.](assets/camera.webp)

Robot Perception stands between your detector and your robot's decisions. It turns single detections into a steady
picture of the people around the robot, in metres, says how certain that picture is, notices when a
sensor or the localization fails, and hands the result to [Nav2](ros2/robot_perception_nav2) or to your own
program. **[One camera is enough to start](docs/camera-only.md)**; it sees only what is ahead, two also see who comes from the side, and [among several people](docs/camera-only.md#among-several-people) take a LiDAR. With a LiDAR it is more exact, looks
all around and also follows vehicles.
It runs on the CPU, in Rust.

> **What you see:** 11 seconds from one camera (KITTI), people found by YOLOX. No LiDAR is used.
> Rings, distances (± one standard deviation), arrows and health are the output of this repository; the red areas are drawn with the formulas
> of its Nav2 layer, not by Nav2 itself. Some people sit in cafés, and those partly out of the image are placed only roughly.
> The cover is not real: we removed the detections for 1.5 s. Of the 9 people followed before and still in view a second after it, 7 kept their identity.

[Quick start](#quick-start) · **[Onto your robot, step by step](docs/deploy.md)** · [ROS 2 and Nav2](#on-a-ros-2-robot) · [What it does when things break](#when-things-break) · [How good is it?](#how-good-is-it) · [What it cannot do](#what-it-cannot-do) · [Browser demo](https://rsasaki0109.github.io/robot-perception/) · [Documentation](#documentation)

## What you need

| Sensor | What it finds | Start with |
| --- | --- | --- |
| **Cameras**, one or more | People in view, on flat ground: at 5 to 15 m typically 0.2 to 0.7 m off along the view and 0.05 m across, on KITTI | Images and `camera_info`; a YOLOX detector for the CPU is included, or bring 2D boxes of your own: [how](docs/camera-only.md) |
| **LiDAR** | People, bicycles and vehicles all around | 3D detections, for example from CenterPoint or PV-RCNN |
| **Both** | Positions from the LiDAR, the camera helps to tell what is what | [Camera and LiDAR](docs/camera-lidar.md) |

For a robot that moves, also its pose (odometry is enough).

## What your robot gets

| The robot asks | It gets |
| --- | --- |
| **Who is there?** | People, and with a LiDAR bicycles and vehicles, each with an id that is kept through [outages of the sensor](docs/operations.md#outages), and from a camera also [by the colors of what they wear](docs/camera-only.md#people-who-cross) |
| **Where are they going?** | Position and velocity in a fixed frame while the robot itself moves; [smoothed](docs/evaluation.md#fixed-lag-smoothing-coda) half a second later if you want it more exact |
| **Where should I not drive?** | A [Nav2 costmap layer](ros2/robot_perception_nav2) with the people now and in the next 1.5 s |
| **When should I make myself noticed?** | A [warning](ros2/robot_perception_ros#warn-people-who-walk-towards-the-robot) when somebody walks towards the robot and will soon be too close, for a horn, a light or a voice |
| **How sure is that?** | [Covariance](docs/operations.md#uncertainty-output) for every object, which can be calibrated against your data, and the probability that two people were mixed up |
| **Can I trust my sensors?** | [`health`](docs/operations.md#failure-detection) with every scan: a covered LiDAR or camera, a frozen detector, late or jumping poses, and what to do about it |

```mermaid
flowchart LR
  I["Camera images"] --> P["Person detector<br/>(included)"] --> C["2D boxes"] --> RP
  L["and / or<br/>LiDAR: 3D detections"] --> RP
  T["Ego pose"] --> RP
  subgraph RP["Robot Perception"]
    direction TB
    A["Align in time and space"] --> B["Follow every object"] --> D["Estimate motion<br/>and uncertainty"]
    H["Watch sensors, poses<br/>and itself"]
  end
  RP --> N["Nav2 costmap"]
  RP --> W["Warning: somebody comes"]
  RP --> O["Your program<br/>(ROS 2, JSON, Rust)"]
  RP --> G["Health and /diagnostics"]
```

**What you bring:** the robot's pose, and for a LiDAR the detections. For a camera the detector is included.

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

It takes the images of a camera, the boxes of your own detector in them (`vision_msgs/Detection2DArray`) or 3D detections
(`vision_msgs/Detection3DArray`), and TF:

```sh
cargo build --release -p robot-perception
ln -s "$PWD"/ros2/robot_perception_{ros,nav2} ~/ros2_ws/src/
sudo apt install ros-$ROS_DISTRO-{vision-msgs,derived-object-msgs,nav2-costmap-2d}
engine=$PWD/target/release/robot-perception
cd ~/ros2_ws
colcon build --packages-select robot_perception_ros robot_perception_nav2
source install/setup.bash

# with a camera; it finds the people itself, on the CPU (raw images: add rectified:=false)
pip install onnxruntime   # Ubuntu 24.04: with --break-system-packages, or in a virtual environment
curl -LO https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx
ros2 launch robot_perception_ros camera.launch.py model:=$PWD/yolox_s.onnx \
  image:=/camera/image_rect camera_info:=/camera/camera_info engine_executable:=$engine

# or with a LiDAR
ros2 launch robot_perception_ros tracker.launch.py \
  detections:=/your/detector/output engine_executable:=$engine
```

With a camera, `base_link` has to be on the ground. If it is higher, say how far below it the ground is (`ground_z: -0.2` in a
[parameter file](ros2/robot_perception_ros#parameters)), or people are placed wrongly or not at all; if nobody is placed, the log says so.

In a second terminal, see who is there, and if nobody is, why:

```sh
ros2 topic echo /tracks        # or /tracks/markers in RViz, fixed frame odom
ros2 topic echo /diagnostics   # "no camera_info", "no transform ...", a camera that looks elsewhere, ...
```

With a camera, let some people walk in front of it and run `ros2 run robot_perception_ros check_camera`: it
[goes through the setup](ros2/robot_perception_ros#check-a-camera-after-mounting-it) and says what to correct.

**For a robot that drives, go on with [Onto your robot, step by step](docs/deploy.md):** is everybody in the right place, how it stops when a sensor is covered, and what to try before it drives.

With `approach:=true` it also says on `/approach/warning` when somebody walks towards the robot.
[Several cameras](ros2/robot_perception_ros#several-cameras) go into a parameter file.

To let Nav2 drive around the people, add the layer to its parameters, in [both costmaps](ros2/robot_perception_nav2#use):

```yaml
local_costmap:
  local_costmap:
    ros__parameters:
      plugins: ["obstacle_layer", "tracks_layer", "inflation_layer"]
      tracks_layer:
        plugin: "robot_perception_nav2::TracksLayer"
global_costmap:
  global_costmap:
    ros__parameters:
      plugins: ["static_layer", "obstacle_layer", "tracks_layer", "inflation_layer"]
      tracks_layer:
        plugin: "robot_perception_nav2::TracksLayer"
```

If the picture is older than half a second, the layer makes Nav2 stop instead of driving on as if nobody were there.
[With a slow detector or several cameras](ros2/robot_perception_nav2#with-a-slow-detector) give it a little more time.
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
| The camera is covered while people are in view | Says so after 3 images, and remembers them |
| A camera's images are dark, covered, blurred or frozen (ROS 2) | Warns, and [stops the robot](docs/camera-only.md#a-camera-that-cannot-see) with Nav2 if you like; none of 2326 good images was taken for a bad one |
| One side of the LiDAR is covered | Says which side, remembers the people there, and [stops the robot](docs/operations.md#stop-while-a-side-is-blind) with Nav2 if you like. From the point cloud also [where nobody is](docs/operations.md#a-lidar-that-cannot-see) |
| The localization jumps | Moves the picture along: 97 to 100 % keep their id |
| Poses arrive late | Measures the delay, and corrects it if you like |
| Your error model is wrong | Says which value fits |
| A camera looks elsewhere or is higher than you think | Says by how much, from the people it sees |
| A camera's height or frame is set up so wrongly that nobody gets a position | Says what to check |
| The engine or the node crashes, or cannot keep up | Starts again, or skips scans instead of falling behind |

The numbers were measured by [breaking LiDAR recordings on purpose](docs/operations.md#does-it-notice-real-faults).
All faults, their codes and remedies: [what goes wrong, and what to do](docs/operations.md#what-goes-wrong-and-what-to-do).

## How good is it?

- **One camera**, KITTI, checked against LiDAR labels on 15 s not used for choosing settings: median error along the view 0.4 m
  at 5 to 10 m and 0.7 m at 10 to 15 m, people placed about 0.5 m too far on average; 0.16 and 0.26 m on the 30 s that were used.
- **One camera 0.7 m above the ground**, on a [small robot in dense crowds](docs/camera-only.md#on-a-small-robot) (CODa), with the detector for the CPU (`yolox_s`):
  0.34 and 0.44 m, with 82 and 70 % of the people found. The [speed](docs/camera-only.md#speed) of people within 15 m: 0.35 m/s off (median).
- **nuScenes**, pedestrians, with the official baseline's detections and scoring: AMOTA **0.798** on the validation split,
  0.754 for the winner of the 2019 challenge (Chiu et al.), 0.094 for AB3DMOT. On the half that was not used for
  choosing settings: 0.768, 0.721 and 0.109.
- **CODa**, a robot on a campus: 18 identity switches on held-out data, 28 for an AB3DMOT-style tracker with the same detector,
  each with its best detection threshold. Velocity error 0.13 m/s for both, 0.10 m/s if the output may come 0.5 s later (smoothing).
- **With Nav2**, simulated: a person crossed the robot's way in 23 runs. The robot came closer than 0.5 m in 7 of them without the layer
  and no other sensor, in none with it. From one camera, the robot kept 0.85 m or more from people who stand in its way (36 runs), but people who
  crossed came closer than 0.5 m in 8 of 78 runs: they come from outside the image. [With two cameras](docs/camera-only.md#driving-with-nav2), in none of 42.
- **The warning**, simulated: it came at least 1.4 s before for all 10 people who came closer than 0.6 m, and for none of 32 who stood.
- **Speed**: 200 simulated people at 10 scans/s come out of the ROS 2 node about 20 ms after their detections, on 4 CPU cores.

Tables and how to repeat them: [evaluation](docs/evaluation.md), [Nav2 runs](ros2/robot_perception_nav2#measured),
[load](docs/operations.md#overload).

## What it cannot do

- **It is no safety function.** Keep a certified sensor for that. It knows only people whom the detector finds: not somebody behind a corner, and a poster of a person is one.
- **It cannot always get out of the way.** When somebody who does not look walked straight at the simulated robot with two cameras, it came closer than 0.5 m in 25 of 294 runs,
  nearly always standing still. [Nothing we tried changed that](docs/camera-only.md#driving-with-nav2), hence the warning.
- **From a camera, far away is rough.** Beyond 10 m in a crowd the errors are larger than it says; beyond 15 m do not use the speed. The ground has to be flat, and
  [the camera's pitch right](docs/camera-only.md#is-the-camera-where-you-think).
- **In a dense crowd ids change**, more so from a camera. An id is good for following somebody in plain view, not for telling who somebody is.
- **Not measured:** cameras indoors, at night more than 10 s on a lit campus, and people who all wear the same.

## On other robots

### With a LiDAR

![A robot in a street market, seen from behind and above. First its raw LiDAR points; then every person gets a colour and an arrow; then the ground around them turns red where the robot should not drive; then the left half of the LiDAR is covered, a panel says "degraded, blind_sector", and the people there stay as dashed outlines; then the view comes back and they have the same colours as before.](assets/perception.webp)

> 10 seconds of a real recording, a Qolo robot in a street market (CrowdBot), with the detections published with it.
> The colours, arrows and the panel are the output of this repository; the red areas are drawn with the formulas of its Nav2 layer, not by Nav2 itself. The cover is not real: we removed the left half of the data for 2 s.
> Of the 21 people there who were seen again, 20 kept their identity; [over 74 such pieces](docs/operations.md#one-side-blind) it is 80 %, and 9 % got somebody else's. Who is who comes from tracking the same recording undisturbed, not from labels.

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
| **Use it** | [Onto your robot, step by step](docs/deploy.md) · [A camera alone](docs/camera-only.md) · [Your own detections](docs/stream.md) · [CLI and Rust API](docs/usage.md) · [ROS 2 node](ros2/robot_perception_ros) · [Nav2 layer](ros2/robot_perception_nav2) · [Go2 simulation](https://github.com/rsasaki0109/RobotNativeEngine/blob/claude/relaxed-cerf-z71crt/examples/151_go2_people/README.md) |
| **Operate it** | [Faults, uncertainty, recovery, vehicles, load](docs/operations.md) |
| **Understand it** | [Architecture](docs/architecture.md) · [Algorithms](docs/algorithms.md) · [Camera and LiDAR](docs/camera-lidar.md) · [Data format](docs/data-format.md) |
| **Check it** | [Evaluation](docs/evaluation.md) · [Datasets](docs/datasets.md) · [Training a detector](docs/detector_training.md) |
| **What is next** | [Roadmap](ROADMAP.md) · [Changelog](CHANGELOG.md) |

## License

Code: MIT OR Apache-2.0, at your option ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)).

The animations contain data of others: `camera.webp` shows images of [KITTI](https://www.cvlibs.net/datasets/kitti/)
([CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/), Geiger et al.), covered for a while and with our output added;
`perception.webp` and `blind_side.gif` show point clouds and detections of
[CrowdBot_v2](https://zenodo.org/records/17694140) by Wojcikiewicz, Billard and Paez-Granados
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), with half of the view removed for a while and our output added;
`hero.webp` and `compare_ab3dmot.gif` images of CODa ([CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), Zhang et al.);
`hero_mid360.webp` images of [GrandTour](https://grand-tour.leggedrobotics.com) (MIT).
