# Onto your robot, step by step

From a ROS 2 robot (Humble, Jazzy, Kilted) that knows its own pose to one that drives around people with Nav2, and stops when it cannot see.
Do the steps in this order: each one checks what the next relies on. The details are behind the links.

> **It is no safety function.** Keep a certified sensor and an emergency stop that work without this software. Everything here was measured on recordings and in simulation, not on your robot.

[1 Build](#1-build) · [2 What has to be there](#2-what-has-to-be-there) · [3 Start](#3-start) · [4 Is it right?](#4-is-it-right) · [5 Nav2](#5-nav2) · [6 Stop when it cannot see](#6-stop-when-it-cannot-see) · [7 Before it drives](#7-before-it-drives) · [What `/diagnostics` says](#what-diagnostics-says)

## 1 Build

With Rust 1.89 or newer, in a clone of this repository:

```bash
cargo build --release -p robot-perception
mkdir -p ~/ros2_ws/src && ln -s "$PWD"/ros2/robot_perception_{ros,nav2} ~/ros2_ws/src/
sudo apt install ros-$ROS_DISTRO-{vision-msgs,derived-object-msgs,nav2-costmap-2d}
export engine=$PWD/target/release/robot-perception
cd ~/ros2_ws
colcon build --packages-select robot_perception_ros robot_perception_nav2 && source install/setup.bash
```

Every new terminal needs `source ~/ros2_ws/install/setup.bash`, and the one that starts the nodes `engine`, too.

For a camera without a detector of your own, also the [network](camera-only.md#which-detector) and what runs it:

```bash
pip install onnxruntime   # Ubuntu 24.04: with --break-system-packages, or in a virtual environment
curl -LO https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx
```

## 2 What has to be there

The names of topics on this page are examples; put in yours.

| | LiDAR | Camera |
| --- | --- | --- |
| Data | `/lidar/points`, a whole turn in each cloud, with the ground | `/camera/image_rect` and `/camera/camera_info` |
| Detections | your detector: `vision_msgs/Detection3DArray` on `/lidar/detections`, for every cloud, **also when nobody is there** | included; or your own: `vision_msgs/Detection2DArray` for every image, also an empty one |
| TF | `odom` → `base_link` → the sensor's frame | the same, to the optical frame; `base_link` on the ground, or [`ground_z`](../ros2/robot_perception_ros#parameters) set |
| Time stamps | when it was measured, not when it was sent; all computers with the same clock | the same |

```bash
ros2 run tf2_ros tf2_echo odom base_link      # moves with the robot, and does not jump
ros2 topic hz /lidar/detections               # as often as the clouds, 5 to 20 a second
ros2 topic delay /lidar/detections            # below 0.2 s, and not negative
```

## 3 Start

What is special about your robot goes into a file, `robot.yaml`:

```yaml
robot_perception_node:
  ros__parameters:
    class_map: ["person:2", "pedestrian:2"]  # the names your detector uses; 2 is a person
    max_age: 0.5                             # s, the same as in Nav2, see step 5
    # stop_when_blind: true                  # LiDAR: see step 6 before you use it
```

**LiDAR**

```bash
ros2 launch robot_perception_ros tracker.launch.py engine_executable:=$engine params_file:=robot.yaml \
    detections:=/lidar/detections points:=/lidar/points
```

**Camera**, with the detector that is included (`rectified:=false` for raw images)

```bash
ros2 launch robot_perception_ros camera.launch.py engine_executable:=$engine params_file:=robot.yaml \
    model:=yolox_s.onnx image:=/camera/image_rect camera_info:=/camera/camera_info
```

**Camera**, with your own detector

```bash
ros2 launch robot_perception_ros tracker.launch.py engine_executable:=$engine params_file:=robot.yaml \
    mode:=camera_only detections:=/camera/detections image:=/camera/image_rect camera_info:=/camera/camera_info
```

[Several cameras](../ros2/robot_perception_ros#several-cameras) go into the file as well. Then, in a second terminal:

```bash
ros2 topic echo /diagnostics diagnostic_msgs/msg/DiagnosticArray | grep -E "name:|message:"
```

Go on when every line that begins with `message:` says `ok`; the first few seconds may tell of a missing transform or scan. Otherwise see [below](#what-diagnostics-says).

## 4 Is it right?

`ok` means that the data arrive, not that people are in the right place. In RViz, fixed frame `odom`, add `/tracks/markers`. Then

1. **Stand 3 m ahead of the robot, then 3 m to its left.** You are there on the screen, too, within half a metre. If not: the angle or the place of the sensor in TF from `base_link`.
2. **Stand still, and let the robot turn on the spot, by remote control.** You stay where you are in `odom`. If you swing to and fro while it turns: the time stamps are off
   (`pose_delay` says [by how much](operations.md#late-poses)). If you go round in a small circle: the sensor is at another place than TF says.
3. **Walk past it.** One id, and an arrow in your direction.

With a camera, let two or more people walk about in front of it, near and far, and run

```bash
ros2 run robot_perception_ros check_camera
```

It [measures height, angle and delays from the people](../ros2/robot_perception_ros#check-a-camera-after-mounting-it) and says what to put into TF. Correct it, start again, until nothing says `CHECK`.

## 5 Nav2

Add the layer to **both** costmaps, before the inflation layer, and keep the other layers. With the local one alone the robot [does not step aside](../ros2/robot_perception_nav2#use) for people who come towards it:

```yaml
local_costmap:
  local_costmap:
    ros__parameters:
      plugins: ["obstacle_layer", "tracks_layer", "inflation_layer"]
      tracks_layer:
        plugin: "robot_perception_nav2::TracksLayer"
        max_age: 0.5
global_costmap:
  global_costmap:
    ros__parameters:
      plugins: ["static_layer", "obstacle_layer", "tracks_layer", "inflation_layer"]
      tracks_layer:
        plugin: "robot_perception_nav2::TracksLayer"
        max_age: 0.5
```

- The **obstacle layer** sees walls and things, which the tracks do not have. With a 3D LiDAR, give it [a second source that clears with points on the ground](../ros2/robot_perception_nav2#together-with-the-obstacle-layer):
  otherwise people who walked by may stay in the costmap in open places, and the robot stands before them.
- `max_age`: when no tracks are younger than this, the robot stops. 0.5 s is right for a LiDAR at 10 Hz. A camera's detector may need more: let everything run for a few minutes, Nav2, too, and take the largest
  `max_age_needed_s` [from `/diagnostics`](../ros2/robot_perception_nav2#with-a-slow-detector), but at least 0.5 s. Put it into both costmaps **and** into the tracker's `max_age` in `robot.yaml`; then the tracker warns when it is no longer enough.
- **Three cameras** and the included detector: two cores of a PC are enough [with `yolox_tiny`](camera-only.md#on-the-same-cores) for a simulated robot with Nav2. Measure the time per image on your own computer.
- **Many people:** the robot rather waits than drives at somebody. In simulation it drove 8 m within 40 s [in most runs](../ros2/robot_perception_nav2#among-several-people):

  | | nobody makes way for it | all do |
  | --- | --- | --- |
  | 6 to 10 people, 10 m wide | 46 of 48 | 47 of 48 |
  | 3 people, corridor 4 m wide | 24 of 24 | 23 of 24 |
  | 6 people, corridor 4 m wide | 21 of 24 | 16 of 24 |

  In narrow, busy corridors expect it to wait. Plan for people who do not make way: some do not look.
  That is with a LiDAR. **With one camera do not drive among several people**: [people come close from the side and from behind](camera-only.md#among-several-people), where it does not see them, and it drives on. With two or three cameras it did not happen among 3 people, but it did among 6 and 10, least with three that see 120 degrees each and look all around. At the [outermost 5 degrees](camera-only.md#at-the-edge-of-a-wide-image) of such a wide image the detector misses more people.
- Leave `require_tracks` at `true`. With `false` nothing on this page stops the robot.
- When it stops for longer, Nav2 ends the action. It drives on by itself only if the goal is sent again, as Nav2's behaviour trees usually do.

## 6 Stop when it cannot see

A dead driver, detector or tracker stops the robot by itself, as there are no tracks then. **A covered sensor does not:** the detector goes on and says that nobody is there. That has to be switched on:

| | What to set | Stops when | Does not notice |
| --- | --- | --- | --- |
| **LiDAR: use this** | launch argument `stop_when_blind:=true`, with `points` | 40 degrees or more give hardly any points, or no cloud comes for 1 s. Nobody has to be there | dirt or a film that lets half of the points through, less than 40 degrees, a detector that finds nobody |
| **Camera: use this** | launch argument `stop_when_blind:=true`, with your own detector also `image` | an image is dark, covered, blurred or always the same, or none comes for 1 s. Three cameras need [two cores or more](camera-only.md#stop-while-a-camera-cannot-see) | a [spot on the lens](camera-only.md#a-spot-on-the-lens) (only a warning), a detector that finds nobody |
| LiDAR, in addition | `stop_when_blind: true` in `robot.yaml` | three or more people on one side are gone at the same time: also when the detector fails there | fewer than three people |

The third one can wait for long: it ends only when somebody is seen on that side again. Use it where there are always people, and where somebody can help the robot.

Let the robot stand in its usual places for some hours first, without the argument, and look at `/diagnostics`: glass, black walls or a plain wall close to a camera may look like a cover, and would stop it there.

How soon it stands, in simulation at 0.8 m/s: after 1.8 to 1.9 s and 1.1 to 1.4 m with the LiDAR, after 1.6 to 1.9 s and 1.0 to 1.3 m with a black camera image, and **about 2 m** when an image is only half covered, blurred or frozen.
It drives on about 1.2 s after the view is free. If that is too far, drive more slowly.
More: [LiDAR](operations.md#a-lidar-that-cannot-see), [camera](camera-only.md#stop-while-a-camera-cannot-see), [people](operations.md#stop-while-a-side-is-blind), [with another fault at the same time](operations.md#a-cover-with-another-fault).

## 7 Before it drives

With the wheels off the ground, or somebody at the emergency stop, send a goal, and for each line watch

```bash
ros2 topic echo /cmd_vel
```

| Do this | It has to happen |
| --- | --- |
| Step into its way, 3 m ahead | it goes around you or stops |
| Walk across its way in the widest place you have, and look at the costmap in RViz | nothing is left behind you after a second or two |
| Cover the whole sensor | `/cmd_vel` is 0, or nothing comes any more, after about 2 s, and **it stays so** as long as the cover is there |
| Cover half of it | the same; a camera needs about 3 s |
| Take the cover off | it drives on, once the goal is sent again |
| Stop your detector, then the sensor's driver | the same as with the cover |
| `pkill -f tracker_node` | it stops, and drives on after a few seconds |

**Watch for turning and backing up while the sensor is covered.** Nav2's default behaviour trees recover that way when the controller fails. The layer [keeps them from it](../ros2/robot_perception_nav2#when-nav2-recovers), but for a twitch of a few degrees at each try.
That was tried in simulation on Jazzy only. If your robot moves more than that, take `Spin` and `BackUp` out of the behaviour tree.

Do it again after every change of the sensor's place, the detector or Nav2's parameters.

## What `/diagnostics` says

| Message | What to do |
| --- | --- |
| `no detections for X s` | Is the topic right (`ros2 topic info -v`)? Does the detector run, and send empty arrays, too? |
| `no detections for X s` or `no cloud yet`, but the driver runs, and a new `ros2 topic hz` gets nothing, either | Start the **driver** again. A program that listened to it was killed with `kill -9`, and [the driver no longer sends to anybody](operations.md#restarting-programs-ros-2). End programs with Ctrl-C |
| `no transform to odom` | Is TF complete from the sensor's frame to `odom`, and not older than the detections? If it comes and goes with a camera: does one program send both the large images and TF, like a simulator? Then TF came up to 0.4 s late in our tests, and in time from a program of its own |
| `no detection has a class of class_map, only 'human'` | Put that name into `class_map` in `robot.yaml` |
| `no camera_info`, `camera_no_position` | The topic; the optical frame in TF; `ground_z` |
| `camera_pitch`, `camera_yaw`, `camera_height` | Run `check_camera`, and correct TF |
| `is the LiDAR covered`, `too dark`, `nothing to see in much of it`, `blurred`, `always exactly the same` | Look at the sensor. If it is free: [LiDAR](operations.md#a-lidar-that-cannot-see) (`ignore` for parts of the robot itself), [camera](camera-only.md#a-camera-that-cannot-see) |
| `not used until ... seen well for a while` | Nothing: half a second after a start or a cover |
| `blind_sector` | People on one side are gone at once: look at the sensor and the detector |
| `pose_delay`, `heading_error`, `pose_jump` | The localization or its time stamps: [late poses](operations.md#late-poses) |
| `tracks get X s old before the next ones come: max_age has to be Y s` | [Raise `max_age`](../ros2/robot_perception_nav2#with-a-slow-detector) in both costmaps and in the tracker, or take a faster detector. If it was enough before: what else keeps the computer busy? |
| `overloaded`, `tracks X s old when published` | [Too much load](operations.md#overload): fewer `threads` or a smaller network for the camera, a faster computer |
| `position_std_too_small` | Put the values it names into [`class_position_std`](operations.md#too-small-position-errors) |

All others: [what goes wrong, and what to do](operations.md#what-goes-wrong-and-what-to-do).
