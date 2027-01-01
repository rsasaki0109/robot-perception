# robot_perception_ros

ROS 2 node for robot-perception: 3D detections, or the 2D boxes of a camera, in, tracked objects with
position, velocity, covariance and a stable ID out. Tested on ROS 2 Humble,
Jazzy and Kilted. For a real robot, follow
[Onto your robot, step by step](../../docs/deploy.md).

The tracking runs in `robot-perception stream` (started by the node as a child
process); the node only converts messages and applies TF.

| | topic | type |
| --- | --- | --- |
| in | `detections` | `vision_msgs/Detection3DArray` (any frame with TF to `tracking_frame`) |
| in, `camera_only` | `detections`, `camera_info` | `vision_msgs/Detection2DArray`, `sensor_msgs/CameraInfo`, see [below](#a-camera-instead-of-a-lidar) |
| out | `tracks` | `derived_object_msgs/ObjectWithCovarianceArray` in `tracking_frame` |
| out | `tracks/markers` | `visualization_msgs/MarkerArray`, only while someone subscribes (body, velocity arrow, ID, 95 % position ellipse; an ID followed by `?` may belong to someone else, see `id_change_probability` in `docs/operations.md`) |
| out | `/diagnostics` | `diagnostic_msgs/DiagnosticArray` at 1 Hz: the worst engine health since the last message (`ok` / `degraded` / `failed` with fault codes, `blind_direction_deg` for a blind side of the LiDAR, `pose_delay_ms`: how late the ego poses are, once known; `pose_delay` above 50 ms, `pose_delay_corrected_ms` with `follow_pose_delay`, `position_std class N`: the position error that the detections of a class need when theirs is too small, or that is enough when it is far too large, `camera_pitch NAME` and `camera_yaw A / B`: by how much a camera [looks elsewhere](../../docs/camera-only.md#is-the-camera-where-you-think) than TF says, `camera_time_offset A / B`: by how much their [time stamps are apart](../../docs/camera-only.md#time-stamps-of-two-cameras), `camera_height NAME`: how high it is, `camera_no_position NAME`: people nearby get no position, and what to check, `camera_info NAME` and `detections NAME`: the topics of each of several cameras, `detection_gaps class N 15-20 m`: how often the detections of tracked objects of a class pause at that distance), engine process down or crashed, scans skipped or tracks late because of overload, `processing_delay_ms`: how long the node needed at most, `track_age_ms`: how old the tracks were at most when published, `ignored_classes`: classes left out because `class_map` lacks them (a warning if that is all there is), no detections for `input_timeout` |
| out | `tracks/pose_jump` | `geometry_msgs/TransformStamped`, only when the ego pose jumped in `tracking_frame`: the transform the tracks of this scan were moved by. Apply it to positions remembered from earlier scans |
| out | `tracks/pose_correction` | `geometry_msgs/TransformStamped` just before the tracks of every scan, only with `follow_pose_delay` or `pose_correction`: what the ego pose from TF was corrected by, the identity if by nothing. TF itself is not changed: to get the tracks relative to the robot, use (this transform) x (TF from the robot to `tracking_frame` at the same stamp) as the robot's pose |
| out | `tracks/smoothed` | with `smooth_lag` > 0: the same tracks re-estimated with the next `smooth_lag` scans, published that many scans late (same IDs, 23-29 % lower median velocity error on CODa) |

People whom the sensor cannot see now, as it is covered or does not look there, stay in `tracks` for up to 3 s,
where they probably are.

Failure detection, the uncertainty output and the recovery behaviour are
described in [`docs/operations.md`](../../docs/operations.md).

Each detection is placed at its box centre and transformed into
`tracking_frame` (default `odom`) with TF at the array's stamp, so the robot's
own motion does not show up as people moving. The node also tells the engine
the sensor's pose, so jumps and freezes of the localization are reported and
the tracks follow a jump (not when the detections already arrive in
`tracking_frame`: the pose is unknown then). Arrays wait up to `tf_timeout`
for their transform; without one they are dropped, and `/diagnostics` reports it.

On Humble, `rclpy` does not say when a message was received, so `processing_delay_ms`
leaves out the time an array waited while the node was busy. `track_age_ms` has it on every version.

## Build and run

```bash
cargo build --release -p robot-perception          # from the repository root
cd ~/ros2_ws/src && ln -s /path/to/robot-perception/ros2/robot_perception_ros .
sudo apt install ros-$ROS_DISTRO-vision-msgs ros-$ROS_DISTRO-derived-object-msgs
cd ~/ros2_ws && colcon build --packages-select robot_perception_ros && source install/setup.bash
ros2 launch robot_perception_ros tracker.launch.py \
    detections:=/your/detector/output \
    engine_executable:=/path/to/robot-perception/target/release/robot-perception
```

See the tracks with `ros2 topic echo /tracks` or the markers in RViz (fixed frame
`odom`). If there are none, `ros2 topic echo /diagnostics` says why:

| message | what to do |
| --- | --- |
| `no detections for X s` | check the topic name given as `detections` |
| `no transform to odom` | publish TF from the detections' frame to `odom`; for a LiDAR that stands still, or detections already in a fixed frame, start with `tracking_frame:=<that frame>` |
| `no detection has a class of class_map, only 'human'` | add the detector's names to `class_map`, in a parameter file, see below |

If the node ends for any reason but Ctrl-C, the launch file starts it again after a second
(`respawn:=false`: it does not). Other parameters go into a file, given to the launch file as
`params_file:=/path/to/params.yaml` (what it sets overrides the launch arguments):

```yaml
robot_perception_node:
  ros__parameters:
    class_map: ["human:2", "car:1"]
    min_score: 0.4
```

The detector is not included: any node publishing `Detection3DArray` works
(for the Mid-360 see `docs/mid360.md`).

## A camera instead of a LiDAR

```bash
pip install onnxruntime   # Ubuntu 24.04: with --break-system-packages, or in a virtual environment
curl -LO https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx
ros2 launch robot_perception_ros camera.launch.py model:=$PWD/yolox_s.onnx \
    image:=/camera/image_rect camera_info:=/camera/camera_info \
    engine_executable:=/path/to/robot-perception/target/release/robot-perception
```

This starts two nodes: `detector_node` finds people in the images, on the CPU, and the tracker node places and follows them. It needs
the same `camera_info` and TF as below. For raw images, which are not rectified, add `rectified:=false`; for `<image>/compressed`, `compressed:=true`.
With `stop_when_blind:=true` [the robot stops](../../docs/camera-only.md#stop-while-a-camera-cannot-see) while the camera cannot see. With three cameras, this needs [two cores or more](../../docs/camera-only.md#stop-while-a-camera-cannot-see).
The detector says in its log how long an image takes. If they come faster, it takes the newest and leaves out the others. Several cameras take turns.
[Which network?](../../docs/camera-only.md#which-detector)

| parameter of `person_detector` | default | |
| --- | --- | --- |
| `model` | | YOLOX `.onnx` file |
| `min_score` | `0.3` | boxes below it are dropped; [what a higher one costs](../../docs/camera-only.md#tracks-where-nobody-is) |
| `threads` | `2` | CPU threads for the network, `0` for all |
| `classes` | `["person"]` | also `bicycle`, `car`, `motorcycle`, `bus`, `truck`; the tracker needs them in its `class_map` |
| `compressed` | `false` | take JPEG or PNG from `image/compressed` |
| `colors` | `true` | tell the tracker what people wear (topic `colors`), so that [those who cross](../../docs/camera-only.md#people-who-cross) keep their ids more often |
| `check_images` | `true` | warn in `/diagnostics` when the images are dark, covered, blurred or always the same, or when there is [a spot on the lens](../../docs/camera-only.md#a-spot-on-the-lens): [a camera that cannot see](../../docs/camera-only.md#a-camera-that-cannot-see) |
| `stop_when_blind` | `false` | publish no detections, of any camera, while one cannot see: [the robot stops](../../docs/camera-only.md#stop-while-a-camera-cannot-see) with the Nav2 layer. Needs `check_images`. Also an argument of the launch file, but the file counts |
| `cameras` | `[""]` | names of several cameras, `<name>/image` each; the time for an image counts for every one |

Uncompressed images of 1 MB and more often do not arrive if the camera's driver publishes them as best effort: in a test on one computer, 12 to 15 of 80 came
through, and all of them with a reliable publisher. The detector subscribes as the driver publishes. So set the driver to reliable, or use
compressed or smaller images, if `/diagnostics` tells of gaps.

### The images with your own detector

`detector_node` looks at the images itself. With another detector, `image_check_node` tells in `/diagnostics` when [a camera cannot see](../../docs/camera-only.md#a-camera-that-cannot-see):

```bash
ros2 launch robot_perception_ros tracker.launch.py mode:=camera_only image:=/camera/image_rect \
    detections:=/my_detector/boxes camera_info:=/camera/camera_info ...
```

To [stop the robot](../../docs/camera-only.md#stop-while-a-camera-cannot-see) then, add `stop_when_blind:=true`. The boxes then go through this node, which passes them on to the tracker, unchanged, as `image_check/detections`, but only while every camera sees.
Without `image` the launch file refuses to start then. If the node ends, it is started again; tracks came back 1.5 to 3.6 s after it was killed.

With [several cameras](#several-cameras) the launch file takes their names from `params_file`, and `<name>/image` for each; `image:=image` or `stop_when_blind:=true` starts the node.

Without the launch file: `ros2 run robot_perception_ros image_check_node`, with the topics `image`, `detections_in` and `detections`.
The parameters `compressed` and `cameras` (`<name>/image`, `<name>/detections_in`, `<name>/detections`) are the same as above. It takes `Detection2DArray`. The way through the node took 0.4 ms (median), and
the node 7 % of a core for 1280x720 images at 10 Hz, 23 % for 1920x1080 at 30 Hz.

### Is the LiDAR covered?

The tracker notices a covered side only [where at least three people were](../../docs/operations.md#stop-while-a-side-is-blind). `lidar_check_node` looks at the point cloud and [needs nobody there](../../docs/operations.md#a-lidar-that-cannot-see):

```bash
ros2 launch robot_perception_ros tracker.launch.py points:=/lidar/points \
    detections:=/my_detector/detections ...
```

It tells in `/diagnostics` (`lidar_check: points`). To stop the robot with the Nav2 layer as well, add `stop_when_blind:=true`. The detections then go through the node, which passes them on
to the tracker, unchanged, as `lidar_check/detections`, but only while the LiDAR sees. Without `points` the launch file refuses to start then.

- It needs the LiDAR's own cloud: a whole turn in each message, with the ground, in a frame whose z axis is the LiDAR's.
- If the node ends, it is started again. With `stop_when_blind` the robot stops until then: tracks came back 1.9 to 2.8 s after it was killed (4 times on Jazzy).
- `stop_when_blind:=true` is for this node only. The tracker node's own parameter of that name, which goes by the people, can be set in the file next to it.

Without the launch file: `ros2 run robot_perception_ros lidar_check_node`, with the topics `points`, `detections_in` and `detections`. Its parameters, in the file under `lidar_check`:

| parameter | default | |
| --- | --- | --- |
| `stop_when_blind` | `false` | pass no detections on while the LiDAR cannot see, or no cloud comes for 1 s, and until it [has seen well](../../docs/operations.md#a-cover-with-another-fault) for 0.5 s. The launch argument counts, not the file |
| `ignore` | `[""]` | where the robot itself is in the way or the LiDAR does not look, counterclockwise in degrees of the cloud's frame: `["150:-150"]` is 60 degrees behind |
| `min_range` | `0.5` | points closer than this (m) do not count as seen |

### Check a camera after mounting it

```bash
ros2 run robot_perception_ros check_camera
```

While the nodes above run, let two or more people walk in front of the camera, near and far, out of the image and back. The command listens, finds the topics by itself, and
says for every step from the camera to the tracks `OK`, `CHECK` with what to do, or `UNSURE` with what is missing:

```
OK      /camera/camera_info: 1242x375, frame optical
OK      place of optical: 1.17 m above the ground by TF and ground_z (-1.73). Compare it with a ruler
OK      /detections: 10.0 images a second
OK      delay of the boxes: 66 ms after the time stamp of their image
OK      image: neither dark, covered, blurred nor frozen
OK      people: 758 boxes
CHECK   camera_height: 1.78 m above the ground (+- 0.13, 19 people), TF and ground_z say 1.17 m
        If a ruler agrees, and the people do not stand on a pavement, this puts it right. Then check again:
        base_link -> camera_link: xyz="0.2000 0.0000 0.0500" rpy="0.0000 0.0000 0.0000"
UNSURE  camera_pitch: correct the height first
OK      pose of the robot: base_link in odom is known for the images
OK      tracks: up to 15 people at once, 70 ms after the time stamp of the image
```

For a wrong height or pitch it says what to put into TF: the `<origin>` of a joint in the URDF, or the numbers for `static_transform_publisher`. If several transforms lie between
`base_frame` and the camera, there is a line for each, and one of them is to be changed. It changes nothing itself: the number is an estimate, so measure first. If the height was right and
`ground_z` wrong, correct that instead. Of 75 runs on [KITTI and CODa](../../docs/camera-only.md#its-height) with a height off by 0.4 to 0.5 m, a pitch off by 0.05 rad, or both, 63 raised a fault. With these numbers put in, it
was gone in all 63, after one correction in 49 of them and two in 14. The height was then right within 0.10 m on CODa and 0.18 m on KITTI. The pitch was right within 0.01 rad on CODa where it had been wrong; on
KITTI it mostly kept KITTI's own error of 0.01 to 0.02 rad, and once the 0.05 rad. In 3 runs a wrong height first looked like a pitch, or left one, of about 0.03 rad.

It ends after 15 s if everything is known by then, and after 2 minutes at the latest (`--seconds`). Its exit code is 0 if all is well, 1 if there is something to check, 2 if something
is not known. The height and the pitch need [8 people](../../docs/camera-only.md#its-height), but the same ones may come and go: in a simulation it took three people 42 to
77 s, and two 66 to 148 s. The tracker remembers them, so the command can be run again. The height is relative to how tall these people are: with two of 1.85 and 1.9 m,
a camera at 1.2 m came out 0.16 to 0.23 m too low. While a height looks wrong but has not for 4 s yet, or a pitch for 2 s, the line is `UNSURE` and ends with `(not sure yet)`; the command waits for the answer.

With [several cameras](#several-cameras) every line begins with the name of its camera, so the wrong one is named. Two cameras whose images overlap are also compared
with each other (`camera_yaw left / right`); that takes at least [8 people whom both see](../../docs/camera-only.md#is-the-camera-where-you-think). While some were seen but not enough, the line is
`UNSURE`, says how many are needed, and the command goes on listening. If there are hardly any after 45 s, a `NOTE` says so, and the exit code
stays 0: images that do not overlap cannot be compared, so compare the directions of such cameras yourself.
If the robot turns to the left and to the right meanwhile, `camera_time_offset left / right` also tells whether [their time stamps belong together](../../docs/camera-only.md#time-stamps-of-two-cameras).

With `use_sim_time`, add `--ros-args -p use_sim_time:=true`. With your own detector it works, too.

### With your own detector

```bash
ros2 launch robot_perception_ros tracker.launch.py mode:=camera_only \
    detections:=/yolo/detections camera_info:=/camera/camera_info \
    engine_executable:=/path/to/robot-perception/target/release/robot-perception
```

Follows people from their boxes in the image; how, how exactly and what it cannot do is in
[`docs/camera-only.md`](../../docs/camera-only.md). It needs

- a `Detection2DArray` for every image, also when nobody is in it, stamped with the time of the image, boxes in its pixels;
- `camera_info` of that image, with its `frame_id` (the optical frame);
- TF from `base_frame` (z up) to that frame, and from `tracking_frame` to `base_frame`. The camera's place is read once at the start:
  it must not move on the robot, and height and pitch must be right.

### Several cameras

List their names in a parameter file (`params_file:=cameras.yaml`):

```yaml
/**:  # for the tracker node and, with camera.launch.py, the detector
  ros__parameters:
    cameras: ["left", "right"]
```

The node then takes `left/detections`, `left/camera_info`, `right/detections` and `right/camera_info`; remap them if yours have other
names. Somebody who walks from one image into the next keeps the id. The images need not be taken at the same time: one waits
for older ones of the other cameras if those have come late before, at most `camera_wait` seconds. `tracks` comes once for every image, always with everybody.
A camera that stops is named in `/diagnostics` (`left: no detections for 1.2 s`), and the others go on.

Until it has the calibration and the place, `/diagnostics` says `no camera_info` or `no transform ...`. The tracks, the markers and the
Nav2 layer are the same as with a LiDAR.

## Using the tracks in your program

For Nav2 there is a ready [costmap layer](../robot_perception_nav2). For your own program,
[`examples/track_receiver.py`](examples/track_receiver.py) and, in C++,
[`robot_perception_examples`](../robot_perception_examples/src/track_receiver.cpp) are the same small
node to copy: it takes the newest tracks, moves them on to the present, notices when none arrive and says where the
time went when they are old.

```bash
python3 ros2/robot_perception_ros/examples/track_receiver.py
# or, with ros2/robot_perception_examples in the workspace:
colcon build --packages-select robot_perception_examples && source install/setup.bash
ros2 run robot_perception_examples track_receiver
```

**Use a queue of 1 in Python and 2 in C++** if your program needs to know where people are now. Every array has all
tracks and the ids stay the same, so a skipped array costs nothing. If your callback takes longer
than the time between two scans, a longer queue is always full, and the program works on old
tracks although the tracker is on time. Measured with 40 people at 20 scans/s and callbacks
of 30 and 80 ms, 20 s each (Python, Jazzy):

| callback | queue | age of the tracks, median / worst | arrays used | delay of the tracker, median |
| --- | --- | --- | --- | --- |
| 30 ms | 1 | 9 / 31 ms | all | 5 ms |
| 30 ms | 10 | 8 / 28 ms | all | 5 ms |
| 80 ms | 1 | 32 / 70 ms | 60 % | 5 ms |
| 80 ms | 10 | 484 / 848 ms | 62 % | 5 ms |
| 80 ms | 100 | 4.6 / 5.4 s, still growing | 62 % | 5 ms |

- In C++ (Jazzy) it is the same with a callback of 80 ms: the oldest tracks were 55 ms old with
  a queue of 1, 118 ms with 2, 721 ms with 10 and 5.1 s, still growing, with 100.
- Why 2 in C++: with a queue of 1 on Humble, 8 of 40 starts of the program got only 40 % of the
  arrays, up to 0.45 s late, for as long as they ran, although the program did nothing; started
  while this node was running, 3 of 56 got about half. With 2 none did (of 40 and 28), nor with 1
  and `best_effort` (40), which may lose arrays instead. It was not seen in Python (25 starts)
  nor on Jazzy and Kilted (14 each). Measured with the conda packages of Humble and its default
  middleware.
- This node did not have the problem when it received the detections with a queue of 3 (now 50): in 165
  starts on Humble and 35 on Jazzy, with detections from Python and C++ programs and started
  before and after them, no detections stayed away or came late.
- A longer queue is right only for a program that needs every scan, such as a recorder, and
  keeps up on average. `tracks/pose_jump` needs one (10) in any case: each message counts.
- In Python, decoding an array alone takes about 5 ms with 40 tracks and 16 to 20 ms with 200;
  the whole C++ program needs 0.3 and 0.7 ms of CPU time per array.
- `header.stamp` is the time of the detections, not of publishing. For the position now, add
  velocity x (now - stamp), as the example does; at 1.5 m/s, 0.2 s are 0.3 m.
- An empty array means that nobody is tracked. No array at all means that something is wrong:
  do not take it for "nobody there", but stop using the last tracks after a time limit.
- A program that was killed instead of ended gets its first tracks 2 to 5 s after its restart, otherwise
  mostly within 0.6 s: see "Restarting programs" in [`docs/operations.md`](../../docs/operations.md).

**Where does the time go?** The age of the tracks when your program gets to them has three parts.
`track_age_ms` in `/diagnostics`, the largest of the last second, has the first two:

| part | how to see it | if it is large |
| --- | --- | --- |
| before the tracker: sensor, detector, network | `track_age_ms` - `processing_delay_ms`, or `ros2 topic delay /detections` | look at the detector |
| the tracker | `processing_delay_ms` in `/diagnostics` (the longest of the last second) | see "Overload" in [`docs/operations.md`](../../docs/operations.md) |
| your program: waiting in its queue, decoding | now - `received_timestamp` of the message info, as in the example; in Python on Humble, compare the age in your program with `track_age_ms` | a short queue, a shorter callback |

`ros2 topic delay /tracks` shows the age outside your program. If it is small there and large in
your program, the time is lost in your program. It includes the time that this command needs to decode
an array (with 200 people it showed 30 ms, the tracker took about 15). Compare ages only between
computers with synchronized clocks.

## Warn people who walk towards the robot

Nav2 cannot always step aside for somebody who does not look
([measured](../../docs/camera-only.md#driving-with-nav2)). `approach_node` tells your horn, light or voice when to make itself noticed:

```bash
ros2 launch robot_perception_ros tracker.launch.py approach:=true ...   # or camera.launch.py
ros2 topic echo /approach/warning
```

| topic | type | |
| --- | --- | --- |
| `approach/warning` | `std_msgs/Bool` | true while somebody walks towards the robot and will be too close within 3 s if both go on as now |
| `approach/details` | `diagnostic_msgs/DiagnosticArray` | one status for each of them, the soonest first: `id`, `seconds` until then, `closest_m`, `distance_m` now, `direction_deg` (0 ahead, positive to the left). Level ERROR: there are no tracks, so nobody is watched, although `warning` is false |

It needs the tracks and TF from their frame to `base_frame`, which also tells how fast the robot is. All distances are between the centres.

| parameter of `approach` | default | |
| --- | --- | --- |
| `base_frame` | `base_link` | the robot |
| `distance` | `0.6` | what is too close (m): radius of the robot + 0.35. More for a larger robot, or if cars are tracked |
| `horizon` | `3.0` | how far ahead (s) |
| `min_speed` | `0.3` | somebody slower towards the robot (m/s) is not warned of: who stands is Nav2's task |
| `min_speed_deviations` | `1.5` | the same if this speed is less than so many of its standard deviations |
| `on_after`, `off_after` | `0.3`, `0.5` | for so long (s) it has to be so before the warning starts, and not to be so before it ends |
| `max_age` | `0.8` | tracks older than this (s) are not used |

Measured with the simulated robot of [`scripts/nav2/drive.py`](../../scripts/nav2/drive.py) and Nav2, in real time, a camera with `yolox_s` and a LiDAR:

| somebody | camera | LiDAR |
| --- | --- | --- |
| comes closer than 0.6 m | 9 of 9 warned, 1.4 to 5.8 s before (median 3.9 s) | 1 of 1, 2.7 s before |
| walks towards the robot, which steps aside | 36 of 75 | 2 of 15 |
| crosses, not that close | 7 of 14 | 5 of 14 |
| stands | 0 of 16 | 0 of 16 |

In recordings of 40 more such approaches with the camera, one was missed and nine of ten were found at least 2.5 s before. On real data nobody was as close as in the simulation:

- **LiDAR, a robot in dense crowds** (CODa, 126 s): 13 warnings, about 6 a minute and 0.9 s long. In 10 of them the person really came within 1.5 m. Of the four who came within 0.7 m three were
  warned of, two of them only 0.4 s before: people in a crowd turn late.
- **Camera**, both detectors: 2 warnings in 2 x 29 s of CODa and 1 in 2 x 45 s of KITTI, 0.2 to 0.7 s long, all false. Nobody came near there.

**This is no safety function.** It knows only who is tracked: not somebody hidden, outside the image or too near for the camera to see the feet.

## Parameters

| name | default | meaning |
| --- | --- | --- |
| `tracking_frame` | `odom` | frame the tracks are estimated and published in |
| `engine_executable` | `robot-perception` | path to the built CLI |
| `mode` | `lidar_only` | `lidar_only`: 3D detections; `camera_only`: 2D boxes of a camera |
| `base_frame` | `base_link` | `camera_only`: the robot's frame, z up |
| `ground_z` | `0.0` | `camera_only`: height of the ground in `base_frame` (m) |
| `cameras` | `[""]` | `camera_only`: names of [several cameras](#several-cameras) |
| `camera_wait` | `0.15` | several cameras: how long an image waits at most for older ones of the others (s). It waits only as long as they needed in the last 30 s, and not at all if they come in order or only a few come late; the first 5 s of a camera it waits the full time. An image that comes later is lost |
| `rectified` | `true` | `camera_only`: the boxes belong to the rectified image; `false`: to the raw one, and the node removes the distortion (`plumb_bob`, `rational_polynomial`, `equidistant`) |
| `person_height` | `1.7` | `camera_only`: mean height of people (m) |
| `camera_pitch_std` | `0.01` | `camera_only`: error of the camera's pitch (rad); more for a robot that rocks |
| `engine_args` | pedestrian motion prior, 1 m distance association, no birth within 0.8 m of a confirmed track; `camera_only`: less acceleration, association by the covariance, `--coasting-penalty 2 --appearance-weight 40` | extra `robot-perception stream` flags |
| `fgo_lag` | `0` | re-decide associations over the last N scans (fixed-lag, factor-graph cost); tracks are then published N scans late. 0 = immediate output |
| `smooth_lag` | `0` | also publish `tracks/smoothed`: positions and velocities re-estimated with the next N scans (fixed-lag smoothing; 5 = 0.5 s at 10 Hz); `tracks` stays real-time. Not with `fgo_lag` |
| `pose_correction` | `false` | correct each scan's pose with the static objects in `landmark_classes` (jittery odometry) |
| `follow_pose_delay` | `false` | correct ego poses that are found to be more than 50 ms late or early, until their time stamps are put right (`docs/operations.md`, "Correcting late poses"). Not with `pose_correction` |
| `landmark_classes` | none | detector `class_id`s of static objects (poles, trees, ...): sent as landmarks for `pose_correction`, never tracked |
| `class_map` | `person:2`, `pedestrian:2`, `Pedestrian:2` | detector `class_id` to engine class. The class settings below know 1 car, 2 pedestrian, 3 bicycle, 4 van, 5 truck, 7 tram, 10 bus, 11 trailer, 12 motorcycle; e.g. add `car:1` |
| `keep_unmapped_classes` | `false` | track detections whose class is not in `class_map` |
| `publish_duplicates` | `false` | also publish the weaker of two tracks for one object that the detector reported as two classes (needs `bbox.size`; see `docs/operations.md`) |
| `min_score` | `0.0` | drop detections below this score |
| `default_position_std` | `0.15` | position std (m) when the detection carries no covariance |
| `class_position_std` | 0.3 for vehicles and bicycles | the same per class id, as `["1=0.3", ...]`; `[""]` uses `default_position_std` for all. Too small a value makes ids change, even of parked cars; `/diagnostics` then says `position_std_too_small` and which value is needed. Far too large a value mixes up objects next to each other (`position_std_too_large`) |
| `publish_tentative` | `false` | also publish unconfirmed tracks |
| `tf_timeout` | `0.1` | seconds an array may wait for its transform, from when the node got to it; time when the node stood still does not count |
| `stop_when_blind` | `false` | publish no tracks while a side of the LiDAR is covered where at least three people were, so that [the robot stops](../../docs/operations.md#stop-while-a-side-is-blind) with the Nav2 layer. In mode `camera_only` it is a parameter of the [detector](#a-camera-instead-of-a-lidar) |
| `max_age` | `0.5` | what the Nav2 layer's [`max_age`](../robot_perception_nav2#with-a-slow-detector) is (s): `/diagnostics` warns when the tracks regularly get older before the next ones come, and says what it has to be (0: no warning). It changes nothing else |
| `input_timeout` | `1.0` | seconds without detections before `/diagnostics` reports ERROR |
| `max_detections` | `500` | detections of one scan or image that are used; of more, those with the highest score. 0: all |
| `max_backlog` | `2` | scans in the engine at once; while it is full, only the newest array waits and older ones are skipped, so that the tracks stay current (0: never skip, e.g. to replay a bag faster than real time; more than 50 arrays that arrive while the node is busy are still lost) |
| `engine_timeout` | `5.0` | seconds without a reaction to a scan before the engine counts as hung and is restarted (0 disables) |
| `restart_engine` | `true` | restart the engine process when it exits (0.5 s back-off, doubling up to 10 s); published ids stay unique |
| `ids_since` | `0.0` | a time (`time.monotonic()`) before the first start of the node, set by the launch file: ids then begin at 100 for every second since, so that a node that is started again does not use old ids (0: begin at 1) |
| `state_file` | empty | with `stop_when_blind`: a file for the direction that is blind, set by the launch file, so that a node that is started again [stays stopped](../../docs/operations.md#stop-while-a-side-is-blind). Empty: only a new engine knows it |
| `max_speed_mps` | `4.0` | reset a track's velocity above this horizontal speed (0 disables) |
| `class_accel_spectral_density` | 10 for vehicles and bicycles | motion noise (m²/s³) of single engine classes, as `class=value`; other classes use the value in `engine_args`. `[""]`: none (also for the next three) |
| `class_initial_velocity_variance` | 100 for vehicles, 25 for bicycles | the same for the velocity variance (m²/s²) of a new track |
| `class_max_association_distance_m` | 2 for vehicles, 1.5 for bicycles | the same for the association distance (m); must exceed the way driven between two scans: raise it below 10 Hz |
| `class_max_speed_mps` | 40 for vehicles, 15 for bicycles | the same for `max_speed_mps` (0: no bound) |
| `reacquire` | `false` | re-acquire lost tracks with their id within a growing radius (opt-in; `docs/operations.md`) |
| `noise_calibration` | `""` | calibration JSON from `robot-perception calibrate` (scales the reported covariance to labelled data, and widens a detection covariance declared too small; `docs/operations.md`) |
| `adaptive_noise` | `false` | inflate the detection covariance when the NIS shows it is too small (opt-in; `docs/operations.md`) |
| `diagnostics_hardware_id` | `robot_perception` | `hardware_id` of the diagnostic status |

## Tests

```bash
source /opt/ros/$ROS_DISTRO/setup.bash
cd ros2/robot_perception_ros && python3 -m pytest test/
```

`test_node_e2e.py` runs the node against a robot driving at 0.5 m/s past one
standing and one walking person and checks the tracks in `odom` (standing
person at rest, walker at 1 m/s, two stable IDs), and with `smooth_lag` 5
that `tracks/smoothed` trails `tracks` by five scans with the same IDs. It
also makes the localization jump by 3 m, stops the detections for 2 s,
stalls the engine and kills it, and checks the IDs and `/diagnostics`. Without ROS 2 or a
release build of `robot-perception` these tests are skipped; with
`REQUIRE_ROS_E2E=1` they fail instead. CI runs them on Humble, Jazzy and Kilted, and
`scripts/ci/ros_launch_check.sh` builds both packages with colcon and starts and
stops the node with the launch file.
`scripts/soak/soak.py` runs the node for minutes or hours, stops its engine now and then,
and checks memory, delays and ids (`docs/operations.md`, "Long runs").
`test_camera.py` does the same with a camera on the robot, and `test_detector.py` tests the detector node without its network.
`test_approach.py` tests the warning of people who come.
`test_track_receiver.py` tests the example for programs that use the tracks; the C++ example has
its own tests, which `ros_launch_check.sh` runs.
`rclpy` is built for one Python version, 3.12 for Jazzy and Kilted (`python3.12 -m pytest test/`
where `python3` is newer).
