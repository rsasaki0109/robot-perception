# Changelog

## 0.1.0 (unreleased)

The first release: perception for robots that move among people. From the detections of a LiDAR or
camera detector it makes objects with a stable id, position, velocity and uncertainty, tells when not
to trust them, and hands them to Nav2.

**Tracking**

- 3D tracking of LiDAR detections in a fixed frame, with camera detections as evidence for the class.
  2D tracking of image boxes.
- People in metres from the 2D boxes of one or several calibrated cameras, without a LiDAR (`--mode camera_only`).
- `docs/deploy.md`: from a ROS 2 robot to one that drives around people and stops when it cannot see, step by step. The CI runs its commands.
- ROS 2: `camera.launch.py` goes from camera images to tracked people, with a YOLOX detector for the CPU.
- From a camera alone, people who cross keep their ids more often: by the colors of what they wear, and as tracks that lost
  their person no longer take the boxes of others.
- From a camera alone, the speed of people is steadier. The Nav2 layer draws no way ahead for people whose speed is within its
  uncertainty (`min_speed_deviations`), as most of those who only stand.
- ROS 2: `approach_node` (`approach:=true`) warns of people who walk towards the robot and will soon be too close.
- ROS 2, several cameras: an image waits for older ones of the others only if they come late often enough to be worth it.
- Motion and association settings per class, for people, bicycles and vehicles in one run.
- Fixed-lag smoothing and re-association, and the correction of jittery ego poses with landmarks (optional).

**Operation on a robot**

- `health` with every frame: stalled, missing, repeated or one-sided detections, jumps, freezes and
  delays of the ego pose, heading errors, and position errors configured too small or too large.
- People whom the sensor cannot see, behind a cover or outside a camera's image, stay in the output (`out_of_sight`)
  and in Nav2's costmap for up to 3 s.
- `camera_pitch` and `camera_yaw`: a camera that looks elsewhere than the setup says, found from the people it sees; `camera_yaw`
  up to 0.35 rad between two cameras whose images overlap, and not mistaken for a time stamp that is off while the robot turns.
- ROS 2: `check_camera` goes through the setup of a camera, from `camera_info` to its height, and says what to correct,
  for a wrong height or pitch with the numbers for TF;
  with several cameras for each by its name.
- `camera_time_offset`: the time stamps of two cameras do not belong together, found from people whom both see while the robot turns.
- `camera_yaw_pending`: two cameras are still being compared, and how many more people that takes; `check_camera` tells this from images
  that do not overlap.
- `camera_height`: a camera that is higher or lower than the setup says, told apart from a wrong pitch.
- ROS 2: the detector node warns when a camera's images are dark, covered, blurred or always the same.
  With `stop_when_blind` it publishes no detections then, and the Nav2 layer stops the robot. An image that shows nothing at all is enough for 1 s, the others take 3 s.
  For your own detector, `image_check_node` does both.
  A covered camera stays covered when its images stop for a moment.
  With `stop_when_blind`, a cover together with gaps, unreadable data, pauses or restarts of the check node, or false detections no longer lets the robot drive on in most cases.
  Nor does a restart of the tracker node or its engine while a side is blind.
  Dirt on a part of the lens is reported after two minutes of driving.
- ROS 2: the tracker measures how old the tracks get before the next ones come, and says in `/diagnostics` which `max_age` the Nav2 layer needs (`max_age_needed_s`). It warns when its new parameter `max_age` is too short, `check_camera` says what to set, and the Nav2 layer tells slow tracks from missing ones in its log.
- Crowds no longer slow the tracker down: who stands close together was one large assignment problem. 1000 people 1 m apart take 55 ms per scan instead of 4.3 s, 300 take 7 ms instead of 125 ms, with the same tracks.
  The ROS 2 node uses at most `max_detections` (500) of a scan, those with the highest score; 2000 at once made it restart the engine before. With `--coasting-penalty` (cameras), where two tracks were
  equally expensive for a box, the order of the calculation decided; now the nearer one gets it.
- ROS 2, `camera_only`: a `camera_info` with a NaN or impossible values is refused. Before, it was kept, also when a good one followed.
- One strange detection no longer costs more than itself. Before, a finite but impossibly large position (1e308) made the engine drop every track, and a direction of NaN, or a box without extent, the whole scan and
  those of the next second. A negative time stamp, a quaternion of almost 0 or a huge compressed image no longer ends a ROS 2 node.
- ROS 2: an unexpected error while the tracker node publishes a frame costs only that frame. Before, the first one ended the tracks for good while the node went on. If nothing can be published for more than
  3 s, the node ends, and the launch file starts it again.
- ROS 2: a node that is told to end while it starts, or while it publishes, ends without an error in the log. Before, the tracker left one in 15 of 180 times with 100 people around.
- ROS 2: with `stop_when_blind` the detector node checks images also while the network runs. With three cameras and a slow detector, the robot stands 0.3 to 1.2 s sooner (median) after a lens is covered, and on two
  cores or more it no longer stopped without a fault (18 runs for each of three setups).
- ROS 2: with several cameras the detector node takes turns. Before, one camera could get far more looks than another, and with a slow detector and three cameras one of them waited up to 3 s. Three cameras, the detector, the tracker and Nav2 run on two cores.
- Measured how a robot with one to three cameras drives among several people. With one it should not: it drives on when somebody outside the image comes close. A wider view, half the speed or not driving backwards did not change that; a second camera halved it. Of the places for two or three cameras, three with 120 degrees each, all around, were best.
- `scripts/camera/wide_lens.py` measures how well YOLOX finds people at the edge of a wide image: up to 50 degrees from the middle as well as in it, at 58 degrees about a fifth fewer. `scripts/nav2/drive.py` takes that into account; the best place for the cameras stays the same.
- `scripts/nav2/drive.py --people N` drives through several people at once. With `--yield` a part of them makes way for the robot. The README of the Nav2 layer says how well that goes.
- `scripts/nav2/drive.py` also drives with Nav2's obstacle layer. In open places it needs points on the ground to clear people who walked by; the docs say how.
- Nav2 layer: without recent tracks the robot's own place is an obstacle (`block_behaviors`), so that Nav2's recovery does not turn or back up while a sensor is covered.
- ROS 2: with `stop_when_blind` the tracker node publishes no tracks while a side of the LiDAR, or all of it, is covered where people were, and the Nav2
  layer stops the robot (`--health-blind-sector-hold-ms 0`).
- ROS 2: `lidar_check_node` finds a covered part of a LiDAR from its point cloud, also where nobody is, and holds the detections back then if you like.
  `tracker.launch.py` starts it with `points:=<topic>`, and `stop_when_blind:=true` sends the detections through it.
  The same with `mode:=camera_only image:=<topic>` for `image_check_node`; `camera.launch.py` takes `stop_when_blind:=true`, too.
- `camera_no_position`: people nearby are detected but get no position, because the camera is at a wrong height in the setup or its
  frame is not the optical one. The ROS 2 node says what to check. Such a frame no longer gives wrong positions.
- `detection_gaps`: how often the detector loses objects, by class and distance.
- Ids survive outages of the sensor, a covered side of the LiDAR and jumps of the localization.
- Covariance, 95 % ellipse and `id_change_probability` of every track; calibration against labelled data.
- Correction of late poses, re-acquisition of lost tracks and adaptive noise (optional).
- The ROS 2 node starts an engine that ends or hangs again, skips scans rather than fall behind, and
  tells in `/diagnostics` how long it needs and how old the tracks are when it publishes them.
- Tested for 100 minutes with simulated people and an engine that is killed or made to hang 20 times:
  200 people at 10 scans/s come out 26 ms after their detections (median, 4 cores), and the memory of
  the node does not grow. `scripts/soak/soak.py` repeats that.

**Interfaces**

- `robot-perception stream`: JSON lines in, tracks out; `replay`, `evaluate`, `calibrate` and more for recordings.
- Rust crates, a ROS 2 node (tested on Humble, Jazzy and Kilted) with example programs that use
  its tracks in Python and C++, a Nav2 costmap layer, and a browser demo.

**Installing**

The archives below hold the command line program for Linux with glibc 2.28 or newer (Ubuntu 20.04,
Debian 10, JetPack 5): `x86_64` for PCs, `aarch64` for Jetson or a 64-bit Raspberry Pi OS. Unpack one and
run `./robot-perception --help`. How to feed it with your detections is described in
[docs/stream.md](https://github.com/rsasaki0109/robot-perception/blob/main/docs/stream.md). The ROS 2 node takes the
program as `engine_executable`; the node itself is built from source with colcon
([its README](https://github.com/rsasaki0109/robot-perception/blob/main/ros2/robot_perception_ros/README.md)).
