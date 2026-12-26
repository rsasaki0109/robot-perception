# robot_perception_ros

ROS 2 node for robot-perception: 3D detections in, tracked objects with
position, velocity, covariance and a stable ID out. Tested on ROS 2 Humble,
Jazzy and Kilted.

The tracking runs in `robot-perception stream` (started by the node as a child
process); the node only converts messages and applies TF.

| | topic | type |
| --- | --- | --- |
| in | `detections` | `vision_msgs/Detection3DArray` (any frame with TF to `tracking_frame`) |
| out | `tracks` | `derived_object_msgs/ObjectWithCovarianceArray` in `tracking_frame` |
| out | `tracks/markers` | `visualization_msgs/MarkerArray`, only while someone subscribes (body, velocity arrow, ID, 95 % position ellipse; an ID followed by `?` may belong to someone else, see `id_change_probability` in `docs/operations.md`) |
| out | `/diagnostics` | `diagnostic_msgs/DiagnosticArray` at 1 Hz: the worst engine health since the last message (`ok` / `degraded` / `failed` with fault codes, `blind_direction_deg` for a blind side of the LiDAR, `pose_delay_ms`: how late the ego poses are, once known; `pose_delay` above 50 ms, `pose_delay_corrected_ms` with `follow_pose_delay`, `position_std class N`: the position error that the detections of a class need when theirs is too small, or that is enough when it is far too large, `detection_gaps class N 15-20 m`: how often the detections of tracked objects of a class pause at that distance), engine process down or crashed, scans skipped or tracks late because of overload, `ignored_classes`: classes left out because `class_map` lacks them (a warning if that is all there is), no detections for `input_timeout` |
| out | `tracks/pose_jump` | `geometry_msgs/TransformStamped`, only when the ego pose jumped in `tracking_frame`: the transform the tracks of this scan were moved by. Apply it to positions remembered from earlier scans |
| out | `tracks/pose_correction` | `geometry_msgs/TransformStamped` just before the tracks of every scan, only with `follow_pose_delay` or `pose_correction`: what the ego pose from TF was corrected by, the identity if by nothing. TF itself is not changed: to get the tracks relative to the robot, use (this transform) x (TF from the robot to `tracking_frame` at the same stamp) as the robot's pose |
| out | `tracks/smoothed` | with `smooth_lag` > 0: the same tracks re-estimated with the next `smooth_lag` scans, published that many scans late (same IDs, 23-29 % lower median velocity error on CODa) |

Failure detection, the uncertainty output and the recovery behaviour are
described in [`docs/operations.md`](../../docs/operations.md).

Each detection is placed at its box centre and transformed into
`tracking_frame` (default `odom`) with TF at the array's stamp, so the robot's
own motion does not show up as people moving. The node also tells the engine
the sensor's pose, so jumps and freezes of the localization are reported and
the tracks follow a jump (not when the detections already arrive in
`tracking_frame`: the pose is unknown then). Arrays wait up to `tf_timeout`
for their transform; without one they are dropped, and `/diagnostics` reports it.

On Humble, `rclpy` does not say when a message was received, so the reported
lateness of the tracks leaves out the time an array waited while the node was busy.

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

Other parameters go into a file, given to the launch file as
`params_file:=/path/to/params.yaml` (what it sets overrides the launch arguments):

```yaml
robot_perception_node:
  ros__parameters:
    class_map: ["human:2", "car:1"]
    min_score: 0.4
```

The detector is not included: any node publishing `Detection3DArray` works
(for the Mid-360 see `docs/mid360.md`).

## Parameters

| name | default | meaning |
| --- | --- | --- |
| `tracking_frame` | `odom` | frame the tracks are estimated and published in |
| `engine_executable` | `robot-perception` | path to the built CLI |
| `mode` | `lidar_only` | engine mode |
| `engine_args` | pedestrian motion prior, 1 m distance association, no birth within 0.8 m of a confirmed track | extra `robot-perception stream` flags |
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
| `tf_timeout` | `0.1` | seconds an array may wait for its transform |
| `input_timeout` | `1.0` | seconds without detections before `/diagnostics` reports ERROR |
| `max_backlog` | `2` | scans in the engine at once; while it is full, only the newest array waits and older ones are skipped, so that the tracks stay current (0: never skip, e.g. to replay a bag faster than real time) |
| `engine_timeout` | `5.0` | seconds without a reaction to a scan before the engine counts as hung and is restarted (0 disables) |
| `restart_engine` | `true` | restart the engine process when it exits (0.5 s back-off, doubling up to 10 s); published ids stay unique |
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
`scripts/ci/ros_launch_check.sh` builds the package with colcon and starts and
stops it with the launch file.
`scripts/soak/soak.py` runs the node for minutes or hours, stops its engine now and then,
and checks memory, delays and ids (`docs/operations.md`, "Long runs").
`rclpy` is built for one Python version, 3.12 for Jazzy and Kilted (`python3.12 -m pytest test/`
where `python3` is newer).
