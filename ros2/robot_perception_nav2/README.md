# robot_perception_nav2

A costmap layer for [Nav2](https://nav2.org) with the people that
[`robot_perception_ros`](../robot_perception_ros) tracks (Humble, Jazzy, Kilted). Nav2 brings no tracker of
its own. The layer

- marks everybody as an obstacle where they are **now**: moved on by the time since the detection;
- gives a cost, which falls with time, to where they will be in the next 1.5 s if they walk on;
- leaves more room around a track whose position or velocity is uncertain;
- **stops the robot when the tracks stop**: without tracks of the last 0.5 s the costmap is not
  "current", and Nav2 does not drive on as if nobody were there.

## Use

The whole way onto a robot, with what to check: [Onto your robot, step by step](../../docs/deploy.md).

```bash
cd ~/ros2_ws/src && ln -s /path/to/robot-perception/ros2/robot_perception_{ros,nav2} .
sudo apt install ros-$ROS_DISTRO-nav2-costmap-2d ros-$ROS_DISTRO-derived-object-msgs
cd ~/ros2_ws && colcon build --packages-select robot_perception_ros robot_perception_nav2 && source install/setup.bash
```

Start the tracker as described [there](../robot_perception_ros#readme), and add the layer to the
parameters of Nav2, before the inflation layer:

```yaml
local_costmap:
  local_costmap:
    ros__parameters:
      plugins: ["obstacle_layer", "tracks_layer", "inflation_layer"]
      tracks_layer:
        plugin: "robot_perception_nav2::TracksLayer"
```

Keep the obstacle layer: it sees what the detector does not. Use this layer in the local costmap; in
the global one a person who passes makes the planner change the way.

| parameter | default | meaning |
| --- | --- | --- |
| `topic` | `/tracks` | the tracks. A name without `/` is looked for below the costmap's namespace |
| `radius` | `0.35` | radius (m) of a person or bicycle |
| `vehicle_radius` | `1.0` | the same for cars and trucks. The tracks have no size or heading: the obstacle layer has to see the shape |
| `prediction_time` | `1.5` | seconds ahead (0: only where they are now) |
| `prediction_cost` | `200` | cost of the way ahead, falling to a quarter; below 253, so that the robot may still cross it |
| `min_speed` | `0.2` | slower objects (m/s) are taken to stand |
| `min_speed_deviations` | `1.0` | so are those whose speed is less than this many of its standard deviations (`0`: only `min_speed` counts) |
| `max_uncertainty` | `0.5` | at most this much (m) is added to the radius for the standard deviation of the position |
| `max_age` | `0.5` | tracks older than this (s, from the time stamp of the detections) are not used. With a slow camera detector [more is needed](#with-a-slow-detector) |
| `require_tracks` | `true` | not "current" without recent tracks. `false`: the robot drives on as if nobody were there |
| `enabled` | `true` | |

If the robot does not move, look for "no tracks yet" or "the newest tracks are X s old" in Nav2's log. An
empty array of tracks is fine (also from a covered sensor, unless `stop_when_blind` is set for the [camera](../../docs/camera-only.md#stop-while-a-camera-cannot-see) or the [LiDAR](../../docs/operations.md#stop-while-a-side-is-blind)); no array means that the tracker or the detector is down.

### With a slow detector

`max_age` has to be more than the age of the tracks when they arrive **plus** the time until the next ones. Otherwise the robot hesitates although
nothing is broken: Nav2 waits for the costmap, "Control loop missed its desired rate" appears, and at worst it ends the action. With the
[person detector](../robot_perception_ros#a-camera-instead-of-a-lidar), look at how long an image takes in its log and set

`max_age` = 2 x (time per image) x (number of cameras) + 0.2 s, but at least 0.5 s,

for example 0.8 for two cameras and 110 to 150 ms. [Measured](../../docs/camera-only.md#driving-with-nav2). The price: when the tracks really stop, the robot stops
that much later, at 0.8 m/s about 0.25 m for 0.3 s.

## Measured

Nav2's controller server (MPPI, at most 0.8 m/s, costmap at 10 Hz) and the real tracker node, with a simulated
robot that drives 8 m straight while a person who does not look out crosses its way at 0.9 to 1.4 m/s; detections at
10 Hz with 5 cm of noise. Distance between the centres (Jazzy):

| | runs | closest: median / worst | under 0.5 m | time, median |
| --- | --- | --- | --- | --- |
| without the layer | 23 | 0.80 / 0.17 m | 7 | 13 s |
| layer, `prediction_time: 0` | 23 | 1.02 / 0.64 m | 0 | 15 s |
| layer | 23 | 1.15 / 0.73 m | 0 | 15 s |

With a planner that finds a new way every second, people who stand in the way or come towards the robot, and one to three cameras in
place of the LiDAR: [camera-only.md](../../docs/camera-only.md#driving-with-nav2), with `scripts/nav2/drive.py`.

`min_speed_deviations` came later. With it, the closest distances were 1.21 / 1.14 m for people who stand in the way (before 1.21 / 1.13 m), 0.92 / 0.78 m for those who come
towards the robot (0.87 / 0.49 m) and 1.31 / 1.04 m for those who cross (1.27 / 0.99 m), 14 runs each with the LiDAR: no worse. The differences can be chance.

The layer needs 0.4 ms per update of the costmap with 10 walking people, 1.7 ms with 50 and 7 ms with 200.
The prediction itself helped little here. There was no obstacle layer in any of them: one that sees
the person would do about the same as the second row.

When the tracker was killed while the robot drove at full speed (4 times on Jazzy, 2 on Kilted), the robot stood after 0.8 to
0.9 s and 0.5 to 0.6 m. Nav2 ends the `FollowPath` action then ("Costmap timed out waiting for update"); it has to be sent
again, as Nav2's behaviour trees usually do. The robot drove on 0.6 to 1.7 s after the start of the new tracker.
On Humble the layer was only built and tested, not driven: check there that your robot stops. This is a help to
drive around people, not a safety function: that needs a certified sensor.
