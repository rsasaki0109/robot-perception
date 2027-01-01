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
global_costmap:
  global_costmap:
    ros__parameters:
      plugins: ["static_layer", "obstacle_layer", "tracks_layer", "inflation_layer"]
      tracks_layer:
        plugin: "robot_perception_nav2::TracksLayer"
```

Keep the obstacle layer: it sees what the detector does not. **Use this layer in both costmaps.** With the local one alone the planner leads the robot
straight at people, and it only stops in front of them. Simulated with the LiDAR and Nav2's default behaviour tree, 9 runs each (`scripts/nav2/drive.py --tree`, with `--local-only` for the first):

| the layer in | somebody comes towards the robot: closer than 0.5 m | stands in the way: closest, median | crosses: closest, median |
| --- | --- | --- | --- |
| the local costmap | 9 of 9, the robot stood | 0.8 to 0.9 m | 1.2 to 1.4 m |
| both | 1 of 9, the robot stood | 1.2 m | 1.0 to 1.4 m |

The price: the planner changes the way for somebody who only passes.

### Together with the obstacle layer

The same drive between two walls, with two posts beside the way of every run, and the LiDAR's points in Nav2's obstacle layer (`--cloud --things 2 --layers ...`). 12 runs for each kind of person, the layers in both costmaps:

| layers | closer than 0.5 m: crosses / stands / comes | did not arrive within 40 s | hit a post |
| --- | --- | --- | --- |
| obstacle layer | 2 / 0 / 4 | 2 of 36 | 0 of 36 |
| tracks layer | 0 / 0 / 0 | 0 of 36 | 10 of 36: it knows only people |
| both | 0 / 0 / 2, the robot stood | 0 of 36 | 0 of 36 |

**Let points on the ground clear the obstacle layer, too.** Nav2's usual `min_obstacle_height` leaves them out. Where no wall is behind, nothing then shows that the way is free again, and somebody who walked by stays in the costmap like a wall.
In an open place (`--open`), with somebody crossing, the robot arrived within 40 s in 19 of 32 runs (obstacle layer alone 9 of 16, both 10 of 16). With a second source that only clears, in 32 of 32:

```yaml
      obstacle_layer:  # in both costmaps
        plugin: "nav2_costmap_2d::ObstacleLayer"
        observation_sources: points ground
        points: {topic: /lidar/points, data_type: PointCloud2, marking: true, clearing: true, min_obstacle_height: 0.1, max_obstacle_height: 1.8, obstacle_max_range: 6.0, raytrace_max_range: 8.0}
        ground: {topic: /lidar/points, data_type: PointCloud2, marking: false, clearing: true, min_obstacle_height: -1.0, max_obstacle_height: 1.8, raytrace_max_range: 8.0}
```

- The layer is flat: a ray that passes above a low thing clears it, if no point hits it any more, as when it is close to the robot and below the LiDAR's view. That is so with every clearing source, but there is one more now. Use another sensor for low things.
- The clouds are computed: flat ground, no noise. On a slope or grass points on the ground may count as obstacles; then `min_obstacle_height` of `points` has to be higher. A 2D scanner was not tried.

### Among several people

The same drive of 8 m through several people at once (`--cloud --tree --stop-when-blind --people 6 --width 4 --layers both`): some walk along the corridor in both directions, some across, some stand in pairs. 24 runs each:

| corridor, people within 14 m | obstacle layer: arrived within 40 s / drove towards people closer than 0.5 m | both layers | both, `max_uncertainty: 0.0` |
| --- | --- | --- | --- |
| 10 m wide, 6 | 24 / 5 | 24 / 0 | 24 / 0 |
| 10 m wide, 10 | 24 / 6 | 22 / 0 | 24 / 0 |
| 4 m wide, 3 | 24 / 3 | 24 / 0 | 24 / 1 |
| 4 m wide, 6 | 24 / 9 | 21 / 0 | 22 / 0 |

- **With this layer the robot drove at nobody in 96 runs, with the obstacle layer alone at 23 people.** The price: it stands a little more, and 5 of the 96 runs took longer than 40 s.
- `max_uncertainty: 0.0` changes little. The default stays.

These people do not look at the robot. With `--yield` a part of them, or all, walk around it and around each other. Both layers, 24 runs each:

| corridor, people within 14 m | nobody makes way: arrived / people who walked closer than 0.5 m to the robot | half of them do | all do |
| --- | --- | --- | --- |
| 10 m wide, 6 | 24 / 6 | 24 / 6 | 24 / 1 |
| 10 m wide, 10 | 22 / 17 | 21 / 9 | 23 / 0 |
| 4 m wide, 3 | 24 / 9 | 23 / 5 | 23 / 7 |
| 4 m wide, 6 | 21 / 28 | 21 / 18 | 16 / 12 |

- **People who make way come close less often, but the robot does not arrive sooner.** Among 6 people in a corridor 4 m wide it arrived less often: who waits or walks around stays near the robot for longer
  (1.3 people within 1.5 m on average instead of 1.0), and it waits as well.
- The robot drove at nobody in these runs either.
- How they make way is made up, not measured on real people. Do not rely on it: some people do not look.
- An earlier version of this page said that the robot often does not get through a corridor 4 m wide (20 of 48 runs). That came from the simulation: people who crossed went to and fro in one place and closed the corridor like a door.
  Now they walk on along the wall before they come back.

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
| `block_behaviors` | `true` | without recent tracks the robot itself is an obstacle, so that Nav2 [does not turn or back up](#when-nav2-recovers) either. Only with `require_tracks` |
| `enabled` | `true` | |

If the robot does not move, look for "no tracks yet" or "the newest tracks are X s old" in Nav2's log. An
empty array of tracks is fine (also from a covered sensor, unless `stop_when_blind` is set for the [camera](../../docs/camera-only.md#stop-while-a-camera-cannot-see) or the [LiDAR](../../docs/operations.md#stop-while-a-side-is-blind)); no array means that the tracker or the detector is down.

### With a slow detector

`max_age` has to be more than the age of the tracks when they arrive **plus** the time until the next ones. Otherwise the robot hesitates although
nothing is broken: Nav2 waits for the costmap, "Control loop missed its desired rate" appears, and at worst it ends the action.

**The tracker measures what it has to be**, with any detector: `max_age_needed_s` in its `/diagnostics`, from the last 30 s, with a fifth and 0.05 s to spare. It varies by some tenths, so let the robot drive for a few minutes
with everything running, and take the largest value, but at least 0.5 s. Put it into `max_age` of both costmaps and of the [tracker node](../robot_perception_ros#parameters), which warns when that is not enough. This layer warns, too: "the tracks keep coming, but get up to X s old ...".

Three cameras among 6 people (simulated, [the same as here](../../docs/camera-only.md#on-the-same-cores)), 12 runs for each row. First with 0.5 s, then with the middle value that the tracker had named:

| detector, cores | named | Nav2 late, 0.5 s / as named | arrived, 0.5 s / as named |
| --- | --- | --- | --- |
| `yolox_tiny`, 1 | 1.1, 0.9 s | 135 / 3 | 12 / 12 |
| `yolox_tiny`, 2 | 0.6, 0.6 s | 3 / 2 | 12 / 12 |
| `yolox_s`, 2 | 1.2, 1.2 s | 608 / 5 | **7** / 12 |
| `yolox_s`, 3 | 1.0, 0.9 s | 117 / 3 | 12 / 12 |

When other programs took most of these cores for 60 s, the tracker warned after 2 s and until 28 s after they had ended.

To guess it beforehand: 2 x (time per image, from the log of the [person detector](../robot_perception_ros#a-camera-instead-of-a-lidar)) x (number of cameras) + 0.2 s, for example 0.9 for three cameras and 110 ms. The price: when the tracks really stop, the robot stops
that much later, at 0.8 m/s about 0.25 m for 0.3 s.

### When Nav2 recovers

When the controller or the planner fails, Nav2's default behaviour trees clear the costmaps, spin, wait and back up. These behaviors do not ask whether the costmap is current, only whether the robot's footprint is free.
So a robot that stood, as its sensor was covered, turned and backed up without seeing anything. Now the layer marks the place of the robot as an obstacle while there are no recent tracks, and they end with "Collision Ahead".
Simulated on Jazzy, a cover of 25 s (`drive.py --tree --cover 0 --stop-when-blind --covered 25`), moved after the robot had stood:

| the sensor, behaviour tree | runs each | before | now |
| --- | --- | --- | --- |
| LiDAR, Nav2's default | 3 | 0.3 m back, 245 to 252 degrees | 0 m, 17 degrees |
| LiDAR, one that always recovers | 3 | 0.3 m back, 274 to 277 degrees | 0 m, 23 degrees |
| camera, one that always recovers | 2 | 0.3 m back, 277 degrees | 0 m, 23 degrees |
| LiDAR with the tracker's own [`stop_when_blind`](../../docs/operations.md#stop-while-a-side-is-blind), one that always recovers | 2 | drove on under the cover, 6 m: it had turned until it saw people on the side that was blind | 0 m, 23 degrees |

- **It still twitches:** Nav2's spin gives its first command, 0.1 s long, before it looks at the costmap: about 6 degrees each time. To avoid that, take `Spin` out of the behaviour tree.
- It drives on up to 5 s after the view is free, as the tree may be in its `Wait`.
- `assisted_teleop` looks at the same costmap, so it should not move the robot then, either (not tried). Your own remote control does, if it does not go through Nav2.
- Trees and behaviors of your own that do not check for collisions are not stopped. Neither is anything on Humble tried: check there that the robot stays.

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
