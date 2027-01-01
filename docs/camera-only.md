# People from a camera alone

With `--mode camera_only` the engine follows people from the 2D boxes of one calibrated camera, or of several, without
a LiDAR. The result is the same as from a LiDAR: positions and velocities in metres in a fixed frame,
their uncertainty, health and stable ids. So the ROS 2 topics and the [Nav2 layer](../ros2/robot_perception_nav2)
work as they are.

![Above, the camera image of a street with rings on the ground under the people, their distances and arrows for where they go; below, the same people in space. The camera is covered for 1.5 s and they stay as dashed outlines.](../assets/camera.webp)

Every detector for people in images gives the 2D boxes. One for the CPU, YOLOX with `onnxruntime`, is included: as a
[ROS 2 node](../ros2/robot_perception_ros#a-camera-instead-of-a-lidar) that starts together with the tracker, and for files in
[`scripts/camera/detect_yolox.py`](../scripts/camera/detect_yolox.py). [Which size?](#which-detector)

## Where a person is

Two things tell the distance: the feet stand on the ground, and people are about equally tall. The engine solves for both at once,
with the errors of the box, of the height (1.7 m, standard deviation 0.1 m) and of the camera's pitch
(0.01 rad), and gives every person a covariance that is long along the view and short across it
([`lift.rs`](../crates/robot-perception-engine/src/lift.rs) has the equations).

| The box | What counts |
| --- | --- |
| feet and head in the image | both |
| hidden feet: the ground would say much farther than the height does | the head |
| a child, somebody sitting | the feet |
| cut off below by the image: somebody near | the head, and if the camera is at head height or the head is cut off, too, the width: rough |
| of another class | the point where it meets the ground |
| above the horizon, or farther than 25 m | no position |

A person who is taller than the mean looks nearer in every image. A filter would take that for new noise each
time and become too sure, so the error of the last single box is added to the covariance that is reported.

## What it needs

- **Calibration.** Intrinsics of the rectified image. The ROS 2 node takes `camera_info` and can also remove the distortion itself.
- **The camera's place on the robot**: height and pitch count. An error of 0.01 rad (0.6 degrees) in the pitch is 0.4 m at 8 m
  distance for a camera at 1.65 m, and 1.1 m for one at 0.6 m if only the feet are seen.
- **Flat ground** where the robot is. On a slope or a kerb ahead, distances are wrong. Give more `--camera-pitch-std` for a robot
  that rocks: the height of the people then counts more.
- **Ego poses**, if the robot moves.

## How exact it is

KITTI tracking (camera at 1.65 m on a car, 10 images/s, flat streets), YOLOX-l boxes with a score of at least 0.5, against the
labels made with a LiDAR. The settings were looked at on parts of sequences 0019 and 0016 (15 s each):

| Distance | Along: median / 90 % | Mean, + is too far | Across: median | Inside 95 % | Labels found |
| --- | --- | --- | --- | --- | --- |
| 0 to 5 m | 0.91 / 1.89 m | -0.13 m | 0.06 m | 92 % | 24 of 32 |
| 5 to 10 m | 0.16 / 0.65 m | +0.13 m | 0.05 m | 97 % | 613 of 727 |
| 10 to 15 m | 0.26 / 0.76 m | +0.20 m | 0.04 m | 95 % | 794 of 910 |
| 15 to 25 m | 0.50 / 1.45 m | +0.24 m | 0.05 m | 81 % | 928 of 1198 |

and then once on 15 s of sequence 0013:

| Distance | Along: median / 90 % | Mean, + is too far | Across: median | Inside 95 % | Labels found |
| --- | --- | --- | --- | --- | --- |
| 0 to 5 m | 0.11 / 0.12 m | -0.11 m | 0.06 m | 100 % | 2 of 3 |
| 5 to 10 m | 0.41 / 1.10 m | +0.53 m | 0.03 m | 78 % | 36 of 40 |
| 10 to 15 m | 0.69 / 1.67 m | +0.58 m | 0.04 m | 91 % | 96 of 104 |
| 15 to 25 m | 0.76 / 2.01 m | +0.68 m | 0.05 m | 92 % | 152 of 182 |

- "Inside 95 %" is how often the label is inside the 95 % ellipse that is reported. It should be 95.
- On the second part people are placed about half a metre too far on average ([probably KITTI's pitch](#is-the-camera-where-you-think)), and the ellipse is too small between 5 and 10 m. We did
  not change the settings after seeing that.
- Only matches within 3 m count, so larger errors show as labels not found.
- Nearer than about 6 m this camera does not see the feet, and it is at head height, so only the width is left.
- It was not measured indoors. For a lower camera, on a robot, see below.
- No tracking score is given: people who sit or ride a bicycle are not pedestrians in KITTI's labels, but the detector reports them.

[`scripts/camera/measure_kitti.py`](../scripts/camera/measure_kitti.py) has the commands.

### Which detector

The same 451 images, now with the detector of the ROS 2 node: one look at the whole image, scores from 0.3. Median error along the view, and labels found.
The time is per image with 2 and with 4 threads of a 2.1 GHz Xeon, without a GPU:

| Network | 5 to 10 m | 10 to 15 m | 15 to 25 m | Time |
| --- | --- | --- | --- | --- |
| `yolox_nano` (4 MB) | 0.27 m, 79 % | 0.41 m, 81 % | 0.77 m, 40 % | 19 / 20 ms |
| `yolox_tiny` (20 MB) | 0.27 m, 83 % | 0.43 m, 83 % | 0.64 m, 48 % | 37 / 29 ms |
| `yolox_s` (36 MB) | 0.23 m, 84 % | 0.35 m, 84 % | 0.64 m, 72 % | 109 / 69 ms |
| `yolox_l`, as in the table above | 0.17 m, 85 % | 0.28 m, 88 % | 0.51 m, 78 % | not for a live robot |

- **`yolox_s` is a good start; `yolox_tiny` where the CPU is small.** Up to 15 m they find about as many people. The small ones place them less exactly and lose them farther away.
- KITTI's images are very wide (1242 x 375), so people come out smaller in the network's input than from a usual camera of 70 degrees. There, expect more far people.
- **Few images are enough.** With every third image only, 3.3 a second, the errors up to 15 m stayed the same and 0 to 3 % fewer labels were found.
- Within 5 m there are only a few dozen labels in these recordings: too few to compare the networks.

### At the edge of a wide image

A rectified image stretches people the more sideways the farther they are from its middle: at 55 degrees they are 1.7 times as wide for their height. Does the detector still find them?
400 people who stand free in 324 CODa images, put by calculation at that angle of an image with a view of 120 degrees, which ends at 60. Found by `yolox_tiny`, by their height in the network's input:

| Height | 0 degrees | 30 | 45 | 50 | 55 | 58 |
| --- | --- | --- | --- | --- | --- | --- |
| 28 px | 56 % | 72 % | 70 % | 70 % | 59 % | 48 % |
| 40 px | 88 % | 90 % | 89 % | 89 % | 80 % | 72 % |
| 56 px | 95 % | 97 % | 95 % | 93 % | 90 % | 80 % |
| 90 px | 99 % | 99 % | 98 % | 96 % | 92 % | 80 % |
| 150 px | 100 % | 100 % | 99 % | 98 % | 90 % | 75 % |

- **Up to 50 degrees hardly anything is lost, at 55 a little, at 58 about a fifth.** So do not count on the outermost 5 degrees of such an image, and let images overlap a little if you can. Views up to 90 degrees are not affected.
- It is the stretching: at the same place but not stretched, 98 to 99 % of those with 90 px or more were found at 58 degrees.
- **`yolox_s` loses less:** at 55 degrees at most 5 % of those with 40 px or more, at 58 degrees 4 to 16 % (200 people).
- The boxes stay good: for people of 40 px or more, feet and height were off by at most 3 % of the height.
- These are computed images, not those of a real wide lens, which is also blurred and dark at the edge. An image that is not rectified stretches people less; that was not measured.
- Compare the columns, not the numbers with the table above: here only people count whom `yolox_l` found and nothing hides.

[`scripts/camera/wide_lens.py`](../scripts/camera/wide_lens.py) repeats this with your images, and `scripts/nav2/drive.py` misses that many people at the edge.

### Tracks where nobody is

In the same 451 images, with the labels of all people, also those who sit or ride, `min_score` of the ROS 2 node from 0.3 to 0.6. People and tracks are summed over the images; a track counts as
false if it is inside the image and no labelled person is there:

| `min_score` | `yolox_s`: false tracks | longest | labels found at 5 to 10 / 10 to 15 / 15 to 25 m | `yolox_tiny`: false tracks | longest | labels found |
| --- | --- | --- | --- | --- | --- | --- |
| **0.3** | 114 of 4423 | 1.7 s | 84 / 84 / 72 % | 136 of 3916 | 1.6 s | 83 / 83 / 48 % |
| 0.4 | 70 of 3780 | 1.4 s | 82 / 83 / 63 % | 58 of 3202 | 1.2 s | 79 / 79 / 37 % |
| 0.5 | 51 of 3374 | 1.1 s | 81 / 80 / 53 % | 46 of 2545 | 0.9 s | 74 / 69 / 25 % |
| 0.6 | 39 of 2994 | 1.1 s | 79 / 77 / 43 % | 10 of 2014 | 0.6 s | 67 / 59 / 13 % |

- **0.3 stays the default.** About 3 % of the tracks are false, and with `yolox_s` only 21 of the 114 are within 10 m. A higher value costs more people than it removes false tracks.
- Most of them are not things taken for people: they are tracks of real people that went on for a moment after the last detection. We looked at the images of all tracks
  that never met a labelled person, 15 with both networks. Things were three: a dark bush next to a door, a scooter and bags, all 13 m away or more, each for about 2 s or less while the car drove past.
- People who left the image are kept for 3 s on purpose and are not counted here.
- These are three streets seen from a moving car. **A robot that stands in front of a poster, a mannequin or a mirror will see somebody there as long as the detector does.**
  More images do not help then. Try your building, and raise `min_score` if it is needed.

[`scripts/camera/false_tracks.py`](../scripts/camera/false_tracks.py) counts them.

### On a small robot

CODa: a Clearpath Husky among people on a campus, its camera 0.5 to 0.8 m above the ground.

**With a detector on the images.** Three windows of 10 s in dense crowds, 0.63 to 0.74 m above the ground, `yolox_s`, boxes from a score of 0.3, no setting of the engine changed:

| Distance | Along: median / 90 % | Mean, + is too far | Across: median | Inside 95 % | Labels found |
| --- | --- | --- | --- | --- | --- |
| 0 to 5 m | 0.17 / 0.37 m | -0.08 m | 0.04 m | 99 % | 185 of 187 |
| 5 to 10 m | 0.34 / 1.02 m | +0.24 m | 0.06 m | 93 % | 1157 of 1403 |
| 10 to 15 m | 0.44 / 1.55 m | +0.27 m | 0.09 m | 78 % | 1197 of 1704 |
| 15 to 25 m | 0.66 / 1.94 m | -0.06 m | 0.16 m | 63 % | 883 of 2462 |

- **Up to 10 m the positions and their ellipses hold. Beyond, do not trust the ellipse in a crowd:** it holds 78 % of the labels, then 63 %, instead of 95 %.
  A larger error for the edges of the boxes did not repair that (80 % and 63 % with more than twice the error) and made KITTI worse, so it stays.
- **People are missed where they overlap in the image.** At 5 to 10 m it found about 95 % of those who stand alone and 82 % of those who overlap with
  somebody. Nine in ten overlapped here.
- `yolox_tiny` is similar up to 5 m; at 5 to 10 m its median is 0.44 m and it found 76 %, at 15 to 25 m only 19 %.
- **Ids change more often** than with boxes made from the labels: [see below](#people-who-cross).
- The images seem to be taken after the labels' time: people's boxes were 23, 83 and 58 ms late in the three windows. The table moves labels and poses by 60 ms
  (`--image-late-ms 60`), a value found on these same windows. It changes little but the error across near the robot (0.08 m without it).

**With boxes from the labels**, for more windows and without what a detector misses or gets wrong. They were made
from the 3D labels of people who are not heavily occluded, with 2 % of their height as noise and cut off at the border of the image. So this shows what
the low camera, the real ground, the real heights of people and the robot's motion cost.
All 8 windows of 16 s, no setting changed:

| Distance | Along: median / 90 % | Mean, + is too far | Across: median | Inside 95 % | Labels found |
| --- | --- | --- | --- | --- | --- |
| 0 to 5 m | 0.14 / 0.34 m | -0.03 m | 0.07 m | 99 % | 1214 of 1246 |
| 5 to 10 m | 0.25 / 0.66 m | +0.04 m | 0.05 m | 97 % | 4002 of 4148 |
| 10 to 15 m | 0.44 / 1.17 m | -0.14 m | 0.05 m | 93 % | 4461 of 4910 |
| 15 to 25 m | 0.57 / 1.62 m | -0.23 m | 0.06 m | 89 % | 4520 of 5699 |

**The camera's pitch decides.** With it 0.04 rad (2.3 degrees) wrong, the median error at 5 to 10 m is 0.6 m instead of 0.25 m, the ellipse holds only 29 to 52 % of the
labels instead of 97 %, and at 10 to 15 m only 24 to 43 % of the people are found. The table is for a robot frame that is level with the
ground, which was taken from the labels; [the engine notices](#is-the-camera-where-you-think) when yours is not.

[`scripts/camera/measure_coda.py`](../scripts/camera/measure_coda.py) has the commands, also for boxes from a detector.

### People who cross

How often somebody's id changed within 15 m, in the three crowded windows of CODa (30 s together) and the same 45 s of KITTI as above. Only images in which it is
clear whose box it is count; about half of the changes that a simple count shows are people who hide each other so much that the label does not tell it either:

| | CODa, `yolox_s` | CODa, `yolox_tiny` | KITTI, `yolox_s` | KITTI, `yolox_tiny` |
| --- | --- | --- | --- | --- |
| before | 124 | 158 | 43 | 77 |
| `--coasting-penalty 2` | 122 | 124 | 35 | 64 |
| **and the colors of what they wear** (`--appearance-weight 40`) | **102** | **102** | **28** | **60** |

With boxes from CODa's labels it is 45 before and 41 with the penalty.

- **Most changes were thefts.** A track that had lost its person took the box of a neighbour who had a track already, because the less certain a track is, the more
  boxes fit it. The penalty makes such tracks more expensive.
- **The colors** are a histogram of the chest and one of the legs, 200 numbers for each box, about 0.5 ms each. They help less where people wear the same, as in
  a warehouse, or in poor light. That was not measured, nor anything indoors.
- Both only decide who gets a box. No box that is near enough to a track is refused for its colors: that saved a few changes more, but about 5 % of the people found at 10 to 15 m were then lost.
  As it is now, about as many people are found (up to 1 % fewer within 15 m, 3 % beyond), and the median errors along the view differ by 0.04 m at most from 5 m on. Not all is as good: with
  `yolox_s` on KITTI, the 90 % error at 5 to 10 m grew from 0.78 to 1.01 m.
- They were chosen on CODa, with an eye on KITTI, so KITTI is not an untouched test. In a dense crowd ids still change: do not build on an id for longer than somebody is in plain view.

[`scripts/camera/id_switches.py`](../scripts/camera/id_switches.py) counts them. The other tables on this page are from before these two.

### Speed

Nav2 needs to know where people are going. The same recordings, tracks of at least 1 s within 15 m, against the slope of the labels within 0.5 s:

| | CODa, `yolox_s` | CODa, `yolox_tiny` | KITTI, `yolox_s` | KITTI, `yolox_tiny` |
| --- | --- | --- | --- | --- |
| error of the velocity, median / 90 %, before | 0.38 / 1.68 m/s | 0.42 / 1.70 m/s | 0.31 / 1.16 m/s | 0.42 / 1.32 m/s |
| **with `--accel-spectral-density 0.2`** instead of 0.5 | 0.35 / 1.44 m/s | 0.39 / 1.51 m/s | 0.25 / 0.85 m/s | 0.36 / 1.15 m/s |
| where a walking person is in 1 s, median error: goes on / stays | 0.65 / 1.33 m | 0.79 / 1.31 m | 0.38 / 1.48 m | 0.60 / 1.47 m |
| people who stand but seem to go faster than 0.2 m/s | 71 % | 67 % | 85 % | 85 % |

- **Up to 15 m, the speed is worth using**: it cuts the error of where somebody will be in 1 s by 40 to 75 %. Nearly all of the error is along the view; across, the median is 0.1 m/s.
- **Beyond 15 m, do not build on it.** On CODa half of the walking people seem to go more than 45 degrees off, and for the next 0.5 s it is no worse to take them as standing.
- **Who stands seems to move**, so compare a speed with its own standard deviation, about 0.4 m/s here. The [Nav2 layer](../ros2/robot_perception_nav2) draws a way ahead only
  if the speed is more than one: for 26 to 38 % of those who stand instead of 72 to 93 %, and still for 97 to 98 % of those who walk.
- With 0.2 the ids change as often as with 0.5 (355 and 352 times in all six sets), the positions stay about the same, and people who had just changed their speed were followed about as well.
  The standard deviation of the velocity became a little too small: 82 to 94 % are inside the 95 % ellipse, 86 to 94 % before.
- Few people stood: about 200 boxes on CODa and 30 on KITTI, of a handful of people.

[`scripts/camera/velocity.py`](../scripts/camera/velocity.py) measures it. The other tables on this page are from before, with 0.5.

## Is the camera where you think?

A pitch that is a little wrong makes every distance wrong. The feet and the heads of upright people tell it: the engine compares
them for everybody who is seen whole, and takes the median over the last 40 people. From 8 people on, `health.camera_pitch` says how
much further down the camera looks than the setup says, and how sure that is. The fault `camera_pitch` is raised when the error is
more than 0.02 rad (1.1 degrees; `--health-max-camera-angle-rad`) beyond two standard deviations for 2 s, so that braking does not raise it; until then `suspected` is set. In ROS 2 it is in `/diagnostics`.

On the same 15 s pieces of KITTI, with the camera of the setup turned on purpose (up to 0.05 rad: all 21 cases):

| Turned by | Found in 0019 | 0016 | 0013 | Fault after |
| --- | --- | --- | --- | --- |
| nothing | +0.013 | +0.020 | +0.015 rad | never |
| 0.02 rad up / down | +0.030 / -0.009 | +0.040 / 0.000 | +0.035 / -0.005 rad | 3 to 8 s / never |
| 0.03 rad up / down | +0.042 / -0.020 | +0.054 / -0.009 | +0.045 / -0.017 rad | 3 to 8 s / never |
| 0.05 rad up / down | +0.063 / -0.037 | +0.074 / -0.033 | +0.065 / -0.036 rad | 2 to 13 s |

- **It follows what was added, and found an error in KITTI itself:** the camera seems to look 0.013 to 0.020 rad further down than KITTI's
  calibration against its LiDAR says. The labels agree: the feet of people come up by 0.014 to 0.015 m per metre of distance.
- With the value put into the setup, people in 0013 were 0.07 m too far on average at 5 to 10 m instead of 0.53 m, and 0.03 instead of 0.58 m at
  10 to 15 m; 0019 gets better there, too. In 0016 it was too much: people came out 0.4 to 0.7 m too near instead of 0.0 to 0.3 m
  too far. So a value can be wrong by about 0.006 rad, and the engine only reports it. Check it before you change the setup.
- People who sit look like a wrong pitch. They are left out by the shape of their box (wider than 0.45 of its height).
- A slope looks the same as a wrong pitch, and a wrong `person_height` changes it a little.
- The detector matters little: [all four sizes of YOLOX](#which-detector) agree within 0.005 rad. In sequence 0016 KITTI's own error of about 0.02 rad is right at the limit,
  and with `yolox_s` and `yolox_tiny` it was suspected for 1.1 and 0.3 s, too short for a fault.
- **Near the ground**, on [the small robot](#on-a-small-robot) with boxes from labels, 7 of the 8 windows had enough people. With a right setup it found
  -0.012 to +0.006 rad, never a fault. With 0.04 rad added it found +0.030 to +0.045 and -0.048 to -0.030 rad, a fault in all 14 cases. With the LiDAR's frame
  taken as level, which it is not, it raised a fault in the 6 of 8 windows where the labels say the ground rises by 0.024 to 0.039, and in neither of the 2 with 0.007 and 0.011.
- **The same with a detector on the images** (three windows, `yolox_s` and `yolox_tiny`): -0.005 to +0.002 rad with a right setup, never a fault. With 0.04 rad added either way
  it found 0.034 to 0.044 rad, a fault after 2.2 to 2.5 s in all 12 cases.
- Hidden feet do more harm to a camera near the ground than to one at head height. That was only simulated (0.6 m, every sixth person with hidden feet:
  0.05 rad found within 0.01 rad).

**Between cameras**, somebody whom two see at once must be in the same direction for both. `health.camera_yaw` has the difference
from 8 people on, with the fault `camera_yaw`. It cannot tell which of the two is turned. The images must overlap so far that a whole
person fits, 10 degrees at 3 m. A single camera's yaw is not checked.

**No answer is not a good answer.** Until there is one, `health.camera_yaw_pending` names the other camera, how many `people` agree on one angle so far, and how many are `needed`: 8, or more if
others agree on another angle by chance. In ROS 2 it is in `/diagnostics`, and `check_camera` tells what to do. When the images overlap, half of those needed were there within 10 to 15 s in most of the runs on
real images below. When they do not, a few still look alike: 1 to 3 of 8 with up to 24 people in simulation, up to 7 of 10 with 40. So a number that stays below half means that the images do not overlap enough, or that nobody walks there.

With more than about 0.05 rad the tracker no longer takes the two for one person. So all pairs of people at a similar distance are compared: those who are one person agree
on the angle, up to 0.35 rad. In simulation, 20 s with 12 or 24 people who walk across 3 to 11 m ahead, and boxes with noise and misses:

| Two simulated cameras | Fault with images that overlap by 21 degrees | by 10 degrees |
| --- | --- | --- |
| turned by 0.03 or 0.05 rad | in 24 of 24 | 23 of 24 |
| turned by 0.07 to 0.3 rad | in 48 of 48 | 39 of 48 |
| right, with 24 or 40 people | in none of 32 | none of 32 |

- **On real images**, KITTI's left and right camera, 0.54 m apart, in the same three pieces of 15 s, with `yolox_s` and `yolox_tiny`: no fault in the 6 runs with the right setup. Turned
  in the setup by 0.05, 0.1 or 0.2 rad, it was found in all 24 runs, right within 0.006 rad. The deviation it reports is too small there: the error was 2 to 4 times as large.
  These two cameras look the same way and see the same people.
- **Cameras that look 45 degrees apart** and overlap by about 9 degrees need more time. On three recordings of 15 s from a car (Argoverse 2, front and front right camera, `yolox_s` and `yolox_tiny`), where 18 to 45
  people passed through both images, there was no fault with the right setup, but a turned camera was found in only 1 of 24 runs. Most people did agree on the right angle, but not clearly more than
  chance. With the three recordings played one after the other, 48 s, it was found in 58 of 60 runs with 0.03 to 0.3 rad, after 9 to 45 s, right within 0.007 rad, and there was still no false one. These runs
  are the same three recordings in different order, so they say less than their number. **So let the robot stand or drive among people for a minute or more** before you take no fault for a right setup.
- In simulation the angle was right within 0.005 rad. In 96 more runs of right cameras whose images overlap by 4 degrees or not at all, there was no fault either.
- **While the robot turns**, a time stamp that is off in one camera looks like an angle: 0.05 s at 1 rad/s are 0.05 rad. But it changes sides when the robot turns the other way.
  So images taken at more than 0.2 rad/s count only if turning left and turning right give the same angle. A robot that only ever turns one way gets no answer until it stands or drives straight.
- It needs people who walk differently. While all walk side by side, somebody and their neighbour look like one person, and nothing is reported.
- A camera turned so far outwards that the images no longer overlap is not found.
- A wrong height gives wrong positions, and so a wrong `camera_yaw`, too. Correct the height first.

**While driving** (simulation again, 24 people in 22 x 22 m, 20 s, two cameras whose images overlap by 27 degrees, 12 runs each):

| The robot, with a right setup | Runs with a fault |
| --- | --- |
| drives, weaves with up to 1 rad/s or spins; also with poses 0.1 s late, or time stamps of one camera 0.02 to 0.1 s late | `camera_yaw` in none of 216 (29 before turning was treated apart); `camera_pitch` and `camera_height` as below |
| nods by 0.02 rad when it brakes and speeds up at 1 m/s² | none of 12 |
| nods by 0.04 rad | none of 12 (`camera_pitch` in 4 without the wait of 2 s) |
| shakes by 0.03 rad | none of 12 |

With 0.05 rad added to the pitch or 0.5 m to the height, the fault came in 118 of 120 runs, whether the robot stood, drove or turned. Turned by 0.05 or
0.2 rad against the other camera, it came in 12 and 15 of 24 runs while the robot stood and drove straight, as few people were in both images, in 20 and 24 of 24 while it weaved with 0.5 and 1 rad/s, and
never while it only spun.

**Far off, nobody gets a position:** with `base_link` above the ground and no `ground_z`, a height typed wrongly, or the camera's body frame
where its optical one belongs, there may be boxes and yet no tracks. `camera_no_position` says so when more than half of the people within 15 m,
judged by the height of their boxes alone, get no position for 2 s (at least 10 boxes). `health.unplaced_people` has the counts and the height of the
camera as the setup has it; the ROS 2 node says in its log and in `/diagnostics` what to check. On the same three pieces of KITTI and three windows of CODa (`yolox_s`):

| The setup | Fault |
| --- | --- |
| right, also with `yolox_tiny` | in none of 12 |
| camera at 0 m, or at 2.1 or 2.5 m, instead of 0.63 to 1.67 m | in all 18, after 2.0 to 2.1 s, or 4.5 s where nobody was near before |
| its body frame instead of the optical one, or upside down | in all 12, just as fast |
| camera at 0.1, 0.3, 1.2 or 1.5 m | in none of 24: there are positions, but wrong ones. See [below](#its-height) |

People who are only far away raise nothing.

### Time stamps of two cameras

An image that is stamped too late is put to where the robot looks a moment later. While the robot stands nothing shows, but at 1 rad/s, 0.05 s put somebody 5 m away 0.25 m to the side.
From how the angle between two cameras changes with the turn rate, `health.camera_time_offset` tells by how much their time stamps are apart for the same moment. The fault
`camera_time_offset` is raised beyond 0.03 s (`--health-max-camera-time-offset-s`) and two standard deviations. In the same simulation, 20 s and 12 runs for each case:

| The robot weaves with up to 0.5 or 1 rad/s | Runs with the fault |
| --- | --- |
| right time stamps, also with a camera turned by 0.05 or 0.2 rad, poses 0.1 s late, or 12 people | in none of 96 |
| 0.05 to 0.15 s apart | in all 168, half of them within 4 to 10 s |
| 0.03 s apart, which is the limit | in 1 of 24 |

- At the end the offset was right within 0.003 s in 90 % of the runs, and 0.010 s off at worst; in the first seconds up to 0.02 s.
- **The robot has to turn at different rates**, best to the left and to the right, and 8 people must be in both images. A robot that stands, drives straight or only spins at one rate tells nothing.
- It cannot tell which of the two is wrong, and not whether both are off by the same.
- With a wrong height or pitch it was never raised with right time stamps (0 of 64 runs), but it found an offset of 0.05 s less often: in none of 8 runs with 0.5 m too high or the pitch 0.05 rad too far one way.
  Correct the height and the pitch first.

**With people on real images** it is less exact. KITTI's car hardly turns where there are many people, so there it says nothing, and raises nothing. To test it, the boxes that YOLOX found in the left and
right images were moved as if both cameras had also turned to and fro, by 0.25 to 1 rad with up to 0.5 to 0.9 rad/s. That is exact for where a box is, but adds no blur, and the turning itself is
known without error. 48 runs of 15 s for each row, half of them with the right camera also turned by 0.05 rad in the setup:

| Time stamps of the right camera | Runs with the fault at any time | Error at the end (root mean square) | At worst |
| --- | --- | --- | --- |
| right | none | 0.006 s | 0.023 s |
| 0.05 s late | 44 | 0.010 s | 0.024 s |
| 0.05 s early | 38 | 0.009 s | 0.027 s |
| 0.1 s late | 40; 7 more never got an answer | 0.019 s | 0.059 s |

- **With cameras that look 45 degrees apart** (Argoverse 2 as above, turned to and fro in the same way), 15 s are too short: the fault came in 7 of 144 runs. In 48 s it came in 96 of 144, and never with right
  time stamps (48 runs). The offset at the end was up to 0.1 s off.
- One of these cars really turned right among people, but with less than 0.3 rad/s and only one way. That is too little: nothing was found and nothing raised.
- So take it as "these stamps are apart", and correct them at their source, not by the number found.
- How the offset is worked out was improved on these three recordings, with other movements than those in the table.
- `scripts/camera/two_cameras.py` repeats both measurements on KITTI's images, `scripts/argoverse2/two_cameras.py` on those of Argoverse 2.

### Its height

A wrong pitch is the same angle for everybody, a wrong height a larger one for those who are near. So people at different distances tell the two apart, whatever
height the setup has. People too far away for a position (`max_range`) count, too. From 8 people on, `health.camera_height` says how high the camera is, how sure that is, and what the setup says. The fault `camera_height` is raised
when they differ by more than 0.2 m (`--health-max-camera-height-error-m`) beyond two standard deviations for 4 s; until then `suspected` is set. The first few people can give a wrong impression that
goes away with more of them.

With a right height in the setup it found, in 6 pieces of KITTI and CODa with `yolox_s` and `yolox_tiny`, 3 pieces with `yolox_l` and the 8 windows with boxes from labels:

- **0.01 to 0.25 m off** at the end of the 10 to 16 s, and up to 0.32 m in between. **Never a fault** in these 23 runs, nor in 46 more with 0.05 rad added to the pitch.
- With `yolox_s` and `yolox_tiny` it came out 0.06 to 0.10 m too high on the small robot, and between 0.15 m too low and 0.22 m too high on KITTI's car.

The same runs with a height that is wrong on purpose:

| Setup too high / too low by | CODa (0.51 to 0.76 m): `camera_height` | any of the three faults | KITTI (1.67 m): `camera_height` | any of the three faults |
| --- | --- | --- | --- | --- |
| 0.2 m | 0 / 3 of 14 | 5 / 7 | 0 / 1 of 9 | 4 / 1 |
| 0.3 m | 4 / 11 of 14 | 7 / 12 | 5 / 2 of 9 | 9 / 2 |
| 0.4 m | 7 / 13 of 14 | 13 / 13 | 6 / 3 of 9 | 9 / 3 |
| 0.5 m | 10 of 14 / 12 of 13 | 13 / 12 | 7 / 7 of 9 | 9 / 7 |

- "Any" also counts `camera_pitch` and `camera_no_position`. In 6 of the 14 runs on CODa `camera_pitch` shows with the right height, too, and rightly: the setup of those windows is off by 0.024 to 0.039 rad, by the labels.
- **An error of 0.3 m can go unnoticed, and sometimes 0.4 or 0.5 m, so measure the height.** That is not better than a ruler, but it finds a wrong number in the setup, a forgotten `ground_z` or a mast that was changed.
- These recordings last 10 to 16 s. In 14 of the 26 runs with 0.4 or 0.5 m and no `camera_height`, the height was suspected when the recording ended, so the fault would probably have come a few seconds later.
- Half of the faults came within 7 s, nine of ten within 12 s. People have to be at different distances and seen whole.
- `camera_pitch` takes the height as right. If both faults show, correct the height first, then see whether `camera_pitch` stays.
- In the table above, the 24 cases with 0.1 to 1.5 m now raise `camera_height` in 19; of the other 5, 3 are 0.16 m off and 2 about 0.5 m.
- `ros2 run robot_perception_ros check_camera` [checks this and the rest of the setup](../ros2/robot_perception_ros#check-a-camera-after-mounting-it) at once.
- **People on a pavement look like a lower camera.** On three cars in Argoverse 2 (1.7 to 1.8 m above the wheels, 14 runs of 16 s with one camera each) people stood up to 0.3 m higher than the wheels, by the labels, and the height
  came out up to 0.5 m too low. With the right setup there was no fault, but in 5 runs the height was suspected for 2 to 3 s, which was a fault before the wait of 4 s was added. Longer drives may still raise it.
- In the same 14 runs a setup that is 0.3 m too high was found in 13, one that is 0.3 m too low in none, and 0.5 m too low in 3: that looks right to people on a pavement.
- It is relative to `person_height`: where people are 5 % smaller, for example, it says 5 % too much. The method and its limits were chosen on these same recordings.

## Driving with Nav2

Nav2 (NavFn and MPPI, at most 0.8 m/s) with the real node and [costmap layer](../ros2/robot_perception_nav2), and a simulated robot
that goes 8 m past one person who does not look out or give way. The camera is 0.5 m above the ground; its boxes have noise, its
pitch is wrong by 0.01 rad and shakes, every 20th box is missing. Distance between the centres, median / worst, and runs under 0.5 m (Jazzy):

| The person | no layer | LiDAR | camera, 90 degrees | camera, 69 degrees |
| --- | --- | --- | --- | --- |
| stands in the way | 0.15 / 0.10 m, 6 of 6 | 1.22 / 1.13 m, 0 of 12 | 1.23 / 0.85 m, 0 of 18 | 1.20 / 0.85 m, 0 of 18 |
| comes towards the robot | 0.12 / 0.02 m, 6 of 6 | 0.91 / 0.78 m, 0 of 12 | 0.84 / 0.04 m, 1 of 18 | 0.81 / 0.68 m, 0 of 18 |
| crosses | 0.93 / 0.34 m, 1 of 6 | 1.41 / 1.00 m, 0 of 12 | 1.05 / 0.25 m, 2 of 18 | 1.13 / 0.42 m, 2 of 18 |

- **Who crosses is the danger.** Somebody on a collision course stays in the same direction, here 50 to 60 degrees to the side,
  outside the image until the last second. The robot did not brake in these 4 runs, or too late. No software can
  repair that: add a camera, as below, or a LiDAR, or drive slowly.
- In 42 more runs with people who come towards the robot, it was under 0.5 m in 5 with the camera (69 degrees) and in 2 with the LiDAR. The robot
  stood still in all of these, and the person walked past it or into it.
- People who leave the image are kept for 3 s. Before that, the robot was still moving in 3 of the 42 runs when the person was
  within 0.6 m, now in none; the number of runs under 0.5 m did not change.

**With more cameras**, 90 degrees each, in new runs. The same people cross in all three columns:

| The person | one, ahead | two, 40 degrees to the left and right | three, ahead and 80 degrees to each side |
| --- | --- | --- | --- |
| crosses | 1.13 / 0.10 m, **4 of 42** | 1.29 / 0.61 m, **0 of 42** | 1.29 / 0.70 m, **0 of 42** |
| stands in the way | | 1.24 / 1.15 m, 0 of 18 | 1.26 / 1.19 m, 0 of 18 |
| comes towards the robot | | 0.84 / 0.11 m, 3 of 18 | 0.95 / 0.03 m, 2 of 18 |

- **Two cameras are enough for people who cross.** They see from 85 degrees on the left to 85 on the right. A third did not make it better here.
- They do not help with people who walk straight at the robot: it stood still in all 5 runs under 0.5 m, and the person walked into it.
- In the simulation the cameras are where the robot thinks to the left and right, and take their images at the same time.

**With the detector on the robot's CPU.** Above, every box comes after 80 ms, and misses are single. The [person detector](#which-detector)
is later, and on KITTI it misses people in several images in a row: of those missed in one image, 67 to 85 % are missed in the next, too (visible people, `yolox_tiny` and `yolox_s`).
The simulation now has that, the detector's time per image, which the cameras share, and boxes with 4 % noise instead of 2. The same people as above:

| The person | cameras | as above | `yolox_s` | `yolox_tiny` |
| --- | --- | --- | --- | --- |
| crosses | one, ahead | 1.13 / 0.10 m, 4 of 42 | 1.28 / 0.20 m, 1 of 42 | 1.22 / 0.64 m, 0 of 42 |
| crosses | two, 40 degrees to the left and right | 1.29 / 0.61 m, 0 of 42 | 1.37 / 0.67 m, 0 of 42 | 1.35 / 0.43 m, 1 of 42 |
| stands in the way | two | 1.24 / 1.15 m, 0 of 18 | 1.32 / 1.18 m, 0 of 18 | 1.27 / 1.17 m, 0 of 18 |
| comes towards the robot | two | 0.84 / 0.11 m, 3 of 18 | 0.80 / 0.02 m, 5 of 18 | 0.77 / 0.15 m, 3 of 18 |

- **The slower detector made no clear difference** at 0.8 m/s: the layer moves everybody on by the age of the tracks. That one camera did better than above is
  chance: when somebody comes into its image decides, about 2.5 m away in all three columns.
- In 9 of the 10 runs under 0.5 m the robot stood still, as above. In the other it drove at full speed: one camera, and the person came from the side.
- Not in the simulation: people hidden by others, who are missed more often, and things taken for people.
- [Steadier speeds](#speed) and no way ahead for people who stand changed little here, as only one person is there. `yolox_s` and two cameras, the same people before and after, 21 runs each:
  stands 1.25 / 0.99 and 1.33 / 1.14 m, comes towards the robot 0.93 / 0.22 m (3 under 0.5 m) and 0.93 / 0.23 m (4), crosses 1.26 / 0.62 and 1.33 / 0.61 m.

**Somebody who walks straight at the robot** is what remains. With `yolox_s` and two cameras, the robot came closer than 0.5 m in 25 of 294 runs (9 %), and stood still in 24 of them.
In 14 of the 18 runs under 0.6 m that were looked at, it had turned from one side to the other while the person came, in the other 108 only in 7: both ways around are equally long, and it starts anew.
Then it stands within the uncertainty of the person's position, where Nav2 finds no way out ("Optimizer fail to compute path"), and the person walks on. This was tried against it, runs under 0.5 m:

| | runs under 0.5 m | |
| --- | --- | --- |
| as it is | **25 of 294** | |
| `prediction_time` 3 s, 4.5 s | 9 of 84, 8 of 42 | |
| the uncertainty of the position as a cost, not as an obstacle | 5 of 42 | stands 0.3 s instead of 1.0 s |
| a cost on one side of the person, 1 to 2.5 m wide | 23 of 126 | passes on the other side in 82 %, but no farther away |
| the same and `prediction_time` 3 s | 13 of 84 | |
| the last three together, `prediction_time` 3 to 4.5 s | 7 of 84 | |
| a new path 3 times a second instead of once | 8 of 42 | |
| MPPI follows the path less strictly, with more samples | 8 of 42 | |
| `inflation_radius` 1.5 m, `cost_scaling_factor` 1.5 | 14 of 126 | median 1.1 to 1.3 m instead of 0.8 to 0.9 m, but not the worst runs |

None is better than what chance does: the same settings gave 1 to 5 in 42 runs. So nothing was changed. **Do not count on the robot to step aside** for somebody who does not look: let it stop and be seen or heard. [`approach_node`](../ros2/robot_perception_ros/README.md#warn-people-who-walk-towards-the-robot) says when.
To try your own settings, `scripts/nav2/drive.py` has `--layer`; compare at least 100 runs.

### Among several people

**Do not let a robot with one camera drive among several people.** 8 m through people who walk along, across and stand in pairs, all within 10 x 14 m (`--people 6`), with `yolox_tiny` and the costmap layer alone.
20 runs each with 3, 6 and 10 people, who do not look at the robot (Jazzy):

| | people it drove towards, closer than 0.5 m: 3 / 6 / 10 people | arrived within 40 s: 3 / 6 / 10 people |
| --- | --- | --- |
| one camera, 90 degrees | 1 / 1 / 7 | 20 / 20 / 16 |
| two, 90 degrees, 40 degrees to the left and right | 0 / 1 / 2 | 20 / 20 / 15 |
| two, 120 degrees, 60 degrees to the left and right (*) | 0 / 1 / 3 | 20 / 20 / 16 |
| three, 90 degrees, ahead and 80 degrees to each side | 0 / 2 / 2 | 20 / 20 / 17 |
| LiDAR | **0 / 0 / 0** | 20 / 19 / 18 |

(*) Without the people whom the detector misses [at the edge of a wide image](#at-the-edge-of-a-wide-image). So is the view of 120 degrees with one camera below.

- **The reason is what no camera looks at.** All 9 people of the first row were outside the image for at least 1.8 of the 2 s before, and 10 of 12 in 40 more runs. None of the 20 in the table was hidden behind somebody else.
- **They come to the robot from the side and from behind, while it drives on.** In 100 runs with one camera somebody got within 0.75 m of the driving robot 29 times. 2 s before, they were behind the robot in 17, beside the image in 10 and in it in 2.
  With two cameras, 90 degrees each, they were behind it in 10 of 14. In 10 of these 43 the robot had turned towards them (by more than 15 degrees in 1 s), in 5 it drove backwards.
- **So keeping the robot out of places it has not looked at would hardly help.** It nearly always drove where it had looked less than 1 s before: at most 3 of the 29 and 2 of the 14 could have been prevented.
- **No setting that was tried makes one camera enough, a second camera halves it.** 80 runs each, half with 6 and half with 10 people:

  | | people it drove towards, closer than 0.5 m | arrived within 40 s |
  | --- | --- | --- |
  | one camera, 90 degrees | 20 | 67 |
  | a view of 120 degrees | 18 | 65 |
  | half the speed (0.4 m/s) | 26 | 57 |
  | without driving backwards | 21 | 65 |
  | two cameras, 90 degrees each | 10 | 66 |

  The same setup gave 8 and 12 in two sets of 40 runs, so the first four rows do not differ clearly. Slower does not mean safer here: the robot is among the people for longer.
- **Where to point the cameras: three with a view of 120 degrees, all around, were best.** Half of the runs with 6 people and half with 10. The best looking ones and those they compete with were run again with other movements. More people are missed [at the edge of the images with 120 degrees](#at-the-edge-of-a-wide-image):

  | | people it drove towards, closer than 0.5 m, in 80 runs | in 80 new runs | arrived within 40 s, all runs |
  | --- | --- | --- | --- |
  | two, 90 degrees, 40 degrees to the left and right | 10 | 12 | 136 of 160 |
  | two, 90 degrees, ahead and back | 12 | | 69 of 80 |
  | two, 120 degrees, 60 degrees to the left and right | 8 | 7 | 143 of 160 |
  | two, 120 degrees, ahead and back | 3 | 7 | 142 of 160 |
  | three, 90 degrees, ahead and 80 degrees to each side | 8 | 5 | 148 of 160 |
  | three, 90 degrees, ahead and 120 degrees to each side | 14 | | 69 of 80 |
  | three, 120 degrees, ahead and 120 degrees to each side | **1** | **3** | 151 of 160 |

  - With cameras all around, the people it still drove towards had all been in the image, and in 3 of the 4 cases it was at 0.3 m/s or less. Of the 10 with two cameras ahead and back, 8 came from outside the images, and the robot was faster in 7.
  - The misses at the edge made no difference that can be seen. Without them the three rows with 120 degrees had 20, 11 and 6 people in all 160 runs instead of 15, 10 and 4: that is chance, not a gain.
  - With two cameras, ahead and back may be better than left and right if they see 120 degrees; the new runs do not show it clearly. **With 90 degrees do not do it:** it was no better, and in 1 of 40 runs with one person who crosses (`--kinds crosses`) the robot drove to within 0.22 m.
    With the other places no robot drove closer than 0.5 m to somebody who crosses, in 40 runs each.
  - Cameras whose images do not overlap [cannot be compared with each other](../ros2/robot_perception_ros#check-a-camera-after-mounting-it). Check the direction and the time stamps of each one yourself.
  - The robot itself was not in the way of any camera.
- **People who make way help only if all do.** 40 runs each with 6 and 10 people (`--yield`), people it drove towards when nobody / half of them / all make way: one camera 8 / 3 / 0, two (90 degrees) 3 / 5 / 0, three 4 / 1 / 1.
  When all do, it arrived among 10 people in only 12 to 14 of 20 runs. How they make way is made up, and some real people do not look. So the advice stays.
- **With two or three cameras it did not happen among 3 people in these runs, but it did among more.** People also come from behind and walk past.
- Among 6 or more people take a LiDAR, or drive only while somebody watches. That goes for cameras all around, too.
- People who do not look also walked closer than 0.5 m to the robot by themselves, 14 to 20 times in the 60 runs of each row. Boxes are computed, not from images; things that hide people are not there.

### On the same cores

**With everything on the same few cores.** Here the detector really runs, on real images for two cameras (640x480, 10 a second each), on the same cores as the tracker and Nav2.
6 runs each with people who cross; "late" is how often Nav2 said that its control loop missed its rate of 20 a second, in about 2 minutes:

| Network, its threads | Cores | tracks old, median / 95 % | late, `max_age` 0.5 (default) | late, `max_age` 0.8 |
| --- | --- | --- | --- | --- |
| `yolox_tiny`, 1 | 1 | 162 / 203 ms | 0 | |
| `yolox_tiny`, 2 | 2 | 93 / 134 ms | 0 | |
| `yolox_s`, 2 | 3 | 234 / 291 ms | 2 | |
| `yolox_s`, 2 | 2 | 256 / 319 ms | 8 | 0 |
| `yolox_s`, 1 | 2 | 309 / 398 ms | 225 | 0 |
| `yolox_s`, 1 | 1 | 349 / 463 ms | 214 | 18 |

- **Not the load is the problem but the age of the tracks.** The costmap layer takes tracks older than `max_age` for a sign that something has stopped, and Nav2 waits. A slow detector
  comes that late when all is well. **[Raise `max_age`](../ros2/robot_perception_nav2#with-a-slow-detector) for `yolox_s` with two cameras**, or take `yolox_tiny`.
- The counts are of one measurement per row, and they vary a lot: the row with 225 gave 34 and 35 when it was repeated. That they go to about 0 with 0.8 s fits the reason above.
- **Since then the tracks come about 60 ms sooner** than in this table: the ROS 2 node no longer lets every image wait for older ones of the other camera
  ([when it does](../ros2/robot_perception_ros#several-cameras)). Measured in turn with the version before, 6 runs each, `yolox_s` on 2 cores: with 2 threads 188, 190 and 184 ms instead of 245, 249 and 252,
  Nav2 late 0, 0 and 0 times instead of 0, 1 and 4; with 1 thread 269 and 247 ms instead of 311 and 313, late 49 and 15 times instead of 34 and 35: there `max_age` still has to be raised.
- A lower priority for the detector (`nice`) did not cure it, and with `yolox_tiny` even one core was enough for everything without it.
- Of the 84 runs, those with `nice` included, one was under 0.5 m (0.46 m; the robot stood). Six runs each are too few to compare distances.
- The cores are those of a 2.1 GHz Xeon. A Raspberry Pi or a Jetson is slower: go by the time per image in the detector's log.

**Three cameras all around**, 120 degrees each, among 6 people, on another machine: a 2.8 GHz Xeon that needed twice as long for an image. 18 runs for each row, in 3 measurements in turn:

| Network, its threads | Cores | Time per image | `max_age` | tracks old, median / 95 % | one camera's results apart, median / longest | late |
| --- | --- | --- | --- | --- | --- | --- |
| `yolox_tiny`, 1 | 1 | 103 to 121 ms | 0.5 | 218 / 369 ms | 388 ms / 1.9 s | 24, 25, 80 |
| `yolox_tiny`, 1 | 1 | 102 to 232 ms | 0.9 | 235 / 396 ms | 407 ms / 1.4 s | 0, 0, 6 |
| `yolox_tiny`, 2 | 2 | 54 to 55 ms | 0.5 | 140 / 229 ms | 200 ms / 1.1 s | 0, 0, 0 |
| `yolox_s`, 2 | 2 | 155 to 196 ms | 0.8 | 285 / 458 ms | 590 ms / 1.0 s | 2, 0, 6 |
| `yolox_s`, 2 | 2 | 158 to 190 ms | 1.3 | 279 / 457 ms | 582 ms / 1.2 s | 0, 0, 0 |
| `yolox_s`, 2 | 3 | 150 to 178 ms | 1.3 | 238 / 399 ms | 473 ms / 1.8 s | 0, 0, 0 |

- **Three cameras work on two cores.** `yolox_tiny` hardly needs another setting there (0.6 s). For one core, and for `yolox_s`, set `max_age` [as the tracker says](../ros2/robot_perception_nav2#with-a-slow-detector): here about 1.0 and 1.2 s. The 6 late loops with 0.9 came
  when something else slowed the machine down to 232 ms per image.
- **Prefer `yolox_tiny` with two cores.** `yolox_s` looks at each camera only about twice a second, and with 1.3 s the robot notices 0.8 s later than with the default when the tracks stop: 0.64 m at 0.8 m/s.
- **The cameras take turns now.** Before, the detector node looked at whatever image came first, and one of two or three cameras could get up to 1.4 times as many looks as another, or more. In the same runs with the version before,
  a camera waited up to 3.1 instead of 1.2 s for `yolox_s` on 2 cores, and Nav2 was late 53, 12 and 40 times instead of 2, 0 and 6 with 0.8 s. With `yolox_tiny` on one core and 0.5 s, turns did not help: 17, 29 and 56 times.
- The robot drove towards 4 people closer than 0.5 m in the 72 runs of the first, second, fourth and fifth row, before the change in 8. That is too few to tell them apart.

`scripts/nav2/drive.py` repeats this (`--yaws 40 -40` for two cameras, `--yaws 0 120 -120 --view 120 --people 6` for three, `--detector yolox_s`, and `--network yolox_s.onnx --images DIR --cpus 2` to run it for real).

## Several cameras

Each batch can say which camera it is from; the ROS 2 node does that when you [name them](../ros2/robot_perception_ros#several-cameras).
All feed the same tracks:

- Somebody who walks from one image into the next, or is in two at once, is one person with one id.
- Who is outside one image but inside another is not remembered but looked for: only people whom no camera can see are `out_of_sight`.
- Each camera has its own `health`, in the frames of its images. One that sends nothing for a second counts as not looking.

The cameras must be calibrated against the same robot frame: if one is 0.05 rad off, a person 6 m away moves by 0.3 m between the
images. If they overlap, the engine [notices](#is-the-camera-where-you-think).

## What it cannot do

- **It sees only where a camera looks.** People who leave the image are kept for 3 s where they probably are, for the Nav2 layer, too. Of others at
  the sides and in the back it knows nothing, so [not among several people with one camera](#among-several-people).
- **No box, no person.** Keep a sensor for obstacles: a camera that finds no people says nothing about walls, glass or a dog.
- When the camera is covered, health becomes `degraded` (`all_tracks_missed`) after 3 images if at least two people were followed, and they are held.
  With nobody in view, the engine cannot tell this from an empty room. The detector node [can](#a-camera-that-cannot-see).

## A camera that cannot see

A lens cap, a dirty lens or a driver that repeats its last image look like an empty room: no boxes. So `detector_node` looks at the images themselves and says in `/diagnostics` when, for 3 s, at least
80 % of them had nothing to see in 45 % of the image or more (`too dark`, `too bright`, `nothing to see`), were `blurred`, or were `always exactly the same`. `check_camera` shows it, too.
Where 70 % of the image or more shows nothing, **1 s is enough**: then `yolox_s` found only 8 % of the people.

On KITTI, CODa and Argoverse 2 (2326 images in 16 pieces, 15 by day and one of 10 s on a lit campus at night) **no image was taken for a bad one**, with room to spare: at most 11 % of an image had nothing in it, and the sharpness was at least 0.53 where the limit is 0.3.
117 of them were spoilt on purpose, with the noise of a camera added; what `yolox_s` still finds is from 52 of the 2326:

| The image | Taken for a bad one | People found, of those in the good image |
| --- | --- | --- |
| black, taped over, a hand on the lens | 100 % | 0 % |
| 80 % / half of it taped over | 100 / 100 % | 17 / 52 % |
| 1/20, 1/10, 1/5 of the light | 100 / 50 / 4 % | 29 / 66 / 86 % |
| 12, 6, 3 times too bright | 75 / 48 / 7 % | 9 / 45 / 92 % |
| blurred by 16, 8, 4, 2 pixels (of 1242) | 100 / 97 / 27 / 0 % | 0 / 20 / 69 / 90 % |
| fog that leaves 5, 15, 30 % of the contrast | 100 / 11 / 0 % | 15 / 72 / 88 % |

- These are computed, not real dirt, drops or dark nights, and there were no indoor images. A plain wall right in front of the camera may well be taken for a cover.
- Less than about 45 % of the image is not noticed here, but [a spot](#a-spot-on-the-lens) is, later.
- By default it only warns, and the robot drives on. It can [stop](#stop-while-a-camera-cannot-see) instead.
- A simulated camera without noise that stands still gives the same image again and again. Set `check_images: false` there.
- It takes about 2 ms for an image. With your own detector, [`image_check_node`](../ros2/robot_perception_ros#the-images-with-your-own-detector) does the same.

### A spot on the lens

While the robot moves, everything in the image changes except what sticks to the lens. So a place that stays the same over 120 images with different views, at most one a second, while it changes on
all sides of it, is reported in `/diagnostics` and by `check_camera`: `always the same in one place (upper right, about 8 % of the width)`. This **takes two minutes of driving** or more, only warns, and never stops the robot.

Spots with a soft edge were put into the images of KITTI, CODa and Argoverse 2 while driving. With 60 images from two or three streets each, 12 runs for each kind:

| 4, 7, 12, 20 % of the width across | Found |
| --- | --- |
| opaque: dark, grey or light | 144 of 144, all in the right place |
| lets 20 % of the light through | 39 of 48 |
| lets half through | 4 of 48 |
| only blurs, like a drop | 0 of 48 |

- Without a spot, 0 of 187 mixtures of 10 s each from two or three different streets had one. **With 10 s of a single street it was 7 of 92**, all from cameras that look ahead: a truck in front and clouds.
  So who drives behind the same vehicle or person for minutes may get a false warning; no recording had that.
- **Down a long, straight way there was none**: a small robot (CODa, sequences 9 and 20) on two campus walks with people, 154 and 170 s, chosen as the straightest. What is taken for a spot changes at most 0.35 times as much as
  its surroundings; over any 120 images the least was 0.65 to 0.7, over 30 images 0.35 to 0.4. That is why it takes 120. Opaque spots put into these images were found in all of 36 runs and those that let 20 % through
  in 11 of 12, after 120 to 122 s and in the right place.
- The robot's own body at the edge of the image is no spot, as it does not change on all sides. For the same reason spots that touch the edge are not found, nor any in front of something that hardly changes, like the sky.
- It takes about 1 ms for one image a second.

### Stop while a camera cannot see

With `camera.launch.py stop_when_blind:=true` (or the parameter of that name), `detector_node` publishes no detections while a camera cannot see, sends no images for 1 s or has not started yet, and until it [has seen well](operations.md#a-cover-with-another-fault) for 0.5 s. Then there are no tracks, and the
[Nav2 layer](../ros2/robot_perception_nav2) stops the robot until the images are good again. **One blind camera stops the detections of all**: with those of the others alone it would look as if nobody were on its side.

Simulated drive at up to 0.8 m/s with the real detector (`yolox_tiny`), tracker and Nav2 on Jazzy, nobody in the way, the lens black for 8 s (`scripts/nav2/drive.py --cover 0 --stop-when-blind`):

| Cameras, one of them covered | `stop_when_blind` | Runs | Stood after | On the way until then | Drove on after the lens was free |
| --- | --- | --- | --- | --- | --- |
| 1 | `true` | 5 | 1.6 to 1.7 s | 1.0 to 1.2 m | 1.2 to 1.3 s |
| 2 | `true` | 5 | 1.7 to 1.9 s | 1.1 to 1.3 m | 1.2 s |
| 1 / 2 | `false` | 3 / 3 | never | | |

**Three cameras all around and a slow detector**, everything on the same few cores of a 2.8 GHz Xeon, before and after the detector node went on taking images while the network runs. For each row 12 runs with a cover, and 18 among 6 people without one (`--yaws 0 120 -120 --view 120`):

| Network, its threads | Cores | Stood after | On the way until then | Stops without a cover, 18 runs | One camera's results apart, median |
| --- | --- | --- | --- | --- | --- |
| `yolox_tiny`, 2 | 2 | 2.0 to 2.3 s, now **1.5 to 2.1 s** | 1.2 to 1.5 m, now 0.9 to 1.5 m | 2, now **0** | 0.27 to 0.38 s, now 0.36 to 0.41 s |
| `yolox_tiny`, 1 | 1 | 2.6 to 3.2 s, now **2.0 to 2.9 s** | 1.7 to 2.4 m, now 1.1 to 2.0 m | 8, now **7** | 0.41 to 0.54 s, now 0.48 to 0.57 s |
| `yolox_s`, 2 | 2 | 2.3 to 4.1 s, now **1.6 to 2.4 s** | 1.7 to 2.8 m, now 1.0 to 1.6 m | 1, now **0** | 0.70 to 0.76 s, now 0.93 to 1.27 s |
| `yolox_s`, 2 | 3 | 2.8 to 3.5 s, now **1.9 to 2.3 s** | 1.6 to 2.6 m, now 1.1 to 1.7 m | 0, now **0** | 0.61 to 0.82 s, now 0.82 to 0.87 s |

- **Use `stop_when_blind` with three cameras on two cores or more.** On one core so many images of 1 MB get lost on the way that nothing comes from a camera for more than a second. The robot then stops for a moment without a fault.
- **It costs looks**: the network gives way to the images, so each camera gets fewer, most of all with `yolox_s` on two cores. Prefer `yolox_tiny` there, and set `max_age` [as the tracker says](../ros2/robot_perception_nav2#with-a-slow-detector). Without `stop_when_blind` the network comes first, as before.
- One run on one core is left out of "stood after": the robot already stood 0.8 s after the cover, for a stop that had begun without it. In the 48 runs with a cover there were 5 such stops before, now 1 (`yolox_s` on two cores).

What to know with any number of cameras:

- **It drives blind first**: more than a metre here, and with half a covered lens, blur or a frozen image, where it waits for 3 s, about 2 m (1.7 to 2.5 m in 10 runs in which it always waited so long). It is no safety function.
- Whoever covers the whole lens for about 0.8 s stops the robot for a moment. In 42 simulated passes in front of real images for each length, 0.6 s never did, and 0.8 s always.
- What is taken for a bad image without being one, like a plain wall right in front of the camera, stops the robot, too, and it stays there until the view changes. So it is off by default.
- With your own detector, its boxes have to go through [`image_check_node`](../ros2/robot_perception_ros#the-images-with-your-own-detector): `tracker.launch.py mode:=camera_only image:=<topic> stop_when_blind:=true`. The robot stood after 1.6 to 1.7 s and 1.0 to 1.2 m then (one and two cameras, 4 runs each, `--own-detector`).
- Half a covered image stops the detections of the people in the other half.
- Nav2 ends its action when it waits too long for the costmap. The robot only drives on by itself if the goal is sent again, as Nav2's behaviour trees usually do and the simulation does every second.
- `require_tracks` of the layer has to be `true`, as it is by default. Everything else that uses the tracks gets none in that time, either.

## Use it

ROS 2, with a detector that publishes `vision_msgs/Detection2DArray`:

```sh
ros2 launch robot_perception_ros tracker.launch.py mode:=camera_only \
  detections:=/yolo/detections camera_info:=/camera/camera_info
```

`base_frame` (`base_link`) must have z up; if it is not on the ground, set `ground_z`. The boxes belong to the rectified image,
or set `rectified: false`. See the [node](../ros2/robot_perception_ros#a-camera-instead-of-a-lidar).

Without ROS, write [`camera_batch`](stream.md) records with the boxes to

```sh
robot-perception stream --mode camera_only --setup setup.json --ground-z 0 \
  --initial-velocity-variance 1 --accel-spectral-density 0.2 --min-birth-distance-m 0.8 \
  --coasting-penalty 2 --appearance-weight 40
```

The setup file has the intrinsics, `camera_to_reference`, and the poses; or each record brings the robot's pose as
`reference_pose` (row-major 4x4, reference to tracking frame). The reference and the tracking frame need z up. Classes are numbers; people are 2.
A detection can have an `appearance`, any list of numbers that is similar for the same person ([compared by their angle](#people-who-cross)); the ROS 2 detector
uses [`colors.py`](../ros2/robot_perception_ros/robot_perception_ros/colors.py). With several cameras, each has its own `sensor_id`, and every record its `camera`:
`{"camera_to_reference": [16 numbers], "intrinsics": {...}}`, as in the setup, which is then not used. Records must come in the order of their time,
or `--reorder-window-ns` says how long to wait for older ones:

```json
{"type":"camera_batch","schema_version":1,"sensor_id":2,"sequence":0,"event_time_ns":0,"arrival_time_ns":0,"frame_id":"camera","detections":[{"detection_id":0,"bbox":[601,214,668,410],"class":2,"score":0.9}]}
```
