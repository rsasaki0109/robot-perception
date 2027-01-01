# Running the tracker on a robot

To put it onto a robot for the first time, follow [Onto your robot, step by step](deploy.md). This page is the reference.

Accuracy on a benchmark is not enough for a tracker that a robot depends on.
The pipeline has to tell when its output should not be trusted, report how
uncertain each track is, and recover by itself when the input breaks. This
page describes what the engine, `robot-perception stream` and the ROS 2 node do
for that. Everything here applies to the 3D LiDAR pipeline
(`CameraAssistedLidarEngine`).

| Concern | What happens |
| --- | --- |
| [Failure detection](#failure-detection) | Every LiDAR frame carries `health`: `ok` / `degraded` / `failed` and the fault codes behind it. Some faults name the remedy: how late the poses are, which position error to configure. `stream --input-timeout-ms` reports silent input. The ROS 2 node publishes `/diagnostics` and skips scans rather than falling behind ([overload](#overload)). |
| [Uncertainty output](#uncertainty-output) | Every track carries its full 6x6 covariance, standard deviations, a horizontal 95 % ellipse and a consistency statistic (NIS). `robot-perception calibrate` fits the covariance to labelled data. |
| [Recovery](#recovery) | An invalid batch is skipped and the stream continues. A numerically broken track is removed. A backward time jump restarts tracking; a single wrong time stamp costs only its scan. Tracks follow a jump of the ego pose and mostly keep their ids through outages of up to 5 s. [Late poses](#late-poses) can be corrected. A lost track can be re-acquired with its id. An implausible velocity is reset. The ROS 2 node restarts a crashed engine. |

## What goes wrong, and what to do

| What goes wrong | Reported as | What the tracker does | What you can do |
| --- | --- | --- | --- |
| The detector or LiDAR stalls | `scan_gap`, `scan_rate_drop`, `high_latency`; without any input `input_timeout` (`stream --input-timeout-ms`) | [Holds the tracks](#outages) for up to 5 s. After a 2 s outage 77 to 93 % of the people on CODa have the same id | Check the driver and the load |
| Detections are missing, false or frozen | `all_tracks_missed`, `tracks_missed`, `unmatched_detections`, `repeated_detections` | Goes on with what it gets | Check the detector |
| The detector often loses people, for example far away | no fault, but [`detection_gaps`](#gaps-in-the-detections): pauses per minute, by class and distance | Bridges most of them | Improve the detector there rather than the tracker |
| One side of the LiDAR is covered | `blind_sector`, with its direction | Goes on with the rest; with [`stop_when_blind`](#stop-while-a-side-is-blind) the robot stops with the Nav2 layer | Clean or uncover the sensor |
| The ego pose jumps (relocalization, loop closure) | `pose_jump` | [Moves the tracks along](#ego-pose-jumps): 97 to 100 % of the people keep their id | Apply `pose_jump_shift` to positions you remember |
| The heading is off for a moment, or the pose freezes | `heading_error`, `pose_frozen` | [Turns the tracks along](#small-heading-errors) with a heading error | Check the localization |
| The ego poses are late or early | `pose_delay`, with the delay | Only reports it, unless you turn the [correction](#correcting-late-poses) on: `--follow-pose-delay` | Put the time stamps right; until then use the correction |
| The position error you configured is too small, which costs ids | `position_std_too_small`, with the [value to use](#too-small-position-errors) per class | Only reports it | Use that value |
| ... or far too large, which mixes people up and exaggerates the covariance | `position_std_too_large`, with a [value that is enough](#too-large-position-errors) per class | Only reports it | Compare that value with measured positions, then lower yours |
| A camera (`camera_only`) looks further up, down or to the side than the setup says | `camera_pitch`, `camera_yaw`, with the [angle](camera-only.md#is-the-camera-where-you-think) | Only reports it | Measure the camera's place again, or use that angle if the ground is flat |
| A camera is covered, dark, blurred or repeats its last image | The status `person_detector: image` of the [detector node](camera-only.md#a-camera-that-cannot-see), not a fault of the engine | Only reports it; with [`stop_when_blind`](camera-only.md#stop-while-a-camera-cannot-see) there are no detections, and the robot stops with the Nav2 layer | Clean the lens, check the light and the driver |
| A camera (`camera_only`) is higher or lower than the setup says | `camera_height`, with the [height](camera-only.md#its-height) | Only reports it | Measure the height again |
| The time stamps of two cameras (`camera_only`) do not belong together | `camera_time_offset`, with the [difference](camera-only.md#time-stamps-of-two-cameras) | Only reports it | Correct the time stamps: the driver of the camera, or clocks that are not synchronised |
| A camera (`camera_only`) is at a height far off in the setup, or its frame is not the optical one | `camera_no_position` | Gives no positions | Correct TF, or [`ground_z`](camera-only.md#is-the-camera-where-you-think) |
| A detection, scan or time stamp is invalid | `detections_rejected`, `batch_rejected`, `time_outlier` | Skips it and goes on | Look at the stream's warnings |
| The clock goes back, or a log is played again | `timeline_reset` | [Starts afresh](#timeline-resets) with new ids | Look for the people you follow again |
| The engine crashes, or is too slow (ROS 2 node) | an error or warning in `/diagnostics` | [Restarts it](#engine-process-supervision-ros-2), or [skips scans](#overload) instead of falling behind | Check the node's log and the load |

The faults were checked by [breaking recordings on purpose](#does-it-notice-real-faults) and by
counting [reports without a fault](#how-often-does-it-report-without-a-fault). They need something to
go by: `blind_sector` needs people who were tracked on that side, and `pose_delay` a robot that turns
or changes its speed near tracked objects.

![Bird's-eye view of a crowd around a robot, tracked twice. The left half of the LiDAR is covered for 2 seconds. Without holding tracks everybody there gets a new id afterwards, with it 19 of 25 people keep theirs.](../assets/blind_side.gif)

The left half of the view is removed from a CrowdBot recording for 2 s; see [One side blind](#one-side-blind).

## Failure detection

### Frame health

Each `lidar_frame` record has a `health` object:

```json
"health": {
  "status": "ok",
  "faults": [],
  "epoch": 0,
  "latency_ns": 0,
  "scan_gap_ns": 100000000,
  "detections": 3,
  "established_tracks": 3,
  "updated_established_tracks": 3,
  "all_missed_streak": 0,
  "hit_rate": 0.93,
  "unmatched_share": 0.02,
  "scan_nis": 0.41,
  "nis_average": 0.44,
  "events": {"rejected_detections": 0, "rejected_batches": 0, "dropped_batches": 0, "time_outliers": 0, "transform_unavailable": 0,
             "failed_tracks": 0, "reacquired_tracks": 0, "speed_clamped_tracks": 0,
             "timeline_resets": 0}
}
```

`status` is the worst status among the faults:

| Fault | Status | Raised when | Typical cause |
| --- | --- | --- | --- |
| `scan_gap` | degraded, or failed above 2 s | The event time since the previous scan exceeds 500 ms | The LiDAR or detector stalled, or scans were dropped |
| `high_latency` | degraded | Arrival time minus event time exceeds 500 ms | The detector is too slow, so the output is stale |
| `all_tracks_missed` | degraded | For 3 scans in a row, none of 2 or more established tracks got a detection | Detector dropout, or an ego-pose jump that moved every detection |
| `tracks_missed` | degraded | Over 5 scans, the tracks seen within the last 0.5 s got a detection less than half of the time (or, with a detector that often misses people, less than 0.7 times as often as usual, but at least 0.4), for 3 scans in a row | Part of the detections missing, noisy positions, an ego-pose jump |
| `unmatched_detections` | degraded | Over 5 scans, more than 15 % of the detections and 2 more belong to no established track, for 7 scans in a row (people who walk into view are new too, but not for long) | False detections, noisy positions, an ego-pose jump |
| `blind_sector` | degraded | In 90 degrees around the LiDAR nothing was detected for 0.5 s, although at least 3 people were tracked there within the last second and detected in 80 % of the scans before; `blind_direction_deg` is the direction (0 ahead along the sensor's x axis, 90 left) | Part of the LiDAR's view is covered, dirty or lost |
| `repeated_detections` | degraded | 3 scans in a row carry exactly the same detections (at least 2) | The detector repeats its last output |
| `scan_rate_drop` | degraded | The last 5 scans came more than 1.5 times slower than usual | Scans dropped now and then |
| `pose_jump` | degraded | The ego pose is more than 0.5 m or 8 degrees from where its motion leads | Localization jump, loop closure; the tracks [follow it](#ego-pose-jumps) |
| `pose_frozen` | degraded | The ego pose is exactly the same for 3 scans although the robot moved at 0.5 m/s or more just before | Localization or odometry stopped updating |
| `heading_error` | degraded | The ego heading was off, and the tracks were turned with it, at least 3 times within the last minute; see [small heading errors](#small-heading-errors) | Localization that is slow or late, poses interpolated between sparse ones, wrong time stamps |
| `pose_delay` | degraded | The ego poses are more than 50 ms later or earlier than the scans, beyond twice the uncertainty of the estimate; `pose_delay_ms` tells how much. See [late poses](#late-poses), also for a correction | Wrong time stamps, clocks that are not synchronised, latency of the localization that is not in its stamps |
| `position_std_too_small` | degraded | For a class, more than 0.2 % of the detections of the last 5 minutes, and at least 5, were refused by the association gate although a track of the class right next to them got nothing; `understated_position_std` names the class and the standard deviation it needs. See [too small position errors](#too-small-position-errors) | The detector's covariance, or `class_position_std`, is smaller than its real errors |
| `position_std_too_large` | degraded | For a class, the detections claim a position error more than 4 times what their spread around an even motion accounts for; `overstated_position_std` names the class and a standard deviation that is enough. See [too large position errors](#too-large-position-errors) | The detector's covariance, or `class_position_std`, is much larger than its real errors |
| `camera_pitch` | degraded | `camera_only`: from at least 8 people, the camera looks more than 0.02 rad further up or down than the setup says, beyond twice the uncertainty, for 2 s; `camera_pitch` tells how much, and is `suspected` during these 2 s. See [camera-only.md](camera-only.md#is-the-camera-where-you-think) | A camera that was bumped into, a wrong height or pitch in the setup, a slope |
| `camera_yaw` | degraded | `camera_only`: two cameras see the same people in directions more than 0.02 rad apart; `camera_yaw` names the other camera and tells how much | One of the two is turned |
| `camera_height` | degraded | `camera_only`: from at least 8 people at different distances, the camera is more than 0.2 m higher or lower than the setup says, beyond twice the uncertainty, for 4 s; `camera_height` has both heights, and `suspected` during these 4 s. See [camera-only.md](camera-only.md#its-height) | A wrong camera height or `ground_z` |
| `camera_time_offset` | degraded | `camera_only`: from at least 8 people whom two cameras see while the robot turns, their time stamps are more than 30 ms apart for the same moment, beyond twice the uncertainty; `camera_time_offset` names the other camera and tells how much. `heading_error` and `position_std_too_small` may follow from it. See [camera-only.md](camera-only.md#time-stamps-of-two-cameras) | A driver that stamps images when they arrive instead of when they are taken, clocks that are not synchronised |
| `camera_no_position` | degraded | `camera_only`: for 2 s, more than half of the people within 15 m, judged by the height of their boxes, got no position; `unplaced_people` has the counts and the height of the camera in the setup. See [camera-only.md](camera-only.md#is-the-camera-where-you-think) | A wrong camera height or `ground_z`, a camera frame that is not the optical one |
| `filter_inconsistent` | degraded | The moving average of the scans' mean NIS exceeds 12 | Motion or detection noise is larger than configured, so the covariance is too small |
| `detections_rejected` | degraded | Single detections were invalid and left out; the rest of the scan was used | Non-finite or impossibly large values, a covariance that is not positive definite |
| `batch_rejected` | degraded | A batch was invalid and skipped | A wrong frame, or every detection invalid |
| `batches_dropped` | degraded | Batches were late, duplicated, or overflowed the reorder buffer | Network jitter, or a reorder window that is too small |
| `time_outlier` | degraded | A scan was dropped because its time stamp jumped and the next one's did not | One wrong time stamp |
| `transform_unavailable` | degraded | A batch had no pose or transform | Missing odometry |
| `track_failure` | degraded | A track's filter failed numerically and was removed | Extreme inputs |
| `timeline_reset` | degraded | Tracking restarted after a backward time jump | See [timeline resets](#timeline-resets) |

Event faults (`detections_rejected` and the rows after it) appear on the next
frame after the event and are cleared after that frame. `events` counts what
happened since the previous frame. The thresholds are fields of
`EngineConfig::health` (`HealthConfig`). In the CLI, set them with
`--health-max-scan-gap-ms`, `--health-max-latency-ms`, `--health-max-nis`,
`--health-min-hit-rate`, `--health-max-unmatched-share`,
`--health-blind-sector-tracks`, `--health-blind-sector-hold-ms`, `--health-blind-sector-start-deg`, `--health-heading-errors`,
`--health-max-pose-delay-ms`, `--health-max-refused-share` and
`--health-max-position-std-ratio`, `--health-max-camera-angle-rad`,
`--health-max-camera-height-error-m` and `--health-max-camera-time-offset-s`.
Faults describe the pipeline; they never change the tracking. (The limits of
`pose_jump` also decide when tracks [follow a jump](#ego-pose-jumps).)

On the GrandTour ETH-2 benchmark (`benchmarks/grandtour_eth2`, 201 scans),
all 201 frames are `ok`.

`tracks_missed` and `unmatched_detections` need about three people in view (15
tracks or detections over 5 scans) and start after 10 scans with tracks. A
detector that often misses people needs a lower `--health-min-hit-rate`; watch
`hit_rate` in normal operation first (its minimum was 0.61 on CODa and 0.54 on
GrandTour). In a noise-free simulation, still people raise
`repeated_detections`, and a robot that stops within one scan raises
`pose_frozen`; `HealthConfig::repeated_scans` and `frozen_pose_scans` turn them
off with 0.

### Does it notice real faults?

`scripts/eval/fault_injection.py` breaks a recording on purpose and measures
whether the health notices and how fast tracking recovers. On the eight CODa
windows (10 Hz), each fault lasting 2 s (pose jumps and the clock jump stay):

| fault | found before / now (of 8) | delay (scans) | tracking (F1) during the fault | people who keep their id |
| --- | --- | --- | --- | --- |
| all scans lost | 8 / 8 | first scan afterwards | -0.90 | 95 % (before: 0 %) |
| half the scans lost | 0 / 8 | 4 | -0.36 | 100 % |
| no detections | 8 / 8 | 2 | -0.90 | 95 % (before: 0 %) |
| half the detections lost | 0 / 8 | 5 | -0.33 | 97 % |
| one side blind | 0 / 8 | 4 | -0.31 | 97 % (before: 59 %) |
| position noise 0.5 m | 0 / 8 | 9 | -0.10 | 26 % |
| 30 false detections per scan | 0 / 8 | 6 | -0.11 | 99 % |
| frozen detections | 0 / 8 | 1 | -0.42 | 14 % |
| frozen ego pose | 0 / 8 | 1 | 0 | 82 % (before: 6 %) |
| ego pose jumps 1 m / 3 m / 10 degrees | 0 / 8 | 0 | 0 (before: -0.02 to -0.03) | 100 / 97 / 99 % (before: 35 / 1 / 27 %) |
| ego pose 3 m off for 2 s, then corrected | - / 8 | 0 | 0 (before: -0.03) | 98 % (before: 8 %) |
| ego pose jitters by 0.1 m / 0.3 m | - / 0 and 8 | 2 | 0 / -0.01 | 100 / 83 % (before: 100 / 87 %) |
| no ego pose | 8 / 8 | first scan afterwards | -0.90 | 95 % (before: 0 %) |
| clock back 1 h | 8 / 8 | 0 | -0.05 | 0 % |
| one stamp 60 s ahead | 8 / 8 | 0 | -0.05, only that scan (before: -0.09) | 100 % (before: 0 %) |
| scans 1 s late | 8 / 8 | 0 | 0 | 100 % |
| one invalid detection per scan | 8 / 8 | 0 | -0.02 (before: -0.87) | 100 % (before: 0 %) |

The "before" values were scored with an earlier version of the script, which
sometimes assigned people to the wrong tracks of a queue. Correcting it moved the
other values by up to 3 points.

"Now" is after adding the checks above; none of the 1285 undisturbed CODa
frames and 201 GrandTour frames raises a fault. The thresholds were chosen on
the same eight windows; with the faults at two other times and lasting 1 s and
1.5 s the results held. `one side blind` was found in 5 of 8 before
`blind_sector` was added (see [below](#blind-directions)).

What to take from it:

- Positions recover within 1-2 scans of the end of every fault. **The ids do
  not always**: after 5 s without data or a clock that goes back for good,
  people have new ids, and after shorter outages some do. A consumer that follows one person has to find them
  again after these faults. An ego-pose jump or a single wrong time stamp no
  longer costs the ids.
- A detector that is blind on one side is only noticed if at least three people
  were there. An empty side cannot be told from a blind one.
- F1 is measured in the robot's frame. After a pose fault the tracks are right
  relative to the robot, but wrong in the map.
- When no scans arrive at all, only `--input-timeout-ms` (below) can tell while
  it lasts.

**With other options.** The same faults with `--reacquire`, `--smooth-lag 5`,
`--fgo-lag 10` and `--adaptive-noise` alone, and with all but `--fgo-lag` together with
`--follow-pose-delay`: every configuration finds the same faults in the same
windows, is `ok` in all undisturbed frames, and is back within a scan or two. People who
keep their id:

| fault | none of them | `--reacquire` | `--smooth-lag 5` | `--fgo-lag 10` | together |
| --- | --- | --- | --- | --- | --- |
| all scans lost (before the [wider association](#outages)) | 88 % | 93 % | 88 % | 94 % | 93 % |
| half the detections lost | 97 % | 97 % | 98 % | 91 % | 98 % |
| position noise 0.5 m | 26 % | 30 % | 26 % | 52 % | 28 % |
| 30 false detections per scan | 99 % | 96 % | 99 % | 98 % | 96 % |
| ego pose jumps 3 m | 97 % | 97 % | 97 % | 96 % | 97 % |
| ego pose jitters by 0.3 m | 83 % | 87 % | 83 % | 90 % | 87 % |

`--adaptive-noise` differs from the first column by at most 3 points. The price
of `--reacquire` is that slightly more people get the id of someone else (10 instead of
9 % after a loss of all scans, 16 instead of 13 % with noise). What happens while late poses
are corrected is described [below](#correcting-late-poses).

**With `--pose-correction`.** The same windows with landmarks: the labelled poles, trees,
benches and so on, 9 to 23 per scan (median of a window), with 0.1 m of noise, 20 % left out
and some false ones added. Faults of the detections hit the landmarks as well. Every
fault is found as without the correction, no undisturbed frame is reported, and tracking is back
within a scan or two. People who keep their id:

| fault | no correction | correction, before | correction, now |
| --- | --- | --- | --- |
| all scans lost (before the [wider association](#outages)) | 88 % | 85 % | 85 % |
| position noise 0.5 m | 26 % | 15 % | 24 % |
| frozen detections | 14 % | 11 % | 12 % |
| frozen ego pose | 82 % | 100 % | 100 % |
| ego pose jumps 1 m / 3 m / 10 degrees | 100 / 97 / 99 % | 97 / 98 / 99 % | 99 / 99 / 100 % |
| ego pose jitters by 0.3 m | 83 % | 96 % | 97 % |

"Before", the landmark map stayed behind when the ego pose jumped, noisy landmarks moved the
pose (0.32 m from scan to scan with 0.5 m of noise, now 0.12 m), and a detector that hung
held the pose back. A jump of 6 degrees, below the limit of `pose_jump`, still turns the
corrected pose for a scan. With `--reacquire`, `--smooth-lag 5` and `--adaptive-noise` on top it
recovers as well.

### How often does it report without a fault?

Measured on CODa recordings that nobody disturbed, away from the windows above
and from the detector's training scans (18 segments of 25 s, sequences 3, 4, 9,
13 and 20, 10 Hz, unlabelled). Reports of the same fault within 1 s count once:

| | minutes | `unmatched_detections`, before / now | `tracks_missed`, before / now | other faults |
| --- | --- | --- | --- | --- |
| 12 segments used to choose the rule | 5 | 8 / 2 | 1 / 0 | 0 |
| 6 segments drawn at random, evaluated once | 2.5 | 9 / 1 | 4 / 5 | 0 |

- `unmatched_detections` used to need 20 % of the detections in 5 scans. With
  few people in view, a group that walks in exceeds that until its tracks are
  established. The price of waiting 7 scans: noisy positions and false
  detections are reported about 0.5 s later, and position noise of 0.3 m, found
  in 6 of 18 cases before, is hardly found any more (1 of 18).
- The `tracks_missed` reports (5, in 4 segments) come with visible problems in
  the recording: in one the ego heading lags about 7 degrees behind when the
  robot starts to turn, and most people get new ids; in the others the detector
  misses about half of the people for a while. Judged from the detections
  and poses, as there are no labels.
- 7.5 minutes are too short for a rate per hour, and scenes with few people
  raise nearly all of the reports. Expect several per hour with a detector like
  this one, and act on faults that last rather than on single frames.
- `heading_error` was added later. It is raised in 5 of the 18 segments, where
  the heading really is off (see [below](#small-heading-errors)), and in none
  of the eight windows above.
- The checks of time stamps and ego pose do not need detections, so they ran on
  the full sequences (108 min, 64,674 scans): one report, a `pose_jump` where a
  turn at 70 degrees/s stops within one scan. These poses were optimised
  offline; live localization may jump more often.

### Checked on another robot (CrowdBot)

The limits above were chosen on CODa. CrowdBot_v2 is another robot (Qolo, two
VLP-16) with another detector in the crowds of a street market: 98 recordings,
216 min, 253,332 scans at 20 Hz, about 27 detections per scan. All of them ran
once with the settings used for CODa; then two rules were changed. There are no manual
labels, so this says nothing about tracking accuracy.

| reports per hour | 98 recordings, CODa's rules | 65 of them, before | the 65, now |
| --- | --- | --- | --- |
| `tracks_missed` | 201 | 198 | 28 |
| `unmatched_detections` | 10 | 10 | 4 |
| `blind_sector`, `pose_jump`, `heading_error` | 2, 1 and 1 in total | 1, 1 and 0 in total | the same |
| frames not `ok` | 2.6 % | 2.4 % | 0.3 % |

- **Why `tracks_missed` was reported so often**, and what changed. The rules
  counted scans, so at 20 Hz a quarter of a second was enough. And this
  detector often misses people: a track usually gets a detection in 65 % of the
  scans (CODa 75 to 96 %), close to the limit of 50 %. Now a LiDAR faster than
  10 Hz needs as much time as one at 10 Hz, and `tracks_missed` compares with
  the usual rate. The first change alone gave 132 instead of 207 per hour, both
  36, on the 33 recordings used to choose them; the other 65 were evaluated
  once.
- With every second scan left out (10 Hz, the 33 recordings) `tracks_missed` is
  reported 21 times per hour (36 before) and `unmatched_detections` 63 times as
  before: with 0.1 s between scans more people get new tracks.
- **The price** at 20 Hz, for the faults injected below: half of the detections
  missing is reported after 0.45 s instead of 0.2 s, false detections after
  0.6 s instead of 0.3 s. A detector that slowly gets worse is noticed at a hit
  rate of 40 % and not 50 %. On CODa nothing changes: same reports, same faults
  found, same delays.
- **Heading errors** are rare here: 18 occasions in 216 min were followed.
  Registering the point clouds shows a real error at all 18 (1.2 to 4.5 degrees
  within 0.3 s). In 60 random pieces of 10 s it is above 1.5 degrees in 0.04 %
  of the pairs of scans.
- **Late poses** made the tracks turn less often than on CODa: with poses
  delayed on purpose by 100 ms `heading_error` was raised in 5 % of the time
  (CODa: 93 %). They are now judged by all tracks together, see
  [late poses](#late-poses).
- **Faults injected** with `scripts/eval/fault_injection.py` into 12 random
  pieces of 15 s, for 2 s: 20 of the 21 kinds are found in all 12, a frozen
  pose in 11.

The published detections are already in the map frame, so the converter
(`scripts/crowdbot/convert_crowdbot.py`) moves them back to the robot with the
published pose.

**Does turning lose people?** In one recording people in front were no longer detected during a
fast turn (see [blind directions](#blind-directions)). Over all 98 recordings (216 min) that is
not the rule. Tracks that had been detected in at least 80 % of the scans before:

| turn rate (degrees/s) | 0-5 | 5-15 | 15-30 | 30-45 | above 45 |
| --- | --- | --- | --- | --- | --- |
| next scan without a detection | 4.8 % | 5.0 % | 5.2 % | 5.6 % | 5.9 % |
| gaps of 0.5 s or more, per minute of a track | 8.4 | 8.8 | 9.4 | 9.2 | 9.4 |
| gaps after which a new id appears at the expected place, per minute of a track | 0.58 | 0.64 | 0.65 | 0.64 | 0.51 |

Compared with 0-5 degrees/s, turning adds about 3 % of these new ids (95 % interval 0 to 6 %), so tracks get no special treatment in turns.
71 % of them appear at below 5 degrees/s, and distance matters far more: beyond 10 m there are 2.2 per
minute, within 5 m 0.2. There are no labels, so a new id at the expected place may also be somebody else.

### Blind directions

`blind_sector` watches 24 overlapping directions of 90 degrees. It stays until
something is detected in the direction again, but for 5 s at most: the people
may simply have left. To test it, all detections in a half or a quarter of the
view were removed for 2 s, in every direction and at 3 times (CODa) or 5 times
(GrandTour). Share of the cases found, by any fault:

| | half, before | half, now | quarter, before | quarter, now |
| --- | --- | --- | --- | --- |
| CODa, 5 windows used for tuning | 73 % | 100 % | 27 % | 87 % |
| CODa, 3 others | 67 % | 97 % | 25 % | 72 % |
| GrandTour | 60 % | 80 % | 35 % | 55 % |

It takes about 0.5 s. The reported direction is within 30 degrees of the middle
of the blind part in 90 % of the frames, and always within 45.

- None of the 1285 CODa and 201 GrandTour frames without a fault is flagged. A
  first version that counted every track flagged 78 of the 201 GrandTour frames:
  that detector finds a person in only about half of the scans, so three
  unlucky ones looked like a blind direction. The 80 % rule comes from there, so
  GrandTour is not an independent test of it.
- Longer recordings without a known fault: 2 reports in 216 minutes of CrowdBot, 1 in 10
  minutes of Argoverse 2 with a real detector, none in 39 minutes with simulated
  detections that leave out hidden objects. Looked at one by one:
  - Both CrowdBot reports were right. People who had been followed until then were no longer
    detected, and 4 of 5 and 8 of 9 of them were detected again more than once, 1 to 4.5 s
    after they were last seen, within 0.8 m of where they were expected or last seen. Three ids
    were kept that would have been lost; there are no labels to confirm them.
  - On Argoverse 2 the car drove past at 5 to 10 m/s, and what stood 23 to 50 m
    to its side was hidden at once, probably by a building. Nothing is wrong with the sensor then,
    but nothing can be seen there either. It lasted 0.7 s, and no id went to something else.
- A group of three that walks behind a
  wall together looks the same as a covered LiDAR; `--health-blind-sector-tracks`
  raises the number of people needed (0 disables). Tracks there are
  [kept longer](#one-side-blind).
- If the caller gives neither ego poses nor `sensor_pose`, a moving LiDAR's
  position is unknown and the directions mean nothing. The ROS 2 node sends the
  pose unless the detections already arrive in the `tracking_frame`.

### Gaps in the detections

Ids change mostly after a pause in the detections of a person, and that happens
[more often further away](evaluation.md#where-the-remaining-error-is-coda-pedestrians).
`health.detection_gaps` counts these pauses, so that it is clear whether the
detector or the tracker is the one to improve. It raises no fault: some
detectors always miss far objects.

```json
"detection_gaps": [
  {"class_label": 2, "from_m": 0.0, "to_m": 5.0, "gaps_per_minute": 3.6, "tracked_minutes": 1.9},
  {"class_label": 2, "from_m": 15.0, "to_m": 20.0, "gaps_per_minute": 29.7, "tracked_minutes": 4.2}
]
```

`gaps_per_minute` are the pauses above 0.25 s for each minute that one object is
tracked, over the last 5 minutes, by the class of its detections and its distance
from the LiDAR (ranges from 0, 5, 10, 15, 20, 30 and 50 m). `tracked_minutes` is the time this is based on,
summed over the objects; a range of a class appears from 1 minute on. The ROS 2 node shows
them in `/diagnostics` as `detection_gaps class 2 15-20 m`.

How to read it, if ids change too often:

- **Many gaps**: look at the detector (its score threshold, training data for
  that distance, the density of the LiDAR), or at what hides people. About one
  in ten gaps on CODa ends with another id. The four crowded CODa windows have
  3 to 6 gaps per minute within 5 m and 28 to 33 at 15 to 20 m, an empty one at
  most 8 at any distance.
- **Few gaps**: look at the tracker's settings and the ego poses.

It needs no labels: the tracks themselves tell when an object was missed.
Against gaps counted with the human labels, on the eight CODa windows of about
15 s, the correlation over the windows and distances is 0.89, the median ratio
1.0, and half of the values are within -14 and +24 %. When only one part is made
worse there, the number follows the detector and not the tracker:

| | reported | counted with labels | id changes |
| --- | --- | --- | --- |
| as it is | 19.6 | 17.6 | 15.4 |
| detections missing for 0.4 s in 5 % of the places | 24.9 | 22.9 | 15.9 |
| ... in 10 % | 28.9 | 27.4 | 15.6 |
| association distance 0.5 m instead of 1 m | 18.2 | 17.6 | 22.8 |
| ... 0.3 m | 17.8 | 17.6 | 46.3 |
| too stiff motion model | 19.1 | 17.6 | 20.3 |
| lost tracks deleted after 0.5 s | 12.2 | 17.6 | 19.0 |

(All per minute of one tracked person; the id changes include momentary ones,
such as two people whose detections are swapped for a scan.)

- The last row shows the limit: a gap counts only when the same track gets a
  detection again, within 5 s. Where tracks are deleted or change their id
  before, the number is too low.
- People hidden behind others count as well; the detector is not to blame then.
- An object whose detections change between two classes, such as car and truck,
  counts for each while it has that class.
- Scans that never came, a blind side and a detector that finds nobody at all do
  not count: they have [faults of their own](#frame-health).

The classes are kept apart because they can differ a lot. On the 40 Argoverse
recordings with a real detector, with detections of one class missing for 0.4 s
in 10 % of the places, only the numbers of that class rise (gaps per minute):

| class, distance | as it is | fewer cars | fewer people |
| --- | --- | --- | --- |
| car, 20 to 30 m | 6.7 | 18.8 | 6.7 |
| car, 30 to 50 m | 17.4 | 27.3 | 17.4 |
| pedestrian, 20 to 30 m | 14.1 | 14.1 | 21.8 |
| pedestrian, 30 to 50 m | 19.4 | 19.4 | 27.9 |

### Silent input

When the detector process dies, no scan reaches the engine, so the engine
produces no frame that could carry a fault. With `stream --input-timeout-ms N`,
the stream writes a `health` record whenever no input line has arrived for N
ms of wall-clock time, and repeats it every N ms until input resumes:

```json
{"type":"health","status":"failed","faults":["input_timeout"],
 "since_last_input_ns":1000412000,"last_event_ns":1727776472000417024,"epoch":0}
```

The ROS 2 node runs the same check with the ROS clock (`input_timeout`,
default 1 s).

### Diagnostic events

The engine logs every skipped or dropped batch, timeline reset and track
failure with a code and a message. `stream` prints the warnings to stderr.
With `--emit-diagnostics`, it also writes them as records:

```json
{"type":"diagnostic","arrival_ns":500000000,"event_ns":500000000,"sensor_id":1,
 "code":"core_rejected","level":"warn","message":"tracker rejected lidar batch: ..."}
```

A long-running caller of the Rust API drains them with
`CameraAssistedLidarEngine::take_diagnostics`, so the bounded log keeps
recording.

### ROS 2 `/diagnostics`

The node publishes one `diagnostic_msgs/DiagnosticStatus` at 1 Hz, named
`robot_perception_node: tracking`. Its level is the worst of these sources:

- The worst frame health since the last message: `ok` → OK, `degraded` → WARN,
  `failed` → ERROR. All fault codes since then appear in the message, so a
  fault of a single frame (`pose_jump`, `time_outlier`) is reported too; the
  values have the latest latency, scan gap, NIS and [detection gaps](#gaps-in-the-detections)
  and the summed event counts.
- "engine process not running" and, once, "engine exited with code X" → ERROR.
- "tracks not published: ..." → ERROR: something unexpected went wrong in the node with a frame, and the log has the details. It leaves out that frame and goes on, with the same ids. If nothing can be published
  for more than 3 s, the node ends, and the launch file starts it again: in 5 simulated runs, tracks came back 4.8 to 5.2 s after the last ones. Until then the robot stands with the Nav2 layer.
- "no detections for X s" → ERROR, after `input_timeout`.
- "no transform to odom: N scans dropped" → ERROR: TF did not know the frame or
  the time of the detections within `tf_timeout`. The time runs from when the node got
  to the detections and only while it runs: after a pause (a busy computer) the transforms
  are there but not read yet. It used to run from their time stamp, and each of 6 pauses
  of 0.2 or 0.4 s cost a scan that could be used.
- "N invalid detections left out" → WARN: they had a NaN or an infinity, or a box in the image without a width or height.
- "N detections left out: more than 500 at once (max_detections)" → WARN: a detector reports far too much; the ones with the highest score were used.
- "N arrays of detections could not be used, see the log" → ERROR: the message itself is broken, or its time stamp is negative.
- "overloaded: N scans skipped" and "tracks published X s late" (more than
  0.5 s after the detections reached the node) → WARN. The value
  `processing_delay_ms` is the longest delay since the last message.
- "tracks get X s old before the next ones come: max_age has to be Y s" → WARN: who uses the tracks, like the Nav2 layer,
  drops them after `max_age` (the node's parameter should say the same, 0.5 s) and would do so again and again though nothing is broken.
  X is from the last 30 s without the oldest 1 %; Y, also the value `max_age_needed_s`, has a fifth and 0.05 s to spare.
  Gaps of 3 s and more do not count: those are outages.
- "tracks X s old when published" → WARN: more than `max_age` after the time stamp of the
  detections, though the node needed less. The value `track_age_ms`, the largest since the
  last message, adds what came before the node: the detector and the network. It compares
  the time stamps with this computer's clock; a negative value means that they are ahead of it.
  Tracks can be old in the program that receives them all the same, see
  [Using the tracks in your program](../ros2/robot_perception_ros/README.md#using-the-tracks-in-your-program).
- "no detection has a class of class_map" → WARN: every detection so far was left
  out. Otherwise `ignored_classes` just lists the classes left out.
- STALE before the first frame.

### Overload

A tracker that is slower than its detector falls further behind with every
scan, and its output looks fine: only old. The ROS 2 node therefore has at
most `max_backlog` (2) scans in the engine; while these are not published, only
the newest detections wait and older ones are skipped, which the diagnostics
report. That includes detections that arrive while the node itself stands still:
of up to 50 it uses the newest three and counts the others. Before, a queue of 3
in the middleware dropped them unseen: with six pauses of 0.4 s at 20 Hz, 32 of
240 scans were missing and 2 of them reported, now all of them; with pauses of
1.5 s 1 of 138, now 334 of 336 in three runs. More than 50 in one pause (2.5 s at 20 Hz) are
lost without being counted. `tracks/markers` are built
only while someone subscribes, and once per second while the node is behind.

Delay from publishing the detections to receiving the tracks, 10 Hz, simulated
people at 0.1 per m² with 10 % misses, 8 s per run, on 4 cores of a 2.1 GHz
Xeon (median / maximum in ms, scans that came out):

| People | Node before | Node now | `stream` alone, per scan |
| --- | --- | --- | --- |
| 50 | 29 / 53, all | 16 / 37, all | 2 |
| 100 | 42 / 70, all | 30 / 54, all | |
| 200 | 204 / 342, all | 66 / 94, all | 16 |
| 200, `smooth_lag` 5 | 1598 / 2118, 95 % | 101 / 167, all | |
| 400 | 5903 / 6050, 43 % | 247 / 329, 98 % | |
| 800 | no scan after the first 2 s | 542 / 643, 49 % | |

"Before", the delay kept growing for as long as the run lasted, and
`/diagnostics` said "ok". The engine needs 94 ms for 500 people; the limit is
the Python node. `robot-perception stream` itself skips nothing: a program that
pipes detections into it has to watch its own delay (`latency_ns` compares only
the two time stamps of the input).

The engine became faster since, with the same output to the byte: what is the
same for every pair of a track and a detection is calculated once. Time per scan
of `stream` on the same kind of computer (median in ms, simulated people as
above on a moving robot, one core):

| People | before | now |
| --- | --- | --- |
| 50 | 0.9 | 0.5 |
| 100 | 2.9 | 1.3 |
| 200 | 10.3 | 3.5 |
| 500 | 59 | 17 |

The node was made lighter again later, by using the message objects of the last
scan again, writing out the matrix products and waking up only while detections
wait. CPU time of the node's process in % of one core, with crowded CrowdBot
recordings (about 30 detections and 43 published tracks per scan, 20 scans/s,
old and new at the same time, two pieces of 50 to 60 s):

| | before | now |
| --- | --- | --- |
| with a subscriber to the markers | 35 and 40 | 22 and 25 |
| without | 23 and 25 | 16 and 18 |
| no detections arriving | 3.9 | 0.5 |
| 80 scans/s, markers: CPU / scans with tracks | 96 / 90.5 % | 80 / 97.4 % |

The tracks and markers are the same up to rounding (1e-13). What is left is
mostly ROS's own conversion of messages and reading the engine's JSON. The table
above and the [long runs](#long-runs) were measured before this change.

Later still, the node stopped turning every detection into message objects and
reads the values it needs straight from the serialized array (`detections.py`;
an array laid out otherwise is read the old way). With the faster engine on both
sides, two runs of 7 s each, delay as in the first table (median / maximum in ms,
scans that came out) and CPU time of the node's process:

| People, scans/s | before | now |
| --- | --- | --- |
| 30, 20 Hz | 6 / 20, all, 11 % | 5 / 19, all, 8 % |
| 200, 10 Hz | 28 / 43, all, 24 % | 19 / 42, all, 15 % |
| 400, 10 Hz | 59 / 82, all, 46 % | 43 / 59, all, 29 % |
| 800, 10 Hz | 286 / 370, 90 %, 100 % | 158 / 209, all, 56 % |

(30 people: one run.)

Finally, the node lets `rclpy` serialize the message and the markers of one
track only, and writes the values of the others into copies of the result
(`templates.py`; if that does not work out, `rclpy` serializes all of them). With
200 people the tracks take 0.75 ms per scan instead of 3.3 ms, and the markers
1.0 ms instead of 9.7 ms. CPU time of the node's process, two runs of 7 s each:

| People, scans/s | before | now | before, with a subscriber to the markers | now |
| --- | --- | --- | --- | --- |
| 30, 20 Hz | 9 % | 7 % | 13 % | 8 % |
| 200, 10 Hz | 16 % | 12 % | 26 % | 14 % |
| 400, 10 Hz | 29 % | 22 % | 49 % | 25 % |
| 800, 10 Hz | 63 % | 48 % | | |

## Uncertainty output

Each track in a `lidar_frame` carries:

| Field | Content |
| --- | --- |
| `covariance` | Row-major 6x6 covariance of `[x, y, z, vx, vy, vz]` (m², m²/s², with the position-velocity cross terms) |
| `uncertainty.position_std`, `uncertainty.velocity_std` | Per-axis standard deviations (m, m/s) |
| `uncertainty.position_ellipse_95` | Horizontal ellipse that holds the object with 95 % probability: `semi_major_m`, `semi_minor_m` and `yaw_rad` (major axis from the x axis) |
| `nis_average` | Moving average (weight 0.2) of the track's normalized innovation squared |
| `id_change_probability` | Probability that the track moved to another person within the last second (see below) |
| `prediction_only`, `age_since_spatial_update_ns` | Whether the estimate is a prediction, and how old its last LiDAR evidence is |

The covariance keeps growing while a track coasts, so the ellipse of an
occluded person widens with time. Smoothed frames (`--smooth-lag`) and refined
frames (`--fgo-lag`) recompute `uncertainty` from their own covariance. The
ROS 2 node publishes the position and velocity blocks in
`ObjectWithCovariance` (`pose.covariance`, `twist.covariance`; ROS has no
field for the cross terms) and draws the 95 % ellipse in `tracks/markers`
(namespace `covariance`).

### Is the ID still the same person?

In a crowd a track sometimes continues on a neighbour's detections and keeps
its id. The tracker cannot prevent every such swap, but it can say when one is
likely. `id_change_probability` on each track is the probability that it moved
to another person **within the last second**. It is computed from three things
at each update: the distance between prediction and detection, the time the
track had been without detections, and how much worse the best alternative
assignment would have been. It does not change the tracking.

Checked with `scripts/eval/id_change_calibration.py` on the CODa windows
(person of the track now against 1 s earlier, by the labels):

| probability | dev (crowded, used for the fit): changed / share of updates / of changes | held-out (sparse): changed / share of updates / of changes |
| --- | --- | --- |
| below 0.05 | 2 % / 35 % / 9 % | 0 % / 66 % / 4 % |
| 0.05-0.1 | 5 % / 50 % / 37 % | 3 % / 29 % / 50 % |
| 0.1-0.2 | 21 % / 12 % / 40 % | 18 % / 5 % / 47 % |
| above 0.2 | 34 % / 3 % / 14 % | too few |

A warning threshold of 0.1 (the ROS 2 node then shows the id with a `?`)
catches about half of the changes. About one warning in four or five is a real
change, so use it to double-check an id (re-identify the person, slow down, stop
relying on per-person history), not as proof. For a person being followed over
a longer time, keep the highest value seen; multiplying the values up over
several seconds overstates the risk.

The model was fitted for pedestrians at 10 Hz, associated by distance within
1 m (the ROS 2 node settings). In sparse scenes it is too high (5 % predicted, 2 % changed).
With other rates or settings the value still ranks tracks, but check it with
labels before reading it as a probability. Vehicles are described [below](#vehicles).
Smoothed frames carry the value of the original frame; refined frames
(`--fgo-lag`) carry none.

**After an outage or a blind side.** Tracks that were not seen for seconds
[keep their id](#outages) more often now, and sometimes continue on somebody else. The
probability says so. For the first update afterwards, on the eight CODa windows with
ten start times each (the person now against the one before the blind time):

| not seen | predicted / changed | above 0.1: share of updates | of changes | of them really changed |
| --- | --- | --- | --- | --- |
| everything, 1 s | 8 % / 9 % | 19 % | 54 % | 24 % |
| everything, 2 s | 18 % / 17 % | 49 % | 81 % | 28 % |
| everything, 4 s | 35 % / 32 % | 80 % | 91 % | 37 % |
| half of the view, 1 s | 7 % / 9 % | 18 % | 43 % | 21 % |
| half of the view, 2 s | 18 % / 18 % | 48 % | 74 % | 27 % |
| half of the view, 4 s | 36 % / 32 % | 81 % | 90 % | 36 % |
| a quarter, 1 s | 8 % / 11 % | 22 % | 45 % | 22 % |
| a quarter, 2 s | 19 % / 22 % | 51 % | 76 % | 32 % |
| a quarter, 4 s | 36 % / 38 % | 79 % | 90 % | 43 % |

- After 4 s high values are too high (above 0.5: 76 % predicted, 54 % changed) and low
  ones too low (below 0.1: 7 % predicted, 15 % changed). Counting the
  distance less after a long time was tried and left out: for people the difference was
  within chance or worse, and after 4 s it marked 99 % of the updates.
- A single value is a mean over scenes: the crowded windows change more often than
  predicted, the sparse ones less (2 s, 9 % predicted, none changed in the sparsest).
- After one second without doubt the value falls back. To act on it, look at it in the first
  scan in which the track is updated again, or keep the highest one.

#### Vehicles

A car that is 0.9 m from its prediction after 2 s is usually still the same
car. For classes with an association distance of their own
(`--class-max-association-distance-m`; the ROS 2 node sets 2 m for vehicles and 1.5 m for
bicycles) distances therefore count relative to it, and the odds are divided by its square.
People keep exactly the same values. Checked on Argoverse 2, with a real detector (40 recordings) and
with simulated detections (the 110 others). Predicted / changed, and the share
of updates above 0.1:

| vehicles | before | now |
| --- | --- | --- |
| real detector, undisturbed | 7.6 / 0.2 %, 11 % | 1.4 / 0.2 %, 0.3 % |
| after an outage of 1 s | 20 / 0.2 %, 46 % | 1.6 / 0.2 %, 1 % |
| 2 s | 44 / 2.3 %, 80 % | 5.5 / 1.7 %, 16 % |
| 4 s | 62 / 13 %, 91 % | 15 / 11 %, 42 % |
| simulated, undisturbed | 13 / 0.1 %, 53 % | 2.1 / 0.1 %, 1.2 % |
| 1 s | 40 / 1.5 %, 79 % | 3.2 / 0.7 %, 5 % |
| 2 s | 66 / 9 %, 94 % | 11 / 6 %, 40 % |
| 4 s | 81 / 34 %, 98 % | 25 / 34 %, 71 % |

- "Now" includes the [longer reach along the course](#outages) after an outage, in
  which distances count as shorter accordingly.
- It is no longer absurd, but coarser than for people: still too high while nothing is wrong, too low after 4 s
  in the simulated data.
- Fewer warnings also catch fewer changes: after 2 s 62 % (real) and 47 % (simulated) instead of nearly all, undisturbed 6 % (real) and
  31 % (simulated) of the few there are.
- The square was chosen with both sets in view (the best exponent was 3.3 on the 40 and
  about 2 on the 110).
- Bicycles are too few to judge after an outage. Undisturbed the simulated ones fit (3.9 / 3.8 %, before
  10 / 3.8 %), the real ones are too low (4.8 / 10 %, before 13 / 10 %).

### Is the covariance right?

A covariance is only useful if it matches the actual errors. The normalized
innovation squared (NIS) checks this online, without ground truth. For each
associated detection, NIS is the squared Mahalanobis distance of the
detection from the track's prediction, under the predicted covariance plus
the detection's covariance. For a consistent filter its mean equals the
measurement dimension, 3:

- **Well above 3**: the errors are larger than the filter assumes. The
  reported covariance is overconfident. Raise the detection covariance or
  `--accel-spectral-density`. Health raises `filter_inconsistent` above 12.
- **Well below 3**: the reported covariance is conservative. This is safe
  for a planner but makes the Mahalanobis gate loose.

On GrandTour ETH-2 with the ROS 2 node's settings, `nis_average` is about
0.26: the detections scatter around the tracks' predictions much less than
the 0.2 m standard deviation they are given. A smaller detection covariance
would tighten every reported covariance. The labels there are the detector's
own boxes, so they cannot confirm the detector's true error; check that
against independent positions before you change the covariance.

### Learning the detection covariance (opt-in)

`--adaptive-noise` (ROS 2: `adaptive_noise`) inflates the detection
covariance when the NIS shows it is too small. Each sensor gets two scales,
one for the horizontal axes and one for height, and every detection
covariance `R` of that sensor is used as `D R D` with
`D = diag(sqrt(h), sqrt(h), sqrt(v))`. After each scan the scales move in
the log domain by the scan's mean normalized innovation squared per axis,
over the updates of tracks with at least 3 detections:

```text
ln h <- ln h + gain * (mean(min(nu_x^2 / S_xx, 9) + min(nu_y^2 / S_yy, 9)) / 2 - 1)
ln v <- ln v + gain * (mean(min(nu_z^2 / S_zz, 9)) - 1)
```

with innovation `nu` and its predicted covariance `S`. One step per scan
keeps the rate independent of how many people are in view (a CODa scan
holds about 50), and the clip at 9 keeps a wrong association from inflating
the scale. Height has its own scale because a box centre barely moves
vertically.

| Setting | Default | Meaning |
| --- | --- | --- |
| `--adaptive-noise-gain` | 0.05 | Step per scan; about 1 / gain scans to converge |
| `--adaptive-noise-min-scale` | 1 | Smallest scale: 1 only inflates |
| largest scale | 100 | |

The gate and the association cost use the wider of the declared and the
scaled covariance, so adaptation never narrows the gate. The scales
survive a timeline reset and are reported per frame in
`health.noise_scale` (`[horizontal, vertical]`) and on `/diagnostics`.

#### Why it only inflates

A NIS above 3 reliably means the covariance is too small. A NIS below 3
does not mean it is too large. The innovation compares a detection with a
prediction made from the detections just before it, so error they share
(correlated over a few scans, or an offset that stays with a person) hardly
shows up in it, yet it is part of the error against the true position.
Measured against CODa's human labels (development window 13:9700, 161
scans, [frame timing corrected](datasets.md#coda-robot), the pedestrian
CenterPoint at score >= 0.4, ROS 2 node settings), letting the scales shrink (`--adaptive-noise-min-scale 0.01`) matches the innovations
and makes the covariance overconfident:

| Run | Median NEES (ideal 1.39) | Labels in 95 % ellipse | Position std | RMSE | HOTA | ID switches | Velocity error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fixed covariance (0.2 m) | 0.49 | 0.95 | 0.12 m | 0.16 m | 0.570 | 208 | 0.22 m/s |
| `--adaptive-noise` (inflate only) | 0.49 | 0.95 | 0.12 m | 0.16 m | 0.570 | 208 | 0.22 m/s |
| `--adaptive-noise-min-scale 0.01` | 1.84 | 0.79 | 0.06 m | 0.16 m | 0.554 | 237 | 0.24 m/s |

The RMSE hardly moves while the reported standard deviation halves, and
association and velocity get worse. On
GrandTour ETH-2 two-sided adaptation likewise takes the scales to 0.02
(horizontal) and 0.01 (vertical). Use `min_scale` below 1 only when the
detection errors are known to be independent from scan to scan, as in
simulation, where the position NEES (ideal 3) becomes consistent from
either side:

| True / declared std | Fixed NEES | Adaptive NEES (two-sided) |
| --- | --- | --- |
| 0.1 / 0.3 m | 0.84 | 3.0 |
| 0.3 / 0.1 m | 23.1 | 2.9 |

#### What it catches, and what it does not

With CODa's detection covariance cut to (0.05 m)^2 the fixed filter is
overconfident and tracks worse. Inflation recovers part of it:

| Declared std 0.05 m | Labels in 95 % ellipse | HOTA | IDF1 | ID switches |
| --- | --- | --- | --- | --- |
| Fixed | 0.63 | 0.540 | 0.599 | 329 |
| `--adaptive-noise` | 0.66 | 0.544 | 0.603 | 310 |

It recovers only part of it because the NIS reaches only about 2 there: the
motion noise (`--accel-spectral-density 0.5`) dominates the innovation, and
error shared by neighbouring scans is nearly invisible to it. The NIS
checks the innovations, not the absolute error; for that, calibrate against
labels ([below](#calibrating-against-labelled-data)). On GrandTour ETH-2 and
on CODa with the declared 0.2 m the NIS stays below 3, the scales stay at 1
and the output is unchanged.

### Calibrating against labelled data

`robot-perception calibrate` fits the reported covariance to labelled scans of
your robot, detector and scenes:

```sh
robot-perception calibrate --setup setup.json --inputs inputs.jsonl --truth truth.jsonl \
    --out calibration.json <the tracker flags you run with>
robot-perception replay ... --noise-calibration calibration.json   # or stream; ROS 2: noise_calibration
```

`truth.jsonl` holds `truth3d` records (labelled object positions in the
tracking frame) for the scans of `inputs.jsonl`. It does three things:

1. **Splits the detection error.** Each scan's detections are matched to the
   labels (Hungarian, within `--match-distance-m`, default 1 m). For the
   same object `L` scans apart (`--persistence-lag`, default 5 = 0.5 s at
   10 Hz) the autocovariance of the detection-minus-label error is the
   **persistent** part: an offset that stays with the object, which the
   filter cannot average away. The rest is the **independent** part. Error
   correlated over fewer scans counts as independent, so the filter does
   not mistake it for motion.
2. **Widens the detection covariance if it was declared too small.**
   `detection_noise_scale` (horizontal, vertical) multiplies the declared
   covariance, as in `--adaptive-noise`: the independent variance over the
   declared one, but at least 1. The gate never narrows below the declared
   covariance.
3. **Scales the reported covariance.** `position_covariance_scale`
   (horizontal, vertical) is the scale on every track's position covariance
   that puts 95 % of the labels inside the track's 95 % region (horizontal
   ellipse, vertical interval). It is fitted to the tracks' own errors,
   which are heavy-tailed (wrong associations, turns), and applied at
   output, after smoothing and refinement. It never changes the tracking.

It prints the error split with its correlation over lags of 1 to 20 scans,
the consistency with the declared and the calibrated covariance, and a
held-out check: fitted on the first half of the labelled scans, scored on
the second. The scales are relative to the declared covariance (stored as
`declared_std`) and to the tracker flags: recalibrate when either changes.
`--adaptive-noise` can run on top. To calibrate on several recordings, put
them in one file with sequence numbers and times that keep increasing; the
tracker refuses batches that go back, and `calibrate` warns when batches
were left out. A calibration file with `position_floor_std` is from an older
version: run `calibrate` again.

On CODa (development window 13:9700, 161 scans, about 50 pedestrians per
scan, corrected frame timing, ROS 2 node settings):

```text
               declared std  error std  independent  persistent   bias  correlation at lag 1 2 5 10 20
  horizontal        0.200      0.096        0.092       0.030  0.010  0.42 0.23 0.10 0.06 0.03
  vertical          0.200      0.071        0.048       0.053  0.001  0.77 0.65 0.55 0.46 0.31
detection_noise_scale [1.000, 1.000], position_covariance_scale [0.783, 0.275]
```

The horizontal error decorrelates within about 0.5 s; the height error
persists (a box centre that sits at a fixed height on each person).

| On CODa 13:9700 | Median NEES (ideal 1.39) | Labels in 95 % ellipse | Median std | HOTA | IDF1 | ID switches | Velocity error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Declared 0.2 m | 0.49 | 0.97 | 0.12 m | 0.570 | 0.645 | 208 | 0.22 m/s |
| Declared 0.2 m, calibrated (in sample) | 0.63 | 0.95 | 0.11 m | 0.570 | 0.645 | 208 | 0.22 m/s |
| Declared 0.05 m | 3.97 | 0.63 | 0.04 m | 0.540 | 0.599 | 329 | 0.27 m/s |
| Declared 0.05 m, calibrated (in sample) | 0.69 | 0.95 | 0.10 m | 0.564 | 0.633 | 238 | 0.23 m/s |

A detector that declares too little gets most of the lost tracking quality
back. Within one short window the calibration is less reliable: fitted on the
first half and scored on the second, the ellipse holds 0.91 of the labels.

Across windows it transfers. Calibrated on the five development windows
together (38,000 matched tracks; scales 0.923 horizontal, 0.265 vertical) and
applied to the three held-out ones, which are less crowded:

| Mean per window | Labels in 95 % ellipse | Horizontal std | Labels in 95 % height interval | Vertical std |
| --- | --- | --- | --- | --- |
| Held-out, declared 0.2 m | 0.99 | 0.12 m | 1.00 | 0.12 m |
| Held-out, calibrated on development | 0.99 | 0.12 m | 0.97 | 0.06 m |
| Development, declared 0.2 m | 0.96 | 0.12 m | 1.00 | 0.12 m |
| Development, calibrated (in sample) | 0.96 | 0.12 m | 0.95 | 0.06 m |

The declared 0.2 m was already about right horizontally and twice too wide in
height. Calibrate on labelled data that covers the scenes you will run in,
and read the held-out line before you trust it.

**Why the filter does not get the smaller covariance.** With the fitted
detection covariance in the filter as well (horizontal scale 0.256), the
development windows went from 699 to 744 ID switches, HOTA from 0.655 to
0.647 and the velocity error from 0.20 to 0.21 m/s; the held-out windows had
11 switches either way, and the velocity error rose from 0.13 to 0.14 m/s.
The filter then follows each detection more closely, and in a crowd some
detections belong to the neighbour.

Check the labels first: an error that looks like detector noise may be a
timing error. Without the timing corrections window 13:9700 gave a horizontal
error of 0.137 m, because the robot turns in its second half and the CODa
boxes are not in the ego-compensated frame. The signs were an error that is
tangential, grows with range and follows the yaw rate. A detector or pose
timestamp that is off does the same on a robot (at 30 deg/s, 50 ms is
0.4 m at 15 m); fix the time, not the covariance.

With the labels deskewed, the error depends little on range or on the number
of people nearby, but clearly on the detection score (about 0.2 m at 0.45,
0.06 m at 0.95). A covariance that follows the score was not worth adding:
fitted on the first half and scored on the second, it held 0.92 of the
labels, as a constant one did, and tracked no better (HOTA 0.555 and 0.558).

On the synthetic `cam-fixture` (white noise of 0.05 m declared as 0.1 m) it
finds no persistent error, and the calibrated tracks report a standard
deviation of 0.036 m for an actual error of 0.037 m per axis.

## Recovery

### Invalid input

A detection with non-finite values, a covariance that is not positive
definite, or a position of more than 1e8 m or a velocity of more than 1e8 m/s is left out, and the rest of its scan is used (`detections_rejected`);
the `observation_index` in the output then counts the detections that were
used. A batch that cannot be processed (a wrong frame, only invalid detections,
a numerical failure) is skipped. The
tracker state rolls back to what it was before the batch, the event is
logged, and the batches after it are processed as usual. Earlier versions
stopped `stream` with an error. Lines that are not valid JSON, or not even
UTF-8, are skipped with a message on stderr. JSON has no NaN, so the ROS 2 node
leaves out a detection with a NaN or an infinity itself, and `/diagnostics` says
how many.

### Track failure isolation

If one track's Kalman prediction or update fails, or produces non-finite
values, only that track is removed (`BatchReport3D::failed_track_ids`, fault
`track_failure`). The other tracks are updated from the same batch, and the
failed track's detection may start a new track. Before this change, the
whole batch was rejected and the same broken track could block every
following batch.

### Timeline resets

A batch whose event time is more than `reset_on_time_jump_ns` (default 2 s,
`--reset-on-time-jump-ms`, 0 disables) older than the last processed batch
means the timeline restarted, if the sensor's next batch agrees with it (a
single one is a [wrong time stamp](#single-wrong-time-stamps)). This happens when a log is replayed from the
start, a simulator resets, or a sensor clock jumps. The engine then:

1. Processes the batches still buffered.
2. Drops every track, forgets the timeline and sequence numbers, and
   restarts the pose corrector.
3. Tracks the new timeline from that batch, which was held until the next one
   arrived; no scan is lost.

Track ids continue from the previous timeline and are never reused.
`health.epoch` counts the resets, and the first frame after a reset carries
`timeline_reset`. `stream` drains `--smooth-lag` and `--fgo-lag` at the
boundary, so frames of two timelines are never smoothed or re-associated
together. Smaller backward jumps are late batches; they are dropped and
counted as before.

### Single wrong time stamps

One batch stamped far from the others used to restart tracking: after a stamp
60 s ahead, every correct batch looked too old. Now a batch is put aside when
its event time

- is more than `reset_on_time_jump_ns` before the last processed batch, or
- runs ahead of the newest batch by more than that although its arrival time
  does not.

If the next batch of the same sensor agrees with it, the clock did jump and
both are used. If a batch with the usual time comes first, only the stamp was
wrong: the batch is dropped, the next frame carries `time_outlier`, and
tracking goes on with the same ids. A stamp ahead can only be recognized when
the arrival times are real; if they are copies of the event times, it still
restarts tracking.

### Outages

A lost track is deleted 2 s after its last detection (`--lost-to-delete-ms`).
When the sensor itself was blind that time says nothing about the people, so
up to 3 s of it does not count (`--outage-hold-ms`, 0 turns it off). The sensor
is blind when for more than 0.5 s

- no scans arrive, or they have no pose, or
- the scans are empty although at least two objects were detected before. One
  person who is no longer detected has probably left.

As long as anyone is detected, all time counts as before.

The tracks move on with their last velocity, so the longer the outage, the
more people are not where they are expected. Some get a new id, and some get
the id of someone else. On the CODa windows (three start times each, all scans
lost, people in view before and 1 s after; measured without the 5 s limit):

| outage | crowded: same id / someone else's | sparse: same id / someone else's |
| --- | --- | --- |
| none, over the time of a 2 s outage | 89 / 2 % | 100 / 0 % |
| 1 s | 88 / 3 % | 100 / 0 % |
| 2 s | 77 / 7 % | 93 / 0 % |
| 3 s | 63 / 8 % | 83 / 2 % |
| 4 s | 51 / 13 % | 74 / 5 % |
| 4.8 s | 46 / 9 % | 65 / 4 % |

All ids used to be new from 2 s on.

**Wider association.** The table was measured with the usual
`--max-association-distance-m`. Now that limit is larger by 0.5 m per second of
the outage for the first scan after it. All tracks and detections are assigned
together there, so fewer get mixed up than with a wider limit all the time.
Same id / someone else's, 1 s after the outage:

| | 1 s | 2 s | 4 s |
| --- | --- | --- | --- |
| CODa, people, before | 96 / 5 % | 85 / 9 % | 62 / 11 % |
| now | 97 / 5 % | 90 / 10 % | 77 / 16 % |
| Argoverse 2, moving cars, before | 93 / 0 % | 59 / 0 % | 18 / 2 % |
| now | 95 / 0 % | 75 / 0 % | 36 / 2 % |
| Argoverse 2, parked cars, before | 96 / 0 % | 83 / 1 % | 56 / 2 % |
| now | 97 / 0 % | 91 / 1 % | 77 / 4 % |
| Argoverse 2, people, before | 90 / 5 % | 74 / 8 % | 48 / 6 % |
| now | 89 / 6 % | 85 / 9 % | 64 / 10 % |

- The first number is relative to the ids kept without an outage, unlike in the
  table above. CODa: the eight windows with up to nine start times each. The
  0.5 m/s was chosen on them; 0.25 to 1 m/s keep 88 to 90 % after 2 s. Argoverse 2
  (40 recordings with a real detector, two start times, the ROS 2 node's settings)
  was measured once afterwards.
- It has a price: on CODa one more person has a wrong id for every 1.8 (1 s), 3.1 (2 s)
  and 1.6 (4 s) more that keep theirs. `--reacquire` instead keeps 88 % after 2 s,
  with 14 % wrong.
- `--pose-correction` makes no difference: 85.5 % against 84.7 % without
  it, before this change (95 % interval of the difference: -1.7 to +4.5 points). The 85 against
  88 % in the table of [faults](#does-it-notice-real-faults) were chance.
- Without an outage nothing changes: the output of the eight windows and of 13
  CrowdBot recordings is identical to the byte.

Before this change `id_change_probability` reached 0.1 within the first second
for every wrong id after an outage of 2 s or more, but also for 56-93 % of the
right ones: after an outage it says "check", not
"wrong". Where a wrong id is worse than a new one, lower `--outage-hold-ms`.

**Vehicles brake and accelerate meanwhile.** Moving cars that lost their id were still
tracked, but 3.7 m from their prediction along the course and 0.4 m across it (medians after 2 s).
For classes with an association distance of their own and tracks above 1 m/s, the limit
is therefore longer along the course, by 0.6 times the way the track would
have gone while nothing was seen (3 s at most). It stays as it was across it, so the next lane is
not reached. Same id / someone else's, 1 s after:

| Argoverse 2 | 2 s, before | 2 s, now | 4 s, before | 4 s, now |
| --- | --- | --- | --- | --- |
| real detector, nothing seen: moving cars | 72 / 0 % | 91 / 0 % | 33 / 5 % | 74 / 6 % |
| parked or slow cars | 92 / 1 % | 96 / 0 % | 78 / 3 % | 81 / 4 % |
| half of the view blind: moving cars | 82 / 0 % | 91 / 0 % | 54 / 3 % | 77 / 2 % |
| parked or slow cars | 94 / 0 % | 96 / 0 % | 84 / 1 % | 86 / 2 % |
| simulated detections, nothing seen: moving cars | 58 / 2 % | 81 / 2 % | 23 / 6 % | 52 / 13 % |
| parked or slow cars | 69 / 5 % | 85 / 4 % | 39 / 11 % | 47 / 13 % |

- Moving is faster than 2 m/s before the outage. The start times are others than in the
  tables above and below, which were measured before this, so their "now" is lower.
- The 0.6 was chosen on every second of the 40 recordings with the real detector. On the
  other half moving cars went from 70 to 91 % (2 s) and from 25 to 75 % (4 s). The simulated
  detections are of the 110 other recordings.
- After 4 s more cars are kept, but in the simulated data twice as many moving
  ones have the id of another car. `id_change_probability` marks about 70 % of such changes then.
- A car that stands and drives off meanwhile has no course. It keeps its id only while it is
  within the usual limit; see below.
- People do not have a distance of their own in the ROS 2 node's settings and are
  tracked as before. Without an outage nothing changes: 198 recordings (CODa, Argoverse 2) give
  the same output to the byte.

**Standing cars that drive off (negative result).** Of the cars that stood before an outage,
3 % moved more than 1.5 m within 2 s and 8 % within 4 s; 0.9 and 3.7 % went further than the
limit reaches. The heading of their boxes tells where they can have gone, so the limit
was made longer along it, by the way that a constant acceleration gives. Tried on the first scan
after the outage of the 40 recordings with the real detector, with the headings of the labels, so
with better ones than a detector has:

| cars with the right id | 2 s: stayed (1023) | 2 s: drove off (38) | 4 s: stayed (572) | 4 s: drove off (65) |
| --- | --- | --- | --- | --- |
| as it is | 962 | 30 | 502 | 25 |
| 1 m/s² along the heading | 964 | 35 | 476 | 38 |
| 2 m/s² | 951 | 35 | 452 | 43 |
| 1 m/s², only for tracks and detections left over | 962 | 34 | 503 | 31 |

Parked cars stand in rows along their heading, so a longer limit reaches the next one: after 4 s it loses
more ids than it saves. With the left-overs only, 4 (2 s) and 7 (4 s) more cars keep their id, and
0 and 3 more tracks go to another car. That is too little for a second assignment step that needs the
boxes, so it was not added.

### One side blind

The people whom the sensor cannot see are in the output with `out_of_sight`, and the ROS 2 node publishes them
for up to 3 s, so that the Nav2 layer does not take their place for free. (Before, the node left them out
after half a second.) The same goes for a detector that suddenly finds nobody although at least two people were
there, and for people outside the image in `camera_only` mode. If those two have really left at the same moment, their
places stay taken as long.

When only a part of the view is covered, the people in the rest are still
detected, so it is no outage, and those behind the cover used to be deleted
after 2 s. Now the tracks in a direction that `blind_sector` has found blind are
treated as in an outage: up to 3 s without a detection do not count, and for the
first detections after it they may be further from their prediction by 0.5 m per
second. In between they do not take the detections of tracks in view.
Same id / someone else's, 1 s after the blind time, half or a quarter of the
view blind:

| | half, 2 s | half, 4 s | quarter, 2 s |
| --- | --- | --- | --- |
| CODa, people, before | 56 / 3 % | 54 / 3 % | 73 / 3 % |
| now | 94 / 7 % | 86 / 10 % | 95 / 7 % |
| Argoverse 2, moving cars, before | 50 / 0 % | 42 / 0 % | 79 / 0 % |
| now | 86 / 0 % | 62 / 1 % | 86 / 0 % |
| Argoverse 2, parked cars, before | 53 / 0 % | 49 / 0 % | 79 / 0 % |
| now | 93 / 1 % | 83 / 2 % | 86 / 0 % |
| Argoverse 2, people, before | 55 / 3 % | 59 / 2 % | 73 / 3 % |
| now | 92 / 7 % | 84 / 5 % | 83 / 5 % |

- On CrowdBot, with the left half covered for 2 s in 74 pieces of 10 s, 80 % of the people on the
  covered side have the same id one second later (10 % without holding) and 9 % somebody else's.
  Who is who comes from tracking the same recording undisturbed, not from labels.
- All people in view count, also those in the part that is not blind. The windows and
  start times are those of the table above; nothing was tuned for this.
- With a quarter blind for 4 s little changes on Argoverse 2 (72 to 77 % before, 74 to 80 % now).
- It needs what `blind_sector` needs: the LiDAR's pose, and at least three
  reliably seen tracks lost in the direction. `--outage-hold-ms 0` or
  `--health-blind-sector-tracks 0` turn it off.
- Without a blind direction nothing changes: of 8 CODa windows, 40 Argoverse 2
  and 98 CrowdBot recordings, 143 give the same output to the byte. In the other
  three `blind_sector` was reported, for 29 frames in total.

### Stop while a side is blind

By default a robot goes on as if nobody were on the covered side, except for the 3 s in which the people there are remembered. With the parameter `stop_when_blind: true`
the ROS 2 node publishes no tracks while a direction is blind, and the [Nav2 layer](../ros2/robot_perception_nav2) stops the robot. It also differs from `blind_sector` as described above in that

- it does not end after 5 s, but when somebody is seen again within 30 degrees of the middle of the blind part or of one of its directions (`--health-blind-sector-hold-ms 0`), in at least 3 scans and for 0.3 s, as a single detection may be false;
- a side that is covered while no scans arrive is found, too, unless the gap is so long that the tracks have ended;
- it counts when nobody is detected all around, too: then the whole LiDAR may be covered.

Detections were removed for 10 s from the 95 CrowdBot recordings of 30 s or more, at a random time in each:

| Covered | People there | Found | After, median |
| --- | --- | --- | --- |
| all | 8 or more | 95 of 95 | 0.4 s |
| half | 3 or more | 93 of 95 | 0.4 s |
| a quarter | 3 or more | 71 of 80 | 0.4 to 0.5 s |
| a quarter | less than 3 | 5 of 15 | |

After it was found, the direction stayed blind to the end of the cover (98 to 100 % of the time). In a simulated drive with Nav2 at up to 0.8 m/s (Jazzy, four people
along the left, which was covered for 8 s: `scripts/nav2/drive.py --sensor lidar --cover 0 --stop-when-blind`), the robot stood after 1.2 s and 0.6 to 0.9 m in 6 of 6 runs, and drove on 0.7 to 1.2 s after
the cover was gone. Without the parameter it drove on in 3 of 3.

- **It needs at least three people on that side**, tracked until then. With one or two, or in an empty hall, the robot drives on. [`lidar_check_node`](#a-lidar-that-cannot-see) needs nobody.
- Without a cover the 98 recordings (216 min) would have stopped the robot twice, for 4.1 and 0.9 s. That is in crowds, where somebody is seen again soon. **When three people leave together behind
  a wall and nobody comes, the robot waits until somebody does.** So it is off by default, and somebody has to be able to help it.
- **With another fault at the same time** (gaps of 0.6 to 4 s, scans lost, swapped or with wrong time stamps, no detections at all for 1 s, false detections; 772 runs on CrowdBot with at least 6 people under a cover of 10 s) tracks were
  sent later than 1.5 s after the cover came in 48 runs; before these rules in 276. Most of those left are false detections and a second without any detection. In return 6 of 264 covers were not over 8 s after they had gone, before 1.
- **A restart under the cover does not end the stop.** The node starts the engine again with the direction that was blind (`--health-blind-sector-start-deg`). When the node itself ends, the next one reads it from a small file that `tracker.launch.py` names for it
  (`state_file`), if it is not older than 60 s. The end is the same as without a restart: somebody is seen there again. On CrowdBot, with an engine that was killed while the side was blind and ran again 1 s later, tracks were sent under the cover in 2 of 376 runs; before in all.
- Not with a restart before the side was found blind, mostly the first 0.5 s (all of 31 runs), nor after the launch file or the computer is started again. `lidar_check_node`, which goes by the point cloud, holds then, too.
- It is no safety function: that needs a certified sensor.
- Without the Nav2 layer, or with its `require_tracks: false`, nothing stops the robot. Everything else that uses the tracks gets none, either.

### A LiDAR that cannot see

The ROS 2 node [`lidar_check_node`](../ros2/robot_perception_ros#is-the-lidar-covered) (`tracker.launch.py points:=<topic> stop_when_blind:=true`) finds a cover from the point cloud, also where nobody is. The ground, walls and trees give points nearly everywhere; a cover gives none,
or only very close ones. It counts the points further away than 0.5 m in 36 directions of 10 degrees. A direction is blind when it has less than 20 % of the points of a usual one
in the last minute, for 1 s, together with its neighbours over 30 degrees.

Measured on 71 pieces of CODa with 6299 scans (10.5 min at 10 Hz, a 128-ring LiDAR on a small robot, outdoors on a campus). The cover was simulated for 2 s at a random time and direction, 16 times for each row:

| Points in the covered part | Width | Found |
| --- | --- | --- |
| none | 20 degrees | 0 of 16 |
| none | 30 degrees | 7 of 16 |
| none | 40, 60, 90, 180, 360 degrees | 80 of 80 |
| all closer than 0.3 m | 40, 90, 180, 360 degrees | 64 of 64 |
| 10 % left | 40, 90, 180, 360 degrees | 64 of 64 |
| half left | 40, 90, 180, 360 degrees | 0 of 64 |

- All were found after 1.0 s, and were over with the first free scan. With `stop_when_blind` the detections pass again [after 0.5 s more](#a-cover-with-another-fault).
- In a simulated drive with Nav2 at up to 0.8 m/s (Jazzy, a corridor 10 m wide, nobody around, the left half covered for 8 s: `scripts/nav2/drive.py --sensor lidar --cloud --cover 0 --stop-when-blind`), the robot
  stood after 1.8 to 1.9 s and 1.1 to 1.4 m in 6 of 6 runs, and drove on 1.2 to 1.3 s after the cover was gone. Without `stop_when_blind` it drove on in 3 of 3. In 18 runs past one person without
  a cover the node held nothing back, and the robot took as long as without it. The clouds there are computed: the ground, two walls and a cylinder for the person.
- **Without a cover it was never blind**, also with only 16 of the rings, and without the points beyond 30, 20, 10 or 5 m. But the limits were chosen on these recordings, and 10 min are not much. In four places something
  passed the LiDAR at about 0.4 m and hid a part of 30 degrees, for up to 3 scans in a row. So the wait is 1 s. Somebody who stands that close for longer stops the robot.
- With `min_range` 1 m instead of 0.5 m, 9 of the 71 pieces have a false alarm.
- **Not found:** a cover narrower than 40 degrees, a film or dirt that lets half of the points through, and a plate further away than 0.5 m.
- Real covers, indoor recordings and other LiDARs were not tested. Glass, black walls or an open place without ground in view may give so few points that it looks like a cover. So look at `/diagnostics` for a while before you set `stop_when_blind`.
- On the way through the node the detections lose 1.4 to 1.5 ms (median; 5 ms at most), and it takes 4 % of a core for 28800 points at 10 Hz and 10 % for 131072 at 20 Hz.

### A cover with another fault

A cover may come while the data stop, cannot be read, or the node starts again. When the data come back, only the cover's end may let the robot drive on, not the fault's. So with `stop_when_blind`, `lidar_check_node`, `image_check_node` and `detector_node` pass detections

- only after at least 3 clouds or images, over 0.5 s, of which 80 % were good: at the start, and after every stop;
- not while nothing has come for 1 s (`/diagnostics` tells after 2 s). **So a sensor that gives less than one cloud or image a second never lets the robot drive.**

The real check nodes were run on a simulated clock with a cover of 8 s and gaps, lost, unreadable, empty or old data, pauses and restarts of the node, and slow sensors. It counts when detections passed later than the cover alone takes to be found plus 0.35 s:

| Node | Kinds of cover | Runs | Before | Now |
| --- | --- | --- | --- | --- |
| `image_check_node` | 2 | 402 | 109 | 6 |
| `lidar_check_node` | 4 | 912 | 313 | 76 |

- In what is left, data stop just before the cover would have been found, so that the robot stops up to 1.8 s after the cover came; and old clouds without the cover come in between (28 of the 76), up to 3.5 s in total.
- Without a cover the robot stands longer after such a fault: 0.5 s after a pause or restart, and up to 3.2 s for a gap of 3.5 s, where it was 1.7 s.

### Ego-pose jumps

When localization corrects itself (loop closure, relocalization) or glitches,
the robot jumps in the map, and with it every detection. The people did not
move, but their tracks no longer match and get new ids. The engine now moves
all tracks by the same jump, so they stay where they were relative to the
robot. It makes no difference whether the pose was wrong before the jump or is
wrong after it, or whether a person walks or stands: on CODa, 95-99 % of the
people tracked before a 3 m jump are afterwards within 0.3 m of where they are
without it, also with `--smooth-lag` or `--fgo-lag` (0 % before).

- A jump is a pose more than 0.5 m or 8 degrees from where the robot's motion
  leads (`HealthConfig::pose_jump_m`, `pose_jump_deg`). Smaller ones are left
  to the filter.
- The tracks are only moved if the pose was steady before and the move at least
  halves their distance to the detections of the scan. Without these checks, a
  pose that jitters by 0.3 m from scan to scan was taken for many jumps and
  cost nearly all ids (1 % kept); with them, ids and velocities are as
  good as without moving (84-88 % kept, median velocity error 0.59 m/s for
  both; at 0.2 m of jitter 0.40 against 0.38 m/s).
- The frame has `pose_jump_shift`, the row-major 4x4 transform the tracks were
  moved by. A consumer that remembers positions in the map (trajectories, a
  goal next to a person) has to apply it to them. The ROS 2 node publishes
  it as `tracks/pose_jump` just before the tracks of that scan.
- After a frozen pose the catch-up is such a jump too, but the tracks have
  taken on wrong velocities by then: 58-93 % keep their id.
- A jump during a gap of more than 0.5 s is not noticed.
- A caller that places the detections in the tracking frame itself has to tell
  the pose it used: `sensor_pose` in the `lidar_batch` record, a row-major 4x4
  transform. Otherwise jumps and freezes of the pose go unnoticed. The ROS 2
  node sends it, unless the detections already arrive in `tracking_frame`.
- `--no-follow-pose-jumps` (`EngineConfig::follow_pose_jumps`) turns it off.

### Small heading errors

When the robot starts or stops turning, its heading in the map can be a few
degrees off for some scans: a slow localization, or poses interpolated between
sparse ones as in CODa. That is no jump (below 8 degrees), but 5 degrees move a
person 15 m away by 1.3 m, and the tracks around the robot get new ids. How
often it happens was measured by registering consecutive scans of 26 CODa
recordings (9.6 min): 20 times the heading was more than 3 degrees off within 3
scans, up to 7.7.

Such an error moves all people around the robot by the same angle. If turning
the tracks by 1.5 to 8 degrees puts them clearly better on the detections
(1.3 times, at least 4 people), the engine turns them, and they stay where they
are relative to the robot:

| | off | on | heading corrected from the point clouds |
| --- | --- | --- | --- |
| 8 labelled windows: ID switches | 513 | 471 | 447 |
| ... HOTA / IDF1 | 0.688 / 0.810 | 0.691 / 0.815 | 0.692 / 0.815 |
| 18 unlabelled segments: tracks created | 1061 | 967 | 958 |

Checked once on 45 abrupt starts and ends of turns that were not used for the
rule (11 scans each, drawn at random from the 143 in 108 min of CODa poses): in
34 of them the heading was more than 3 degrees off. Compared with tracking with
the heading corrected from the point clouds, 244 of 6163 detections changed id
without the rule and 47 with it. 26 turns got better, none worse. There are no
labels for these scans, so this counts agreement with that reference, not
correct ids.

- The rule was chosen on these recordings; nearby settings give 467-480 ID
  switches. GrandTour, whose poses have no such errors, does not change.
- About one correction in ten was made without a real error of 1 degree.
- The frame has `heading_shift`, the row-major 4x4 transform. Other than
  `pose_jump_shift` it must not be applied to positions remembered in the map:
  the error passes. The ROS 2 node does not publish it.
- It needs the sensor's pose (`sensor_pose` or the setup's `poses`).
  `--no-follow-heading-errors` (`EngineConfig::follow_heading_errors`) turns it
  off; `heading_shifts` in the diagnostics counts the scans.

The tracks survive these errors, but everything placed in the map with the same
pose is off, so the health reports them: `heading_error_deg` (the turn at this
scan), `heading_errors` (how often within the last minute) and, from 3 on, the
fault `heading_error` (`--health-heading-errors`). Frozen detections, a frozen
pose and strong pose noise can raise it as well. It counts a minute, so it stays
for up to that long after such a fault.

### Late poses

If the ego pose used for a scan is really that of 100 ms earlier, everything
around the robot is off by the way it moved and turned within 100 ms. While the
robot drives evenly nobody can tell, but when it turns or changes its speed, all
tracks swerve with it. For each second the engine places the detections of the
tracks with poses of -300 to 400 ms, and the delay that lets the tracks move
most evenly wins. The newest seconds that are certain enough together (at least
20, standard deviation below 8 ms, at most the last 180) give

- `pose_delay_ms`: how much later than the scans the poses are (negative:
  earlier), and `pose_delay_std_ms`, its standard deviation. Both are missing
  until there is enough to go by. The ROS 2 node adds them to `/diagnostics`.
- the fault `pose_delay`: more than 50 ms off, beyond two standard deviations
  (`--health-max-pose-delay-ms`, 0 disables).

It replaces an estimate from single heading errors that needed 4 people and
an error of 1.5 degrees; one person is enough now. Poses delayed on purpose,
"found" is the share of the time with the fault:

| delay added | CrowdBot, 21 recordings: found | first after (median) | estimate (median, 10-90 %) | CODa, 26 recordings joined: found | estimate |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 % | - | 10 (-7 to 24) | 0 % | -1 (-8 to 4) |
| 50 ms | 45 % | 35 s | 63 (50-75) | 9 % | 48 (40-55) |
| 100 ms | 75 % | 21 s | 112 (100-124) | 96 % | 98 (92-104) |
| 200 ms | 75 % | 21 s | 213 (198-225) | 96 % | 198 (191-204) |
| -100 ms | 72 % | 21 s | -84 (-98 to -70) | | |

At 100 ms and more every recording was found. CODa has the heading corrected
from the point clouds here; with the heading errors as recorded 100 ms are found
in 86 % of the time and estimated as 110. The row without delay is from the 84
CrowdBot recordings not used to choose the limits, the others from 21 of them.

- **False alarms**: none in the 98 CrowdBot recordings (216 min) and the 9.6 min of
  CODa. The limits were chosen on 14 of them. The first version raised two in
  the other 84, for 8 s in total; a change made for noisy poses (see below)
  removed them, so these 84 are no longer entirely unseen.
- As recorded, the poses of CrowdBot seem to be about 10 ms late, which adds to
  the delay in the table.
- An independent check: CODa's poses are about 65 ms early, as found before by
  how sharp the point clouds become (`convert_coda.py --pose-offset-ms`). For the
  eight windows with their poses as given, a prototype of this estimate says
  42 to 69 ms early. (The joined recordings in the table have that offset removed.)
- Other faults (seven CrowdBot recordings, 1 s in every 20 s or all the time):
  frozen poses or detections, pose jumps, drift, a third of the detections or
  every second scan missing never raise it. Pose noise does for a short time:
  1.6 % of the time with 1 degree of heading noise at every scan, 0.1 % with
  5 cm of position noise.

What it needs, and what it does not tell:

- The robot must turn or change its speed near tracked objects. Without that
  `pose_delay_ms` stays empty, or keeps its last value, and a late pose goes
  unnoticed.
- Scans at least every 300 ms, and the sensor's pose (`sensor_pose`, or the
  setup's `poses`; the ROS 2 node sends it unless the detections already are in
  the tracking frame).
- It compares poses and detections. A detector that stamps its output wrongly
  looks the same as a late pose. A delay beyond 300 to 400 ms is not found.
- Take it as a hint where to look, or as a first value for a fixed offset. By
  default the engine does not correct the poses with it.

#### Correcting late poses

`--follow-pose-delay` (`EngineConfig::follow_pose_delay`, ROS 2 parameter
`follow_pose_delay`) corrects the poses by the estimated delay. It is off by
default and a stopgap: putting the time stamps right is better, because the
right pose of a late one has not arrived yet and must be predicted from how the
robot moved and turned within the last 0.2 s. Poses that are early are looked up
instead.

- It starts once `pose_delay` is raised (more than `--health-max-pose-delay-ms`
  off, beyond two standard deviations), so not within the first 20 s or more. The
  applied delay changes by at most 100 ms per second, so that nothing jumps.
- Poses that jitter from scan to scan tell nothing about the motion. Once a position
  is more than 5 cm, or a heading more than 1.7 degrees, beyond what the robot can
  accelerate, the way or the turn ahead is averaged over about 2 s, until 1 s
  after the jitter has ended.
- It ends when the estimate falls below half the limit, or as soon as the newest
  windows (at most 10) say clearly that the tracks move more evenly without it:
  by 120 times what a detection costs anyway because of its scatter. The estimate
  then starts anew.
- `pose_delay` stays raised, as the poses are still late.
  `pose_delay_corrected_ms` is the delay corrected at this scan (also in
  `/diagnostics`), and `pose_correction` of the frame is the transform.
- The tracks are then right in the map, but the pose that others get for the same
  time stamp is still the late one. To see the tracks from the robot, apply
  `pose_correction` to that pose first: robot pose = `pose_correction` x pose as
  given at the scan's time stamp. The ROS 2 node publishes it for every scan as
  `tracks/pose_correction`; it does not change TF.
- It cannot be combined with `--pose-correction`.

CODa, the eight windows with labels, with the delay added to the poses. A window
is only 16 s long, so each was played four times in a row and the last time
counts. In two of them no delay was found, and nothing was corrected:

| delay added | HOTA as is | HOTA corrected | position error as is | corrected |
| --- | --- | --- | --- | --- |
| 0 | 0.690 | 0.690 | 0.212 m | 0.212 m |
| 100 ms | 0.623 | 0.663 | 0.268 m | 0.235 m |
| 200 ms | 0.535 | 0.613 | 0.335 m | 0.275 m |
| -100 ms | 0.629 | 0.671 | 0.261 m | 0.229 m |

CrowdBot has no labels, but the error of the poses is known, as the delay was
added. Ten recordings not used to choose the limits, over their whole length
(corrected 61 % of the time at 50 ms, 77 % at the others):

| delay added | heading error (RMS) as is | corrected | position error (RMS) as is | corrected |
| --- | --- | --- | --- | --- |
| 50 ms | 0.57 deg | 0.35 deg | 0.041 m | 0.031 m |
| 100 ms | 1.13 deg | 0.44 deg | 0.075 m | 0.047 m |
| 200 ms | 2.25 deg | 0.88 deg | 0.143 m | 0.080 m |
| -100 ms | 1.13 deg | 0.32 deg | 0.075 m | 0.033 m |

What can go wrong:

- **The delay ends while it is corrected**: the correction goes on for a while and
  makes the heading worse meanwhile, instead of leaving it right. 20 recordings
  not used to choose the rule, with a delay that ends half way; the second half:

  | delay before | corrected for | heading error (RMS) | without the rule above: corrected for |
  | --- | --- | --- | --- |
  | 100 ms | 13 % | 0.39 deg | 34 % |
  | 200 ms | 9 % | 0.70 deg | 36 % |

  A first version of the rule asked whether the windows agree instead of how much
  they say, so it needed at least five of them: 0.56 and 1.11 degrees. The new one
  gives up a delay that lasts slightly more often (0.45 against 0.44 degrees at 100 ms).
- **The poses jitter while a delay is corrected** (six CODa windows, six start times,
  2 s): predicting from such poses would magnify the jitter, hence the averaging. People
  who keep their id:

  | delay | jitter (standard deviation) | not corrected | corrected | before: way averaged over 0.5 s only |
  | --- | --- | --- | --- | --- |
  | 100 ms | 0.2 m | 90 % | 91 % | 84 % |
  | 100 ms | 0.3 m | 59 % | 59 % | 49 % |
  | 100 ms | 3 deg | 95 % | 98 % | 67 % |
  | 200 ms | 0.2 m | 89 % | 91 % | 70 % |
  | 200 ms | 0.3 m | 57 % | 53 % | 41 % |
  | 200 ms | 3 deg | 97 % | 92 % | 46 % |

  The first scans of a jitter can be too small to be noticed and are still
  magnified, more so the longer the delay.
- **Other faults** at the same time (outages, missing or false detections, pose jumps, frozen
  poses): tracking recovers as without a delay, and the correction goes on or resumes.
- **Noisy poses without a delay** (1 degree, 2 cm at every scan): the correction
  was active 2 % of the time and did not make the poses worse.
- **No delay**: it never started in the 98 CrowdBot recordings as recorded (216 min).
  Together with `--reacquire` it starts in one of them: the poses there are
  estimated 58 ms early with or without it, just around the limit, and `pose_delay`
  is reported for 1 s.
- When the robot starts to turn suddenly, no prediction from the past knows it. At
  200 ms the largest 1 % of the heading errors are still above 3 degrees.

### Too small position errors

A detection that is further from its track than its covariance allows is taken
for another object: the track is lost and the object gets a new id. The engine
counts, per class, the detections that the association gate refused although a
confirmed track of their class, seen within the last 0.5 s and within
`--max-association-distance-m` (1 m without one), got nothing at that scan. When
they are more than 0.2 % of the class' detections within 5 minutes, and at least
5, the fault `position_std_too_small` is raised
(`--health-max-refused-share`, 1 disables), and `understated_position_std` holds
for each such class

- `class_label` and `refused_share`,
- `suggested_std_m`: the position standard deviation per axis with which 90 % of
  the refused detections would have been taken.

Put that value into the detector's covariance, or into `class_position_std` of
the ROS 2 node if the detector gives none. Detections with the same standard
deviation for everything; "raised" is the share of the time with the fault:

| data | std claimed | raised | first after (median) | suggested (median) |
| --- | --- | --- | --- | --- |
| Argoverse 2, rough detector, 21 min | 0.05 m | 99.8 % | cars 0 s | cars 0.21, buses 0.28 m |
| | 0.1 m | 99 % | cars 1 s | cars 0.22, buses 0.28 m |
| | 0.15 m | 93 % | cars 6 s, buses 83 s | cars 0.30, buses 0.29 m |
| | 0.2 m | 39 %, only buses and trailers | 188 s | buses 0.29 m |
| | 0.3 m | 0 % | | |
| Argoverse 2, smooth detector, 21 min | 0.1 m | 49 %, mostly buses and trailers | 193 s | buses 0.20 m |
| | 0.15 m and more | 0 % | | |
| Argoverse 2, real detector, 11 min | 0.1 m | 94 % | cars 21 s, trucks 49 s | cars 0.34, trucks 0.35 m |
| | 0.15 m | 86 % | cars 99 s, trucks 52 s | cars 0.36, trucks 0.34 m |
| | 0.2 m | 68 %, only trucks and trailers | 76 s | trucks 0.38, trailers 0.36 m |
| | 0.3 m | 0 % | | |
| CrowdBot, people, 14 recordings, 29 min | 0.05 m | 99 % | 1 s | 0.18 m |
| | 0.1 m | 96 % | 3 s | 0.21 m |
| CrowdBot, all 98, 216 min | 0.2 m | 0 % | | |
| CODa, people, 26 recordings, 10 min | 0.05 m | 84 % | 2 s | 0.16 m |
| | 0.1 m | 39 % | 7 s | 0.18 m |
| | 0.2 m | 0 % | | |

The rough and smooth Argoverse 2 detections are simulated from its labels, the
real ones come from PointPillars on its point clouds
([evaluation.md](evaluation.md#vehicles-at-10-hz)), and the rows come from
`scripts/argoverse2/measure_tracking.py health <simulated> --half test
--position-std all=0.1`; 0.2 % was chosen on recordings of the other half.

- It costs ids: on CODa a claimed 0.05 m gives 1637 ID switches, 0.1 m 1082,
  0.2 m 907 and 0.3 m 881. On the rough Argoverse 2 detections (the 75
  recordings of the test half) 0.1 m for vehicles and bicycles
  gives 2492, the suggested values 427, and 0.3 m 404.
- Frozen or late poses, pose jumps, noise, drift, and detections that are frozen
  or missing do not raise it (seven CrowdBot recordings with 0.2 m).
- It works only while tracks are established: a class that never gets a confirmed
  track goes unnoticed.
- A detection refused because a second object of the class took the place of the
  first counts as well. That was 1 % of the refusals on the rough detections at
  0.05 to 0.15 m; a quarter to a third belonged to false detections.
- It stays for up to 5 minutes after the cause is gone.

### Too large position errors

With a covariance that is much too large, the tracks trust the detections too
little: they lag behind, people next to each other are mixed up, and the
reported covariance is so large that a planner keeps away from places that are
free. The engine fits a straight, even motion to the detections of each track
over 2 s and takes, per class, their spread around it within the last 5
minutes (at least 20 such pieces). An error that stays the same, such as a box
that is always too far to the front, does not show in it, so 0.15 m is added
(as squares). When a class claims more than 4 times that
(`--health-max-position-std-ratio`, 0 disables), the fault
`position_std_too_large` is raised, and `overstated_position_std` holds for each
such class

- `class_label`, `claimed_std_m` and `spread_m`, per axis,
- `suggested_std_m`: 1.5 times the error found, as too small does more harm than
  a little too large.

What too large a claim costs. CODa, people, eight windows; Argoverse 2, rough
detections, the 75 recordings of the test half, all classes; ROS 2 node settings:

| std claimed | CODa HOTA | ID switches | reported std (error is 0.12 to 0.20 m) | Argoverse 2 ID switches | velocity error at 10-15 / over 15 m/s |
| --- | --- | --- | --- | --- | --- |
| 0.2 m (Argoverse 2: 0.15 m) | 0.691 | 471 | 0.14 m | 773 | 1.2 / 1.4 m/s |
| 0.3 m | 0.689 | 460 | 0.19 m | 408 | 0.9 / 1.2 m/s |
| 0.5 m | 0.688 | 437 | 0.28 m | 373 | 0.9 / 1.4 m/s |
| 0.8 m | 0.676 | 457 | 0.40 m | 399 | 1.2 / 1.6 m/s |
| 1.2 m | 0.655 | 522 | 0.56 m | 484 | 1.8 / 3.5 m/s |
| 2 m | 0.602 | 731 | 0.84 m | 1025 | 2.9 / 11.2 m/s |

Without `--max-association-distance-m` it is worse: 960 ID switches on CODa at 0.8 m
and 1844 at 2 m. Up to 0.5 m does no harm to the tracking, so nothing is reported there,
although the reported covariance is already too large.

How long it is raised, and what it suggests (medians), with the same standard
deviation for everything:

| data | usual settings | 0.6 m | 0.8 m | 1 m | 2 m | first after (1 m) | suggested |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CrowdBot, people | 0 % of 216 min | 0 % | 98 % | 98 % | 98 % | 2 s | 0.25 m |
| CODa, people, 4 runs of 30 s | 0 % | 0 % | 62 % | 80 % | 84 % | 2 s | 0.27 m |
| Argoverse 2, real detector, 11 min | 0 % | 0 % | 97 % | 99 % | 99 % | cars 4 s, people 21 s | cars 0.34, people 0.27 m |
| Argoverse 2, rough detector, 21 min | 0 % | 0 % | 92 % | 98 % | 98 % | cars 4 s, people 25 s | cars 0.35, people 0.28 m |
| Argoverse 2, smooth detector, 21 min | 0 % | 0 % | 92 % | 98 % | 98 % | cars 4 s, people 25 s | cars 0.33, people 0.27 m |

- The spread hardly depends on what is claimed: on CODa 0.103 m with 0.2 m claimed
  and 0.105 m with 1 m.
- It is never raised for a claim of 0.6 m or less, as 0.15 m of error is always
  assumed. A detector with an exact position and 0.5 m claimed goes unnoticed.
- A constant error of more than 0.6 m does not show in the spread, so a large claim can be
  right all the same. Compare with measured positions before you lower it, or disable it.
- Objects that brake, turn or are mixed up add to the spread, which makes the fault
  rarer, not more frequent. Classes seldom seen take minutes: 20 pieces of 2 s are needed.
- It needs at least 5 detections of an object within about 2 s.

Duplicate detection in the reorder buffer forgets keys 10 s of event time
after release; memory in long runs is measured [below](#long-runs).

### Re-acquiring lost tracks (opt-in)

When a person is occluded, the constant-velocity prediction keeps moving, but
the person often stops or turns. When they reappear outside the association
gate, they get a new id. With `--reacquire` (`Cartesian3DTrackerConfig::reacquisition`),
a second, conservative stage runs after the normal assignment:

- **Eligible tracks**: confirmed or lost tracks that got no detection in
  this scan and have been unobserved for at least 0.2 s.
- **Eligible detections**: those left over after the normal assignment that
  score high enough to start a track and are not next to a confirmed track
  updated in this scan (`--min-birth-distance-m`), because such a detection
  is likely a second box on that track's object.
- **Search radius**: 1 m, growing by `--reacquire-growth-mps` (default 1 m/s)
  per second of coasting, up to `--reacquire-max-distance-m` (default 3 m).
  The radius is measured from the prediction and from the last sighting, and
  the nearer of the two counts.
- **Assignment**: a Hungarian assignment on the horizontal distance. Class
  and appearance gates still apply.

A re-acquired track keeps its id and is re-initialized at the detection. The
velocity is the mean velocity since the last sighting, or the measured
velocity with `--velocity-std`, with the initial velocity variance. The
association outcome is `reacquired`.

This stage never takes a detection from a track that matched normally, but it
can give a reappearing person the id of a different lost person. On GrandTour
ETH-2 it re-acquired 13 times. Only 2 of those detections are labelled (the
labels cover 8 m around the robot): 1 was right and 1 was wrong. ID switches
went from 21 to 22, or 19 with `--reacquire-growth-mps 0.5
--reacquire-max-distance-m 2`.

On the eight CODa windows (human labels, corrected frame timing, ROS 2 node
settings) it trades fewer ID switches for more wrong identities:

| | dev HOTA / IDF1 / ID switches | held-out HOTA / IDF1 / ID switches |
| --- | --- | --- |
| off | 0.655 / 0.772 / 699 | 0.786 / 0.907 / 11 |
| `--reacquire` | 0.648 / 0.765 / 663 | 0.785 / 0.906 / 11 |
| growth 0.5 m/s, at most 2 m | 0.652 / 0.770 / 666 | 0.785 / 0.906 / 11 |
| growth 0, 1 m | 0.653 / 0.770 / 688 | 0.786 / 0.907 / 11 |

Of its 171 re-acquisitions, 114 cannot be judged (mostly detections that match
no labelled person); of the other 57, 20 gave the person their own id back and
37 gave them someone else's. Distance, coasting time, implied speed and the
number of lost tracks nearby do not tell the two apart. There is also little
for it to recover (`scripts/eval/reappearances.py`). Of 1605 times a person
was detected again after 0.25 s or more without a detection, normal
association had already kept the id 76 % of the time, and only 4 % got a new
track. In 16 % the detection went to a track that already existed, usually
another person's, which re-acquisition cannot undo.

It stays off by default. Evaluate it on your own data first; the outcome in
the output makes every re-acquisition auditable.

**How long to keep a lost track** (`--lost-to-delete-ms`, default 2000)
matters more, and depends on how crowded the scene is:

| | dev IDF1 / ID switches (crowded) | held-out IDF1 / ID switches (sparse) |
| --- | --- | --- |
| 500 | 0.731 / 841 | 0.856 / 26 |
| 1000 | 0.766 / 686 | 0.897 / 14 |
| 2000 (default) | 0.772 / 699 | 0.907 / 11 |
| 3000 | 0.771 / 737 | 0.913 / 9 |
| 5000 | 0.767 / 762 | 0.914 / 8 |

The default is the best on the development windows. Where few people are in
view, try 3000; in dense crowds longer lifetimes add switches.

### Implausible velocities

After a wrong association, a track can get a velocity no person reaches, and
then drift away from its object. With `--max-speed-mps V`, a horizontal speed
above V is scaled down to V. The velocity variance is raised to at least the
initial velocity variance, and the velocity's correlation with the position
is dropped, so the next detections pull the track back. The fault list does not include it; it
is counted in `events.speed_clamped_tracks`. The ROS 2 node sets 4 m/s by
default. On GrandTour ETH-2 it never triggers, even at 3 m/s.

The bound is for people. A car driving faster than 4 m/s would be reset at
every detection, so vehicles need their own (next section).

### Objects other than people

The common settings of the ROS 2 node were chosen for pedestrians. To track
vehicles and bicycles too, give each detector class an engine class id
(`class_map`, or `class` in the JSON input). Four options set the motion of
single classes, as `class=value,...`:

- `--class-accel-spectral-density 1=10,3=10`: vehicles brake and accelerate
  harder than people walk. On nuScenes 10 m²/s³ instead of 0.5 cuts the ID
  switches of trucks and buses from 92 to 15 on the tuning half; for
  pedestrians 0.5 stays best.
- `--class-max-association-distance-m 1=2,3=1.5` and
  `--class-initial-velocity-variance 1=100,3=25`: if the detector measures no
  velocities, a new track finds its second detection only within this
  distance. With the 1 m for people, a car faster than 10 m/s at 10 Hz starts
  a new track at every scan. Use at least the way driven between two scans,
  and less than the gap between two vehicles.
- `--class-max-speed-mps 1=40,3=15`: the 4 m/s bound for people otherwise
  breaks car tracks (770 ID switches against 176, and reported speeds of at
  most 4 m/s).

The covariance of the detections matters as much. The centre of a car's box is
less certain than a person's: 0.2 to 0.4 m along the car with a good LiDAR
detector, 0.5 to 0.7 m for trucks and buses. If the input claims 0.15 m, a
detection that is off by more is taken for another object, and even parked cars
change their ids. If the detector gives no covariance, use a standard deviation
of 0.3 m for vehicles and bicycles; the ROS 2 node does (`class_position_std`).
That cut the ID switches of vehicles from 559 to 201 in simulated detections at
10 Hz, and from 249 to 144 in those of a real detector ([evaluation.md](evaluation.md#vehicles-at-10-hz)).

On nuScenes, without measured velocities, the four options cut the ID switches of all
classes together from 3175 to 651 on the held-out half.

The ROS 2 node sets all four for the class ids listed in its README; only
people are in its default `class_map`. A class not listed, or a detection
without a class, keeps the common values. `--fgo-lag` uses its own motion
model and ignores them when it re-decides associations.

Classes never mix: a track takes detections of its own class only, and
`--min-birth-distance-m` suppresses a second box of the same class but not a
person next to a car. The numbers, and what they do not cover, are in
[evaluation.md](evaluation.md#nuscenes-tracking-all-seven-classes).

### One object as two classes

A detector that wavers between bus and truck often returns both boxes, and
each becomes a track of its class. When two tracks of different classes
overlap by more than 0.3 (intersection over union of the boxes seen from
above, `--duplicate-iou`; 0 disables), the weaker one carries `duplicate_of`,
the id of the other. Take only tracks without it to get one per object; the
ROS 2 node does so unless `publish_duplicates` is set.

- Nothing is deleted: both stay tracked, so neither loses its id while the
  detector changes its mind. The more confident track is reported, and the
  other takes over only when it is more confident by 0.1. The reported id
  changes then.
- It needs box sizes: `shape` in the JSON input, `bbox.size` and the
  orientation in `Detection3D`. Without them nothing is marked.
- Different objects do not overlap that much: none of the nuScenes labels of
  different classes does, people beside cars included. A person riding a
  bicycle does; the stronger of the two is then reported, as one object.
- The factor-graph refiner (`--fgo-lag`) marks nothing.

On nuScenes, objects with tracks of two classes go from 8.7 to 0.8 %, and
changes of the id reported for an object from 1483 to 1179 on the held-out
half ([evaluation.md](evaluation.md#one-object-as-two-classes)). With a real
detector at 10 Hz (Argoverse 2) they go from 14.4 to 1.5 % and from 2218 to
1410. Which class is reported is only as good as the detector's scores: some
cars are then reported as trucks
([evaluation.md](evaluation.md#a-real-detector-at-10-hz)).

### Long runs

The 98 CrowdBot recordings were joined into one stream and sent to a single
`stream` process seven times over, with the ROS 2 node's settings: 25.6 h,
1.77 million scans, in 16 min.

| | first round (3.7 h) | last round |
| --- | --- | --- |
| memory (RSS), mean / largest | 17.8 / 28.3 MB | 18.8 / 32.5 MB |
| CPU time per scan | 0.54 ms | 0.54 ms |
| `tracks_missed`, share of the scans | 0.27 % | 0.28 % |
| `unmatched_detections` | 0.08 % | 0.08 % |

- The mean rises until the second round and then stays. One recording
  repeated 120 times shows no growth of the memory that is allocated, also with
  `--smooth-lag 5 --smooth-realtime --reacquire --adaptive-noise --follow-pose-delay`.
- **Bad input**: with those options and about 1,000 disturbances at random in the
  same recordings (truncated lines, bytes that are not UTF-8, numbers out of
  range, invalid covariances, wrong frames, duplicates, jumps of the pose, gaps,
  single wrong time stamps, clocks set back by 20 s) the process kept running, and only
  the 286 scans that were damaged themselves gave no output. Bytes that are not
  UTF-8 used to end the process.
- In the ROS 2 node one array stamped an hour ahead used to block all the ones
  after it. Now it is dropped after `tf_timeout`.

The ROS 2 node ran for an hour in each of two ways, fed with the same recordings
over ROS topics and TF, markers included (4 cores, both at once):

| | 20 scans/s, engine killed every 5 min | 80 scans/s, with the options above |
| --- | --- | --- |
| recorded time | 1 h | 4 h |
| memory of the node, first / last 10 min | 76.9 / 78.4 MB | 78.0 / 79.2 MB |
| memory of the engine, largest | 6.6 MB | 7.7 MB |
| CPU time of the node, share of a core | 11 % | 60 % |
| detection to track, median / worst | 4 to 10 / 56 ms | 4 to 14 / 145 ms |
| scans with tracks | 99.8 % | 99.95 % |

- After each of the 11 kills tracks came again within 0.7 s, and no old id was
  used again. 49 kills within 150 s do not add to the node's memory.
- The node's memory still rose by 0.2 MB per 10 min at the end of the slower
  run. That is no leak: it stays the same in the longer runs below.
- The median delays are the smallest and largest of those of 20 s each, measured
  by a listener that only reads the time stamps. A Python node that decodes every
  message cannot keep up with 80 scans/s and sees tracks up to 1 s late, from its
  own queue; `processing_delay_ms` in `/diagnostics` stayed below 54 ms.
- A hanging engine used to stop the tracks for good. It is now
  [restarted](#engine-process-supervision-ros-2): stopped on purpose twice,
  tracks came again after 5.7 s.

#### Repeating a long run

`scripts/soak/soak.py` runs the ROS 2 node with simulated people. Now and then it kills
the engine, makes it hang or lets the whole node stand still for 0.4 s, by turns. It
needs no recordings:

```bash
source /opt/ros/jazzy/setup.bash
cargo build --release
scripts/soak/soak.py                                  # 5 min, 40 people, 20 scans/s
scripts/soak/soak.py --minutes 100 --people 200 --hz 10 --fault-every 300 \
  -- -p smooth_lag:=5 -p reacquire:=true              # options of the node
```

It exits with 1 if a check fails. "Before" is the second fifth of the run, after the
warm-up, and "end" its last fifth:

| check | limit |
| --- | --- |
| memory of the node, end against before | +5 MB (`--max-growth-mb`) |
| threads and open files | no more than before |
| CPU time per scan, without the change of the computer's speed | 1.25 times that before |
| scans with tracks, without those around a fault | 99 % |
| scans dropped for want of a transform | none |
| detections to tracks, 99 % of the scans | 0.25 s |
| tracks after the engine was killed / hangs / the node paused | 2 s / 7 s / 1.4 s |
| old ids used again after a stop of the engine | none |
| ids kept in a pause of the node | 50 %, since people come and go |
| tracks per simulated person | 0.8 to 1.2 |

Nodes broken on purpose fail it: one that leaks, one that becomes slower, one
that drops scans and one that reuses ids; so does the node that dropped scans after a
pause. A slowdown of 32 % is found, one of less than a quarter passes.

The speed of the computer is measured with a fixed calculation next to the node, 20 times
per second. In ten runs of 2 to 8 min of nodes that do not become slower, one with three
other busy programs in the second half, the node's CPU time changed by -10 to +13 %, and by
-5 to +5 % after this correction.

With faults every 30 s for 8 min, five of each kind, the node passes with 40 people at
20 scans/s and with 200 at 10 scans/s and the options above. After a pause of 0.4 s tracks
came within 0.1 s of its end, with at least 88 % of the ids.

Two runs of 100 min at once with a fault every 200 s (4 cores) pass, too:

| | 40 people, 20 scans/s | 200 people, 10 scans/s, `smooth_lag`, `reacquire`, `adaptive_noise`, `follow_pose_delay` |
| --- | --- | --- |
| memory of the node, before / end | 76.6 / 76.7 MB | 82.1 / 82.4 MB |
| CPU time per scan, before / end | 4.8 / 5.0 ms | 20.9 / 21.5 ms |
| the same without the change of the computer's speed | -1 % | 0 % |
| detections to tracks, median / 99 % / worst | 5 / 9 / 35 ms | 26 / 47 / 99 ms |
| scans with tracks, without those around a fault | all 117,725 | all 58,828 |
| scans dropped for want of a transform | 0 | 0 |
| tracks after 10 kills / 10 hangs / 9 pauses, at most | 0.6 / 5.8 / 0.4 s | 0.7 / 5.9 / 0.4 s |
| ids kept in a pause, at least | 93 % | 97 % |

- In parts of 10 min, the CPU time per scan went from 4.1 up to 5.3 ms and from 17.8 up to
  23.7 ms, in both runs in the same minutes. The fixed calculation did the same, so it was the
  computer that became slower, not the node.
- The people are simulated and the network is the computer itself: this finds
  what gets worse with time, not errors in tracking.

### Engine process supervision (ROS 2)

The node runs `robot-perception stream` as a child process. If the process
exits, the node logs the exit code and restarts it after 0.5 s, doubling the
delay for each consecutive failure up to 10 s (`restart_engine`, default
true). While it is down, `/diagnostics` reports ERROR, and detections are
dropped. The new process starts with no tracks. Its ids are shifted past
every id published before, so a downstream consumer never sees an old id
reused for a new person.

A process that hangs does not exit. The node kills and restarts it once it
has not reacted to a scan for `engine_timeout` (5 s; 0 disables), and
`/diagnostics` reports "engine did not answer for 5.0 s" as ERROR. Until then
the node publishes no tracks. The engine reacts to a scan it rejects, too, so bad
input does not cause a restart. With `restart_engine` off the hang is only
reported.

If the node itself ends, for example killed for lack of memory, the launch file
starts it again after a second. The tracks start afresh, with ids above the old
ones: they begin at 100 for every second since the launch file was started
(`ids_since`), so the first ids are not 1. After a restart of the launch file
itself, ids begin again. A node with a wrong parameter is started again and
again, too; its error is in the log. While the node is down nobody publishes
`/diagnostics`: watch for silence there, or on `tracks`.

### Restarting programs (ROS 2)

How long tracks are missing after a restart depends mostly on how the old
program ended. From starting the process to the first tracks, detections at
20 Hz, 8 to 12 restarts per case, with the default middleware (Fast DDS), in s
(range of the medians / longest, on Humble and Jazzy; Kilted agrees where it was
measured):

| Restarted | ended by SIGINT or SIGTERM | killed (`kill -9`, a crash) |
| --- | --- | --- |
| this node | 0.4 to 0.5 / 2.4 | 1.0 / 1.6 |
| a receiver in Python | 0.3 to 0.6 / 3.6 | 2.1 to 2.7 / 4.8 |

A killed program cannot tell the others that it is gone, and the next one then
finds them late. The engine is not a ROS program: when it crashes, the node stays
and [restarts it](#engine-process-supervision-ros-2).

- End programs with SIGINT or SIGTERM and let them shut down, as this node and
  both example receivers do. A supervisor should wait before it sends SIGKILL.
- The wait comes from the shared memory of Fast DDS. With
  `FASTDDS_BUILTIN_TRANSPORTS=UDPv4` in the environment of all programs, a
  killed receiver was back after 0.3 s (median; 3 of 30 took 2 to 2.5 s) and a
  killed node after 0.4 to 0.5 s (longest 0.6 s). In exchange every scan is
  later: with 200 people at 10 Hz the tracks came after 28 ms instead of 18 ms.
  This package does not set it, because it concerns the whole robot.
- **A driver may stop sending to anybody when a program that listens to it is killed.** On Jazzy, `ros2 topic hz` and `ros2 topic delay` on the topics of a made-up LiDAR driver were killed with SIGKILL just before `lidar_check_node` started: in 6 of 20
  rounds no program got anything from this driver any more, not after 2 minutes, nor after the receiving node was started again. Only the driver's restart is left then; until then the robot stands, as there are no tracks. Ended by SIGINT it
  happened in none of 56 rounds, and with `FASTDDS_BUILTIN_TRANSPORTS=UDPv4` in none of 57 with SIGKILL. When `lidar_check_node` alone was killed, 180 times, it always got its clouds again, after 5.6 s at the latest.
- Cyclone DDS (Humble only, 10 restarts) needed 0.35 s after a kill.
- Until the first tracks arrive, a program knows nothing about people: treat it
  like an outage, not like an empty scene.
