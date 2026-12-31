//! Run-time health of the tracking pipeline.
//!
//! Every LiDAR frame the engine emits carries a [`FrameHealth`]: a status
//! (`ok`, `degraded` or `failed`), the faults behind it, and the numbers the
//! faults are decided on, so a consumer (a planner, a supervisor, the ROS 2
//! node's `/diagnostics`) can tell when the tracks should not be trusted
//! without re-deriving it from the tracks themselves.
//!
//! The faults are decided per frame from what happened since the previous
//! LiDAR frame:
//!
//! | fault | status | meaning |
//! | --- | --- | --- |
//! | `scan_gap` | degraded / failed | event time since the previous scan above `max_scan_gap_ns` / `failed_scan_gap_ns` (sensor or detector stalled) |
//! | `high_latency` | degraded | arrival time minus event time above `max_latency_ns` (the output is stale) |
//! | `all_tracks_missed` | degraded | for `all_missed_scans` scans in a row, none of at least `all_missed_min_tracks` established tracks got a detection (detector dropout, or an ego-pose jump that moved every detection) |
//! | `tracks_missed` | degraded | over the last `rate_window_scans` scans, the tracks seen within the last 0.5 s got a detection less often than `min_hit_rate` (or, if the detector often misses people, clearly less often than usual), for 3 scans in a row and 0.2 s (part of the detections missing, or moved away from the tracks) |
//! | `unmatched_detections` | degraded | over the same scans, more than `max_unmatched_share` of the detections, and 2 more, belong to no established track, for 7 scans in a row and 0.6 s (people who walk into view are new too, but not for long) (false detections, noisy positions, an ego-pose jump) |
//! | `blind_sector` | degraded | in 90 degrees around the LiDAR nothing is detected for 0.5 s, although at least `blind_sector_min_tracks` tracks that were detected in most scans were seen there within the last second (part of the view covered or lost); stays until something is detected there, at most `blind_sector_hold_ns` |
//! | `repeated_detections` | degraded | `repeated_scans` scans in a row carry exactly the same detections (a detector that repeats its last output) |
//! | `scan_rate_drop` | degraded | the last 5 scans came more than `max_period_ratio` times slower than usual (scans dropped now and then) |
//! | `pose_jump` | degraded | the ego pose is more than `pose_jump_m` or `pose_jump_deg` away from where its previous motion leads |
//! | `pose_frozen` | degraded | the ego pose is exactly the same for `frozen_pose_scans` scans although the robot was moving just before |
//! | `heading_error` | degraded | the ego heading was off, and the tracks were turned with it ([`crate::EngineConfig::follow_heading_errors`]), at least `heading_errors_per_minute` times within the last minute (localization that is slow or late, wrong time stamps) |
//! | `pose_delay` | degraded | the ego poses are later or earlier than the scans by more than `max_pose_delay_ms` (wrong time stamps, latency that is not accounted for), judged by which delay lets the tracks move most evenly |
//! | `position_std_too_small` | degraded | for a class, more than `max_refused_share` of the detections within 5 minutes were refused by the association gate although a track of the class right next to them got nothing: they scatter more than their covariance says, and the objects change their ids ([`FrameHealth::understated_position_std`] names the class and the standard deviation it needs) |
//! | `position_std_too_large` | degraded | for a class, the detections claim a position standard deviation more than `max_position_std_ratio` times what their spread around an even motion, and 0.15 m for errors that do not show in it, account for: objects next to each other are mixed up and the reported covariance is far too large ([`FrameHealth::overstated_position_std`] names the class and a standard deviation that is enough) |
//! | `camera_pitch` | degraded | for 2 s, the camera looks further up or down than the setup says by more than `max_camera_angle_rad`: distances are wrong ([`FrameHealth::camera_pitch`]) |
//! | `camera_yaw` | degraded | people seen by two cameras are in different directions by more than `max_camera_angle_rad`: one of the two is turned against the setup ([`FrameHealth::camera_yaw`]) |
//! | `camera_height` | degraded | for 4 s, the camera is higher or lower than the setup says by more than `max_camera_height_error_m`: distances are wrong ([`FrameHealth::camera_height`]) |
//! | `camera_time_offset` | degraded | the time stamps of two cameras are apart by more than `max_camera_time_offset_s` for the same moment: people are misplaced while the robot turns ([`FrameHealth::camera_time_offset`]) |
//! | `camera_no_position` | degraded | most people near the camera get no position: its height, its frame or the ground is not where the setup says ([`FrameHealth::unplaced_people`]) |
//! | `filter_inconsistent` | degraded | moving average of the scans' mean NIS above `max_nis_average`: the measurement or motion noise is larger than configured, so the reported covariance is too small |
//! | `detections_rejected` | degraded | single detections were invalid and left out; the rest of the batch was used |
//! | `batch_rejected` | degraded | a batch was invalid (non-finite values, bad covariance, ...) and skipped |
//! | `batches_dropped` | degraded | batches arrived too late for the reorder window, were duplicates, or overflowed the buffer |
//! | `time_outlier` | degraded | a batch was dropped because its time stamp jumped and the next one's did not |
//! | `transform_unavailable` | degraded | a batch had no ego pose or calibration transform and was skipped |
//! | `track_failure` | degraded | a track's filter failed numerically and the track was removed |
//! | `timeline_reset` | degraded | the event time jumped back (log restarted, simulator reset, clock jump); every track was dropped and tracking restarted |
//!
//! Faults only describe the pipeline; they never change the tracking.

use std::collections::{BTreeMap, VecDeque};

use nalgebra::Vector3;
use robot_perception_core::RigidTransform3D;
use serde::{Deserialize, Serialize};

use crate::camera_angle::{CameraAngle, CameraComparison};
use crate::camera_height::CameraHeight;
use crate::camera_place::{UnplacedMonitor, UnplacedPeople};
use crate::camera_time::CameraTimeOffset;
use crate::error::{EngineError, EngineResult};
use crate::gaps::{DetectionGaps, GapMonitor};
use crate::pose_delay::PoseDelayMonitor;
use crate::pose_jump::{PoseLimits, PoseMonitor};
use crate::refusals::{ClassAssociations, RefusalMonitor, UnderstatedPositionStd};
use crate::spread::{OverstatedPositionStd, SpreadMonitor, TakenDetection};

/// Thresholds of [`FrameHealth`]'s faults. See the module documentation.
#[derive(Debug, Clone, PartialEq)]
pub struct HealthConfig {
    /// `scan_gap` (degraded) above this event-time gap between scans (ns).
    pub max_scan_gap_ns: i64,
    /// `scan_gap` (failed) above this gap (ns).
    pub failed_scan_gap_ns: i64,
    /// `high_latency` above this arrival delay (ns).
    pub max_latency_ns: i64,
    /// `all_tracks_missed` after this many scans in a row.
    pub all_missed_scans: u32,
    /// ... with at least this many established (non-tentative) tracks.
    pub all_missed_min_tracks: usize,
    /// `filter_inconsistent` above this moving average of the mean NIS (the
    /// expectation is 3 for a consistent filter).
    pub max_nis_average: f64,
    /// Weight of the newest scan in the NIS moving average, in `(0, 1]`.
    pub nis_alpha: f64,
    /// Scans pooled for `tracks_missed` and `unmatched_detections`, at up to
    /// 10 Hz. A faster LiDAR pools the scans of the same time.
    pub rate_window_scans: usize,
    /// ... which need at least this many tracks or detections in total.
    pub rate_min_samples: usize,
    /// `tracks_missed` below this share of recently seen tracks that get a
    /// detection for 3 scans in a row; 0 disables. With a detector that
    /// usually misses many people, the limit is 0.7 times the usual share, but
    /// at least 0.8 times this value.
    pub min_hit_rate: f64,
    /// `unmatched_detections` above this share (and 2 detections more) for 7
    /// scans in a row; 1 disables.
    pub max_unmatched_share: f64,
    /// `blind_sector` when at least this many reliably seen tracks are lost in
    /// a direction without any detection; 0 disables.
    pub blind_sector_min_tracks: usize,
    /// `blind_sector` ends this long after the last of these tracks was lost,
    /// as they may have left. 0: not before something is detected there, and
    /// also when nothing is detected in any direction.
    pub blind_sector_hold_ns: i64,
    /// With `blind_sector_hold_ns` 0: this direction (degrees to the left of
    /// the LiDAR's x axis) is blind from the start, as it was when a run
    /// before this one ended.
    pub blind_sector_start_deg: Option<f64>,
    /// `heading_error` from this many heading errors within a minute; 0
    /// disables.
    pub heading_errors_per_minute: usize,
    /// `pose_delay` when the ego poses are later or earlier than the scans by
    /// more than this (ms), beyond twice the estimate's standard deviation; 0
    /// disables.
    pub max_pose_delay_ms: f64,
    /// `position_std_too_small` when more than this share of a class'
    /// detections is refused next to a free track of the class; 1 disables.
    pub max_refused_share: f64,
    /// `position_std_too_large` when a class claims more than this many times
    /// the position error found; 0 disables.
    pub max_position_std_ratio: f64,
    /// `camera_pitch` and `camera_yaw` when a camera is turned against the
    /// setup by more than this (rad), beyond twice the estimate's standard
    /// deviation, the pitch for 2 s; 0 disables.
    pub max_camera_angle_rad: f64,
    /// `camera_height` when a camera is higher or lower than the setup says by
    /// more than this (m), beyond twice the estimate's standard deviation, for
    /// 4 s; 0 disables.
    pub max_camera_height_error_m: f64,
    /// `camera_time_offset` when the time stamps of two cameras are apart by
    /// more than this (s), beyond twice the uncertainty. 0 disables it.
    pub max_camera_time_offset_s: f64,
    /// `repeated_detections` after this many identical scans in a row; 0
    /// disables (a noise-free simulation repeats itself legitimately).
    pub repeated_scans: u32,
    /// `scan_rate_drop` above this ratio of the recent to the usual scan
    /// period.
    pub max_period_ratio: f64,
    /// `pose_jump` above this distance from the extrapolated pose (m).
    pub pose_jump_m: f64,
    /// ... or this angle (degrees).
    pub pose_jump_deg: f64,
    /// `pose_frozen` after this many scans with the same pose; 0 disables.
    pub frozen_pose_scans: u32,
    /// ... when the robot moved at least this fast before (m/s).
    pub frozen_pose_min_speed_mps: f64,
}

impl Default for HealthConfig {
    fn default() -> Self {
        HealthConfig {
            max_scan_gap_ns: 500_000_000,
            failed_scan_gap_ns: 2_000_000_000,
            max_latency_ns: 500_000_000,
            all_missed_scans: 3,
            all_missed_min_tracks: 2,
            max_nis_average: 12.0,
            nis_alpha: 0.1,
            rate_window_scans: 5,
            rate_min_samples: 15,
            min_hit_rate: 0.5,
            max_unmatched_share: 0.15,
            blind_sector_min_tracks: 3,
            blind_sector_hold_ns: 5_000_000_000,
            blind_sector_start_deg: None,
            heading_errors_per_minute: 3,
            max_pose_delay_ms: 50.0,
            max_refused_share: 0.002,
            max_position_std_ratio: 4.0,
            max_camera_angle_rad: 0.02,
            max_camera_height_error_m: 0.2,
            max_camera_time_offset_s: 0.03,
            repeated_scans: 3,
            max_period_ratio: 1.5,
            pose_jump_m: 0.5,
            pose_jump_deg: 8.0,
            frozen_pose_scans: 3,
            frozen_pose_min_speed_mps: 0.5,
        }
    }
}

impl HealthConfig {
    pub(crate) fn pose_limits(&self) -> PoseLimits {
        PoseLimits {
            jump_m: self.pose_jump_m,
            jump_deg: self.pose_jump_deg,
        }
    }

    /// Validates the thresholds.
    pub fn validate(&self) -> EngineResult<()> {
        if self.blind_sector_hold_ns < 0 {
            return Err(EngineError::config(
                "health: blind_sector_hold_ns must not be negative",
            ));
        }
        if self
            .blind_sector_start_deg
            .is_some_and(|deg| !deg.is_finite() || self.blind_sector_hold_ns != 0)
        {
            return Err(EngineError::config(
                "health: blind_sector_start_deg must be finite and needs blind_sector_hold_ns 0",
            ));
        }
        if self.max_scan_gap_ns <= 0 || self.failed_scan_gap_ns < self.max_scan_gap_ns {
            return Err(EngineError::config(
                "health: need 0 < max_scan_gap_ns <= failed_scan_gap_ns",
            ));
        }
        if !(self.max_pose_delay_ms >= 0.0 && self.max_pose_delay_ms.is_finite()) {
            return Err(EngineError::config(
                "health: max_pose_delay_ms must be >= 0",
            ));
        }
        if self.max_latency_ns <= 0 {
            return Err(EngineError::config("health: max_latency_ns must be > 0"));
        }
        if self.all_missed_scans == 0 || self.all_missed_min_tracks == 0 {
            return Err(EngineError::config(
                "health: all_missed_scans and all_missed_min_tracks must be > 0",
            ));
        }
        if !(self.max_nis_average.is_finite() && self.max_nis_average > 0.0) {
            return Err(EngineError::config(
                "health: max_nis_average must be finite and > 0",
            ));
        }
        if !(self.nis_alpha > 0.0 && self.nis_alpha <= 1.0) {
            return Err(EngineError::config("health: nis_alpha must be in (0, 1]"));
        }
        let share = |v: f64| (0.0..=1.0).contains(&v);
        if self.rate_window_scans == 0
            || self.rate_min_samples == 0
            || !share(self.min_hit_rate)
            || !share(self.max_unmatched_share)
            || !share(self.max_refused_share)
        {
            return Err(EngineError::config(
                "health: rate_window_scans and rate_min_samples must be > 0, \
                 min_hit_rate, max_unmatched_share and max_refused_share in [0, 1]",
            ));
        }
        if !(self.max_position_std_ratio.is_finite() && self.max_position_std_ratio >= 0.0) {
            return Err(EngineError::config(
                "health: max_position_std_ratio must be finite and >= 0",
            ));
        }
        if !(self.max_camera_angle_rad.is_finite() && self.max_camera_angle_rad >= 0.0) {
            return Err(EngineError::config(
                "health: max_camera_angle_rad must be finite and >= 0",
            ));
        }
        if !(self.max_camera_height_error_m.is_finite() && self.max_camera_height_error_m >= 0.0) {
            return Err(EngineError::config(
                "health: max_camera_height_error_m must be finite and >= 0",
            ));
        }
        if !(self.max_camera_time_offset_s.is_finite() && self.max_camera_time_offset_s >= 0.0) {
            return Err(EngineError::config(
                "health: max_camera_time_offset_s must be finite and >= 0",
            ));
        }
        let positive = |v: f64| v.is_finite() && v > 0.0;
        if !(positive(self.max_period_ratio)
            && positive(self.pose_jump_m)
            && positive(self.pose_jump_deg)
            && positive(self.frozen_pose_min_speed_mps))
        {
            return Err(EngineError::config(
                "health: max_period_ratio, pose_jump_m, pose_jump_deg and \
                 frozen_pose_min_speed_mps must be finite and > 0",
            ));
        }
        Ok(())
    }
}

/// Overall status of a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HealthStatus {
    /// No fault.
    Ok,
    /// The tracks are usable with care: something was skipped, late or
    /// inconsistent.
    Degraded,
    /// The tracks should not be relied on.
    Failed,
}

impl HealthStatus {
    /// Stable lowercase name.
    pub const fn as_str(self) -> &'static str {
        match self {
            HealthStatus::Ok => "ok",
            HealthStatus::Degraded => "degraded",
            HealthStatus::Failed => "failed",
        }
    }
}

/// Events counted since the previous LiDAR frame.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthEvents {
    /// Invalid detections left out of otherwise valid batches.
    #[serde(default)]
    pub rejected_detections: u64,
    /// Batches rejected as invalid.
    pub rejected_batches: u64,
    /// Batches dropped by the reorder buffer (late, duplicate, overflow).
    pub dropped_batches: u64,
    /// Batches dropped because only their time stamp jumped.
    #[serde(default)]
    pub time_outliers: u64,
    /// Batches skipped for a missing transform.
    pub transform_unavailable: u64,
    /// Tracks removed after a filter failure.
    pub failed_tracks: u64,
    /// Tracks re-acquired after coasting.
    pub reacquired_tracks: u64,
    /// Tracks whose speed was clamped.
    pub speed_clamped_tracks: u64,
    /// Timeline resets.
    pub timeline_resets: u64,
}

/// Health of one LiDAR frame. See the module documentation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrameHealth {
    /// Worst status over `faults`; `ok` without faults.
    pub status: HealthStatus,
    /// Fault codes, in a fixed order.
    pub faults: Vec<String>,
    /// Number of timeline resets so far (see `timeline_reset`).
    pub epoch: u64,
    /// Arrival time minus event time of the scan (ns); `None` when the scan
    /// was processed by a final flush.
    pub latency_ns: Option<i64>,
    /// Event time since the previous scan (ns); `None` for the first scan
    /// (of an epoch).
    pub scan_gap_ns: Option<i64>,
    /// Detections in the scan.
    pub detections: usize,
    /// Established (confirmed or lost) tracks before the scan.
    pub established_tracks: usize,
    /// ... of which got a detection in the scan.
    pub updated_established_tracks: usize,
    /// Scans in a row in which no established track got a detection.
    pub all_missed_streak: u32,
    /// Share of the recently seen tracks that got a detection, over the last
    /// scans (`tracks_missed`); `None` with too few tracks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hit_rate: Option<f64>,
    /// Share of the detections that belong to no established track, over the
    /// last scans (`unmatched_detections`); `None` with too few detections.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unmatched_share: Option<f64>,
    /// Direction in which the LiDAR sees nothing any more (`blind_sector`):
    /// degrees from its x axis, counterclockwise seen from above.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blind_direction_deg: Option<f64>,
    /// The ego heading was off at this scan: the angle by which the tracks
    /// were turned with it (degrees, positive to the left).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heading_error_deg: Option<f64>,
    /// Heading errors within the last minute; several scans in a row are one.
    #[serde(default)]
    pub heading_errors: usize,
    /// How much later than the scans the ego poses seem to be (ms, negative:
    /// earlier): the delay without which the tracks would move most evenly.
    /// `None` until the robot turned or changed its speed often enough near
    /// tracked objects.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pose_delay_ms: Option<f64>,
    /// Standard deviation of `pose_delay_ms` (ms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pose_delay_std_ms: Option<f64>,
    /// The delay this scan's pose was corrected by (ms), with
    /// [`crate::EngineConfig::follow_pose_delay`]. `pose_delay` stays raised:
    /// the poses are still late.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pose_delay_corrected_ms: Option<f64>,
    /// Classes whose detections scatter more than their covariance says
    /// (`position_std_too_small`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub understated_position_std: Vec<UnderstatedPositionStd>,
    /// Classes whose detections scatter far less than their covariance says
    /// (`position_std_too_large`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub overstated_position_std: Vec<OverstatedPositionStd>,
    /// `camera_only`: how far this frame's camera seems to look down or up
    /// compared with the setup, from at least 8 people seen whole.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera_pitch: Option<CameraAngle>,
    /// `camera_only`: how far it seems turned against each camera that sees
    /// some of the same people.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub camera_yaw: Vec<CameraAngle>,
    /// `camera_only`: the cameras for which `camera_yaw` is not sure yet, and
    /// how many people it still takes. Cameras that see nobody together may
    /// stay here for good, as different people look alike by chance.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub camera_yaw_pending: Vec<CameraComparison>,
    /// `camera_only`: how high this frame's camera is, from at least 8 people
    /// seen whole at different distances.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera_height: Option<CameraHeight>,
    /// `camera_only`: by how much the time stamps of this camera are off from
    /// those of others, from people whom both see while the robot turns.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub camera_time_offset: Vec<CameraTimeOffset>,
    /// `camera_only`: most people near this frame's camera get no position
    /// (`camera_no_position`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unplaced_people: Option<UnplacedPeople>,
    /// How often the detections of tracked objects pause, by class and
    /// distance, over the last 5 minutes. No fault: some detectors always miss far objects.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub detection_gaps: Vec<DetectionGaps>,
    /// Mean NIS of this scan's updates.
    pub scan_nis: Option<f64>,
    /// Moving average of `scan_nis` over scans.
    pub nis_average: Option<f64>,
    /// With adaptive measurement noise: the sensor's current scales on its
    /// detection covariances, `[horizontal, vertical]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noise_scale: Option<[f64; 2]>,
    /// Events since the previous LiDAR frame.
    pub events: HealthEvents,
}

/// Where an established track is, seen from the LiDAR.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Sighting {
    pub track_id: u64,
    pub bearing_deg: f64,
    /// Time since its last detection; 0 when detected in this scan.
    pub age_ns: i64,
}

/// What the engine knows about one processed scan.
#[derive(Debug, Clone)]
pub(crate) struct ScanFacts {
    pub event_ns: i64,
    pub latency_ns: Option<i64>,
    pub detections: usize,
    pub established_tracks: usize,
    pub updated_established_tracks: usize,
    /// Established tracks seen within [`RECENT_TRACK_NS`] before the scan.
    pub recent_tracks: usize,
    /// ... of which got a detection.
    pub updated_recent_tracks: usize,
    /// Detections strong enough to start a track ...
    pub strong_detections: usize,
    /// ... of which belong to no established track.
    pub unmatched_strong_detections: usize,
    /// Directions of the detections from the LiDAR (degrees, see
    /// [`FrameHealth::blind_direction_deg`]).
    pub detection_bearings: Vec<f64>,
    /// The tracks that were established before the scan.
    pub sightings: Vec<Sighting>,
    /// Detection positions as received.
    pub positions: Vec<Vector3<f64>>,
    /// Sensor pose used for the scan, before any correction; `None` without
    /// ego poses.
    pub pose: Option<RigidTransform3D>,
    /// Detections that belong to a track: its id, their class and the position
    /// seen from the sensor.
    pub tracked: Vec<(u64, Option<u32>, Vector3<f64>)>,
    /// What the association did with the detections of each class.
    pub associations: BTreeMap<Option<u32>, ClassAssociations>,
    /// The detections that tracks took, in the tracking frame.
    pub taken: Vec<TakenDetection>,
    /// Turn of the tracks with an error of the ego heading (degrees).
    pub heading_shift_deg: Option<f64>,
    pub corrected_delay_ms: Option<f64>,
    pub scan_nis: Option<f64>,
    pub noise_scale: Option<[f64; 2]>,
    pub camera_pitch: Option<CameraAngle>,
    pub camera_yaw: Vec<CameraAngle>,
    pub camera_yaw_pending: Vec<CameraComparison>,
    pub camera_height: Option<CameraHeight>,
    pub camera_time_offset: Vec<CameraTimeOffset>,
    /// People near the camera in this image.
    pub near_people: Option<UnplacedPeople>,
}

/// Accumulates events between frames and decides each frame's health.
#[derive(Debug, Clone)]
pub(crate) struct HealthMonitor {
    config: HealthConfig,
    epoch: u64,
    last_scan_ns: Option<i64>,
    all_missed_streak: u32,
    nis_average: Option<f64>,
    pending: HealthEvents,
    rates: RateMonitor,
    sectors: SectorMonitor,
    repeated: RepeatMonitor,
    periods: PeriodMonitor,
    pose: PoseMonitor,
    heading: HeadingMonitor,
    delay: PoseDelayMonitor,
    /// The delay that the engine corrects has ended.
    delay_refuted: bool,
    refusals: RefusalMonitor,
    spread: SpreadMonitor,
    gaps: GapMonitor,
    unplaced: UnplacedMonitor,
    pitch_off: Lasting,
    height_off: Lasting,
}

/// The camera's height has to be off for this long: as more people come, a wrong
/// first impression goes away, a wrong setup does not.
const HEIGHT_OFF_NS: i64 = 4_000_000_000;
/// The same for its pitch, which the robot changes, too, when it brakes.
const PITCH_OFF_NS: i64 = 2_000_000_000;

/// Something that has to last before it is a fault.
#[derive(Debug, Clone, Copy, Default)]
struct Lasting {
    since: Option<i64>,
}

impl Lasting {
    /// Whether it is a fault now, and whether it may become one.
    fn update(&mut self, now: i64, off: bool, needed_ns: i64) -> (bool, bool) {
        self.since = off.then(|| self.since.unwrap_or(now));
        let fault = self.since.is_some_and(|since| now - since >= needed_ns);
        (fault, off && !fault)
    }
}

/// A track counts for `tracks_missed` while its last detection is at most
/// this old: people who left or are hidden for longer do not.
pub(crate) const RECENT_TRACK_NS: i64 = 500_000_000;
/// Scans with established tracks before the rates are judged: at the start
/// nearly every detection is new.
const RATE_WARM_UP_SCANS: u32 = 10;
/// Detections without an established track allowed on top of
/// `max_unmatched_share`, for when few people are in view.
const UNMATCHED_SPARE: f64 = 2.0;
/// Scans in a row above the limit before `unmatched_detections`: a group that
/// walks into view exceeds it too, but only until its tracks are established.
const UNMATCHED_SCANS: u32 = 7;
/// Scans in a row below the limit before `tracks_missed`.
const MISSED_SCANS: u32 = 3;
/// The numbers of scans of the rates are meant at this scan period. A faster
/// LiDAR needs more scans, for the same time: a detector that loses people for
/// a quarter of a second would be reported at 20 Hz and not at 10 Hz. A slower
/// one keeps the number of scans.
const RATE_PERIOD_NS: i64 = 100_000_000;
/// Allowance for the jitter of the time stamps.
const RATE_SLACK_NS: i64 = 40_000_000;

/// Some detectors miss people all the time. `tracks_missed` needs a hit rate
/// below this share of the usual one ...
const USUAL_HIT_SHARE: f64 = 0.7;
/// ... but one below this share of `min_hit_rate` is always too low.
const LOWEST_HIT_LIMIT: f64 = 0.8;
/// Time over which the usual hit rate is averaged.
const USUAL_HIT_NS: f64 = 10.0e9;

/// Moving average of the hit rate while it is not too low, so that a lasting
/// fault does not become the usual state.
#[derive(Debug, Clone, Copy, Default)]
struct UsualHitRate {
    average: Option<f64>,
    samples: u32,
    last_ns: i64,
}

impl UsualHitRate {
    /// Whether `hit` is too low.
    fn update(&mut self, now: i64, hit: Option<f64>, min_hit_rate: f64) -> bool {
        let gap_ns = now - std::mem::replace(&mut self.last_ns, now);
        let Some(hit) = hit else { return false };
        let limit = self.average.map_or(min_hit_rate, |usual| {
            (USUAL_HIT_SHARE * usual)
                .max(LOWEST_HIT_LIMIT * min_hit_rate)
                .min(min_hit_rate)
        });
        if hit < limit {
            return true;
        }
        self.samples = self.samples.saturating_add(1);
        let average = self.average.unwrap_or(hit);
        let weight = (gap_ns as f64 / USUAL_HIT_NS).max(1.0 / f64::from(self.samples));
        self.average = Some(average + weight.min(1.0) * (hit - average));
        false
    }
}

/// Consecutive scans in which a condition held.
#[derive(Debug, Clone, Copy, Default)]
struct Streak {
    scans: u32,
    since_ns: i64,
}

impl Streak {
    /// Whether it held for `scans` scans, and as long as they take at
    /// [`RATE_PERIOD_NS`].
    fn update(&mut self, now: i64, holds: bool, scans: u32) -> bool {
        if !holds {
            *self = Streak::default();
            return false;
        }
        if self.scans == 0 {
            self.since_ns = now;
        }
        self.scans = self.scans.saturating_add(1);
        let time = i64::from(scans.saturating_sub(1)) * RATE_PERIOD_NS - RATE_SLACK_NS;
        self.scans >= scans && now - self.since_ns >= time
    }
}

/// The rates over the last scans; `None` with too few tracks or detections.
#[derive(Debug, Clone, Copy, Default)]
struct Rates {
    hit: Option<f64>,
    unmatched: Option<f64>,
    tracks_missed: bool,
    too_many_unmatched: bool,
}

/// Hit rate and unmatched share over the last scans.
#[derive(Debug, Clone, Default)]
struct RateMonitor {
    with_tracks: Streak,
    /// Per scan: time; recent tracks, updated, strong detections, unmatched.
    window: VecDeque<(i64, [usize; 4])>,
    /// Scans in a row with a low hit rate, and with a high unmatched share.
    low_hits: Streak,
    usual_hits: UsualHitRate,
    high_unmatched: Streak,
}

impl RateMonitor {
    fn update(&mut self, c: &HealthConfig, facts: &ScanFacts) -> Rates {
        if facts.established_tracks == 0 {
            *self = RateMonitor::default();
            return Rates::default();
        }
        let now = facts.event_ns;
        if !self.with_tracks.update(now, true, RATE_WARM_UP_SCANS + 1) {
            return Rates::default();
        }
        self.window.push_back((
            now,
            [
                facts.recent_tracks,
                facts.updated_recent_tracks,
                facts.strong_detections,
                facts.unmatched_strong_detections,
            ],
        ));
        let scans = c.rate_window_scans;
        let time = (scans as i64 - 1).saturating_mul(RATE_PERIOD_NS) + RATE_SLACK_NS;
        while self.window.len() > scans && self.window.front().is_some_and(|(t, _)| now - t > time)
        {
            self.window.pop_front();
        }
        // With more scans in the window, a person counts more often.
        let factor = (self.window.len() as f64 / scans as f64).max(1.0);
        let total = |k: usize| self.window.iter().map(|(_, scan)| scan[k]).sum::<usize>() as f64;
        let share = |part: f64, whole: f64| {
            (whole >= factor * c.rate_min_samples as f64).then_some(part / whole)
        };
        let hit = share(total(1), total(0));
        let unmatched = share(total(3), total(2));
        let above_spare = share(total(3) - factor * UNMATCHED_SPARE, total(2));
        let few_hits = self.usual_hits.update(now, hit, c.min_hit_rate);
        let many_unmatched = above_spare.is_some_and(|s| s > c.max_unmatched_share);
        Rates {
            hit,
            unmatched,
            tracks_missed: self.low_hits.update(now, few_hits, MISSED_SCANS),
            too_many_unmatched: self
                .high_unmatched
                .update(now, many_unmatched, UNMATCHED_SCANS),
        }
    }
}

/// One of the overlapping directions [`SectorMonitor`] watches.
#[derive(Debug, Clone, Copy, Default)]
struct Sector {
    /// While it is blind.
    seen_again: Seen,
    /// Scans in a row without a detection.
    empty_scans: u32,
    last_detection_ns: Option<i64>,
    /// Last scan in which it was found blind.
    blind_ns: Option<i64>,
}

/// Directions in which detections stopped although people were there.
#[derive(Debug, Clone, Default)]
struct SectorMonitor {
    sectors: [Sector; Self::COUNT],
    /// Per track: moving share of the scans with a detection, as of its last
    /// detection, and the scans missed since.
    seen: BTreeMap<u64, (f64, i32)>,
    /// For each of the last scans that came after a gap: its time, and by how
    /// much the gap was longer than [`Self::GAP_NS`].
    gaps: VecDeque<(i64, i64)>,
    last_scan_ns: Option<i64>,
    /// Middles of the directions that are blind now (degrees).
    blind: Vec<f64>,
    /// The direction that was reported last.
    reported: Option<f64>,
    /// The middle of all of them, unless they are all around.
    middle: Option<f64>,
    /// Whether somebody is in that middle.
    middle_seen: Seen,
}

/// Scans with a detection where nothing was seen before, less those without.
/// A single one may be false, and people are missed now and then.
#[derive(Debug, Clone, Copy, Default)]
struct Seen {
    scans: u32,
    since_ns: i64,
}

impl Seen {
    const SCANS: u32 = 3;
    const NS: i64 = 300_000_000;

    /// Whether it has lasted long enough.
    fn update(&mut self, now: i64, detected: bool) -> bool {
        if !detected {
            self.scans = self.scans.saturating_sub(1);
            return false;
        }
        if self.scans == 0 {
            self.since_ns = now;
        }
        self.scans = self.scans.saturating_add(1);
        self.scans >= Self::SCANS && now - self.since_ns >= Self::NS
    }
}

impl SectorMonitor {
    const COUNT: usize = 24;
    const HALF_WIDTH_DEG: f64 = 45.0;
    /// With `blind_sector_hold_ns` 0, only a detection this close to the
    /// middle ends it.
    const SEES_AGAIN_DEG: f64 = 30.0;
    const EMPTY_SCANS: u32 = 3;
    const EMPTY_NS: i64 = 450_000_000;
    /// Lost tracks count while their last detection is at most this old ...
    const TRACK_NS: i64 = 1_000_000_000;
    /// ... and if they were detected in at least this share of the scans
    /// before: others come and go without a fault.
    const MIN_SEEN: f64 = 0.8;
    const SEEN_ALPHA: f64 = 0.2;

    /// Longer ones without a scan do not make a lost track old.
    const GAP_NS: i64 = 200_000_000;
    /// Length of the mean of the blind directions from which on they have a
    /// middle; 0.64 for one half.
    const MIN_MEAN: f64 = 0.3;

    /// As if `direction_deg` had been found blind, and nothing else were known.
    fn starting(direction_deg: Option<f64>) -> Self {
        let mut monitor = Self::default();
        if let Some(direction) = direction_deg {
            let step = 360.0 / Self::COUNT as f64;
            let nearest = (direction.rem_euclid(360.0) / step).round() as usize % Self::COUNT;
            monitor.sectors[nearest].blind_ns = Some(0);
            monitor.middle = Some(direction);
            monitor.reported = Some(direction);
        }
        monitor
    }

    /// The middle of the blind directions, if any.
    fn update(&mut self, c: &HealthConfig, facts: &ScanFacts) -> Option<f64> {
        let hold = c.blind_sector_hold_ns;
        let now = facts.event_ns;
        if let Some(last) = self.last_scan_ns.replace(now) {
            if hold == 0 && now - last > Self::GAP_NS {
                self.gaps.push_back((now, now - last - Self::GAP_NS));
                if self.gaps.len() > 100 {
                    self.gaps.pop_front();
                }
            }
        }
        let lost = self.lost_bearings(now, &facts.sightings);
        self.blind.clear();
        // Nothing detected at all is not about a direction (`all_tracks_missed`).
        // But whoever waits until something is seen has to do so then, too.
        let nothing = facts.detection_bearings.is_empty();
        if c.blind_sector_min_tracks == 0 || (nothing && hold > 0) {
            return None;
        }
        // Somebody in the middle of all that was blind shows that the cover is
        // gone; there may be nobody in some of the directions.
        let near = |b: &f64| {
            self.middle
                .is_some_and(|m| wrap_deg(b - m).abs() <= Self::SEES_AGAIN_DEG)
        };
        let detected = facts.detection_bearings.iter().any(near);
        if hold == 0 && self.middle_seen.update(now, detected) {
            for sector in &mut self.sectors {
                sector.blind_ns = None;
            }
        }
        let mut sum = (0.0, 0.0);
        for (k, sector) in self.sectors.iter_mut().enumerate() {
            let center = k as f64 * 360.0 / Self::COUNT as f64;
            let within = |bearings: &[f64], half_width_deg: f64| {
                let near = |b: &&f64| wrap_deg(**b - center).abs() <= half_width_deg;
                bearings.iter().filter(near).count()
            };
            let count = |bearings: &[f64]| within(bearings, Self::HALF_WIDTH_DEG);
            // Somebody at the edge of a cover does not show that it is gone.
            let still_blind = hold == 0 && sector.blind_ns.is_some() && {
                let detected = within(&facts.detection_bearings, Self::SEES_AGAIN_DEG) > 0;
                !sector.seen_again.update(now, detected)
            };
            if count(&facts.detection_bearings) > 0 && !still_blind {
                *sector = Sector {
                    last_detection_ns: Some(now),
                    ..Sector::default()
                };
                continue;
            }
            sector.empty_scans = sector.empty_scans.saturating_add(1);
            if sector.empty_scans >= Self::EMPTY_SCANS
                && sector
                    .last_detection_ns
                    .is_some_and(|last| now - last >= Self::EMPTY_NS)
                && count(&lost) >= c.blind_sector_min_tracks
            {
                sector.blind_ns = Some(now);
            }
            if sector
                .blind_ns
                .is_some_and(|t| hold == 0 || now - t <= hold)
            {
                self.blind.push(center);
                sum.0 += center.to_radians().cos();
                sum.1 += center.to_radians().sin();
            }
        }
        let middle = (!self.blind.is_empty()).then(|| sum.1.atan2(sum.0).to_degrees().round());
        let mean = sum.0.hypot(sum.1) / self.blind.len().max(1) as f64;
        self.reported = middle;
        self.middle = middle.filter(|_| mean >= Self::MIN_MEAN);
        middle
    }

    fn is_blind(&self, bearing_deg: f64) -> bool {
        let near = |center: &f64| wrap_deg(bearing_deg - center).abs() <= Self::HALF_WIDTH_DEG;
        self.blind.iter().any(near)
    }

    /// Directions of the lost tracks that used to be detected reliably.
    fn lost_bearings(&mut self, now: i64, sightings: &[Sighting]) -> Vec<f64> {
        let in_gaps = |age_ns: i64| -> i64 {
            let since = self.gaps.iter().filter(|(end, _)| *end > now - age_ns);
            since.map(|(_, length)| length).sum()
        };
        let mut seen = BTreeMap::new();
        let mut lost = Vec::new();
        for s in sightings {
            let (mut share, mut missed) = self.seen.get(&s.track_id).copied().unwrap_or((0.0, 0));
            if s.age_ns <= 0 {
                let keep = 1.0 - Self::SEEN_ALPHA;
                share = share * keep.powi(missed + 1) + Self::SEEN_ALPHA;
                missed = 0;
            } else {
                missed = missed.saturating_add(1);
                if share >= Self::MIN_SEEN && s.age_ns - in_gaps(s.age_ns) <= Self::TRACK_NS {
                    lost.push(s.bearing_deg);
                }
            }
            seen.insert(s.track_id, (share, missed));
        }
        self.seen = seen;
        lost
    }
}

/// The angle in `[-180, 180)` degrees.
fn wrap_deg(angle: f64) -> f64 {
    (angle + 180.0).rem_euclid(360.0) - 180.0
}

/// Errors of the ego heading over the last minutes.
#[derive(Debug, Clone, Default)]
struct HeadingMonitor {
    errors: VecDeque<HeadingError>,
}

/// One error: scans with a shift, at most [`HeadingMonitor::SAME_NS`] apart.
#[derive(Debug, Clone, Copy)]
struct HeadingError {
    first_ns: i64,
    last_ns: i64,
}

impl HeadingMonitor {
    const MINUTE_NS: i64 = 60_000_000_000;
    const SAME_NS: i64 = 500_000_000;

    /// Number of errors within the last minute.
    fn update(&mut self, now: i64, shifted: bool) -> usize {
        if shifted {
            match self.errors.back_mut() {
                Some(e) if now - e.last_ns <= Self::SAME_NS => e.last_ns = now,
                _ => self.errors.push_back(HeadingError {
                    first_ns: now,
                    last_ns: now,
                }),
            }
        }
        self.errors.retain(|e| e.first_ns > now - Self::MINUTE_NS);
        self.errors.len()
    }
}

/// Scans in a row with exactly the same detections.
#[derive(Debug, Clone, Default)]
struct RepeatMonitor {
    last: Vec<Vector3<f64>>,
    streak: u32,
}

impl RepeatMonitor {
    /// Number of identical scans in a row, this one included.
    fn update(&mut self, positions: Vec<Vector3<f64>>) -> u32 {
        // One detection of a still object may repeat by chance (quantised
        // positions); several do not.
        if positions.len() >= 2 && positions == self.last {
            self.streak = self.streak.saturating_add(1);
        } else {
            self.streak = 1;
        }
        self.last = positions;
        self.streak
    }
}

/// Recent scan period against the usual one.
#[derive(Debug, Clone, Default)]
struct PeriodMonitor {
    gaps: VecDeque<i64>,
}

impl PeriodMonitor {
    const RECENT: usize = 5;
    const HISTORY: usize = 60;

    /// Recent mean over usual (median) period; `None` until both are known.
    fn update(&mut self, gap_ns: i64) -> Option<f64> {
        self.gaps.push_back(gap_ns);
        if self.gaps.len() > Self::HISTORY {
            self.gaps.pop_front();
        }
        let older = self.gaps.len().checked_sub(Self::RECENT)?;
        if older < 2 * Self::RECENT {
            return None;
        }
        let mut usual: Vec<i64> = self.gaps.iter().take(older).copied().collect();
        usual.sort_unstable();
        let usual = usual[older / 2];
        let recent = self.gaps.iter().skip(older).sum::<i64>() as f64 / Self::RECENT as f64;
        (usual > 0).then_some(recent / usual as f64)
    }
}

impl HealthMonitor {
    pub(crate) fn new(config: HealthConfig) -> Self {
        HealthMonitor {
            sectors: SectorMonitor::starting(config.blind_sector_start_deg),
            config,
            epoch: 0,
            last_scan_ns: None,
            all_missed_streak: 0,
            nis_average: None,
            pending: HealthEvents::default(),
            rates: RateMonitor::default(),
            repeated: RepeatMonitor::default(),
            periods: PeriodMonitor::default(),
            pose: PoseMonitor::default(),
            heading: HeadingMonitor::default(),
            delay: PoseDelayMonitor::default(),
            delay_refuted: false,
            refusals: RefusalMonitor::default(),
            spread: SpreadMonitor::default(),
            gaps: GapMonitor::default(),
            unplaced: UnplacedMonitor::default(),
            pitch_off: Lasting::default(),
            height_off: Lasting::default(),
        }
    }

    /// A monitor with the same settings that has seen nothing yet.
    pub(crate) fn for_another_sensor(&self) -> Self {
        let mut monitor = HealthMonitor::new(self.config.clone());
        monitor.epoch = self.epoch;
        monitor
    }

    pub(crate) fn epoch(&self) -> u64 {
        self.epoch
    }

    pub(crate) fn events_mut(&mut self) -> &mut HealthEvents {
        &mut self.pending
    }

    /// A timeline reset: the next scan starts a new epoch with no history.
    pub(crate) fn note_reset(&mut self) {
        self.epoch += 1;
        self.pending.timeline_resets += 1;
        self.last_scan_ns = None;
        self.all_missed_streak = 0;
        self.nis_average = None;
        self.rates = RateMonitor::default();
        // Other times do not take a cover away.
        let blind = self.sectors.reported;
        self.sectors =
            SectorMonitor::starting(blind.filter(|_| self.config.blind_sector_hold_ns == 0));
        self.repeated = RepeatMonitor::default();
        self.periods = PeriodMonitor::default();
        self.pose = PoseMonitor::default();
        self.heading = HeadingMonitor::default();
        self.delay = PoseDelayMonitor::default();
        self.refusals = RefusalMonitor::default();
        self.spread = SpreadMonitor::default();
        self.gaps = GapMonitor::default();
        self.unplaced = UnplacedMonitor::default();
        self.pitch_off = Lasting::default();
        self.height_off = Lasting::default();
    }

    /// Whether the last scan showed that the corrected delay has ended.
    pub(crate) fn take_delay_refuted(&mut self) -> bool {
        std::mem::take(&mut self.delay_refuted)
    }

    /// Whether the last scan found this direction from the LiDAR blind.
    pub(crate) fn is_blind(&self, bearing_deg: f64) -> bool {
        self.sectors.is_blind(bearing_deg)
    }

    pub(crate) fn frame(&mut self, facts: ScanFacts) -> FrameHealth {
        let c = &self.config;
        let unplaced_people = self.unplaced.update(facts.event_ns, facts.near_people);
        let now = facts.event_ns;
        let mut camera_pitch = facts.camera_pitch;
        let off = camera_pitch.is_some_and(|a| a.exceeds(c.max_camera_angle_rad));
        let (pitch_off, suspected) = self.pitch_off.update(now, off, PITCH_OFF_NS);
        if let Some(pitch) = &mut camera_pitch {
            pitch.suspected = suspected;
        }
        let mut camera_height = facts.camera_height;
        let off = camera_height.is_some_and(|h| h.exceeds(c.max_camera_height_error_m));
        let (height_off, suspected) = self.height_off.update(now, off, HEIGHT_OFF_NS);
        if let Some(height) = &mut camera_height {
            height.suspected = suspected;
        }
        let scan_gap_ns = self.last_scan_ns.map(|last| facts.event_ns - last);
        self.last_scan_ns = Some(facts.event_ns);
        if facts.established_tracks >= c.all_missed_min_tracks
            && facts.updated_established_tracks == 0
        {
            self.all_missed_streak = self.all_missed_streak.saturating_add(1);
        } else if facts.updated_established_tracks > 0
            || facts.established_tracks < c.all_missed_min_tracks
        {
            self.all_missed_streak = 0;
        }
        if let Some(nis) = facts.scan_nis {
            self.nis_average = Some(match self.nis_average {
                Some(average) => average + c.nis_alpha * (nis - average),
                None => nis,
            });
        }
        let events = std::mem::take(&mut self.pending);
        let rates = self.rates.update(c, &facts);
        let blind_direction_deg = self.sectors.update(c, &facts);
        // Nobody detected at all, or nobody on one side, is a fault of its own.
        if self.all_missed_streak >= c.all_missed_scans {
            self.gaps.interrupt();
        }
        let established = facts
            .sightings
            .iter()
            .filter(|s| !self.sectors.is_blind(s.bearing_deg))
            .map(|s| s.track_id)
            .collect();
        let detected = facts
            .tracked
            .iter()
            .map(|(id, class_label, position)| (*id, (*class_label, position.xy().norm())))
            .collect();
        let detection_gaps = self.gaps.update(facts.event_ns, &established, &detected);
        let repeated = self.repeated.update(facts.positions);
        // Long gaps are `scan_gap`s.
        let period_ratio = scan_gap_ns
            .filter(|&gap| gap <= c.max_scan_gap_ns)
            .and_then(|gap| self.periods.update(gap));
        let heading_errors = self
            .heading
            .update(facts.event_ns, facts.heading_shift_deg.is_some());
        let heading_error =
            c.heading_errors_per_minute > 0 && heading_errors >= c.heading_errors_per_minute;
        let mut delay = None;
        let (pose_jumped, pose_frozen) = match facts.pose {
            Some(pose) => {
                let change = self.pose.update(c.pose_limits(), facts.event_ns, &pose);
                if change.jump.is_some() {
                    self.delay.interrupt();
                }
                let tracked = facts.tracked.into_iter();
                let positions = tracked.map(|(id, _, position)| (id, position)).collect();
                delay = self.delay.update(facts.event_ns, &pose, positions);
                if facts
                    .corrected_delay_ms
                    .is_some_and(|applied| self.delay.refute(applied))
                {
                    self.delay_refuted = true;
                    delay = None;
                }
                (
                    change.jump.is_some(),
                    c.frozen_pose_scans > 0
                        && change.identical >= c.frozen_pose_scans.max(2)
                        && change.speed_before >= c.frozen_pose_min_speed_mps,
                )
            }
            None => (false, false),
        };

        // A jump moves every detection away from its track.
        let understated_position_std = self.refusals.update(
            facts.event_ns,
            if pose_jumped {
                BTreeMap::new()
            } else {
                facts.associations
            },
            c.max_refused_share,
        );
        if pose_jumped {
            self.spread.interrupt();
        }
        let overstated_position_std =
            self.spread
                .update(facts.event_ns, &facts.taken, c.max_position_std_ratio);

        let mut faults: Vec<(&'static str, HealthStatus)> = Vec::new();
        if let Some(gap) = scan_gap_ns {
            if gap > c.failed_scan_gap_ns {
                faults.push(("scan_gap", HealthStatus::Failed));
            } else if gap > c.max_scan_gap_ns {
                faults.push(("scan_gap", HealthStatus::Degraded));
            }
        }
        if facts
            .latency_ns
            .is_some_and(|latency| latency > c.max_latency_ns)
        {
            faults.push(("high_latency", HealthStatus::Degraded));
        }
        if self.all_missed_streak >= c.all_missed_scans {
            faults.push(("all_tracks_missed", HealthStatus::Degraded));
        }
        for (raised, code) in [
            (rates.tracks_missed, "tracks_missed"),
            (rates.too_many_unmatched, "unmatched_detections"),
            (blind_direction_deg.is_some(), "blind_sector"),
            (
                c.repeated_scans > 0 && repeated >= c.repeated_scans.max(2),
                "repeated_detections",
            ),
            (
                period_ratio.is_some_and(|r| r > c.max_period_ratio),
                "scan_rate_drop",
            ),
            (pose_jumped, "pose_jump"),
            (pose_frozen, "pose_frozen"),
            (heading_error, "heading_error"),
            (
                c.max_pose_delay_ms > 0.0
                    && delay
                        .is_some_and(|d| d.delay_ms.abs() - 2.0 * d.std_ms > c.max_pose_delay_ms),
                "pose_delay",
            ),
            (
                !understated_position_std.is_empty(),
                "position_std_too_small",
            ),
            (
                !overstated_position_std.is_empty(),
                "position_std_too_large",
            ),
            (pitch_off, "camera_pitch"),
            (
                facts
                    .camera_yaw
                    .iter()
                    .any(|a| a.exceeds(c.max_camera_angle_rad)),
                "camera_yaw",
            ),
            (height_off, "camera_height"),
            (
                facts
                    .camera_time_offset
                    .iter()
                    .any(|o| o.exceeds(c.max_camera_time_offset_s)),
                "camera_time_offset",
            ),
            (unplaced_people.is_some(), "camera_no_position"),
        ] {
            if raised {
                faults.push((code, HealthStatus::Degraded));
            }
        }
        if self.nis_average.is_some_and(|nis| nis > c.max_nis_average) {
            faults.push(("filter_inconsistent", HealthStatus::Degraded));
        }
        for (count, code) in [
            (events.rejected_detections, "detections_rejected"),
            (events.rejected_batches, "batch_rejected"),
            (events.dropped_batches, "batches_dropped"),
            (events.time_outliers, "time_outlier"),
            (events.transform_unavailable, "transform_unavailable"),
            (events.failed_tracks, "track_failure"),
            (events.timeline_resets, "timeline_reset"),
        ] {
            if count > 0 {
                faults.push((code, HealthStatus::Degraded));
            }
        }
        let status = faults
            .iter()
            .map(|&(_, status)| status)
            .max()
            .unwrap_or(HealthStatus::Ok);
        FrameHealth {
            status,
            faults: faults.iter().map(|&(code, _)| code.to_string()).collect(),
            epoch: self.epoch,
            latency_ns: facts.latency_ns,
            scan_gap_ns,
            detections: facts.detections,
            established_tracks: facts.established_tracks,
            updated_established_tracks: facts.updated_established_tracks,
            all_missed_streak: self.all_missed_streak,
            hit_rate: rates.hit,
            unmatched_share: rates.unmatched,
            blind_direction_deg,
            heading_error_deg: facts.heading_shift_deg,
            heading_errors,
            pose_delay_ms: delay.map(|d| d.delay_ms),
            pose_delay_std_ms: delay.map(|d| d.std_ms),
            pose_delay_corrected_ms: facts.corrected_delay_ms,
            understated_position_std,
            overstated_position_std,
            camera_pitch,
            camera_yaw: facts.camera_yaw,
            camera_yaw_pending: facts.camera_yaw_pending,
            camera_height,
            camera_time_offset: facts.camera_time_offset,
            unplaced_people,
            detection_gaps,
            scan_nis: facts.scan_nis,
            nis_average: self.nis_average,
            noise_scale: facts.noise_scale,
            events,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts(event_ns: i64) -> ScanFacts {
        ScanFacts {
            event_ns,
            latency_ns: Some(10_000_000),
            detections: 2,
            established_tracks: 2,
            updated_established_tracks: 2,
            recent_tracks: 2,
            updated_recent_tracks: 2,
            strong_detections: 2,
            unmatched_strong_detections: 0,
            detection_bearings: Vec::new(),
            sightings: Vec::new(),
            camera_pitch: None,
            camera_yaw: Vec::new(),
            camera_yaw_pending: Vec::new(),
            camera_height: None,
            camera_time_offset: Vec::new(),
            near_people: None,
            positions: Vec::new(),
            pose: None,
            tracked: Vec::new(),
            associations: BTreeMap::new(),
            taken: Vec::new(),
            heading_shift_deg: None,
            corrected_delay_ms: None,
            scan_nis: Some(3.0),
            noise_scale: None,
        }
    }

    #[test]
    fn a_regular_scan_is_ok() {
        let mut monitor = HealthMonitor::new(HealthConfig::default());
        assert_eq!(monitor.frame(facts(0)).status, HealthStatus::Ok);
        let health = monitor.frame(facts(100_000_000));
        assert_eq!(health.status, HealthStatus::Ok);
        assert!(health.faults.is_empty());
        assert_eq!(health.scan_gap_ns, Some(100_000_000));
    }

    #[test]
    fn scan_gaps_degrade_then_fail() {
        let mut monitor = HealthMonitor::new(HealthConfig::default());
        monitor.frame(facts(0));
        let health = monitor.frame(facts(1_000_000_000));
        assert_eq!(health.status, HealthStatus::Degraded);
        assert_eq!(health.faults, vec!["scan_gap"]);
        let health = monitor.frame(facts(4_000_000_000));
        assert_eq!(health.status, HealthStatus::Failed);
    }

    #[test]
    fn every_established_track_missed_for_three_scans() {
        let mut monitor = HealthMonitor::new(HealthConfig::default());
        let mut missed = facts(0);
        missed.updated_established_tracks = 0;
        for k in 0..2 {
            missed.event_ns = k * 100_000_000;
            assert!(monitor.frame(missed.clone()).faults.is_empty());
        }
        missed.event_ns = 200_000_000;
        assert_eq!(
            monitor.frame(missed.clone()).faults,
            vec!["all_tracks_missed"]
        );
        // One track observed again clears it.
        assert!(monitor.frame(facts(300_000_000)).faults.is_empty());
    }

    #[test]
    fn events_are_reported_once_and_resets_start_a_new_epoch() {
        let mut monitor = HealthMonitor::new(HealthConfig::default());
        monitor.frame(facts(0));
        monitor.events_mut().rejected_batches += 1;
        monitor.note_reset();
        let health = monitor.frame(facts(50));
        assert_eq!(health.faults, vec!["batch_rejected", "timeline_reset"]);
        assert_eq!(health.epoch, 1);
        assert_eq!(health.scan_gap_ns, None);
        assert!(monitor.frame(facts(100_000_050)).faults.is_empty());
    }

    #[test]
    fn a_high_nis_average_marks_the_filter_inconsistent() {
        let mut monitor = HealthMonitor::new(HealthConfig::default());
        let mut noisy = facts(0);
        noisy.scan_nis = Some(40.0);
        let health = monitor.frame(noisy.clone());
        assert_eq!(health.faults, vec!["filter_inconsistent"]);
    }

    fn at(k: i64) -> ScanFacts {
        facts(k * 100_000_000)
    }

    #[test]
    fn a_short_dip_of_the_detections_is_judged_alike_at_10_and_20_hz() {
        // When `code` is first raised by a dip that starts at 10 s.
        let first = |hz: i64, code: &str, dip_ns: i64, bad: fn(&mut ScanFacts)| {
            let mut monitor = HealthMonitor::new(HealthConfig::default());
            (0..20 * hz).find_map(|k| {
                let mut scan = facts(k * 1_000_000_000 / hz);
                scan.recent_tracks = 10;
                scan.updated_recent_tracks = 10;
                scan.strong_detections = 10;
                let t = scan.event_ns - 10_000_000_000;
                if (0..dip_ns).contains(&t) {
                    bad(&mut scan);
                }
                let health = monitor.frame(scan);
                health.faults.iter().any(|f| f == code).then_some(t)
            })
        };
        let missed: fn(&mut ScanFacts) = |s| s.updated_recent_tracks = 2;
        let unmatched: fn(&mut ScanFacts) = |s| s.unmatched_strong_detections = 5;
        for (code, bad, short) in [
            ("tracks_missed", missed, 300_000_000),
            ("unmatched_detections", unmatched, 200_000_000),
        ] {
            for hz in [10, 20] {
                assert_eq!(first(hz, code, short, bad), None, "{code} {hz} Hz");
            }
            let at = |hz| first(hz, code, 2_000_000_000, bad).expect(code);
            assert!((at(10) - at(20)).abs() <= 100_000_000, "{code}");
        }
        // Below 10 Hz the number of scans counts: at 2 Hz the sixth scan.
        assert_eq!(
            first(2, "tracks_missed", 5_000_000_000, missed),
            Some(2_500_000_000)
        );
    }

    #[test]
    fn a_detector_that_often_misses_people_is_judged_by_its_usual_rate() {
        // Hit rate per scan of 20 tracks; whether the last scan is flagged.
        let flagged = |usual: usize, now: usize| {
            let mut monitor = HealthMonitor::new(HealthConfig::default());
            let mut last = false;
            for k in 0..400 {
                let mut scan = at(k);
                scan.recent_tracks = 20;
                scan.updated_recent_tracks = if k < 100 { usual } else { now };
                let health = monitor.frame(scan);
                last = health.faults.iter().any(|f| f == "tracks_missed");
            }
            last
        };
        assert!(flagged(18, 9), "45 % instead of 90 %");
        assert!(!flagged(12, 9), "45 % instead of 60 %");
        // 30 s later it still is a fault, also if it was never better.
        assert!(flagged(12, 7), "35 % instead of 60 %");
        assert!(flagged(7, 7), "always 35 %");
    }

    /// Scan `k` with people at `seen` and tracks at `lost` last detected in
    /// scan `last`.
    fn sector_scan(k: i64, seen: &[f64], lost: &[f64], last: i64) -> ScanFacts {
        let sighting = |bearing_deg: f64, age_ns| Sighting {
            track_id: (bearing_deg + 360.0) as u64,
            bearing_deg,
            age_ns,
        };
        ScanFacts {
            detection_bearings: seen.to_vec(),
            sightings: (seen.iter().map(|&b| sighting(b, 0)))
                .chain(lost.iter().map(|&b| sighting(b, (k - last) * 100_000_000)))
                .collect(),
            ..at(k)
        }
    }

    #[test]
    fn a_direction_without_detections_is_blind_when_people_were_there() {
        let mut monitor = HealthMonitor::new(HealthConfig::default());
        let all = [0.0, 60.0, 90.0, 120.0];
        let left = &all[1..];
        for k in 0..10 {
            monitor.frame(sector_scan(k, &all, &[], k));
        }
        // Two people may be hidden.
        for k in 10..20 {
            let health = monitor.frame(sector_scan(k, &all[..1], &left[..2], 9));
            assert!(health.faults.is_empty());
        }
        for k in 20..30 {
            monitor.frame(sector_scan(k, &all, &[], k));
        }
        // Three at once are not: after half a second.
        for k in 30..34 {
            let health = monitor.frame(sector_scan(k, &all[..1], left, 29));
            assert!(health.faults.is_empty());
        }
        let health = monitor.frame(sector_scan(34, &all[..1], left, 29));
        assert_eq!(health.faults, vec!["blind_sector"]);
        assert_eq!(health.blind_direction_deg, Some(90.0));
        // It stays when the lost tracks are gone, but for 5 s at most: the
        // people may have left.
        for (k, blind) in [(35, true), (84, true), (85, false)] {
            let health = monitor.frame(sector_scan(k, &all[..1], &[], 0));
            assert_eq!(health.blind_direction_deg.is_some(), blind);
        }
        // A detection there ends it at once.
        for k in 86..96 {
            monitor.frame(sector_scan(k, &all, &[], k));
        }
        for k in 96..101 {
            monitor.frame(sector_scan(k, &all[..1], left, 95));
        }
        let health = monitor.frame(sector_scan(101, &all[..1], &[], 0));
        assert_eq!(health.faults, vec!["blind_sector"]);
        let health = monitor.frame(sector_scan(102, &[0.0, 90.0], &[], 0));
        assert!(health.faults.is_empty());
    }

    #[test]
    fn a_blind_direction_can_last_until_something_is_seen_there() {
        let mut monitor = HealthMonitor::new(HealthConfig {
            blind_sector_hold_ns: 0,
            ..HealthConfig::default()
        });
        let all = [0.0, 60.0, 90.0, 120.0];
        for k in 0..10 {
            monitor.frame(sector_scan(k, &all, &[], k));
        }
        for k in 10..15 {
            monitor.frame(sector_scan(k, &all[..1], &all[1..], 9));
        }
        for k in 15..500 {
            // Nobody at all for a while does not end it, either.
            let around = if k < 300 { &all[..1] } else { &[] };
            let health = monitor.frame(sector_scan(k, around, &[], 0));
            assert_eq!(health.blind_direction_deg, Some(90.0));
        }
        // Somebody at its edge does not end it, nor a single detection in the
        // middle, which may be false. Several do, though one scan misses them.
        for k in 500..504 {
            let health = monitor.frame(sector_scan(k, &[0.0, 50.0], &[], 0));
            assert_eq!(health.faults, vec!["blind_sector"]);
        }
        for (k, bearing, blind) in [
            (504, 90.0, true),
            (505, 0.0, true),
            (506, 90.0, true),
            (507, 90.0, true),
            (508, 0.0, true),
            (509, 90.0, true),
            (510, 90.0, false),
        ] {
            let health = monitor.frame(sector_scan(k, &[0.0, bearing], &[], 0));
            assert_eq!(health.blind_direction_deg.is_some(), blind, "scan {k}");
        }
        // Lost at 30 to 90 degrees. Then somebody in the middle shows that
        // it is over, though nobody is in some of the directions.
        let some = [30.0, 35.0, 40.0, 90.0];
        for k in 511..530 {
            monitor.frame(sector_scan(k, &[180.0, 30.0, 35.0, 40.0, 90.0], &[], k));
        }
        for k in 530..536 {
            monitor.frame(sector_scan(k, &[180.0], &some, 529));
        }
        assert!(monitor.sectors.blind.contains(&0.0) && monitor.sectors.blind.contains(&60.0));
        for k in 536..539 {
            monitor.frame(sector_scan(k, &[180.0, 40.0], &[], 0));
        }
        let health = monitor.frame(sector_scan(539, &[180.0, 40.0], &[], 0));
        assert!(health.faults.is_empty());
        // The whole LiDAR is covered.
        for k in 540..560 {
            monitor.frame(sector_scan(k, &all, &[], k));
        }
        for k in 560..565 {
            monitor.frame(sector_scan(k, &[], &all, 559));
        }
        let health = monitor.frame(sector_scan(600, &[], &[], 0));
        assert!(health.blind_direction_deg.is_some());
        // The ones ahead are seen again. That says nothing about the left.
        for k in 601..620 {
            let health = monitor.frame(sector_scan(k, &[0.0], &[], 0));
            assert!(health.blind_direction_deg.is_some());
        }
    }

    #[test]
    fn a_blind_direction_survives_a_restart_and_a_reset() {
        let ahead_and_left = [0.0, 60.0, 90.0, 120.0];
        for start in [Some(92.0), Some(-268.0), None] {
            let mut monitor = HealthMonitor::new(HealthConfig {
                blind_sector_hold_ns: 0,
                blind_sector_start_deg: start,
                ..HealthConfig::default()
            });
            for k in 0..20 {
                if k == 10 {
                    monitor.note_reset();
                }
                let health = monitor.frame(sector_scan(k, &[0.0], &[], 0));
                assert_eq!(health.blind_direction_deg, start.map(|_| 90.0));
            }
            for k in 20..24 {
                monitor.frame(sector_scan(k, &ahead_and_left, &[], k));
            }
            let health = monitor.frame(sector_scan(24, &ahead_and_left, &[], 24));
            assert_eq!(health.blind_direction_deg, None);
        }
        for (hold_ns, start) in [(1, 90.0), (0, f64::NAN)] {
            let config = HealthConfig {
                blind_sector_hold_ns: hold_ns,
                blind_sector_start_deg: Some(start),
                ..HealthConfig::default()
            };
            assert!(config.validate().is_err());
        }
    }

    #[test]
    fn a_side_covered_during_a_gap_is_blind() {
        let all = [0.0, 60.0, 90.0, 120.0];
        for (hold_ns, found) in [(0, true), (5_000_000_000, false)] {
            let mut monitor = HealthMonitor::new(HealthConfig {
                blind_sector_hold_ns: hold_ns,
                ..HealthConfig::default()
            });
            for k in 0..20 {
                monitor.frame(sector_scan(k, &all, &[], k));
            }
            // Nothing arrives for 2 s.
            let blind = (40..46)
                .map(|k| monitor.frame(sector_scan(k, &all[..1], &all[1..], 19)))
                .any(|health| health.blind_direction_deg.is_some());
            assert_eq!(blind, found);
        }
    }

    #[test]
    fn people_who_are_often_missed_do_not_make_a_direction_blind() {
        let mut monitor = HealthMonitor::new(HealthConfig::default());
        let back = [170.0, 180.0, -170.0];
        // Detected in every second scan, then not for 0.6 s.
        for k in 0..20 {
            let facts = if k % 2 == 0 {
                sector_scan(k, &[0.0, 170.0, 180.0, -170.0], &[], k)
            } else {
                sector_scan(k, &[0.0], &back, k - 1)
            };
            monitor.frame(facts);
        }
        for k in 20..25 {
            let health = monitor.frame(sector_scan(k, &[0.0], &back, 18));
            assert!(health.faults.is_empty());
        }
        // The same with people who were detected in every scan.
        for k in 25..35 {
            monitor.frame(sector_scan(k, &[0.0, 170.0, 180.0, -170.0], &[], k));
        }
        for k in 35..40 {
            let direction = monitor
                .frame(sector_scan(k, &[0.0], &back, 34))
                .blind_direction_deg;
            assert_eq!(direction.map(f64::abs), (k == 39).then_some(180.0));
        }
    }

    #[test]
    fn partial_detection_loss_and_false_detections_are_reported() {
        let mut monitor = HealthMonitor::new(HealthConfig::default());
        let crowd = |k: i64, updated: usize, unmatched: usize| ScanFacts {
            established_tracks: 10,
            updated_established_tracks: updated,
            recent_tracks: 10,
            updated_recent_tracks: updated,
            strong_detections: updated + unmatched,
            unmatched_strong_detections: unmatched,
            ..at(k)
        };
        // At the start everything is new; that is no fault.
        for k in 0..10 {
            assert!(monitor.frame(crowd(k, 1, 9)).faults.is_empty());
        }
        for k in 10..20 {
            assert!(monitor.frame(crowd(k, 9, 1)).faults.is_empty());
        }
        let half: Vec<_> = (20..26).map(|k| monitor.frame(crowd(k, 3, 0))).collect();
        assert!(half[4].faults.is_empty());
        assert_eq!(half[4].hit_rate, Some(0.3));
        assert_eq!(half[5].faults, vec!["tracks_missed"]);
        for k in 26..31 {
            monitor.frame(crowd(k, 9, 0));
        }
        let clutter: Vec<_> = (31..38)
            .map(|k| monitor.frame(crowd(k, 9, 20)).faults)
            .collect();
        assert!(clutter[5].is_empty());
        assert_eq!(clutter[6], vec!["unmatched_detections"]);
    }

    #[test]
    fn people_walking_into_view_are_no_fault() {
        let quiet = |k: i64, unmatched: usize| ScanFacts {
            established_tracks: 6,
            updated_established_tracks: 5,
            recent_tracks: 6,
            updated_recent_tracks: 5,
            strong_detections: 5 + unmatched,
            unmatched_strong_detections: unmatched,
            ..at(k)
        };
        let mut monitor = HealthMonitor::new(HealthConfig::default());
        for k in 0..20 {
            monitor.frame(quiet(k, 0));
        }
        // A group of four, each new for two scans.
        let share: Vec<_> = (20..30)
            .map(|k| {
                let health = monitor.frame(quiet(k, if k < 22 { 4 } else { 0 }));
                assert!(health.faults.is_empty());
                health.unmatched_share.unwrap()
            })
            .collect();
        assert!(share[1] > 0.2);
        // Three false detections in every scan stay a fault.
        let faults: Vec<_> = (30..40)
            .map(|k| monitor.frame(quiet(k, 3)).faults)
            .collect();
        assert_eq!(faults[9], vec!["unmatched_detections"]);
    }

    #[test]
    fn rates_need_enough_tracks() {
        let mut monitor = HealthMonitor::new(HealthConfig::default());
        for k in 0..30 {
            // Two people, one of them never detected.
            let health = monitor.frame(ScanFacts {
                updated_established_tracks: 1,
                updated_recent_tracks: 1,
                strong_detections: 1,
                ..at(k)
            });
            assert_eq!(health.hit_rate, None);
            assert!(health.faults.is_empty());
        }
    }

    #[test]
    fn repeated_scans_are_reported() {
        let mut monitor = HealthMonitor::new(HealthConfig::default());
        let seen = |k: i64, x: f64| ScanFacts {
            positions: vec![Vector3::new(x, 0.0, 0.0), Vector3::new(x, 3.0, 0.0)],
            ..at(k)
        };
        monitor.frame(seen(0, 1.0));
        assert!(monitor.frame(seen(1, 1.1)).faults.is_empty());
        assert!(monitor.frame(seen(2, 1.1)).faults.is_empty());
        assert_eq!(
            monitor.frame(seen(3, 1.1)).faults,
            vec!["repeated_detections"]
        );
        assert!(monitor.frame(seen(4, 1.2)).faults.is_empty());
        // Empty scans repeat all the time.
        for k in 5..10 {
            assert!(monitor.frame(at(k)).faults.is_empty());
        }
    }

    #[test]
    fn a_lower_scan_rate_is_reported_until_it_is_usual() {
        let mut monitor = HealthMonitor::new(HealthConfig::default());
        for k in 0..20 {
            assert!(monitor.frame(at(k)).faults.is_empty());
        }
        let slow: Vec<_> = (0..100).map(|k| monitor.frame(at(21 + 2 * k))).collect();
        assert!(slow[0].faults.is_empty());
        assert_eq!(slow[4].faults, vec!["scan_rate_drop"]);
        assert!(slow[99].faults.is_empty());
    }

    fn posed(k: i64, x: f64, yaw_deg: f64) -> ScanFacts {
        let rotation =
            *nalgebra::Rotation3::from_euler_angles(0.0, 0.0, yaw_deg.to_radians()).matrix();
        ScanFacts {
            pose: Some(RigidTransform3D::new(rotation, Vector3::new(x, 0.0, 0.0)).unwrap()),
            ..at(k)
        }
    }

    /// The robot turns at 40 degrees/s for a second, every 4 s; the heading
    /// is `delay_ms` late, and the tracks are turned with it. One person stands
    /// 8 m away.
    fn stop_and_turn(delay_ms: f64, k: i64) -> ScanFacts {
        let heading = |t: f64| {
            let (turns, t) = ((t / 4.0).floor(), t.rem_euclid(4.0));
            40.0 * (turns + (t - 2.0).clamp(0.0, 1.0))
        };
        let error = |k: i64| {
            let t = 0.1 * k as f64;
            heading(t - delay_ms / 1000.0) - heading(t)
        };
        let shift = error(k) - error(k - 1);
        let (sin, cos) = heading(0.1 * k as f64).to_radians().sin_cos();
        ScanFacts {
            tracked: vec![(1, None, Vector3::new(8.0 * cos, -8.0 * sin, 0.0))],
            heading_shift_deg: (shift.abs() > 1.5).then_some(shift),
            ..posed(k, 0.0, heading(0.1 * k as f64 - delay_ms / 1000.0))
        }
    }

    #[test]
    fn repeated_heading_errors_are_reported() {
        for (delay_ms, expected) in [(100.0, true), (-100.0, true), (0.0, false)] {
            let mut monitor = HealthMonitor::new(HealthConfig::default());
            let frames: Vec<_> = (0..200)
                .map(|k| monitor.frame(stop_and_turn(delay_ms, k)))
                .collect();
            let raised = |f: &FrameHealth| f.faults.iter().any(|c| c == "heading_error");
            // The first turn starts and ends within 3 s, the second at 6 s.
            assert!(!frames[..55].iter().any(raised));
            assert_eq!(raised(&frames[199]), expected);
            // Over a minute later nothing is left.
            let mut last = None;
            for k in 0..620 {
                last = Some(monitor.frame(posed(200 + k, 0.0, 0.0)));
            }
            assert_eq!(last.unwrap().heading_errors, 0);
        }
    }

    #[test]
    fn late_and_early_poses_are_reported_with_the_delay() {
        for (delay_ms, limit, expected) in [
            (100.0, 50.0, true),
            (-100.0, 50.0, true),
            (100.0, 0.0, false),
            (20.0, 50.0, false),
            (0.0, 50.0, false),
        ] {
            let mut monitor = HealthMonitor::new(HealthConfig {
                max_pose_delay_ms: limit,
                ..HealthConfig::default()
            });
            let last = (0..400)
                .map(|k| monitor.frame(stop_and_turn(delay_ms, k)))
                .last()
                .unwrap();
            let delay = last.pose_delay_ms.unwrap();
            assert!((delay - delay_ms).abs() < 10.0, "{delay} {delay_ms}");
            assert!(last.pose_delay_std_ms.unwrap() < 8.0);
            let raised = last.faults.iter().any(|c| c == "pose_delay");
            assert_eq!(raised, expected, "{delay_ms} {limit}");
            // A new timeline knows nothing yet.
            monitor.note_reset();
            assert_eq!(monitor.frame(stop_and_turn(0.0, 0)).pose_delay_ms, None);
        }
    }

    #[test]
    fn pose_jumps_are_reported_once() {
        let mut monitor = HealthMonitor::new(HealthConfig::default());
        for k in 0..5 {
            assert!(monitor
                .frame(posed(k, 0.1 * k as f64, 2.0 * k as f64))
                .faults
                .is_empty());
        }
        assert_eq!(monitor.frame(posed(5, 1.5, 10.0)).faults, vec!["pose_jump"]);
        let mut monitor = HealthMonitor::new(HealthConfig::default());
        for k in 0..5 {
            monitor.frame(posed(k, 0.1 * k as f64, 0.0));
        }
        assert_eq!(monitor.frame(posed(5, 0.5, 10.0)).faults, vec!["pose_jump"]);
    }

    #[test]
    fn a_pose_that_stops_updating_is_reported_but_a_parked_robot_is_not() {
        let mut monitor = HealthMonitor::new(HealthConfig::default());
        for k in 0..5 {
            monitor.frame(posed(k, 0.1 * k as f64, 0.0));
        }
        assert!(monitor.frame(posed(5, 0.4, 0.0)).faults.is_empty());
        assert_eq!(
            monitor.frame(posed(6, 0.4, 0.0)).faults,
            vec!["pose_frozen"]
        );
        assert_eq!(
            monitor.frame(posed(7, 0.4, 0.0)).faults,
            vec!["pose_frozen"]
        );

        let mut monitor = HealthMonitor::new(HealthConfig::default());
        // Slows down, then stands still.
        for (k, x) in [0.0, 0.1, 0.18, 0.23, 0.25, 0.25, 0.25, 0.25]
            .iter()
            .enumerate()
        {
            assert!(monitor.frame(posed(k as i64, *x, 0.0)).faults.is_empty());
        }
    }
}
