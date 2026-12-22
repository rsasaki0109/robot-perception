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
//! | `tracks_missed` | degraded | over the last `rate_window_scans` scans, the tracks seen within the last 0.5 s got a detection less often than `min_hit_rate` (part of the detections missing, or moved away from the tracks) |
//! | `unmatched_detections` | degraded | over the same scans, more than `max_unmatched_share` of the detections belong to no established track (false detections, noisy positions, an ego-pose jump) |
//! | `repeated_detections` | degraded | `repeated_scans` scans in a row carry exactly the same detections (a detector that repeats its last output) |
//! | `scan_rate_drop` | degraded | the last 5 scans came more than `max_period_ratio` times slower than usual (scans dropped now and then) |
//! | `pose_jump` | degraded | the ego pose is more than `pose_jump_m` or `pose_jump_deg` away from where its previous motion leads |
//! | `pose_frozen` | degraded | the ego pose is exactly the same for `frozen_pose_scans` scans although the robot was moving just before |
//! | `filter_inconsistent` | degraded | moving average of the scans' mean NIS above `max_nis_average`: the measurement or motion noise is larger than configured, so the reported covariance is too small |
//! | `detections_rejected` | degraded | single detections were invalid and left out; the rest of the batch was used |
//! | `batch_rejected` | degraded | a batch was invalid (non-finite values, bad covariance, ...) and skipped |
//! | `batches_dropped` | degraded | batches arrived too late for the reorder window, were duplicates, or overflowed the buffer |
//! | `transform_unavailable` | degraded | a batch had no ego pose or calibration transform and was skipped |
//! | `track_failure` | degraded | a track's filter failed numerically and the track was removed |
//! | `timeline_reset` | degraded | the event time jumped back (log restarted, simulator reset, clock jump); every track was dropped and tracking restarted |
//!
//! Faults only describe the pipeline; they never change the tracking.

use std::collections::VecDeque;

use factor_tracker_core::RigidTransform3D;
use nalgebra::Vector3;
use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};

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
    /// Scans pooled for `tracks_missed` and `unmatched_detections`.
    pub rate_window_scans: usize,
    /// ... which need at least this many tracks or detections in total.
    pub rate_min_samples: usize,
    /// `tracks_missed` below this share of recently seen tracks that get a
    /// detection; 0 disables.
    pub min_hit_rate: f64,
    /// `unmatched_detections` above this share; 1 disables.
    pub max_unmatched_share: f64,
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
            max_unmatched_share: 0.2,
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
    /// Validates the thresholds.
    pub fn validate(&self) -> EngineResult<()> {
        if self.max_scan_gap_ns <= 0 || self.failed_scan_gap_ns < self.max_scan_gap_ns {
            return Err(EngineError::config(
                "health: need 0 < max_scan_gap_ns <= failed_scan_gap_ns",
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
        {
            return Err(EngineError::config(
                "health: rate_window_scans and rate_min_samples must be > 0, \
                 min_hit_rate and max_unmatched_share in [0, 1]",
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
    /// Detection positions as received.
    pub positions: Vec<Vector3<f64>>,
    /// Sensor pose used for the scan, before any correction; `None` without
    /// ego poses.
    pub pose: Option<RigidTransform3D>,
    pub scan_nis: Option<f64>,
    pub noise_scale: Option<[f64; 2]>,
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
    repeated: RepeatMonitor,
    periods: PeriodMonitor,
    pose: PoseMonitor,
}

/// A track counts for `tracks_missed` while its last detection is at most
/// this old: people who left or are hidden for longer do not.
pub(crate) const RECENT_TRACK_NS: i64 = 500_000_000;
/// Scans with established tracks before the rates are judged: at the start
/// nearly every detection is new.
const RATE_WARM_UP_SCANS: u32 = 10;

/// Hit rate and unmatched share over the last scans.
#[derive(Debug, Clone, Default)]
struct RateMonitor {
    scans_with_tracks: u32,
    /// Per scan: recent tracks, updated, strong detections, unmatched.
    window: VecDeque<[usize; 4]>,
}

impl RateMonitor {
    fn update(&mut self, c: &HealthConfig, facts: &ScanFacts) -> (Option<f64>, Option<f64>) {
        if facts.established_tracks == 0 {
            *self = RateMonitor::default();
            return (None, None);
        }
        self.scans_with_tracks = self.scans_with_tracks.saturating_add(1);
        if self.scans_with_tracks <= RATE_WARM_UP_SCANS {
            return (None, None);
        }
        self.window.push_back([
            facts.recent_tracks,
            facts.updated_recent_tracks,
            facts.strong_detections,
            facts.unmatched_strong_detections,
        ]);
        while self.window.len() > c.rate_window_scans {
            self.window.pop_front();
        }
        let total = |k: usize| self.window.iter().map(|scan| scan[k]).sum::<usize>();
        let share = |part: usize, whole: usize| {
            (whole >= c.rate_min_samples).then(|| part as f64 / whole as f64)
        };
        (share(total(1), total(0)), share(total(3), total(2)))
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
        (usual > 0).then(|| recent / usual as f64)
    }
}

/// Jumps and freezes of the ego pose.
#[derive(Debug, Clone, Default)]
struct PoseMonitor {
    /// The last two poses, oldest first.
    last: VecDeque<(i64, RigidTransform3D)>,
    identical: u32,
    speed_before_freeze: f64,
}

impl PoseMonitor {
    /// Longer gaps say nothing about a jump.
    const MAX_GAP_NS: i64 = 500_000_000;

    /// `(jumped, frozen)`.
    fn update(&mut self, c: &HealthConfig, now: i64, pose: RigidTransform3D) -> (bool, bool) {
        if self
            .last
            .back()
            .is_some_and(|(t, _)| now - t > Self::MAX_GAP_NS || now <= *t)
        {
            *self = PoseMonitor::default();
        }
        let mut jumped = false;
        if let Some((t1, p1)) = self.last.back() {
            let dt = (now - t1) as f64 / 1.0e9;
            if *p1 == pose {
                self.identical = self.identical.saturating_add(1);
            } else {
                self.identical = 1;
                self.speed_before_freeze = (pose.translation() - p1.translation()).norm() / dt;
            }
            // A freeze is reported as such, not as a jump, and so is the
            // first pose after it.
            if self.last.len() == 2 && self.identical < 2 {
                let (t0, p0) = &self.last[0];
                if p0 != p1 {
                    let ratio = dt / ((t1 - t0) as f64 / 1.0e9);
                    let expected = p1.translation() + (p1.translation() - p0.translation()) * ratio;
                    let turn = |a: &RigidTransform3D, b: &RigidTransform3D| {
                        let r = a.rotation().transpose() * b.rotation();
                        nalgebra::Rotation3::from_matrix_unchecked(r).scaled_axis()
                    };
                    let turned = (turn(p1, &pose) - turn(p0, p1) * ratio).norm();
                    jumped = (pose.translation() - expected).norm() > c.pose_jump_m
                        || turned.to_degrees() > c.pose_jump_deg;
                }
            }
        } else {
            self.identical = 1;
        }
        self.last.push_back((now, pose));
        if self.last.len() > 2 {
            self.last.pop_front();
        }
        let frozen = c.frozen_pose_scans > 0
            && self.identical >= c.frozen_pose_scans.max(2)
            && self.speed_before_freeze >= c.frozen_pose_min_speed_mps;
        (jumped, frozen)
    }
}

impl HealthMonitor {
    pub(crate) fn new(config: HealthConfig) -> Self {
        HealthMonitor {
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
        }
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
        self.repeated = RepeatMonitor::default();
        self.periods = PeriodMonitor::default();
        self.pose = PoseMonitor::default();
    }

    pub(crate) fn frame(&mut self, facts: ScanFacts) -> FrameHealth {
        let c = &self.config;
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
        let (hit_rate, unmatched_share) = self.rates.update(c, &facts);
        let repeated = self.repeated.update(facts.positions);
        // Long gaps are `scan_gap`s.
        let period_ratio = scan_gap_ns
            .filter(|&gap| gap <= c.max_scan_gap_ns)
            .and_then(|gap| self.periods.update(gap));
        let (pose_jumped, pose_frozen) = match facts.pose {
            Some(pose) => self.pose.update(c, facts.event_ns, pose),
            None => (false, false),
        };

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
            (
                hit_rate.is_some_and(|r| r < c.min_hit_rate),
                "tracks_missed",
            ),
            (
                unmatched_share.is_some_and(|s| s > c.max_unmatched_share),
                "unmatched_detections",
            ),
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
            hit_rate,
            unmatched_share,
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
            positions: Vec::new(),
            pose: None,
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
        let half: Vec<_> = (20..25).map(|k| monitor.frame(crowd(k, 3, 0))).collect();
        assert!(half[0].faults.is_empty());
        assert_eq!(half[4].faults, vec!["tracks_missed"]);
        assert_eq!(half[4].hit_rate, Some(0.3));
        for k in 25..30 {
            monitor.frame(crowd(k, 9, 0));
        }
        let health = monitor.frame(crowd(30, 9, 20));
        assert_eq!(health.faults, vec!["unmatched_detections"]);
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
