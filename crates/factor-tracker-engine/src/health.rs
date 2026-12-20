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
//! | `filter_inconsistent` | degraded | moving average of the scans' mean NIS above `max_nis_average`: the measurement or motion noise is larger than configured, so the reported covariance is too small |
//! | `batch_rejected` | degraded | a batch was invalid (non-finite values, bad covariance, ...) and skipped |
//! | `batches_dropped` | degraded | batches arrived too late for the reorder window, were duplicates, or overflowed the buffer |
//! | `transform_unavailable` | degraded | a batch had no ego pose or calibration transform and was skipped |
//! | `track_failure` | degraded | a track's filter failed numerically and the track was removed |
//! | `timeline_reset` | degraded | the event time jumped back (log restarted, simulator reset, clock jump); every track was dropped and tracking restarted |
//!
//! Faults only describe the pipeline; they never change the tracking.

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
#[derive(Debug, Clone, Copy)]
pub(crate) struct ScanFacts {
    pub event_ns: i64,
    pub latency_ns: Option<i64>,
    pub detections: usize,
    pub established_tracks: usize,
    pub updated_established_tracks: usize,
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
        if self.nis_average.is_some_and(|nis| nis > c.max_nis_average) {
            faults.push(("filter_inconsistent", HealthStatus::Degraded));
        }
        for (count, code) in [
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
            assert!(monitor.frame(missed).faults.is_empty());
        }
        missed.event_ns = 200_000_000;
        assert_eq!(monitor.frame(missed).faults, vec!["all_tracks_missed"]);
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
        let health = monitor.frame(noisy);
        assert_eq!(health.faults, vec!["filter_inconsistent"]);
    }
}
