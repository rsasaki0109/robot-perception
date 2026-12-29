//! Offline calibration of the detection covariance against labelled data.
//!
//! The innovation of a tracking filter only sees the part of a detector's
//! error that changes from scan to scan. A box offset that stays with an
//! object (a person's box centred on their backpack, a car's on its visible
//! side) never shows up in it, so it cannot be learned online (see
//! `docs/operations.md`). With labels it can: [`detection_errors`] matches
//! each scan's detections to the labelled objects and splits the
//! detection-minus-label residuals of the same object `L` scans apart
//! (`persistence_lag`) into
//!
//! - a **persistent** part, the autocovariance `cov(e_k, e_k+L)`: error
//!   still there after `L` scans, which the filter cannot average away (the
//!   track follows it);
//! - an **independent** part, `var(e) - cov(e_k, e_k+L)`, which the filter
//!   averages away: it belongs in the detection covariance `R`.
//!
//! `L` is the filter's averaging horizon (default 5 scans, 0.5 s at 10 Hz).
//! Error correlated over a shorter time is counted as independent: treating
//! it as white noise of its full variance keeps the filter from reading it
//! as motion. The report also gives the correlation at lags 1, 2, 5, 10 and
//! 20 scans.
//!
//! Both are split into horizontal (x, y pooled) and vertical (z) parts, as
//! [`robot_perception_core::NoiseScale`] is. The independent part sets the
//! detection-covariance scale the filter uses, but only when it is larger
//! than the declared covariance: a filter told the smaller true covariance
//! follows the detections more closely, and in crowds that costs identities
//! (`docs/operations.md`).
//!
//! The reported covariance is corrected at output instead, from the tracks
//! themselves ([`coverage_scale`]): the scale on every track's position
//! covariance that puts 95 % of the labels inside the track's 95 % region.
//! It widens or narrows what is reported and never changes the tracking.
//! The result, a [`NoiseCalibration`], is applied with `--noise-calibration`,
//! and [`track_consistency`] checks the reported covariance against the
//! labels.

use std::collections::HashMap;

use nalgebra::{Matrix2, Matrix3, Vector3};
use robot_perception_core::linear_assignment;
use serde::{Deserialize, Serialize};

use crate::engine::{LidarFrameOutput, TrackOutput};
use crate::eval::GroundTruthFrame;
use crate::input::EngineBatch;

/// 0.95 quantile of the chi-square distribution with 2 degrees of freedom.
const CHI2_2DOF_95: f64 = 5.991_464_547_107_979;

/// Smallest independent variance kept in the scale (m^2): a detector is
/// never trusted below 1 cm.
const MIN_INDEPENDENT_VARIANCE: f64 = 1e-4;

/// Smallest scale on the reported position covariance.
const MIN_POSITION_SCALE: f64 = 1e-3;

/// A calibration of the detection noise, as written by `robot-perception
/// calibrate` and read by `--noise-calibration`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NoiseCalibration {
    /// Scale on the declared detection covariance, `[horizontal, vertical]`
    /// ([`robot_perception_core::NoiseScale`]): the independent error variance
    /// over the declared variance, at least 1.
    pub detection_noise_scale: [f64; 2],
    /// Scale, `[horizontal, vertical]`, on every reported track's position
    /// covariance ([`coverage_scale`]). Applied at output only.
    pub position_covariance_scale: [f64; 2],
}

impl NoiseCalibration {
    /// Checks that every scale is finite and positive.
    pub fn validate(&self) -> Result<(), String> {
        if !self
            .detection_noise_scale
            .iter()
            .all(|s| s.is_finite() && *s > 0.0)
        {
            return Err("detection_noise_scale must be finite and > 0".into());
        }
        if !self
            .position_covariance_scale
            .iter()
            .all(|s| s.is_finite() && *s > 0.0)
        {
            return Err("position_covariance_scale must be finite and > 0".into());
        }
        Ok(())
    }

    /// Scales a reported track's position covariance (`D P D`, the velocity
    /// covariance is kept) and refreshes its uncertainty summary.
    pub fn apply_to_reported(&self, track: &mut TrackOutput) {
        if track.covariance.len() != 36 {
            return;
        }
        let [h, v] = self.position_covariance_scale.map(f64::sqrt);
        let d = [h, h, v, 1.0, 1.0, 1.0];
        for (index, value) in track.covariance.iter_mut().enumerate() {
            *value *= d[index / 6] * d[index % 6];
        }
        track.refresh_uncertainty();
    }
}

/// Error statistics of one axis group ([`DetectionErrorReport`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AxisErrors {
    /// Mean residual (m); for the horizontal group, its length.
    pub bias_m: f64,
    /// Residual variance per axis (m^2).
    pub total_variance: f64,
    /// Autocovariance at the persistence lag per axis (m^2), clamped to
    /// `[0, total_variance]`.
    pub persistent_variance: f64,
    /// `total_variance - persistent_variance` (m^2).
    pub independent_variance: f64,
    /// Mean declared detection variance per axis (m^2).
    pub declared_variance: f64,
    /// Autocorrelation at lags 1, 2, 5, 10 and 20 scans
    /// ([`CORRELATION_LAGS`]); `NaN` where no pair was found.
    pub correlation: [f64; 5],
}

/// Lags (scans) of [`AxisErrors::correlation`].
pub const CORRELATION_LAGS: [usize; 5] = [1, 2, 5, 10, 20];

/// Result of [`detection_errors`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectionErrorReport {
    /// Detections matched to a label.
    pub matched_detections: usize,
    /// Persistence lag (scans).
    pub persistence_lag: usize,
    /// Labelled objects matched in two scans `persistence_lag` apart.
    pub lag_pairs: usize,
    /// Horizontal (x, y pooled) errors.
    pub horizontal: AxisErrors,
    /// Vertical (z) errors.
    pub vertical: AxisErrors,
    /// The calibration derived from them: the scale from the independent
    /// part, the reported covariance unscaled (`robot-perception calibrate`
    /// sets its scale with [`coverage_scale`]).
    pub calibration: NoiseCalibration,
}

/// Result of [`track_consistency`]: how well the reported horizontal
/// position covariance of confirmed, observed tracks covers the labels.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConsistencyReport {
    /// Tracks matched to a label.
    pub matched: usize,
    /// Median horizontal NEES (1.39 for a consistent covariance).
    pub median_nees: f64,
    /// Fraction of labels inside the track's 95 % ellipse (0.95).
    pub inside_95: f64,
    /// Median reported horizontal standard deviation (m).
    pub median_std_m: f64,
    /// Horizontal RMSE (m).
    pub rmse_m: f64,
}

/// Matches one scan's points to labelled objects (Hungarian on horizontal
/// distance, at most `max_distance_m`); returns `(point, object)` pairs.
fn match_scan(
    points: &[Vector3<f64>],
    objects: &[Vector3<f64>],
    max_distance_m: f64,
) -> Vec<(usize, usize)> {
    if points.is_empty() || objects.is_empty() {
        return Vec::new();
    }
    let costs: Vec<Vec<f64>> = points
        .iter()
        .map(|p| {
            objects
                .iter()
                .map(|o| {
                    let d = (p.x - o.x).hypot(p.y - o.y);
                    if d <= max_distance_m {
                        d
                    } else {
                        f64::INFINITY
                    }
                })
                .collect()
        })
        .collect();
    match linear_assignment(&costs, objects.len(), max_distance_m, 0.0) {
        Ok(assignment) => assignment.pairs,
        Err(_) => Vec::new(),
    }
}

/// The labelled objects of `frame`, mapped through its pose correction.
fn labels_for(
    frame: &LidarFrameOutput,
    truth: &HashMap<i64, &GroundTruthFrame>,
) -> Vec<(u32, Vector3<f64>)> {
    let Some(labels) = truth.get(&frame.timestamp_ns) else {
        return Vec::new();
    };
    let correction = frame
        .pose_correction
        .as_ref()
        .filter(|m| m.len() == 16)
        .map(|m| {
            (
                Matrix3::from_fn(|r, c| m[4 * r + c]),
                Vector3::new(m[3], m[7], m[11]),
            )
        });
    labels
        .objects
        .iter()
        .filter(|o| o.position.len() == 3)
        .map(|o| {
            let p = Vector3::new(o.position[0], o.position[1], o.position[2]);
            let p = match &correction {
                Some((rotation, translation)) => rotation * p + translation,
                None => p,
            };
            (o.truth_id, p)
        })
        .collect()
}

/// Splits the detectors' errors against the labels into independent and
/// persistent parts (see the module documentation).
///
/// `frames` are the engine's LiDAR frames (not smoothed or refined), whose
/// `observations` hold the detections in the tracking frame; `batches` are
/// the inputs they came from, for the declared covariances (taken in the
/// sensor frame, assuming a level sensor); `persistence_lag` (scans, >= 1)
/// separates persistent from independent error. Returns `None` when fewer
/// than 20 pairs `persistence_lag` scans apart were matched.
pub fn detection_errors(
    frames: &[LidarFrameOutput],
    batches: &[EngineBatch],
    truth: &[GroundTruthFrame],
    max_distance_m: f64,
    persistence_lag: usize,
) -> Option<DetectionErrorReport> {
    let persistence_lag = persistence_lag.max(1);
    let truth: HashMap<i64, &GroundTruthFrame> =
        truth.iter().map(|t| (t.timestamp_ns, t)).collect();
    let declared: HashMap<i64, Vec<Matrix3<f64>>> = batches
        .iter()
        .filter_map(|batch| match batch {
            EngineBatch::Lidar(lidar) => Some((
                lidar.event_time.as_nanos(),
                lidar.detections.iter().map(|d| d.covariance).collect(),
            )),
            EngineBatch::Camera(_) => None,
        })
        .collect();

    // Residuals per scan, keyed by label id.
    let mut residuals: Vec<HashMap<u32, Vector3<f64>>> = Vec::with_capacity(frames.len());
    let mut declared_sum = [0.0; 2];
    let mut matched = 0usize;
    for frame in frames {
        let labels = labels_for(frame, &truth);
        let points: Vec<Vector3<f64>> = frame
            .observations
            .iter()
            .filter(|p| p.len() == 3)
            .map(|p| Vector3::new(p[0], p[1], p[2]))
            .collect();
        let covariances = declared
            .get(&frame.timestamp_ns)
            .filter(|c| c.len() == points.len());
        let objects: Vec<Vector3<f64>> = labels.iter().map(|(_, p)| *p).collect();
        let mut scan = HashMap::new();
        if let Some(covariances) = covariances {
            for (i, j) in match_scan(&points, &objects, max_distance_m) {
                scan.insert(labels[j].0, points[i] - objects[j]);
                let c = &covariances[i];
                declared_sum[0] += 0.5 * (c[(0, 0)] + c[(1, 1)]);
                declared_sum[1] += c[(2, 2)];
                matched += 1;
            }
        }
        residuals.push(scan);
    }
    if matched == 0 {
        return None;
    }

    let n = matched as f64;
    let mean = residuals
        .iter()
        .flat_map(|s| s.values())
        .sum::<Vector3<f64>>()
        / n;
    let mut total = [0.0; 2];
    for e in residuals.iter().flat_map(|s| s.values()) {
        let d = e - mean;
        total[0] += 0.5 * (d.x * d.x + d.y * d.y);
        total[1] += d.z * d.z;
    }
    // Autocovariance per axis group at `lag` scans, and the pair count.
    let autocovariance = |lag: usize| {
        let mut sum = [0.0; 2];
        let mut pairs = 0usize;
        for k in lag..residuals.len() {
            for (id, e0) in &residuals[k - lag] {
                if let Some(e1) = residuals[k].get(id) {
                    let (d0, d1) = (e0 - mean, e1 - mean);
                    sum[0] += 0.5 * (d0.x * d1.x + d0.y * d1.y);
                    sum[1] += d0.z * d1.z;
                    pairs += 1;
                }
            }
        }
        let n = pairs.max(1) as f64;
        ([sum[0] / n, sum[1] / n], pairs)
    };
    let (persistent, pairs) = autocovariance(persistence_lag);
    if pairs < 20 {
        return None;
    }
    let curve: Vec<([f64; 2], usize)> = CORRELATION_LAGS
        .iter()
        .map(|&lag| autocovariance(lag))
        .collect();
    let axis = |k: usize, bias: f64| {
        let total_variance = total[k] / n;
        let persistent_variance = persistent[k].clamp(0.0, total_variance);
        let mut correlation = [f64::NAN; 5];
        for (value, (covariance, count)) in correlation.iter_mut().zip(&curve) {
            if *count > 0 && total_variance > 0.0 {
                *value = covariance[k] / total_variance;
            }
        }
        AxisErrors {
            bias_m: bias,
            total_variance,
            persistent_variance,
            independent_variance: total_variance - persistent_variance,
            declared_variance: declared_sum[k] / n,
            correlation,
        }
    };
    let horizontal = axis(0, mean.x.hypot(mean.y));
    let vertical = axis(1, mean.z);
    let scale = |a: &AxisErrors| {
        if a.declared_variance > 0.0 {
            (a.independent_variance.max(MIN_INDEPENDENT_VARIANCE) / a.declared_variance).max(1.0)
        } else {
            1.0
        }
    };
    let calibration = NoiseCalibration {
        detection_noise_scale: [scale(&horizontal), scale(&vertical)],
        position_covariance_scale: [1.0, 1.0],
    };
    Some(DetectionErrorReport {
        matched_detections: matched,
        persistence_lag,
        lag_pairs: pairs,
        horizontal,
        vertical,
        calibration,
    })
}

/// Horizontal consistency of the reported covariance of confirmed, observed
/// (not prediction-only) tracks against the labels; `None` without matches.
pub fn track_consistency(
    frames: &[LidarFrameOutput],
    truth: &[GroundTruthFrame],
    max_distance_m: f64,
) -> Option<ConsistencyReport> {
    let truth: HashMap<i64, &GroundTruthFrame> =
        truth.iter().map(|t| (t.timestamp_ns, t)).collect();
    let mut nees = Vec::new();
    let mut stds = Vec::new();
    let mut squared_error = 0.0;
    for frame in frames {
        let labels = labels_for(frame, &truth);
        let tracks: Vec<&TrackOutput> = frame
            .tracks
            .iter()
            .filter(|t| t.lifecycle == "confirmed" && !t.prediction_only)
            .filter(|t| t.position.len() == 3 && t.covariance.len() == 36)
            .collect();
        let points: Vec<Vector3<f64>> = tracks
            .iter()
            .map(|t| Vector3::new(t.position[0], t.position[1], t.position[2]))
            .collect();
        let objects: Vec<Vector3<f64>> = labels.iter().map(|(_, p)| *p).collect();
        for (i, j) in match_scan(&points, &objects, max_distance_m) {
            let c = &tracks[i].covariance;
            let p = Matrix2::new(c[0], c[1], c[6], c[7]);
            let e = (points[i] - objects[j]).xy();
            let Some(inverse) = p.try_inverse() else {
                continue;
            };
            nees.push((e.transpose() * inverse * e)[(0, 0)]);
            stds.push((0.5 * (c[0] + c[7])).max(0.0).sqrt());
            squared_error += e.norm_squared();
        }
    }
    if nees.is_empty() {
        return None;
    }
    let n = nees.len();
    let median = |values: &mut Vec<f64>| {
        values.sort_by(f64::total_cmp);
        values[values.len() / 2]
    };
    Some(ConsistencyReport {
        matched: n,
        inside_95: nees.iter().filter(|&&v| v <= CHI2_2DOF_95).count() as f64 / n as f64,
        median_nees: median(&mut nees),
        median_std_m: median(&mut stds),
        rmse_m: (squared_error / n as f64).sqrt(),
    })
}

/// 0.95 quantile of the chi-square distribution with 1 degree of freedom.
const CHI2_1DOF_95: f64 = 3.841_458_820_694_124;

/// The smallest scales `[horizontal, vertical]` on the position covariance of
/// confirmed, observed tracks that put `target` of the labels matched to them
/// inside the track's 95 % region (horizontal: 2-D ellipse; vertical:
/// interval). Below 1 when the reported covariance is too wide; `None`
/// without matches.
pub fn coverage_scale(
    frames: &[LidarFrameOutput],
    truth: &[GroundTruthFrame],
    max_distance_m: f64,
    target: f64,
) -> Option<[f64; 2]> {
    let truth: HashMap<i64, &GroundTruthFrame> =
        truth.iter().map(|t| (t.timestamp_ns, t)).collect();
    // The scale at which each label lies on the boundary of its region.
    let (mut horizontal, mut vertical) = (Vec::new(), Vec::new());
    for frame in frames {
        let labels = labels_for(frame, &truth);
        let tracks: Vec<&TrackOutput> = frame
            .tracks
            .iter()
            .filter(|t| t.lifecycle == "confirmed" && !t.prediction_only)
            .filter(|t| t.position.len() == 3 && t.covariance.len() == 36)
            .collect();
        let points: Vec<Vector3<f64>> = tracks
            .iter()
            .map(|t| Vector3::new(t.position[0], t.position[1], t.position[2]))
            .collect();
        let objects: Vec<Vector3<f64>> = labels.iter().map(|(_, p)| *p).collect();
        for (i, j) in match_scan(&points, &objects, max_distance_m) {
            let c = &tracks[i].covariance;
            let e = points[i] - objects[j];
            let Some(inverse) = Matrix2::new(c[0], c[1], c[6], c[7]).try_inverse() else {
                continue;
            };
            horizontal.push((e.xy().transpose() * inverse * e.xy())[(0, 0)] / CHI2_2DOF_95);
            vertical.push(e.z * e.z / c[14] / CHI2_1DOF_95);
        }
    }
    let quantile = |mut values: Vec<f64>| {
        values.sort_by(f64::total_cmp);
        let rank = (target * values.len() as f64).ceil() as usize;
        let value = *values.get(rank.clamp(1, values.len().max(1)) - 1)?;
        value.is_finite().then_some(value.max(MIN_POSITION_SCALE))
    };
    Some([quantile(horizontal)?, quantile(vertical)?])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::TrackingMode;
    use crate::eval::GroundTruthObject;
    use crate::input::{LidarBatch, LidarDetection};
    use robot_perception_core::{FrameId, SensorId, Timestamp};

    /// Deterministic standard normal samples (xorshift + Box-Muller).
    struct Gaussian(u64);

    impl Gaussian {
        fn uniform(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }

        fn sample(&mut self) -> f64 {
            let (u, v) = (self.uniform(), self.uniform());
            (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
        }

        fn vector(&mut self, std: f64) -> Vector3<f64> {
            Vector3::new(self.sample(), self.sample(), self.sample()) * std
        }
    }

    fn frame(
        timestamp_ns: i64,
        observations: Vec<Vector3<f64>>,
        tracks: Vec<TrackOutput>,
    ) -> LidarFrameOutput {
        LidarFrameOutput {
            mode: TrackingMode::LidarOnly,
            timestamp_ns,
            tracks,
            observations: observations
                .iter()
                .map(|p| p.iter().copied().collect())
                .collect(),
            associations: Vec::new(),
            unmatched_track_ids: Vec::new(),
            pose_correction: None,
            pose_jump_shift: None,
            heading_shift: None,
            smoothed: false,
            health: None,
        }
    }

    fn labels(timestamp_ns: i64, positions: &[Vector3<f64>]) -> GroundTruthFrame {
        GroundTruthFrame {
            timestamp_ns,
            objects: positions
                .iter()
                .enumerate()
                .map(|(id, p)| GroundTruthObject {
                    truth_id: id as u32,
                    class: 2,
                    position: p.iter().copied().collect(),
                })
                .collect(),
        }
    }

    fn track(position: Vector3<f64>, variance: f64) -> TrackOutput {
        let mut covariance = vec![0.0; 36];
        for k in 0..6 {
            covariance[7 * k] = variance;
        }
        TrackOutput {
            track_id: 1,
            lifecycle: "confirmed".into(),
            state_timestamp_ns: 0,
            last_spatial_update_ns: Some(0),
            last_camera_support_ns: None,
            age_since_spatial_update_ns: 0,
            prediction_only: false,
            position: position.iter().copied().collect(),
            velocity: vec![0.0; 3],
            covariance,
            class_label: Some(2),
            class_prior: None,
            contributing_sensors: vec![1],
            observation_times_count: 10,
            confidence: None,
            nis_average: None,
            id_change_probability: None,
            uncertainty: None,
            duplicate_of: None,
            lasting_error: None,
            out_of_sight: false,
        }
    }

    /// 60 objects 5 m apart for 300 scans; each detection is off by a
    /// per-object constant (std `persistent`) plus white noise (std
    /// `independent`), declared with `declared_std`.
    fn detections(
        persistent: f64,
        independent: f64,
        declared_std: f64,
    ) -> (
        Vec<LidarFrameOutput>,
        Vec<EngineBatch>,
        Vec<GroundTruthFrame>,
    ) {
        let mut rng = Gaussian(0x9e37_79b9_7f4a_7c15);
        let objects: Vec<Vector3<f64>> = (0..60)
            .map(|i| Vector3::new(5.0 * i as f64, 0.0, 0.0))
            .collect();
        let offsets: Vec<Vector3<f64>> = objects.iter().map(|_| rng.vector(persistent)).collect();
        let (mut frames, mut batches, mut truth) = (Vec::new(), Vec::new(), Vec::new());
        for k in 0..300i64 {
            let t = k * 100_000_000;
            let points: Vec<Vector3<f64>> = objects
                .iter()
                .zip(&offsets)
                .map(|(o, b)| o + b + rng.vector(independent))
                .collect();
            batches.push(EngineBatch::Lidar(LidarBatch {
                sensor_id: SensorId::new(1),
                sequence: k as u64,
                event_time: Timestamp::from_nanos(t),
                frame_id: FrameId::new("lidar"),
                detections: points
                    .iter()
                    .map(|p| LidarDetection {
                        position: *p,
                        covariance: Matrix3::identity() * declared_std * declared_std,
                        class_label: None,
                        score: 1.0,
                        shape: None,
                        appearance: None,
                        velocity: None,
                    })
                    .collect(),
                landmarks: Vec::new(),
                sensor_pose: None,
            }));
            frames.push(frame(t, points, Vec::new()));
            truth.push(labels(t, &objects));
        }
        (frames, batches, truth)
    }

    #[test]
    fn detection_errors_separate_persistent_from_independent_error() {
        let (frames, batches, truth) = detections(0.1, 0.2, 0.3);
        let report = detection_errors(&frames, &batches, &truth, 1.0, 5).unwrap();
        for axis in [&report.horizontal, &report.vertical] {
            assert!((axis.declared_variance - 0.09).abs() < 1e-9);
            assert!(
                (0.03..0.05).contains(&axis.independent_variance),
                "{axis:?}"
            );
            assert!(
                (0.005..0.016).contains(&axis.persistent_variance),
                "{axis:?}"
            );
            // White noise decorrelates at once; the offsets never do.
            assert!(
                axis.correlation.iter().all(|c| (0.1..0.35).contains(c)),
                "{axis:?}"
            );
        }
        // Declared wider than the error: the filter keeps the declared one.
        assert_eq!(report.calibration.detection_noise_scale, [1.0, 1.0]);
        // Declared too narrow (0.1 m for 0.2 m): scaled up.
        let (frames, batches, truth) = detections(0.1, 0.2, 0.1);
        let report = detection_errors(&frames, &batches, &truth, 1.0, 5).unwrap();
        let scale = report.calibration.detection_noise_scale;
        assert!(scale.iter().all(|s| (3.0..5.0).contains(s)), "{scale:?}");
    }

    #[test]
    fn detection_errors_need_enough_pairs() {
        let (frames, batches, truth) = detections(0.1, 0.2, 0.3);
        assert!(detection_errors(&frames[..1], &batches, &truth, 1.0, 5).is_none());
    }

    /// 200 scans of 20 tracks off by N(0, 0.2^2) per axis, reported with
    /// `variance`.
    fn noisy_tracks(variance: f64) -> (Vec<LidarFrameOutput>, Vec<GroundTruthFrame>) {
        let mut rng = Gaussian(7);
        let (mut frames, mut truth) = (Vec::new(), Vec::new());
        for k in 0..200i64 {
            let objects: Vec<Vector3<f64>> = (0..20)
                .map(|i| Vector3::new(5.0 * i as f64, 0.0, 0.0))
                .collect();
            let tracks = objects
                .iter()
                .map(|o| track(o + rng.vector(0.2), variance))
                .collect();
            frames.push(frame(k, Vec::new(), tracks));
            truth.push(labels(k, &objects));
        }
        (frames, truth)
    }

    #[test]
    fn coverage_scale_matches_the_error_spread() {
        // Overconfident by 4x and too wide by 4x (variance; 0.04 is right).
        for (variance, expected) in [(0.01, 4.0), (0.16, 0.25)] {
            let (mut frames, truth) = noisy_tracks(variance);
            let scale = coverage_scale(&frames, &truth, 1.0, 0.95).unwrap();
            for s in scale {
                assert!((s / expected - 1.0).abs() < 0.1, "{scale:?}");
            }
            let calibration = NoiseCalibration {
                detection_noise_scale: [1.0, 1.0],
                position_covariance_scale: scale,
            };
            for track in frames.iter_mut().flat_map(|f| f.tracks.iter_mut()) {
                calibration.apply_to_reported(track);
            }
            let report = track_consistency(&frames, &truth, 1.0).unwrap();
            assert!((0.94..0.96).contains(&report.inside_95), "{report:?}");
        }
        assert!(coverage_scale(&[], &[], 1.0, 0.95).is_none());
    }

    #[test]
    fn calibration_validates_and_scales_the_reported_covariance() {
        let mut bad = NoiseCalibration {
            detection_noise_scale: [0.0, 1.0],
            position_covariance_scale: [1.0, 1.0],
        };
        assert!(bad.validate().is_err());
        bad.detection_noise_scale = [1.0, 1.0];
        bad.position_covariance_scale = [1.0, 0.0];
        assert!(bad.validate().is_err());
        let calibration = NoiseCalibration {
            detection_noise_scale: [1.0, 1.0],
            position_covariance_scale: [4.0, 0.25],
        };
        assert!(calibration.validate().is_ok());
        let mut t = track(Vector3::zeros(), 0.01);
        t.covariance[3] = 0.002; // x with vx
        t.covariance[18] = 0.002;
        calibration.apply_to_reported(&mut t);
        let expect = |index: usize, value: f64| {
            assert!((t.covariance[index] - value).abs() < 1e-12, "{index}");
        };
        expect(0, 0.04);
        expect(7, 0.04);
        expect(14, 0.0025);
        expect(3, 0.004);
        expect(18, 0.004);
        expect(21, 0.01);
        assert!((t.uncertainty.unwrap().position_std[2] - 0.05).abs() < 1e-12);
    }
}
