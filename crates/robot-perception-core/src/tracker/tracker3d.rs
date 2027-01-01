//! 3D position tracker with multi-sensor fusion.
//!
//! # State and units
//!
//! The Kalman state is
//!
//! ```text
//! [ x, y, z, vx, vy, vz ]
//! ```
//!
//! with position in **meters** and velocity in **meters per second**.
//! Measurements are positions `[x, y, z]` in meters with a `3x3` covariance in
//! `meters^2`.
//!
//! # Scope
//!
//! This is **position tracking**, not full 3D box tracking: orientation and
//! extent are not estimated because there is no model for them here. All
//! positions are expected to already be expressed in one common tracking
//! frame; batches from other frames are rejected rather than transformed
//! implicitly. Use [`crate::transform::RigidTransform3D`] to bring sensor
//! measurements into the tracking frame before submitting them.
//!
//! Several sensors can update the same track. Each batch is fused
//! sequentially and independently; observations are assumed to have
//! independent noise and correlated observations / track-to-track fusion are
//! out of scope.

use std::collections::BTreeMap;

use nalgebra::{Matrix2, Matrix3, SMatrix, SVector, Vector2, Vector3};

use super::identity_risk::{pair_change_probabilities, IdentityRisk};
use crate::assignment::{linear_assignment, Assignment};
use crate::association::{classes_compatible, mahalanobis_association_cost};
use crate::error::{check_timestamp_order, InputError, TrackerError};
use crate::filter::KalmanFilter;
use crate::lifecycle::TrackLifecycle;
use crate::math::linalg::validate_covariance;
use crate::math::models::{cv_f6, cv_q6, measurement_h3};
use crate::tracker::record_sensor;
use crate::types::{
    ClassLabel, ClassPrior, FrameId, ObservationBatch3D, Position3DObservation, SensorId,
    Timestamp, TrackId, TrackLifecycleState, TrackerConfig,
};

/// Default squared-Mahalanobis gate for a 3D position.
///
/// This is the `0.999` quantile of a chi-square distribution with 3 degrees of
/// freedom (the measurement dimension).
pub const DEFAULT_GATE_SQUARED_MAHALANOBIS: f64 = 16.266;

/// How much cheaper than the gate a pair stays with
/// [`Cartesian3DTrackerConfig::coasting_penalty`].
const COASTING_MARGIN: f64 = 0.01;

/// Motion settings of one class
/// ([`Cartesian3DTrackerConfig::class_motion`]); `None` keeps the common value.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ClassMotion {
    /// In place of [`Cartesian3DTrackerConfig::accel_spectral_density`].
    pub accel_spectral_density: Option<f64>,
    /// In place of [`Cartesian3DTrackerConfig::initial_velocity_variance`].
    pub initial_velocity_variance: Option<f64>,
    /// In place of [`Cartesian3DTrackerConfig::max_association_distance_m`].
    pub max_association_distance_m: Option<f64>,
    /// In place of [`Cartesian3DTrackerConfig::max_speed_mps`]; infinity for
    /// no bound.
    pub max_speed_mps: Option<f64>,
}

/// The motion settings that apply to a track
/// ([`Cartesian3DTrackerConfig::motion_of`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Motion {
    /// Acceleration spectral density, `meters^2 / s^3`.
    pub accel_spectral_density: f64,
    /// Initial velocity variance, `meters^2 / s^2`.
    pub initial_velocity_variance: f64,
    /// Horizontal association gate, metres.
    pub max_association_distance_m: Option<f64>,
    /// Bound on the horizontal speed, m/s.
    pub max_speed_mps: Option<f64>,
}

/// Configuration for [`Cartesian3DTracker`].
#[derive(Debug, Clone, PartialEq)]
pub struct Cartesian3DTrackerConfig {
    /// Shared lifecycle parameters.
    pub common: TrackerConfig,
    /// The single tracking frame this tracker accepts.
    pub frame_id: FrameId,
    /// Acceleration spectral density for the continuous-time white-acceleration
    /// model, in `meters^2 / s^3`.
    pub accel_spectral_density: f64,
    /// Motion settings of single classes, in place of the common ones:
    /// vehicles accelerate harder and drive faster than people walk. A track
    /// of unknown class uses the common values.
    pub class_motion: BTreeMap<ClassLabel, ClassMotion>,
    /// Initial velocity variance in `meters^2 / s^2`.
    pub initial_velocity_variance: f64,
    /// Gating threshold on the **squared** Mahalanobis distance of a 3D
    /// position (measurement dimension 3). Values above this are never
    /// associated.
    pub gate_squared_mahalanobis: f64,
    /// When set, association cost is the horizontal (x, y) distance in metres
    /// between a track's predicted position and an observation, and pairs
    /// farther apart than this are never associated (AB3DMOT and CenterPoint
    /// gate people this way). The squared-Mahalanobis gate still applies.
    ///
    /// A Mahalanobis cost favours tracks with a large covariance: a track
    /// that has coasted, or one just started with an uncertain velocity,
    /// looks closer than a well-observed track at the same distance. A
    /// distance cost and a fixed gate do not. `None` uses the squared
    /// Mahalanobis distance as the cost.
    pub max_association_distance_m: Option<f64>,
    /// Maximum soft cost added when an observation's known class contradicts a
    /// track's [`ClassPrior`]. The added cost is
    /// `class_prior_penalty * prior.confidence`, so a weak prior barely shifts
    /// the association and a strong prior can outweigh a small spatial
    /// difference. Set to `0.0` to disable class-prior influence entirely.
    ///
    /// The prior is never a hard gate; the spatial gate always applies.
    pub class_prior_penalty: f64,
    /// Two-stage association (a matching cascade). When set, tracks observed
    /// within this window before the batch are associated first and the
    /// remaining tracks only compete for the observations left over.
    ///
    /// Without it, a coasting track whose covariance has grown has a smaller
    /// squared Mahalanobis distance than a freshly updated track at the same
    /// place, so two tracks on one object can take the observation from each
    /// other in turn. `None` keeps a single assignment over all tracks.
    pub recent_track_window_ns: Option<i64>,
    /// Association by squared Mahalanobis distance only: added to the cost is this
    /// times `ln(det(H P H^T + R) / det(R))`. Without it, the less certain a
    /// track is, the cheaper every observation near it, so a track that has not
    /// been seen for a while takes those of its neighbours. 1 is the
    /// likelihood, `0.0` disables it. With it, this and the appearance only
    /// decide between tracks: no observation inside the gate is refused for them.
    pub coasting_penalty: f64,
    /// Weight of the appearance term added to the association cost:
    /// `appearance_weight * (1 - cos(track, observation))`, applied when both
    /// the track and the observation carry an embedding. `0.0` disables it.
    /// The spatial gate always applies first.
    pub appearance_weight: f64,
    /// Exponential moving average factor for a track's embedding: the new
    /// embedding is `momentum * old + (1 - momentum) * observed`.
    pub appearance_momentum: f64,
    /// Optional hard gate on the cosine distance `1 - cos`; pairs above it are
    /// never associated (only when both embeddings exist).
    pub appearance_max_distance: Option<f64>,
    /// When set, an unassociated observation closer than this (metres, 3D)
    /// to a confirmed track of the same (or unknown) class does not start a
    /// new track. Detectors often report a second box next to a person; such
    /// boxes otherwise become tracks that later take the person's own
    /// detections. `None` disables it.
    pub min_birth_distance_m: Option<f64>,
    /// With `min_birth_distance_m`: a suppressed observation that keeps
    /// reappearing at the same place is a real neighbour rather than a second
    /// box on the person. After this many sightings (each within
    /// `birth_candidate_radius_m` of the previous one and at most
    /// `birth_candidate_timeout_ns` after it) a track is started. `None`
    /// suppresses such births for as long as the confirmed track is near.
    pub birth_persistence: Option<u32>,
    /// Radius (m) within which a suppressed observation continues a candidate.
    pub birth_candidate_radius_m: f64,
    /// A candidate not seen again within this time (ns) is forgotten.
    pub birth_candidate_timeout_ns: i64,
    /// When set, an observation's measured horizontal velocity
    /// ([`Position3DObservation::velocity`]) updates the track's velocity
    /// after its position, with this standard deviation (m/s, per axis), and
    /// a track started from it begins with that velocity. `None` ignores
    /// measured velocities.
    pub velocity_measurement_std: Option<f64>,
    /// Re-acquisition of tracks that lost their object: after the normal
    /// assignment, a confirmed or lost track that has coasted for a while may
    /// take a leftover observation outside the normal gate, within a radius
    /// that grows with the time since its last observation. The track keeps
    /// its id and is re-initialized at the observation. `None` disables it.
    pub reacquisition: Option<ReacquisitionConfig>,
    /// When nothing is detected for more than 0.5 s (no batches arrive, or
    /// they are empty although at least two objects were seen before), up to
    /// this much of that time (ns) does not count toward
    /// `lost_to_delete_ns`: the sensor was blind, the objects did not leave.
    /// For the first detections after it, `max_association_distance_m` is
    /// larger by 0.5 m per second of this time: objects have turned and
    /// stopped meanwhile. For classes with an association distance of their
    /// own ([`ClassMotion`]) it is longer still along the track's course. 0
    /// counts all time and widens nothing.
    pub outage_hold_ns: i64,
    /// Upper bound on a track's horizontal speed (m/s). A track whose
    /// estimate exceeds it (usually after a wrong association) gets its
    /// velocity scaled down to the bound and its velocity covariance reset
    /// to `initial_velocity_variance`, so it recovers from the next
    /// observations instead of drifting away. `None` disables the check.
    pub max_speed_mps: Option<f64>,
    /// Fixed scale on every observation covariance, from an offline
    /// calibration against labelled data (`robot-perception calibrate`):
    /// `D R D` as in [`NoiseScale::apply`]. [`NoiseScale::ONE`] uses the
    /// covariances as given. The adaptive scale, if any, multiplies it.
    pub measurement_noise_scale: NoiseScale,
    /// Adapts each sensor's measurement covariance to the observed
    /// innovations ([`AdaptiveNoiseConfig`]). `None` uses the covariances as
    /// given.
    pub adaptive_noise: Option<AdaptiveNoiseConfig>,
}

/// Online adaptation of the measurement covariance
/// ([`Cartesian3DTrackerConfig::adaptive_noise`]).
///
/// Each sensor's observation covariances are scaled before they are used
/// (gating, association cost, update, track start): `R' = D R D` with
/// `D = diag(sqrt(h), sqrt(h), sqrt(v))`, one scale `h` for the horizontal
/// axes and one `v` for the vertical axis ([`NoiseScale`]). Detectors are
/// usually far more precise in height (a box centre barely moves) than in
/// position on the ground, so one shared scale would be pulled by the wrong
/// axis.
///
/// After every batch with updates of established tracks each scale moves
/// by stochastic approximation (Robbins-Monro) in the log domain,
///
/// ```text
/// ln h <- ln h + gain * (mean(min(nu_x^2 / S_xx, c) + min(nu_y^2 / S_yy, c)) / 2 - 1)
/// ln v <- ln v + gain * (mean(min(nu_z^2 / S_zz, c)) - 1)
/// ```
///
/// where `nu` is the innovation, `S = H P H^T + R'` its predicted
/// covariance, the mean runs over the batch's updates and `c` is
/// `max_normalized_innovation`. One step per batch keeps the rate
/// independent of how many objects are in view, and the clip keeps a single
/// wrong association from inflating the scale. The fixed point is the scale
/// at which every axis's normalized innovation squared averages 1 (about 1
/// with the clip).
///
/// By default the scales only grow (`min_scale = 1`). Innovations that are
/// too large reliably show that the covariance is too small. Innovations
/// that are too small do not show that it is too large: detection errors
/// shared by neighbouring scans of the same object (correlated noise, a box
/// offset that stays with a person) hardly appear in the innovation, so a
/// scale shrunk to match the innovations makes the covariance overconfident
/// against the true positions. On CODa (human labels) shrinking took the fraction of labels
/// inside the 95 % ellipse from 0.95 to 0.79 (`docs/operations.md`). Set
/// `min_scale` below 1 only when the detection errors are known to be
/// independent from scan to scan. Only the measurement covariance is
/// adapted; the motion model (`accel_spectral_density`) is assumed right.
#[derive(Debug, Clone, PartialEq)]
pub struct AdaptiveNoiseConfig {
    /// Step size of the log-scale update per batch.
    pub gain: f64,
    /// Per-axis normalized innovations squared are clipped to this before
    /// they are averaged.
    pub max_normalized_innovation: f64,
    /// Smallest scale. 1 (the default) only ever inflates the covariance.
    pub min_scale: f64,
    /// Largest scale.
    pub max_scale: f64,
    /// Only updates of tracks with at least this many distinct observation
    /// times before the update adapt the scale: the innovations of a young
    /// track are dominated by its unknown initial velocity.
    pub min_track_observations: u32,
}

impl Default for AdaptiveNoiseConfig {
    fn default() -> Self {
        AdaptiveNoiseConfig {
            gain: 0.05,
            max_normalized_innovation: 9.0,
            min_scale: 1.0,
            max_scale: 100.0,
            min_track_observations: 3,
        }
    }
}

impl AdaptiveNoiseConfig {
    /// Validates the parameters.
    pub fn validate(&self) -> Result<(), InputError> {
        if !(self.gain.is_finite() && self.gain > 0.0 && self.gain <= 1.0) {
            return Err(InputError::InvalidConfig {
                reason: "adaptive_noise.gain must be in (0, 1]",
            });
        }
        if !(self.max_normalized_innovation.is_finite() && self.max_normalized_innovation > 1.0) {
            return Err(InputError::InvalidConfig {
                reason: "adaptive_noise.max_normalized_innovation must be finite and > 1",
            });
        }
        if !(self.min_scale.is_finite()
            && self.min_scale > 0.0
            && self.max_scale.is_finite()
            && self.max_scale >= self.min_scale)
        {
            return Err(InputError::InvalidConfig {
                reason: "adaptive_noise needs finite 0 < min_scale <= max_scale",
            });
        }
        if !(self.min_scale..=self.max_scale).contains(&1.0) {
            return Err(InputError::InvalidConfig {
                reason: "adaptive_noise scale range must contain 1",
            });
        }
        Ok(())
    }
}

/// Parameters of [`Cartesian3DTrackerConfig::reacquisition`].
#[derive(Debug, Clone, PartialEq)]
pub struct ReacquisitionConfig {
    /// Only tracks unobserved for at least this long (ns) are re-acquired;
    /// a track that missed a single scan is left to the normal association.
    pub min_coast_ns: i64,
    /// Search radius (m, horizontal) at `min_coast_ns`.
    pub base_distance_m: f64,
    /// Growth of the search radius (m per second of coasting): how fast the
    /// object may have moved in a way the motion model did not predict.
    pub growth_mps: f64,
    /// Upper bound on the search radius (m).
    pub max_distance_m: f64,
}

impl Default for ReacquisitionConfig {
    fn default() -> Self {
        ReacquisitionConfig {
            min_coast_ns: 200_000_000,
            base_distance_m: 1.0,
            growth_mps: 1.0,
            max_distance_m: 3.0,
        }
    }
}

impl ReacquisitionConfig {
    /// Validates the parameters.
    pub fn validate(&self) -> Result<(), InputError> {
        if self.min_coast_ns < 0 {
            return Err(InputError::InvalidConfig {
                reason: "reacquisition.min_coast_ns must be >= 0",
            });
        }
        if !self.base_distance_m.is_finite() || self.base_distance_m <= 0.0 {
            return Err(InputError::InvalidConfig {
                reason: "reacquisition.base_distance_m must be finite and > 0",
            });
        }
        if !self.growth_mps.is_finite() || self.growth_mps < 0.0 {
            return Err(InputError::InvalidConfig {
                reason: "reacquisition.growth_mps must be finite and >= 0",
            });
        }
        if !self.max_distance_m.is_finite() || self.max_distance_m < self.base_distance_m {
            return Err(InputError::InvalidConfig {
                reason: "reacquisition.max_distance_m must be finite and >= base_distance_m",
            });
        }
        Ok(())
    }

    /// Search radius (m) for a track unobserved for `coast_ns`.
    pub fn radius_m(&self, coast_ns: i64) -> f64 {
        let extra_s = (coast_ns - self.min_coast_ns).max(0) as f64 / 1.0e9;
        (self.base_distance_m + self.growth_mps * extra_s).min(self.max_distance_m)
    }
}

/// Weight of the newest update in a track's normalized innovation squared
/// average ([`Track3DSnapshot::nis_average`]).
pub const NIS_AVERAGE_WEIGHT: f64 = 0.2;

/// Default of [`Cartesian3DTrackerConfig::outage_hold_ns`].
pub const DEFAULT_OUTAGE_HOLD_NS: i64 = 3_000_000_000;

/// Time without any detection after which the sensor counts as blind.
const OUTAGE_MIN_NS: i64 = 500_000_000;

/// How much further from its prediction a track may take a detection right
/// after an outage (m per second of it). All tracks compete for the detections
/// then, so this mixes up fewer of them than it would for a single lost track.
const OUTAGE_WIDENING_MPS: f64 = 0.5;

/// Vehicles brake and accelerate meanwhile. Along its course, a track of a
/// class with an association distance of its own may be further off by this
/// share of the way it would have gone while nothing was seen.
const OUTAGE_COURSE_SHARE: f64 = 0.6;

/// Slower tracks (m/s) have no reliable course.
const MIN_COURSE_MPS: f64 = 1.0;

/// How a track's horizontal distance to a detection is measured.
#[derive(Debug, Clone, Copy, Default)]
struct Reach {
    /// Unit vector of the course, and by how much distances along it are
    /// divided.
    course: Option<([f64; 2], f64)>,
}

impl Reach {
    /// `gate`: the association distance (m) across the course.
    fn along_course(state: &SVector<f64, 6>, blind_s: f64, gate: f64) -> Self {
        let speed = state[3].hypot(state[4]);
        if speed <= MIN_COURSE_MPS || blind_s <= 0.0 {
            return Self::default();
        }
        let stretch = 1.0 + OUTAGE_COURSE_SHARE * speed * blind_s / gate;
        Self {
            course: Some(([state[3] / speed, state[4] / speed], stretch)),
        }
    }

    fn distance(&self, state: &SVector<f64, 6>, position: &Vector3<f64>) -> f64 {
        let (dx, dy) = (position.x - state[0], position.y - state[1]);
        match self.course {
            None => dx.hypot(dy),
            Some(([ux, uy], stretch)) => ((dx * ux + dy * uy) / stretch).hypot(dx * uy - dy * ux),
        }
    }
}

impl Default for Cartesian3DTrackerConfig {
    fn default() -> Self {
        Cartesian3DTrackerConfig {
            common: TrackerConfig::default(),
            frame_id: FrameId::new("world"),
            accel_spectral_density: 1.0,
            class_motion: BTreeMap::new(),
            initial_velocity_variance: 4.0,
            gate_squared_mahalanobis: DEFAULT_GATE_SQUARED_MAHALANOBIS,
            max_association_distance_m: None,
            class_prior_penalty: 8.0,
            recent_track_window_ns: None,
            coasting_penalty: 0.0,
            appearance_weight: 0.0,
            appearance_momentum: 0.9,
            appearance_max_distance: None,
            min_birth_distance_m: None,
            birth_persistence: None,
            birth_candidate_radius_m: 0.5,
            birth_candidate_timeout_ns: 300_000_000,
            velocity_measurement_std: None,
            reacquisition: None,
            outage_hold_ns: DEFAULT_OUTAGE_HOLD_NS,
            max_speed_mps: None,
            measurement_noise_scale: NoiseScale::ONE,
            adaptive_noise: None,
        }
    }
}

impl Cartesian3DTrackerConfig {
    /// The motion settings for a track of this class: its own where set, the
    /// common ones otherwise.
    pub fn motion_of(&self, class: Option<ClassLabel>) -> Motion {
        let own = class
            .and_then(|class| self.class_motion.get(&class))
            .copied()
            .unwrap_or_default();
        Motion {
            accel_spectral_density: own
                .accel_spectral_density
                .unwrap_or(self.accel_spectral_density),
            initial_velocity_variance: own
                .initial_velocity_variance
                .unwrap_or(self.initial_velocity_variance),
            max_association_distance_m: own
                .max_association_distance_m
                .or(self.max_association_distance_m),
            max_speed_mps: own.max_speed_mps.or(self.max_speed_mps),
        }
    }

    /// Validates the configuration.
    pub fn validate(&self) -> Result<(), InputError> {
        self.common.validate()?;
        if !self.accel_spectral_density.is_finite() || self.accel_spectral_density < 0.0 {
            return Err(InputError::InvalidConfig {
                reason: "accel_spectral_density must be finite and >= 0",
            });
        }
        for own in self.class_motion.values() {
            let positive = |v: Option<f64>| !matches!(v, Some(v) if v.is_nan() || v <= 0.0);
            if matches!(own.accel_spectral_density, Some(q) if !q.is_finite() || q < 0.0)
                || !positive(own.initial_velocity_variance)
                || matches!(own.initial_velocity_variance, Some(v) if v.is_infinite())
                || !positive(own.max_association_distance_m)
                || matches!(own.max_association_distance_m, Some(d) if d.is_infinite())
                || !positive(own.max_speed_mps)
            {
                return Err(InputError::InvalidConfig {
                    reason: "class_motion values must be > 0 (accel_spectral_density >= 0)",
                });
            }
        }
        if !self.initial_velocity_variance.is_finite() || self.initial_velocity_variance <= 0.0 {
            return Err(InputError::InvalidConfig {
                reason: "initial_velocity_variance must be finite and > 0",
            });
        }
        if !self.gate_squared_mahalanobis.is_finite() || self.gate_squared_mahalanobis <= 0.0 {
            return Err(InputError::InvalidConfig {
                reason: "gate_squared_mahalanobis must be finite and > 0",
            });
        }
        if matches!(self.max_association_distance_m, Some(d) if !d.is_finite() || d <= 0.0) {
            return Err(InputError::InvalidConfig {
                reason: "max_association_distance_m must be finite and > 0",
            });
        }
        if !self.class_prior_penalty.is_finite() || self.class_prior_penalty < 0.0 {
            return Err(InputError::InvalidConfig {
                reason: "class_prior_penalty must be finite and >= 0",
            });
        }
        if !self.coasting_penalty.is_finite() || self.coasting_penalty < 0.0 {
            return Err(InputError::InvalidConfig {
                reason: "coasting_penalty must be finite and >= 0",
            });
        }
        if !self.appearance_weight.is_finite() || self.appearance_weight < 0.0 {
            return Err(InputError::InvalidConfig {
                reason: "appearance_weight must be finite and >= 0",
            });
        }
        if !(0.0..1.0).contains(&self.appearance_momentum) {
            return Err(InputError::InvalidConfig {
                reason: "appearance_momentum must be in [0, 1)",
            });
        }
        if matches!(self.appearance_max_distance, Some(d) if !d.is_finite() || d <= 0.0) {
            return Err(InputError::InvalidConfig {
                reason: "appearance_max_distance must be finite and > 0",
            });
        }
        if matches!(self.min_birth_distance_m, Some(d) if !d.is_finite() || d <= 0.0) {
            return Err(InputError::InvalidConfig {
                reason: "min_birth_distance_m must be finite and > 0",
            });
        }
        if matches!(self.birth_persistence, Some(n) if n < 2) {
            return Err(InputError::InvalidConfig {
                reason: "birth_persistence must be >= 2",
            });
        }
        if !self.birth_candidate_radius_m.is_finite() || self.birth_candidate_radius_m <= 0.0 {
            return Err(InputError::InvalidConfig {
                reason: "birth_candidate_radius_m must be finite and > 0",
            });
        }
        if self.birth_candidate_timeout_ns <= 0 {
            return Err(InputError::InvalidConfig {
                reason: "birth_candidate_timeout_ns must be > 0",
            });
        }
        if matches!(self.velocity_measurement_std, Some(s) if !s.is_finite() || s <= 0.0) {
            return Err(InputError::InvalidConfig {
                reason: "velocity_measurement_std must be finite and > 0",
            });
        }
        if matches!(self.recent_track_window_ns, Some(window) if window <= 0) {
            return Err(InputError::InvalidConfig {
                reason: "recent_track_window_ns must be > 0",
            });
        }
        if self.outage_hold_ns < 0 {
            return Err(InputError::InvalidConfig {
                reason: "outage_hold_ns must be >= 0",
            });
        }
        if let Some(reacquisition) = &self.reacquisition {
            reacquisition.validate()?;
        }
        if matches!(self.max_speed_mps, Some(s) if !s.is_finite() || s <= 0.0) {
            return Err(InputError::InvalidConfig {
                reason: "max_speed_mps must be finite and > 0",
            });
        }
        let scale = &self.measurement_noise_scale;
        if !(scale.horizontal.is_finite()
            && scale.horizontal > 0.0
            && scale.vertical.is_finite()
            && scale.vertical > 0.0)
        {
            return Err(InputError::InvalidConfig {
                reason: "measurement_noise_scale must be finite and > 0",
            });
        }
        if let Some(adaptive) = &self.adaptive_noise {
            adaptive.validate()?;
        }
        Ok(())
    }
}

/// Snapshot of one 3D track at a point in time.
#[derive(Debug, Clone, PartialEq)]
pub struct Track3DSnapshot {
    /// Track identifier.
    pub track_id: TrackId,
    /// Lifecycle state.
    pub lifecycle: TrackLifecycleState,
    /// Time the state estimate refers to.
    pub state_timestamp: Timestamp,
    /// Time of the most recent observation.
    pub last_observation_timestamp: Option<Timestamp>,
    /// Sensor that produced the most recent observation.
    pub last_update_sensor: Option<SensorId>,
    /// Distinct sensors that have contributed observations (bounded).
    pub contributing_sensors: Vec<SensorId>,
    /// Class label derived from positional observations, if known.
    pub class_label: Option<ClassLabel>,
    /// Soft class prior supplied by an auxiliary source (for example camera
    /// evidence). Never a hard gate.
    pub class_prior: Option<ClassPrior>,
    /// Whether this track was updated by an observation in the last processed
    /// batch.
    pub updated_in_last_batch: bool,
    /// Number of distinct observation timestamps seen by this track. Used for
    /// confirmation and independent of how many sensors reported.
    pub observation_times_count: u32,
    /// Estimated position in meters.
    pub position: Vector3<f64>,
    /// Estimated velocity in meters per second.
    pub velocity: Vector3<f64>,
    /// Full state estimate `[x, y, z, vx, vy, vz]`.
    pub state: SVector<f64, 6>,
    /// Full state covariance.
    pub covariance: SMatrix<f64, 6, 6>,
    /// Moving average (weight [`NIS_AVERAGE_WEIGHT`]) of the normalized
    /// innovation squared of the track's position updates: the squared
    /// Mahalanobis distance of each associated observation from the
    /// prediction. For a consistent filter its expectation is 3 (the
    /// measurement dimension); a value well above means the covariance is
    /// too small for the actual errors (the motion or the detector is noisier
    /// than modelled). `None` before the first update.
    pub nis_average: Option<f64>,
    /// Probability (0-1) that the track moved from one person or object to another
    /// within the last second, judged from how uncertain its associations
    /// were: distance to the prediction, time without detections, and how
    /// good the best alternative assignment was. Calibrated for pedestrians
    /// at 10 Hz associated by distance within 1 m; coarser for classes with an
    /// association distance of their own ([`ClassMotion`]), such as vehicles.
    pub id_change_probability: f64,
}

impl Track3DSnapshot {
    /// Returns `true` when the estimate is a prediction not backed by an
    /// observation at [`Track3DSnapshot::state_timestamp`].
    pub fn is_prediction_only(&self) -> bool {
        self.last_observation_timestamp != Some(self.state_timestamp)
    }
}

/// Outcome of associating one observation of a batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObservationOutcome {
    /// Matched an existing track and updated it.
    Updated,
    /// Did not match and spawned a new track.
    Spawned,
    /// Did not match and did not spawn a track.
    Unmatched,
    /// Matched a coasting track outside the normal gate
    /// ([`Cartesian3DTrackerConfig::reacquisition`]); the track was
    /// re-initialized at the observation and kept its id.
    Reacquired,
}

/// Association diagnostic for one observation of a batch.
#[derive(Debug, Clone, PartialEq)]
pub struct ObservationAssociation {
    /// Index of the observation within its batch.
    pub observation_index: usize,
    /// Track it updated or spawned, if any.
    pub track_id: Option<TrackId>,
    /// What happened to the observation.
    pub outcome: ObservationOutcome,
    /// Assignment cost used for this observation, when it was matched. For
    /// position tracking this is the squared Mahalanobis distance plus any soft
    /// class-prior penalty.
    pub cost: Option<f64>,
}

/// Diagnostic report for one processed 3D batch.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchReport3D {
    /// Batch timestamp.
    pub timestamp: Timestamp,
    /// Sensor that produced the batch.
    pub sensor_id: SensorId,
    /// One entry per observation, in batch order.
    pub associations: Vec<ObservationAssociation>,
    /// Tracks that were not matched by any observation in this batch.
    pub unmatched_track_ids: Vec<TrackId>,
    /// Tracks removed because their filter failed numerically (or produced
    /// non-finite values). The rest of the batch is processed normally.
    /// Includes failures during [`Cartesian3DTracker::predict_to`] since the
    /// previous batch.
    pub failed_track_ids: Vec<TrackId>,
    /// Tracks whose velocity exceeded
    /// [`Cartesian3DTrackerConfig::max_speed_mps`] and was reset.
    pub speed_clamped_track_ids: Vec<TrackId>,
    /// Mean normalized innovation squared over this batch's updates (see
    /// [`Track3DSnapshot::nis_average`]); `None` without updates.
    pub mean_nis: Option<f64>,
    /// With [`Cartesian3DTrackerConfig::adaptive_noise`]: the scale applied
    /// to this batch's observation covariances, and the sensor's scale after
    /// adapting to the batch.
    pub noise_scale: Option<(NoiseScale, NoiseScale)>,
}

/// Adaptive measurement-noise scales of one sensor
/// ([`AdaptiveNoiseConfig`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoiseScale {
    /// Scale of the horizontal (x, y) variances.
    pub horizontal: f64,
    /// Scale of the vertical (z) variance.
    pub vertical: f64,
}

impl NoiseScale {
    /// No scaling.
    pub const ONE: NoiseScale = NoiseScale {
        horizontal: 1.0,
        vertical: 1.0,
    };

    /// `D R D` with `D = diag(sqrt(h), sqrt(h), sqrt(v))`.
    pub fn apply(&self, covariance: &Matrix3<f64>) -> Matrix3<f64> {
        let d = Vector3::new(
            self.horizontal.sqrt(),
            self.horizontal.sqrt(),
            self.vertical.sqrt(),
        );
        Matrix3::from_fn(|r, c| covariance[(r, c)] * d[r] * d[c])
    }
}

#[derive(Debug, Clone)]
struct Track3D {
    id: TrackId,
    filter: KalmanFilter<6, 3>,
    lifecycle: TrackLifecycle,
    class_label: Option<ClassLabel>,
    class_prior: Option<ClassPrior>,
    state_timestamp: Timestamp,
    last_update_sensor: Option<SensorId>,
    contributing_sensors: Vec<SensorId>,
    updated_this_batch: bool,
    /// Unit-norm appearance embedding (EMA of associated observations).
    appearance: Option<Vec<f32>>,
    /// Moving average of the normalized innovation squared.
    nis_average: Option<f64>,
    /// Position of the most recent associated observation.
    last_observed_position: Vector3<f64>,
    /// How likely the track recently changed the person.
    identity_risk: IdentityRisk,
    /// The tracker's `blind_ns` at the most recent observation.
    blind_at_observation: i64,
    /// The sensor cannot see where the track is
    /// ([`Cartesian3DTracker::set_hidden`]).
    hidden: bool,
    /// How long (ns, up to `outage_hold_ns`) it has been like that since the
    /// most recent observation.
    hidden_ns: i64,
}

/// Whether a track of the observation's class (or one of unknown class) is
/// closer to it than `distance` (m, 3D).
fn near_same_class(
    tracks: &[(Vector3<f64>, Option<ClassLabel>)],
    observation: &Position3DObservation,
    distance: f64,
) -> bool {
    tracks.iter().any(|(position, class)| {
        classes_compatible(*class, observation.class_label)
            && (position - observation.position).norm() < distance
    })
}

/// A suppressed birth that may turn out to be a real neighbour.
#[derive(Debug, Clone)]
struct BirthCandidate {
    position: Vector3<f64>,
    class_label: Option<ClassLabel>,
    last_seen: Timestamp,
    sightings: u32,
}

/// Measurement matrix of a horizontal velocity `[vx, vy]` on the state
/// `[x, y, z, vx, vy, vz]`.
fn velocity_h() -> SMatrix<f64, 2, 6> {
    let mut h = SMatrix::<f64, 2, 6>::zeros();
    h[(0, 3)] = 1.0;
    h[(1, 4)] = 1.0;
    h
}

/// Unit-norm copy of an embedding; `None` for missing, empty, non-finite or
/// zero vectors.
fn normalized(vector: Option<&[f32]>) -> Option<Vec<f32>> {
    let vector = vector?;
    if vector.is_empty() || !vector.iter().all(|v| v.is_finite()) {
        return None;
    }
    let norm = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
    (norm > 0.0).then(|| vector.iter().map(|v| v / norm).collect())
}

/// Cosine distance `1 - cos` between a unit-norm track embedding and an
/// observation embedding; `None` when either is missing or the sizes differ.
fn cosine_distance(track: Option<&[f32]>, observation: Option<&[f32]>) -> Option<f64> {
    let (track, observation) = (track?, normalized(observation)?);
    if track.len() != observation.len() {
        return None;
    }
    let cos: f32 = track.iter().zip(&observation).map(|(a, b)| a * b).sum();
    Some(f64::from(1.0 - cos.clamp(-1.0, 1.0)))
}

/// Assigns the rows flagged `first` before the others: stage one solves
/// `first` rows against all columns, stage two the remaining rows against the
/// columns stage one left unmatched.
fn cascade_assignment(
    costs: &[Vec<f64>],
    num_columns: usize,
    first: &[bool],
    unmatched_row_cost: f64,
) -> Result<Assignment, crate::error::NumericError> {
    let (stage_one_rows, stage_two_rows): (Vec<usize>, Vec<usize>) =
        (0..costs.len()).partition(|&i| first[i]);
    let stage_one_costs: Vec<Vec<f64>> = stage_one_rows.iter().map(|&i| costs[i].clone()).collect();
    let stage_one = linear_assignment(&stage_one_costs, num_columns, unmatched_row_cost, 0.0)?;

    let columns = stage_one.unmatched_columns.clone();
    let stage_two_costs: Vec<Vec<f64>> = stage_two_rows
        .iter()
        .map(|&i| columns.iter().map(|&j| costs[i][j]).collect())
        .collect();
    let stage_two = linear_assignment(&stage_two_costs, columns.len(), unmatched_row_cost, 0.0)?;

    let mut pairs: Vec<(usize, usize)> = stage_one
        .pairs
        .iter()
        .map(|&(r, c)| (stage_one_rows[r], c))
        .chain(
            stage_two
                .pairs
                .iter()
                .map(|&(r, c)| (stage_two_rows[r], columns[c])),
        )
        .collect();
    pairs.sort_unstable();
    let mut unmatched_rows: Vec<usize> = stage_one
        .unmatched_rows
        .iter()
        .map(|&r| stage_one_rows[r])
        .chain(stage_two.unmatched_rows.iter().map(|&r| stage_two_rows[r]))
        .collect();
    unmatched_rows.sort_unstable();
    let mut unmatched_columns: Vec<usize> = stage_two
        .unmatched_columns
        .iter()
        .map(|&c| columns[c])
        .collect();
    unmatched_columns.sort_unstable();
    Ok(Assignment {
        pairs,
        unmatched_rows,
        unmatched_columns,
    })
}

/// Constant-velocity tracker for 3D positions in one common frame.
///
/// Several sensors may update the same track; see the module documentation for
/// the fusion assumptions.
#[derive(Debug, Clone)]
pub struct Cartesian3DTracker {
    config: Cartesian3DTrackerConfig,
    tracks: Vec<Track3D>,
    next_track_id: u64,
    last_time: Option<Timestamp>,
    /// Time and number of detections of the last batch that had any.
    last_detections: Option<(Timestamp, usize)>,
    /// Batches without detections since then.
    empty_batches: bool,
    /// Total time (ns) of the outages that are over, each up to
    /// `outage_hold_ns`.
    blind_ns: i64,
    last_sequence: BTreeMap<SensorId, u64>,
    birth_candidates: Vec<BirthCandidate>,
    /// Tracks removed after a filter failure, not yet reported.
    failed_since_report: Vec<TrackId>,
    /// Per sensor: the logs of the adaptive measurement-noise scales
    /// (horizontal, vertical).
    noise_log_scale: BTreeMap<SensorId, [f64; 2]>,
}

/// Coordinates (m) and velocities (m/s) beyond this are no measurement: it is more than any map projection or ECEF needs, and
/// with much larger ones the sums over all tracks overflow.
const MAX_MAGNITUDE: f64 = 1e8;

/// Whether a detection can be used: finite, of a possible size, and with a
/// positive definite covariance.
pub fn validate_detection(
    position: &Vector3<f64>,
    velocity: Option<&Vector2<f64>>,
    covariance: &Matrix3<f64>,
) -> Result<(), TrackerError> {
    for (values, context) in [
        (Some(position.as_slice()), "position3d position"),
        (velocity.map(|v| v.as_slice()), "position3d velocity"),
    ] {
        let values = values.unwrap_or_default();
        if !values.iter().all(|x| x.is_finite()) {
            return Err(InputError::NonFiniteValue { context }.into());
        }
        if values.iter().any(|x| x.abs() > MAX_MAGNITUDE) {
            return Err(InputError::InconsistentObservation {
                reason: "a position or velocity is impossibly large",
            }
            .into());
        }
    }
    validate_covariance(covariance, "position3d measurement covariance")
}

impl Cartesian3DTracker {
    /// Creates a tracker, validating the configuration.
    pub fn new(config: Cartesian3DTrackerConfig) -> Result<Self, TrackerError> {
        config.validate()?;
        Ok(Cartesian3DTracker {
            config,
            tracks: Vec::new(),
            next_track_id: 1,
            last_time: None,
            last_detections: None,
            empty_batches: false,
            blind_ns: 0,
            last_sequence: BTreeMap::new(),
            birth_candidates: Vec::new(),
            failed_since_report: Vec::new(),
            noise_log_scale: BTreeMap::new(),
        })
    }

    /// The tracking frame this tracker is bound to.
    pub fn frame_id(&self) -> &FrameId {
        &self.config.frame_id
    }

    /// Number of tracks currently alive.
    pub fn active_track_count(&self) -> usize {
        self.tracks.len()
    }

    /// Current tracker time, if any batch has been processed.
    pub fn current_time(&self) -> Option<Timestamp> {
        self.last_time
    }

    /// Immutable access to the configuration.
    pub fn config(&self) -> &Cartesian3DTrackerConfig {
        &self.config
    }

    /// Current snapshots of every live track.
    pub fn snapshots(&self) -> Vec<Track3DSnapshot> {
        self.tracks
            .iter()
            .map(|track| self.snapshot_of(track))
            .collect()
    }

    /// Forgets every track, the current time and the per-sensor sequence
    /// numbers, keeping the configuration and the adaptive noise scales
    /// (they describe the sensors, not the timeline). Track ids continue from where
    /// they were, so an id is never reused.
    ///
    /// Use it to recover from a broken timeline (a log replayed from the
    /// start, a simulator reset, a sensor clock jump): afterwards the next
    /// batch is accepted whatever its timestamp and sequence.
    pub fn reset(&mut self) {
        self.tracks.clear();
        self.last_time = None;
        self.last_detections = None;
        self.empty_batches = false;
        self.blind_ns = 0;
        self.last_sequence.clear();
        self.birth_candidates.clear();
        self.failed_since_report.clear();
    }

    /// The adaptive measurement-noise scales of `sensor`
    /// ([`Cartesian3DTrackerConfig::adaptive_noise`]); 1 before its first
    /// adaptation and without adaptation.
    pub fn adaptive_noise_scale(&self, sensor: SensorId) -> NoiseScale {
        self.noise_log_scale
            .get(&sensor)
            .map_or(NoiseScale::ONE, |[h, v]| NoiseScale {
                horizontal: h.exp(),
                vertical: v.exp(),
            })
    }

    /// Advances every live track to `timestamp` without any observation.
    pub fn predict_to(&mut self, timestamp: Timestamp) -> Result<(), TrackerError> {
        let backup = self.clone();
        match self.predict_to_inner(timestamp) {
            Ok(()) => Ok(()),
            Err(error) => {
                *self = backup;
                Err(error)
            }
        }
    }

    /// Predicts, associates and updates using one sensor batch.
    ///
    /// Each batch is fused independently, so sensors running at different
    /// rates (or at the same instant) update tracks sequentially. Invalid
    /// input is rejected before any state change and the operation rolls back
    /// on error.
    pub fn process_batch(
        &mut self,
        batch: &ObservationBatch3D,
    ) -> Result<Vec<Track3DSnapshot>, TrackerError> {
        self.validate_batch(batch)?;
        self.run_transactional(|tracker| {
            tracker
                .process_batch_inner(batch)
                .map(|(snapshots, _report)| snapshots)
        })
    }

    /// Like [`Cartesian3DTracker::process_batch`] but also returns a
    /// [`BatchReport3D`] describing which observation matched which track.
    ///
    /// The report is intended for the engine/SDK layer, which needs to attach
    /// per-detection metadata (for example a 3D box shape) to the tracks that
    /// were updated or created.
    pub fn process_batch_reported(
        &mut self,
        batch: &ObservationBatch3D,
    ) -> Result<(Vec<Track3DSnapshot>, BatchReport3D), TrackerError> {
        self.validate_batch(batch)?;
        self.run_transactional(|tracker| tracker.process_batch_inner(batch))
    }

    /// Runs `operation` against a clone of the tracker and restores the clone
    /// if it returns an error, so a failed batch never leaves partial state.
    fn run_transactional<T>(
        &mut self,
        operation: impl FnOnce(&mut Self) -> Result<T, TrackerError>,
    ) -> Result<T, TrackerError> {
        let backup = self.clone();
        match operation(self) {
            Ok(value) => Ok(value),
            Err(error) => {
                *self = backup;
                Err(error)
            }
        }
    }

    /// Says which tracks the sensor cannot see now, as part of its view is
    /// covered; all others are in view. Until they are seen again or said to
    /// be in view they are treated as in an outage
    /// ([`Cartesian3DTrackerConfig::outage_hold_ns`]).
    pub fn set_hidden(&mut self, hidden: impl Fn(&Track3DSnapshot) -> bool) {
        let flags: Vec<bool> = self
            .tracks
            .iter()
            .map(|t| hidden(&self.snapshot_of(t)))
            .collect();
        for (track, hidden) in self.tracks.iter_mut().zip(flags) {
            track.hidden = hidden && !track.updated_this_batch;
        }
    }

    /// Moves every track by `transform` within the tracking frame: use it
    /// when the frame itself jumped (the ego pose was corrected at once), so
    /// that the tracks stay where they were relative to the sensor.
    pub fn move_tracks(&mut self, transform: &crate::RigidTransform3D) -> Result<(), TrackerError> {
        let r = transform.rotation();
        let mut d = SMatrix::<f64, 6, 6>::zeros();
        d.fixed_view_mut::<3, 3>(0, 0).copy_from(r);
        d.fixed_view_mut::<3, 3>(3, 3).copy_from(r);
        let mut moved = self.tracks.clone();
        for track in &mut moved {
            let mut state = d * track.filter.state();
            for k in 0..3 {
                state[k] += transform.translation()[k];
            }
            let covariance = d * track.filter.covariance() * d.transpose();
            track
                .filter
                .set_estimate(state, 0.5 * (covariance + covariance.transpose()))?;
            track.last_observed_position =
                transform.transform_position(&track.last_observed_position);
        }
        self.tracks = moved;
        for candidate in &mut self.birth_candidates {
            candidate.position = transform.transform_position(&candidate.position);
        }
        Ok(())
    }

    /// Sets or replaces a track's soft class prior.
    ///
    /// Returns `false` (and changes nothing) when no such track exists or when
    /// `confidence` is not finite. `confidence` is clamped to `[0, 1]`.
    pub fn set_class_prior(
        &mut self,
        track_id: TrackId,
        label: ClassLabel,
        confidence: f64,
    ) -> bool {
        if !confidence.is_finite() {
            return false;
        }
        let confidence = confidence.clamp(0.0, 1.0);
        if let Some(track) = self.tracks.iter_mut().find(|track| track.id == track_id) {
            track.class_prior = Some(ClassPrior { label, confidence });
            true
        } else {
            false
        }
    }

    /// Removes a track's soft class prior. Returns `false` if there is no such
    /// track.
    pub fn clear_class_prior(&mut self, track_id: TrackId) -> bool {
        if let Some(track) = self.tracks.iter_mut().find(|track| track.id == track_id) {
            track.class_prior = None;
            true
        } else {
            false
        }
    }

    /// Returns a track's current soft class prior.
    pub fn class_prior(&self, track_id: TrackId) -> Option<ClassPrior> {
        self.tracks
            .iter()
            .find(|track| track.id == track_id)
            .and_then(|track| track.class_prior)
    }

    fn validate_batch(&self, batch: &ObservationBatch3D) -> Result<(), TrackerError> {
        if batch.frame_id != self.config.frame_id {
            return Err(InputError::FrameMismatch {
                expected: self.config.frame_id.to_string(),
                found: batch.frame_id.to_string(),
            }
            .into());
        }
        check_timestamp_order(self.last_time, batch.timestamp)?;
        if let Some(&last_seen) = self.last_sequence.get(&batch.sensor_id) {
            if batch.sequence <= last_seen {
                return Err(InputError::DuplicateBatch {
                    sensor: batch.sensor_id,
                    received: batch.sequence,
                    last_seen,
                }
                .into());
            }
        }
        for observation in &batch.observations {
            validate_detection(
                &observation.position,
                observation.velocity.as_ref(),
                &observation.covariance,
            )?;
        }
        Ok(())
    }

    fn process_batch_inner(
        &mut self,
        batch: &ObservationBatch3D,
    ) -> Result<(Vec<Track3DSnapshot>, BatchReport3D), TrackerError> {
        // The filter update, the reported NIS and track starts see the
        // declared covariance times the calibrated scale
        // (`measurement_noise_scale`) times the sensor's adaptive scale. The
        // gate and the association cost take the smaller of the Mahalanobis
        // distances under the declared (`declared`) and that scaled
        // covariance: scaling may widen the gate (an understated covariance)
        // but never narrows it, so a small scale cannot split tracks.
        let scaled_copy = |batch: &ObservationBatch3D, scale: NoiseScale| {
            let mut copy = batch.clone();
            for observation in &mut copy.observations {
                observation.covariance = scale.apply(&observation.covariance);
            }
            copy
        };
        let declared = batch;
        let applied_scale = self
            .config
            .adaptive_noise
            .as_ref()
            .map(|_| self.adaptive_noise_scale(batch.sensor_id));
        let calibration = self.config.measurement_noise_scale;
        let total = applied_scale.map_or(calibration, |adaptive| NoiseScale {
            horizontal: calibration.horizontal * adaptive.horizontal,
            vertical: calibration.vertical * adaptive.vertical,
        });
        let scaled;
        let batch = if total == NoiseScale::ONE {
            batch
        } else {
            scaled = scaled_copy(batch, total);
            &scaled
        };
        let mut adaptation_nis = Vec::new();
        let outage_ns = self.outage_ns(batch.timestamp);
        self.predict_to_inner(batch.timestamp)?;
        if batch.observations.is_empty() {
            self.empty_batches = true;
        } else {
            self.blind_ns += outage_ns;
            self.last_detections = Some((batch.timestamp, batch.observations.len()));
            self.empty_batches = false;
        }
        for track in &mut self.tracks {
            track.updated_this_batch = false;
        }

        let h = measurement_h3();
        let n_tracks = self.tracks.len();
        let n_observations = batch.observations.len();
        // Tracks whose filter failed in this batch; removed at the end.
        let mut failed = vec![false; n_tracks];
        let widening = OUTAGE_WIDENING_MPS * outage_ns as f64 * 1.0e-9;
        let mut costs = vec![vec![f64::INFINITY; n_observations]; n_tracks];
        let mut nis = vec![vec![f64::NAN; n_observations]; n_tracks];
        let mut reaches = vec![Reach::default(); n_tracks];
        for (i, track) in self.tracks.iter().enumerate() {
            let max_distance = self
                .config
                .motion_of(track.class_label)
                .max_association_distance_m
                .map(|max| max + widening);
            let hidden_widening = if track.hidden && widening == 0.0 {
                OUTAGE_WIDENING_MPS * track.hidden_ns as f64 * 1.0e-9
            } else {
                0.0
            };
            if let Some(gate) = self.own_association_distance(track) {
                let blind_ns = if widening > 0.0 {
                    outage_ns
                } else if track.hidden {
                    track.hidden_ns
                } else {
                    0
                };
                reaches[i] = Reach::along_course(
                    track.filter.state(),
                    blind_ns as f64 * 1.0e-9,
                    gate + widening + hidden_widening,
                );
            }
            let predicted = track.filter.predicted_measurement(&h);
            for (j, observation) in batch.observations.iter().enumerate() {
                if !classes_compatible(track.class_label, observation.class_label) {
                    continue;
                }
                // `validate_batch` checked the observations.
                let mahalanobis =
                    |covariance| predicted.squared_mahalanobis(&observation.position, covariance);
                let distances = mahalanobis(&observation.covariance).and_then(|scaled| {
                    let declared = if total == NoiseScale::ONE {
                        scaled
                    } else {
                        mahalanobis(&declared.observations[j].covariance)?
                    };
                    Ok((declared.min(scaled), scaled))
                });
                let Ok((squared_distance, scaled_nis)) = distances else {
                    failed[i] = true;
                    break;
                };
                nis[i][j] = scaled_nis;
                let appearance_distance = if self.config.appearance_weight > 0.0 {
                    cosine_distance(
                        track.appearance.as_deref(),
                        observation.appearance.as_deref(),
                    )
                } else {
                    None
                };
                if matches!(
                    (appearance_distance, self.config.appearance_max_distance),
                    (Some(d), Some(max)) if d > max
                ) {
                    continue;
                }
                let decides_only = self.config.coasting_penalty > 0.0 && max_distance.is_none();
                let spatial_cost = mahalanobis_association_cost(
                    squared_distance,
                    self.config.gate_squared_mahalanobis,
                )
                .and_then(|cost| match max_distance {
                    None if decides_only => {
                        let spread = predicted.spread(&observation.covariance);
                        let looks =
                            self.config.appearance_weight * appearance_distance.unwrap_or(0.0);
                        let total = cost + self.config.coasting_penalty * spread + looks;
                        // Just inside the gate: an unmatched track costs as
                        // much as the gate. Of several there, the nearest is
                        // the cheapest.
                        let gate = self.config.gate_squared_mahalanobis;
                        let limit = gate - COASTING_MARGIN * (1.0 - 0.5 * cost / gate);
                        Some(total.min(limit.max(cost)))
                    }
                    None => Some(cost),
                    Some(max) => {
                        let distance =
                            reaches[i].distance(track.filter.state(), &observation.position);
                        // Scaled, so that such a track does not outbid the
                        // ones in view for their detections.
                        let distance = if hidden_widening > 0.0 {
                            distance * max / (max + hidden_widening)
                        } else {
                            distance
                        };
                        (distance <= max).then_some(distance)
                    }
                });
                if let Some(mut cost) = spatial_cost {
                    if let (Some(d), false) = (appearance_distance, decides_only) {
                        cost += self.config.appearance_weight * d;
                    }
                    // Soft class prior (e.g. camera evidence): only penalize,
                    // never forbid. The spatial gate above has already applied.
                    if let (Some(prior), Some(observed)) =
                        (track.class_prior, observation.class_label)
                    {
                        if prior.label != observed {
                            cost += self.config.class_prior_penalty * prior.confidence;
                        }
                    }
                    costs[i][j] = cost;
                }
            }
        }
        for (i, row) in costs.iter_mut().enumerate() {
            if failed[i] {
                row.iter_mut().for_each(|cost| *cost = f64::INFINITY);
            }
        }

        // Leaving a track unmatched costs as much as its own gate. The
        // assignment takes one such cost, so rows with a smaller gate are
        // shifted by the difference to the largest; without per-class gates
        // nothing is shifted.
        let gates: Vec<f64> = self
            .tracks
            .iter()
            .map(|track| {
                self.config
                    .motion_of(track.class_label)
                    .max_association_distance_m
                    .map(|max| max + widening)
                    .unwrap_or(self.config.gate_squared_mahalanobis)
            })
            .collect();
        let unmatched_cost = gates.iter().copied().fold(0.0, f64::max);
        let assignment_costs: Vec<Vec<f64>> = costs
            .iter()
            .zip(&gates)
            .map(|(row, gate)| row.iter().map(|c| c + (unmatched_cost - gate)).collect())
            .collect();
        let assignment = match self.config.recent_track_window_ns {
            None => linear_assignment(&assignment_costs, n_observations, unmatched_cost, 0.0)?,
            Some(window) => {
                let recent: Vec<bool> = self
                    .tracks
                    .iter()
                    .map(|track| {
                        track
                            .lifecycle
                            .last_observation_timestamp()
                            .is_some_and(|last| {
                                batch.timestamp.as_nanos() - last.as_nanos() <= window
                            })
                    })
                    .collect();
                cascade_assignment(&assignment_costs, n_observations, &recent, unmatched_cost)?
            }
        };

        let mut associations: Vec<ObservationAssociation> = (0..n_observations)
            .map(|observation_index| ObservationAssociation {
                observation_index,
                track_id: None,
                outcome: ObservationOutcome::Unmatched,
                cost: None,
            })
            .collect();

        let mut leftover_observations = assignment.unmatched_columns.clone();
        let mut unmatched_rows = assignment.unmatched_rows.clone();
        let change_probabilities = self.change_probabilities(batch, &assignment.pairs, &reaches);
        let mut nis_sum = 0.0;
        let mut nis_count = 0usize;
        let mut speed_clamped = Vec::new();
        for (&(i, j), change_probability) in assignment.pairs.iter().zip(change_probabilities) {
            let observation = &batch.observations[j];
            let established = self.tracks[i].lifecycle.observation_times_count()
                >= self
                    .config
                    .adaptive_noise
                    .as_ref()
                    .map_or(u32::MAX, |a| a.min_track_observations);
            if established {
                // Per-axis normalized innovations squared, before the update.
                let track = &self.tracks[i];
                let (x, p) = (track.filter.state(), track.filter.covariance());
                let clip = self
                    .config
                    .adaptive_noise
                    .as_ref()
                    .map_or(f64::INFINITY, |a| a.max_normalized_innovation);
                let axis = |k: usize| {
                    let nu = observation.position[k] - x[k];
                    (nu * nu / (p[(k, k)] + observation.covariance[(k, k)])).min(clip)
                };
                adaptation_nis.push([0.5 * (axis(0) + axis(1)), axis(2)]);
            }
            if self.update_track(i, observation).is_err() {
                // The observation is free again; it may start a track.
                failed[i] = true;
                leftover_observations.push(j);
                continue;
            }
            let squared_distance = nis[i][j];
            if squared_distance.is_finite() {
                nis_sum += squared_distance;
                nis_count += 1;
                let track = &mut self.tracks[i];
                track.nis_average = Some(match track.nis_average {
                    Some(average) => average + NIS_AVERAGE_WEIGHT * (squared_distance - average),
                    None => squared_distance,
                });
            }
            self.apply_observation(i, observation, batch);
            self.tracks[i]
                .identity_risk
                .record(batch.timestamp.as_nanos(), change_probability);
            match self.clamp_speed(i) {
                Ok(true) => speed_clamped.push(self.tracks[i].id),
                Ok(false) => {}
                Err(_) => failed[i] = true,
            }
            associations[j] = ObservationAssociation {
                observation_index: j,
                track_id: Some(self.tracks[i].id),
                outcome: ObservationOutcome::Updated,
                cost: Some(costs[i][j]),
            };
        }
        leftover_observations.sort_unstable();

        let updated_confirmed: Vec<(Vector3<f64>, Option<ClassLabel>)> = self
            .tracks
            .iter()
            .enumerate()
            .filter(|(i, track)| {
                !failed[*i]
                    && track.updated_this_batch
                    && track.lifecycle.state() == TrackLifecycleState::Confirmed
            })
            .map(|(_, track)| {
                (
                    track.filter.state().fixed_rows::<3>(0).into_owned(),
                    track.class_label,
                )
            })
            .collect();
        if let Some(reacquisition) = self.config.reacquisition.clone() {
            unmatched_rows.retain(|&i| !failed[i]);
            let reacquired = self.reacquire(
                &reacquisition,
                batch,
                &unmatched_rows,
                &leftover_observations,
                &updated_confirmed,
            )?;
            for (i, j, distance) in reacquired {
                if self
                    .reinitialize_track(i, &batch.observations[j], batch.timestamp)
                    .is_err()
                {
                    failed[i] = true;
                    continue;
                }
                self.apply_observation(i, &batch.observations[j], batch);
                self.tracks[i]
                    .identity_risk
                    .record_reacquired(batch.timestamp.as_nanos());
                leftover_observations.retain(|&k| k != j);
                unmatched_rows.retain(|&k| k != i);
                associations[j] = ObservationAssociation {
                    observation_index: j,
                    track_id: Some(self.tracks[i].id),
                    outcome: ObservationOutcome::Reacquired,
                    cost: Some(distance),
                };
            }
        }

        let confirmed: Vec<(Vector3<f64>, Option<ClassLabel>)> =
            match self.config.min_birth_distance_m {
                Some(_) => self
                    .tracks
                    .iter()
                    .enumerate()
                    .filter(|(i, track)| {
                        !failed[*i] && track.lifecycle.state() == TrackLifecycleState::Confirmed
                    })
                    .map(|(_, track)| {
                        (
                            track.filter.state().fixed_rows::<3>(0).into_owned(),
                            track.class_label,
                        )
                    })
                    .collect(),
                None => Vec::new(),
            };
        let now = batch.timestamp.as_nanos();
        let timeout = self.config.birth_candidate_timeout_ns;
        self.birth_candidates
            .retain(|c| now - c.last_seen.as_nanos() <= timeout);
        for &j in &leftover_observations {
            let observation = &batch.observations[j];
            if !self.may_start_track(observation) {
                continue;
            }
            let mut sightings = 1;
            if let Some(min_distance) = self.config.min_birth_distance_m {
                if near_same_class(&confirmed, observation, min_distance) {
                    match self.persistent_birth(
                        observation.position,
                        observation.class_label,
                        batch.timestamp,
                    ) {
                        Some(count) => sightings = count,
                        None => continue,
                    }
                }
            }
            let track_id = self.spawn_track(observation, batch.timestamp, batch.sensor_id)?;
            if sightings > 1 {
                // The candidate was seen at `sightings` distinct times already.
                let track = self.tracks.last_mut().expect("just spawned");
                track
                    .lifecycle
                    .credit_observation_times(sightings, &self.config.common);
            }
            associations[j] = ObservationAssociation {
                observation_index: j,
                track_id: Some(track_id),
                outcome: ObservationOutcome::Spawned,
                cost: None,
            };
        }

        let unmatched_track_ids = unmatched_rows
            .iter()
            .filter(|&&i| !failed[i])
            .map(|&i| self.tracks[i].id)
            .collect();
        let failed_now: Vec<TrackId> = (0..n_tracks)
            .filter(|&i| failed[i])
            .map(|i| self.tracks[i].id)
            .collect();
        if !failed_now.is_empty() {
            self.tracks.retain(|track| !failed_now.contains(&track.id));
            speed_clamped.retain(|id| !failed_now.contains(id));
            for association in &mut associations {
                if association.outcome == ObservationOutcome::Updated
                    && association
                        .track_id
                        .is_some_and(|id| failed_now.contains(&id))
                {
                    association.track_id = None;
                    association.outcome = ObservationOutcome::Unmatched;
                    association.cost = None;
                }
            }
        }
        let mut failed_track_ids = std::mem::take(&mut self.failed_since_report);
        failed_track_ids.extend(failed_now);

        let noise_scale = match (&self.config.adaptive_noise, applied_scale) {
            (Some(adaptive), Some(applied)) => {
                let (low, high) = (adaptive.min_scale.ln(), adaptive.max_scale.ln());
                let mut log_scale = [applied.horizontal.ln(), applied.vertical.ln()];
                if !adaptation_nis.is_empty() {
                    let n = adaptation_nis.len() as f64;
                    for (axis, log) in log_scale.iter_mut().enumerate() {
                        let mean = adaptation_nis.iter().map(|v| v[axis]).sum::<f64>() / n;
                        *log = (*log + adaptive.gain * (mean - 1.0)).clamp(low, high);
                    }
                }
                self.noise_log_scale.insert(batch.sensor_id, log_scale);
                Some((applied, self.adaptive_noise_scale(batch.sensor_id)))
            }
            _ => None,
        };
        self.last_sequence.insert(batch.sensor_id, batch.sequence);
        self.last_time = Some(batch.timestamp);
        let report = BatchReport3D {
            timestamp: batch.timestamp,
            sensor_id: batch.sensor_id,
            associations,
            unmatched_track_ids,
            failed_track_ids,
            speed_clamped_track_ids: speed_clamped,
            mean_nis: (nis_count > 0).then_some(nis_sum / nis_count as f64),
            noise_scale,
        };
        Ok((self.snapshots(), report))
    }

    /// The association distance (m) set for the track's class itself.
    fn own_association_distance(&self, track: &Track3D) -> Option<f64> {
        self.config
            .class_motion
            .get(&track.class_label?)?
            .max_association_distance_m
    }

    /// For each assigned pair, the probability that the update moves the track
    /// to another person. Call before the tracks are updated.
    fn change_probabilities(
        &self,
        batch: &ObservationBatch3D,
        pairs: &[(usize, usize)],
        reaches: &[Reach],
    ) -> Vec<f64> {
        let distances: Vec<Vec<f64>> = self
            .tracks
            .iter()
            .zip(reaches)
            .map(|(track, reach)| {
                let predicted = track.filter.state();
                batch
                    .observations
                    .iter()
                    .map(|o| {
                        if classes_compatible(track.class_label, o.class_label) {
                            reach.distance(predicted, &o.position)
                        } else {
                            f64::INFINITY
                        }
                    })
                    .collect()
            })
            .collect();
        let coast_s: Vec<f64> = self
            .tracks
            .iter()
            .map(|track| {
                track
                    .lifecycle
                    .last_observation_timestamp()
                    .map_or(0.0, |last| {
                        (batch.timestamp.as_nanos() - last.as_nanos()) as f64 / 1.0e9
                    })
            })
            .collect();
        // Without a distance of its own a class is taken for people-sized.
        let scales: Vec<f64> = self
            .tracks
            .iter()
            .map(|track| self.own_association_distance(track).unwrap_or(1.0))
            .collect();
        pair_change_probabilities(&distances, pairs, &coast_s, &scales)
    }

    /// Whether an unassociated observation is strong enough to start (or
    /// re-acquire) a track.
    fn may_start_track(&self, observation: &Position3DObservation) -> bool {
        match (
            observation.score,
            self.config.common.new_track_score_threshold,
        ) {
            (Some(score), Some(threshold)) => score >= threshold,
            _ => true,
        }
    }

    /// Kalman update of track `i` with an associated observation (position,
    /// then the measured velocity when configured), and its appearance.
    fn update_track(
        &mut self,
        i: usize,
        observation: &Position3DObservation,
    ) -> Result<(), TrackerError> {
        let track = &mut self.tracks[i];
        track.filter.update(
            &observation.position,
            &measurement_h3(),
            &observation.covariance,
        )?;
        if let (Some(std), Some(velocity)) =
            (self.config.velocity_measurement_std, observation.velocity)
        {
            track.filter.update_with(
                &velocity,
                &velocity_h(),
                &(Matrix2::identity() * (std * std)),
            )?;
        }
        self.update_appearance(i, observation);
        Ok(())
    }

    fn update_appearance(&mut self, i: usize, observation: &Position3DObservation) {
        if let Some(observed) = normalized(observation.appearance.as_deref()) {
            let momentum = self.config.appearance_momentum as f32;
            let track = &mut self.tracks[i];
            track.appearance = match track.appearance.take() {
                Some(old) if old.len() == observed.len() => normalized(Some(
                    &old.iter()
                        .zip(&observed)
                        .map(|(a, b)| momentum * a + (1.0 - momentum) * b)
                        .collect::<Vec<f32>>(),
                ))
                .or(Some(observed)),
                _ => Some(observed),
            };
        }
    }

    /// Scales track `i`'s horizontal velocity down to `max_speed_mps` and
    /// resets its velocity covariance when it is above. Returns whether it
    /// was.
    fn clamp_speed(&mut self, i: usize) -> Result<bool, TrackerError> {
        let track = &mut self.tracks[i];
        let motion = self.config.motion_of(track.class_label);
        let Some(max_speed) = motion.max_speed_mps else {
            return Ok(false);
        };
        let mut state = *track.filter.state();
        let speed = state[3].hypot(state[4]);
        if speed <= max_speed {
            return Ok(false);
        }
        state[3] *= max_speed / speed;
        state[4] *= max_speed / speed;
        let mut covariance = *track.filter.covariance();
        for r in 0..6 {
            for c in 0..6 {
                if (r >= 3) != (c >= 3) || (r >= 3 && r != c) {
                    covariance[(r, c)] = 0.0;
                }
            }
        }
        for k in 3..6 {
            covariance[(k, k)] = covariance[(k, k)].max(motion.initial_velocity_variance);
        }
        track.filter.set_estimate(state, covariance)?;
        Ok(true)
    }

    /// Matches coasting tracks (`rows`, unmatched by the normal assignment)
    /// to leftover observations within each track's growing search radius
    /// ([`ReacquisitionConfig`]). Returns `(track index, observation index,
    /// distance)`.
    fn reacquire(
        &self,
        config: &ReacquisitionConfig,
        batch: &ObservationBatch3D,
        rows: &[usize],
        columns: &[usize],
        updated_confirmed: &[(Vector3<f64>, Option<ClassLabel>)],
    ) -> Result<Vec<(usize, usize, f64)>, TrackerError> {
        let now = batch.timestamp.as_nanos();
        let eligible_rows: Vec<(usize, f64)> = rows
            .iter()
            .filter_map(|&i| {
                let track = &self.tracks[i];
                if track.lifecycle.state() == TrackLifecycleState::Tentative {
                    return None;
                }
                let coast = now - track.lifecycle.last_observation_timestamp()?.as_nanos();
                (coast >= config.min_coast_ns).then(|| (i, config.radius_m(coast)))
            })
            .collect();
        // An observation next to a confirmed track updated in this batch is
        // most likely a second box on that object, not the lost one.
        let suppress = self.config.min_birth_distance_m.unwrap_or(0.0);
        let eligible_columns: Vec<usize> = columns
            .iter()
            .copied()
            .filter(|&j| {
                let observation = &batch.observations[j];
                self.may_start_track(observation)
                    && !near_same_class(updated_confirmed, observation, suppress)
            })
            .collect();
        if eligible_rows.is_empty() || eligible_columns.is_empty() {
            return Ok(Vec::new());
        }
        let costs: Vec<Vec<f64>> = eligible_rows
            .iter()
            .map(|&(i, radius)| {
                let track = &self.tracks[i];
                let predicted = track.filter.state();
                eligible_columns
                    .iter()
                    .map(|&j| {
                        let observation = &batch.observations[j];
                        if !classes_compatible(track.class_label, observation.class_label) {
                            return f64::INFINITY;
                        }
                        if let (Some(max), Some(d)) = (
                            self.config.appearance_max_distance,
                            cosine_distance(
                                track.appearance.as_deref(),
                                observation.appearance.as_deref(),
                            ),
                        ) {
                            if d > max {
                                return f64::INFINITY;
                            }
                        }
                        // The object either kept moving as predicted or
                        // stopped where it was last seen (people often do
                        // while occluded); take the nearer explanation.
                        let p = observation.position;
                        let last = track.last_observed_position;
                        let distance = (p.x - predicted[0])
                            .hypot(p.y - predicted[1])
                            .min((p.x - last.x).hypot(p.y - last.y));
                        if distance <= radius {
                            distance
                        } else {
                            f64::INFINITY
                        }
                    })
                    .collect()
            })
            .collect();
        let assignment =
            linear_assignment(&costs, eligible_columns.len(), config.max_distance_m, 0.0)?;
        Ok(assignment
            .pairs
            .iter()
            .map(|&(r, c)| (eligible_rows[r].0, eligible_columns[c], costs[r][c]))
            .collect())
    }

    /// Re-initializes track `i` at a re-acquired observation: the position
    /// (and its covariance) from the observation, the velocity from the
    /// measured one when configured, otherwise the mean velocity since the
    /// last observation, with the initial velocity variance.
    fn reinitialize_track(
        &mut self,
        i: usize,
        observation: &Position3DObservation,
        timestamp: Timestamp,
    ) -> Result<(), TrackerError> {
        let initial_velocity_variance = self
            .config
            .motion_of(self.tracks[i].class_label)
            .initial_velocity_variance;
        let measured_velocity = self
            .config
            .velocity_measurement_std
            .and_then(|std| observation.velocity.map(|v| (v, std * std)));
        let track = &mut self.tracks[i];
        let mut state = SVector::<f64, 6>::zeros();
        let mut covariance = SMatrix::<f64, 6, 6>::zeros();
        for r in 0..3 {
            state[r] = observation.position[r];
            for c in 0..3 {
                covariance[(r, c)] = observation.covariance[(r, c)];
            }
        }
        for k in 3..6 {
            covariance[(k, k)] = initial_velocity_variance;
        }
        match measured_velocity {
            Some((velocity, variance)) => {
                state[3] = velocity.x;
                state[4] = velocity.y;
                covariance[(3, 3)] = variance;
                covariance[(4, 4)] = variance;
            }
            None => {
                let coast_s = track
                    .lifecycle
                    .last_observation_timestamp()
                    .map(|last| (timestamp.as_nanos() - last.as_nanos()) as f64 / 1.0e9)
                    .unwrap_or(0.0);
                if coast_s > 0.0 {
                    let displacement = observation.position - track.last_observed_position;
                    state[3] = displacement.x / coast_s;
                    state[4] = displacement.y / coast_s;
                }
            }
        }
        track.filter.set_estimate(state, covariance)?;
        self.update_appearance(i, observation);
        let _ = self.clamp_speed(i)?;
        Ok(())
    }

    /// Records a suppressed birth; returns its number of sightings once it has
    /// been seen often enough to start a track. A candidate is continued at most once
    /// per batch, so two boxes in one batch never count as two sightings.
    fn persistent_birth(
        &mut self,
        position: Vector3<f64>,
        class_label: Option<ClassLabel>,
        timestamp: Timestamp,
    ) -> Option<u32> {
        let required = self.config.birth_persistence?;
        let radius = self.config.birth_candidate_radius_m;
        let nearest = self
            .birth_candidates
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                c.last_seen != timestamp && classes_compatible(c.class_label, class_label)
            })
            .map(|(k, c)| (k, (c.position - position).norm()))
            .filter(|&(_, d)| d < radius)
            .min_by(|a, b| a.1.total_cmp(&b.1));
        match nearest {
            Some((k, _)) => {
                let candidate = &mut self.birth_candidates[k];
                candidate.position = position;
                candidate.last_seen = timestamp;
                candidate.sightings += 1;
                if candidate.sightings >= required {
                    return Some(self.birth_candidates.swap_remove(k).sightings);
                }
                None
            }
            None => {
                self.birth_candidates.push(BirthCandidate {
                    position,
                    class_label,
                    last_seen: timestamp,
                    sightings: 1,
                });
                None
            }
        }
    }

    fn apply_observation(
        &mut self,
        index: usize,
        observation: &Position3DObservation,
        batch: &ObservationBatch3D,
    ) {
        let track = &mut self.tracks[index];
        track
            .lifecycle
            .register_observation(batch.timestamp, &self.config.common);
        track.state_timestamp = batch.timestamp;
        track.last_update_sensor = Some(batch.sensor_id);
        track.last_observed_position = observation.position;
        track.updated_this_batch = true;
        track.blind_at_observation = self.blind_ns;
        track.hidden = false;
        track.hidden_ns = 0;
        record_sensor(
            &mut track.contributing_sensors,
            batch.sensor_id,
            self.config.common.max_contributing_sensors,
        );
        if track.class_label.is_none() {
            track.class_label = observation.class_label;
        }
    }

    fn spawn_track(
        &mut self,
        observation: &Position3DObservation,
        timestamp: Timestamp,
        sensor: SensorId,
    ) -> Result<TrackId, TrackerError> {
        let initial_velocity_variance = self
            .config
            .motion_of(observation.class_label)
            .initial_velocity_variance;
        let mut state = SVector::<f64, 6>::zeros();
        state[0] = observation.position.x;
        state[1] = observation.position.y;
        state[2] = observation.position.z;

        let mut covariance = SMatrix::<f64, 6, 6>::zeros();
        for r in 0..3 {
            for c in 0..3 {
                covariance[(r, c)] = observation.covariance[(r, c)];
            }
        }
        covariance[(3, 3)] = initial_velocity_variance;
        covariance[(4, 4)] = initial_velocity_variance;
        covariance[(5, 5)] = initial_velocity_variance;
        if let (Some(std), Some(velocity)) =
            (self.config.velocity_measurement_std, observation.velocity)
        {
            state[3] = velocity.x;
            state[4] = velocity.y;
            covariance[(3, 3)] = std * std;
            covariance[(4, 4)] = std * std;
        }

        let filter = KalmanFilter::<6, 3>::new(state, covariance)?;
        let mut lifecycle = TrackLifecycle::new(timestamp);
        lifecycle.register_observation(timestamp, &self.config.common);
        let mut contributing_sensors = Vec::new();
        record_sensor(
            &mut contributing_sensors,
            sensor,
            self.config.common.max_contributing_sensors,
        );

        let id = TrackId::new(self.next_track_id);
        self.next_track_id = self.next_track_id.saturating_add(1);
        self.tracks.push(Track3D {
            id,
            filter,
            lifecycle,
            class_label: observation.class_label,
            class_prior: None,
            state_timestamp: timestamp,
            last_update_sensor: Some(sensor),
            contributing_sensors,
            updated_this_batch: true,
            appearance: normalized(observation.appearance.as_deref()),
            nis_average: None,
            last_observed_position: observation.position,
            identity_risk: IdentityRisk::default(),
            blind_at_observation: self.blind_ns,
            hidden: false,
            hidden_ns: 0,
        });
        Ok(id)
    }

    /// How long (ns, up to `outage_hold_ns`) nothing has been detected at
    /// `now`; 0 while that is no outage.
    pub fn outage_ns(&self, now: Timestamp) -> i64 {
        let Some((last, count)) = self.last_detections else {
            return 0;
        };
        let gap = now.as_nanos().saturating_sub(last.as_nanos());
        // One person who is no longer detected has probably left.
        if gap <= OUTAGE_MIN_NS || (self.empty_batches && count < 2) {
            return 0;
        }
        gap.min(self.config.outage_hold_ns)
    }

    fn predict_to_inner(&mut self, timestamp: Timestamp) -> Result<(), TrackerError> {
        if let Some(previous) = self.last_time {
            if timestamp < previous {
                return Err(InputError::TimestampWentBackwards {
                    received_ns: timestamp.as_nanos(),
                    current_ns: previous.as_nanos(),
                }
                .into());
            }
        }

        let common = self.config.common.clone();
        let blind_ns = self.blind_ns + self.outage_ns(timestamp);
        let hold_ns = self.config.outage_hold_ns;
        self.tracks.retain_mut(|track| {
            if let (true, Some(last)) = (track.hidden, track.lifecycle.last_observation_timestamp())
            {
                let age = timestamp.as_nanos().saturating_sub(last.as_nanos());
                track.hidden_ns = age.clamp(0, hold_ns);
            }
            let blind = (blind_ns - track.blind_at_observation).max(track.hidden_ns);
            !track.lifecycle.advance_blind(timestamp, blind, &common)
        });

        let mut failed = Vec::new();
        for track in &mut self.tracks {
            let dt_ns = timestamp.checked_duration_since(track.state_timestamp)?;
            if dt_ns == 0 {
                continue;
            }
            let dt = dt_ns as f64 / 1.0e9;
            let q = self
                .config
                .motion_of(track.class_label)
                .accel_spectral_density;
            // A filter that fails here has broken on its own state (the
            // inputs are validated): drop that track, keep the others.
            if track.filter.predict(&cv_f6(dt), &cv_q6(dt, q)).is_err() {
                failed.push(track.id);
                continue;
            }
            track.state_timestamp = timestamp;
        }
        if !failed.is_empty() {
            self.tracks.retain(|track| !failed.contains(&track.id));
            self.failed_since_report.extend(failed);
        }

        self.last_time = Some(timestamp);
        Ok(())
    }

    fn snapshot_of(&self, track: &Track3D) -> Track3DSnapshot {
        let state = track.filter.state();
        Track3DSnapshot {
            track_id: track.id,
            lifecycle: track.lifecycle.state(),
            state_timestamp: track.state_timestamp,
            last_observation_timestamp: track.lifecycle.last_observation_timestamp(),
            last_update_sensor: track.last_update_sensor,
            contributing_sensors: track.contributing_sensors.clone(),
            class_label: track.class_label,
            class_prior: track.class_prior,
            updated_in_last_batch: track.updated_this_batch,
            observation_times_count: track.lifecycle.observation_times_count(),
            position: Vector3::new(state[0], state[1], state[2]),
            velocity: Vector3::new(state[3], state[4], state[5]),
            state: *state,
            covariance: *track.filter.covariance(),
            nis_average: track.nis_average,
            id_change_probability: track
                .identity_risk
                .probability(track.state_timestamp.as_nanos()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cascade_gives_recent_tracks_priority() {
        // One observation, two tracks on it: row 1 (a coasting track whose
        // covariance has grown) is cheaper, but row 0 was updated recently.
        let costs = vec![vec![4.0], vec![1.0]];
        let plain = linear_assignment(&costs, 1, 16.0, 0.0).unwrap();
        assert_eq!(plain.pairs, vec![(1, 0)]);
        let cascade = cascade_assignment(&costs, 1, &[true, false], 16.0).unwrap();
        assert_eq!(cascade.pairs, vec![(0, 0)]);
        assert_eq!(cascade.unmatched_rows, vec![1]);
        assert!(cascade.unmatched_columns.is_empty());
        // No recent tracks: identical to a single assignment.
        let all_old = cascade_assignment(&costs, 1, &[false, false], 16.0).unwrap();
        assert_eq!(all_old.pairs, plain.pairs);
        assert_eq!(all_old.unmatched_rows, plain.unmatched_rows);
        assert_eq!(all_old.unmatched_columns, plain.unmatched_columns);
    }
    use approx::assert_relative_eq;
    use nalgebra::Matrix3;

    fn config() -> Cartesian3DTrackerConfig {
        let mut config = Cartesian3DTrackerConfig::default();
        config.common.confirm_min_observation_times = 1;
        config.common.confirmed_to_lost_ns = 500_000_000;
        config.common.lost_to_delete_ns = 1_000_000_000;
        config.common.tentative_timeout_ns = 1_000_000_000;
        config.gate_squared_mahalanobis = 100.0;
        config
    }

    fn observation(x: f64, y: f64, z: f64) -> Position3DObservation {
        Position3DObservation {
            position: Vector3::new(x, y, z),
            covariance: Matrix3::identity(),
            class_label: None,
            appearance: None,
            score: None,
            velocity: None,
        }
    }

    fn with_appearance(
        mut observation: Position3DObservation,
        appearance: &[f32],
    ) -> Position3DObservation {
        observation.appearance = Some(appearance.to_vec());
        observation
    }

    #[test]
    fn a_coasting_track_does_not_take_the_neighbours_observation() {
        let run = |penalty: f64, next: f64| {
            let mut config = config();
            config.gate_squared_mahalanobis = 16.0;
            config.coasting_penalty = penalty;
            let mut tracker = Cartesian3DTracker::new(config).unwrap();
            let places = vec![observation(0.0, 0.0, 0.0), observation(3.0, 0.0, 0.0)];
            tracker.process_batch(&batch(1, 0, 0, places)).unwrap();
            // Only the second is seen for a while; then something between them.
            for k in 1..6 {
                let seen = vec![observation(3.0, 0.0, 0.0)];
                tracker
                    .process_batch(&batch(1, k, k as i64 * 100_000_000, seen))
                    .unwrap();
            }
            let (_, report) = tracker
                .process_batch_reported(&batch(
                    1,
                    6,
                    600_000_000,
                    vec![observation(next, 0.0, 0.0)],
                ))
                .unwrap();
            report.associations[0].track_id
        };
        assert_eq!(run(0.0, 1.4), Some(TrackId::new(1)));
        assert_eq!(run(2.0, 1.4), Some(TrackId::new(2)));
        // Alone in reach, it still gets it, however large the penalty.
        assert_eq!(run(1.0e3, -3.0), Some(TrackId::new(1)));
        // The same where the penalty makes both as dear as allowed.
        assert_eq!(run(1.0e3, 2.9), Some(TrackId::new(2)));
    }

    #[test]
    fn appearance_breaks_a_spatial_tie_between_neighbours() {
        let run = |weight: f64, penalty: f64| {
            let mut config = config();
            config.appearance_weight = weight;
            config.coasting_penalty = penalty;
            let mut tracker = Cartesian3DTracker::new(config).unwrap();
            // Two neighbours with different appearance.
            tracker
                .process_batch(&batch(
                    1,
                    0,
                    0,
                    vec![
                        with_appearance(observation(0.0, 0.0, 0.0), &[1.0, 0.0]),
                        with_appearance(observation(0.6, 0.0, 0.0), &[0.0, 2.0]),
                    ],
                ))
                .unwrap();
            // One observation, spatially closer to the first track but looking
            // like the second.
            let (_, report) = tracker
                .process_batch_reported(&batch(
                    1,
                    1,
                    100_000_000,
                    vec![with_appearance(observation(0.2, 0.0, 0.0), &[0.0, 1.0])],
                ))
                .unwrap();
            report.associations[0].track_id
        };
        assert_eq!(run(0.0, 0.0), Some(TrackId::new(1)));
        assert_eq!(run(10.0, 0.0), Some(TrackId::new(2)));
        assert_eq!(run(10.0, 1.0), Some(TrackId::new(2)));
    }

    #[test]
    fn with_a_coasting_penalty_the_appearance_refuses_nothing() {
        let run = |penalty: f64| {
            let mut config = config();
            config.appearance_weight = 1.0e3;
            config.coasting_penalty = penalty;
            let mut tracker = Cartesian3DTracker::new(config).unwrap();
            let first = with_appearance(observation(0.0, 0.0, 0.0), &[1.0, 0.0]);
            tracker.process_batch(&batch(1, 0, 0, vec![first])).unwrap();
            let next = with_appearance(observation(0.2, 0.0, 0.0), &[0.0, 1.0]);
            let (_, report) = tracker
                .process_batch_reported(&batch(1, 1, 100_000_000, vec![next]))
                .unwrap();
            report.associations[0].track_id
        };
        assert_ne!(run(0.0), Some(TrackId::new(1)));
        assert_eq!(run(2.0), Some(TrackId::new(1)));
    }

    #[test]
    fn measured_velocity_starts_and_updates_the_track() {
        let moving = |x: f64, vx: f64| Position3DObservation {
            velocity: Some(nalgebra::Vector2::new(vx, 0.0)),
            ..observation(x, 0.0, 0.0)
        };
        let run = |std: Option<f64>| {
            let mut config = config();
            config.velocity_measurement_std = std;
            let mut tracker = Cartesian3DTracker::new(config).unwrap();
            let first = tracker
                .process_batch(&batch(1, 0, 0, vec![moving(0.0, 1.5)]))
                .unwrap()[0]
                .velocity
                .x;
            // Half a second later the position says 1 m/s, the velocity 1.5.
            let second = tracker
                .process_batch(&batch(1, 1, 500_000_000, vec![moving(0.5, 1.5)]))
                .unwrap()[0]
                .velocity
                .x;
            (first, second)
        };
        let (first, second) = run(None);
        assert_eq!(first, 0.0, "measured velocity ignored by default");
        assert!(second < 1.05);
        let (first, second) = run(Some(0.3));
        assert_eq!(first, 1.5, "a new track starts with the measured velocity");
        assert!(second > 1.2 && second < 1.5, "{second}");
    }

    #[test]
    fn no_new_track_next_to_a_confirmed_one() {
        let mut config = config();
        config.min_birth_distance_m = Some(1.0);
        let mut tracker = Cartesian3DTracker::new(config).unwrap();
        // One confirmed track (confirm_min_observation_times = 1).
        tracker
            .process_batch(&batch(1, 0, 0, vec![observation(0.0, 0.0, 0.0)]))
            .unwrap();
        let (_, report) = tracker
            .process_batch_reported(&batch(
                1,
                1,
                100_000_000,
                vec![
                    observation(0.05, 0.0, 0.0), // updates the track
                    observation(0.6, 0.0, 0.0),  // a second box next to it: no new track
                    observation(5.0, 0.0, 0.0),  // far away: new track
                ],
            ))
            .unwrap();
        let outcomes: Vec<ObservationOutcome> =
            report.associations.iter().map(|a| a.outcome).collect();
        assert_eq!(
            outcomes,
            vec![
                ObservationOutcome::Updated,
                ObservationOutcome::Unmatched,
                ObservationOutcome::Spawned
            ]
        );
    }

    #[test]
    fn a_confirmed_track_does_not_block_a_neighbour_of_another_class() {
        for persistence in [None, Some(3)] {
            let mut config = config();
            config.min_birth_distance_m = Some(1.0);
            config.birth_persistence = persistence;
            let mut tracker = Cartesian3DTracker::new(config).unwrap();
            let of_class = |x: f64, class: Option<u32>| {
                let mut o = observation(x, 0.0, 0.0);
                o.class_label = class.map(ClassLabel::new);
                o
            };
            tracker
                .process_batch(&batch(1, 0, 0, vec![of_class(0.0, Some(3))]))
                .unwrap();
            let (_, report) = tracker
                .process_batch_reported(&batch(
                    1,
                    1,
                    100_000_000,
                    vec![
                        of_class(0.0, Some(3)), // a bicycle
                        of_class(0.5, Some(3)), // a second box on it
                        of_class(-0.5, None),   // unknown: may be a second box
                        of_class(0.4, Some(2)), // the person pushing it
                    ],
                ))
                .unwrap();
            let outcomes: Vec<ObservationOutcome> =
                report.associations.iter().map(|a| a.outcome).collect();
            assert_eq!(
                outcomes,
                vec![
                    ObservationOutcome::Updated,
                    ObservationOutcome::Unmatched,
                    ObservationOutcome::Unmatched,
                    ObservationOutcome::Spawned
                ]
            );
        }
    }

    #[test]
    fn a_fast_class_is_associated_farther_away() {
        let mut config = config();
        config.initial_velocity_variance = 1.0;
        config.max_association_distance_m = Some(1.0);
        config.class_motion.insert(
            ClassLabel::new(1),
            ClassMotion {
                initial_velocity_variance: Some(100.0),
                max_association_distance_m: Some(2.0),
                ..ClassMotion::default()
            },
        );
        let mut tracker = Cartesian3DTracker::new(config).unwrap();
        // 15 m/s at 10 Hz without measured velocities: 1.5 m per scan.
        let mut started = [0, 0];
        for k in 0..10i64 {
            let detections = [1, 2]
                .iter()
                .map(|&class| {
                    let mut o = observation(1.5 * k as f64, 20.0 * class as f64, 0.0);
                    o.class_label = Some(ClassLabel::new(class));
                    o
                })
                .collect();
            let (_, report) = tracker
                .process_batch_reported(&batch(1, k as u64, k * 100_000_000, detections))
                .unwrap();
            for (count, a) in started.iter_mut().zip(&report.associations) {
                *count += u32::from(a.outcome == ObservationOutcome::Spawned);
            }
        }
        assert_eq!(started, [1, 10]);
    }

    #[test]
    fn each_class_has_its_own_speed_bound() {
        let mut config = config();
        config.velocity_measurement_std = Some(0.1);
        config.max_speed_mps = Some(4.0);
        for (class, bound) in [(1, 40.0), (3, f64::INFINITY)] {
            let motion = ClassMotion {
                max_speed_mps: Some(bound),
                ..ClassMotion::default()
            };
            config.class_motion.insert(ClassLabel::new(class), motion);
        }
        let mut tracker = Cartesian3DTracker::new(config.clone()).unwrap();
        let mut speeds = Vec::new();
        for k in 0..5i64 {
            let detections = [Some(1), Some(3), Some(2), None]
                .iter()
                .enumerate()
                .map(|(row, class)| {
                    let mut o = observation(k as f64, 20.0 * row as f64, 0.0);
                    o.class_label = class.map(ClassLabel::new);
                    o.velocity = Some(nalgebra::Vector2::new(10.0, 0.0));
                    o
                })
                .collect();
            speeds = tracker
                .process_batch(&batch(1, k as u64, k * 100_000_000, detections))
                .unwrap()
                .iter()
                .map(|t| t.velocity.x)
                .collect();
        }
        assert!(speeds[0] > 9.0 && speeds[1] > 9.0, "{speeds:?}");
        assert!(
            speeds[2] <= 4.0 + 1e-9 && speeds[3] <= 4.0 + 1e-9,
            "{speeds:?}"
        );

        let motion = ClassMotion {
            max_speed_mps: Some(0.0),
            ..ClassMotion::default()
        };
        config.class_motion.insert(ClassLabel::new(1), motion);
        assert!(config.validate().is_err());
    }

    #[test]
    fn each_class_has_its_own_motion_noise() {
        let mut config = config();
        config.accel_spectral_density = 0.5;
        let motion = |q| ClassMotion {
            accel_spectral_density: Some(q),
            ..ClassMotion::default()
        };
        config.class_motion.insert(ClassLabel::new(1), motion(10.0));
        let mut tracker = Cartesian3DTracker::new(config.clone()).unwrap();
        let of_class = |y: f64, class: Option<u32>| {
            let mut o = observation(0.0, y, 0.0);
            o.class_label = class.map(ClassLabel::new);
            o
        };
        tracker
            .process_batch(&batch(
                1,
                0,
                0,
                vec![
                    of_class(0.0, Some(1)),
                    of_class(20.0, Some(2)),
                    of_class(40.0, None),
                ],
            ))
            .unwrap();
        let before: Vec<f64> = tracker
            .snapshots()
            .iter()
            .map(|t| t.covariance[(3, 3)])
            .collect();
        let after: Vec<f64> = tracker
            .process_batch(&batch(1, 1, 500_000_000, vec![]))
            .unwrap()
            .iter()
            .map(|t| t.covariance[(3, 3)])
            .collect();
        // The velocity variance grows by q * dt.
        for (k, q) in [10.0, 0.5, 0.5].into_iter().enumerate() {
            assert!((after[k] - before[k] - q * 0.5).abs() < 1e-9, "{k}");
        }

        config.class_motion.insert(ClassLabel::new(1), motion(-1.0));
        assert!(config.validate().is_err());
    }

    #[test]
    fn id_change_probability_rises_when_a_track_jumps_to_a_neighbour() {
        let mut config = config();
        config.max_association_distance_m = Some(1.0);
        let mut tracker = Cartesian3DTracker::new(config).unwrap();
        let mut step = |k: u64, positions: &[f64]| {
            let observations = positions
                .iter()
                .map(|&x| observation(x, 0.0, 0.0))
                .collect();
            tracker
                .process_batch(&batch(1, k, k as i64 * 100_000_000, observations))
                .unwrap()
        };
        assert_eq!(step(0, &[0.0, 0.8])[0].id_change_probability, 0.0);
        for k in 1..15 {
            step(k, &[0.0, 0.8]);
        }
        let calm = step(15, &[0.0, 0.8])[0].id_change_probability;
        assert!(calm < 0.1, "{calm}");
        // The first person disappears, and only one detection remains
        // between the two.
        let snapshots = step(16, &[0.42]);
        let taker = snapshots.iter().find(|s| s.updated_in_last_batch).unwrap();
        assert!(
            taker.id_change_probability > calm + 0.02,
            "{} after {calm}",
            taker.id_change_probability
        );
    }

    #[test]
    fn persistent_neighbour_gets_a_track() {
        let mut config = config();
        config.min_birth_distance_m = Some(1.0);
        config.birth_persistence = Some(3);
        let mut tracker = Cartesian3DTracker::new(config).unwrap();
        tracker
            .process_batch(&batch(1, 0, 0, vec![observation(0.0, 0.0, 0.0)]))
            .unwrap();
        let mut outcomes = Vec::new();
        for k in 1..=4u64 {
            let (_, report) = tracker
                .process_batch_reported(&batch(
                    1,
                    k,
                    k as i64 * 100_000_000,
                    vec![observation(0.0, 0.0, 0.0), observation(0.6, 0.0, 0.0)],
                ))
                .unwrap();
            outcomes.push(report.associations[1].outcome);
        }
        // Suppressed twice, started on the third sighting, then updated.
        assert_eq!(
            outcomes,
            vec![
                ObservationOutcome::Unmatched,
                ObservationOutcome::Unmatched,
                ObservationOutcome::Spawned,
                ObservationOutcome::Updated
            ]
        );
    }

    #[test]
    fn persistent_birth_counts_its_earlier_sightings() {
        let mut config = config();
        config.common.confirm_min_observation_times = 3;
        config.min_birth_distance_m = Some(1.0);
        config.birth_persistence = Some(3);
        let mut tracker = Cartesian3DTracker::new(config).unwrap();
        for k in 0..3u64 {
            tracker
                .process_batch(&batch(
                    1,
                    k,
                    k as i64 * 100_000_000,
                    vec![observation(0.0, 0.0, 0.0)],
                ))
                .unwrap();
        }
        let mut snapshots = Vec::new();
        for k in 3..6u64 {
            snapshots = tracker
                .process_batch(&batch(
                    1,
                    k,
                    k as i64 * 100_000_000,
                    vec![observation(0.0, 0.0, 0.0), observation(0.6, 0.0, 0.0)],
                ))
                .unwrap();
        }
        // The neighbour's track starts on its third sighting already confirmed.
        assert_eq!(snapshots.len(), 2);
        assert_eq!(snapshots[1].lifecycle, TrackLifecycleState::Confirmed);
        assert_eq!(snapshots[1].observation_times_count, 3);
    }

    #[test]
    fn intermittent_second_box_stays_suppressed() {
        let mut config = config();
        config.min_birth_distance_m = Some(1.0);
        config.birth_persistence = Some(2);
        config.birth_candidate_timeout_ns = 150_000_000;
        let mut tracker = Cartesian3DTracker::new(config).unwrap();
        tracker
            .process_batch(&batch(1, 0, 0, vec![observation(0.0, 0.0, 0.0)]))
            .unwrap();
        for k in 1..=6u64 {
            let mut observations = vec![observation(0.0, 0.0, 0.0)];
            // The second box appears every other batch only (200 ms apart).
            if k % 2 == 1 {
                observations.push(observation(0.6, 0.0, 0.0));
            }
            let (_, report) = tracker
                .process_batch_reported(&batch(1, k, k as i64 * 100_000_000, observations))
                .unwrap();
            assert!(report
                .associations
                .iter()
                .all(|a| a.outcome != ObservationOutcome::Spawned));
        }
    }

    #[test]
    fn appearance_is_ignored_when_missing_or_mismatched() {
        assert_eq!(cosine_distance(None, Some(&[1.0])), None);
        assert_eq!(cosine_distance(Some(&[1.0, 0.0]), Some(&[1.0])), None);
        assert_eq!(cosine_distance(Some(&[1.0, 0.0]), Some(&[0.0, 0.0])), None);
        assert!((cosine_distance(Some(&[1.0, 0.0]), Some(&[3.0, 0.0])).unwrap()).abs() < 1e-6);
        assert!(
            (cosine_distance(Some(&[1.0, 0.0]), Some(&[0.0, -1.0])).unwrap() - 1.0).abs() < 1e-6
        );
    }

    fn batch(
        sensor: u32,
        sequence: u64,
        timestamp_ns: i64,
        observations: Vec<Position3DObservation>,
    ) -> ObservationBatch3D {
        ObservationBatch3D {
            sensor_id: SensorId::new(sensor),
            sequence,
            timestamp: Timestamp::from_nanos(timestamp_ns),
            frame_id: FrameId::new("world"),
            observations,
        }
    }

    #[test]
    fn two_sensors_fuse_into_one_track() {
        let mut tracker = Cartesian3DTracker::new(config()).unwrap();
        tracker
            .process_batch(&batch(1, 0, 0, vec![observation(0.0, 0.0, 0.0)]))
            .unwrap();
        let snapshots = tracker
            .process_batch(&batch(2, 0, 100_000_000, vec![observation(0.1, 0.0, 0.0)]))
            .unwrap();
        assert_eq!(snapshots.len(), 1);
        assert_eq!(snapshots[0].contributing_sensors.len(), 2);
        assert_eq!(snapshots[0].contributing_sensors[0], SensorId::new(1));
        assert_eq!(snapshots[0].contributing_sensors[1], SensorId::new(2));
        assert_eq!(snapshots[0].last_update_sensor, Some(SensorId::new(2)));
    }

    #[test]
    fn same_timestamp_multi_sensor_updates_same_track() {
        let mut tracker = Cartesian3DTracker::new(config()).unwrap();
        tracker
            .process_batch(&batch(1, 0, 0, vec![observation(0.0, 0.0, 0.0)]))
            .unwrap();
        tracker
            .process_batch(&batch(2, 0, 0, vec![observation(0.0, 0.0, 0.0)]))
            .unwrap();
        assert_eq!(tracker.active_track_count(), 1);
        let snapshots = tracker.snapshots();
        assert_eq!(snapshots[0].contributing_sensors.len(), 2);
    }

    #[test]
    fn different_observation_periods_are_supported() {
        let mut tracker = Cartesian3DTracker::new(config()).unwrap();
        tracker
            .process_batch(&batch(1, 0, 0, vec![observation(0.0, 0.0, 0.0)]))
            .unwrap();
        tracker
            .process_batch(&batch(1, 1, 100_000_000, vec![observation(1.0, 0.0, 0.0)]))
            .unwrap();
        // Sensor 2 runs at a slower rate but still associates.
        let snapshots = tracker
            .process_batch(&batch(2, 0, 200_000_000, vec![observation(2.0, 0.0, 0.0)]))
            .unwrap();
        assert_eq!(snapshots.len(), 1);
        assert!(snapshots[0].velocity.x > 0.0);
    }

    #[test]
    fn frame_mismatch_is_rejected() {
        let mut tracker = Cartesian3DTracker::new(config()).unwrap();
        let mut bad = batch(1, 0, 0, vec![observation(0.0, 0.0, 0.0)]);
        bad.frame_id = FrameId::new("sensor-local");
        let error = tracker.process_batch(&bad).unwrap_err();
        assert!(matches!(
            error,
            TrackerError::Input(InputError::FrameMismatch { .. })
        ));
    }

    /// A well-observed track at x = 0 and a track at x = 1.2 that has coasted
    /// for 0.4 s; then one observation at x = 0.55. Returns the id of the
    /// track that takes it (track 1 is the well-observed one).
    fn neighbour_taking_observation(max_association_distance_m: Option<f64>) -> Option<u64> {
        let mut config = config();
        config.max_association_distance_m = max_association_distance_m;
        let mut tracker = Cartesian3DTracker::new(config).unwrap();
        let precise = |x: f64| Position3DObservation {
            covariance: Matrix3::identity() * 0.01,
            ..observation(x, 0.0, 0.0)
        };
        for step in 0..5u64 {
            let mut observations = vec![precise(0.0)];
            if step < 2 {
                observations.push(precise(1.2));
            }
            tracker
                .process_batch(&batch(1, step, step as i64 * 100_000_000, observations))
                .unwrap();
        }
        let (_, report) = tracker
            .process_batch_reported(&batch(1, 5, 500_000_000, vec![precise(0.55)]))
            .unwrap();
        assert_eq!(report.associations[0].outcome, ObservationOutcome::Updated);
        report.associations[0].track_id.map(|id| id.value())
    }

    #[test]
    fn mahalanobis_cost_favours_the_coasting_track() {
        assert_eq!(neighbour_taking_observation(None), Some(2));
    }

    #[test]
    fn distance_cost_gives_the_observation_to_the_nearer_track() {
        assert_eq!(neighbour_taking_observation(Some(1.0)), Some(1));
    }

    #[test]
    fn distance_gate_spawns_a_track_beyond_it() {
        let mut config = config();
        config.max_association_distance_m = Some(0.5);
        let mut tracker = Cartesian3DTracker::new(config).unwrap();
        tracker
            .process_batch(&batch(1, 0, 0, vec![observation(0.0, 0.0, 0.0)]))
            .unwrap();
        // Within the Mahalanobis gate (unit covariance) but 0.6 m away.
        let snapshots = tracker
            .process_batch(&batch(1, 1, 100_000_000, vec![observation(0.6, 0.0, 0.0)]))
            .unwrap();
        assert_eq!(snapshots.len(), 2);
        let mut invalid = super::tests::config();
        invalid.max_association_distance_m = Some(0.0);
        assert!(invalid.validate().is_err());
    }

    #[test]
    fn outlier_is_gated_and_spawns_track() {
        let mut tracker = Cartesian3DTracker::new(config()).unwrap();
        tracker
            .process_batch(&batch(1, 0, 0, vec![observation(0.0, 0.0, 0.0)]))
            .unwrap();
        let snapshots = tracker
            .process_batch(&batch(
                1,
                1,
                100_000_000,
                vec![observation(1000.0, 0.0, 0.0)],
            ))
            .unwrap();
        assert_eq!(snapshots.len(), 2);
        assert_eq!(snapshots[1].track_id.value(), 2);
    }

    #[test]
    fn invalid_position_is_rejected_without_state_change() {
        let mut tracker = Cartesian3DTracker::new(config()).unwrap();
        tracker
            .process_batch(&batch(1, 0, 0, vec![observation(0.0, 0.0, 0.0)]))
            .unwrap();
        let before = tracker.snapshots();
        for x in [f64::NAN, f64::INFINITY, 1e9, -1e308] {
            let bad = batch(1, 1, 100_000_000, vec![observation(x, 0.0, 0.0)]);
            assert!(tracker.process_batch(&bad).is_err());
            assert_eq!(tracker.snapshots(), before);
        }
    }

    #[test]
    fn invalid_covariance_is_rejected() {
        let mut tracker = Cartesian3DTracker::new(config()).unwrap();
        let mut bad_observation = observation(0.0, 0.0, 0.0);
        bad_observation.covariance = Matrix3::zeros();
        let bad = batch(1, 0, 0, vec![bad_observation]);
        let error = tracker.process_batch(&bad).unwrap_err();
        assert!(error.is_numeric_error() || error.is_input_error());
    }

    #[test]
    fn lost_then_deleted_by_time() {
        let config = Cartesian3DTrackerConfig {
            outage_hold_ns: 0,
            ..config()
        };
        let mut tracker = Cartesian3DTracker::new(config).unwrap();
        tracker
            .process_batch(&batch(1, 0, 0, vec![observation(0.0, 0.0, 0.0)]))
            .unwrap();
        tracker
            .predict_to(Timestamp::from_nanos(600_000_000))
            .unwrap();
        assert_eq!(tracker.snapshots()[0].lifecycle, TrackLifecycleState::Lost);
        tracker
            .predict_to(Timestamp::from_nanos(2_000_000_000))
            .unwrap();
        assert_eq!(tracker.active_track_count(), 0);
    }

    #[test]
    fn velocity_converges_for_constant_motion() {
        let mut config = config();
        config.accel_spectral_density = 0.01;
        config.initial_velocity_variance = 25.0;
        let mut tracker = Cartesian3DTracker::new(config).unwrap();
        let mut snapshots = Vec::new();
        for step in 0..6 {
            let t = step as i64 * 1_000_000_000;
            snapshots = tracker
                .process_batch(&batch(
                    1,
                    step,
                    t,
                    vec![observation(10.0 * step as f64, 0.0, 0.0)],
                ))
                .unwrap();
        }
        assert_eq!(snapshots.len(), 1);
        assert_relative_eq!(snapshots[0].velocity.x, 10.0, epsilon = 1.0);
    }

    /// A pedestrian setup: distance association, 10 Hz scans.
    fn people_config(reacquisition: Option<ReacquisitionConfig>) -> Cartesian3DTrackerConfig {
        let mut config = Cartesian3DTrackerConfig::default();
        config.common.confirm_min_observation_times = 2;
        config.common.confirmed_to_lost_ns = 500_000_000;
        config.common.lost_to_delete_ns = 3_000_000_000;
        config.max_association_distance_m = Some(1.0);
        config.accel_spectral_density = 0.5;
        config.initial_velocity_variance = 1.0;
        config.reacquisition = reacquisition;
        config
    }

    fn small(x: f64, y: f64) -> Position3DObservation {
        let mut observation = observation(x, y, 0.0);
        observation.covariance = Matrix3::identity() * 0.01;
        observation
    }

    /// Walks along +x at 1 m/s for 1 s, is hidden for `hidden_s`, then is
    /// seen at `reappear`. Returns the track ids reported at the end.
    fn occlusion_run(
        reacquisition: Option<ReacquisitionConfig>,
        hidden_s: f64,
        reappear: (f64, f64),
    ) -> (Vec<TrackId>, BatchReport3D) {
        let mut tracker = Cartesian3DTracker::new(people_config(reacquisition)).unwrap();
        let step = 100_000_000;
        let mut sequence = 0;
        for k in 0..=10 {
            let x = k as f64 * 0.1;
            tracker
                .process_batch(&batch(1, sequence, k * step, vec![small(x, 0.0)]))
                .unwrap();
            sequence += 1;
        }
        let hidden_scans = (hidden_s * 10.0).round() as i64;
        for k in 11..(11 + hidden_scans) {
            tracker
                .process_batch(&batch(1, sequence, k * step, vec![]))
                .unwrap();
            sequence += 1;
        }
        let t = (11 + hidden_scans) * step;
        let (snapshots, report) = tracker
            .process_batch_reported(&batch(1, sequence, t, vec![small(reappear.0, reappear.1)]))
            .unwrap();
        (snapshots.iter().map(|s| s.track_id).collect(), report)
    }

    /// Two people 5 m apart, seen every 0.1 s until 1 s; then `gap_s` during
    /// which `during` says what the batches hold (`None`: there are none);
    /// then both are back. Returns whether the first keeps its id.
    fn id_survives(hold_ns: i64, gap_s: f64, during: Option<&[f64]>, before: &[f64]) -> bool {
        let mut config = people_config(None);
        config.common.lost_to_delete_ns = 2_000_000_000;
        config.outage_hold_ns = hold_ns;
        let mut tracker = Cartesian3DTracker::new(config).unwrap();
        let mut sequence = 0;
        let mut step = |tracker: &mut Cartesian3DTracker, t: f64, xs: &[f64]| {
            sequence += 1;
            let batch = ObservationBatch3D {
                sensor_id: SensorId::new(1),
                sequence,
                timestamp: Timestamp::from_nanos((t * 1e9).round() as i64),
                frame_id: FrameId::new("world"),
                observations: xs.iter().map(|&x| small(x, 0.0)).collect(),
            };
            tracker.process_batch(&batch).unwrap()
        };
        let mut id = None;
        for k in 0..=10 {
            let snapshots = step(&mut tracker, 0.1 * f64::from(k), before);
            id = snapshots.iter().map(|s| s.track_id).min();
        }
        if let Some(xs) = during {
            for k in 1..(gap_s * 10.0).round() as i32 {
                step(&mut tracker, 1.0 + 0.1 * f64::from(k), xs);
            }
        }
        step(&mut tracker, 1.0 + gap_s, before)
            .iter()
            .any(|s| Some(s.track_id) == id && s.updated_in_last_batch)
    }

    #[test]
    fn ids_survive_an_outage() {
        const HOLD: i64 = 3_000_000_000;
        let two = [0.0, 5.0];
        for during in [None, Some(&[][..])] {
            assert!(id_survives(HOLD, 1.9, during, &two));
            assert!(id_survives(HOLD, 4.8, during, &two));
            assert!(!id_survives(HOLD, 5.2, during, &two));
            assert!(!id_survives(0, 2.2, during, &two), "without the hold");
        }
        // The other person is still seen: this one has really gone.
        assert!(!id_survives(HOLD, 2.2, Some(&[5.0]), &two));
        // A single person who is no longer detected has probably left, but
        // not when there are no batches at all.
        assert!(!id_survives(HOLD, 2.2, Some(&[]), &[0.0]));
        assert!(id_survives(HOLD, 2.2, None, &[0.0]));
    }

    /// Whether a person who stands keeps the id when seen again `moved` m
    /// away, 2 s after the last detection. Another one is seen all the time if
    /// `other`.
    fn id_survives_a_move(hold_ns: i64, moved: f64, other: bool) -> bool {
        let mut config = people_config(None);
        config.max_association_distance_m = Some(1.0);
        config.common.lost_to_delete_ns = 5_000_000_000;
        config.outage_hold_ns = hold_ns;
        let mut tracker = Cartesian3DTracker::new(config).unwrap();
        for k in 0..=30_i64 {
            let mut seen = Vec::new();
            if k <= 10 {
                seen.push(small(0.0, 0.0));
            } else if k == 30 {
                seen.push(small(moved, 0.0));
            }
            if other {
                seen.push(small(0.0, 9.0));
            }
            if !seen.is_empty() {
                tracker
                    .process_batch(&batch(1, k as u64, k * 100_000_000, seen))
                    .unwrap();
            }
        }
        tracker
            .snapshots()
            .iter()
            .any(|s| s.track_id == TrackId::new(1) && s.updated_in_last_batch)
    }

    #[test]
    fn detections_may_be_further_away_right_after_an_outage() {
        const HOLD: i64 = 3_000_000_000;
        assert!(id_survives_a_move(HOLD, 1.8, false));
        assert!(!id_survives_a_move(HOLD, 2.2, false));
        assert!(!id_survives_a_move(0, 1.8, false), "turned off");
        assert!(!id_survives_a_move(HOLD, 1.8, true), "no outage");
    }

    #[test]
    fn a_car_may_have_braked_during_an_outage_but_not_moved_sideways() {
        // Whether a car at 10 m/s keeps the id when it is seen again this far
        // from where it would have been, 2 s after the last detection.
        let survives = |along: f64, across: f64, own_distance: bool| {
            let mut config = people_config(None);
            config.max_association_distance_m = Some(2.0);
            config.outage_hold_ns = 3_000_000_000;
            config.max_speed_mps = None;
            config.initial_velocity_variance = 100.0;
            config.accel_spectral_density = 10.0;
            if own_distance {
                let own = ClassMotion {
                    max_association_distance_m: Some(2.0),
                    ..ClassMotion::default()
                };
                config.class_motion.insert(ClassLabel::new(7), own);
            }
            let mut tracker = Cartesian3DTracker::new(config).unwrap();
            for k in (0..=20_i64).chain([40]) {
                let (dx, dy) = if k == 40 { (along, across) } else { (0.0, 0.0) };
                let mut car = small(k as f64 + dx, dy);
                car.class_label = Some(ClassLabel::new(7));
                tracker
                    .process_batch(&batch(1, k as u64, k * 100_000_000, vec![car]))
                    .unwrap();
            }
            tracker
                .snapshots()
                .iter()
                .any(|s| s.track_id == TrackId::new(1) && s.updated_in_last_batch)
        };
        assert!(survives(-10.0, 0.0, true));
        assert!(survives(10.0, 0.0, true));
        assert!(!survives(-18.0, 0.0, true));
        assert!(!survives(0.0, 4.0, true));
        assert!(!survives(-10.0, 0.0, false), "people");
    }

    #[test]
    fn a_hidden_track_does_not_take_the_detection_of_one_in_view() {
        let mut config = people_config(None);
        config.max_association_distance_m = Some(1.0);
        config.outage_hold_ns = 3_000_000_000;
        let mut tracker = Cartesian3DTracker::new(config).unwrap();
        for k in 0..=30_i64 {
            let mut seen = vec![small(2.0, 0.0)];
            if k <= 10 {
                seen.push(small(0.0, 0.0));
            } else if k == 30 {
                // The one in view moved by 0.4 m, 1.6 m from the hidden one.
                seen = vec![small(1.6, 0.0)];
            }
            let batch = batch(1, k as u64, k * 100_000_000, seen);
            tracker.process_batch(&batch).unwrap();
            tracker.set_hidden(|track| track.position.x < 1.0);
        }
        let snapshots = tracker.snapshots();
        let updated: Vec<_> = snapshots
            .iter()
            .filter(|s| s.updated_in_last_batch)
            .map(|s| s.position.x > 1.0 && s.track_id == TrackId::new(1))
            .collect();
        assert_eq!(updated, vec![true]);
        assert_eq!(snapshots.len(), 2, "the hidden one is still there");
    }

    #[test]
    fn reacquisition_keeps_the_id_of_a_person_who_stopped_while_hidden() {
        // The prediction runs on to x = 2.5; the person stopped at x = 1.1.
        let (ids, report) = occlusion_run(None, 1.5, (1.1, 0.0));
        assert_eq!(report.associations[0].outcome, ObservationOutcome::Spawned);
        assert_eq!(ids.len(), 2, "without re-acquisition a new track starts");

        let (ids, report) = occlusion_run(Some(ReacquisitionConfig::default()), 1.5, (1.1, 0.0));
        assert_eq!(
            report.associations[0].outcome,
            ObservationOutcome::Reacquired
        );
        assert_eq!(report.associations[0].track_id, Some(TrackId::new(1)));
        assert_eq!(ids, vec![TrackId::new(1)]);
    }

    #[test]
    fn reacquisition_follows_a_turn_within_the_growing_radius() {
        // Turned to +y while hidden for 1 s: 1.2 m from the last sighting,
        // 1.7 m from the prediction; radius 1 + 0.8 = 1.8 m.
        let (ids, report) = occlusion_run(Some(ReacquisitionConfig::default()), 1.0, (1.0, 1.2));
        assert_eq!(
            report.associations[0].outcome,
            ObservationOutcome::Reacquired
        );
        assert_eq!(ids, vec![TrackId::new(1)]);
        // Far away: a different object, which starts its own track.
        let (ids, report) = occlusion_run(Some(ReacquisitionConfig::default()), 1.0, (1.0, 6.0));
        assert_eq!(report.associations[0].outcome, ObservationOutcome::Spawned);
        assert_eq!(ids.len(), 2);
    }

    #[test]
    fn reacquired_track_restarts_from_the_observation() {
        let mut tracker =
            Cartesian3DTracker::new(people_config(Some(ReacquisitionConfig::default()))).unwrap();
        for k in 0..=10 {
            tracker
                .process_batch(&batch(
                    1,
                    k as u64,
                    k * 100_000_000,
                    vec![small(k as f64 * 0.1, 0.0)],
                ))
                .unwrap();
        }
        // Hidden for 1 s, then seen 1.5 m to the side of the last sighting.
        let snapshots = tracker
            .process_batch(&batch(1, 11, 2_000_000_000, vec![small(1.0, 1.5)]))
            .unwrap();
        assert_eq!(snapshots.len(), 1);
        let track = &snapshots[0];
        assert_eq!(track.lifecycle, TrackLifecycleState::Confirmed);
        assert_relative_eq!(track.position.y, 1.5, epsilon = 1e-9);
        // Mean velocity over the 1 s gap: (0, 1.5) m/s.
        assert_relative_eq!(track.velocity.x, 0.0, epsilon = 1e-9);
        assert_relative_eq!(track.velocity.y, 1.5, epsilon = 1e-9);
        assert_relative_eq!(track.covariance[(4, 4)], 1.0, epsilon = 1e-12);
    }

    #[test]
    fn speed_clamp_resets_an_implausible_velocity() {
        let mut config = people_config(None);
        config.max_association_distance_m = Some(3.0);
        config.gate_squared_mahalanobis = 1e6;
        config.max_speed_mps = Some(3.0);
        let mut tracker = Cartesian3DTracker::new(config).unwrap();
        let mut clamped = 0;
        for k in 0..6 {
            // 2 m per 0.1 s: 20 m/s.
            let (snapshots, report) = tracker
                .process_batch_reported(&batch(
                    1,
                    k,
                    k as i64 * 100_000_000,
                    vec![small(2.0 * k as f64, 0.0)],
                ))
                .unwrap();
            clamped += report.speed_clamped_track_ids.len();
            assert_eq!(snapshots.len(), 1);
            assert!(snapshots[0].velocity.xy().norm() <= 3.0 + 1e-9);
        }
        assert!(clamped > 0);
    }

    #[test]
    fn nis_average_is_reported() {
        let mut tracker = Cartesian3DTracker::new(config()).unwrap();
        tracker
            .process_batch(&batch(1, 0, 0, vec![observation(0.0, 0.0, 0.0)]))
            .unwrap();
        let (snapshots, report) = tracker
            .process_batch_reported(&batch(1, 1, 100_000_000, vec![observation(1.0, 0.0, 0.0)]))
            .unwrap();
        let mean = report.mean_nis.unwrap();
        assert!(mean > 0.0 && mean.is_finite());
        assert_relative_eq!(snapshots[0].nis_average.unwrap(), mean, epsilon = 1e-12);
    }

    #[test]
    fn a_numerically_broken_track_is_dropped_and_the_batch_still_applies() {
        let mut tracker = Cartesian3DTracker::new(config()).unwrap();
        let mut huge = observation(0.0, 0.0, 0.0);
        huge.covariance = Matrix3::identity() * 1.5e308;
        tracker
            .process_batch(&batch(
                1,
                0,
                0,
                vec![huge.clone(), observation(50.0, 0.0, 0.0)],
            ))
            .unwrap();
        // Innovation covariance P + R of the first track overflows.
        let (snapshots, report) = tracker
            .process_batch_reported(&batch(
                1,
                1,
                100_000_000,
                vec![huge, observation(50.1, 0.0, 0.0)],
            ))
            .unwrap();
        assert_eq!(report.failed_track_ids, vec![TrackId::new(1)]);
        assert!(snapshots.iter().all(|s| s.track_id != TrackId::new(1)));
        let healthy = snapshots
            .iter()
            .find(|s| s.track_id == TrackId::new(2))
            .unwrap();
        assert!(healthy.updated_in_last_batch);
    }

    #[test]
    fn reset_accepts_an_earlier_timeline_and_never_reuses_ids() {
        let mut tracker = Cartesian3DTracker::new(config()).unwrap();
        tracker
            .process_batch(&batch(
                1,
                5,
                10_000_000_000,
                vec![observation(0.0, 0.0, 0.0)],
            ))
            .unwrap();
        assert!(tracker
            .process_batch(&batch(1, 0, 0, vec![observation(0.0, 0.0, 0.0)]))
            .is_err());
        tracker.reset();
        assert_eq!(tracker.active_track_count(), 0);
        assert_eq!(tracker.current_time(), None);
        let snapshots = tracker
            .process_batch(&batch(1, 0, 0, vec![observation(0.0, 0.0, 0.0)]))
            .unwrap();
        assert_eq!(snapshots[0].track_id, TrackId::new(2));
    }

    #[test]
    fn reacquisition_config_is_validated() {
        let mut config = people_config(Some(ReacquisitionConfig {
            max_distance_m: 0.5,
            ..ReacquisitionConfig::default()
        }));
        assert!(config.validate().is_err());
        config.reacquisition = None;
        config.max_speed_mps = Some(0.0);
        assert!(config.validate().is_err());
        let radius = ReacquisitionConfig::default();
        assert_relative_eq!(radius.radius_m(0), 1.0);
        assert_relative_eq!(radius.radius_m(1_200_000_000), 2.0);
        assert_relative_eq!(radius.radius_m(60_000_000_000), 3.0);
    }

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
            (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
        }
    }

    /// Five targets under the tracker's own motion model, detected with
    /// noise `true_std` (horizontal) and `true_std * z_factor` (vertical) but
    /// reported with `declared_std` on every axis. Returns the final noise
    /// scales and the mean NEES of the position (truth vs. estimate, with the
    /// reported covariance) over the last half of the run.
    fn noise_run(adaptive: bool, true_std: f64, declared_std: f64) -> (NoiseScale, f64) {
        noise_run_z(adaptive.then(two_sided), true_std, 1.0, declared_std)
    }

    /// Adaptation that may also shrink the covariance.
    fn two_sided() -> AdaptiveNoiseConfig {
        AdaptiveNoiseConfig {
            min_scale: 0.01,
            ..AdaptiveNoiseConfig::default()
        }
    }

    fn noise_run_z(
        adaptive: Option<AdaptiveNoiseConfig>,
        true_std: f64,
        z_factor: f64,
        declared_std: f64,
    ) -> (NoiseScale, f64) {
        let q = 0.5;
        let dt = 0.1;
        let mut config = people_config(None);
        config.accel_spectral_density = q;
        config.gate_squared_mahalanobis = 1e4;
        config.max_association_distance_m = Some(2.0);
        config.adaptive_noise = adaptive;
        let mut tracker = Cartesian3DTracker::new(config).unwrap();
        let mut noise = Gaussian(0x9e37_79b9_7f4a_7c15);
        let mut truth: Vec<(Vector3<f64>, Vector3<f64>)> = (0..5)
            // Far apart: the random walks never bring two targets close.
            .map(|k| {
                (
                    Vector3::new(10_000.0 * k as f64, 0.0, 0.0),
                    Vector3::zeros(),
                )
            })
            .collect();
        let steps = 1200;
        let (mut nees_sum, mut nees_count) = (0.0, 0);
        for step in 0..steps {
            for (position, velocity) in &mut truth {
                for axis in 0..3 {
                    let accel = noise.sample() * (q / dt).sqrt();
                    position[axis] += velocity[axis] * dt + 0.5 * accel * dt * dt;
                    velocity[axis] += accel * dt;
                }
            }
            let observations = truth
                .iter()
                .map(|(position, _)| {
                    let mut observation = observation(0.0, 0.0, 0.0);
                    observation.position = position
                        + Vector3::new(noise.sample(), noise.sample(), noise.sample() * z_factor)
                            * true_std;
                    observation.covariance = Matrix3::identity() * declared_std * declared_std;
                    observation
                })
                .collect();
            let snapshots = tracker
                .process_batch(&batch(
                    1,
                    step as u64,
                    step as i64 * 100_000_000,
                    observations,
                ))
                .unwrap();
            if step >= steps / 2 {
                for snapshot in &snapshots {
                    // One track per target, started in target order.
                    let k = snapshot.track_id.value() as usize - 1;
                    let error = snapshot.position - truth[k].0;
                    let p = snapshot.covariance.fixed_view::<3, 3>(0, 0).into_owned();
                    nees_sum += (error.transpose() * p.try_inverse().unwrap() * error)[0];
                    nees_count += 1;
                }
            }
        }
        (
            tracker.adaptive_noise_scale(SensorId::new(1)),
            nees_sum / nees_count as f64,
        )
    }

    #[test]
    fn adaptive_noise_learns_an_overstated_covariance() {
        // Reported 0.3 m, actual 0.1 m: the right scale is 1/9.
        let (scale, nees) = noise_run(true, 0.1, 0.3);
        assert!((0.07..0.17).contains(&scale.horizontal), "{scale:?}");
        assert!((0.07..0.17).contains(&scale.vertical), "{scale:?}");
        assert!((2.0..4.5).contains(&nees), "nees {nees}");
        let (scale, nees_fixed) = noise_run(false, 0.1, 0.3);
        assert_eq!(scale, NoiseScale::ONE);
        assert!(
            nees_fixed < 1.5,
            "fixed covariance is conservative: {nees_fixed}"
        );
    }

    #[test]
    fn calibrated_noise_scale_is_applied_per_axis_and_validated() {
        let run = |scale: NoiseScale| {
            let mut config = config();
            config.measurement_noise_scale = scale;
            let mut tracker = Cartesian3DTracker::new(config).unwrap();
            let (snapshots, _) = tracker
                .process_batch_reported(&batch(1, 0, 0, vec![observation(0.0, 0.0, 0.0)]))
                .unwrap();
            snapshots[0].covariance
        };
        let base = run(NoiseScale::ONE);
        let scaled = run(NoiseScale {
            horizontal: 0.25,
            vertical: 0.01,
        });
        // A new track starts with the (scaled) detection covariance.
        assert!((scaled[(0, 0)] - 0.25 * base[(0, 0)]).abs() < 1e-12);
        assert!((scaled[(1, 1)] - 0.25 * base[(1, 1)]).abs() < 1e-12);
        assert!((scaled[(2, 2)] - 0.01 * base[(2, 2)]).abs() < 1e-12);
        let mut config = config();
        config.measurement_noise_scale.vertical = 0.0;
        assert!(Cartesian3DTracker::new(config).is_err());
    }

    #[test]
    fn adaptive_noise_only_inflates_by_default() {
        let config = Some(AdaptiveNoiseConfig::default());
        // Overstated: left alone.
        let (scale, _) = noise_run_z(config.clone(), 0.1, 1.0, 0.3);
        assert_eq!(scale, NoiseScale::ONE);
        // Understated: inflated.
        let (scale, nees) = noise_run_z(config, 0.3, 1.0, 0.1);
        assert!((6.0..13.0).contains(&scale.horizontal), "{scale:?}");
        assert!((2.0..4.5).contains(&nees), "nees {nees}");
    }

    #[test]
    fn adaptive_noise_learns_an_understated_covariance() {
        // Reported 0.1 m, actual 0.3 m: the right scale is 9.
        let (scale, nees) = noise_run(true, 0.3, 0.1);
        assert!((6.0..13.0).contains(&scale.horizontal), "{scale:?}");
        assert!((6.0..13.0).contains(&scale.vertical), "{scale:?}");
        assert!((2.0..4.5).contains(&nees), "nees {nees}");
        let (_, nees_fixed) = noise_run(false, 0.3, 0.1);
        assert!(
            nees_fixed > 6.0,
            "fixed covariance is overconfident: {nees_fixed}"
        );
    }

    #[test]
    fn adaptive_noise_keeps_a_correct_covariance() {
        let (scale, nees) = noise_run(true, 0.2, 0.2);
        assert!((0.75..1.35).contains(&scale.horizontal), "{scale:?}");
        assert!((0.75..1.35).contains(&scale.vertical), "{scale:?}");
        assert!((2.0..4.5).contains(&nees), "nees {nees}");
    }

    #[test]
    fn adaptive_noise_scales_height_separately() {
        // Horizontal 0.1 m, vertical 0.025 m, both reported as 0.2 m: the
        // right scales are 1/4 and 1/64.
        let (scale, nees) = noise_run_z(Some(two_sided()), 0.1, 0.25, 0.2);
        assert!((0.18..0.33).contains(&scale.horizontal), "{scale:?}");
        assert!((0.010..0.025).contains(&scale.vertical), "{scale:?}");
        assert!((2.0..4.5).contains(&nees), "nees {nees}");
    }
}
