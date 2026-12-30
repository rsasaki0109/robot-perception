//! The camera-assisted LiDAR tracking engine.
//!
//! The engine is the SDK entry point. It ties together:
//!
//! * calibration and (optional) ego-pose based normalization,
//! * (optional) ego-pose correction from static landmarks,
//! * the bounded asynchronous reorder buffer,
//! * the core [`Cartesian3DTracker`] for LiDAR position tracking,
//! * camera-to-track association and class evidence,
//! * diagnostics and per-frame outputs.
//!
//! The tracking mode selects how much of the camera information is used:
//!
//! * [`TrackingMode::LidarOnly`] — camera batches are ignored entirely.
//! * [`TrackingMode::CameraAssociated`] — camera associations and class
//!   evidence are recorded, but not fed back into the LiDAR association.
//! * [`TrackingMode::CameraAssisted`] — the accumulated camera class evidence
//!   is applied as a *soft* class prior on the core tracker.
//!
//! The camera never updates the 3D state, so position accuracy is not assumed
//! to improve.

use std::collections::{BTreeMap, HashMap, HashSet};

use nalgebra::{Matrix3, Vector2, Vector3};
use robot_perception_core::math::validate_covariance;
use robot_perception_core::{
    BBox2D, BatchReport3D, Cartesian3DTracker, Cartesian3DTrackerConfig, ClassLabel, ClassPrior,
    FrameId, ObservationAssociation, ObservationBatch3D, ObservationOutcome, Position3DObservation,
    RigidTransform3D, SensorId, Timestamp, Track3DSnapshot, TrackId, TrackLifecycleState,
};
use serde::{Deserialize, Serialize};

use crate::camera::{
    associate_camera, CameraAssociationConfig, CameraDetectionMatch, CameraMatchReason,
    ClassEvidence, ClassEvidenceConfig,
};
use crate::camera_angle::{BoxAngles, CameraAngles, FoundAngles, SeenPerson};
use crate::camera_height::CameraHeights;
use crate::camera_place::UnplacedPeople;
use crate::diagnostics::{
    AllCounters, DiagnosticEvent, DiagnosticLevel, DiagnosticLog, EngineCounters,
};
use crate::error::{EngineError, EngineResult};
use crate::geometry::{compose, inverse, Box3DShape, Calibration, ProjectedBox};
use crate::health::{
    FrameHealth, HealthConfig, HealthMonitor, ScanFacts, Sighting, RECENT_TRACK_NS,
};
use crate::input::{CameraBatch, EngineBatch, LidarBatch, LidarDetection};
use crate::landmarks::{LandmarkConfig, LandmarkPoseCorrector, RepeatedLandmarks};
use crate::late_pose::LatePoseCorrector;
use crate::pose_delay::PoseDelay;
use crate::pose_jump::{shift_output, PoseMonitor};
use crate::refusals::{needed_std_m, ClassAssociations};
use crate::reorder::{AsyncReorderBuffer, IngestOutcome, ReorderConfig};
use crate::spread::TakenDetection;

/// How close to a track a refused detection must be to count as the track's,
/// when the tracker has no `max_association_distance_m` (m).
const DEFAULT_REFUSAL_DISTANCE_M: f64 = 1.0;

/// How much camera information is used.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrackingMode {
    /// Ignore the camera entirely.
    LidarOnly,
    /// Associate the camera but do not influence LiDAR association.
    CameraAssociated,
    /// Use camera class evidence as a soft prior on LiDAR association.
    CameraAssisted,
    /// Track people from the camera alone: their positions come from the
    /// boxes ([`crate::lift`]). LiDAR batches are ignored.
    CameraOnly,
}

impl TrackingMode {
    /// Stable lowercase name.
    pub const fn as_str(self) -> &'static str {
        match self {
            TrackingMode::LidarOnly => "lidar_only",
            TrackingMode::CameraAssociated => "camera_associated",
            TrackingMode::CameraAssisted => "camera_assisted",
            TrackingMode::CameraOnly => "camera_only",
        }
    }
}

/// Engine configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineConfig {
    /// Tracking mode.
    pub mode: TrackingMode,
    /// Core tracker configuration.
    pub tracker: Cartesian3DTrackerConfig,
    /// Camera association configuration.
    pub camera_association: CameraAssociationConfig,
    /// Positions from camera boxes, for [`TrackingMode::CameraOnly`].
    pub camera_lift: crate::lift::CameraLiftConfig,
    /// Class evidence configuration.
    pub class_evidence: ClassEvidenceConfig,
    /// Reorder buffer configuration.
    pub reorder: ReorderConfig,
    /// Camera class id to tracking class id map.
    pub class_map: crate::input::ClassMap,
    /// Shape metadata older than this (relative to the camera time) is not
    /// used for projection.
    pub max_shape_age_ns: i64,
    /// Tracks whose last spatial update is older than this are not projected.
    pub max_track_age_for_projection_ns: i64,
    /// When set, each LiDAR batch's static landmarks correct its ego pose
    /// before its detections are tracked ([`crate::landmarks`]). `None`
    /// uses the poses as given.
    pub pose_correction: Option<LandmarkConfig>,
    /// Weight of the newest detection in a track's confidence
    /// ([`TrackOutput::confidence`]), in `(0, 1]`; 1 keeps only the newest
    /// detection's score.
    pub confidence_alpha: f64,
    /// Thresholds of the per-frame health ([`crate::health`]).
    pub health: HealthConfig,
    /// When a batch's event time is this much (ns) older than the last
    /// processed one, the timeline is taken to have restarted (a log replayed
    /// from the start, a simulator reset, a clock jump): the batches still
    /// buffered are processed, every track is dropped and tracking restarts
    /// at the new time, with new ids. Smaller jumps are late batches and are
    /// dropped. `None` drops every late batch, so a restarted timeline is
    /// never tracked again.
    pub reset_on_time_jump_ns: Option<i64>,
    /// When the ego pose jumps ([`HealthConfig::pose_jump_m`],
    /// [`HealthConfig::pose_jump_deg`]), move every track by the jump, so
    /// that it stays where it was relative to the robot and keeps its id.
    /// Only done when the pose was steady before and the detections then lie
    /// clearly closer to the tracks, so a pose that merely jitters does not
    /// move them.
    pub follow_pose_jumps: bool,
    /// When the ego heading is off by 1.5 to 8 degrees, as it can be for some
    /// scans when the robot starts or stops turning, turn every track with it,
    /// so that people keep their ids. The error is found from the detections:
    /// it moves all of them around the robot by the same angle. Needs the
    /// sensor's pose and at least 4 people.
    pub follow_heading_errors: bool,
    /// Correct ego poses that are late or early by the delay found from the
    /// tracks ([`FrameHealth::pose_delay_ms`]), once it is beyond
    /// [`HealthConfig::max_pose_delay_ms`](crate::health::HealthConfig). Off by
    /// default: the tracks are then right in the map, but no longer relative
    /// to the late poses. Not together with `pose_correction`.
    pub follow_pose_delay: bool,
    /// Two tracks of different classes whose boxes overlap by more than this
    /// (intersection over union seen from above) are one object that the
    /// detector reported twice: the weaker one is marked
    /// ([`TrackOutput::duplicate_of`]). Needs detections with a shape. `None`
    /// marks nothing.
    pub duplicate_iou: Option<f64>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        EngineConfig {
            mode: TrackingMode::CameraAssociated,
            tracker: Cartesian3DTrackerConfig {
                // LiDAR position updates at ~10 Hz: tracks observed in the last
                // three scans (up to two misses) are associated before tracks
                // that have coasted longer. Tuned on CODa and KITTI; see
                // docs/evaluation.md ("Matching cascade").
                recent_track_window_ns: Some(350_000_000),
                ..Cartesian3DTrackerConfig::default()
            },
            camera_association: CameraAssociationConfig::default(),
            camera_lift: crate::lift::CameraLiftConfig::default(),
            class_evidence: ClassEvidenceConfig::default(),
            reorder: ReorderConfig::default(),
            class_map: crate::input::ClassMap::identity(),
            max_shape_age_ns: 500_000_000,
            max_track_age_for_projection_ns: 1_000_000_000,
            pose_correction: None,
            // Tuned on half of the KITTI tracking validation split; see
            // docs/evaluation.md ("Track confidence").
            confidence_alpha: 0.3,
            health: HealthConfig::default(),
            reset_on_time_jump_ns: Some(2_000_000_000),
            follow_pose_jumps: true,
            follow_heading_errors: true,
            follow_pose_delay: false,
            // docs/evaluation.md ("One object as two classes").
            duplicate_iou: Some(0.3),
        }
    }
}

impl EngineConfig {
    /// Validates the configuration.
    pub fn validate(&self) -> EngineResult<()> {
        self.tracker
            .validate()
            .map_err(|error| EngineError::config(format!("tracker: {error}")))?;
        self.camera_association.validate()?;
        self.class_evidence.validate()?;
        self.camera_lift.validate()?;
        self.reorder.validate()?;
        if matches!(self.duplicate_iou, Some(iou) if !(iou > 0.0 && iou < 1.0)) {
            return Err(EngineError::config("duplicate_iou must be between 0 and 1"));
        }
        if self.max_shape_age_ns <= 0 {
            return Err(EngineError::config("max_shape_age_ns must be > 0"));
        }
        if self.max_track_age_for_projection_ns <= 0 {
            return Err(EngineError::config(
                "max_track_age_for_projection_ns must be > 0",
            ));
        }
        if self.follow_pose_delay && self.pose_correction.is_some() {
            return Err(EngineError::config(
                "follow_pose_delay cannot be combined with pose_correction",
            ));
        }
        if self.follow_pose_delay && self.health.max_pose_delay_ms == 0.0 {
            return Err(EngineError::config(
                "follow_pose_delay needs health.max_pose_delay_ms above 0",
            ));
        }
        if let Some(pose_correction) = &self.pose_correction {
            pose_correction.validate()?;
        }
        if !(self.confidence_alpha > 0.0 && self.confidence_alpha <= 1.0) {
            return Err(EngineError::config("confidence_alpha must be in (0, 1]"));
        }
        self.health.validate()?;
        if let Some(jump) = self.reset_on_time_jump_ns {
            if jump <= self.reorder.window_ns.max(0) {
                return Err(EngineError::config(
                    "reset_on_time_jump_ns must be larger than the reorder window",
                ));
            }
        }
        Ok(())
    }
}

/// Per-track output for one processed timestamp.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackOutput {
    /// Track id.
    pub track_id: u64,
    /// Lifecycle name.
    pub lifecycle: String,
    /// State time.
    pub state_timestamp_ns: i64,
    /// Last spatial (LiDAR) update time.
    pub last_spatial_update_ns: Option<i64>,
    /// Last time the camera supported (associated with) this track.
    pub last_camera_support_ns: Option<i64>,
    /// Age since the last spatial update, at `state_timestamp_ns`.
    pub age_since_spatial_update_ns: i64,
    /// Whether the estimate is prediction-only.
    pub prediction_only: bool,
    /// Position in metres.
    pub position: Vec<f64>,
    /// Velocity in metres per second.
    pub velocity: Vec<f64>,
    /// Row-major `6x6` covariance.
    pub covariance: Vec<f64>,
    /// Class from positional observations.
    pub class_label: Option<u32>,
    /// Soft class prior `[label, confidence]`.
    pub class_prior: Option<Vec<f64>>,
    /// Contributing sensors.
    pub contributing_sensors: Vec<u32>,
    /// Distinct observation timestamps.
    pub observation_times_count: u32,
    /// Confidence in `[0, 1]` that the track is a real object now: the
    /// exponential moving average (weight `confidence_alpha`) of the
    /// log-odds of the detection scores that updated it, as a probability.
    /// Low while the track rests on weak detections (a person far away),
    /// high once they are strong; the id stays the same throughout. `None`
    /// for tracks without a detection score (the factor-graph refiner).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
    /// Moving average of the normalized innovation squared of the track's
    /// updates (expectation 3 for a consistent filter); see
    /// `Track3DSnapshot::nis_average`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nis_average: Option<f64>,
    /// Probability (0-1) that the track moved to another person within the
    /// last second; see `Track3DSnapshot::id_change_probability`. `None` for
    /// the factor-graph refiner, which re-decides the associations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id_change_probability: Option<f64>,
    /// Standard deviations and the horizontal 95 % ellipse derived from
    /// `covariance`, for consumers that do not want the full matrix.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<TrackUncertainty>,
    /// Id of the stronger track that stands for the same object: the detector
    /// reported it as two classes and the boxes overlap
    /// ([`EngineConfig::duplicate_iou`]). Skip these tracks to get one per
    /// object.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duplicate_of: Option<u64>,
    /// Error of the position that stays while the same thing is seen (m^2,
    /// row-major `3x3`), such as a person's height that differs from the mean
    /// in `camera_only` mode. The filter takes it for new noise in every image,
    /// so its covariance shrinks too much; [`TrackOutput::add_lasting_error`].
    #[serde(skip)]
    pub lasting_error: Option<[f64; 9]>,
    /// The object was not seen because the sensor cannot see there now
    /// (covered, or outside the camera's image), for up to
    /// `outage_hold_ns`: it is probably still there, where the prediction
    /// says. Do not drive as if it were gone, even if `lifecycle` is `lost`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub out_of_sight: bool,
}

/// Summary of a track's covariance ([`TrackOutput::uncertainty`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackUncertainty {
    /// Standard deviation of `[x, y, z]` (m).
    pub position_std: Vec<f64>,
    /// Standard deviation of `[vx, vy, vz]` (m/s).
    pub velocity_std: Vec<f64>,
    /// Horizontal position ellipse holding the object with 95 % probability
    /// (chi-square, 2 degrees of freedom): semi-axes (m) and the major
    /// axis's angle from the x axis (rad, in `(-pi/2, pi/2]`).
    pub position_ellipse_95: PositionEllipse,
}

/// A horizontal ellipse ([`TrackUncertainty::position_ellipse_95`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PositionEllipse {
    /// Semi-major axis (m).
    pub semi_major_m: f64,
    /// Semi-minor axis (m).
    pub semi_minor_m: f64,
    /// Angle of the major axis from the x axis (rad).
    pub yaw_rad: f64,
}

/// 0.95 quantile of the chi-square distribution with 2 degrees of freedom.
const CHI2_2DOF_95: f64 = 5.991_464_547_107_979;

impl TrackUncertainty {
    /// Derives the summary from a row-major `6x6` covariance; `None` when it
    /// is malformed.
    pub fn from_covariance(covariance: &[f64]) -> Option<Self> {
        if covariance.len() != 36 || !covariance.iter().all(|v| v.is_finite()) {
            return None;
        }
        let variance = |k: usize| covariance[7 * k].max(0.0);
        let (a, b, c) = (covariance[0], covariance[1], covariance[7]);
        // Eigenvalues of [[a, b], [b, c]].
        let mean = 0.5 * (a + c);
        let radius = (0.25 * (a - c) * (a - c) + b * b).sqrt();
        let major = (mean + radius).max(0.0);
        let minor = (mean - radius).max(0.0);
        let yaw = 0.5 * (2.0 * b).atan2(a - c);
        Some(TrackUncertainty {
            position_std: (0..3).map(|k| variance(k).sqrt()).collect(),
            velocity_std: (3..6).map(|k| variance(k).sqrt()).collect(),
            position_ellipse_95: PositionEllipse {
                semi_major_m: (CHI2_2DOF_95 * major).sqrt(),
                semi_minor_m: (CHI2_2DOF_95 * minor).sqrt(),
                yaw_rad: yaw,
            },
        })
    }
}

impl TrackOutput {
    /// Adds [`TrackOutput::lasting_error`] to the position covariance. Done
    /// once, on the frames that are reported: smoothing needs the filter's own.
    pub fn add_lasting_error(&mut self) {
        let Some(error) = self.lasting_error.take() else {
            return;
        };
        if self.covariance.len() == 36 {
            for (k, value) in error.iter().enumerate() {
                self.covariance[6 * (k / 3) + k % 3] += value;
            }
            self.refresh_uncertainty();
        }
    }

    /// Recomputes [`TrackOutput::uncertainty`] from the covariance, after
    /// the covariance changed (smoothing, refinement).
    pub fn refresh_uncertainty(&mut self) {
        self.uncertainty = TrackUncertainty::from_covariance(&self.covariance);
    }
}

/// Association summary for one LiDAR observation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LidarAssociationOutput {
    /// Index in the batch.
    pub observation_index: usize,
    /// Track it updated or spawned.
    pub track_id: Option<u64>,
    /// `updated`, `spawned` or `unmatched`.
    pub outcome: String,
    /// Assignment cost, if matched.
    pub cost: Option<f64>,
}

/// Output produced for each processed LiDAR batch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LidarFrameOutput {
    /// Mode.
    pub mode: TrackingMode,
    /// Event time.
    pub timestamp_ns: i64,
    /// Live tracks after the batch.
    pub tracks: Vec<TrackOutput>,
    /// LiDAR observation positions in the tracking frame (normalized).
    pub observations: Vec<Vec<f64>>,
    /// LiDAR observation associations.
    pub associations: Vec<LidarAssociationOutput>,
    /// Tracks not matched by any observation.
    pub unmatched_track_ids: Vec<u64>,
    /// With pose correction (from landmarks, or of late poses): the row-major
    /// `4x4` transform from the tracking frame as given by the poses to the
    /// corrected one this scan was tracked in. Map anything expressed with the given poses (e.g. ground truth)
    /// through it before comparing it with this frame's tracks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pose_correction: Option<Vec<f64>>,
    /// The ego pose jumped at this scan and every track was moved by this
    /// row-major `4x4` transform of the tracking frame first
    /// ([`EngineConfig::follow_pose_jumps`]). Positions remembered from
    /// earlier frames need the same transform to be compared with this one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pose_jump_shift: Option<Vec<f64>>,
    /// The ego heading was off at this scan and every track was turned with it
    /// by this row-major `4x4` transform first
    /// ([`EngineConfig::follow_heading_errors`]). The error passes within some
    /// scans, so do not apply it to positions remembered in the map.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heading_shift: Option<Vec<f64>>,
    /// The tracks' states were smoothed with later scans
    /// ([`crate::smoother::FixedLagSmoother`]); the frame is emitted late.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub smoothed: bool,
    /// Health of the pipeline at this scan ([`crate::health`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub health: Option<FrameHealth>,
}

impl LidarFrameOutput {
    /// Timeline epoch of the frame: the number of timeline resets before it
    /// (see [`EngineConfig::reset_on_time_jump_ns`]). Frames of different
    /// epochs must not be smoothed or refined together.
    pub fn epoch(&self) -> u64 {
        self.health.as_ref().map_or(0, |health| health.epoch)
    }
}

/// One camera association record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraMatchOutput {
    /// Index in the camera batch.
    pub detection_index: usize,
    /// Detection id.
    pub detection_id: u64,
    /// Detection box `[x_min, y_min, x_max, y_max]` in pixels.
    pub detection_bbox: Vec<f64>,
    /// Associated track.
    pub track_id: Option<u64>,
    /// Projected track box `[x_min, y_min, x_max, y_max]`.
    pub projected_bbox: Option<Vec<f64>>,
    /// Assignment cost (`1 - IoU`).
    pub cost: Option<f64>,
    /// Best IoU over all candidate tracks.
    pub best_iou: f64,
    /// Whether accepted.
    pub accepted: bool,
    /// `accepted`, `gated_iou` or `unmatched`.
    pub reason: String,
}

/// A track that could not be projected, with the reason.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProjectionRejectionOutput {
    /// Track id.
    pub track_id: u64,
    /// Machine-readable reason.
    pub reason: String,
}

/// Output produced for each processed camera batch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraFrameOutput {
    /// Mode.
    pub mode: TrackingMode,
    /// Camera event time.
    pub timestamp_ns: i64,
    /// Camera association records.
    pub matches: Vec<CameraMatchOutput>,
    /// Tracks excluded from projection and why.
    pub projection_rejections: Vec<ProjectionRejectionOutput>,
}

#[derive(Debug, Clone)]
struct ShapeRecord {
    shape: Box3DShape,
    captured_at: Timestamp,
}

/// A camera that has sent nothing for so long (ns) sees nothing.
const CAMERA_SILENT_NS: i64 = 1_000_000_000;

/// So close to the border of the image (m) a person may be outside.
const BORDER_M: f64 = 0.1;

/// By then (ns) each of several cameras has sent an image.
const CAMERA_ROUND_NS: i64 = 250_000_000;

/// One of the cameras of `camera_only` mode.
#[derive(Debug, Clone)]
struct View {
    calibration: Calibration,
    /// Of its last batch.
    time: Timestamp,
    /// Its monitor, while another camera's batch is processed.
    health: Option<HealthMonitor>,
}

/// A camera of which images arrive, and where it is now.
struct Looking {
    sensor: SensorId,
    camera: RigidTransform3D,
    from_tracking: RigidTransform3D,
    calibration: Calibration,
}

impl Looking {
    fn covers(&self, position: &Vector3<f64>, margin_m: f64) -> bool {
        crate::lift::in_view(
            &self.from_tracking.transform_position(position),
            &self.calibration,
            margin_m,
        )
    }
}

/// Camera-assisted LiDAR tracking engine.
pub struct CameraAssistedLidarEngine {
    config: EngineConfig,
    calibration: Calibration,
    poses: Option<crate::geometry::PoseTrack>,
    tracker: Cartesian3DTracker,
    shapes: HashMap<TrackId, ShapeRecord>,
    class_evidence: HashMap<TrackId, ClassEvidence>,
    last_camera_support: HashMap<TrackId, Timestamp>,
    /// `camera_only`: [`TrackOutput::lasting_error`] by track.
    lasting_errors: HashMap<TrackId, [f64; 9]>,
    /// Per track: moving average of its detections' log-odds.
    confidence: HashMap<TrackId, f64>,
    /// Tracks not marked as duplicates in the last LiDAR frame.
    shown: std::collections::HashSet<u64>,
    buffer: AsyncReorderBuffer,
    pose_corrector: Option<LandmarkPoseCorrector>,
    repeated_landmarks: RepeatedLandmarks,
    /// Follows the poses the detections are placed with (after correction).
    pose_monitor: PoseMonitor,
    late_poses: LatePoseCorrector,
    /// The correction of the last LiDAR scan, for the camera.
    late_pose_shift: Option<RigidTransform3D>,
    /// Batches whose event time jumped, waiting for a second one of the same
    /// sensor to confirm the jump ([`Self::ingest`]).
    suspects: Vec<(EngineBatch, Timestamp)>,
    /// Largest event time minus arrival time of the accepted batches (ns).
    max_lead_ns: Option<i64>,
    /// Largest event time of the accepted batches (ns).
    newest_event_ns: Option<i64>,
    health: HealthMonitor,
    /// Cameras of `camera_only` mode heard of so far.
    views: BTreeMap<SensorId, View>,
    /// What the boxes of the batch in work say about the camera's angles.
    box_angles: Vec<BoxAngles>,
    /// `camera_only`: how many people who are near got a position in it.
    near_people: Option<UnplacedPeople>,
    /// People in that image who got no position.
    far_people: Vec<crate::lift::FarPerson>,
    camera_angles: CameraAngles,
    camera_heights: CameraHeights,
    /// The camera `health` belongs to; the monitors of the others are in `views`.
    camera: Option<SensorId>,
    counters: EngineCounters,
    log: DiagnosticLog,
    lidar_frames: Vec<LidarFrameOutput>,
    camera_frames: Vec<CameraFrameOutput>,
}

impl CameraAssistedLidarEngine {
    /// Creates an engine from configuration, calibration and optional poses.
    pub fn new(
        config: EngineConfig,
        calibration: Calibration,
        poses: Option<crate::geometry::PoseTrack>,
    ) -> EngineResult<Self> {
        config.validate()?;
        calibration.validate()?;
        let tracker = Cartesian3DTracker::new(config.tracker.clone())?;
        let initial_frame = tracker.frame_id().clone();
        if initial_frame != calibration.tracking_frame {
            return Err(EngineError::config(format!(
                "tracker frame '{}' does not match calibration tracking frame '{}'",
                initial_frame, calibration.tracking_frame
            )));
        }
        let buffer = AsyncReorderBuffer::new(config.reorder.clone())?;
        let pose_corrector = config
            .pose_correction
            .clone()
            .map(LandmarkPoseCorrector::new)
            .transpose()?;
        let health = HealthMonitor::new(config.health.clone());
        Ok(CameraAssistedLidarEngine {
            config,
            calibration,
            poses,
            tracker,
            shapes: HashMap::new(),
            class_evidence: HashMap::new(),
            last_camera_support: HashMap::new(),
            lasting_errors: HashMap::new(),
            confidence: HashMap::new(),
            shown: std::collections::HashSet::new(),
            buffer,
            pose_corrector,
            repeated_landmarks: RepeatedLandmarks::default(),
            pose_monitor: PoseMonitor::default(),
            late_poses: LatePoseCorrector::default(),
            late_pose_shift: None,
            suspects: Vec::new(),
            max_lead_ns: None,
            newest_event_ns: None,
            health,
            views: BTreeMap::new(),
            box_angles: Vec::new(),
            near_people: None,
            far_people: Vec::new(),
            camera_angles: CameraAngles::default(),
            camera_heights: CameraHeights::default(),
            camera: None,
            counters: EngineCounters::default(),
            log: DiagnosticLog::default(),
            lidar_frames: Vec::new(),
            camera_frames: Vec::new(),
        })
    }

    /// Configuration.
    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// Calibration.
    pub fn calibration(&self) -> &Calibration {
        &self.calibration
    }

    /// Tracking mode.
    pub fn mode(&self) -> TrackingMode {
        self.config.mode
    }

    /// Combined counters.
    pub fn counters(&self) -> AllCounters {
        AllCounters {
            reorder: self.buffer.counters().clone(),
            engine: self.counters.clone(),
        }
    }

    /// Diagnostic log.
    pub fn log(&self) -> &DiagnosticLog {
        &self.log
    }

    /// LiDAR frame outputs, in processing order.
    pub fn lidar_frames(&self) -> &[LidarFrameOutput] {
        &self.lidar_frames
    }

    /// Camera frame outputs, in processing order.
    pub fn camera_frames(&self) -> &[CameraFrameOutput] {
        &self.camera_frames
    }

    /// Removes and returns the LiDAR frame outputs produced so far.
    ///
    /// A long-running caller (a live node) takes the outputs after every
    /// `poll` so they do not accumulate.
    pub fn take_lidar_frames(&mut self) -> Vec<LidarFrameOutput> {
        std::mem::take(&mut self.lidar_frames)
    }

    /// Removes and returns the camera frame outputs produced so far.
    pub fn take_camera_frames(&mut self) -> Vec<CameraFrameOutput> {
        std::mem::take(&mut self.camera_frames)
    }

    /// Number of buffered batches.
    pub fn pending_len(&self) -> usize {
        self.buffer.pending_len()
    }

    /// Removes and returns the diagnostic events logged so far. A
    /// long-running caller drains them so the bounded log keeps recording.
    pub fn take_diagnostics(&mut self) -> Vec<DiagnosticEvent> {
        self.log.take_events()
    }

    /// Number of timeline resets so far
    /// ([`EngineConfig::reset_on_time_jump_ns`]).
    pub fn epoch(&self) -> u64 {
        self.health.epoch()
    }

    /// Drops every track and restarts tracking on a new timeline, after
    /// processing the batches still buffered. Track ids are never reused.
    /// Called on a backward time jump; a caller may also call it when it
    /// knows the timeline restarted (for example on a simulator reset).
    pub fn reset_timeline(&mut self, arrival_time: Timestamp) {
        for batch in self.buffer.flush() {
            self.process_isolated(batch, arrival_time);
        }
        self.tracker.reset();
        self.buffer.reset();
        self.shapes.clear();
        self.class_evidence.clear();
        self.last_camera_support.clear();
        self.lasting_errors.clear();
        self.confidence.clear();
        self.shown.clear();
        if let Some(config) = self.config.pose_correction.clone() {
            self.pose_corrector =
                Some(LandmarkPoseCorrector::new(config).expect("validated at construction"));
        }
        self.pose_monitor = PoseMonitor::default();
        self.repeated_landmarks = RepeatedLandmarks::default();
        self.late_poses = LatePoseCorrector::default();
        self.late_pose_shift = None;
        self.max_lead_ns = None;
        self.newest_event_ns = None;
        self.health.note_reset();
        self.views.clear();
        self.camera_angles = CameraAngles::default();
        self.camera_heights = CameraHeights::default();
        self.counters.timeline_resets += 1;
        self.log.push(DiagnosticEvent {
            arrival_time,
            event_time: None,
            sensor_id: None,
            code: "timeline_reset",
            level: DiagnosticLevel::Warn,
            message: "timeline restarted: all tracks dropped".to_string(),
        });
    }

    /// Ingests a batch at `arrival_time`. Does not process it.
    ///
    /// A batch whose event time jumps by more than
    /// [`EngineConfig::reset_on_time_jump_ns`], back from the last processed
    /// batch or ahead without its arrival time doing the same, is put aside
    /// (and reported as [`IngestOutcome::Queued`]). If the next batch of the
    /// same sensor agrees with it, the clock really jumped: both are
    /// ingested, after a timeline reset when the time went back. If a batch
    /// with the usual time comes first, only the stamp was wrong and what was
    /// put aside is dropped.
    pub fn ingest(&mut self, batch: EngineBatch, arrival_time: Timestamp) -> IngestOutcome {
        let Some(limit) = self.config.reset_on_time_jump_ns else {
            return self.ingest_accepted(batch, arrival_time);
        };
        let event = batch.event_time().as_nanos();
        let back = self
            .buffer
            .last_released_time()
            .is_some_and(|last| last.as_nanos().saturating_sub(event) > limit);
        let lead = event.saturating_sub(arrival_time.as_nanos());
        let ahead = self
            .newest_event_ns
            .is_some_and(|newest| event.saturating_sub(newest) > limit)
            && self
                .max_lead_ns
                .is_some_and(|usual| lead.saturating_sub(usual) > limit);
        if !back && !ahead {
            self.drop_suspects();
            return self.ingest_accepted(batch, arrival_time);
        }
        let same_sensor = |other: &EngineBatch| {
            other.is_lidar() == batch.is_lidar() && other.sensor_id() == batch.sensor_id()
        };
        let confirmed = self.suspects.iter().any(|(other, _)| {
            same_sensor(other)
                && other.sequence() != batch.sequence()
                && other.event_time().as_nanos().abs_diff(event) <= limit.unsigned_abs()
        });
        if !confirmed {
            // At most one per sensor: the newest.
            let (replaced, kept) = std::mem::take(&mut self.suspects)
                .into_iter()
                .partition(|(other, _)| same_sensor(other));
            self.suspects = replaced;
            self.drop_suspects();
            self.suspects = kept;
            self.suspects.push((batch, arrival_time));
            return IngestOutcome::Queued;
        }
        if back {
            self.reset_timeline(arrival_time);
        }
        self.max_lead_ns = None;
        for (other, arrival) in std::mem::take(&mut self.suspects) {
            self.ingest_accepted(other, arrival);
        }
        self.ingest_accepted(batch, arrival_time)
    }

    /// Drops the batches put aside by [`Self::ingest`].
    fn drop_suspects(&mut self) {
        for (batch, arrival_time) in std::mem::take(&mut self.suspects) {
            self.counters.time_outliers += 1;
            self.health.events_mut().time_outliers += 1;
            self.log.push(DiagnosticEvent {
                arrival_time,
                event_time: Some(batch.event_time()),
                sensor_id: Some(batch.sensor_id()),
                code: "time_outlier",
                level: DiagnosticLevel::Warn,
                message: "batch dropped: its time stamp jumped and the next one did not"
                    .to_string(),
            });
        }
    }

    fn ingest_accepted(&mut self, batch: EngineBatch, arrival_time: Timestamp) -> IngestOutcome {
        let event_time = batch.event_time();
        let sensor = batch.sensor_id();
        let event = event_time.as_nanos();
        let lead = event.saturating_sub(arrival_time.as_nanos());
        self.max_lead_ns = Some(self.max_lead_ns.map_or(lead, |usual| usual.max(lead)));
        self.newest_event_ns = Some(self.newest_event_ns.map_or(event, |t| t.max(event)));
        let outcome = self.buffer.ingest(batch, arrival_time);
        if outcome != IngestOutcome::Queued {
            self.health.events_mut().dropped_batches += 1;
        }
        if outcome != IngestOutcome::Queued {
            let (code, message) = match outcome {
                IngestOutcome::Late => ("late_batch", "batch older than last released event time"),
                IngestOutcome::Duplicate => ("duplicate_batch", "duplicate sensor/sequence batch"),
                IngestOutcome::Overflow => ("buffer_overflow", "reorder buffer is full"),
                IngestOutcome::Queued => ("queued", ""),
            };
            self.log.push(DiagnosticEvent {
                arrival_time,
                event_time: Some(event_time),
                sensor_id: Some(sensor),
                code,
                level: DiagnosticLevel::Warn,
                message: message.to_string(),
            });
        }
        outcome
    }

    /// Releases and processes all batches ready at `arrival_now`.
    ///
    /// Returns the number of batches processed.
    ///
    /// A batch that cannot be processed (invalid content, a numerical
    /// failure) is skipped and logged (`batch_failed`); it never stops the
    /// batches after it, and the tracker state is left as before it.
    pub fn poll(&mut self, arrival_now: Timestamp) -> EngineResult<usize> {
        let released = self.buffer.poll(arrival_now);
        let count = released.len();
        for batch in released {
            self.process_isolated(batch, arrival_now);
        }
        Ok(count)
    }

    /// Processes all remaining buffered batches in event-time order.
    pub fn flush(&mut self) -> EngineResult<usize> {
        self.drop_suspects();
        let released = self.buffer.flush();
        let count = released.len();
        for batch in released {
            self.process_isolated(batch, Timestamp::from_nanos(i64::MAX));
        }
        Ok(count)
    }

    fn move_tracks(&mut self, shift: &RigidTransform3D) -> EngineResult<()> {
        self.tracker.move_tracks(shift)?;
        for record in self.shapes.values_mut() {
            record.shape = record.shape.transformed(shift.rotation());
        }
        Ok(())
    }

    /// The turn around the sensor at `origin` that brings the recently seen
    /// tracks back onto the detections, if the ego heading is off
    /// (see the `heading` module).
    fn heading_shift(
        &self,
        batch: &LidarBatch,
        sensor_to_tracking: &RigidTransform3D,
        origin: Vector3<f64>,
    ) -> Option<RigidTransform3D> {
        const RECENT_S: f64 = 0.35;
        let detections: Vec<Vector2<f64>> = batch
            .detections
            .iter()
            .map(|d| (sensor_to_tracking.transform_position(&d.position) - origin).xy())
            .collect();
        let seconds = |from: Timestamp| {
            (batch.event_time.as_nanos().saturating_sub(from.as_nanos())) as f64 / 1.0e9
        };
        let tracks: Vec<Vector2<f64>> = self
            .tracker
            .snapshots()
            .iter()
            .filter(|s| {
                s.last_observation_timestamp
                    .is_some_and(|t| seconds(t) <= RECENT_S)
            })
            .map(|s| (s.position + s.velocity * seconds(s.state_timestamp) - origin).xy())
            .collect();
        let angle = crate::heading::heading_error(&tracks, &detections)?;
        let turn = *nalgebra::Rotation3::from_axis_angle(&Vector3::z_axis(), angle).matrix();
        RigidTransform3D::new(turn, origin - turn * origin).ok()
    }

    /// Whether the detections lie clearly closer to the recently seen tracks when
    /// these are moved by `jump`. A pose that only jitters also looks like a
    /// jump from its extrapolation, but its tracks are where the detections
    /// are; moving them would lose them.
    fn jump_fits(
        &self,
        jump: &RigidTransform3D,
        batch: &LidarBatch,
        sensor_to_tracking: &RigidTransform3D,
    ) -> bool {
        const RECENT_S: f64 = 0.5;
        const FAR_M: f64 = 1.0;
        // Moving must halve the distances; jitter rarely does.
        const MAX_RATIO: f64 = 0.5;
        let detections: Vec<Vector3<f64>> = batch
            .detections
            .iter()
            .map(|d| sensor_to_tracking.transform_position(&d.position))
            .collect();
        let miss = |p: Vector3<f64>| {
            detections
                .iter()
                .map(|d| (d - p).xy().norm())
                .fold(FAR_M, f64::min)
        };
        let seconds = |from: Timestamp| {
            (batch.event_time.as_nanos().saturating_sub(from.as_nanos())) as f64 / 1.0e9
        };
        let (mut moved, mut left) = (0.0, 0.0);
        for s in self.tracker.snapshots() {
            if s.last_observation_timestamp
                .is_some_and(|t| seconds(t) <= RECENT_S)
            {
                let p = s.position + s.velocity * seconds(s.state_timestamp);
                let (with, without) = (miss(jump.transform_position(&p)), miss(p));
                // Someone not detected now says nothing about the jump.
                if with.min(without) < FAR_M {
                    moved += with;
                    left += without;
                }
            }
        }
        // Without evidence (both 0) the poses decide.
        moved <= MAX_RATIO * left
    }

    /// Processes one batch; a failure is logged and counted, not returned.
    fn process_isolated(&mut self, batch: EngineBatch, arrival_time: Timestamp) {
        let event_time = batch.event_time();
        let sensor = batch.sensor_id();
        if let Err(error) = self.process_batch(batch, arrival_time) {
            self.counters.rejected_invalid += 1;
            self.health.events_mut().rejected_batches += 1;
            self.log.push(DiagnosticEvent {
                arrival_time,
                event_time: Some(event_time),
                sensor_id: Some(sensor),
                code: "batch_failed",
                level: DiagnosticLevel::Warn,
                message: format!("batch skipped: {error}"),
            });
        }
    }

    fn process_batch(&mut self, batch: EngineBatch, arrival_time: Timestamp) -> EngineResult<()> {
        let camera_only = self.config.mode == TrackingMode::CameraOnly;
        match batch {
            EngineBatch::Lidar(batch) if camera_only => {
                self.log.push(DiagnosticEvent {
                    arrival_time,
                    event_time: Some(batch.event_time),
                    sensor_id: Some(batch.sensor_id),
                    code: "lidar_skipped",
                    level: DiagnosticLevel::Info,
                    message: "lidar batch ignored in camera_only mode".to_string(),
                });
                Ok(())
            }
            EngineBatch::Camera(batch) if camera_only => self.process_lifted(&batch, arrival_time),
            EngineBatch::Lidar(batch) => self.process_lidar(&batch, arrival_time),
            EngineBatch::Camera(batch) => self.process_camera(&batch, arrival_time),
        }
    }

    /// Tracks the people in a camera batch by the positions its boxes tell.
    fn process_lifted(&mut self, batch: &CameraBatch, arrival_time: Timestamp) -> EngineResult<()> {
        self.counters.camera_batches += 1;
        let mut warn = |code, message| {
            self.log.push(DiagnosticEvent {
                arrival_time,
                event_time: Some(batch.event_time),
                sensor_id: Some(batch.sensor_id),
                code,
                level: DiagnosticLevel::Warn,
                message,
            })
        };
        if batch.frame_id != self.calibration.camera_frame {
            self.counters.rejected_invalid += 1;
            self.health.events_mut().rejected_batches += 1;
            warn(
                "frame_mismatch",
                format!(
                    "camera batch frame '{}' does not match calibration '{}'",
                    batch.frame_id, self.calibration.camera_frame
                ),
            );
            return Ok(());
        }
        let mut calibration = self.calibration.clone();
        if let Some(camera) = &batch.camera {
            calibration.camera_to_reference = camera.camera_to_reference.clone();
            calibration.intrinsics = camera.intrinsics.clone();
            if let Err(error) = calibration.validate() {
                self.counters.rejected_invalid += 1;
                self.health.events_mut().rejected_batches += 1;
                warn("invalid_camera", format!("camera batch skipped: {error}"));
                return Ok(());
            }
        }
        let crate::lift::Lifted {
            batch: mut lifted,
            angles,
            near,
            far,
        } = crate::lift::lift_batch(
            batch,
            &calibration,
            &self.config.class_map,
            &self.config.camera_lift,
        );
        let without = batch.detections.len() - lifted.detections.len();
        if without > 0 {
            warn(
                "no_position",
                format!("{without} camera boxes tell no position"),
            );
        }
        if let Some(pose) = &batch.reference_pose {
            // Placed here, so that the camera needs no poses in the setup.
            let to_reference = &self.calibration.lidar_to_reference;
            let place = compose(&inverse(to_reference), &compose(pose, to_reference));
            for d in &mut lifted.detections {
                d.position = place.transform_position(&d.position);
                d.covariance = rotate_covariance(place.rotation(), &d.covariance);
            }
            lifted.sensor_pose = Some(compose(pose, &calibration.camera_to_reference));
        }
        self.look_with(batch.sensor_id, calibration, batch.event_time);
        self.box_angles = angles;
        self.near_people = Some(near);
        self.far_people = far;
        self.process_lidar(&lifted, arrival_time)
    }

    /// Makes `sensor` the camera whose batch is processed next: what it does
    /// not see, another one may, and each has its own health.
    fn look_with(&mut self, sensor: SensorId, calibration: Calibration, time: Timestamp) {
        let own = self.views.get_mut(&sensor).and_then(|v| v.health.take());
        if let Some(before) = self.camera.filter(|before| *before != sensor) {
            let next = own.unwrap_or_else(|| self.health.for_another_sensor());
            let health = std::mem::replace(&mut self.health, next);
            if let Some(view) = self.views.get_mut(&before) {
                view.health = Some(health);
            }
        }
        self.camera = Some(sensor);
        self.views.insert(
            sensor,
            View {
                calibration,
                time,
                health: None,
            },
        );
    }

    /// Transforms a sensor frame into the tracking frame at `timestamp`.
    fn sensor_to_tracking(
        &self,
        extrinsics: &RigidTransform3D,
        timestamp: Timestamp,
    ) -> EngineResult<RigidTransform3D> {
        match &self.poses {
            Some(poses) => {
                let pose = poses.pose_at(timestamp)?;
                Ok(compose(&pose, extrinsics))
            }
            None => Ok(extrinsics.clone()),
        }
    }

    fn process_lidar(&mut self, batch: &LidarBatch, arrival_time: Timestamp) -> EngineResult<()> {
        if batch.frame_id != self.calibration.lidar_frame {
            self.counters.rejected_invalid += 1;
            self.health.events_mut().rejected_batches += 1;
            self.log.push(DiagnosticEvent {
                arrival_time,
                event_time: Some(batch.event_time),
                sensor_id: Some(batch.sensor_id),
                code: "frame_mismatch",
                level: DiagnosticLevel::Warn,
                message: format!(
                    "lidar batch frame '{}' does not match calibration '{}'",
                    batch.frame_id, self.calibration.lidar_frame
                ),
            });
            return Ok(());
        }

        let sensor_to_tracking =
            match self.sensor_to_tracking(&self.calibration.lidar_to_reference, batch.event_time) {
                Ok(transform) => transform,
                Err(error) => {
                    self.counters.transform_unavailable += 1;
                    self.health.events_mut().transform_unavailable += 1;
                    self.log.push(DiagnosticEvent {
                        arrival_time,
                        event_time: Some(batch.event_time),
                        sensor_id: Some(batch.sensor_id),
                        code: "transform_unavailable",
                        level: DiagnosticLevel::Warn,
                        message: format!("lidar transform skipped: {error}"),
                    });
                    return Ok(());
                }
            };

        // One invalid detection must not cost the whole scan. If all of them
        // are, the tracker rejects the batch below.
        let valid = |d: &LidarDetection| {
            d.position.iter().all(|v| v.is_finite())
                && d.velocity.is_none_or(|v| v.iter().all(|x| x.is_finite()))
                && validate_covariance(&d.covariance, "detection covariance").is_ok()
        };
        let valid_count = batch.detections.iter().filter(|d| valid(d)).count();
        let rejected = batch.detections.len() - valid_count;
        let without_invalid;
        let batch = if rejected > 0 && valid_count > 0 {
            self.counters.rejected_detections += rejected as u64;
            self.health.events_mut().rejected_detections += rejected as u64;
            self.log.push(DiagnosticEvent {
                arrival_time,
                event_time: Some(batch.event_time),
                sensor_id: Some(batch.sensor_id),
                code: "detections_rejected",
                level: DiagnosticLevel::Warn,
                message: format!("{rejected} invalid detections left out"),
            });
            let mut copy = batch.clone();
            copy.detections.retain(|d| valid(d));
            without_invalid = copy;
            &without_invalid
        } else {
            batch
        };

        // Detections placed by the caller come with the pose they were placed
        // with; otherwise the pose is the engine's own.
        let raw_pose = match &batch.sensor_pose {
            Some(pose) => Some(pose.clone()),
            None => self.poses.is_some().then(|| sensor_to_tracking.clone()),
        };
        let mut placed_with = raw_pose.clone();
        // Of several cameras each is elsewhere: jumps are looked for in the
        // robot's own poses.
        let camera_place = self
            .camera
            .and_then(|sensor| self.views.get(&sensor))
            .map(|view| view.calibration.camera_to_reference.clone());
        let to_robot = |pose: RigidTransform3D| match (&camera_place, &batch.sensor_pose) {
            (Some(place), Some(_)) => compose(&pose, &inverse(place)),
            _ => pose,
        };
        let (sensor_to_tracking, pose_correction) = match &mut self.pose_corrector {
            Some(corrector) => {
                let hangs = self
                    .repeated_landmarks
                    .hang(&batch.landmarks, &sensor_to_tracking);
                let landmarks: Vec<Vector3<f64>> = batch
                    .landmarks
                    .iter()
                    .filter(|_| !hangs)
                    .map(|p| sensor_to_tracking.rotation() * p + sensor_to_tracking.translation())
                    .collect();
                let (correction, _) = corrector.correct(batch.event_time, &landmarks);
                let correction = correction.to_rigid3d();
                placed_with = placed_with.map(|pose| compose(&correction, &pose));
                (
                    compose(&correction, &sensor_to_tracking),
                    Some(crate::setup::transform_to_vec16(&correction)),
                )
            }
            None => (sensor_to_tracking, None),
        };
        if self.config.follow_pose_delay {
            let limits = self.config.health.pose_limits();
            self.late_pose_shift = raw_pose.clone().map(to_robot).and_then(|pose| {
                self.late_poses
                    .update(limits, batch.event_time.as_nanos(), &pose)
            });
        }
        let (sensor_to_tracking, pose_correction) = match &self.late_pose_shift {
            Some(shift) => {
                placed_with = placed_with.map(|pose| compose(shift, &pose));
                (
                    compose(shift, &sensor_to_tracking),
                    Some(shift_output(shift)),
                )
            }
            None => (sensor_to_tracking, pose_correction),
        };
        let lidar_pose = placed_with
            .clone()
            .unwrap_or_else(|| sensor_to_tracking.clone());
        let known_pose = placed_with.is_some();
        let mut pose_jump_shift = None;
        // Jumps are looked for in the poses as received: how a delay is
        // corrected changes from scan to scan.
        let watched = match self.config.follow_pose_delay {
            true => raw_pose.clone(),
            false => placed_with,
        };
        let watched = watched.map(to_robot);
        if let Some(pose) = watched.filter(|_| self.config.follow_pose_jumps) {
            let limits = self.config.health.pose_limits();
            let change = self
                .pose_monitor
                .update(limits, batch.event_time.as_nanos(), &pose);
            let jump = change
                .jump
                .filter(|jump| change.steady && self.jump_fits(jump, batch, &sensor_to_tracking));
            if let Some(jump) = jump {
                self.move_tracks(&jump)?;
                if let Some(corrector) = &mut self.pose_corrector {
                    corrector.follow_jump(&jump, batch.event_time);
                }
                self.counters.pose_jumps += 1;
                self.log.push(DiagnosticEvent {
                    arrival_time,
                    event_time: Some(batch.event_time),
                    sensor_id: Some(batch.sensor_id),
                    code: "pose_jump",
                    level: DiagnosticLevel::Warn,
                    message: format!(
                        "ego pose jumped; tracks moved by [{:.2}, {:.2}, {:.2}] m",
                        jump.translation().x,
                        jump.translation().y,
                        jump.translation().z
                    ),
                });
                pose_jump_shift = Some(shift_output(&jump));
            }
        }
        let mut heading_shift = None;
        if pose_jump_shift.is_none() && known_pose && self.config.follow_heading_errors {
            let origin = *lidar_pose.translation();
            if let Some(shift) = self.heading_shift(batch, &sensor_to_tracking, origin) {
                self.move_tracks(&shift)?;
                self.counters.heading_shifts += 1;
                heading_shift = Some(shift_output(&shift));
            }
        }
        let rotation = *sensor_to_tracking.rotation();
        let translation = *sensor_to_tracking.translation();
        let mut observations = Vec::with_capacity(batch.detections.len());
        for detection in &batch.detections {
            let position = rotation * detection.position + translation;
            let covariance = sensor_to_tracking
                .transform_covariance(&detection.covariance)
                .map_err(EngineError::Core)?;
            observations.push(Position3DObservation {
                position,
                covariance,
                class_label: detection.class_label,
                appearance: detection.appearance.clone(),
                score: Some(detection.score),
                velocity: detection.velocity.map(|v| {
                    let v = rotation * Vector3::new(v.x, v.y, 0.0);
                    Vector2::new(v.x, v.y)
                }),
            });
        }

        let core_batch = ObservationBatch3D {
            sensor_id: batch.sensor_id,
            sequence: batch.sequence,
            timestamp: batch.event_time,
            frame_id: self.calibration.tracking_frame.clone(),
            observations,
        };

        // A camera sees only what is in front of it: whom it cannot see it
        // does not miss.
        let robot_to_tracking = match (self.config.mode, &batch.sensor_pose) {
            (TrackingMode::CameraOnly, None) => {
                let to_reference = inverse(&self.calibration.lidar_to_reference);
                Some(compose(&lidar_pose, &to_reference))
            }
            (TrackingMode::CameraOnly, Some(_)) => Some(to_robot(lidar_pose.clone())),
            _ => None,
        };
        // Those that still send images: (whose, where, how).
        let looking: Vec<Looking> = robot_to_tracking
            .iter()
            .flat_map(|robot| {
                self.views.iter().filter_map(|(sensor, view)| {
                    let silent_ns = batch.event_time.as_nanos() - view.time.as_nanos();
                    (silent_ns <= CAMERA_SILENT_NS).then(|| {
                        let camera = compose(robot, &view.calibration.camera_to_reference);
                        Looking {
                            sensor: *sensor,
                            from_tracking: inverse(&camera),
                            camera,
                            calibration: view.calibration.clone(),
                        }
                    })
                })
            })
            .collect();
        let this_camera = looking.iter().find(|c| Some(c.sensor) == self.camera);
        // Who is about to be taken over by the next camera is not missed.
        let margin_m = if looking.len() > 1 { 0.5 } else { BORDER_M };
        let out_of_view = |position: &Vector3<f64>| {
            this_camera.is_some_and(|camera| !camera.covers(position, margin_m))
        };

        let mut established_before: Vec<TrackId> = Vec::new();
        let mut in_view_before: Vec<TrackId> = Vec::new();
        let mut recent_before: Vec<TrackId> = Vec::new();
        for s in self.tracker.snapshots() {
            if s.lifecycle == TrackLifecycleState::Tentative {
                continue;
            }
            established_before.push(s.track_id);
            let gap_s = (batch.event_time.as_nanos() - s.state_timestamp.as_nanos()) as f64 * 1e-9;
            if out_of_view(&(s.position + s.velocity * gap_s)) {
                continue;
            }
            in_view_before.push(s.track_id);
            if s.last_observation_timestamp.is_some_and(|last| {
                batch.event_time.as_nanos() - last.as_nanos() <= RECENT_TRACK_NS
            }) {
                recent_before.push(s.track_id);
            }
        }
        let (snapshots, report) = match self.tracker.process_batch_reported(&core_batch) {
            Ok(value) => value,
            Err(error) => {
                // The tracker rolled back; the batch is skipped.
                self.counters.rejected_invalid += 1;
                self.health.events_mut().rejected_batches += 1;
                self.log.push(DiagnosticEvent {
                    arrival_time,
                    event_time: Some(batch.event_time),
                    sensor_id: Some(batch.sensor_id),
                    code: "core_rejected",
                    level: DiagnosticLevel::Warn,
                    message: format!("tracker rejected lidar batch: {error}"),
                });
                return Ok(());
            }
        };
        for &track_id in &report.failed_track_ids {
            self.log.push(DiagnosticEvent {
                arrival_time,
                event_time: Some(batch.event_time),
                sensor_id: Some(batch.sensor_id),
                code: "track_failure",
                level: DiagnosticLevel::Warn,
                message: format!("track {track_id} removed after a filter failure"),
            });
        }
        let reacquired = report
            .associations
            .iter()
            .filter(|a| a.outcome == ObservationOutcome::Reacquired)
            .count() as u64;
        {
            let events = self.health.events_mut();
            events.failed_tracks += report.failed_track_ids.len() as u64;
            events.speed_clamped_tracks += report.speed_clamped_track_ids.len() as u64;
            events.reacquired_tracks += reacquired;
        }
        self.counters.failed_tracks += report.failed_track_ids.len() as u64;
        self.counters.speed_clamped_tracks += report.speed_clamped_track_ids.len() as u64;
        self.counters.reacquired_tracks += reacquired;
        let updates_one_of = |a: &ObservationAssociation, tracks: &[TrackId]| {
            matches!(
                a.outcome,
                ObservationOutcome::Updated | ObservationOutcome::Reacquired
            ) && a.track_id.is_some_and(|id| tracks.contains(&id))
        };
        let count_updates = |tracks: &[TrackId]| {
            report
                .associations
                .iter()
                .filter(|a| updates_one_of(a, tracks))
                .count()
        };
        let min_score = self.config.tracker.common.new_track_score_threshold;
        let strong: Vec<&ObservationAssociation> = report
            .associations
            .iter()
            .filter(|a| {
                min_score.is_none_or(|min| batch.detections[a.observation_index].score >= min)
            })
            .collect();
        let associations = self.class_associations(&core_batch, &snapshots, &report, &strong);
        let box_angles = std::mem::take(&mut self.box_angles);
        let near_people = self.near_people.take();
        let far_people = std::mem::take(&mut self.far_people);
        let mut camera_height = None;
        let mut camera_time_offset = Vec::new();
        let camera_angles = match self.camera {
            // One for each detection, unless invalid ones were left out.
            Some(sensor) if box_angles.len() == core_batch.observations.len() => {
                let lift = &self.config.camera_lift;
                let people: Vec<SeenPerson> = report
                    .associations
                    .iter()
                    .filter_map(|a| {
                        let track_id = a.track_id?;
                        let track = snapshots.iter().find(|s| s.track_id == track_id)?;
                        Some(SeenPerson {
                            track_id: track_id.value(),
                            position: core_batch.observations[a.observation_index].position,
                            velocity: track.velocity,
                            angles: box_angles[a.observation_index],
                        })
                    })
                    .collect();
                let height_std = lift.person_height_std / lift.person_height;
                let far = robot_to_tracking.iter().flat_map(|robot| {
                    let in_tracking = |p: &crate::lift::FarPerson| {
                        ((robot.rotation() * p.direction).xy(), p.slopes)
                    };
                    far_people.iter().map(in_tracking)
                });
                camera_height = near_people.and_then(|near| {
                    self.camera_heights.update(
                        sensor,
                        batch.event_time.as_nanos(),
                        near.camera_height_m,
                        people
                            .iter()
                            .filter_map(|p| Some((p.track_id, p.angles.slopes?))),
                        far,
                        (lift.person_height, height_std),
                    )
                });
                let angles = self.camera_angles.update(
                    sensor,
                    batch.event_time.as_nanos(),
                    &lidar_pose,
                    &people,
                    height_std,
                );
                camera_time_offset = self
                    .camera_angles
                    .time_offsets(sensor, batch.event_time.as_nanos());
                angles
            }
            _ => FoundAngles::default(),
        };
        let health = self.health.frame(ScanFacts {
            camera_pitch: camera_angles.pitch,
            camera_yaw: camera_angles.yaw,
            camera_yaw_pending: camera_angles.pending,
            camera_height,
            camera_time_offset,
            near_people,
            associations,
            event_ns: batch.event_time.as_nanos(),
            latency_ns: (arrival_time.as_nanos() != i64::MAX).then(|| {
                arrival_time
                    .as_nanos()
                    .saturating_sub(batch.event_time.as_nanos())
            }),
            detections: batch.detections.len(),
            established_tracks: in_view_before.len(),
            updated_established_tracks: count_updates(&in_view_before),
            recent_tracks: recent_before.len(),
            updated_recent_tracks: count_updates(&recent_before),
            strong_detections: strong.len(),
            unmatched_strong_detections: strong
                .iter()
                .filter(|a| !updates_one_of(a, &established_before))
                .count(),
            detection_bearings: core_batch
                .observations
                .iter()
                .map(|o| bearing_deg(&lidar_pose, &o.position))
                .collect(),
            sightings: snapshots
                .iter()
                .filter(|s| in_view_before.contains(&s.track_id))
                .filter_map(|s| {
                    let last = s.last_observation_timestamp?;
                    Some(Sighting {
                        track_id: s.track_id.value(),
                        bearing_deg: bearing_deg(&lidar_pose, &s.position),
                        age_ns: batch.event_time.as_nanos() - last.as_nanos(),
                    })
                })
                .collect(),
            positions: batch.detections.iter().map(|d| d.position).collect(),
            pose: raw_pose,
            tracked: {
                let to_sensor = lidar_pose.rotation().transpose();
                let tracked = report.associations.iter();
                tracked
                    .filter_map(|a| {
                        let observation = &core_batch.observations[a.observation_index];
                        Some((
                            a.track_id?.value(),
                            observation.class_label.map(ClassLabel::value),
                            to_sensor * (observation.position - lidar_pose.translation()),
                        ))
                    })
                    .collect()
            },
            taken: {
                let taken = report.associations.iter();
                taken
                    .filter_map(|a| {
                        let observation = &core_batch.observations[a.observation_index];
                        Some(TakenDetection {
                            track_id: a.track_id?.value(),
                            class_label: observation.class_label.map(ClassLabel::value),
                            position: observation.position,
                            covariance: observation.covariance,
                        })
                    })
                    .collect()
            },
            heading_shift_deg: heading_shift
                .as_ref()
                .map(|shift: &Vec<f64>| shift[4].atan2(shift[0]).to_degrees()),
            scan_nis: report.mean_nis,
            noise_scale: report
                .noise_scale
                .map(|(_, after)| [after.horizontal, after.vertical]),
            corrected_delay_ms: self.late_poses.applied_ms(),
        });
        if self.config.follow_pose_delay {
            let estimate = match (health.pose_delay_ms, health.pose_delay_std_ms) {
                (Some(delay_ms), Some(std_ms)) => Some(PoseDelay { delay_ms, std_ms }),
                _ => None,
            };
            self.late_poses
                .learn(estimate, self.config.health.max_pose_delay_ms);
            if self.health.take_delay_refuted() {
                self.late_poses.stop();
            }
        }

        let monitor = &self.health;
        let views = &self.views;
        let hidden = |track: &Track3DSnapshot| {
            if looking.is_empty() {
                return known_pose && monitor.is_blind(bearing_deg(&lidar_pose, &track.position));
            }
            // Where the images of two cameras meet, one of them saw the track
            // just now.
            let just_seen =
                |last: Timestamp| batch.event_time.as_nanos() - last.as_nanos() <= CAMERA_ROUND_NS;
            if looking.len() > 1 && track.last_observation_timestamp.is_some_and(just_seen) {
                return false;
            }
            // Hidden from all cameras.
            !looking.iter().any(|camera| {
                let own = views.get(&camera.sensor).and_then(|v| v.health.as_ref());
                let bearing = bearing_deg(&camera.camera, &track.position);
                camera.covers(&track.position, BORDER_M)
                    && !own.unwrap_or(monitor).is_blind(bearing)
            })
        };
        self.tracker.set_hidden(hidden);
        let outage = self.tracker.outage_ns(batch.event_time) > 0;
        let hold_ns = self.config.tracker.outage_hold_ns;
        let out_of_sight: HashSet<TrackId> = snapshots
            .iter()
            .filter(|s| s.lifecycle != TrackLifecycleState::Tentative && s.is_prediction_only())
            .filter(|s| {
                s.last_observation_timestamp
                    .is_some_and(|last| batch.event_time.as_nanos() - last.as_nanos() <= hold_ns)
            })
            .filter(|s| outage || hidden(s))
            .map(|s| s.track_id)
            .collect();

        // Attach shape metadata and confidence to updated/spawned tracks.
        for association in &report.associations {
            let Some(track_id) = association.track_id else {
                continue;
            };
            match association.outcome {
                ObservationOutcome::Updated
                | ObservationOutcome::Spawned
                | ObservationOutcome::Reacquired => {
                    let detection = &batch.detections[association.observation_index];
                    let log_odds = log_odds(detection.score);
                    let alpha = self.config.confidence_alpha;
                    self.confidence
                        .entry(track_id)
                        .and_modify(|c| *c += alpha * (log_odds - *c))
                        .or_insert(log_odds);
                    if self.config.mode == TrackingMode::CameraOnly {
                        let observation = &core_batch.observations[association.observation_index];
                        let c = observation.covariance.transpose();
                        let error = std::array::from_fn(|k| c.as_slice()[k]);
                        self.lasting_errors.insert(track_id, error);
                        self.last_camera_support.insert(track_id, batch.event_time);
                    }
                    if let Some(shape) = &detection.shape {
                        self.shapes.insert(
                            track_id,
                            ShapeRecord {
                                shape: shape.transformed(&rotation),
                                captured_at: batch.event_time,
                            },
                        );
                    }
                }
                ObservationOutcome::Unmatched => {}
            }
        }

        self.prune_track_state(&snapshots);
        self.counters.lidar_batches += 1;

        let associations = report
            .associations
            .iter()
            .map(|association| LidarAssociationOutput {
                observation_index: association.observation_index,
                track_id: association.track_id.map(TrackId::value),
                outcome: match association.outcome {
                    ObservationOutcome::Updated => "updated",
                    ObservationOutcome::Spawned => "spawned",
                    ObservationOutcome::Unmatched => "unmatched",
                    ObservationOutcome::Reacquired => "reacquired",
                }
                .to_string(),
                cost: association.cost,
            })
            .collect();

        let mut tracks = self.track_outputs(&snapshots);
        for track in &mut tracks {
            track.out_of_sight = out_of_sight.contains(&TrackId::new(track.track_id));
        }
        if let Some(min_iou) = self.config.duplicate_iou {
            let shapes = &self.shapes;
            crate::duplicates::mark_duplicates(
                &mut tracks,
                |id| shapes.get(&TrackId::new(id)).map(|record| &record.shape),
                min_iou,
                &mut self.shown,
            );
        }
        self.lidar_frames.push(LidarFrameOutput {
            mode: self.config.mode,
            timestamp_ns: batch.event_time.as_nanos(),
            tracks,
            observations: core_batch
                .observations
                .iter()
                .map(|observation| observation.position.iter().copied().collect())
                .collect(),
            associations,
            unmatched_track_ids: report
                .unmatched_track_ids
                .iter()
                .map(|id| id.value())
                .collect(),
            pose_correction,
            pose_jump_shift,
            heading_shift,
            smoothed: false,
            health: Some(health),
        });
        Ok(())
    }

    fn process_camera(&mut self, batch: &CameraBatch, arrival_time: Timestamp) -> EngineResult<()> {
        self.counters.camera_batches += 1;
        if self.config.mode == TrackingMode::LidarOnly {
            self.log.push(DiagnosticEvent {
                arrival_time,
                event_time: Some(batch.event_time),
                sensor_id: Some(batch.sensor_id),
                code: "camera_skipped",
                level: DiagnosticLevel::Info,
                message: "camera batch ignored in lidar_only mode".to_string(),
            });
            return Ok(());
        }
        if batch.frame_id != self.calibration.camera_frame {
            self.counters.rejected_invalid += 1;
            self.log.push(DiagnosticEvent {
                arrival_time,
                event_time: Some(batch.event_time),
                sensor_id: Some(batch.sensor_id),
                code: "frame_mismatch",
                level: DiagnosticLevel::Warn,
                message: format!(
                    "camera batch frame '{}' does not match calibration '{}'",
                    batch.frame_id, self.calibration.camera_frame
                ),
            });
            return Ok(());
        }

        let camera_to_tracking = match self
            .sensor_to_tracking(&self.calibration.camera_to_reference, batch.event_time)
        {
            Ok(transform) => transform,
            Err(error) => {
                self.counters.transform_unavailable += 1;
                self.health.events_mut().transform_unavailable += 1;
                self.log.push(DiagnosticEvent {
                    arrival_time,
                    event_time: Some(batch.event_time),
                    sensor_id: Some(batch.sensor_id),
                    code: "transform_unavailable",
                    level: DiagnosticLevel::Warn,
                    message: format!("camera transform skipped: {error}"),
                });
                return Ok(());
            }
        };
        // Tracks live in the corrected frame; the camera uses the correction
        // of the latest LiDAR scan.
        let camera_to_tracking = match &self.pose_corrector {
            Some(corrector) => compose(&corrector.correction().to_rigid3d(), &camera_to_tracking),
            None => match &self.late_pose_shift {
                Some(shift) => compose(shift, &camera_to_tracking),
                None => camera_to_tracking,
            },
        };
        let tracking_to_camera = inverse(&camera_to_tracking);

        // Predict tracks to the camera time for projection.
        self.tracker.predict_to(batch.event_time)?;
        let snapshots = self.tracker.snapshots();

        let mut candidates: Vec<(TrackId, ProjectedBox)> = Vec::new();
        let mut rejections: Vec<ProjectionRejectionOutput> = Vec::new();
        for snapshot in &snapshots {
            let track_id = snapshot.track_id;
            let Some(record) = self.shapes.get(&track_id) else {
                rejections.push(ProjectionRejectionOutput {
                    track_id: track_id.value(),
                    reason: "no_shape".to_string(),
                });
                continue;
            };
            let shape_age = batch
                .event_time
                .checked_duration_since(record.captured_at)
                .unwrap_or(i64::MAX);
            if shape_age > self.config.max_shape_age_ns {
                rejections.push(ProjectionRejectionOutput {
                    track_id: track_id.value(),
                    reason: "stale_shape".to_string(),
                });
                continue;
            }
            let last_spatial = snapshot.last_observation_timestamp.map(|t| t.as_nanos());
            let track_age = last_spatial
                .map(|t| batch.event_time.as_nanos().saturating_sub(t))
                .unwrap_or(i64::MAX);
            if track_age > self.config.max_track_age_for_projection_ns {
                rejections.push(ProjectionRejectionOutput {
                    track_id: track_id.value(),
                    reason: "stale_track".to_string(),
                });
                continue;
            }

            let corners_tracking = record.shape.corners_at(&snapshot.position);
            let mut corners_camera = [Vector3::zeros(); 8];
            for (i, corner) in corners_tracking.iter().enumerate() {
                corners_camera[i] = tracking_to_camera.transform_position(corner);
            }
            match crate::geometry::project_box_corners(
                &self.calibration.intrinsics,
                self.calibration.near_plane,
                &corners_camera,
            ) {
                Ok(projected) => candidates.push((track_id, projected)),
                Err(rejection) => rejections.push(ProjectionRejectionOutput {
                    track_id: track_id.value(),
                    reason: rejection.as_str().to_string(),
                }),
            }
        }

        let (matches, _unmatched_tracks) = associate_camera(
            &batch.detections,
            &candidates,
            &self.config.camera_association,
        )?;

        let mut match_outputs = Vec::with_capacity(matches.len());
        for m in &matches {
            if m.accepted {
                self.counters.camera_matches += 1;
                if let Some(track_id) = m.track_id {
                    self.last_camera_support.insert(track_id, batch.event_time);
                    let mapped = self
                        .config
                        .class_map
                        .camera_class(batch.detections[m.detection_index].class_label);
                    if let (Some(label), Some(score)) =
                        (mapped, Some(batch.detections[m.detection_index].score))
                    {
                        let evidence = self
                            .class_evidence
                            .entry(track_id)
                            .or_insert_with(|| ClassEvidence::new(batch.event_time));
                        evidence.add(
                            label,
                            score,
                            batch.event_time,
                            self.config.class_evidence.half_life_ns,
                        );
                    }
                }
            } else {
                self.counters.camera_unmatched += 1;
                if m.reason == CameraMatchReason::GatedIoU {
                    self.counters.association_rejected += 1;
                }
            }
            match_outputs.push(convert_match(m, batch.detections[m.detection_index].bbox));
        }

        if self.config.mode == TrackingMode::CameraAssisted {
            self.apply_class_priors(batch.event_time);
        }

        self.prune_track_state(&snapshots);
        self.camera_frames.push(CameraFrameOutput {
            mode: self.config.mode,
            timestamp_ns: batch.event_time.as_nanos(),
            matches: match_outputs,
            projection_rejections: rejections,
        });
        Ok(())
    }

    fn apply_class_priors(&mut self, now: Timestamp) {
        let track_ids: Vec<TrackId> = self
            .tracker
            .snapshots()
            .iter()
            .map(|s| s.track_id)
            .collect();
        for track_id in track_ids {
            let prior: Option<ClassPrior> = self
                .class_evidence
                .get(&track_id)
                .and_then(|evidence| evidence.best(now, &self.config.class_evidence));
            match prior {
                Some(prior) => {
                    self.tracker
                        .set_class_prior(track_id, prior.label, prior.confidence);
                }
                None => {
                    self.tracker.clear_class_prior(track_id);
                }
            }
        }
    }

    /// What the association did with the detections of each class: how many
    /// it gave to a track, and which strong ones it refused although a track
    /// of their class right next to them got nothing.
    fn class_associations(
        &self,
        batch: &ObservationBatch3D,
        snapshots: &[Track3DSnapshot],
        report: &BatchReport3D,
        strong: &[&ObservationAssociation],
    ) -> BTreeMap<Option<u32>, ClassAssociations> {
        let mut classes: BTreeMap<Option<u32>, ClassAssociations> = BTreeMap::new();
        let mut free: Vec<&Track3DSnapshot> = Vec::new();
        for snapshot in snapshots {
            let recent = snapshot.last_observation_timestamp.is_some_and(|last| {
                snapshot.state_timestamp.as_nanos() - last.as_nanos() <= RECENT_TRACK_NS
            });
            if snapshot.updated_in_last_batch {
                // New tracks are updated by the detection they start with.
                let taken = report.associations.iter().any(|a| {
                    a.track_id == Some(snapshot.track_id)
                        && a.outcome == ObservationOutcome::Updated
                });
                let class = snapshot.class_label.map(ClassLabel::value);
                classes.entry(class).or_default().taken += usize::from(taken);
            } else if recent && snapshot.lifecycle == TrackLifecycleState::Confirmed {
                free.push(snapshot);
            }
        }
        if free.is_empty() {
            return classes;
        }
        let gate = self.config.tracker.gate_squared_mahalanobis;
        let refused = strong.iter().filter(|a| {
            matches!(
                a.outcome,
                ObservationOutcome::Spawned | ObservationOutcome::Unmatched
            )
        });
        for association in refused {
            let observation = &batch.observations[association.observation_index];
            let offset = |s: &Track3DSnapshot| observation.position - s.position;
            let nearest = free
                .iter()
                .enumerate()
                .filter(|(_, s)| s.class_label == observation.class_label)
                .map(|(i, s)| (i, offset(s).xy().norm()))
                .min_by(|a, b| a.1.total_cmp(&b.1));
            let Some((i, distance)) = nearest else {
                continue;
            };
            let limit = self
                .config
                .tracker
                .motion_of(observation.class_label)
                .max_association_distance_m
                .unwrap_or(DEFAULT_REFUSAL_DISTANCE_M);
            if distance > limit {
                continue;
            }
            let track = free[i];
            let predicted: Matrix3<f64> = track.covariance.fixed_view::<3, 3>(0, 0).into();
            let refused_by_gate = (predicted + observation.covariance)
                .cholesky()
                .is_some_and(|c| offset(track).dot(&c.solve(&offset(track))) > gate);
            if refused_by_gate {
                free.swap_remove(i);
                classes
                    .entry(observation.class_label.map(ClassLabel::value))
                    .or_default()
                    .refused
                    .push(needed_std_m(&offset(track), &predicted, gate));
            }
        }
        classes
    }

    fn prune_track_state(&mut self, snapshots: &[Track3DSnapshot]) {
        let live: std::collections::HashSet<TrackId> =
            snapshots.iter().map(|snapshot| snapshot.track_id).collect();
        self.shapes.retain(|id, _| live.contains(id));
        self.class_evidence.retain(|id, _| live.contains(id));
        self.last_camera_support.retain(|id, _| live.contains(id));
        self.lasting_errors.retain(|id, _| live.contains(id));
        self.confidence.retain(|id, _| live.contains(id));
    }

    fn track_outputs(&self, snapshots: &[Track3DSnapshot]) -> Vec<TrackOutput> {
        snapshots
            .iter()
            .map(|snapshot| {
                let last_spatial = snapshot.last_observation_timestamp.map(|t| t.as_nanos());
                let state_ns = snapshot.state_timestamp.as_nanos();
                let age = last_spatial
                    .map(|t| state_ns.saturating_sub(t))
                    .unwrap_or(0);
                TrackOutput {
                    track_id: snapshot.track_id.value(),
                    lifecycle: snapshot.lifecycle.as_str().to_string(),
                    state_timestamp_ns: state_ns,
                    last_spatial_update_ns: last_spatial,
                    last_camera_support_ns: self
                        .last_camera_support
                        .get(&snapshot.track_id)
                        .map(|timestamp| timestamp.as_nanos()),
                    age_since_spatial_update_ns: age,
                    prediction_only: snapshot.is_prediction_only(),
                    position: snapshot.position.iter().copied().collect(),
                    velocity: snapshot.velocity.iter().copied().collect(),
                    covariance: row_major_6(&snapshot.covariance),
                    class_label: snapshot.class_label.map(ClassLabel::value),
                    class_prior: snapshot
                        .class_prior
                        .map(|prior| vec![prior.label.value() as f64, prior.confidence]),
                    contributing_sensors: snapshot
                        .contributing_sensors
                        .iter()
                        .map(|sensor| sensor.value())
                        .collect(),
                    observation_times_count: snapshot.observation_times_count,
                    confidence: self
                        .confidence
                        .get(&snapshot.track_id)
                        .map(|log_odds| 1.0 / (1.0 + (-log_odds).exp())),
                    nis_average: snapshot.nis_average,
                    id_change_probability: Some(snapshot.id_change_probability),
                    uncertainty: None,
                    duplicate_of: None,
                    lasting_error: self.lasting_errors.get(&snapshot.track_id).copied(),
                    out_of_sight: false,
                }
            })
            .map(|mut track| {
                track.refresh_uncertainty();
                track
            })
            .collect()
    }
}

/// Log-odds of a detection score, clamped away from 0 and 1.
fn log_odds(score: f64) -> f64 {
    let p = score.clamp(1e-6, 1.0 - 1e-6);
    (p / (1.0 - p)).ln()
}

fn convert_match(m: &CameraDetectionMatch, detection_bbox: BBox2D) -> CameraMatchOutput {
    CameraMatchOutput {
        detection_index: m.detection_index,
        detection_id: m.detection_id,
        detection_bbox: vec![
            detection_bbox.x_min,
            detection_bbox.y_min,
            detection_bbox.x_max,
            detection_bbox.y_max,
        ],
        track_id: m.track_id.map(TrackId::value),
        projected_bbox: m
            .projected_bbox
            .map(|bbox| vec![bbox.x_min, bbox.y_min, bbox.x_max, bbox.y_max]),
        cost: m.cost,
        best_iou: m.best_iou,
        accepted: m.accepted,
        reason: m.reason.as_str().to_string(),
    }
}

fn row_major_6(m: &nalgebra::SMatrix<f64, 6, 6>) -> Vec<f64> {
    (0..6)
        .flat_map(|r| (0..6).map(move |c| m[(r, c)]))
        .collect()
}

/// Helper for adapters: transform a covariance with a rotation.
pub fn rotate_covariance(rotation: &Matrix3<f64>, covariance: &Matrix3<f64>) -> Matrix3<f64> {
    let result = rotation * covariance * rotation.transpose();
    0.5 * (result + result.transpose())
}

/// Convenience: build a tracking frame id from a string.
pub fn frame(name: &str) -> FrameId {
    FrameId::new(name)
}

/// Convenience: lifecycle states considered alive for reporting.
pub fn is_alive(state: TrackLifecycleState) -> bool {
    !matches!(state, TrackLifecycleState::Deleted)
}

/// Re-export for adapters that need the core report type.
pub type CoreBatchReport = BatchReport3D;

/// A `BTreeMap` of class ids used by adapters.
pub type ClassIdMap = BTreeMap<u32, u32>;

/// Direction of a point from a sensor, in the horizontal plane of the tracking
/// frame: degrees from the sensor's x axis, counterclockwise.
fn bearing_deg(sensor_to_tracking: &RigidTransform3D, point: &Vector3<f64>) -> f64 {
    let offset = point - sensor_to_tracking.translation();
    let x_axis = sensor_to_tracking.rotation().column(0);
    (offset.y.atan2(offset.x) - x_axis[1].atan2(x_axis[0])).to_degrees()
}
