//! `robot-perception` is the camera-assisted LiDAR tracking SDK.
//!
//! It sits on top of `robot-perception-core` and turns sensor-native detections,
//! calibration and timestamps into 3D tracks plus association diagnostics,
//! without the user having to assemble the pipeline themselves.
//!
//! Pipeline:
//!
//! ```text
//! sensor detections
//!     -> bounded arrival-order reorder buffer (event time preserved)
//!     -> per-observation coordinate normalization (calibration + ego pose)
//!     -> ego-pose correction from static landmarks (optional)
//!     -> LiDAR position tracking (robot-perception-core Cartesian3DTracker)
//!     -> fixed-lag smoothing of the tracks (optional)
//!     -> geometric camera association
//!     -> camera class evidence as a soft prior (optional)
//!     -> unified track output + diagnostics
//!     -> comparison / evaluation / HTML report
//! ```
//!
//! The camera model is a rectified pinhole. Distortion is not modelled.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod camera;
mod camera_angle;
mod camera_height;
mod camera_place;
mod camera_time;
pub mod diagnostics;
mod duplicates;
pub mod engine;
pub mod error;
pub mod eval;
pub mod fgo;
pub mod fixture;
mod gaps;
pub mod geometry;
mod heading;
pub mod health;
pub mod inject;
pub mod input;
pub mod io;
pub mod kitti;
pub mod landmarks;
mod late_pose;
pub mod lift;
pub mod noise_calibration;
mod pose_delay;
pub mod pose_jump;
mod refusals;
pub mod reorder;
pub mod replay;
pub mod setup;
pub mod smoother;
mod spread;

pub use camera::{
    associate_camera, CameraAssociationConfig, CameraDetectionMatch, ClassEvidence,
    ClassEvidenceConfig,
};
pub use camera_angle::{CameraAngle, CameraComparison};
pub use camera_height::CameraHeight;
pub use camera_place::UnplacedPeople;
pub use camera_time::CameraTimeOffset;
pub use diagnostics::{
    AllCounters, DiagnosticEvent, DiagnosticLevel, DiagnosticLog, EngineCounters,
};
pub use engine::{
    CameraAssistedLidarEngine, CameraFrameOutput, EngineConfig, LidarFrameOutput, PositionEllipse,
    TrackOutput, TrackUncertainty, TrackingMode,
};
pub use error::{EngineError, EngineResult};
pub use eval::{
    evaluate_mode, CameraAssociationTruth, EvalConfig, GroundTruthFrame, GroundTruthObject,
    ModeMetrics,
};
pub use fgo::{FgoConfig, FgoCounters, FixedLagRefiner};
pub use gaps::DetectionGaps;
pub use geometry::{
    compose, inverse, orthonormalize_rotation, Box3DShape, BoxDimensions, Calibration,
    CameraIntrinsics, PoseTrack, ProjectedBox, ProjectionRejection,
};
pub use health::{FrameHealth, HealthConfig, HealthEvents, HealthStatus};
pub use input::{
    CameraBatch, CameraDetection, CameraModel, ClassMap, EngineBatch, LidarBatch, LidarDetection,
};
pub use landmarks::{LandmarkConfig, LandmarkPoseCorrector, Rigid2D};
pub use lift::CameraLiftConfig;
pub use noise_calibration::{
    coverage_scale, detection_errors, track_consistency, ConsistencyReport, DetectionErrorReport,
    NoiseCalibration,
};
pub use pose_jump::ContinuousMap;
pub use refusals::UnderstatedPositionStd;
pub use reorder::{AsyncReorderBuffer, IngestOutcome, ReorderConfig, ReorderCounters};
pub use setup::EngineSetup;
pub use smoother::FixedLagSmoother;
pub use spread::OverstatedPositionStd;
