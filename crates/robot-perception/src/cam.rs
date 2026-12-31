//! Camera + LiDAR commands: fixture, prepare, replay, evaluate, report, demo.

use std::collections::HashSet;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use robot_perception_core::{ClassLabel, ClassMotion};
use robot_perception_engine::engine::{EngineConfig, TrackingMode};
use robot_perception_engine::eval::{
    evaluate_mode, CameraAssociationTruth, ComparisonReport, EvalConfig, GroundTruthFrame,
};
use robot_perception_engine::geometry::Calibration;
use robot_perception_engine::inject::{self, InjectionConfig, SensorKind};
use robot_perception_engine::io::{
    read_inputs, read_truth, write_jsonl, write_outputs, DiagnosticRecord, EngineInputRecord,
    EngineOutputRecord, StandaloneHealth,
};
use robot_perception_engine::kitti::{prepare_sequence, KittiSequencePaths};
use robot_perception_engine::setup::EngineSetup;
use robot_perception_engine::{
    fixture, replay, AllCounters, CameraAssistedLidarEngine, ContinuousMap, FgoConfig,
    FixedLagRefiner, FixedLagSmoother, HealthStatus,
};

use crate::jsonl::CliResult;
use crate::report;

/// Options for a replay.
pub struct ReplayOptions {
    /// Tracking mode.
    pub mode: TrackingMode,
    /// Injection configuration.
    pub injection: InjectionConfig,
    /// Optional overrides of the 3D tracker defaults.
    pub tracker: TrackerOverrides,
}

impl Default for ReplayOptions {
    fn default() -> Self {
        ReplayOptions {
            mode: TrackingMode::CameraAssociated,
            injection: InjectionConfig::default(),
            tracker: TrackerOverrides::default(),
        }
    }
}

/// Optional overrides of [`robot_perception_core::Cartesian3DTrackerConfig`] fields.
#[derive(Debug, Clone, Default)]
pub struct TrackerOverrides {
    /// Initial velocity variance (m^2/s^2).
    pub initial_velocity_variance: Option<f64>,
    /// Acceleration spectral density (m^2/s^3).
    pub accel_spectral_density: Option<f64>,
    /// Acceleration spectral density (m^2/s^3) of single classes.
    pub class_accel_spectral_density: Vec<(u32, f64)>,
    /// Initial velocity variance (m^2/s^2) of single classes.
    pub class_initial_velocity_variance: Vec<(u32, f64)>,
    /// Horizontal-distance association gate (m) of single classes.
    pub class_max_association_distance_m: Vec<(u32, f64)>,
    /// Squared-Mahalanobis association gate.
    pub gate_squared_mahalanobis: Option<f64>,
    /// Horizontal-distance association gate (m); 0 disables.
    pub max_association_distance_m: Option<f64>,
    /// Matching-cascade window in nanoseconds; `Some(0)` disables the cascade.
    pub recent_track_window_ns: Option<i64>,
    /// Cost of tracks that were not seen for a while (0 disables it).
    pub coasting_penalty: Option<f64>,
    /// Appearance cost weight (0 disables appearance).
    pub appearance_weight: Option<f64>,
    /// Hard gate on the appearance cosine distance.
    pub appearance_max_distance: Option<f64>,
    /// Minimum distance (m) from a confirmed track for a new track; 0 disables.
    pub min_birth_distance_m: Option<f64>,
    /// Sightings after which a suppressed birth starts a track anyway.
    pub birth_persistence: Option<u32>,
    /// Fixed-lag re-association window in LiDAR scans; 0 disables.
    pub fgo_lag: usize,
    /// Refiner birth cost.
    pub fgo_birth_cost: Option<f64>,
    /// Refiner miss cost.
    pub fgo_miss_cost: Option<f64>,
    /// Refiner clutter cost.
    pub fgo_clutter_cost: Option<f64>,
    /// Refiner detection position sigma (m).
    pub fgo_sigma: Option<f64>,
    /// Refiner comparison radius (m).
    pub fgo_radius: Option<f64>,
    /// Refiner coasting report time (ms).
    pub fgo_coast_ms: Option<i64>,
    /// Observations before confirmation.
    pub confirm_min_observations: Option<u32>,
    /// Confirmed-to-lost time (ms).
    pub confirmed_to_lost_ms: Option<i64>,
    /// Lost-to-delete time (ms).
    pub lost_to_delete_ms: Option<i64>,
    /// Outage time (ms) that does not count toward it.
    pub outage_hold_ms: Option<i64>,
    /// Report only tracks observed within this long (ms).
    pub report_coast_ms: Option<i64>,
    /// Weight of the newest detection in a track's confidence.
    pub confidence_alpha: Option<f64>,
    /// Report only tracks with at least this confidence.
    pub report_min_confidence: Option<f64>,
    /// Standard deviation (m/s) of the detections' measured velocities.
    pub velocity_std: Option<f64>,
    /// Minimum detection score to start a track.
    pub new_track_score_threshold: Option<f64>,
    /// Correct each scan's ego pose with its static landmarks.
    pub pose_correction: bool,
    /// Fixed-lag smoothing window in LiDAR scans; 0 disables.
    pub smooth_lag: usize,
    /// With `smooth_lag` in `stream`: also write the real-time frames.
    pub smooth_realtime: bool,
    /// Re-acquire coasting tracks.
    pub reacquire: bool,
    /// Re-acquisition radius growth (m/s).
    pub reacquire_growth_mps: Option<f64>,
    /// Largest re-acquisition radius (m).
    pub reacquire_max_distance_m: Option<f64>,
    /// Upper bound on a track's horizontal speed (m/s).
    pub max_speed_mps: Option<f64>,
    /// Speed bound (m/s) of single classes; 0 for none.
    pub class_max_speed_mps: Vec<(u32, f64)>,
    /// Overlap from which tracks of different classes are one object; 0 disables.
    pub duplicate_iou: Option<f64>,
    /// Height of the ground in the reference frame (m), `camera_only` mode.
    pub ground_z: Option<f64>,
    /// Mean height of the people (m), `camera_only` mode.
    pub person_height: Option<f64>,
    /// Standard deviation of the camera's pitch (rad), `camera_only` mode.
    pub camera_pitch_std: Option<f64>,
    /// Backward time jump (ms) that restarts tracking; 0 never restarts.
    pub reset_on_time_jump_ms: Option<i64>,
    /// Do not move the tracks with a jump of the ego pose.
    pub no_follow_pose_jumps: bool,
    /// Do not turn the tracks with a small error of the ego heading.
    pub no_follow_heading_errors: bool,
    /// Correct ego poses that are late or early.
    pub follow_pose_delay: bool,
    /// Health: degraded above this scan gap (ms).
    pub health_max_scan_gap_ms: Option<i64>,
    /// Health: degraded above this arrival delay (ms).
    pub health_max_latency_ms: Option<i64>,
    /// Health: `tracks_missed` below this hit rate; 0 disables.
    pub health_min_hit_rate: Option<f64>,
    /// Health: `blind_sector` when this many tracks are lost in a direction
    /// without detections; 0 disables.
    pub health_blind_sector_tracks: Option<usize>,
    /// Health: `blind_sector` lasts at most this long (ms) without a detection
    /// there; 0: until there is one.
    pub health_blind_sector_hold_ms: Option<i64>,
    pub health_blind_sector_start_deg: Option<f64>,
    /// Health: `heading_error` from this many within a minute; 0 disables.
    pub health_heading_errors: Option<usize>,
    /// Health: `pose_delay` above this many ms; 0 disables.
    pub health_max_pose_delay_ms: Option<f64>,
    /// Health: `position_std_too_small` above this share; 1 disables.
    pub health_max_refused_share: Option<f64>,
    /// Health: `position_std_too_large` above this ratio; 0 disables.
    pub health_max_position_std_ratio: Option<f64>,
    /// `HealthConfig::max_camera_angle_rad`.
    pub health_max_camera_angle_rad: Option<f64>,
    /// `HealthConfig::max_camera_height_error_m`.
    pub health_max_camera_height_error_m: Option<f64>,
    /// `HealthConfig::max_camera_time_offset_s`.
    pub health_max_camera_time_offset_s: Option<f64>,
    /// Health: `unmatched_detections` above this share; 1 disables.
    pub health_max_unmatched_share: Option<f64>,
    /// Health: filter inconsistent above this NIS average.
    pub health_max_nis: Option<f64>,
    /// Adapt the detection covariances online.
    pub adaptive_noise: bool,
    /// Adaptive-noise step size.
    pub adaptive_noise_gain: Option<f64>,
    /// Adaptive-noise smallest scale.
    pub adaptive_noise_min_scale: Option<f64>,
    /// Offline noise calibration (`robot-perception calibrate`): scale on the
    /// detection covariances and on the reported position covariance.
    pub noise_calibration: Option<robot_perception_engine::NoiseCalibration>,
}

impl TrackerOverrides {
    /// Drops reported tracks not observed within `report_coast_ms` or below
    /// `report_min_confidence`, and scales the reported position
    /// covariances by the calibration. Runs once on every frame that is written,
    /// after smoothing and refinement.
    fn filter_reported(&self, frames: &mut [robot_perception_engine::LidarFrameOutput]) {
        for track in frames.iter_mut().flat_map(|frame| frame.tracks.iter_mut()) {
            track.add_lasting_error();
        }
        if let Some(calibration) = &self.noise_calibration {
            for track in frames.iter_mut().flat_map(|frame| frame.tracks.iter_mut()) {
                calibration.apply_to_reported(track);
            }
        }
        if let Some(ms) = self.report_coast_ms {
            for frame in frames.iter_mut() {
                frame
                    .tracks
                    .retain(|t| t.age_since_spatial_update_ns <= ms * 1_000_000);
            }
        }
        if let Some(min) = self.report_min_confidence {
            for frame in frames.iter_mut() {
                frame
                    .tracks
                    .retain(|t| t.confidence.is_none_or(|c| c >= min));
            }
        }
        // A duplicate stands for itself once the other track is not reported.
        for frame in frames.iter_mut() {
            let reported: HashSet<u64> = frame.tracks.iter().map(|t| t.track_id).collect();
            for track in &mut frame.tracks {
                track.duplicate_of = track.duplicate_of.filter(|id| reported.contains(id));
            }
        }
    }

    /// The smoother, when `smooth_lag` > 0, with the tracker's motion model.
    fn smoother(&self, config: &EngineConfig) -> CliResult<Option<FixedLagSmoother>> {
        if self.smooth_lag == 0 {
            return Ok(None);
        }
        if self.fgo_lag > 0 {
            return Err("--smooth-lag and --fgo-lag cannot be combined (the refiner re-estimates the states)".into());
        }
        Ok(Some(
            FixedLagSmoother::new(self.smooth_lag, config.tracker.accel_spectral_density)
                .with_class_motion(config.tracker.class_motion.clone()),
        ))
    }

    /// The refiner, when `fgo_lag` > 0.
    fn refiner(&self) -> Option<FixedLagRefiner> {
        if self.fgo_lag == 0 {
            return None;
        }
        let d = FgoConfig::default();
        Some(FixedLagRefiner::new(FgoConfig {
            lag_frames: self.fgo_lag,
            birth_cost: self.fgo_birth_cost.unwrap_or(d.birth_cost),
            miss_cost: self.fgo_miss_cost.unwrap_or(d.miss_cost),
            clutter_cost: self.fgo_clutter_cost.unwrap_or(d.clutter_cost),
            position_sigma_m: self.fgo_sigma.unwrap_or(d.position_sigma_m),
            radius_m: self.fgo_radius.unwrap_or(d.radius_m),
            coast_ns: self.fgo_coast_ms.map_or(d.coast_ns, |ms| ms * 1_000_000),
            ..d
        }))
    }
}

/// Parses a mode string.
pub fn parse_mode(value: &str) -> CliResult<TrackingMode> {
    match value {
        "lidar_only" | "lidar-only" | "a" => Ok(TrackingMode::LidarOnly),
        "camera_associated" | "camera-associated" | "b" => Ok(TrackingMode::CameraAssociated),
        "camera_assisted" | "camera-assisted" | "c" => Ok(TrackingMode::CameraAssisted),
        "camera_only" | "camera-only" => Ok(TrackingMode::CameraOnly),
        other => Err(format!(
            "unknown mode '{other}' (expected lidar_only, camera_associated, camera_assisted or camera_only)"
        )
        .into()),
    }
}

fn load_setup(path: &Path) -> CliResult<(Calibration, Option<robot_perception_engine::PoseTrack>)> {
    let text = std::fs::read_to_string(path)?;
    let setup: EngineSetup = serde_json::from_str(&text)?;
    let calibration = setup.to_calibration()?;
    let poses = setup.to_poses()?;
    Ok((calibration, poses))
}

/// Writes the synthetic camera+LiDAR fixture.
pub fn run_fixture(out_dir: &Path, seed: u64) -> CliResult<()> {
    let paths = fixture::write(out_dir, seed)?;
    println!(
        "wrote synthetic camera+LiDAR fixture (seed {seed}):\n  setup  : {}\n  inputs : {}\n  truth  : {}",
        paths.setup.display(),
        paths.inputs.display(),
        paths.truth.display()
    );
    println!("NOTE: this is synthetic data, not real sensor data.");
    Ok(())
}

/// Converts a KITTI sequence directory into engine inputs and truth.
#[allow(clippy::too_many_arguments)]
pub fn run_prepare(
    calib: &Path,
    times: &Path,
    poses: Option<&Path>,
    lidar_detections: &Path,
    camera_detections: &Path,
    lidar_labels: Option<&Path>,
    camera_labels: Option<&Path>,
    image_width: u32,
    image_height: u32,
    near_plane: f64,
    default_covariance: f64,
    pose_max_gap_ns: i64,
    out_setup: &Path,
    out_inputs: &Path,
    out_truth: &Path,
) -> CliResult<()> {
    let _ = camera_labels;
    let paths = KittiSequencePaths {
        calib: calib.to_path_buf(),
        times: times.to_path_buf(),
        poses: poses.map(Path::to_path_buf),
        lidar_detections: lidar_detections.to_path_buf(),
        camera_detections: camera_detections.to_path_buf(),
        lidar_labels: lidar_labels.map(Path::to_path_buf),
        camera_labels: None,
        lidar_sensor_id: 1,
        camera_sensor_id: 2,
    };
    let prepared = prepare_sequence(
        &paths,
        image_width,
        image_height,
        near_plane,
        default_covariance,
        pose_max_gap_ns,
    )?;
    let setup = EngineSetup::from_calibration(
        &prepared.calibration,
        prepared.poses.as_ref(),
        pose_max_gap_ns,
    )?;
    std::fs::write(out_setup, serde_json::to_string_pretty(&setup)?)?;
    write_jsonl(out_inputs, &prepared.inputs)?;
    write_jsonl(out_truth, &prepared.truth)?;
    println!(
        "prepared {} input records and {} truth records",
        prepared.inputs.len(),
        prepared.truth.len()
    );
    println!("  setup  : {}", out_setup.display());
    println!("  inputs : {}", out_inputs.display());
    println!("  truth  : {}", out_truth.display());
    Ok(())
}

/// The data produced by a replay.
pub struct ReplayResult {
    /// LiDAR frame outputs.
    pub lidar_frames: Vec<robot_perception_engine::LidarFrameOutput>,
    /// Camera frame outputs.
    pub camera_frames: Vec<robot_perception_engine::CameraFrameOutput>,
    /// Counters.
    pub counters: AllCounters,
    /// Diagnostic events.
    pub diagnostics: Vec<robot_perception_engine::DiagnosticEvent>,
}

/// Builds the engine configuration for a mode, the calibration's tracking
/// frame and the tracker overrides.
fn engine_config(
    mode: TrackingMode,
    calibration: &Calibration,
    overrides: TrackerOverrides,
) -> EngineConfig {
    let mut config = EngineConfig {
        mode,
        ..EngineConfig::default()
    };
    config.tracker.frame_id = calibration.tracking_frame.clone();
    if let Some(value) = overrides.initial_velocity_variance {
        config.tracker.initial_velocity_variance = value;
    }
    if let Some(value) = overrides.accel_spectral_density {
        config.tracker.accel_spectral_density = value;
    }
    if let Some(value) = overrides.duplicate_iou {
        config.duplicate_iou = (value != 0.0).then_some(value);
    }
    if let Some(value) = overrides.ground_z {
        config.camera_lift.ground_z = value;
    }
    if let Some(value) = overrides.person_height {
        config.camera_lift.person_height = value;
    }
    if let Some(value) = overrides.camera_pitch_std {
        config.camera_lift.pitch_std = value;
    }
    let motions = &mut config.tracker.class_motion;
    let mut set = |values: &[(u32, f64)], apply: fn(&mut ClassMotion, f64)| {
        for &(class, value) in values {
            apply(motions.entry(ClassLabel::new(class)).or_default(), value);
        }
    };
    set(&overrides.class_accel_spectral_density, |m, v| {
        m.accel_spectral_density = Some(v)
    });
    set(&overrides.class_initial_velocity_variance, |m, v| {
        m.initial_velocity_variance = Some(v)
    });
    set(&overrides.class_max_association_distance_m, |m, v| {
        m.max_association_distance_m = Some(v)
    });
    set(&overrides.class_max_speed_mps, |m, v| {
        m.max_speed_mps = Some(if v == 0.0 { f64::INFINITY } else { v })
    });
    if let Some(value) = overrides.gate_squared_mahalanobis {
        config.tracker.gate_squared_mahalanobis = value;
    }
    if let Some(value) = overrides.max_association_distance_m {
        config.tracker.max_association_distance_m = (value > 0.0).then_some(value);
    }
    if let Some(value) = overrides.recent_track_window_ns {
        config.tracker.recent_track_window_ns = (value > 0).then_some(value);
    }
    if let Some(value) = overrides.coasting_penalty {
        config.tracker.coasting_penalty = value;
    }
    if let Some(value) = overrides.appearance_weight {
        config.tracker.appearance_weight = value;
    }
    if let Some(value) = overrides.appearance_max_distance {
        config.tracker.appearance_max_distance = Some(value);
    }
    if let Some(value) = overrides.min_birth_distance_m {
        config.tracker.min_birth_distance_m = (value > 0.0).then_some(value);
    }
    if let Some(value) = overrides.birth_persistence {
        config.tracker.birth_persistence = Some(value);
    }
    if let Some(value) = overrides.confirm_min_observations {
        config.tracker.common.confirm_min_observation_times = value;
    }
    if let Some(value) = overrides.confirmed_to_lost_ms {
        config.tracker.common.confirmed_to_lost_ns = value * 1_000_000;
    }
    if let Some(value) = overrides.new_track_score_threshold {
        config.tracker.common.new_track_score_threshold = Some(value);
    }
    if overrides.pose_correction {
        config.pose_correction = Some(robot_perception_engine::LandmarkConfig::default());
    }
    if let Some(value) = overrides.confidence_alpha {
        config.confidence_alpha = value;
    }
    if let Some(value) = overrides.velocity_std {
        config.tracker.velocity_measurement_std = Some(value);
    }
    if let Some(value) = overrides.lost_to_delete_ms {
        config.tracker.common.lost_to_delete_ns = value * 1_000_000;
    }
    if let Some(value) = overrides.outage_hold_ms {
        config.tracker.outage_hold_ns = value * 1_000_000;
    }
    if overrides.reacquire {
        let mut reacquisition = robot_perception_core::ReacquisitionConfig::default();
        if let Some(value) = overrides.reacquire_growth_mps {
            reacquisition.growth_mps = value;
        }
        if let Some(value) = overrides.reacquire_max_distance_m {
            reacquisition.max_distance_m = value;
        }
        config.tracker.reacquisition = Some(reacquisition);
    }
    if let Some(value) = overrides.max_speed_mps {
        config.tracker.max_speed_mps = (value > 0.0).then_some(value);
    }
    if let Some(value) = overrides.reset_on_time_jump_ms {
        config.reset_on_time_jump_ns = (value > 0).then(|| value * 1_000_000);
    }
    if overrides.no_follow_pose_jumps {
        config.follow_pose_jumps = false;
    }
    if overrides.no_follow_heading_errors {
        config.follow_heading_errors = false;
    }
    config.follow_pose_delay |= overrides.follow_pose_delay;
    if let Some(value) = overrides.health_max_scan_gap_ms {
        config.health.max_scan_gap_ns = value * 1_000_000;
        config.health.failed_scan_gap_ns = config
            .health
            .failed_scan_gap_ns
            .max(config.health.max_scan_gap_ns);
    }
    if let Some(value) = overrides.health_max_latency_ms {
        config.health.max_latency_ns = value * 1_000_000;
    }
    if let Some(value) = overrides.health_min_hit_rate {
        config.health.min_hit_rate = value;
    }
    if let Some(value) = overrides.health_blind_sector_tracks {
        config.health.blind_sector_min_tracks = value;
    }
    if let Some(value) = overrides.health_blind_sector_hold_ms {
        config.health.blind_sector_hold_ns = value * 1_000_000;
    }
    config.health.blind_sector_start_deg = overrides.health_blind_sector_start_deg;
    if let Some(value) = overrides.health_heading_errors {
        config.health.heading_errors_per_minute = value;
    }
    if let Some(value) = overrides.health_max_pose_delay_ms {
        config.health.max_pose_delay_ms = value;
    }
    if let Some(value) = overrides.health_max_refused_share {
        config.health.max_refused_share = value;
    }
    if let Some(value) = overrides.health_max_position_std_ratio {
        config.health.max_position_std_ratio = value;
    }
    if let Some(value) = overrides.health_max_camera_angle_rad {
        config.health.max_camera_angle_rad = value;
    }
    if let Some(value) = overrides.health_max_camera_height_error_m {
        config.health.max_camera_height_error_m = value;
    }
    if let Some(value) = overrides.health_max_camera_time_offset_s {
        config.health.max_camera_time_offset_s = value;
    }
    if let Some(value) = overrides.health_max_unmatched_share {
        config.health.max_unmatched_share = value;
    }
    if let Some(value) = overrides.health_max_nis {
        config.health.max_nis_average = value;
    }
    if overrides.adaptive_noise {
        let mut adaptive = robot_perception_core::AdaptiveNoiseConfig::default();
        if let Some(value) = overrides.adaptive_noise_gain {
            adaptive.gain = value;
        }
        if let Some(value) = overrides.adaptive_noise_min_scale {
            adaptive.min_scale = value;
        }
        config.tracker.adaptive_noise = Some(adaptive);
    }
    if let Some(calibration) = &overrides.noise_calibration {
        let [horizontal, vertical] = calibration.detection_noise_scale;
        config.tracker.measurement_noise_scale = robot_perception_core::NoiseScale {
            horizontal,
            vertical,
        };
    }
    config
}

/// Runs a replay and returns the results.
pub fn replay_setup(
    setup_path: &Path,
    inputs_path: &Path,
    options: &ReplayOptions,
) -> CliResult<ReplayResult> {
    let (calibration, poses) = load_setup(setup_path)?;
    let inputs = read_inputs(inputs_path)?;
    let injected = inject::apply(&inputs, &options.injection);
    let config = engine_config(options.mode, &calibration, options.tracker.clone());
    let mut post = PostProcess::new(
        options.tracker.smoother(&config)?,
        TrackerOverrides {
            smooth_realtime: false,
            ..options.tracker.clone()
        },
    );
    let engine = replay::run(calibration, poses, config, &injected)?;
    let mut lidar_frames = post.run(engine.lidar_frames().to_vec());
    options.tracker.filter_reported(&mut lidar_frames);
    Ok(ReplayResult {
        lidar_frames,
        camera_frames: engine.camera_frames().to_vec(),
        counters: engine.counters(),
        diagnostics: engine.log().events().to_vec(),
    })
}

/// Runs a replay, writing outputs and a diagnostics JSON file.
pub fn run_replay(
    setup: &Path,
    inputs: &Path,
    mode: &str,
    output: &Path,
    diagnostics: &Path,
    injection: InjectionConfig,
    tracker: TrackerOverrides,
) -> CliResult<()> {
    let options = ReplayOptions {
        mode: parse_mode(mode)?,
        injection,
        tracker,
    };
    let result = replay_setup(setup, inputs, &options)?;
    write_outputs(output, &result.lidar_frames, &result.camera_frames)?;
    write_diagnostics(diagnostics, &result)?;
    println!(
        "replayed mode={} : {} lidar frames, {} camera frames -> {}",
        options.mode.as_str(),
        result.lidar_frames.len(),
        result.camera_frames.len(),
        output.display()
    );
    Ok(())
}

/// Runs the engine live: input records (one JSON object per line) are read
/// from `input`, and every output frame is written to `output` as soon as it
/// is produced, one JSON object per line. Malformed lines are reported on
/// stderr and skipped. At end of input the reorder buffer is flushed.
///
/// `reorder_window_ns` is how long (in event time) a batch waits for
/// out-of-order neighbours before it is processed; it is the output latency.
/// A single in-order LiDAR stream needs none.
pub fn run_stream<R: BufRead + Send + 'static>(
    setup: &Path,
    mode: &str,
    options: StreamOptions,
    tracker: TrackerOverrides,
    input: R,
    mut output: impl Write,
) -> CliResult<()> {
    let (calibration, poses) = load_setup(setup)?;
    let mut config = engine_config(parse_mode(mode)?, &calibration, tracker.clone());
    config.reorder.window_ns = options.reorder_window_ns;
    let mut post = PostProcess::new(tracker.smoother(&config)?, tracker);
    let mut engine = CameraAssistedLidarEngine::new(config, calibration, poses)?;

    // Lines are read on their own thread so a silent input can be noticed.
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        // As bytes: a line that is not UTF-8 is skipped like any other bad one.
        for line in input.split(b'\n') {
            if sender.send(line).is_err() {
                break;
            }
        }
    });
    let mut number = 0usize;
    let mut last_input = std::time::Instant::now();
    let mut last_event_ns: Option<i64> = None;
    loop {
        let line = match options.input_timeout {
            Some(timeout) => match receiver.recv_timeout(timeout) {
                Ok(line) => line,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    let since = last_input.elapsed();
                    eprintln!("stream: no input for {:.1} s", since.as_secs_f64());
                    let record = EngineOutputRecord::Health(StandaloneHealth {
                        status: HealthStatus::Failed,
                        faults: vec!["input_timeout".to_string()],
                        since_last_input_ns: since.as_nanos().min(i64::MAX as u128) as i64,
                        last_event_ns,
                        epoch: engine.epoch(),
                    });
                    serde_json::to_writer(&mut output, &record)?;
                    output.write_all(b"\n")?;
                    output.flush()?;
                    continue;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            },
            None => match receiver.recv() {
                Ok(line) => line,
                Err(_) => break,
            },
        };
        let line = line?;
        number += 1;
        last_input = std::time::Instant::now();
        if line.trim_ascii().is_empty() {
            continue;
        }
        let parsed = serde_json::from_slice::<EngineInputRecord>(&line)
            .map_err(|error| error.to_string())
            .and_then(|record| record.into_batch().map_err(|error| error.to_string()));
        let (batch, arrival) = match parsed {
            Ok(value) => value,
            Err(error) => {
                eprintln!("stream: line {number}: skipped: {error}");
                continue;
            }
        };
        engine.ingest(batch, arrival);
        if let Err(error) = engine.poll(arrival) {
            eprintln!("stream: line {number}: {error}");
        }
        if let Some(frame) = engine.lidar_frames().last() {
            last_event_ns = Some(frame.timestamp_ns);
        }
        write_stream_frames(
            &mut engine,
            &mut post,
            options.emit_diagnostics,
            false,
            &mut output,
        )?;
    }
    engine.flush()?;
    write_stream_frames(
        &mut engine,
        &mut post,
        options.emit_diagnostics,
        true,
        &mut output,
    )?;
    Ok(())
}

/// Options of [`run_stream`] beyond the tracker's.
#[derive(Debug, Clone, Copy, Default)]
pub struct StreamOptions {
    /// Reorder window (event time, ns).
    pub reorder_window_ns: i64,
    /// Write an `input_timeout` health record when no line arrives this long.
    pub input_timeout: Option<std::time::Duration>,
    /// Write diagnostic events as `diagnostic` records.
    pub emit_diagnostics: bool,
}

/// The optional fixed-lag stages after the engine.
struct PostProcess {
    smoother: Option<FixedLagSmoother>,
    refiner: Option<FixedLagRefiner>,
    /// Timeline epoch of the frames in the stages.
    epoch: u64,
    /// The stages combine scans, so they need a map without pose jumps.
    map: ContinuousMap,
    report: TrackerOverrides,
}

impl PostProcess {
    fn new(smoother: Option<FixedLagSmoother>, report: TrackerOverrides) -> Self {
        PostProcess {
            smoother,
            refiner: report.refiner(),
            epoch: 0,
            map: ContinuousMap::default(),
            report,
        }
    }

    /// Runs a complete recording through the stages.
    fn run(
        &mut self,
        frames: Vec<robot_perception_engine::LidarFrameOutput>,
    ) -> Vec<robot_perception_engine::LidarFrameOutput> {
        let mut out: Vec<_> = frames.into_iter().flat_map(|f| self.push(f)).collect();
        out.extend(self.drain(false));
        out
    }

    /// Runs one frame through the stages. A frame of a new timeline epoch
    /// first drains the stages, so frames of two timelines are never
    /// smoothed or re-associated together.
    fn push(
        &mut self,
        frame: robot_perception_engine::LidarFrameOutput,
    ) -> Vec<robot_perception_engine::LidarFrameOutput> {
        let mut out = Vec::new();
        if frame.epoch() != self.epoch {
            out.extend(self.drain(true));
            self.epoch = frame.epoch();
            self.map = ContinuousMap::default();
        }
        if self.smoother.is_none() && self.refiner.is_none() {
            out.push(frame);
            return out;
        }
        let mut frame = frame;
        self.map.enter(&mut frame);
        let mut frames = vec![frame];
        if let Some(smoother) = &mut self.smoother {
            let realtime = if self.report.smooth_realtime {
                frames.clone()
            } else {
                Vec::new()
            };
            let smoothed = frames
                .into_iter()
                .flat_map(|f| smoother.push(f))
                .collect::<Vec<_>>();
            frames = realtime.into_iter().chain(smoothed).collect();
        }
        if let Some(refiner) = &mut self.refiner {
            frames = frames.into_iter().flat_map(|f| refiner.push(f)).collect();
        }
        frames.iter_mut().for_each(|f| self.map.leave(f));
        out.extend(frames);
        out
    }

    /// Emits what the stages still hold; with `restart`, the refiner also
    /// forgets its tracks.
    fn drain(&mut self, restart: bool) -> Vec<robot_perception_engine::LidarFrameOutput> {
        let mut frames = match &mut self.smoother {
            Some(smoother) => smoother.finish(),
            None => Vec::new(),
        };
        if let Some(refiner) = &mut self.refiner {
            frames = frames.into_iter().flat_map(|f| refiner.push(f)).collect();
            frames.extend(if restart {
                refiner.restart()
            } else {
                refiner.finish()
            });
        }
        frames.iter_mut().for_each(|f| self.map.leave(f));
        frames
    }
}

/// Reads a calibration JSON written by `calibrate`.
pub fn read_noise_calibration(path: &Path) -> CliResult<robot_perception_engine::NoiseCalibration> {
    let text =
        std::fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let calibration: robot_perception_engine::NoiseCalibration = serde_json::from_str(&text)
        .map_err(|error| {
            format!(
                "{}: {error} (written by an older version? run `calibrate` again)",
                path.display()
            )
        })?;
    calibration
        .validate()
        .map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(calibration)
}

/// Calibrates the detection noise against labels (`calibrate`): replays the
/// LiDAR detections with the given settings, splits the detection errors
/// into independent and persistent parts, writes the calibration to `out`
/// and prints the reported covariance's consistency before and after.
pub fn run_calibrate(
    setup: &Path,
    inputs: &Path,
    truth: &Path,
    out: &Path,
    match_distance_m: f64,
    persistence_lag: usize,
    tracker: TrackerOverrides,
) -> CliResult<()> {
    let base = TrackerOverrides {
        noise_calibration: None,
        ..tracker.clone()
    };
    let run = |tracker: TrackerOverrides| {
        replay_setup(
            setup,
            inputs,
            &ReplayOptions {
                mode: TrackingMode::LidarOnly,
                injection: InjectionConfig::default(),
                tracker,
            },
        )
    };
    let before = run(base.clone())?;
    let reorder = &before.counters.reorder;
    let rejected = before.counters.engine.rejected_invalid
        + reorder.duplicate
        + reorder.late
        + reorder.overflow;
    if rejected > 0 {
        eprintln!(
            "warning: input batches rejected and left out of the calibration: {rejected} \
             (sequence numbers and times must increase through the file; `replay --diagnostics` \
             gives the reasons)"
        );
    }
    let batches: Vec<_> = read_inputs(inputs)?
        .into_iter()
        .map(|(batch, _)| batch)
        .collect();
    let (truth, _) = read_truth(truth)?;
    // R from the independent part, if it is wider than declared; then the
    // scale that makes the reported covariance cover 95 % of the labels. Returns the
    // error report, the calibration and the calibrated frames.
    let fit = |truth: &[GroundTruthFrame]| -> CliResult<_> {
        let report = robot_perception_engine::detection_errors(
            &before.lidar_frames,
            &batches,
            truth,
            match_distance_m,
            persistence_lag,
        )
        .ok_or("too few detections matched to the same label --persistence-lag scans apart (need 20 pairs)")?;
        let scaled = TrackerOverrides {
            noise_calibration: Some(report.calibration),
            ..base.clone()
        };
        let mut frames = run(scaled)?.lidar_frames;
        let scale = robot_perception_engine::coverage_scale(&frames, truth, match_distance_m, 0.95)
            .ok_or("no confirmed track matched a label")?;
        let calibration = robot_perception_engine::NoiseCalibration {
            position_covariance_scale: scale,
            ..report.calibration
        };
        for track in frames.iter_mut().flat_map(|frame| frame.tracks.iter_mut()) {
            calibration.apply_to_reported(track);
        }
        Ok((report, calibration, frames))
    };
    let (report, calibration, after) = fit(&truth)?;
    // Held-out check: fit on the first half of the labelled scans, score on
    // the second.
    let mut times: Vec<i64> = truth.iter().map(|t| t.timestamp_ns).collect();
    times.sort_unstable();
    let split = times.get(times.len() / 2).copied().unwrap_or(i64::MAX);
    let (first, second): (Vec<_>, Vec<_>) =
        truth.iter().cloned().partition(|t| t.timestamp_ns < split);
    let held_out = fit(&first).ok().map(|(_, _, frames)| frames);
    let file = serde_json::json!({
        "detection_noise_scale": calibration.detection_noise_scale,
        "position_covariance_scale": calibration.position_covariance_scale,
        "declared_std": [
            report.horizontal.declared_variance.sqrt(),
            report.vertical.declared_variance.sqrt(),
        ],
        "detection_errors": report,
    });
    std::fs::write(out, serde_json::to_string_pretty(&file)? + "\n")?;

    println!(
        "detections matched to labels: {} ({} pairs {} scans apart)",
        report.matched_detections, report.lag_pairs, report.persistence_lag
    );
    println!("               declared std  error std  independent  persistent   bias  correlation at lag 1 2 5 10 20");
    for (name, axis) in [
        ("horizontal", &report.horizontal),
        ("vertical", &report.vertical),
    ] {
        let correlation: Vec<String> = axis.correlation.iter().map(|c| format!("{c:.2}")).collect();
        println!(
            "  {name:<12} {:>10.3}  {:>9.3}  {:>11.3}  {:>10.3}  {:>5.3}  {}",
            axis.declared_variance.sqrt(),
            axis.total_variance.sqrt(),
            axis.independent_variance.sqrt(),
            axis.persistent_variance.sqrt(),
            axis.bias_m,
            correlation.join(" "),
        );
    }
    println!(
        "calibration -> {}: detection_noise_scale [{:.3}, {:.3}], position_covariance_scale [{:.3}, {:.3}]",
        out.display(),
        calibration.detection_noise_scale[0],
        calibration.detection_noise_scale[1],
        calibration.position_covariance_scale[0],
        calibration.position_covariance_scale[1],
    );
    println!(
        "track covariance vs labels (confirmed, observed tracks; ideal: NEES 1.39, inside 0.95)"
    );
    let line = |name: &str,
                frames: &[robot_perception_engine::LidarFrameOutput],
                truth: &[GroundTruthFrame]| {
        match robot_perception_engine::track_consistency(frames, truth, match_distance_m) {
            Some(c) => println!(
                "  {name:<26} matched {:>6}  median NEES {:>5.2}  inside 95 % {:.3}  median std {:.3} m  RMSE {:.3} m",
                c.matched, c.median_nees, c.inside_95, c.median_std_m, c.rmse_m
            ),
            None => println!("  {name:<26} no track matched a label"),
        }
    };
    line("declared", &before.lidar_frames, &truth);
    line("calibrated (in sample)", &after, &truth);
    println!(
        "held-out check: fitted on the first half of the labelled scans, scored on the second"
    );
    line("declared", &before.lidar_frames, &second);
    match &held_out {
        Some(frames) => line("calibrated on first half", frames, &second),
        None => println!("  too few labels in the first half to fit"),
    }
    Ok(())
}

/// Refines an existing output file's LiDAR frames (`--fgo-lag`, default 10).
pub fn run_refine(input: &Path, output: &Path, mut tracker: TrackerOverrides) -> CliResult<()> {
    if tracker.fgo_lag == 0 {
        tracker.fgo_lag = 10;
    }
    let mut post = PostProcess::new(None, tracker.clone());
    let (lidar, camera) = read_output_frames(input)?;
    let mut refined = post.run(lidar);
    tracker.filter_reported(&mut refined);
    write_outputs(output, &refined, &camera)?;
    let c = post.refiner.as_ref().expect("fgo_lag > 0").counters();
    println!(
        "refined {} frames: {} swaps, {} merges, {} splits, {} detections to clutter -> {}",
        refined.len(),
        c.swaps,
        c.merges,
        c.splits,
        c.drops,
        output.display()
    );
    Ok(())
}

fn write_stream_frames(
    engine: &mut CameraAssistedLidarEngine,
    post: &mut PostProcess,
    emit_diagnostics: bool,
    finish: bool,
    output: &mut impl Write,
) -> CliResult<()> {
    let mut lidar: Vec<_> = engine
        .take_lidar_frames()
        .into_iter()
        .flat_map(|frame| post.push(frame))
        .collect();
    if finish {
        lidar.extend(post.drain(false));
    }
    post.report.filter_reported(&mut lidar);
    let epoch = engine.epoch();
    let diagnostics = engine.take_diagnostics();
    for event in &diagnostics {
        if event.level == robot_perception_engine::DiagnosticLevel::Warn {
            eprintln!("stream: {}: {}", event.code, event.message);
        }
    }
    let mut records: Vec<(u64, EngineOutputRecord)> = lidar
        .into_iter()
        .map(|frame| (frame.epoch(), EngineOutputRecord::Lidar(frame)))
        .chain(
            engine
                .take_camera_frames()
                .into_iter()
                .map(|frame| (epoch, EngineOutputRecord::Camera(frame))),
        )
        .collect();
    if emit_diagnostics {
        records.extend(diagnostics.iter().map(|event| {
            (
                epoch,
                EngineOutputRecord::Diagnostic(DiagnosticRecord::from(event)),
            )
        }));
    }
    if records.is_empty() {
        return Ok(());
    }
    // Frames of an earlier timeline (flushed by a reset) come first.
    records.sort_by_key(|(epoch, record)| (*epoch, record.timestamp_ns()));
    for (_, record) in &records {
        serde_json::to_writer(&mut *output, record)?;
        output.write_all(b"\n")?;
    }
    output.flush()?;
    Ok(())
}

fn write_diagnostics(path: &Path, result: &ReplayResult) -> CliResult<()> {
    let events: Vec<_> = result
        .diagnostics
        .iter()
        .map(|event| {
            serde_json::json!({
                "arrival_ns": event.arrival_time.as_nanos(),
                "event_ns": event.event_time.map(|t| t.as_nanos()),
                "sensor_id": event.sensor_id.map(|s| s.value()),
                "code": event.code,
                "level": format!("{:?}", event.level),
                "message": event.message,
            })
        })
        .collect();
    let value = serde_json::json!({
        "counters": result.counters,
        "events": events,
    });
    std::fs::write(path, serde_json::to_string_pretty(&value)?)?;
    Ok(())
}

/// Reads an engine output file into lidar/camera frames.
pub fn read_output_frames(
    path: &Path,
) -> CliResult<(
    Vec<robot_perception_engine::LidarFrameOutput>,
    Vec<robot_perception_engine::CameraFrameOutput>,
)> {
    let records: Vec<EngineOutputRecord> = robot_perception_engine::io::read_jsonl(path)?;
    let mut lidar = Vec::new();
    let mut camera = Vec::new();
    for record in records {
        match record {
            EngineOutputRecord::Lidar(frame) => lidar.push(frame),
            EngineOutputRecord::Camera(frame) => camera.push(frame),
            EngineOutputRecord::Diagnostic(_) | EngineOutputRecord::Health(_) => {}
        }
    }
    Ok((lidar, camera))
}

/// Evaluates a replay output file against truth and writes metrics JSON.
pub fn run_evaluate(
    output: &Path,
    truth: &Path,
    metrics_out: &Path,
    config: &EvalConfig,
    zone: Option<(&robot_perception_engine::eval::EvalZone, Option<&Path>)>,
) -> CliResult<()> {
    let (lidar_frames, camera_frames) = read_output_frames(output)?;
    let (mut truth_frames, camera_truth): (Vec<GroundTruthFrame>, Vec<CameraAssociationTruth>) =
        read_truth(truth)?;
    if let Some((zone, setup)) = zone {
        let poses = match setup {
            Some(setup) => load_setup(setup)?.1,
            None => None,
        };
        truth_frames = robot_perception_engine::eval::filter_truth_to_zone(
            &truth_frames,
            poses.as_ref(),
            zone,
        );
    }
    let metrics = evaluate_mode(
        &lidar_frames,
        &camera_frames,
        &truth_frames,
        &camera_truth,
        AllCounters::default(),
        config,
    );
    let report = ComparisonReport {
        modes: vec![metrics],
    };
    std::fs::write(metrics_out, serde_json::to_string_pretty(&report)?)?;
    println!("wrote metrics to {}", metrics_out.display());
    Ok(())
}

/// Renders an HTML report for one mode's frames plus optional comparison metrics.
#[allow(clippy::too_many_arguments)]
pub fn run_report(
    setup: &Path,
    output: &Path,
    truth: &Path,
    metrics: Option<&Path>,
    html: &Path,
    title: &str,
    diagnostics: Option<&Path>,
) -> CliResult<()> {
    let (calibration, _poses) = load_setup(setup)?;
    let (lidar_frames, camera_frames) = read_output_frames(output)?;
    let (truth_frames, _camera_truth) = read_truth(truth)?;
    let modes = match metrics {
        Some(path) => {
            let text = std::fs::read_to_string(path)?;
            let report: ComparisonReport = serde_json::from_str(&text)?;
            report.modes
        }
        None => Vec::new(),
    };
    let counters = AllCounters::default();
    let diagnostics = match diagnostics {
        Some(path) => {
            let text = std::fs::read_to_string(path)?;
            let value: serde_json::Value = serde_json::from_str(&text)?;
            let mut events = Vec::new();
            if let Some(array) = value.get("events").and_then(|v| v.as_array()) {
                for item in array {
                    events.push(robot_perception_engine::DiagnosticEvent {
                        arrival_time: robot_perception_core::Timestamp::from_nanos(
                            item["arrival_ns"].as_i64().unwrap_or(0),
                        ),
                        event_time: item["event_ns"]
                            .as_i64()
                            .map(robot_perception_core::Timestamp::from_nanos),
                        sensor_id: item["sensor_id"]
                            .as_u64()
                            .map(|v| robot_perception_core::SensorId::new(v as u32)),
                        code: "replay",
                        level: if item["level"] == "Warn" {
                            robot_perception_engine::DiagnosticLevel::Warn
                        } else {
                            robot_perception_engine::DiagnosticLevel::Info
                        },
                        message: item["message"].as_str().unwrap_or("").to_string(),
                    });
                }
            }
            events
        }
        None => Vec::new(),
    };
    report::write_report(
        html,
        title,
        &calibration,
        &modes,
        &lidar_frames,
        &camera_frames,
        &truth_frames,
        &counters,
        &diagnostics,
    )?;
    println!("wrote report to {}", html.display());
    Ok(())
}

fn paths(out_dir: &Path) -> (PathBuf, PathBuf, PathBuf, PathBuf, PathBuf) {
    (
        out_dir.join("setup.json"),
        out_dir.join("inputs.jsonl"),
        out_dir.join("truth.jsonl"),
        out_dir.join("comparison.json"),
        out_dir.join("report.html"),
    )
}

/// Runs the full synthetic camera+LiDAR demo: fixture, three replays, evaluation
/// and an HTML report.
pub fn run_demo(out_dir: &Path, seed: u64, injection: InjectionConfig) -> CliResult<()> {
    println!("robot-perception camera+LiDAR demo (seed {seed})");
    println!("NOTE: synthetic fixture data; not real sensor data.");
    fixture::write(out_dir, seed)?;
    let (setup, inputs, truth, comparison, report_html) = paths(out_dir);

    let (calibration, poses) = load_setup(&setup)?;
    let all_inputs = read_inputs(&inputs)?;
    let injected = inject::apply(&all_inputs, &injection);
    let (truth_frames, camera_truth): (Vec<GroundTruthFrame>, Vec<CameraAssociationTruth>) =
        read_truth(&truth)?;

    let mut metrics = Vec::new();
    let mut assisted = None;
    for mode in [
        TrackingMode::LidarOnly,
        TrackingMode::CameraAssociated,
        TrackingMode::CameraAssisted,
    ] {
        let config = EngineConfig {
            mode,
            ..EngineConfig::default()
        };
        let engine = replay::run(calibration.clone(), poses.clone(), config, &injected)?;
        let mode_metrics = evaluate_mode(
            engine.lidar_frames(),
            engine.camera_frames(),
            &truth_frames,
            &camera_truth,
            engine.counters(),
            &EvalConfig::default(),
        );
        println!(
            "  {:>17}: coverage={:.2} class_acc={} cam_assoc={} id_switches={}",
            mode.as_str(),
            mode_metrics.track_coverage,
            mode_metrics
                .class_total
                .checked_sub(0)
                .map(|_| if mode_metrics.class_total > 0 {
                    format!(
                        "{:.2}",
                        mode_metrics.class_correct as f64 / mode_metrics.class_total as f64
                    )
                } else {
                    "n/a".to_string()
                })
                .unwrap_or_else(|| "n/a".to_string()),
            mode_metrics
                .camera_assoc_accuracy
                .map(|v| format!("{v:.2}"))
                .unwrap_or_else(|| "n/a".to_string()),
            mode_metrics.id_switches,
        );
        metrics.push(mode_metrics);
        if mode == TrackingMode::CameraAssisted {
            assisted = Some(engine);
        }
    }

    let comparison_report = ComparisonReport {
        modes: metrics.clone(),
    };
    std::fs::write(
        &comparison,
        serde_json::to_string_pretty(&comparison_report)?,
    )?;

    let assisted = assisted.expect("camera_assisted mode ran");
    report::write_report(
        &report_html,
        "robot-perception camera-assisted LiDAR tracking (synthetic)",
        &calibration,
        &metrics,
        assisted.lidar_frames(),
        assisted.camera_frames(),
        &truth_frames,
        &assisted.counters(),
        assisted.log().events(),
    )?;

    println!();
    println!("Outputs under {}:", out_dir.display());
    println!("  setup          : {}", setup.display());
    println!("  inputs         : {}", inputs.display());
    println!("  truth          : {}", truth.display());
    println!("  comparison     : {}", comparison.display());
    println!("  html report    : {}", report_html.display());
    println!();
    println!("Open the HTML report in a browser. The 3D view is a top-down XY projection.");
    Ok(())
}

/// Builds an injection configuration from primitive flag values.
#[allow(clippy::too_many_arguments)]
pub fn injection_from_flags(
    lidar_delay_ns: i64,
    camera_delay_ns: i64,
    duplicate_every: u64,
    reverse_window: usize,
    pause_sensor: Option<&str>,
    pause_start_ns: i64,
    pause_end_ns: i64,
) -> CliResult<InjectionConfig> {
    let pause_sensor = match pause_sensor {
        None => None,
        Some("lidar") => Some(SensorKind::Lidar),
        Some("camera") => Some(SensorKind::Camera),
        Some(other) => return Err(format!("unknown pause sensor '{other}' (lidar|camera)").into()),
    };
    Ok(InjectionConfig {
        lidar_delay_ns,
        camera_delay_ns,
        duplicate_every,
        reverse_window,
        pause_sensor,
        pause_start_ns,
        pause_end_ns,
    })
}
