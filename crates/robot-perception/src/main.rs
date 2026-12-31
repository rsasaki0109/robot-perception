//! Command line interface and demos for `robot-perception`.
//!
//! The CLI is intentionally a thin wrapper around the library: it performs
//! file I/O, scenario generation and visualization, and delegates all tracking
//! to `robot-perception-core`.

mod cam;
mod jsonl;
mod render;
mod report;
mod scenario;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use robot_perception_core::{
    BBox2DTracker, BBox2DTrackerConfig, Cartesian3DTracker, Cartesian3DTrackerConfig,
    ObservationBatch2D, ObservationBatch3D, Timestamp, Track2DSnapshot, Track3DSnapshot,
};

use crate::jsonl::CliResult;
use crate::jsonl::{
    read_jsonl, record_from_batch_2d, record_from_batch_3d, track_record_2d, track_record_3d,
    write_jsonl, Bbox2dTrackRecord, ObservationRecord, Position3dTrackRecord, TrackRecord,
    SCHEMA_VERSION,
};
use crate::scenario::{generate_2d, generate_3d};

#[derive(Parser)]
#[command(
    name = "robot-perception",
    version,
    about = "Synthetic scenarios, JSONL tracking and local HTML demos for robot-perception"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

/// Overrides of the 3D tracker defaults.
#[derive(clap::Args)]
struct TrackerArgs {
    /// Override the tracker's initial velocity variance (m^2/s^2).
    #[arg(long)]
    initial_velocity_variance: Option<f64>,
    /// Override the tracker's acceleration spectral density (m^2/s^3).
    #[arg(long)]
    accel_spectral_density: Option<f64>,
    /// Acceleration spectral density (m^2/s^3) of single classes, as
    /// `class=value,...`; other classes use --accel-spectral-density.
    /// Vehicles need more than people: about 10 against 0.5.
    #[arg(long, value_delimiter = ',', value_parser = parse_class_value)]
    class_accel_spectral_density: Vec<(u32, f64)>,
    /// Initial velocity variance (m^2/s^2) of single classes, as
    /// `class=value,...`; other classes use --initial-velocity-variance.
    #[arg(long, value_delimiter = ',', value_parser = parse_class_value)]
    class_initial_velocity_variance: Vec<(u32, f64)>,
    /// Association distance (m) of single classes, as `class=value,...`;
    /// other classes use --max-association-distance-m. Without measured
    /// velocities it must exceed the way an object moves between two scans.
    #[arg(long, value_delimiter = ',', value_parser = parse_class_value)]
    class_max_association_distance_m: Vec<(u32, f64)>,
    /// Override the tracker's squared-Mahalanobis gate.
    #[arg(long)]
    gate_squared_mahalanobis: Option<f64>,
    /// Associate by horizontal distance (m) to the predicted position, gated at
    /// this distance, instead of by squared Mahalanobis distance; 0 disables.
    #[arg(long)]
    max_association_distance_m: Option<f64>,
    /// Override the matching-cascade window in nanoseconds (0 disables it).
    #[arg(long)]
    recent_track_window_ns: Option<i64>,
    /// Association by squared Mahalanobis distance: makes tracks that were not
    /// seen for a while more expensive, so that they do not take the
    /// detections of their neighbours. 1 is the likelihood, 2 is recommended for
    /// `camera_only`; default 0.
    #[arg(long)]
    coasting_penalty: Option<f64>,
    /// Weight of the appearance cost (`appearance` of a detection: colors, ReID);
    /// 0 disables it.
    #[arg(long)]
    appearance_weight: Option<f64>,
    /// Hard gate on the appearance cosine distance.
    #[arg(long)]
    appearance_max_distance: Option<f64>,
    /// Do not start tracks closer than this (m) to a confirmed track; 0 disables.
    #[arg(long)]
    min_birth_distance_m: Option<f64>,
    /// With --min-birth-distance-m: start the track anyway once the
    /// suppressed detection has been seen this many times in a row.
    #[arg(long)]
    birth_persistence: Option<u32>,
    /// Re-decide associations over the last N LiDAR scans by factor-graph
    /// cost before output (frames come out N scans late); 0 disables.
    #[arg(long, default_value_t = 0)]
    fgo_lag: usize,
    /// In `camera_only` mode: height of the ground (m) in the reference frame
    /// of the setup file, whose z axis must point up. Default 0.
    #[arg(long, allow_negative_numbers = true)]
    ground_z: Option<f64>,
    /// In `camera_only` mode: mean height of the people (m). Default 1.7.
    #[arg(long)]
    person_height: Option<f64>,
    /// In `camera_only` mode: standard deviation of the camera's pitch against
    /// the ground (rad): calibration, a rocking robot, slopes. Default 0.01.
    #[arg(long)]
    camera_pitch_std: Option<f64>,
    /// With --fgo-lag: cost of starting a track.
    #[arg(long)]
    fgo_birth_cost: Option<f64>,
    /// With --fgo-lag: cost per scan without a detection.
    #[arg(long)]
    fgo_miss_cost: Option<f64>,
    /// With --fgo-lag: cost of a detection that belongs to no track.
    #[arg(long)]
    fgo_clutter_cost: Option<f64>,
    /// With --fgo-lag: detection position standard deviation (m).
    #[arg(long)]
    fgo_sigma: Option<f64>,
    /// With --fgo-lag: tracks closer than this (m) are compared.
    #[arg(long)]
    fgo_radius: Option<f64>,
    /// With --fgo-lag: report a track for this long after its last
    /// detection (ms); 0 reports only tracks updated in the scan.
    #[arg(long)]
    fgo_coast_ms: Option<i64>,
    /// Observations (distinct scans) before a track is confirmed.
    #[arg(long)]
    confirm_min_observations: Option<u32>,
    /// A confirmed track without observations for this long (ms) is lost.
    #[arg(long)]
    confirmed_to_lost_ms: Option<i64>,
    /// A lost track without observations for this long (ms) is deleted.
    #[arg(long)]
    lost_to_delete_ms: Option<i64>,
    /// When nothing at all is detected for a while (no scans, or empty ones),
    /// up to this much of that time (ms) does not count toward
    /// `--lost-to-delete-ms`, so people keep their ids. Default 3000; 0 off.
    #[arg(long)]
    outage_hold_ms: Option<i64>,
    /// Only report tracks observed within this long (ms) before the scan;
    /// 0 reports only tracks updated in the scan. Default: report all.
    #[arg(long)]
    report_coast_ms: Option<i64>,
    /// Weight of the newest detection in a track's confidence (the moving
    /// average of its detection scores' log-odds), in (0, 1]. Default 0.3.
    #[arg(long)]
    confidence_alpha: Option<f64>,
    /// Only report tracks whose confidence is at least this (0-1). The
    /// track keeps its id while it is not reported (e.g. a person far away
    /// seen with weak detections).
    #[arg(long)]
    report_min_confidence: Option<f64>,
    /// Use the detections' measured velocities (`velocity` in lidar_batch
    /// detections, m/s over ground) with this standard deviation (m/s): they
    /// update each track's velocity and start new tracks moving. Default:
    /// ignored.
    #[arg(long)]
    velocity_std: Option<f64>,
    /// Detections below this score only update existing tracks and never
    /// start one (ByteTrack-style use of low-score detections).
    #[arg(long)]
    new_track_score_threshold: Option<f64>,
    /// Correct each scan's ego pose with the static landmarks of its batch
    /// (`landmarks` in lidar_batch records): the scan is aligned with a map
    /// of the landmarks seen so far before its detections are tracked.
    #[arg(long)]
    pose_correction: bool,
    /// Re-estimate each scan's track positions and velocities from the next
    /// N LiDAR scans too (fixed-lag smoothing; frames come out N scans
    /// late); 0 disables. Ids are unchanged. 5 (0.5 s at 10 Hz) cuts the
    /// median velocity error by 23-29 % on CODa pedestrians.
    #[arg(long, default_value_t = 0)]
    smooth_lag: usize,
    /// With --smooth-lag in `stream`: write each frame twice, at once
    /// (real-time) and when it leaves the window (`"smoothed": true`).
    #[arg(long)]
    smooth_realtime: bool,
    /// Re-acquire tracks that lost their object: a confirmed or lost track
    /// unobserved for 0.2 s or more may take a leftover detection within a
    /// radius that grows from 1 m by --reacquire-growth-mps per second of
    /// coasting, up to --reacquire-max-distance-m, measured from both the
    /// prediction and the last sighting. The track keeps its id.
    #[arg(long)]
    reacquire: bool,
    /// With --reacquire: growth of the search radius (m/s). Default 1.
    #[arg(long)]
    reacquire_growth_mps: Option<f64>,
    /// With --reacquire: largest search radius (m). Default 3.
    #[arg(long)]
    reacquire_max_distance_m: Option<f64>,
    /// Upper bound on a track's horizontal speed (m/s): a faster estimate
    /// (usually a wrong association) is scaled down and its velocity
    /// uncertainty reset. Default: no bound.
    #[arg(long)]
    max_speed_mps: Option<f64>,
    /// Speed bound (m/s) of single classes, as `class=value,...` (0: none);
    /// other classes use --max-speed-mps.
    #[arg(long, value_delimiter = ',', value_parser = parse_class_value)]
    class_max_speed_mps: Vec<(u32, f64)>,
    /// Mark a track as `duplicate_of` a stronger one of another class when
    /// their boxes (`shape`), seen from above, overlap by more than this
    /// (intersection over union): the detector reported one object as two
    /// classes. 0 disables. Default 0.3.
    #[arg(long)]
    duplicate_iou: Option<f64>,
    /// A batch this much (ms) older than the last processed one restarts
    /// tracking (log replayed from the start, simulator reset, clock jump);
    /// smaller jumps are dropped as late. 0 never restarts. Default 2000.
    #[arg(long)]
    reset_on_time_jump_ms: Option<i64>,
    /// Leave the tracks where they are when the ego pose jumps (more than 0.5
    /// m or 8 degrees from where its motion leads). Default: move them with
    /// the jump, so they stay in place relative to the robot and keep ids.
    #[arg(long)]
    no_follow_pose_jumps: bool,
    /// Do not turn the tracks with a small error of the ego heading (1.5 to 8
    /// degrees, found from at least 4 people). Default: turn them, so people
    /// keep their ids when the heading lags as the robot starts to turn.
    #[arg(long)]
    no_follow_heading_errors: bool,
    /// Correct ego poses that are late or early, by the delay found from the
    /// tracks (needs --health-max-pose-delay-ms above 0). Default: only report
    /// it. A stopgap until the time stamps are right.
    #[arg(long)]
    follow_pose_delay: bool,
    /// Health: scan gap (ms) above which a frame is degraded. Default 500.
    #[arg(long)]
    health_max_scan_gap_ms: Option<i64>,
    /// Health: arrival delay (ms) above which a frame is degraded. Default 500.
    #[arg(long)]
    health_max_latency_ms: Option<i64>,
    /// Inflate each sensor's detection covariance when the innovations show
    /// it is too small: a horizontal and a vertical scale learned online so
    /// the normalized innovation squared of every axis averages at most 1.
    /// The gate never narrows.
    #[arg(long)]
    adaptive_noise: bool,
    /// With --adaptive-noise: step size of the log-scale update per scan.
    /// Default 0.05.
    #[arg(long)]
    adaptive_noise_gain: Option<f64>,
    /// With --adaptive-noise: smallest scale. Default 1 (only inflate);
    /// below 1 also shrinks, which assumes detection errors independent from
    /// scan to scan.
    #[arg(long)]
    adaptive_noise_min_scale: Option<f64>,
    /// Health: `tracks_missed` when the tracks seen within the last 0.5 s get
    /// a detection less often than this (0-1, over 5 scans) for 3 scans in a row. Lower it for a
    /// detector that often misses people; 0 disables. Default 0.5.
    #[arg(long)]
    health_min_hit_rate: Option<f64>,
    /// Health: `blind_sector` when nothing is detected for 0.5 s in 90
    /// degrees around the LiDAR where at least this many reliably detected
    /// tracks were seen within the last second; 0 disables. Default 3.
    #[arg(long)]
    health_blind_sector_tracks: Option<usize>,
    /// Health: `blind_sector` ends this long (ms) after the people there were
    /// lost, as they may have left; 0: not before something is detected
    /// there again. Default 5000.
    #[arg(long)]
    health_blind_sector_hold_ms: Option<i64>,
    /// Health, with `--health-blind-sector-hold-ms 0`: this direction (degrees
    /// to the left of the LiDAR's x axis) is blind from the start, as
    /// `blind_direction_deg` was when an engine before this one ended.
    #[arg(long, allow_hyphen_values = true)]
    health_blind_sector_start_deg: Option<f64>,
    /// Health: `heading_error` when the ego heading was off this many times
    /// within a minute; 0 disables. Default 3.
    #[arg(long)]
    health_heading_errors: Option<usize>,
    /// Health: `pose_delay` when the ego poses are later or earlier than the
    /// scans by more than this (milliseconds); 0 disables. Default 50.
    #[arg(long)]
    health_max_pose_delay_ms: Option<f64>,
    /// Health: `position_std_too_small` when more than this share of a class'
    /// detections (0-1, over 5 minutes) is refused next to a free track of the
    /// class; 1 disables. Default 0.002.
    #[arg(long)]
    health_max_refused_share: Option<f64>,
    /// Health: `position_std_too_large` when a class claims more than this many
    /// times the position error found over 5 minutes; 0 disables. Default 4.
    #[arg(long)]
    health_max_position_std_ratio: Option<f64>,
    /// `camera_only`: report `camera_pitch` or `camera_yaw` when a camera is
    /// turned against the setup by more than this (rad); 0 disables. Default 0.02.
    #[arg(long)]
    health_max_camera_angle_rad: Option<f64>,
    /// `camera_only`: report `camera_height` when a camera is higher or lower
    /// than the setup says by more than this (m); 0 disables. Default 0.2.
    #[arg(long)]
    health_max_camera_height_error_m: Option<f64>,
    /// `camera_only`: report `camera_time_offset` when the time stamps of two
    /// cameras are apart by more than this (s); 0 disables. Default 0.03.
    #[arg(long)]
    health_max_camera_time_offset_s: Option<f64>,
    /// Health: `unmatched_detections` when more than this share of the
    /// detections (0-1, over 5 scans, and 2 detections more) belongs to no
    /// established track for 7 scans in a row; 1 disables. Default 0.15.
    #[arg(long)]
    health_max_unmatched_share: Option<f64>,
    /// Health: moving average of the normalized innovation squared above
    /// which the filter is flagged inconsistent (3 is ideal). Default 12.
    #[arg(long)]
    health_max_nis: Option<f64>,
    /// Detection-noise calibration JSON written by `calibrate`: scales the
    /// reported position covariances, and widens the detection covariances if
    /// they were declared too small.
    #[arg(long)]
    noise_calibration: Option<PathBuf>,
}

/// Parses `class=value`.
fn parse_class_value(text: &str) -> Result<(u32, f64), String> {
    let (class, value) = text
        .split_once('=')
        .ok_or_else(|| format!("expected class=value, got '{text}'"))?;
    let class = class
        .trim()
        .parse()
        .map_err(|e| format!("class '{class}': {e}"))?;
    let value = value
        .trim()
        .parse()
        .map_err(|e| format!("value '{value}': {e}"))?;
    Ok((class, value))
}

impl TrackerArgs {
    fn overrides(&self) -> CliResult<cam::TrackerOverrides> {
        let noise_calibration = match &self.noise_calibration {
            Some(path) => Some(cam::read_noise_calibration(path)?),
            None => None,
        };
        Ok(cam::TrackerOverrides {
            initial_velocity_variance: self.initial_velocity_variance,
            accel_spectral_density: self.accel_spectral_density,
            class_accel_spectral_density: self.class_accel_spectral_density.clone(),
            class_initial_velocity_variance: self.class_initial_velocity_variance.clone(),
            class_max_association_distance_m: self.class_max_association_distance_m.clone(),
            gate_squared_mahalanobis: self.gate_squared_mahalanobis,
            max_association_distance_m: self.max_association_distance_m,
            recent_track_window_ns: self.recent_track_window_ns,
            coasting_penalty: self.coasting_penalty,
            appearance_weight: self.appearance_weight,
            appearance_max_distance: self.appearance_max_distance,
            min_birth_distance_m: self.min_birth_distance_m,
            birth_persistence: self.birth_persistence,
            fgo_lag: self.fgo_lag,
            fgo_birth_cost: self.fgo_birth_cost,
            fgo_miss_cost: self.fgo_miss_cost,
            fgo_clutter_cost: self.fgo_clutter_cost,
            fgo_sigma: self.fgo_sigma,
            fgo_radius: self.fgo_radius,
            fgo_coast_ms: self.fgo_coast_ms,
            confirm_min_observations: self.confirm_min_observations,
            confirmed_to_lost_ms: self.confirmed_to_lost_ms,
            lost_to_delete_ms: self.lost_to_delete_ms,
            outage_hold_ms: self.outage_hold_ms,
            report_coast_ms: self.report_coast_ms,
            confidence_alpha: self.confidence_alpha,
            report_min_confidence: self.report_min_confidence,
            velocity_std: self.velocity_std,
            new_track_score_threshold: self.new_track_score_threshold,
            pose_correction: self.pose_correction,
            smooth_lag: self.smooth_lag,
            smooth_realtime: self.smooth_realtime,
            reacquire: self.reacquire,
            reacquire_growth_mps: self.reacquire_growth_mps,
            reacquire_max_distance_m: self.reacquire_max_distance_m,
            max_speed_mps: self.max_speed_mps,
            class_max_speed_mps: self.class_max_speed_mps.clone(),
            duplicate_iou: self.duplicate_iou,
            ground_z: self.ground_z,
            person_height: self.person_height,
            camera_pitch_std: self.camera_pitch_std,
            reset_on_time_jump_ms: self.reset_on_time_jump_ms,
            no_follow_pose_jumps: self.no_follow_pose_jumps,
            no_follow_heading_errors: self.no_follow_heading_errors,
            follow_pose_delay: self.follow_pose_delay,
            health_max_scan_gap_ms: self.health_max_scan_gap_ms,
            health_max_latency_ms: self.health_max_latency_ms,
            health_min_hit_rate: self.health_min_hit_rate,
            health_blind_sector_tracks: self.health_blind_sector_tracks,
            health_blind_sector_hold_ms: self.health_blind_sector_hold_ms,
            health_blind_sector_start_deg: self.health_blind_sector_start_deg,
            health_heading_errors: self.health_heading_errors,
            health_max_pose_delay_ms: self.health_max_pose_delay_ms,
            health_max_refused_share: self.health_max_refused_share,
            health_max_position_std_ratio: self.health_max_position_std_ratio,
            health_max_camera_angle_rad: self.health_max_camera_angle_rad,
            health_max_camera_height_error_m: self.health_max_camera_height_error_m,
            health_max_camera_time_offset_s: self.health_max_camera_time_offset_s,
            health_max_unmatched_share: self.health_max_unmatched_share,
            health_max_nis: self.health_max_nis,
            adaptive_noise: self.adaptive_noise,
            adaptive_noise_gain: self.adaptive_noise_gain,
            adaptive_noise_min_scale: self.adaptive_noise_min_scale,
            noise_calibration,
        })
    }
}

#[derive(Subcommand)]
enum Command {
    /// Generate the synthetic 2D scenario (observations + ground truth).
    Gen2d {
        /// Directory to write `observations_2d.jsonl` and `ground_truth_2d.jsonl`.
        #[arg(long, default_value = "demo-out")]
        out_dir: PathBuf,
        /// Deterministic seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Generate the synthetic 3D multi-sensor scenario.
    Gen3d {
        /// Directory to write `observations_3d.jsonl` and `ground_truth_3d.jsonl`.
        #[arg(long, default_value = "demo-out")]
        out_dir: PathBuf,
        /// Deterministic seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Run 2D tracking on a JSONL observation file.
    Track2d {
        /// Input JSONL of `bbox2d_batch` records.
        #[arg(long)]
        input: PathBuf,
        /// Output JSONL of `bbox2d_tracks` records.
        #[arg(long)]
        output: PathBuf,
        /// Optional HTML visualization output.
        #[arg(long)]
        html: Option<PathBuf>,
        /// Optional ground-truth JSONL for visualization.
        #[arg(long)]
        truth: Option<PathBuf>,
    },
    /// Run 3D tracking on a JSONL observation file.
    Track3d {
        /// Input JSONL of `position3d_batch` records.
        #[arg(long)]
        input: PathBuf,
        /// Output JSONL of `position3d_tracks` records.
        #[arg(long)]
        output: PathBuf,
        /// Optional HTML visualization output.
        #[arg(long)]
        html: Option<PathBuf>,
        /// Optional ground-truth JSONL for visualization.
        #[arg(long)]
        truth: Option<PathBuf>,
    },
    /// Generate both scenarios, track them and write JSONL and HTML outputs.
    Demo {
        /// Output directory.
        #[arg(long, default_value = "demo-out")]
        out_dir: PathBuf,
        /// Deterministic seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Write the synthetic camera+LiDAR fixture (setup, inputs, truth).
    CamFixture {
        /// Output directory.
        #[arg(long, default_value = "cam-demo-out")]
        out_dir: PathBuf,
        /// Deterministic seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },
    /// Prepare a KITTI sequence directory into engine inputs and truth.
    Prepare {
        /// KITTI calib.txt.
        #[arg(long)]
        calib: PathBuf,
        /// KITTI times.txt.
        #[arg(long)]
        times: PathBuf,
        /// Optional KITTI poses.txt.
        #[arg(long)]
        poses: Option<PathBuf>,
        /// Directory of per-frame 3D detection files.
        #[arg(long)]
        lidar_detections: PathBuf,
        /// Directory of per-frame 2D detection files.
        #[arg(long)]
        camera_detections: PathBuf,
        /// Optional directory of per-frame 3D label files (truth).
        #[arg(long)]
        lidar_labels: Option<PathBuf>,
        /// Image width.
        #[arg(long, default_value_t = 1242)]
        image_width: u32,
        /// Image height.
        #[arg(long, default_value_t = 375)]
        image_height: u32,
        /// Near plane in metres.
        #[arg(long, default_value_t = 0.3)]
        near_plane: f64,
        /// Default position variance for 3D detections (m^2).
        #[arg(long, default_value_t = 0.25)]
        default_covariance: f64,
        /// Maximum pose interpolation gap in nanoseconds.
        #[arg(long, default_value_t = 200_000_000)]
        pose_max_gap_ns: i64,
        /// Output setup JSON.
        #[arg(long, default_value = "cam-demo-out/setup.json")]
        out_setup: PathBuf,
        /// Output inputs JSONL.
        #[arg(long, default_value = "cam-demo-out/inputs.jsonl")]
        out_inputs: PathBuf,
        /// Output truth JSONL.
        #[arg(long, default_value = "cam-demo-out/truth.jsonl")]
        out_truth: PathBuf,
    },
    /// Replay camera+LiDAR inputs in a given mode.
    Replay {
        /// Setup JSON.
        #[arg(long)]
        setup: PathBuf,
        /// Inputs JSONL.
        #[arg(long)]
        inputs: PathBuf,
        /// Mode: lidar_only | camera_associated | camera_assisted.
        #[arg(long, default_value = "camera_assisted")]
        mode: String,
        /// Output records JSONL.
        #[arg(long)]
        output: PathBuf,
        /// Diagnostics JSON.
        #[arg(long, default_value = "cam-demo-out/diagnostics.json")]
        diagnostics: PathBuf,
        /// Extra LiDAR arrival delay (ns).
        #[arg(long, default_value_t = 0)]
        lidar_delay_ns: i64,
        /// Extra camera arrival delay (ns).
        #[arg(long, default_value_t = 0)]
        camera_delay_ns: i64,
        /// Duplicate every N-th batch.
        #[arg(long, default_value_t = 0)]
        duplicate_every: u64,
        /// Reverse arrival order in windows of this size.
        #[arg(long, default_value_t = 0)]
        reverse_window: usize,
        /// Pause a sensor: lidar | camera.
        #[arg(long)]
        pause_sensor: Option<String>,
        /// Pause start event time (ns).
        #[arg(long, default_value_t = 0)]
        pause_start_ns: i64,
        /// Pause end event time (ns).
        #[arg(long, default_value_t = 0)]
        pause_end_ns: i64,
        #[command(flatten)]
        tracker: TrackerArgs,
    },
    /// Track live: read input records from stdin (one JSON object per line)
    /// and write each output frame to stdout as soon as it is produced.
    Stream {
        /// Setup JSON.
        #[arg(long)]
        setup: PathBuf,
        /// Mode: lidar_only | camera_associated | camera_assisted |
        /// camera_only (people from the camera boxes alone).
        #[arg(long, default_value = "lidar_only")]
        mode: String,
        /// How long (event time, ns) a batch waits for out-of-order inputs
        /// before it is tracked; this is the added latency. 0 suits a single
        /// in-order LiDAR stream; use ~200 ms when camera batches arrive late.
        #[arg(long, default_value_t = 0)]
        reorder_window_ns: i64,
        /// When no input line arrives for this long (ms, wall clock), write
        /// a `health` record with status `failed` and fault `input_timeout`,
        /// and again every this long until input resumes. 0 disables.
        #[arg(long, default_value_t = 0)]
        input_timeout_ms: u64,
        /// Also write the diagnostic events (skipped and late batches,
        /// resets, track failures) as `diagnostic` records. They always go
        /// to stderr.
        #[arg(long)]
        emit_diagnostics: bool,
        #[command(flatten)]
        tracker: TrackerArgs,
    },
    /// Apply the fixed-lag re-association (--fgo-lag) to an existing output
    /// file, e.g. one written by another tracker in this format (LiDAR
    /// frames with observations and associations).
    Refine {
        /// Input output-records JSONL.
        #[arg(long)]
        input: PathBuf,
        /// Refined output JSONL.
        #[arg(long)]
        output: PathBuf,
        #[command(flatten)]
        tracker: TrackerArgs,
    },
    /// Calibrate the detection noise against labelled data: splits the
    /// detections' errors against the labels into a part that changes from
    /// scan to scan (the detection covariance, used when it is wider than
    /// declared) and a part that persists on the same object, fits the scale
    /// on the reported track covariance that covers 95 % of the labels,
    /// writes the calibration JSON for `--noise-calibration`, and prints how
    /// well the reported covariance covers the labels before and after.
    Calibrate {
        /// Setup JSON.
        #[arg(long)]
        setup: PathBuf,
        /// Inputs JSONL (LiDAR detections).
        #[arg(long)]
        inputs: PathBuf,
        /// Truth JSONL (`truth3d` records) for the same scans.
        #[arg(long)]
        truth: PathBuf,
        /// Calibration JSON to write.
        #[arg(long)]
        out: PathBuf,
        /// Detection-to-label and track-to-label matching gate (m, horizontal).
        #[arg(long, default_value_t = 1.0)]
        match_distance_m: f64,
        /// Error still correlated after this many scans is persistent; the
        /// rest goes into the detection covariance. About the filter's averaging horizon.
        #[arg(long, default_value_t = 5)]
        persistence_lag: usize,
        #[command(flatten)]
        tracker: TrackerArgs,
    },
    /// Evaluate replay outputs against ground truth.
    Evaluate {
        /// Output records JSONL.
        #[arg(long)]
        output: PathBuf,
        /// Truth JSONL.
        #[arg(long)]
        truth: PathBuf,
        /// Metrics JSON output.
        #[arg(long, default_value = "cam-demo-out/metrics.json")]
        metrics: PathBuf,
        /// Track-to-truth matching gate in metres.
        #[arg(long, default_value_t = 2.0)]
        match_distance_m: f64,
        /// Match every output track, not only confirmed ones.
        #[arg(long)]
        all_tracks: bool,
        /// Only score ground truth within this range of the robot (metres).
        #[arg(long)]
        zone_range_m: Option<f64>,
        /// Only score ground truth within this bearing of the robot's +x axis
        /// (degrees, default 180 = all around). Used with --zone-range-m.
        #[arg(long, default_value_t = 180.0)]
        zone_half_angle_deg: f64,
        /// Setup JSON with the ego poses used to place the zone (required for
        /// world-frame tracking).
        #[arg(long)]
        setup: Option<PathBuf>,
    },
    /// Render an HTML report for one mode plus optional comparison metrics.
    Report {
        /// Setup JSON.
        #[arg(long)]
        setup: PathBuf,
        /// Output records JSONL.
        #[arg(long)]
        output: PathBuf,
        /// Truth JSONL.
        #[arg(long)]
        truth: PathBuf,
        /// Optional comparison metrics JSON.
        #[arg(long)]
        metrics: Option<PathBuf>,
        /// Optional diagnostics JSON.
        #[arg(long)]
        diagnostics: Option<PathBuf>,
        /// HTML output.
        #[arg(long, default_value = "cam-demo-out/report.html")]
        html: PathBuf,
        /// Report title.
        #[arg(long, default_value = "robot-perception report")]
        title: String,
    },
    /// Run the full synthetic camera+LiDAR demo (fixture, 3 modes, report).
    CamDemo {
        /// Output directory.
        #[arg(long, default_value = "cam-demo-out")]
        out_dir: PathBuf,
        /// Deterministic seed.
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Extra LiDAR arrival delay (ns).
        #[arg(long, default_value_t = 0)]
        lidar_delay_ns: i64,
        /// Extra camera arrival delay (ns).
        #[arg(long, default_value_t = 0)]
        camera_delay_ns: i64,
        /// Duplicate every N-th batch.
        #[arg(long, default_value_t = 0)]
        duplicate_every: u64,
        /// Reverse arrival order in windows of this size.
        #[arg(long, default_value_t = 0)]
        reverse_window: usize,
        /// Pause a sensor: lidar | camera.
        #[arg(long)]
        pause_sensor: Option<String>,
        /// Pause start event time (ns).
        #[arg(long, default_value_t = 0)]
        pause_start_ns: i64,
        /// Pause end event time (ns).
        #[arg(long, default_value_t = 0)]
        pause_end_ns: i64,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> CliResult<()> {
    match cli.command {
        Command::Gen2d { out_dir, seed } => {
            let scenario = generate_and_write_2d(&out_dir, seed)?;
            println!(
                "wrote 2D scenario (seed {seed}) with {} batches to {}",
                scenario.batches.len(),
                out_dir.display()
            );
            Ok(())
        }
        Command::Gen3d { out_dir, seed } => {
            let scenario = generate_and_write_3d(&out_dir, seed)?;
            println!(
                "wrote 3D scenario (seed {seed}) with {} batches to {}",
                scenario.batches.len(),
                out_dir.display()
            );
            Ok(())
        }
        Command::Track2d {
            input,
            output,
            html,
            truth,
        } => {
            let records = read_jsonl::<ObservationRecord>(&input)?;
            let batches = records
                .into_iter()
                .map(ObservationRecord::into_batch_2d)
                .collect::<CliResult<Vec<_>>>()?;
            let (track_records, track_frames) = track_2d(&batches)?;
            write_jsonl(&output, &track_records)?;
            let sensors = unique_sensors_2d(&batches);
            if let Some(html_path) = html {
                let truth_frames = match truth {
                    Some(path) => scenario::truth_frames_2d(&read_jsonl(&path)?)?,
                    None => Vec::new(),
                };
                render::render_2d_html(
                    &html_path,
                    "robot-perception 2D tracking (synthetic)",
                    &batches,
                    &truth_frames,
                    &track_frames,
                    None,
                    &sensors,
                )?;
                println!("wrote visualization to {}", html_path.display());
            }
            println!(
                "tracked {} observation batches -> {} track records at {}",
                batches.len(),
                track_records.len(),
                output.display()
            );
            Ok(())
        }
        Command::Track3d {
            input,
            output,
            html,
            truth,
        } => {
            let records = read_jsonl::<ObservationRecord>(&input)?;
            let batches = records
                .into_iter()
                .map(ObservationRecord::into_batch_3d)
                .collect::<CliResult<Vec<_>>>()?;
            let (track_records, track_frames) = track_3d(&batches)?;
            write_jsonl(&output, &track_records)?;
            let sensors = unique_sensors_3d(&batches);
            if let Some(html_path) = html {
                let truth_frames = match truth {
                    Some(path) => scenario::truth_frames_3d(&read_jsonl(&path)?)?,
                    None => Vec::new(),
                };
                render::render_3d_html(
                    &html_path,
                    "robot-perception 3D multi-sensor fusion (synthetic, top-down XY)",
                    &batches,
                    &truth_frames,
                    &track_frames,
                    &sensors,
                )?;
                println!("wrote visualization to {}", html_path.display());
            }
            println!(
                "tracked {} observation batches -> {} track records at {}",
                batches.len(),
                track_records.len(),
                output.display()
            );
            Ok(())
        }
        Command::Demo { out_dir, seed } => run_demo(&out_dir, seed),
        Command::CamFixture { out_dir, seed } => cam::run_fixture(&out_dir, seed),
        Command::Prepare {
            calib,
            times,
            poses,
            lidar_detections,
            camera_detections,
            lidar_labels,
            image_width,
            image_height,
            near_plane,
            default_covariance,
            pose_max_gap_ns,
            out_setup,
            out_inputs,
            out_truth,
        } => cam::run_prepare(
            &calib,
            &times,
            poses.as_deref(),
            &lidar_detections,
            &camera_detections,
            lidar_labels.as_deref(),
            None,
            image_width,
            image_height,
            near_plane,
            default_covariance,
            pose_max_gap_ns,
            &out_setup,
            &out_inputs,
            &out_truth,
        ),
        Command::Replay {
            setup,
            inputs,
            mode,
            output,
            diagnostics,
            lidar_delay_ns,
            camera_delay_ns,
            duplicate_every,
            reverse_window,
            pause_sensor,
            pause_start_ns,
            pause_end_ns,
            tracker,
        } => {
            let injection = cam::injection_from_flags(
                lidar_delay_ns,
                camera_delay_ns,
                duplicate_every,
                reverse_window,
                pause_sensor.as_deref(),
                pause_start_ns,
                pause_end_ns,
            )?;
            let tracker = tracker.overrides()?;
            cam::run_replay(
                &setup,
                &inputs,
                &mode,
                &output,
                &diagnostics,
                injection,
                tracker,
            )
        }
        Command::Stream {
            setup,
            mode,
            reorder_window_ns,
            input_timeout_ms,
            emit_diagnostics,
            tracker,
        } => {
            let stdout = std::io::stdout();
            cam::run_stream(
                &setup,
                &mode,
                cam::StreamOptions {
                    reorder_window_ns,
                    input_timeout: (input_timeout_ms > 0)
                        .then(|| std::time::Duration::from_millis(input_timeout_ms)),
                    emit_diagnostics,
                },
                tracker.overrides()?,
                std::io::BufReader::new(std::io::stdin()),
                std::io::BufWriter::new(stdout.lock()),
            )
        }
        Command::Refine {
            input,
            output,
            tracker,
        } => cam::run_refine(&input, &output, tracker.overrides()?),
        Command::Calibrate {
            setup,
            inputs,
            truth,
            out,
            match_distance_m,
            persistence_lag,
            tracker,
        } => cam::run_calibrate(
            &setup,
            &inputs,
            &truth,
            &out,
            match_distance_m,
            persistence_lag,
            tracker.overrides()?,
        ),
        Command::Evaluate {
            output,
            truth,
            metrics,
            match_distance_m,
            all_tracks,
            zone_range_m,
            zone_half_angle_deg,
            setup,
        } => {
            let zone = zone_range_m.map(|max_range_m| robot_perception_engine::eval::EvalZone {
                max_range_m,
                max_bearing_rad: zone_half_angle_deg.to_radians(),
            });
            cam::run_evaluate(
                &output,
                &truth,
                &metrics,
                &robot_perception_engine::eval::EvalConfig {
                    match_distance_m,
                    confirmed_only: !all_tracks,
                },
                zone.as_ref().map(|zone| (zone, setup.as_deref())),
            )
        }
        Command::Report {
            setup,
            output,
            truth,
            metrics,
            diagnostics,
            html,
            title,
        } => cam::run_report(
            &setup,
            &output,
            &truth,
            metrics.as_deref(),
            &html,
            &title,
            diagnostics.as_deref(),
        ),
        Command::CamDemo {
            out_dir,
            seed,
            lidar_delay_ns,
            camera_delay_ns,
            duplicate_every,
            reverse_window,
            pause_sensor,
            pause_start_ns,
            pause_end_ns,
        } => {
            let injection = cam::injection_from_flags(
                lidar_delay_ns,
                camera_delay_ns,
                duplicate_every,
                reverse_window,
                pause_sensor.as_deref(),
                pause_start_ns,
                pause_end_ns,
            )?;
            cam::run_demo(&out_dir, seed, injection)
        }
    }
}

fn observations_path_2d(out_dir: &Path) -> PathBuf {
    out_dir.join("observations_2d.jsonl")
}
fn ground_truth_path_2d(out_dir: &Path) -> PathBuf {
    out_dir.join("ground_truth_2d.jsonl")
}
fn tracks_path_2d(out_dir: &Path) -> PathBuf {
    out_dir.join("tracks_2d.jsonl")
}
fn html_path_2d(out_dir: &Path) -> PathBuf {
    out_dir.join("demo_2d.html")
}
fn observations_path_3d(out_dir: &Path) -> PathBuf {
    out_dir.join("observations_3d.jsonl")
}
fn ground_truth_path_3d(out_dir: &Path) -> PathBuf {
    out_dir.join("ground_truth_3d.jsonl")
}
fn tracks_path_3d(out_dir: &Path) -> PathBuf {
    out_dir.join("tracks_3d.jsonl")
}
fn html_path_3d(out_dir: &Path) -> PathBuf {
    out_dir.join("demo_3d_fusion.html")
}

fn generate_and_write_2d(out_dir: &Path, seed: u64) -> CliResult<scenario::Scenario2d> {
    std::fs::create_dir_all(out_dir)?;
    let scenario = generate_2d(seed);
    let observation_records: Vec<_> = scenario.batches.iter().map(record_from_batch_2d).collect();
    write_jsonl(&observations_path_2d(out_dir), &observation_records)?;
    write_jsonl(&ground_truth_path_2d(out_dir), &scenario.truth_records())?;
    Ok(scenario)
}

fn generate_and_write_3d(out_dir: &Path, seed: u64) -> CliResult<scenario::Scenario3d> {
    std::fs::create_dir_all(out_dir)?;
    let scenario = generate_3d(seed);
    let observation_records: Vec<_> = scenario.batches.iter().map(record_from_batch_3d).collect();
    write_jsonl(&observations_path_3d(out_dir), &observation_records)?;
    write_jsonl(&ground_truth_path_3d(out_dir), &scenario.truth_records())?;
    Ok(scenario)
}

fn run_demo(out_dir: &Path, seed: u64) -> CliResult<()> {
    println!("robot-perception demo (seed {seed})");
    println!("NOTE: all data is synthetic; nothing here is validated on real sensors.");

    let scenario_2d = generate_and_write_2d(out_dir, seed)?;
    let records_2d = read_jsonl::<ObservationRecord>(&observations_path_2d(out_dir))?;
    let batches_2d = records_2d
        .into_iter()
        .map(ObservationRecord::into_batch_2d)
        .collect::<CliResult<Vec<_>>>()?;
    let (track_records_2d, track_frames_2d) = track_2d(&batches_2d)?;
    write_jsonl(&tracks_path_2d(out_dir), &track_records_2d)?;
    let truth_2d = scenario::truth_frames_2d(&read_jsonl(&ground_truth_path_2d(out_dir))?)?;
    render::render_2d_html(
        &html_path_2d(out_dir),
        "robot-perception 2D tracking (synthetic)",
        &batches_2d,
        &truth_2d,
        &track_frames_2d,
        Some((scenario_2d.image_width, scenario_2d.image_height)),
        &scenario_2d.sensor_ids,
    )?;

    let scenario_3d = generate_and_write_3d(out_dir, seed)?;
    let records_3d = read_jsonl::<ObservationRecord>(&observations_path_3d(out_dir))?;
    let batches_3d = records_3d
        .into_iter()
        .map(ObservationRecord::into_batch_3d)
        .collect::<CliResult<Vec<_>>>()?;
    let (track_records_3d, track_frames_3d) = track_3d(&batches_3d)?;
    write_jsonl(&tracks_path_3d(out_dir), &track_records_3d)?;
    let truth_3d = scenario::truth_frames_3d(&read_jsonl(&ground_truth_path_3d(out_dir))?)?;
    render::render_3d_html(
        &html_path_3d(out_dir),
        "robot-perception 3D multi-sensor fusion (synthetic, top-down XY)",
        &batches_3d,
        &truth_3d,
        &track_frames_3d,
        &scenario_3d.sensor_ids,
    )?;

    println!();
    println!("Outputs written under {}:", out_dir.display());
    println!(
        "  2D observations : {}",
        observations_path_2d(out_dir).display()
    );
    println!(
        "  2D ground truth : {}",
        ground_truth_path_2d(out_dir).display()
    );
    println!("  2D tracks       : {}", tracks_path_2d(out_dir).display());
    println!("  2D visualization: {}", html_path_2d(out_dir).display());
    println!(
        "  3D observations : {}",
        observations_path_3d(out_dir).display()
    );
    println!(
        "  3D ground truth : {}",
        ground_truth_path_3d(out_dir).display()
    );
    println!("  3D tracks       : {}", tracks_path_3d(out_dir).display());
    println!("  3D visualization: {}", html_path_3d(out_dir).display());
    println!();
    println!("Open the HTML files in a browser. The 3D view is a top-down XY projection.");
    Ok(())
}

type TrackFrames2d = Vec<(Timestamp, Vec<Track2DSnapshot>)>;
type TrackFrames3d = Vec<(Timestamp, Vec<Track3DSnapshot>)>;

fn track_2d(batches: &[ObservationBatch2D]) -> CliResult<(Vec<TrackRecord>, TrackFrames2d)> {
    let mut tracker = BBox2DTracker::new(BBox2DTrackerConfig::default())?;
    let mut records = Vec::new();
    let mut frames = Vec::new();
    let mut index = 0;
    while index < batches.len() {
        let timestamp = batches[index].timestamp;
        let mut end = index;
        while end < batches.len() && batches[end].timestamp == timestamp {
            tracker.process_batch(&batches[end])?;
            end += 1;
        }
        let snapshots = tracker.snapshots();
        let track_records: Vec<Bbox2dTrackRecord> = snapshots.iter().map(track_record_2d).collect();
        records.push(TrackRecord::Bbox2dTracks {
            schema_version: SCHEMA_VERSION,
            timestamp_ns: timestamp.as_nanos(),
            tracks: track_records,
        });
        frames.push((timestamp, snapshots));
        index = end;
    }
    Ok((records, frames))
}

fn track_3d(batches: &[ObservationBatch3D]) -> CliResult<(Vec<TrackRecord>, TrackFrames3d)> {
    let mut tracker = Cartesian3DTracker::new(Cartesian3DTrackerConfig::default())?;
    let mut records = Vec::new();
    let mut frames = Vec::new();
    let mut index = 0;
    while index < batches.len() {
        let timestamp = batches[index].timestamp;
        let mut end = index;
        while end < batches.len() && batches[end].timestamp == timestamp {
            tracker.process_batch(&batches[end])?;
            end += 1;
        }
        let snapshots = tracker.snapshots();
        let track_records: Vec<Position3dTrackRecord> =
            snapshots.iter().map(track_record_3d).collect();
        records.push(TrackRecord::Position3dTracks {
            schema_version: SCHEMA_VERSION,
            timestamp_ns: timestamp.as_nanos(),
            tracks: track_records,
        });
        frames.push((timestamp, snapshots));
        index = end;
    }
    Ok((records, frames))
}

fn unique_sensors_2d(batches: &[ObservationBatch2D]) -> Vec<u32> {
    let mut sensors: Vec<u32> = batches
        .iter()
        .map(|batch| batch.sensor_id.value())
        .collect();
    sensors.sort_unstable();
    sensors.dedup();
    sensors
}

fn unique_sensors_3d(batches: &[ObservationBatch3D]) -> Vec<u32> {
    let mut sensors: Vec<u32> = batches
        .iter()
        .map(|batch| batch.sensor_id.value())
        .collect();
    sensors.sort_unstable();
    sensors.dedup();
    sensors
}
