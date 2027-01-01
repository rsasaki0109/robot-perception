//! Integration tests for the camera-assisted LiDAR engine.

use nalgebra::{Matrix3, Vector3};
use robot_perception_core::{BBox2D, ClassLabel, RigidTransform3D, Timestamp};
use robot_perception_engine::engine::{EngineConfig, TrackingMode};
use robot_perception_engine::geometry::{
    Calibration, CameraIntrinsics, PoseTrack, ProjectionRejection,
};
use robot_perception_engine::inject::{self, InjectionConfig, SensorKind};
use robot_perception_engine::input::{CameraDetection, LidarDetection};
use robot_perception_engine::kitti::{camera_batch, lidar_batch};
use robot_perception_engine::reorder::{AsyncReorderBuffer, IngestOutcome, ReorderConfig};
use robot_perception_engine::{fixture, replay};

fn rotation_camera_from_velo() -> Matrix3<f64> {
    Matrix3::new(0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0)
}

fn test_calibration() -> Calibration {
    let rc = rotation_camera_from_velo();
    Calibration {
        tracking_frame: "world".into(),
        lidar_frame: "velodyne".into(),
        camera_frame: robot_perception_engine::kitti::KITTI_CAMERA_FRAME.into(),
        lidar_to_reference: RigidTransform3D::identity(),
        camera_to_reference: RigidTransform3D::new(rc.transpose(), Vector3::zeros()).unwrap(),
        intrinsics: CameraIntrinsics {
            fx: 100.0,
            fy: 100.0,
            cx: 50.0,
            cy: 50.0,
            skew: 0.0,
            image_width: 100,
            image_height: 100,
        },
        near_plane: 0.1,
    }
}

fn shape() -> robot_perception_engine::Box3DShape {
    robot_perception_engine::Box3DShape::axis_aligned(robot_perception_engine::BoxDimensions {
        height: 1.0,
        width: 1.0,
        length: 1.0,
    })
    .unwrap()
}

fn lidar_detection(position: Vector3<f64>, class: Option<u32>) -> LidarDetection {
    LidarDetection {
        position,
        covariance: Matrix3::identity() * 0.01,
        class_label: class.map(ClassLabel::new),
        score: 0.9,
        shape: Some(shape()),
        appearance: None,
        velocity: None,
    }
}

fn camera_detection(bbox: [f64; 4], class: Option<u32>, score: f64, id: u64) -> CameraDetection {
    CameraDetection {
        detection_id: id,
        bbox: BBox2D::from_corners(bbox[0], bbox[1], bbox[2], bbox[3]),
        class_label: class.map(ClassLabel::new),
        score,
        appearance: None,
    }
}

/// Calibration with the camera frame equal to the tracking frame but oriented
/// so that `+x` in the tracking frame looks into the camera.
fn projection_calibration() -> Calibration {
    test_calibration()
}

#[test]
fn known_point_projects_to_expected_pixel() {
    let calibration = projection_calibration();
    let rc = rotation_camera_from_velo();
    let point_camera = rc * Vector3::new(10.0, 0.0, 0.0);
    let pixel = calibration.intrinsics.project(&point_camera).unwrap();
    assert!((pixel.x - 50.0).abs() < 1e-9);
    assert!((pixel.y - 50.0).abs() < 1e-9);
}

#[test]
fn projection_rejections_are_explicit() {
    let calibration = projection_calibration();
    let rc = rotation_camera_from_velo();
    let corners = |center: Vector3<f64>| {
        let mut out = [Vector3::zeros(); 8];
        for (i, offset) in shape().corner_offsets.iter().enumerate() {
            out[i] = rc * (center + offset);
        }
        out
    };
    // Behind the camera.
    let behind = robot_perception_engine::geometry::project_box_corners(
        &calibration.intrinsics,
        calibration.near_plane,
        &corners(Vector3::new(-10.0, 0.0, 0.0)),
    );
    assert_eq!(behind.unwrap_err(), ProjectionRejection::BehindCamera);
    // Straddling the near plane.
    let straddle = robot_perception_engine::geometry::project_box_corners(
        &calibration.intrinsics,
        calibration.near_plane,
        &corners(Vector3::new(0.0, 0.0, 0.0)),
    );
    assert_eq!(
        straddle.unwrap_err(),
        ProjectionRejection::StraddlesNearPlane
    );
    // Far outside the image.
    let out_of_view = robot_perception_engine::geometry::project_box_corners(
        &calibration.intrinsics,
        calibration.near_plane,
        &corners(Vector3::new(10.0, 500.0, 0.0)),
    );
    assert_eq!(out_of_view.unwrap_err(), ProjectionRejection::OutOfView);
}

#[test]
fn reversed_transform_direction_is_detected() {
    // Using the inverse (wrong) direction places the object behind the camera.
    let correct = projection_calibration();
    let mut reversed = correct.clone();
    reversed.camera_to_reference =
        RigidTransform3D::new(rotation_camera_from_velo(), Vector3::zeros()).unwrap();
    let rc = rotation_camera_from_velo();
    let mut corners_correct = [Vector3::zeros(); 8];
    let mut corners_reversed = [Vector3::zeros(); 8];
    for (i, offset) in shape().corner_offsets.iter().enumerate() {
        let world = Vector3::new(10.0, 0.0, 0.0) + offset;
        corners_correct[i] =
            robot_perception_engine::geometry::inverse(&correct.camera_to_reference)
                .transform_position(&world);
        corners_reversed[i] =
            robot_perception_engine::geometry::inverse(&reversed.camera_to_reference)
                .transform_position(&world);
    }
    let correct_projection = robot_perception_engine::geometry::project_box_corners(
        &correct.intrinsics,
        correct.near_plane,
        &corners_correct,
    );
    let reversed_projection = robot_perception_engine::geometry::project_box_corners(
        &reversed.intrinsics,
        reversed.near_plane,
        &corners_reversed,
    );
    assert!(correct_projection.is_ok());
    assert!(
        reversed_projection.is_err(),
        "the reversed transform direction must not produce a valid projection"
    );
    let _ = rc;
}

fn moving_pose_track() -> PoseTrack {
    let samples = (0..5)
        .map(|i| {
            let t = i as i64 * 100_000_000;
            let pose = RigidTransform3D::new(Matrix3::identity(), Vector3::new(i as f64, 0.0, 0.0))
                .unwrap();
            (Timestamp::from_nanos(t), pose)
        })
        .collect();
    PoseTrack::new(samples, 200_000_000).unwrap()
}

#[test]
fn moving_sensor_uses_pose_at_observation_time() {
    // With ego poses, the same sensor-frame point maps to different world
    // points at different times.
    let config = EngineConfig {
        tracker: robot_perception_core::Cartesian3DTrackerConfig {
            gate_squared_mahalanobis: 100.0,
            ..robot_perception_core::Cartesian3DTrackerConfig::default()
        },
        ..EngineConfig::default()
    };
    let calibration = projection_calibration();
    let mut engine = robot_perception_engine::CameraAssistedLidarEngine::new(
        config,
        calibration,
        Some(moving_pose_track()),
    )
    .unwrap();
    // A point fixed in the sensor frame at (10,0,0) at t=0 -> world (10,0,0).
    engine.ingest(
        lidar_batch(
            1,
            0,
            Timestamp::from_nanos(0),
            vec![lidar_detection(Vector3::new(10.0, 0.0, 0.0), Some(1))],
        ),
        Timestamp::from_nanos(0),
    );
    engine.poll(Timestamp::from_nanos(i64::MAX)).unwrap();
    // At t=100ms the ego has moved 1m, so the same sensor point is world (11,0,0).
    engine.ingest(
        lidar_batch(
            1,
            1,
            Timestamp::from_nanos(100_000_000),
            vec![lidar_detection(Vector3::new(10.0, 0.0, 0.0), Some(1))],
        ),
        Timestamp::from_nanos(100_000_000),
    );
    engine.poll(Timestamp::from_nanos(i64::MAX)).unwrap();
    engine.flush().unwrap();
    let last = engine.lidar_frames().last().unwrap();
    let track = last.tracks.iter().find(|t| t.track_id == 1).unwrap();
    assert!((track.position[0] - 11.0).abs() < 0.5);
}

#[test]
fn missing_pose_skips_batch_without_state_change() {
    let config = EngineConfig {
        mode: TrackingMode::CameraAssociated,
        ..EngineConfig::default()
    };
    let mut engine = robot_perception_engine::CameraAssistedLidarEngine::new(
        config,
        projection_calibration(),
        Some(moving_pose_track()),
    )
    .unwrap();
    // t=1s is outside the pose range: no extrapolation, batch is skipped.
    engine.ingest(
        lidar_batch(
            1,
            0,
            Timestamp::from_nanos(1_000_000_000),
            vec![lidar_detection(Vector3::new(10.0, 0.0, 0.0), Some(1))],
        ),
        Timestamp::from_nanos(1_000_000_000),
    );
    engine.poll(Timestamp::from_nanos(1_000_000_000)).unwrap();
    engine.flush().unwrap();
    assert_eq!(engine.lidar_frames().len(), 0);
    assert_eq!(engine.counters().engine.transform_unavailable, 1);
}

#[test]
fn confidence_is_a_moving_average_of_detection_log_odds() {
    let mut engine = robot_perception_engine::CameraAssistedLidarEngine::new(
        EngineConfig {
            mode: TrackingMode::LidarOnly,
            ..EngineConfig::default()
        },
        test_calibration(),
        None,
    )
    .unwrap();
    for (k, score) in [0.5, 0.5, 0.95, 0.95].into_iter().enumerate() {
        let t = Timestamp::from_nanos(k as i64 * 100_000_000);
        let detection = LidarDetection {
            score,
            ..lidar_detection(Vector3::new(10.0, 0.0, 0.0), None)
        };
        engine.ingest(lidar_batch(1, k as u64, t, vec![detection]), t);
    }
    engine.flush().unwrap();
    let confidence: Vec<f64> = engine
        .lidar_frames()
        .iter()
        .map(|frame| frame.tracks[0].confidence.unwrap())
        .collect();
    // log-odds 0, 0, ln 19, ln 19 averaged with weight 0.3
    let strong = 19f64.ln();
    let c2 = 0.3 * strong;
    let c3 = c2 + 0.3 * (strong - c2);
    let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
    for (got, want) in confidence.iter().zip([0.5, 0.5, sigmoid(c2), sigmoid(c3)]) {
        assert!((got - want).abs() < 1e-9, "{confidence:?}");
    }
    assert_eq!(
        engine.lidar_frames()[3].tracks[0].track_id,
        engine.lidar_frames()[0].tracks[0].track_id
    );
}

#[test]
fn camera_miss_does_not_drop_track() {
    let calibration = projection_calibration();
    let mut engine = robot_perception_engine::CameraAssistedLidarEngine::new(
        EngineConfig {
            mode: TrackingMode::CameraAssociated,
            ..EngineConfig::default()
        },
        calibration,
        None,
    )
    .unwrap();
    engine.ingest(
        lidar_batch(
            1,
            0,
            Timestamp::from_nanos(0),
            vec![lidar_detection(Vector3::new(10.0, 0.0, 0.0), Some(1))],
        ),
        Timestamp::from_nanos(0),
    );
    engine.poll(Timestamp::from_nanos(i64::MAX)).unwrap();
    let before = engine.lidar_frames().last().unwrap().tracks.len();
    // Empty camera batch (object out of the camera's view).
    engine.ingest(
        camera_batch(2, 0, Timestamp::from_nanos(0), vec![]),
        Timestamp::from_nanos(0),
    );
    engine.poll(Timestamp::from_nanos(i64::MAX)).unwrap();
    engine.flush().unwrap();
    assert_eq!(before, 1);
    assert_eq!(engine.lidar_frames().last().unwrap().tracks.len(), 1);
}

#[test]
fn camera_support_does_not_shrink_position_covariance() {
    let calibration = projection_calibration();
    let mut engine = robot_perception_engine::CameraAssistedLidarEngine::new(
        EngineConfig {
            mode: TrackingMode::CameraAssociated,
            ..EngineConfig::default()
        },
        calibration,
        None,
    )
    .unwrap();
    engine.ingest(
        lidar_batch(
            1,
            0,
            Timestamp::from_nanos(0),
            vec![lidar_detection(Vector3::new(10.0, 0.0, 0.0), Some(1))],
        ),
        Timestamp::from_nanos(0),
    );
    engine.poll(Timestamp::from_nanos(i64::MAX)).unwrap();
    let before = engine.lidar_frames().last().unwrap().tracks[0]
        .covariance
        .clone();
    // Camera detection that matches the projected track.
    engine.ingest(
        camera_batch(
            2,
            0,
            Timestamp::from_nanos(0),
            vec![camera_detection([40.0, 40.0, 60.0, 60.0], Some(1), 0.9, 0)],
        ),
        Timestamp::from_nanos(0),
    );
    engine.poll(Timestamp::from_nanos(i64::MAX)).unwrap();
    assert_eq!(engine.counters().engine.camera_matches, 1);
    // No new LiDAR frame, so the last spatial covariance is unchanged.
    let after = engine.lidar_frames().last().unwrap().tracks[0]
        .covariance
        .clone();
    assert_eq!(before, after);
}

#[test]
fn lidar_only_and_camera_associated_states_match() {
    let calibration = projection_calibration();
    let inputs: Vec<_> = (0..5)
        .flat_map(|i| {
            let t = Timestamp::from_nanos(i * 100_000_000);
            let position = Vector3::new(10.0 + i as f64, 0.0, 0.0);
            vec![
                (
                    lidar_batch(1, i as u64, t, vec![lidar_detection(position, Some(1))]),
                    t,
                ),
                (
                    camera_batch(
                        2,
                        i as u64,
                        t,
                        vec![camera_detection(
                            [40.0, 40.0, 60.0, 60.0],
                            Some(1),
                            0.9,
                            i as u64,
                        )],
                    ),
                    t,
                ),
            ]
        })
        .collect();

    let run = |mode| {
        let config = EngineConfig {
            mode,
            ..EngineConfig::default()
        };
        replay::run(calibration.clone(), None, config, &inputs).unwrap()
    };
    let lidar_only = run(TrackingMode::LidarOnly);
    let associated = run(TrackingMode::CameraAssociated);
    let a = lidar_only.lidar_frames().last().unwrap();
    let b = associated.lidar_frames().last().unwrap();
    assert_eq!(a.tracks.len(), b.tracks.len());
    for (ta, tb) in a.tracks.iter().zip(b.tracks.iter()) {
        assert_eq!(ta.track_id, tb.track_id);
        for k in 0..3 {
            assert!((ta.position[k] - tb.position[k]).abs() < 1e-9);
            assert!((ta.covariance[k * 6 + k] - tb.covariance[k * 6 + k]).abs() < 1e-9);
        }
    }
}

#[test]
fn reorder_buffer_handles_late_duplicate_overflow_timeout_and_flush() {
    let mut buffer = AsyncReorderBuffer::new(ReorderConfig {
        window_ns: 100,
        max_hold_ns: 1_000,
        capacity: 2,
    })
    .unwrap();
    let t = |ns| Timestamp::from_nanos(ns);
    // Accept two batches, then overflow.
    assert_eq!(
        buffer.ingest(lidar_batch(1, 0, t(100), vec![]), t(100)),
        IngestOutcome::Queued
    );
    assert_eq!(
        buffer.ingest(lidar_batch(1, 1, t(200), vec![]), t(100)),
        IngestOutcome::Queued
    );
    assert_eq!(
        buffer.ingest(lidar_batch(1, 2, t(300), vec![]), t(100)),
        IngestOutcome::Overflow
    );
    // Poll with a large arrival time releases via the hold timeout.
    let released = buffer.poll(t(2_000));
    assert!(released.len() >= 2);
    // A duplicate of an already seen sequence is rejected.
    assert_eq!(
        buffer.ingest(lidar_batch(1, 0, t(100), vec![]), t(2_000)),
        IngestOutcome::Duplicate
    );
    // A late batch (older than the last released event time) is rejected.
    assert_eq!(
        buffer.ingest(lidar_batch(1, 9, t(50), vec![]), t(2_000)),
        IngestOutcome::Late
    );
    // Flush releases the rest deterministically.
    buffer.ingest(lidar_batch(1, 3, t(500), vec![]), t(2_000));
    let flushed = buffer.flush();
    assert_eq!(flushed.len(), 1);
    assert_eq!(buffer.counters().late, 1);
    assert_eq!(buffer.counters().duplicate, 1);
    assert_eq!(buffer.counters().overflow, 1);
}

#[test]
fn same_time_processing_prefers_lidar_before_camera() {
    let mut buffer = AsyncReorderBuffer::new(ReorderConfig {
        window_ns: 0,
        max_hold_ns: 1_000,
        capacity: 16,
    })
    .unwrap();
    let t = Timestamp::from_nanos(100);
    // Camera ingested first, LiDAR second, same event time.
    buffer.ingest(camera_batch(2, 0, t, vec![]), Timestamp::from_nanos(100));
    buffer.ingest(lidar_batch(1, 0, t, vec![]), Timestamp::from_nanos(100));
    let released = buffer.poll(Timestamp::from_nanos(1_000));
    assert_eq!(released.len(), 2);
    assert!(released[0].is_lidar(), "LiDAR must be released first");
}

#[test]
fn injection_duplicates_and_pauses() {
    let t = |ns| Timestamp::from_nanos(ns);
    let inputs = vec![
        (lidar_batch(1, 0, t(0), vec![]), t(0)),
        (camera_batch(2, 0, t(0), vec![]), t(0)),
        (lidar_batch(1, 1, t(100), vec![]), t(100)),
    ];
    let config = InjectionConfig {
        duplicate_every: 2,
        pause_sensor: Some(SensorKind::Camera),
        pause_start_ns: 0,
        pause_end_ns: 0,
        ..InjectionConfig::default()
    };
    let injected = inject::apply(&inputs, &config);
    // Camera at t=0 is paused (dropped); lidar seq 0 is duplicated.
    assert!(injected.iter().all(|(batch, _)| batch.is_lidar()));
    assert_eq!(injected.len(), 3);
}

#[test]
fn fixture_replay_is_deterministic() {
    let calibration = projection_calibration();
    let run = || {
        let data = fixture::generate(7).unwrap();
        let calibration = fixture::fixture_calibration(&data.setup).unwrap();
        let inputs: Vec<_> = data
            .inputs
            .iter()
            .cloned()
            .map(|record| record.into_batch().unwrap())
            .collect();
        let config = EngineConfig {
            mode: TrackingMode::CameraAssisted,
            ..EngineConfig::default()
        };
        replay::run(calibration, None, config, &inputs).unwrap()
    };
    let _ = calibration;
    let a = run();
    let b = run();
    assert_eq!(a.lidar_frames().len(), b.lidar_frames().len());
    assert_eq!(
        a.lidar_frames().last().unwrap().tracks,
        b.lidar_frames().last().unwrap().tracks
    );
}

#[test]
fn class_prior_is_applied_only_in_camera_assisted_mode() {
    let calibration = projection_calibration();
    // Build a track with a known class prior via three matching camera frames,
    // then present two LiDAR detections with different classes at equal
    // distance from the prediction.
    let build_inputs = || {
        let t0 = Timestamp::from_nanos(0);
        let mut inputs: Vec<_> = vec![(
            lidar_batch(
                1,
                0,
                t0,
                vec![lidar_detection(Vector3::new(10.0, 0.0, 0.0), None)],
            ),
            t0,
        )];
        for i in 0..3u64 {
            let t = Timestamp::from_nanos(100_000_000 + i as i64 * 100_000_000);
            inputs.push((
                camera_batch(
                    2,
                    i,
                    t,
                    vec![camera_detection([40.0, 40.0, 60.0, 60.0], Some(1), 0.9, i)],
                ),
                t,
            ));
        }
        // Ambiguous LiDAR batch: two detections around the prediction at
        // x=10, the one of the other class a little nearer.
        let t2 = Timestamp::from_nanos(500_000_000);
        inputs.push((
            lidar_batch(
                3,
                0,
                t2,
                vec![
                    lidar_detection(Vector3::new(9.9, 0.0, 0.0), Some(1)),
                    lidar_detection(Vector3::new(10.09, 0.0, 0.0), Some(2)),
                ],
            ),
            t2,
        ));
        inputs
    };

    let run = |mode| {
        let config = EngineConfig {
            mode,
            tracker: robot_perception_core::Cartesian3DTrackerConfig {
                class_prior_penalty: 50.0,
                ..robot_perception_core::Cartesian3DTrackerConfig::default()
            },
            ..EngineConfig::default()
        };
        let engine = replay::run(calibration.clone(), None, config, &build_inputs()).unwrap();
        engine.lidar_frames().to_vec()
    };

    let associated = run(TrackingMode::CameraAssociated);
    let assisted = run(TrackingMode::CameraAssisted);
    let assoc_last = associated.last().unwrap();
    let assist_last = assisted.last().unwrap();
    let assoc_track = assoc_last.tracks.iter().find(|t| t.track_id == 1).unwrap();
    let assist_track = assist_last.tracks.iter().find(|t| t.track_id == 1).unwrap();
    // Without the prior the conflict resolves spatially; with the class-1
    // prior the class-1 detection is preferred.
    assert_eq!(assist_track.class_label, Some(1));
    // The two modes must not always produce the same decision for this input.
    assert!(
        assoc_track.class_label != assist_track.class_label
            || assoc_last.associations != assist_last.associations,
        "camera-assisted mode should influence the ambiguous association"
    );
}

#[test]
fn ground_truth_types_are_not_part_of_the_engine_api() {
    // Compile-time-ish check: the engine only accepts sensor batches. Ground
    // truth is only consumed by `evaluate_mode`.
    let _truth: fn() -> Vec<robot_perception_engine::GroundTruthFrame> = Vec::new;
    let _ = BBox2D::from_corners(0.0, 0.0, 1.0, 1.0);
}

#[test]
fn pose_interpolation_tolerates_quaternion_round_off() {
    // Two consecutive ANYmal odometry poses (GrandTour ETH-2) for which
    // nalgebra's matrix-to-quaternion conversion is ~1e-9 off unit norm.
    let a = robot_perception_engine::geometry::rigid_from_row_major_3x4(&[
        0.057033789423095005,
        -0.9976222255424496,
        0.0386916265847297,
        212.23496032753766,
        0.9983485693585292,
        0.056722675096575914,
        -0.009092424850756928,
        18.723403884330317,
        0.006876112551465939,
        0.03914630549130271,
        0.999209830737549,
        11.38204340007836,
    ])
    .unwrap();
    let b = robot_perception_engine::geometry::rigid_from_row_major_3x4(&[
        0.057326996194461355,
        -0.9976248170416008,
        0.03818821716227578,
        212.23314465539505,
        0.9983332253902616,
        0.05702850509836954,
        -0.008861189994730146,
        18.72550315854963,
        0.006662326110127036,
        0.03863255141662481,
        0.9992312742212608,
        11.38358516927335,
    ])
    .unwrap();
    let track = PoseTrack::new(
        vec![
            (Timestamp::from_nanos(1_727_776_473_248_179_200), a),
            (Timestamp::from_nanos(1_727_776_473_298_179_072), b),
        ],
        200_000_000,
    )
    .unwrap();
    for offset in [0, 1, 12_500_000, 25_000_000, 49_999_871] {
        let pose = track
            .pose_at(Timestamp::from_nanos(1_727_776_473_248_179_200 + offset))
            .unwrap();
        assert!((pose.rotation().determinant() - 1.0).abs() < 1e-12);
    }
}

/// A stationary sensor whose given poses jitter (up to 1 degree and 0.2 m
/// from scan 5 on); five static landmarks and one standing person.
fn jittered_scans(pose_correction: bool) -> Vec<Vec<f64>> {
    use robot_perception_engine::input::{EngineBatch, LidarBatch};
    let jitter = |k: i64| -> (f64, f64) {
        if k < 5 {
            (0.0, 0.0)
        } else if k % 2 == 0 {
            (1f64.to_radians(), 0.2)
        } else {
            (-0.5f64.to_radians(), -0.1)
        }
    };
    let samples = (0..12)
        .map(|k| {
            let (yaw, dx) = jitter(k);
            let (s, c) = yaw.sin_cos();
            let pose = RigidTransform3D::new(
                Matrix3::new(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0),
                Vector3::new(dx, 0.0, 0.0),
            )
            .unwrap();
            (Timestamp::from_nanos(k * 100_000_000), pose)
        })
        .collect();
    let config = EngineConfig {
        mode: TrackingMode::LidarOnly,
        pose_correction: pose_correction.then(robot_perception_engine::LandmarkConfig::default),
        ..EngineConfig::default()
    };
    let mut engine = robot_perception_engine::CameraAssistedLidarEngine::new(
        config,
        test_calibration(),
        Some(PoseTrack::new(samples, 200_000_000).unwrap()),
    )
    .unwrap();
    let landmarks = vec![
        Vector3::new(5.0, 0.0, 0.0),
        Vector3::new(0.0, 7.0, 0.0),
        Vector3::new(-6.0, -2.0, 0.0),
        Vector3::new(3.0, -8.0, 0.0),
        Vector3::new(-4.0, 9.0, 0.0),
    ];
    for k in 0..12 {
        let t = Timestamp::from_nanos(k * 100_000_000);
        let batch = LidarBatch {
            sensor_id: robot_perception_core::SensorId::new(1),
            sequence: k as u64,
            event_time: t,
            frame_id: "velodyne".into(),
            detections: vec![lidar_detection(Vector3::new(8.0, 2.0, 0.0), Some(2))],
            landmarks: landmarks.clone(),
            sensor_pose: None,
        };
        engine.ingest(EngineBatch::Lidar(batch), t);
    }
    engine.flush().unwrap();
    for frame in engine.lidar_frames() {
        assert_eq!(frame.pose_correction.is_some(), pose_correction);
    }
    engine
        .lidar_frames()
        .iter()
        .map(|frame| frame.observations[0].clone())
        .collect()
}

#[test]
fn landmarks_remove_pose_jitter_from_observations() {
    let spread = |observations: &[Vec<f64>]| {
        observations
            .iter()
            .map(|p| (p[0] - observations[0][0]).hypot(p[1] - observations[0][1]))
            .fold(0.0, f64::max)
    };
    assert!(spread(&jittered_scans(false)) > 0.2);
    assert!(spread(&jittered_scans(true)) < 0.01);
}

mod operations {
    use super::*;
    use robot_perception_engine::{CameraAssistedLidarEngine, HealthStatus, LidarFrameOutput};

    fn engine() -> CameraAssistedLidarEngine {
        let config = EngineConfig {
            mode: TrackingMode::LidarOnly,
            reorder: ReorderConfig {
                window_ns: 0,
                ..ReorderConfig::default()
            },
            ..EngineConfig::default()
        };
        CameraAssistedLidarEngine::new(config, test_calibration(), None).unwrap()
    }

    /// Feeds scan `sequence` at `ms` milliseconds with people at `xs`, moved
    /// by 1 mm in every other scan: exactly repeated detections are a fault.
    fn feed(engine: &mut CameraAssistedLidarEngine, sequence: u64, ms: i64, xs: &[f64]) {
        let t = Timestamp::from_nanos(ms * 1_000_000);
        let detections = xs
            .iter()
            .map(|&x| x + 0.001 * (sequence % 2) as f64)
            .map(|x| lidar_detection(Vector3::new(x, 0.0, 0.0), Some(1)))
            .collect();
        engine.ingest(lidar_batch(1, sequence, t, detections), t);
        engine.poll(t).unwrap();
    }

    #[test]
    fn an_invalid_batch_is_skipped_and_reported_and_tracking_continues() {
        let mut engine = engine();
        for k in 0..5 {
            feed(&mut engine, k, k as i64 * 100, &[5.0, 10.0]);
        }
        // A detection with a non-positive-definite covariance.
        let t = Timestamp::from_nanos(500_000_000);
        let mut bad = lidar_detection(Vector3::new(5.0, 0.0, 0.0), Some(1));
        bad.covariance = Matrix3::zeros();
        engine.ingest(lidar_batch(1, 5, t, vec![bad]), t);
        assert!(engine.poll(t).is_ok());
        feed(&mut engine, 6, 600, &[5.0, 10.0]);

        let frames = engine.take_lidar_frames();
        assert_eq!(
            frames.len(),
            6,
            "the bad scan has no frame, the next one does"
        );
        let last = frames.last().unwrap();
        let health = last.health.as_ref().unwrap();
        assert_eq!(health.status, HealthStatus::Degraded);
        assert!(health.faults.contains(&"batch_rejected".to_string()));
        assert_eq!(health.events.rejected_batches, 1);
        assert_eq!(last.tracks.len(), 2);
        assert!(last.tracks.iter().all(|t| t.lifecycle == "confirmed"));
        let codes: Vec<_> = engine.take_diagnostics().iter().map(|e| e.code).collect();
        assert!(codes.contains(&"core_rejected"));
        // The next scan is healthy again.
        feed(&mut engine, 7, 700, &[5.0, 10.0]);
        let frames = engine.take_lidar_frames();
        assert_eq!(frames[0].health.as_ref().unwrap().status, HealthStatus::Ok);
    }

    #[test]
    fn a_backward_time_jump_restarts_tracking_with_new_ids() {
        let mut engine = engine();
        for k in 0..30 {
            feed(&mut engine, k, 10_000 + k as i64 * 100, &[5.0]);
        }
        let before = engine.take_lidar_frames();
        let old_id = before.last().unwrap().tracks[0].track_id;
        // The log restarts from 0 s with sequence numbers from 0.
        for k in 0..5 {
            feed(&mut engine, k, k as i64 * 100, &[5.0]);
        }
        let after = engine.take_lidar_frames();
        assert_eq!(engine.epoch(), 1);
        assert_eq!(after.len(), 5, "every scan of the new timeline is tracked");
        let first = after[0].health.as_ref().unwrap();
        assert!(first.faults.contains(&"timeline_reset".to_string()));
        assert_eq!(first.epoch, 1);
        let last = after.last().unwrap();
        assert_eq!(last.tracks.len(), 1);
        assert!(last.tracks[0].track_id > old_id, "ids are never reused");
        assert_eq!(last.tracks[0].lifecycle, "confirmed");
        assert_eq!(last.epoch(), 1);
    }

    /// 60 s ahead with the arrival as usual, or 60 s back.
    #[test]
    fn one_wrong_time_stamp_costs_only_its_scan() {
        for shift_ms in [60_000, -60_000] {
            let mut engine = engine();
            for k in 0..30i64 {
                let event = 100_000 + k * 100 + if k == 20 { shift_ms } else { 0 };
                let t = Timestamp::from_nanos((100_000 + k * 100) * 1_000_000);
                let x = 5.0 + 0.001 * (k % 2) as f64;
                let detections = vec![lidar_detection(Vector3::new(x, 0.0, 0.0), Some(1))];
                let event = Timestamp::from_nanos(event * 1_000_000);
                engine.ingest(lidar_batch(1, k as u64, event, detections), t);
                engine.poll(t).unwrap();
            }
            let frames = engine.take_lidar_frames();
            assert_eq!(frames.len(), 29, "shift {shift_ms}");
            assert_eq!(engine.epoch(), 0);
            let health = frames[20].health.as_ref().unwrap();
            assert_eq!(health.faults, vec!["time_outlier".to_string()]);
            let ids: std::collections::BTreeSet<u64> = frames
                .iter()
                .flat_map(|f| f.tracks.iter().map(|t| t.track_id))
                .collect();
            assert_eq!(ids.len(), 1);
        }
    }

    #[test]
    fn a_clock_that_stays_ahead_is_accepted_with_the_second_scan() {
        let mut engine = engine();
        for k in 0..30i64 {
            let t = Timestamp::from_nanos((100_000 + k * 100) * 1_000_000);
            let ahead = if k >= 20 { 60_000 } else { 0 };
            let event = Timestamp::from_nanos((100_000 + k * 100 + ahead) * 1_000_000);
            let x = 5.0 + 0.001 * (k % 2) as f64;
            let detections = vec![lidar_detection(Vector3::new(x, 0.0, 0.0), Some(1))];
            engine.ingest(lidar_batch(1, k as u64, event, detections), t);
            engine.poll(t).unwrap();
        }
        assert_eq!(engine.take_lidar_frames().len(), 30, "no scan is lost");
        assert_eq!(engine.epoch(), 0);
    }

    /// The robot drives at 1 m/s past two people, one standing and one
    /// walking; at scan 20 its pose jumps by 3 m and 20 degrees.
    fn pose_jump_frames(follow: bool, jump: bool) -> (Vec<LidarFrameOutput>, PoseTrack) {
        let pose = |k: i64| {
            let own =
                RigidTransform3D::new(Matrix3::identity(), Vector3::new(0.1 * k as f64, 0.0, 0.0))
                    .unwrap();
            let turn = nalgebra::Rotation3::from_euler_angles(0.0, 0.0, 20f64.to_radians());
            let step = RigidTransform3D::new(*turn.matrix(), Vector3::new(3.0, 0.0, 0.0)).unwrap();
            if jump && k >= 20 {
                robot_perception_engine::compose(&step, &own)
            } else {
                own
            }
        };
        let time = |k: i64| Timestamp::from_nanos(k * 100_000_000);
        let poses =
            PoseTrack::new((0..40).map(|k| (time(k), pose(k))).collect(), 200_000_000).unwrap();
        let config = EngineConfig {
            mode: TrackingMode::LidarOnly,
            follow_pose_jumps: follow,
            ..EngineConfig::default()
        };
        let mut engine =
            CameraAssistedLidarEngine::new(config, projection_calibration(), Some(poses.clone()))
                .unwrap();
        for k in 0..40i64 {
            let s = 0.1 * k as f64;
            let detections = [(8.0 - s, 3.0), (8.0 - s, -3.0 + s)]
                .map(|(x, y)| lidar_detection(Vector3::new(x, y, 0.0), Some(1)));
            engine.ingest(
                lidar_batch(1, k as u64, time(k), detections.into()),
                time(k),
            );
        }
        engine.flush().unwrap();
        (engine.take_lidar_frames(), poses)
    }

    /// Six people stand around a robot that starts to turn at scan 20; its
    /// heading lags 7 degrees behind for 4 scans.
    fn lagging_heading_frames(follow: bool) -> Vec<LidarFrameOutput> {
        let turned = |degrees: f64| {
            let turn = nalgebra::Rotation3::from_euler_angles(0.0, 0.0, degrees.to_radians());
            RigidTransform3D::new(*turn.matrix(), Vector3::zeros()).unwrap()
        };
        let time = |k: i64| Timestamp::from_nanos(k * 100_000_000);
        let real = |k: i64| 7.0 * (k - 19).max(0) as f64;
        let given = |k: i64| real(k) - if (20..24).contains(&k) { 7.0 } else { 0.0 };
        let poses = (0..40).map(|k| (time(k), turned(given(k)))).collect();
        let config = EngineConfig {
            mode: TrackingMode::LidarOnly,
            follow_heading_errors: follow,
            ..EngineConfig::default()
        };
        let mut engine = CameraAssistedLidarEngine::new(
            config,
            projection_calibration(),
            Some(PoseTrack::new(poses, 200_000_000).unwrap()),
        )
        .unwrap();
        for k in 0..40i64 {
            let seen_from = robot_perception_engine::inverse(&turned(real(k)));
            let detections = [
                (14.0, 2.0),
                (16.0, -7.0),
                (-15.0, 9.0),
                (3.0, 18.0),
                (-17.0, -4.0),
                (5.0, -15.0),
            ]
            .map(|(x, y)| {
                lidar_detection(
                    seen_from.transform_position(&Vector3::new(x, y, 0.0)),
                    Some(1),
                )
            });
            engine.ingest(
                lidar_batch(1, k as u64, time(k), detections.into()),
                time(k),
            );
        }
        engine.flush().unwrap();
        engine.take_lidar_frames()
    }

    #[test]
    fn people_keep_their_ids_when_the_heading_lags() {
        let frames = lagging_heading_frames(true);
        assert_eq!(ids(&frames[19]), ids(&frames[39]));
        for (k, frame) in frames.iter().enumerate() {
            // Off at scan 20, right again at scan 24.
            assert_eq!(frame.heading_shift.is_some(), k == 20 || k == 24, "{k}");
            assert!(frame.pose_jump_shift.is_none());
            if k > 10 {
                assert_eq!(frame.tracks.len(), 6, "scan {k}");
            }
        }
        // Without it, the ids are lost.
        let left = lagging_heading_frames(false);
        assert!(left.iter().all(|f| f.heading_shift.is_none()));
        assert_ne!(ids(&left[19]), ids(&left[39]));
    }

    /// Six people stand around a robot that keeps turning left and right; its
    /// poses are 150 ms late until scan `until`. Largest distance of a track
    /// from its person within the last 100 scans before scan `at`.
    fn late_pose_run(follow: bool, until: i64, at: usize) -> (f64, Vec<LidarFrameOutput>) {
        let turned = |t: f64| {
            let turn = nalgebra::Rotation3::from_euler_angles(0.0, 0.0, 0.8 * (1.3 * t).sin());
            RigidTransform3D::new(*turn.matrix(), Vector3::zeros()).unwrap()
        };
        let time = |k: i64| Timestamp::from_nanos(k * 100_000_000);
        let late = |k: i64| if k < until { 0.15 } else { 0.0 };
        let poses = (0..800)
            .map(|k| (time(k), turned(0.1 * k as f64 - late(k))))
            .collect();
        let config = EngineConfig {
            mode: TrackingMode::LidarOnly,
            follow_heading_errors: false,
            follow_pose_delay: follow,
            ..EngineConfig::default()
        };
        let mut engine = CameraAssistedLidarEngine::new(
            config,
            projection_calibration(),
            Some(PoseTrack::new(poses, 200_000_000).unwrap()),
        )
        .unwrap();
        let people = [
            (4.0, 1.0),
            (5.0, -3.0),
            (-4.0, 3.0),
            (1.0, 5.0),
            (-5.0, -2.0),
            (2.0, -5.0),
        ];
        for k in 0..800i64 {
            let seen_from = robot_perception_engine::inverse(&turned(0.1 * k as f64));
            let detections = people.map(|(x, y)| {
                lidar_detection(
                    seen_from.transform_position(&Vector3::new(x, y, 0.0)),
                    Some(1),
                )
            });
            engine.ingest(
                lidar_batch(1, k as u64, time(k), detections.into()),
                time(k),
            );
        }
        engine.flush().unwrap();
        let frames = engine.take_lidar_frames();
        let off = frames[at - 100..at]
            .iter()
            .flat_map(|f| &f.tracks)
            .map(|t| {
                people
                    .iter()
                    .map(|(x, y)| (t.position[0] - x).hypot(t.position[1] - y))
                    .fold(f64::INFINITY, f64::min)
            })
            .fold(0.0, f64::max);
        (off, frames)
    }

    #[test]
    fn late_poses_are_corrected_on_request() {
        let corrected = |f: &LidarFrameOutput| f.health.as_ref().unwrap().pose_delay_corrected_ms;
        let (off, frames) = late_pose_run(true, 800, 800);
        let applied = corrected(&frames[799]).unwrap();
        assert!((applied - 150.0).abs() < 15.0, "{applied}");
        assert!(frames[799].pose_correction.is_some());
        // The poses are still late, and that is still reported.
        let health = frames[799].health.as_ref().unwrap();
        assert!(health.faults.iter().any(|f| f == "pose_delay"));
        let (left, frames) = late_pose_run(false, 800, 800);
        assert!(off < 0.4 * left, "{off} {left}");
        assert!(frames
            .iter()
            .all(|f| corrected(f).is_none() && f.pose_correction.is_none()));
    }

    #[test]
    fn the_correction_of_late_poses_ends_with_the_delay() {
        let (_, frames) = late_pose_run(true, 500, 800);
        let corrected = |k: usize| frames[k].health.as_ref().unwrap().pose_delay_corrected_ms;
        assert!(corrected(499).is_some());
        // Within 10 s, long before the estimate over many windows follows.
        assert!(frames[600..].iter().all(|f| f.pose_correction.is_none()));
    }

    fn ids(frame: &LidarFrameOutput) -> Vec<u64> {
        frame.tracks.iter().map(|t| t.track_id).collect()
    }

    #[test]
    fn tracks_follow_a_pose_jump() {
        let (frames, poses) = pose_jump_frames(true, true);
        let (reference, own) = pose_jump_frames(true, false);
        assert_eq!(frames.len(), 40);
        for (k, (frame, expected)) in frames.iter().zip(&reference).enumerate() {
            assert_eq!(frame.pose_jump_shift.is_some(), k == 20);
            assert_eq!(ids(frame), ids(expected));
            // Relative to the robot nothing changed, velocities included.
            let t = Timestamp::from_nanos(frame.timestamp_ns);
            let there = robot_perception_engine::inverse(&poses.pose_at(t).unwrap());
            let here = robot_perception_engine::inverse(&own.pose_at(t).unwrap());
            for (a, b) in frame.tracks.iter().zip(&expected.tracks) {
                let v = |v: &[f64]| Vector3::new(v[0], v[1], v[2]);
                let position = there.transform_position(&v(&a.position))
                    - here.transform_position(&v(&b.position));
                let velocity = there.rotation() * v(&a.velocity) - here.rotation() * v(&b.velocity);
                assert!(position.norm() < 1e-6 && velocity.norm() < 1e-6, "scan {k}");
            }
        }
        // Without it, the ids are lost.
        let (left, _) = pose_jump_frames(false, true);
        assert!(left.iter().all(|f| f.pose_jump_shift.is_none()));
        assert_ne!(ids(&left[19]), ids(left.last().unwrap()));
    }

    /// A caller such as the ROS 2 node places the detections itself and only
    /// tells the pose it used.
    #[test]
    fn tracks_follow_a_jump_of_a_given_sensor_pose() {
        use robot_perception_engine::io::EngineInputRecord;
        let run = |tell_pose: bool| {
            let mut engine = engine();
            for k in 0..40i64 {
                let x = 0.1 * k as f64 + if k >= 20 { 3.0 } else { 0.0 };
                let detections: Vec<_> = [(8.0 - 0.1 * k as f64, 3.0), (8.0, -3.0)]
                    .map(|(px, y)| {
                        serde_json::json!({"position": [x + px, y, 0.0], "score": 0.9,
                            "covariance": [0.02, 0, 0, 0, 0.02, 0, 0, 0, 0.02]})
                    })
                    .into();
                let mut record = serde_json::json!({"type": "lidar_batch", "schema_version": 1,
                    "sensor_id": 1, "sequence": k, "event_time_ns": k * 100_000_000,
                    "arrival_time_ns": k * 100_000_000, "frame_id": "velodyne", "detections": detections});
                if tell_pose {
                    record["sensor_pose"] =
                        serde_json::json!([1, 0, 0, x, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
                }
                let record: EngineInputRecord = serde_json::from_value(record).unwrap();
                let (batch, arrival) = record.into_batch().unwrap();
                engine.ingest(batch, arrival);
                engine.poll(arrival).unwrap();
            }
            engine.take_lidar_frames()
        };
        let frames = run(true);
        assert_eq!(frames.len(), 40);
        assert_eq!(ids(&frames[19]), ids(&frames[39]));
        let shift = frames[20].pose_jump_shift.as_ref().unwrap();
        assert!((shift[3] - 3.0).abs() < 1e-9);
        let health = frames[20].health.as_ref().unwrap();
        assert!(health.faults.contains(&"pose_jump".to_string()));
        let frames = run(false);
        assert_ne!(ids(&frames[19]), ids(&frames[39]));
    }

    /// The robot looks along +y while it drives, far from the origin. Three
    /// people stand on its left (-x) and one on its right; its LiDAR is blind
    /// on the left while `blind`. Afterwards the three are 1.3 m further away.
    fn blind_side_frames(
        hold_ns: i64,
        scans: i64,
        blind: std::ops::Range<i64>,
    ) -> Vec<LidarFrameOutput> {
        use robot_perception_engine::io::EngineInputRecord;
        let mut config = EngineConfig {
            mode: TrackingMode::LidarOnly,
            ..EngineConfig::default()
        };
        config.tracker.outage_hold_ns = hold_ns;
        config.tracker.max_association_distance_m = Some(1.0);
        let mut engine =
            CameraAssistedLidarEngine::new(config, projection_calibration(), None).unwrap();
        for k in 0..scans {
            let y = 50.0 + 0.1 * k as f64;
            let left = if k < blind.start { -5.0 } else { -6.3 };
            let detections: Vec<_> = [(left, 48.0), (left, 51.0), (left, 54.0), (5.0, 50.0)]
                .iter()
                .filter(|(px, _)| !blind.contains(&k) || *px > 0.0)
                .map(|(px, py)| {
                    serde_json::json!({"position": [20.0 + px, py, 0.0], "score": 0.9,
                        "covariance": [0.02, 0, 0, 0, 0.02, 0, 0, 0, 0.02]})
                })
                .collect();
            let record: EngineInputRecord = serde_json::from_value(serde_json::json!({
                "type": "lidar_batch", "schema_version": 1, "sensor_id": 1, "sequence": k,
                "event_time_ns": k * 100_000_000, "arrival_time_ns": k * 100_000_000,
                "frame_id": "velodyne", "detections": detections,
                "sensor_pose": [0, -1, 0, 20, 1, 0, 0, y, 0, 0, 1, 0, 0, 0, 0, 1]}))
            .unwrap();
            let (batch, arrival) = record.into_batch().unwrap();
            engine.ingest(batch, arrival);
            engine.poll(arrival).unwrap();
        }
        engine.flush().unwrap();
        engine.take_lidar_frames()
    }

    #[test]
    fn a_blind_side_is_reported_in_the_direction_seen_from_the_lidar() {
        let frames = blind_side_frames(3_000_000_000, 30, 15..30);
        let blind = |k: usize| frames[k].health.as_ref().unwrap().blind_direction_deg;
        assert!((0..19).all(|k| blind(k).is_none()));
        let direction = blind(19).unwrap();
        assert!((direction - 90.0).abs() <= 25.0, "{direction}");
        assert!(blind(29).is_some());
    }

    #[test]
    fn ids_survive_a_blind_side() {
        // Blind for 2.5 s, longer than a lost track is kept.
        let kept = |hold_ns: i64| {
            let frames = blind_side_frames(hold_ns, 45, 15..40);
            let seen = |k: usize| {
                let tracks = frames[k].tracks.iter().filter(|t| !t.prediction_only);
                tracks.map(|t| t.track_id).collect::<Vec<_>>()
            };
            assert_eq!(seen(14).len(), 4);
            seen(14).iter().filter(|id| seen(44).contains(id)).count()
        };
        assert_eq!(kept(3_000_000_000), 4);
        assert_eq!(kept(0), 1, "turned off");
    }

    /// A pose that jitters is always far from its extrapolation, but the
    /// tracks are where the detections are.
    #[test]
    fn a_jittering_pose_does_not_move_the_tracks() {
        let time = |k: i64| Timestamp::from_nanos(k * 100_000_000);
        let jitter = |k: i64| if k % 2 == 0 { 0.3 } else { -0.3 };
        let poses = (0..30)
            .map(|k| {
                let t = Vector3::new(jitter(k), 0.0, 0.0);
                (
                    time(k),
                    RigidTransform3D::new(Matrix3::identity(), t).unwrap(),
                )
            })
            .collect();
        let poses = PoseTrack::new(poses, 200_000_000).unwrap();
        let config = EngineConfig {
            mode: TrackingMode::LidarOnly,
            ..EngineConfig::default()
        };
        let mut engine =
            CameraAssistedLidarEngine::new(config, projection_calibration(), Some(poses)).unwrap();
        for k in 0..30i64 {
            let detections = [-3.0, 0.0, 3.0]
                .map(|y| lidar_detection(Vector3::new(8.0, y, 0.0), Some(1)))
                .into();
            engine.ingest(lidar_batch(1, k as u64, time(k), detections), time(k));
        }
        engine.flush().unwrap();
        let frames = engine.take_lidar_frames();
        assert!(frames.iter().all(|f| f.pose_jump_shift.is_none()));
        let last = frames.last().unwrap();
        assert_eq!(ids(&frames[10]), ids(last));
        assert!(last.tracks.iter().all(|t| t.velocity[0].abs() < 1.5));
    }

    #[test]
    fn smoothing_works_across_a_pose_jump() {
        use robot_perception_engine::{ContinuousMap, FixedLagSmoother};
        let smooth = |frames: Vec<LidarFrameOutput>| {
            let (mut map, mut smoother) = (ContinuousMap::default(), FixedLagSmoother::new(5, 1.0));
            let mut out = Vec::new();
            for mut frame in frames {
                map.enter(&mut frame);
                out.extend(smoother.push(frame));
            }
            out.extend(smoother.finish());
            out.iter_mut().for_each(|frame| map.leave(frame));
            out
        };
        let (frames, poses) = pose_jump_frames(true, true);
        let (reference, own) = pose_jump_frames(true, false);
        for (a, b) in smooth(frames).iter().zip(&smooth(reference)) {
            let t = Timestamp::from_nanos(a.timestamp_ns);
            let there = robot_perception_engine::inverse(&poses.pose_at(t).unwrap());
            let here = robot_perception_engine::inverse(&own.pose_at(t).unwrap());
            for (a, b) in a.tracks.iter().zip(&b.tracks) {
                let v = |v: &[f64]| Vector3::new(v[0], v[1], v[2]);
                let miss = there.transform_position(&v(&a.position))
                    - here.transform_position(&v(&b.position));
                assert!(miss.norm() < 1e-6);
            }
        }
    }

    #[test]
    fn small_late_batches_are_dropped_without_reset() {
        let mut engine = engine();
        for k in 0..5 {
            feed(&mut engine, k, 1_000 + k as i64 * 100, &[5.0]);
        }
        feed(&mut engine, 99, 1_200, &[5.0]);
        assert_eq!(engine.epoch(), 0);
        feed(&mut engine, 5, 1_500, &[5.0]);
        let frames = engine.take_lidar_frames();
        let health = frames.last().unwrap().health.as_ref().unwrap();
        assert_eq!(health.faults, vec!["batches_dropped".to_string()]);
    }

    #[test]
    fn a_detector_dropout_is_flagged_after_three_scans() {
        let mut engine = engine();
        for k in 0..5 {
            feed(&mut engine, k, k as i64 * 100, &[5.0, 10.0]);
        }
        for k in 5..8 {
            feed(&mut engine, k, k as i64 * 100, &[]);
        }
        let frames = engine.take_lidar_frames();
        let faults: Vec<_> = frames
            .iter()
            .map(|f| f.health.as_ref().unwrap().faults.clone())
            .collect();
        assert!(faults[6].is_empty());
        assert_eq!(faults[7], vec!["all_tracks_missed".to_string()]);
    }

    #[test]
    fn a_detector_that_repeats_its_output_is_reported() {
        let mut engine = engine();
        for k in 0..5 {
            feed(&mut engine, k, k as i64 * 100, &[5.0, 10.0]);
        }
        // Even sequence numbers only: the same positions every time.
        for k in 3..7 {
            feed(&mut engine, 2 * k, k as i64 * 100 + 200, &[5.0, 10.0]);
        }
        let frames = engine.take_lidar_frames();
        let faults = |k: usize| frames[k].health.as_ref().unwrap().faults.clone();
        assert!((0..5).all(|k| faults(k).is_empty()));
        assert_eq!(faults(8), vec!["repeated_detections".to_string()]);
    }

    #[test]
    fn one_invalid_detection_does_not_cost_the_scan() {
        let mut engine = engine();
        for k in 0..5 {
            feed(&mut engine, k, k as i64 * 100, &[5.0, 10.0]);
        }
        let t = Timestamp::from_nanos(500_000_000);
        let mut bad = lidar_detection(Vector3::new(20.0, 0.0, 0.0), Some(1));
        bad.covariance = Matrix3::zeros();
        let good = |x: f64| lidar_detection(Vector3::new(x, 0.0, 0.0), Some(1));
        // Finite, but the squares of it are not.
        let far = good(1e300);
        let detections = vec![bad, good(5.01), far, good(10.01)];
        engine.ingest(lidar_batch(1, 5, t, detections), t);
        engine.poll(t).unwrap();
        let frames = engine.take_lidar_frames();
        assert_eq!(frames.len(), 6);
        let last = frames.last().unwrap();
        assert_eq!(last.observations.len(), 2);
        assert!(last.tracks.iter().all(|t| !t.prediction_only));
        let health = last.health.as_ref().unwrap();
        assert_eq!(health.faults, vec!["detections_rejected".to_string()]);
        assert_eq!(health.events.rejected_detections, 2);
        assert_eq!(health.events.rejected_batches, 0);
    }

    #[test]
    fn tracks_carry_an_uncertainty_summary() {
        let mut engine = engine();
        for k in 0..3 {
            feed(&mut engine, k, k as i64 * 100, &[5.0]);
        }
        let frames = engine.take_lidar_frames();
        let track = &frames.last().unwrap().tracks[0];
        let u = track.uncertainty.as_ref().unwrap();
        for k in 0..3 {
            let std = track.covariance[7 * k].sqrt();
            assert!((u.position_std[k] - std).abs() < 1e-12);
        }
        let e = &u.position_ellipse_95;
        assert!(e.semi_major_m >= e.semi_minor_m && e.semi_minor_m > 0.0);
        assert!(track.nis_average.is_some());
    }
}

/// Ten parked cars whose boxes are now and then 1 m off.
fn understated(std_m: f64, max_refused_share: f64) -> robot_perception_engine::FrameHealth {
    let mut config = EngineConfig {
        mode: TrackingMode::LidarOnly,
        ..EngineConfig::default()
    };
    config.health.max_refused_share = max_refused_share;
    let mut engine =
        robot_perception_engine::CameraAssistedLidarEngine::new(config, test_calibration(), None)
            .unwrap();
    for k in 0..200_u64 {
        let t = Timestamp::from_nanos(k as i64 * 100_000_000);
        let detections = (0..10)
            .map(|car| {
                let off = if k > 10 && (k + 7 * car) % 50 == 0 {
                    0.9
                } else {
                    0.0
                };
                let position = Vector3::new(10.0 * car as f64, off, 0.0);
                LidarDetection {
                    covariance: Matrix3::identity() * std_m * std_m,
                    ..lidar_detection(position, Some(1))
                }
            })
            .collect();
        let batch = robot_perception_engine::LidarBatch {
            sensor_id: robot_perception_core::SensorId::new(1),
            sequence: k,
            event_time: t,
            frame_id: "velodyne".into(),
            detections,
            landmarks: Vec::new(),
            sensor_pose: None,
        };
        engine.ingest(robot_perception_engine::EngineBatch::Lidar(batch), t);
    }
    engine.flush().unwrap();
    engine
        .lidar_frames()
        .last()
        .unwrap()
        .health
        .clone()
        .unwrap()
}

#[test]
fn a_position_std_that_is_too_small_is_reported_with_the_one_needed() {
    let fault = "position_std_too_small".to_string();
    let health = understated(0.05, 0.002);
    assert!(health.faults.contains(&fault));
    let [class] = &health.understated_position_std[..] else {
        panic!("{:?}", health.understated_position_std);
    };
    assert_eq!(class.class_label, Some(1));
    assert!((0.01..0.03).contains(&class.refused_share), "{class:?}");
    assert!((0.1..0.35).contains(&class.suggested_std_m), "{class:?}");
    // What it asks for is enough.
    for health in [
        understated(class.suggested_std_m, 0.002),
        understated(0.05, 1.0),
    ] {
        assert!(!health.faults.contains(&fault));
        assert!(health.understated_position_std.is_empty());
    }
}

#[test]
fn a_position_std_that_is_far_too_large_is_reported_with_one_that_is_enough() {
    let fault = "position_std_too_large".to_string();
    let health = understated(1.5, 0.002);
    assert!(health.faults.contains(&fault));
    let [class] = &health.overstated_position_std[..] else {
        panic!("{:?}", health.overstated_position_std);
    };
    assert_eq!(class.class_label, Some(1));
    assert!((class.claimed_std_m - 1.5).abs() < 1e-6, "{class:?}");
    assert!((0.2..0.5).contains(&class.suggested_std_m), "{class:?}");
    let health = understated(class.suggested_std_m, 0.002);
    assert!(!health.faults.contains(&fault));
    assert!(health.overstated_position_std.is_empty());
}

#[test]
fn pauses_in_the_detections_are_reported_by_distance_without_a_fault() {
    let config = EngineConfig {
        mode: TrackingMode::LidarOnly,
        ..EngineConfig::default()
    };
    let mut engine =
        robot_perception_engine::CameraAssistedLidarEngine::new(config, test_calibration(), None)
            .unwrap();
    for k in 0..200_u64 {
        let t = Timestamp::from_nanos(k as i64 * 100_000_000);
        // Eight people around the robot at 4 m, always seen, and eight at 17 m,
        // each missed for 3 scans every 2 s.
        let detections = (0..16_u64)
            .filter(|i| i % 2 == 0 || k < 10 || (k + 5 * i) % 20 >= 3)
            .map(|i| {
                let distance = if i % 2 == 0 { 4.0 } else { 17.0 };
                let angle = i as f64 * std::f64::consts::PI / 8.0;
                let position = Vector3::new(distance * angle.cos(), distance * angle.sin(), 0.0);
                lidar_detection(position, Some(2))
            })
            .collect();
        let batch = robot_perception_engine::LidarBatch {
            sensor_id: robot_perception_core::SensorId::new(1),
            sequence: k,
            event_time: t,
            frame_id: "velodyne".into(),
            detections,
            landmarks: Vec::new(),
            sensor_pose: None,
        };
        engine.ingest(robot_perception_engine::EngineBatch::Lidar(batch), t);
    }
    engine.flush().unwrap();
    let health = engine.lidar_frames().last().unwrap().health.clone();
    let health = health.unwrap();
    assert!(health.faults.is_empty(), "{:?}", health.faults);
    let [near, far] = &health.detection_gaps[..] else {
        panic!("{:?}", health.detection_gaps);
    };
    assert_eq!((near.from_m, near.gaps_per_minute), (0.0, 0.0));
    assert_eq!((near.class_label, far.class_label), (Some(2), Some(2)));
    assert_eq!((far.from_m, far.to_m), (15.0, Some(20.0)));
    assert!((26.0..32.0).contains(&far.gaps_per_minute), "{far:?}");
}
