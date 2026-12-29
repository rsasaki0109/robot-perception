//! People tracked from the boxes of a camera alone, on a moving robot.

use nalgebra::{Matrix3, Vector3};
use robot_perception_core::{BBox2D, ClassLabel, FrameId, RigidTransform3D, SensorId, Timestamp};
use robot_perception_engine::{
    compose, inverse, Calibration, CameraAssistedLidarEngine, CameraBatch, CameraDetection,
    CameraIntrinsics, EngineBatch, EngineConfig, HealthStatus, LidarBatch, PoseTrack, TrackingMode,
};

const PERIOD_NS: i64 = 100_000_000;

/// 0.6 m above the ground, looking along the robot's x axis.
fn calibration() -> Calibration {
    Calibration {
        tracking_frame: FrameId::new("map"),
        lidar_frame: FrameId::new("lidar"),
        camera_frame: FrameId::new("camera"),
        lidar_to_reference: RigidTransform3D::identity(),
        camera_to_reference: RigidTransform3D::new(
            Matrix3::new(0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0),
            Vector3::new(0.2, 0.0, 0.6),
        )
        .unwrap(),
        intrinsics: CameraIntrinsics {
            fx: 640.0,
            fy: 640.0,
            cx: 640.0,
            cy: 360.0,
            skew: 0.0,
            image_width: 1280,
            image_height: 720,
        },
        near_plane: 0.1,
    }
}

/// The robot drives at 0.5 m/s and turns a little.
fn robot(k: i64) -> RigidTransform3D {
    let turn = nalgebra::Rotation3::from_axis_angle(&Vector3::z_axis(), 0.002 * k as f64);
    RigidTransform3D::new(*turn.matrix(), Vector3::new(0.05 * k as f64, 0.0, 0.0)).unwrap()
}

/// One standing, one walking at 1 m/s to the left.
fn people(k: i64) -> [Vector3<f64>; 2] {
    [
        Vector3::new(8.0, 1.5, 0.0),
        Vector3::new(7.0, -2.0 + 0.1 * k as f64, 0.0),
    ]
}

fn image(k: i64) -> CameraBatch {
    let calibration = calibration();
    let to_camera = inverse(&compose(&robot(k), &calibration.camera_to_reference));
    let detections = people(k).into_iter().enumerate().map(|(id, person)| {
        let pixel = |z: f64| {
            let p = to_camera.transform_position(&(person + Vector3::new(0.0, 0.0, z)));
            calibration.intrinsics.project(&p).unwrap()
        };
        let (feet, head) = (pixel(0.0), pixel(1.7));
        CameraDetection {
            detection_id: id as u64,
            bbox: BBox2D::from_corners(feet.x - 25.0, head.y, feet.x + 25.0, feet.y),
            class_label: Some(ClassLabel::new(2)),
            score: 0.9,
        }
    });
    CameraBatch {
        sensor_id: SensorId::new(2),
        sequence: k as u64,
        event_time: Timestamp::from_nanos(k * PERIOD_NS),
        frame_id: FrameId::new("camera"),
        detections: detections.collect(),
        reference_pose: None,
    }
}

fn engine(poses: Option<PoseTrack>) -> CameraAssistedLidarEngine {
    let mut config = EngineConfig {
        mode: TrackingMode::CameraOnly,
        ..EngineConfig::default()
    };
    config.tracker.frame_id = FrameId::new("map");
    config.tracker.initial_velocity_variance = 1.0;
    config.tracker.accel_spectral_density = 0.5;
    CameraAssistedLidarEngine::new(config, calibration(), poses).unwrap()
}

fn give(engine: &mut CameraAssistedLidarEngine, batch: CameraBatch) {
    let t = batch.event_time;
    engine.ingest(EngineBatch::Camera(batch), t);
    engine.poll(t).unwrap();
}

fn pose_track() -> PoseTrack {
    let samples = (0..60).map(|k| (Timestamp::from_nanos(k * PERIOD_NS), robot(k)));
    PoseTrack::new(samples.collect(), 2 * PERIOD_NS).unwrap()
}

#[test]
fn positions_and_velocities_in_the_map() {
    let mut engine = engine(Some(pose_track()));
    for k in 0..40 {
        give(&mut engine, image(k));
    }
    let frame = engine.lidar_frames().last().unwrap();
    assert_eq!(frame.tracks.len(), 2);
    for (person, vy) in people(39).iter().zip([0.0, 1.0]) {
        let track = frame
            .tracks
            .iter()
            .find(|t| (t.position[0] - person.x).hypot(t.position[1] - person.y) < 0.25)
            .expect("a track at the person");
        assert!(track.velocity[0].abs() < 0.2, "{:?}", track.velocity);
        assert!((track.velocity[1] - vy).abs() < 0.2, "{:?}", track.velocity);
        // What stays the same in every image is not averaged away.
        let mut reported = track.clone();
        reported.add_lasting_error();
        assert!(reported.covariance[0] > track.covariance[0] + 0.01);
        assert!(reported.lasting_error.is_none());
    }
}

#[test]
fn poses_may_come_with_the_images() {
    let mut in_setup = engine(Some(pose_track()));
    let mut with_images = engine(None);
    for k in 0..30 {
        give(&mut in_setup, image(k));
        let mut batch = image(k);
        batch.reference_pose = Some(robot(k));
        give(&mut with_images, batch);
    }
    let last = |engine: &CameraAssistedLidarEngine| engine.lidar_frames().last().unwrap().clone();
    let (a, b) = (last(&in_setup), last(&with_images));
    assert_eq!(a.tracks.len(), b.tracks.len());
    for (a, b) in a.tracks.iter().zip(&b.tracks) {
        for (x, y) in a.position.iter().zip(&b.position) {
            assert!((x - y).abs() < 1e-6, "{:?} {:?}", a.position, b.position);
        }
    }
}

#[test]
fn a_covered_camera_is_noticed_and_people_keep_their_ids() {
    let mut engine = engine(Some(pose_track()));
    let ids = |engine: &CameraAssistedLidarEngine| {
        let frame = engine.lidar_frames().last().unwrap();
        let mut ids: Vec<u64> = frame.tracks.iter().map(|t| t.track_id).collect();
        ids.sort_unstable();
        ids
    };
    for k in 0..20 {
        give(&mut engine, image(k));
    }
    let before = ids(&engine);
    for k in 20..35 {
        let mut batch = image(k);
        batch.detections.clear();
        give(&mut engine, batch);
    }
    let health = engine
        .lidar_frames()
        .last()
        .unwrap()
        .health
        .clone()
        .unwrap();
    assert_eq!(health.status, HealthStatus::Degraded, "{health:?}");
    assert_eq!(ids(&engine), before);
    for k in 35..45 {
        give(&mut engine, image(k));
    }
    assert_eq!(ids(&engine), before);
}

#[test]
fn lidar_batches_are_ignored() {
    let mut engine = engine(None);
    let t = Timestamp::from_nanos(0);
    let batch = LidarBatch {
        sensor_id: SensorId::new(1),
        sequence: 0,
        event_time: t,
        frame_id: FrameId::new("lidar"),
        detections: Vec::new(),
        landmarks: Vec::new(),
        sensor_pose: None,
    };
    engine.ingest(EngineBatch::Lidar(batch), t);
    engine.poll(t).unwrap();
    assert!(engine.lidar_frames().is_empty());
}

#[test]
fn who_leaves_the_view_is_remembered_and_not_missed() {
    // The robot turns away from two people at 90 degrees per second.
    let turned = |k: i64| {
        let angle = (k - 20).clamp(0, 10) as f64 * 9.0_f64.to_radians();
        let turn = nalgebra::Rotation3::from_axis_angle(&Vector3::z_axis(), angle);
        RigidTransform3D::new(*turn.matrix(), Vector3::zeros()).unwrap()
    };
    let places = [Vector3::new(4.0, 0.0, 0.0), Vector3::new(6.0, -1.0, 0.0)];
    let mut engine = engine(None);
    let mut remembered_s = 0.0;
    for k in 0..80 {
        let camera = compose(&turned(k), &calibration().camera_to_reference);
        let to_camera = inverse(&camera);
        let mut batch = image(0);
        batch.sequence = k as u64;
        batch.event_time = Timestamp::from_nanos(k * PERIOD_NS);
        batch.reference_pose = Some(turned(k));
        batch.detections.clear();
        for (id, place) in places.iter().enumerate() {
            let pixel = |z: f64| {
                let p = to_camera.transform_position(&(place + Vector3::new(0.0, 0.0, z)));
                calibration().intrinsics.project(&p)
            };
            if let (Some(feet), Some(head)) = (pixel(0.0), pixel(1.7)) {
                if feet.x > 0.0 && feet.x < 1280.0 {
                    batch.detections.push(CameraDetection {
                        detection_id: id as u64,
                        bbox: BBox2D::from_corners(feet.x - 25.0, head.y, feet.x + 25.0, feet.y),
                        class_label: Some(ClassLabel::new(2)),
                        score: 0.9,
                    });
                }
            }
        }
        let seen = batch.detections.len();
        give(&mut engine, batch);
        let Some(frame) = engine.lidar_frames().last() else {
            continue; // waits in the reorder buffer
        };
        let health = frame.health.as_ref().unwrap();
        assert!(!health.faults.contains(&"all_tracks_missed".into()), "{k}");
        let out = frame.tracks.iter().filter(|t| t.out_of_sight).count();
        if k > 5 && k < 50 {
            assert_eq!(frame.tracks.len(), 2, "{k}");
        }
        if seen == 2 {
            assert_eq!(out, 0, "{k}");
        } else if out == 2 {
            remembered_s += 0.1;
        }
    }
    assert!((2.5..3.5).contains(&remembered_s), "{remembered_s}");
}
