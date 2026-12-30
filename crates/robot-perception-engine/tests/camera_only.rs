//! People tracked from the boxes of a camera alone, on a moving robot.

use nalgebra::{Matrix3, Vector3};
use robot_perception_core::{BBox2D, ClassLabel, FrameId, RigidTransform3D, SensorId, Timestamp};
use robot_perception_engine::{
    compose, inverse, Calibration, CameraAssistedLidarEngine, CameraBatch, CameraDetection,
    CameraIntrinsics, CameraModel, EngineBatch, EngineConfig, FrameHealth, HealthStatus,
    LidarBatch, PoseTrack, TrackingMode,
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
            appearance: None,
        }
    });
    CameraBatch {
        sensor_id: SensorId::new(2),
        sequence: k as u64,
        event_time: Timestamp::from_nanos(k * PERIOD_NS),
        frame_id: FrameId::new("camera"),
        detections: detections.collect(),
        reference_pose: None,
        camera: None,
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
                        appearance: None,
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

/// Cameras that look ahead, to the left and to the right, 90 degrees each.
fn three_cameras() -> [CameraModel; 3] {
    [0.0, 90.0, -90.0].map(|yaw: f64| {
        let turn = nalgebra::Rotation3::from_axis_angle(&Vector3::z_axis(), yaw.to_radians());
        let turn = RigidTransform3D::new(*turn.matrix(), Vector3::zeros()).unwrap();
        CameraModel {
            camera_to_reference: compose(&turn, &calibration().camera_to_reference),
            intrinsics: calibration().intrinsics,
        }
    })
}

/// A crowd that walks around for 15 s in front of a camera, or of two that look
/// 40 degrees to the left and right. Each is really turned by `errors` (down,
/// right) against what the engine is told. Returns the last health of each.
fn crowd(errors: &[(f64, f64)]) -> Vec<FrameHealth> {
    crowd_with(errors, 0.0, 3.0)
}

/// The same with the camera that much higher in the setup than it is, and with the
/// nearest person that far ahead, the last one 8 m behind.
fn crowd_with(errors: &[(f64, f64)], too_high: f64, nearest: f64) -> Vec<FrameHealth> {
    let mut engine = engine(None);
    let turned = |yaw: f64, down: f64| {
        let z = nalgebra::Rotation3::from_axis_angle(&Vector3::z_axis(), yaw);
        let y = nalgebra::Rotation3::from_axis_angle(&Vector3::y_axis(), down);
        let turn = RigidTransform3D::new(*(z * y).matrix(), Vector3::zeros()).unwrap();
        let place = calibration().camera_to_reference;
        let eye = RigidTransform3D::new(Matrix3::identity(), *place.translation()).unwrap();
        compose(&compose(&eye, &turn), &compose(&inverse(&eye), &place))
    };
    let up = Vector3::new(0.0, 0.0, too_high);
    let up = RigidTransform3D::new(Matrix3::identity(), up).unwrap();
    for k in 0..150 {
        for (sensor, (down, right)) in errors.iter().enumerate() {
            let yaw = if errors.len() == 1 {
                0.0
            } else {
                [0.6, -0.6][sensor]
            };
            let to_camera = inverse(&turned(yaw - right, *down));
            let mut detections = Vec::new();
            for person in 0..24 {
                // Each walks across at 0.5 to 1.2 m/s, half of them to the
                // left, 3 to 11 m ahead; between 1.55 and 1.8 m tall; every sixth has hidden feet.
                let start = f64::from(person) * 1.7 % 16.0;
                let speed = 0.05 + 0.01 * f64::from(person * 5 % 8);
                let speed = if person % 2 == 0 { speed } else { -speed };
                let across = (start + speed * k as f64).rem_euclid(16.0) - 8.0;
                let ahead = nearest + f64::from(person) / 3.0;
                let tall = 1.7 + 0.03 * f64::from(person * 7 % 10 - 5);
                let feet = if person % 6 == 0 { 0.5 } else { 0.0 };
                let pixel = |z: f64| {
                    let p = to_camera.transform_position(&Vector3::new(ahead, across, z));
                    (p.z > 0.3)
                        .then(|| calibration().intrinsics.project(&p))
                        .flatten()
                };
                let (Some(feet), Some(head)) = (pixel(feet), pixel(tall)) else {
                    continue;
                };
                let half = 0.25 * 640.0 / ahead.hypot(across);
                if !(half..1280.0 - half).contains(&feet.x) {
                    continue;
                }
                detections.push(CameraDetection {
                    detection_id: person as u64,
                    bbox: BBox2D::from_corners(
                        feet.x - half,
                        head.y.max(0.0),
                        feet.x + half,
                        feet.y.min(720.0),
                    ),
                    class_label: Some(ClassLabel::new(2)),
                    score: 0.9,
                    appearance: None,
                });
            }
            let batch = CameraBatch {
                sensor_id: SensorId::new(10 + sensor as u32),
                sequence: k as u64,
                event_time: Timestamp::from_nanos(k * PERIOD_NS),
                frame_id: FrameId::new("camera"),
                detections,
                reference_pose: Some(RigidTransform3D::identity()),
                camera: Some(CameraModel {
                    camera_to_reference: compose(&up, &turned(yaw, 0.0)),
                    intrinsics: calibration().intrinsics,
                }),
            };
            give(&mut engine, batch);
        }
    }
    engine.flush().unwrap();
    let frames = engine.lidar_frames();
    let height_off = |f: &robot_perception_engine::LidarFrameOutput| {
        let health = f.health.as_ref().unwrap();
        let fault = health.faults.iter().any(|f| f == "camera_height");
        (fault, health.camera_height.is_some_and(|h| h.suspected))
    };
    if let Some(first) = frames.iter().position(|f| height_off(f).0) {
        // Suspected for the 4 s before, and not once it is a fault.
        let before = first.saturating_sub(4 * errors.len() * 10)..first;
        assert!(before.len() >= 40);
        assert!(frames[before].iter().all(|f| height_off(f).1));
        assert!(frames[first..]
            .iter()
            .all(|f| height_off(f) == (true, false)));
    }
    // The pitch of each camera, for the 2 s before.
    for sensor in 0..errors.len() {
        let pitch: Vec<(bool, bool)> = frames
            .iter()
            .skip(sensor)
            .step_by(errors.len())
            .map(|f| f.health.as_ref().unwrap())
            .map(|h| {
                let fault = h.faults.iter().any(|f| f == "camera_pitch");
                (fault, h.camera_pitch.is_some_and(|a| a.suspected))
            })
            .collect();
        if let Some(first) = pitch.iter().position(|p| p.0) {
            assert!(pitch[first - 20..first].iter().all(|p| *p == (false, true)));
        }
    }
    let last = &frames[frames.len() - errors.len()..];
    last.iter().map(|f| f.health.clone().unwrap()).collect()
}

#[test]
fn a_camera_that_looks_up_or_down_is_reported() {
    for down in [0.0, 0.05, -0.05] {
        let health = &crowd(&[(down, 0.0)])[0];
        let found = health.camera_pitch.expect("many people");
        assert!((found.error_rad - down).abs() < 0.01, "{down}: {found:?}");
        let fault = health.faults.iter().any(|f| f == "camera_pitch");
        assert_eq!(fault, down != 0.0, "{down}: {health:?}");
    }
}

#[test]
fn a_camera_that_is_higher_or_lower_is_reported() {
    for (down, too_high) in [(0.0, 0.0), (0.05, 0.0), (0.0, 0.4), (0.0, -0.4)] {
        let health = &crowd_with(&[(down, 0.0)], too_high, 3.0)[0];
        let found = health.camera_height.expect("many people");
        assert!((found.height_m - 0.6).abs() < 0.1, "{too_high}: {found:?}");
        assert!((found.setup_m - 0.6 - too_high).abs() < 1e-9);
        let fault = health.faults.iter().any(|f| f == "camera_height");
        assert_eq!(fault, too_high != 0.0, "{down} {too_high}: {health:?}");
    }
}

#[test]
fn people_whom_a_wrong_height_puts_too_far_away_still_tell_it() {
    // 5 to 13 m ahead; with this setup, all but the first four come out more than 25 m away.
    let health = &crowd_with(&[(0.0, 0.0)], 2.0, 5.0)[0];
    let found = health.camera_height.expect("many people");
    assert!((found.height_m - 0.6).abs() < 0.15, "{found:?}");
    assert!(
        health.faults.iter().any(|f| f == "camera_height"),
        "{health:?}"
    );
}

#[test]
fn a_camera_turned_against_its_neighbour_is_reported() {
    let health = crowd(&[(0.0, 0.0), (0.0, 0.0)]);
    assert_eq!(health[0].camera_yaw.len(), 1);
    assert!(health[0].camera_yaw[0].error_rad.abs() < 0.005);
    // The right one looks further right than the setup says, or further left.
    // (Much further right, and the two images would not overlap at all.)
    for right in [0.05, -0.1, -0.25] {
        let health = crowd(&[(0.0, 0.0), (0.0, right)]);
        for (own, other, error) in [(0, 1, -right), (1, 0, right)] {
            let found = health[own].camera_yaw[0];
            assert_eq!(found.other_sensor_id, Some(10 + other));
            assert!((found.error_rad - error).abs() < 0.01, "{found:?}");
            assert!(health[own].faults.iter().any(|f| f == "camera_yaw"));
        }
    }
}

/// What the camera `sensor` sees of `people` when the robot is at `pose`.
fn look(sensor: usize, k: i64, pose: &RigidTransform3D, people: &[Vector3<f64>]) -> CameraBatch {
    let camera = three_cameras()[sensor].clone();
    let to_camera = inverse(&compose(pose, &camera.camera_to_reference));
    let mut detections = Vec::new();
    for person in people {
        let pixel = |z: f64| {
            let p = to_camera.transform_position(&(person + Vector3::new(0.0, 0.0, z)));
            (p.z > 0.3).then(|| camera.intrinsics.project(&p)).flatten()
        };
        let (Some(feet), Some(head)) = (pixel(0.0), pixel(1.7)) else {
            continue;
        };
        let half = 0.25 * (feet.y - head.y) / 1.7;
        // Whoever is half in the images of two cameras is found in both.
        if feet.x + 0.5 * half > 0.0 && feet.x - 0.5 * half < 1280.0 {
            detections.push(CameraDetection {
                detection_id: detections.len() as u64,
                bbox: BBox2D::from_corners(
                    (feet.x - half).max(0.0),
                    head.y.max(0.0),
                    (feet.x + half).min(1280.0),
                    feet.y.min(720.0),
                ),
                class_label: Some(ClassLabel::new(2)),
                score: 0.9,
                appearance: None,
            });
        }
    }
    CameraBatch {
        sensor_id: SensorId::new(10 + sensor as u32),
        sequence: k as u64,
        event_time: Timestamp::from_nanos(k * PERIOD_NS),
        frame_id: FrameId::new("camera"),
        detections,
        reference_pose: Some(pose.clone()),
        camera: Some(camera),
    }
}

#[test]
fn one_person_is_the_same_for_all_cameras() {
    let mut engine = engine(None);
    let mut ids = std::collections::HashSet::new();
    // Walks past, from ahead on the left to behind on the left, at 1 m/s.
    for k in 0..60 {
        let person = Vector3::new(4.0 - 0.1 * k as f64, 2.5, 0.0);
        for sensor in 0..3 {
            give(
                &mut engine,
                look(sensor, k, &RigidTransform3D::identity(), &[person]),
            );
        }
        let Some(frame) = engine.lidar_frames().last().filter(|_| k >= 5) else {
            continue;
        };
        // The left camera sees until 45 degrees behind.
        if person.x > -2.0 {
            assert_eq!(frame.tracks.len(), 1, "{k}");
            let track = &frame.tracks[0];
            ids.insert(track.track_id);
            assert!(!track.out_of_sight, "{k}");
            let off = (track.position[0] - person.x).hypot(track.position[1] - person.y);
            assert!(off < 0.35, "{k}: {off}");
        } else if person.x < -2.9 {
            assert!(frame.tracks.iter().all(|t| t.out_of_sight), "{k}");
        }
        let health = frame.health.as_ref().unwrap();
        assert_eq!(health.status, HealthStatus::Ok, "{k}: {health:?}");
    }
    assert_eq!(ids.len(), 1);
}

#[test]
fn who_was_seen_by_a_camera_that_stops_is_out_of_sight() {
    let mut engine = engine(None);
    let people = [Vector3::new(4.0, 0.0, 0.0), Vector3::new(0.0, 4.0, 0.0)];
    for k in 0..45 {
        for sensor in 0..3 {
            if sensor != 1 || k < 20 {
                give(
                    &mut engine,
                    look(sensor, k, &RigidTransform3D::identity(), &people),
                );
            }
        }
    }
    let frame = engine.lidar_frames().last().unwrap();
    assert_eq!(frame.tracks.len(), 2);
    for track in &frame.tracks {
        assert_eq!(track.out_of_sight, track.position[1] > 2.0, "{track:?}");
    }
}

#[test]
fn a_pose_jump_moves_the_people_once_and_not_per_camera() {
    let mut engine = engine(None);
    let people = [Vector3::new(4.0, 0.0, 0.0), Vector3::new(0.0, 4.0, 0.0)];
    let mut ids = std::collections::HashSet::new();
    let mut jumps = 0;
    for k in 0..50 {
        // The localization corrects itself by 3 m; the robot drives on at 0.5 m/s.
        let real = robot(k);
        let shift = Vector3::new(0.0, if k < 25 { 0.0 } else { 3.0 }, 0.0);
        let shift = RigidTransform3D::new(Matrix3::identity(), shift).unwrap();
        for sensor in 0..3 {
            let mut batch = look(sensor, k, &real, &people);
            batch.reference_pose = Some(compose(&shift, &real));
            give(&mut engine, batch);
        }
        jumps += engine
            .lidar_frames()
            .iter()
            .rev()
            .take(3)
            .filter(|frame| frame.pose_jump_shift.is_some())
            .count();
        if k >= 5 {
            let frame = engine.lidar_frames().last().unwrap();
            assert_eq!(frame.tracks.len(), 2, "{k}");
            ids.extend(frame.tracks.iter().map(|t| t.track_id));
        }
    }
    assert_eq!(ids.len(), 2);
    assert_eq!(jumps, 1);
}

#[test]
fn a_camera_in_a_wrong_place_is_reported() {
    // (height in the setup, in its optical frame, distance of the people, fault)
    for (height, optical, ahead, expected) in [
        (0.6, true, 8.0, false),
        (0.0, true, 8.0, true),
        (0.0, true, 22.0, false),
        (0.6, false, 8.0, true),
    ] {
        let mut engine = engine(None);
        for k in 0..40 {
            let person = Vector3::new(ahead, 1.0, 0.0);
            let mut batch = look(0, k, &RigidTransform3D::identity(), &[person]);
            assert_eq!(batch.detections.len(), 1);
            let camera = batch.camera.as_mut().unwrap();
            let place = &camera.camera_to_reference;
            let at = Vector3::new(place.translation().x, place.translation().y, height);
            let turn = if optical {
                *place.rotation()
            } else {
                Matrix3::identity()
            };
            camera.camera_to_reference = RigidTransform3D::new(turn, at).unwrap();
            give(&mut engine, batch);
        }
        engine.flush().unwrap();
        let health = engine.lidar_frames().last().unwrap().health.clone();
        let health = health.unwrap();
        let fault = health.faults.iter().any(|f| f == "camera_no_position");
        assert_eq!(fault, expected, "{height} {optical} {ahead}: {health:?}");
        assert_eq!(health.unplaced_people.is_some(), expected);
    }
}
