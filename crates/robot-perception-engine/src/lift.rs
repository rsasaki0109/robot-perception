//! Positions of people from camera boxes alone ([`crate::TrackingMode::CameraOnly`]).
//!
//! A box says in which direction somebody is, not how far away. Two things
//! tell the distance: the feet stand on the ground, and people are about
//! equally tall. With the camera at height `c` above the ground, a person of
//! height `H` at the horizontal distance `r`, and `q = 1 / r`, the slopes
//! (rise per horizontal metre) of the rays through the box's lower and upper
//! edge are
//!
//! ```text
//! s_feet = -c q + e        s_head = (H - c) q + e
//! ```
//!
//! where `e` is the error of the camera's pitch, the same for both. `q` is
//! the generalised least-squares solution of the two, with the errors of the
//! box edges, of `H` and of `e`; its variance becomes the detection's
//! covariance, which is long along the ray and short across it. An edge at the
//! border of the image is cut off and says nothing. When the two contradict
//! each other, either the feet are hidden (the ground says farther than the
//! head: the head counts) or the person is small or sitting (the feet count).

use nalgebra::{Matrix2, Matrix3, Vector2, Vector3};
use robot_perception_core::{BBox2D, ClassLabel, RigidTransform3D};

use crate::camera_angle::BoxAngles;
use crate::camera_height::BoxSlopes;
use crate::camera_place::UnplacedPeople;
use crate::error::{EngineError, EngineResult};
use crate::geometry::{inverse, Calibration, CameraIntrinsics};
use crate::input::{CameraBatch, ClassMap, LidarBatch, LidarDetection};

/// Configuration of the camera-only positions.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraLiftConfig {
    /// Height of the ground in the reference frame (m); 0 for a base frame on
    /// the ground. The reference frame's z axis must point up.
    pub ground_z: f64,
    /// Mean height of a person (m).
    pub person_height: f64,
    /// Standard deviation of the height between people (m).
    pub person_height_std: f64,
    /// Standard deviation of a box edge (px).
    pub edge_std_px: f64,
    /// Standard deviation of a box edge as a fraction of the box's height.
    pub edge_std_fraction: f64,
    /// Standard deviation of the camera's pitch against the ground (rad):
    /// calibration, a rocking robot, uneven ground.
    pub pitch_std: f64,
    /// Farther than this (m), no position is given.
    pub max_range: f64,
    /// Class id (tracking class space) of people. Of other classes only the
    /// point where they meet the ground is used.
    pub person_class: u32,
}

impl Default for CameraLiftConfig {
    fn default() -> Self {
        CameraLiftConfig {
            ground_z: 0.0,
            person_height: 1.7,
            person_height_std: 0.1,
            edge_std_px: 2.0,
            edge_std_fraction: 0.02,
            pitch_std: 0.01,
            max_range: 25.0,
            person_class: 2,
        }
    }
}

impl CameraLiftConfig {
    /// Validates the configuration.
    pub fn validate(&self) -> EngineResult<()> {
        let positive = [
            (self.person_height, "person_height"),
            (self.person_height_std, "person_height_std"),
            (self.edge_std_px, "edge_std_px"),
            (self.max_range, "max_range"),
        ];
        for (value, name) in positive {
            if !value.is_finite() || value <= 0.0 {
                return Err(EngineError::config(format!(
                    "{name} must be finite and > 0"
                )));
            }
        }
        let not_negative = [
            (self.edge_std_fraction, "edge_std_fraction"),
            (self.pitch_std, "pitch_std"),
        ];
        for (value, name) in not_negative {
            if !value.is_finite() || value < 0.0 {
                return Err(EngineError::config(format!(
                    "{name} must be finite and >= 0"
                )));
            }
        }
        if !self.ground_z.is_finite() {
            return Err(EngineError::config("ground_z must be finite"));
        }
        Ok(())
    }
}

/// A person's upright width (m) and its deviation, for boxes that are cut off
/// above and below: somebody right in front of the camera.
const WIDTH: (f64, f64) = (0.55, 0.15);
/// An edge this close to the image border (px) is cut off.
const BORDER_PX: f64 = 3.0;
/// Squared normalised contradiction of feet and head above which only one of
/// them is used.
const CONTRADICTION: f64 = 6.6;
/// Boxes of people who stand or walk are narrower than this share of their
/// height (KITTI: 0.34 in the middle, 0.74 for people who sit).
const UPRIGHT: f64 = 0.45;
/// Whoever is nearer than this share of `max_range`, by the height of the box
/// alone, should get a position.
const SURELY_NEAR: f64 = 0.6;
/// How far down the image's "down" has to point at least: 73 degrees of tilt.
const MIN_UPRIGHT: f64 = 0.3;
/// Smallest standard deviation of a position (m): people are not points.
const POINT_STD: f64 = 0.1;

/// Direction of the ray through a pixel in the camera frame.
fn ray(k: &CameraIntrinsics, u: f64, v: f64) -> Vector3<f64> {
    let y = (v - k.cy) / k.fy;
    Vector3::new((u - k.cx - k.skew * y) / k.fx, y, 1.0)
}

/// Inverse distance and its variance from the slopes of the lower and upper
/// edge, `None` for an edge that says nothing. `slope_var` is per edge.
fn inverse_range(
    feet: Option<f64>,
    head: Option<f64>,
    camera_height: f64,
    slope_var: f64,
    config: &CameraLiftConfig,
) -> Option<(f64, f64)> {
    let above = config.person_height - camera_height;
    let pitch_var = config.pitch_std.powi(2);
    let head_var = |q: f64| slope_var + pitch_var + (q * config.person_height_std).powi(2);
    let from_feet = || {
        let q = -feet? / camera_height;
        Some((q, (slope_var + pitch_var) / camera_height.powi(2)))
    };
    let from_head = || {
        // With the camera at head height the head says nothing.
        if above.abs() < 2.0 * config.person_height_std {
            return None;
        }
        let q = head? / above;
        Some((q, head_var(q) / above.powi(2)))
    };
    let (Some(s_feet), Some(s_head)) = (feet, head) else {
        return from_feet().or_else(from_head);
    };
    let a = Vector2::new(-camera_height, above);
    let s = Vector2::new(s_feet, s_head);
    // The height's part of the variance depends on q itself.
    let mut q = ((s_head - s_feet) / config.person_height).max(1e-3);
    let mut result = None;
    for _ in 0..3 {
        let v = Matrix2::new(slope_var + pitch_var, pitch_var, pitch_var, head_var(q));
        let weight = v.try_inverse()?;
        let information = (a.transpose() * weight * a).x;
        q = (a.transpose() * weight * s).x / information;
        let residual = s - a * q;
        let contradiction = (residual.transpose() * weight * residual).x;
        result = Some((q, 1.0 / information, contradiction));
        q = q.max(1e-3);
    }
    let (q, variance, contradiction) = result?;
    if contradiction <= CONTRADICTION {
        return Some((q, variance));
    }
    // Height above the ground where the upper ray is over the feet.
    let implied = camera_height + s_head * camera_height / (-s_feet).max(1e-6);
    if implied > config.person_height {
        // The head alone, or, where it says nothing, the height of the box:
        // hidden feet make it too small, so this is an upper bound.
        from_head().or(Some((q, variance.max((0.3 * q).powi(2)))))
    } else {
        from_feet()
    }
}

/// Position in the reference frame and its covariance of the object in a box,
/// `None` if the box does not tell it.
pub fn lift_box(
    bbox: &BBox2D,
    is_person: bool,
    calibration: &Calibration,
    config: &CameraLiftConfig,
) -> Option<(Vector3<f64>, Matrix3<f64>)> {
    let k = &calibration.intrinsics;
    let to_reference = &calibration.camera_to_reference;
    let center = to_reference.translation();
    let camera_height = center.z - config.ground_z;
    // Of a camera that lies on its side, is upside down or not given in its
    // optical frame, the lower edge of a box is not where the feet are.
    let upright = -to_reference.rotation()[(2, 1)];
    if camera_height <= 0.05 || upright < MIN_UPRIGHT {
        return None;
    }
    let (x_min, y_min) = (bbox.x_min, bbox.y_min);
    let (x_max, y_max) = (bbox.x_max, bbox.y_max);
    let middle = 0.5 * (x_min + x_max);
    // Horizontal direction and slope of the ray through an edge's middle.
    let slope = |v: f64| {
        let d = to_reference.rotation() * ray(k, middle, v);
        let flat = d.xy().norm();
        (flat > 1e-6).then(|| (d.xy() / flat, d.z / flat))
    };
    let (feet_direction, s_feet) = slope(y_max)?;
    let (_, s_head) = slope(y_min)?;
    let height = y_max - y_min;
    let edge_std = config.edge_std_px.max(config.edge_std_fraction * height);
    let slope_var = (edge_std / k.fy).powi(2);
    let feet = (y_max < f64::from(k.image_height) - BORDER_PX).then_some(s_feet);
    let head = (is_person && y_min > BORDER_PX).then_some(s_head);
    // Feet above the horizon are no feet on this ground.
    let feet = feet.filter(|s| *s < -1e-3);
    let (q, q_var) = match inverse_range(feet, head, camera_height, slope_var, config) {
        Some(found) => found,
        None if is_person && feet.is_none() => {
            let across = (x_max - x_min) / k.fx;
            let q = across / WIDTH.0;
            (q, (q * WIDTH.1 / WIDTH.0).powi(2))
        }
        None => return None,
    };
    if !(q.is_finite() && q > 1.0 / config.max_range) {
        return None;
    }
    let range: f64 = 1.0 / q;
    let along_var = range.powi(4) * q_var + POINT_STD.powi(2);
    let cut = x_min < BORDER_PX || x_max > f64::from(k.image_width) - BORDER_PX;
    // Of somebody at the side of the image, the middle is not known.
    let hidden = if cut { 0.5 * WIDTH.0 } else { 0.0 };
    let across_var = (range * edge_std / k.fx).powi(2) + POINT_STD.powi(2) + hidden.powi(2);
    let direction = feet_direction;
    let across = Vector2::new(-direction.y, direction.x);
    let horizontal =
        direction * direction.transpose() * along_var + across * across.transpose() * across_var;
    let mut covariance = Matrix3::zeros();
    covariance
        .fixed_view_mut::<2, 2>(0, 0)
        .copy_from(&horizontal);
    covariance[(2, 2)] = POINT_STD.powi(2);
    let xy = center.xy() + direction * range;
    let half = if is_person {
        0.5 * config.person_height
    } else {
        0.0
    };
    Some((Vector3::new(xy.x, xy.y, config.ground_z + half), covariance))
}

/// What the box of a detection says about the angles of the camera.
fn box_angles(
    bbox: &BBox2D,
    is_person: bool,
    calibration: &Calibration,
    config: &CameraLiftConfig,
) -> BoxAngles {
    let k = &calibration.intrinsics;
    let (width, height) = (f64::from(k.image_width), f64::from(k.image_height));
    let whole_width = bbox.x_min > BORDER_PX && bbox.x_max < width - BORDER_PX;
    let nothing = BoxAngles {
        pitch: None,
        height_share: 0.0,
        slopes: None,
        whole_width,
    };
    let camera_height = calibration.camera_to_reference.translation().z - config.ground_z;
    // Who sits, crouches or is hidden below is not as tall, and wider for it.
    let aspect = (bbox.x_max - bbox.x_min) / k.fx / ((bbox.y_max - bbox.y_min) / k.fy);
    let whole = whole_width
        && aspect < UPRIGHT
        && bbox.y_min > BORDER_PX
        && bbox.y_max < height - BORDER_PX;
    if !(is_person && whole && camera_height > 0.05) {
        return nothing;
    }
    let rotation = calibration.camera_to_reference.rotation();
    let middle = 0.5 * (bbox.x_min + bbox.x_max);
    let slope = |v: f64| {
        let d = rotation * ray(k, middle, v);
        d.z / d.xy().norm()
    };
    let (feet, head) = (slope(bbox.y_max), slope(bbox.y_min));
    // The camera turns about its own axis: to the side that shows less.
    let axis = rotation * Vector3::z();
    let direction = rotation * ray(k, middle, k.cy);
    let turned = axis.xy().normalize().dot(&direction.xy().normalize());
    let share = camera_height / config.person_height;
    let error = feet + share * (head - feet);
    let edge_std = config
        .edge_std_px
        .max(config.edge_std_fraction * (bbox.y_max - bbox.y_min));
    let variance =
        (edge_std / k.fy).powi(2) * ((1.0 - share).powi(2) + share.powi(2)) / turned.powi(2);
    if !(turned > 0.5 && error.is_finite()) {
        return nothing;
    }
    BoxAngles {
        pitch: Some((error / turned, variance)),
        height_share: share * (head - feet).abs() / turned,
        slopes: Some(BoxSlopes {
            feet: feet / turned,
            head: head / turned,
            std: edge_std / k.fy / turned,
        }),
        whole_width,
    }
}

/// Whether a camera would see somebody at `position` (in its own frame).
/// Closer than `margin_m` to the left and right border it may not.
pub(crate) fn in_view(position: &Vector3<f64>, calibration: &Calibration, margin_m: f64) -> bool {
    let k = &calibration.intrinsics;
    let depth = position.z;
    let reach = |border: f64| (border - k.cx) / k.fx * depth;
    depth > calibration.near_plane
        && position.x > reach(0.0) + margin_m
        && position.x < reach(f64::from(k.image_width)) - margin_m
}

/// A whole person whose box tells no position, mostly as too far away.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FarPerson {
    /// Horizontal direction in the reference frame.
    pub direction: Vector3<f64>,
    pub slopes: BoxSlopes,
}

/// What the boxes of an image tell.
pub(crate) struct Lifted {
    /// Positions in the LiDAR frame. Boxes that tell no position are left out.
    pub batch: LidarBatch,
    /// For each of them, what it says about the camera's angles.
    pub angles: Vec<BoxAngles>,
    /// How many people who are near got no position.
    pub near: UnplacedPeople,
    /// People without a position tell the height of the camera nonetheless.
    pub far: Vec<FarPerson>,
}

/// Turns a camera batch into positions.
pub(crate) fn lift_batch(
    batch: &CameraBatch,
    calibration: &Calibration,
    classes: &ClassMap,
    config: &CameraLiftConfig,
) -> Lifted {
    let to_lidar: RigidTransform3D = inverse(&calibration.lidar_to_reference);
    let rotation = to_lidar.rotation();
    let mut detections = Vec::with_capacity(batch.detections.len());
    let mut angles = Vec::with_capacity(batch.detections.len());
    let mut far = Vec::new();
    let mut near = UnplacedPeople {
        sensor_id: batch.sensor_id.value(),
        camera_height_m: calibration.camera_to_reference.translation().z - config.ground_z,
        boxes: 0,
        without_position: 0,
    };
    for d in &batch.detections {
        let class_label = classes.camera_class(d.class_label);
        let is_person = class_label.map(ClassLabel::value) == Some(config.person_class);
        let lifted = lift_box(&d.bbox, is_person, calibration, config);
        let height = (d.bbox.y_max - d.bbox.y_min) / calibration.intrinsics.fy;
        if is_person && config.person_height < height * SURELY_NEAR * config.max_range {
            near.boxes += 1;
            near.without_position += usize::from(lifted.is_none());
        }
        let box_angles = box_angles(&d.bbox, is_person, calibration, config);
        let Some((position, covariance)) = lifted else {
            if let Some(slopes) = box_angles.slopes {
                let middle = 0.5 * (d.bbox.x_min + d.bbox.x_max);
                let k = &calibration.intrinsics;
                let to_reference = calibration.camera_to_reference.rotation();
                let mut direction = to_reference * ray(k, middle, k.cy);
                direction.z = 0.0;
                far.push(FarPerson {
                    direction: direction.normalize(),
                    slopes,
                });
            }
            continue;
        };
        angles.push(box_angles);
        detections.push(LidarDetection {
            position: to_lidar.transform_position(&position),
            covariance: rotation * covariance * rotation.transpose(),
            class_label,
            score: d.score,
            shape: None,
            appearance: d.appearance.clone(),
            velocity: None,
        });
    }
    let batch = LidarBatch {
        sensor_id: batch.sensor_id,
        sequence: batch.sequence,
        event_time: batch.event_time,
        frame_id: calibration.lidar_frame.clone(),
        detections,
        landmarks: Vec::new(),
        sensor_pose: None,
    };
    Lifted {
        batch,
        angles,
        near,
        far,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use robot_perception_core::FrameId;

    const CAMERA_HEIGHT: f64 = 0.9;

    /// Camera at 0.9 m looking ahead (+x), tilted up by `pitch`.
    fn calibration(pitch: f64) -> Calibration {
        let level = Matrix3::new(0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0);
        let tilt = nalgebra::Rotation3::from_axis_angle(&Vector3::y_axis(), -pitch);
        Calibration {
            tracking_frame: FrameId::new("base"),
            lidar_frame: FrameId::new("lidar"),
            camera_frame: FrameId::new("camera"),
            lidar_to_reference: RigidTransform3D::new(
                Matrix3::identity(),
                Vector3::new(0.0, 0.0, 0.5),
            )
            .unwrap(),
            camera_to_reference: RigidTransform3D::new(
                tilt.matrix() * level,
                Vector3::new(0.1, 0.0, CAMERA_HEIGHT),
            )
            .unwrap(),
            intrinsics: CameraIntrinsics {
                fx: 600.0,
                fy: 600.0,
                cx: 640.0,
                cy: 360.0,
                skew: 0.0,
                image_width: 1280,
                image_height: 720,
            },
            near_plane: 0.1,
        }
    }

    /// The box of an upright person, cut off at the image border.
    fn person(calibration: &Calibration, x: f64, y: f64, bottom: f64, top: f64) -> BBox2D {
        let to_camera = inverse(&calibration.camera_to_reference);
        let pixel = |z| {
            let p = to_camera.transform_position(&Vector3::new(x, y, z));
            calibration.intrinsics.project(&p).unwrap()
        };
        let (feet, head) = (pixel(bottom), pixel(top));
        let half = 0.15 * (feet.y - head.y) + 1.0;
        let middle = 0.5 * (feet.x + head.x);
        BBox2D {
            x_min: middle - half,
            y_min: head.y.max(0.0),
            x_max: middle + half,
            y_max: feet.y.min(720.0),
        }
    }

    fn distance(calibration: &Calibration, bbox: &BBox2D) -> (f64, f64) {
        let config = CameraLiftConfig::default();
        let (p, c) = lift_box(bbox, true, calibration, &config).unwrap();
        ((p.x - 0.1).hypot(p.y), c[(0, 0)].sqrt())
    }

    #[test]
    fn finds_people_with_a_level_and_a_tilted_camera() {
        for pitch in [-0.2, 0.0, 0.15] {
            let calibration = calibration(pitch);
            for (x, y) in [(3.1, 0.4), (6.0, -2.0), (12.0, 1.0)] {
                let bbox = person(&calibration, x, y, 0.0, 1.7);
                let config = CameraLiftConfig::default();
                let (p, c) = lift_box(&bbox, true, &calibration, &config).unwrap();
                assert!(
                    (p.xy() - Vector2::new(x, y)).norm() < 0.1,
                    "{p} at {x}, {y}"
                );
                assert!(c[(0, 0)] > c[(1, 1)], "uncertain along the ray");
            }
        }
    }

    #[test]
    fn tall_small_and_half_hidden_people() {
        let calibration = calibration(0.0);
        // Taller than the mean: within the stated error.
        let (r, std) = distance(&calibration, &person(&calibration, 5.1, 0.0, 0.0, 1.85));
        assert!((r - 5.0).abs() < 2.0 * std, "{r} +- {std}");
        // A child: the feet count.
        let (r, _) = distance(&calibration, &person(&calibration, 5.1, 0.0, 0.0, 1.1));
        assert!((r - 5.0).abs() < 0.1, "{r}");
        // Hidden up to the waist: the ground alone would say 45 m.
        let (r, std) = distance(&calibration, &person(&calibration, 5.1, 0.0, 0.8, 1.7));
        assert!((r - 5.0).abs() < 0.2 && std > 0.3, "{r} +- {std}");
    }

    #[test]
    fn boxes_cut_off_by_the_image() {
        let calibration = calibration(0.0);
        // At 1.2 m the feet are below the image.
        let bbox = person(&calibration, 1.3, 0.0, 0.0, 1.7);
        assert_eq!(bbox.y_max, 720.0);
        let (r, _) = distance(&calibration, &bbox);
        assert!((r - 1.2).abs() < 0.2, "{r}");
        // Right in front, cut off above and below: the width.
        let close = BBox2D {
            x_min: 300.0,
            y_min: 0.0,
            x_max: 850.0,
            y_max: 720.0,
        };
        let (r, std) = distance(&calibration, &close);
        assert!((0.4..0.9).contains(&r) && std > 0.1, "{r} +- {std}");
    }

    #[test]
    fn no_position_without_evidence() {
        let calibration = calibration(0.0);
        let config = CameraLiftConfig::default();
        // Something else above the horizon does not stand on the ground.
        let sign = BBox2D {
            x_min: 600.0,
            y_min: 200.0,
            x_max: 640.0,
            y_max: 300.0,
        };
        assert!(lift_box(&sign, false, &calibration, &config).is_none());
        let far = person(&calibration, 40.0, 0.0, 0.0, 1.7);
        assert!(lift_box(&far, true, &calibration, &config).is_none());
    }

    /// The stated covariance covers the errors it is made for.
    #[test]
    fn covariance_covers_the_errors() {
        let mut state = 7u64;
        let mut normal = || {
            // Sum of twelve uniform numbers.
            (0..12)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (state >> 33) as f64 / (1u64 << 31) as f64
                })
                .sum::<f64>()
                - 6.0
        };
        let nominal = calibration(0.0);
        for range in [3.0, 6.0, 12.0] {
            let mut inside = 0;
            for _ in 0..1000 {
                let actual = calibration(0.01 * normal());
                let mut bbox = person(&actual, 0.1 + range, 0.0, 0.0, 1.7 + 0.1 * normal());
                bbox.y_min += 2.0 * normal();
                bbox.y_max += 2.0 * normal();
                let (r, std) = distance(&nominal, &bbox);
                inside += usize::from((r - range).abs() < 1.96 * std);
            }
            assert!(
                (920..=998).contains(&inside),
                "{inside} of 1000 at {range} m"
            );
        }
    }
}
