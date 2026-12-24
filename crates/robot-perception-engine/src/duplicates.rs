//! One object reported as two classes.
//!
//! A detector that is unsure whether something is a bus or a truck often
//! returns both boxes, and each becomes a track of its class. Real objects of
//! different classes do not share ground: when the footprints of two such
//! tracks overlap clearly, [`mark_duplicates`] marks the weaker one as a
//! duplicate of the other. Both stay tracked, so the id survives when the
//! detector changes its mind; a consumer that wants one track per object skips
//! the marked ones.

use std::collections::{HashMap, HashSet};

use nalgebra::{Vector2, Vector3};

use crate::engine::TrackOutput;
use crate::geometry::Box3DShape;

/// Confidence a marked track must have more than the one it duplicates to
/// take its place, so that two similar tracks do not alternate.
const HOLD_CONFIDENCE: f64 = 0.1;

type Polygon = Vec<Vector2<f64>>;

fn cross(o: &Vector2<f64>, a: &Vector2<f64>, b: &Vector2<f64>) -> f64 {
    (a - o).perp(&(b - o))
}

/// The convex hull of a box's corners seen from above, counterclockwise.
fn footprint(shape: &Box3DShape, position: &[f64]) -> Polygon {
    let center = Vector3::new(position[0], position[1], position[2]);
    let mut points: Polygon = shape.corners_at(&center).iter().map(|c| c.xy()).collect();
    points.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    let half = |points: &mut dyn Iterator<Item = &Vector2<f64>>| {
        let mut hull: Polygon = Vec::new();
        for p in points {
            while hull.len() >= 2 && cross(&hull[hull.len() - 2], &hull[hull.len() - 1], p) <= 0.0 {
                hull.pop();
            }
            hull.push(*p);
        }
        hull.pop();
        hull
    };
    let mut hull = half(&mut points.iter());
    hull.extend(half(&mut points.iter().rev()));
    hull
}

fn area(polygon: &Polygon) -> f64 {
    let n = polygon.len();
    0.5 * (0..n)
        .map(|k| polygon[k].perp(&polygon[(k + 1) % n]))
        .sum::<f64>()
}

/// The part of a convex polygon inside another (Sutherland-Hodgman).
fn intersection(subject: &Polygon, clip: &Polygon) -> Polygon {
    let mut out = subject.clone();
    for k in 0..clip.len() {
        let (a, b) = (clip[k], clip[(k + 1) % clip.len()]);
        let input = std::mem::take(&mut out);
        for (i, p) in input.iter().enumerate() {
            let previous = &input[(i + input.len() - 1) % input.len()];
            let (d, d_previous) = (cross(&a, &b, p), cross(&a, &b, previous));
            if (d >= 0.0) != (d_previous >= 0.0) {
                out.push(previous + (p - previous) * (d_previous / (d_previous - d)));
            }
            if d >= 0.0 {
                out.push(*p);
            }
        }
    }
    out
}

/// Intersection over union of two footprints.
fn iou(a: &Polygon, b: &Polygon) -> f64 {
    // Relative to a corner of `a`: far from the origin the areas lose digits.
    let Some(origin) = a.first().copied() else {
        return 0.0;
    };
    let shifted = |p: &Polygon| -> Polygon { p.iter().map(|v| v - origin).collect() };
    let (a, b) = (shifted(a), shifted(b));
    let common = area(&intersection(&a, &b));
    let union = area(&a) + area(&b) - common;
    if union > 0.0 {
        common / union
    } else {
        0.0
    }
}

/// Sets [`TrackOutput::duplicate_of`] of every track whose footprint overlaps
/// a stronger track of another known class by more than `min_iou`.
///
/// Confirmed tracks come before others, then the more confident one. `shown`
/// holds the ids left unmarked at the previous call, which keep their place
/// against a slightly more confident track; it is updated.
pub(crate) fn mark_duplicates<'a>(
    tracks: &mut [TrackOutput],
    shape_of: impl Fn(u64) -> Option<&'a Box3DShape>,
    min_iou: f64,
    shown: &mut HashSet<u64>,
) {
    let strength = |t: &TrackOutput| {
        let hold = if shown.contains(&t.track_id) {
            HOLD_CONFIDENCE
        } else {
            0.0
        };
        (
            t.lifecycle == "confirmed",
            t.confidence.unwrap_or(0.0) + hold,
        )
    };
    let mut order: Vec<usize> = (0..tracks.len()).collect();
    order.sort_by(|&i, &j| {
        let (a, b) = (strength(&tracks[i]), strength(&tracks[j]));
        b.0.cmp(&a.0)
            .then(b.1.total_cmp(&a.1))
            .then(tracks[i].track_id.cmp(&tracks[j].track_id))
    });
    let footprints: HashMap<usize, (Polygon, f64)> = order
        .iter()
        .filter(|&&i| tracks[i].class_label.is_some())
        .filter_map(|&i| {
            let shape = shape_of(tracks[i].track_id)?;
            let radius = shape
                .corner_offsets
                .iter()
                .map(|c| c.xy().norm())
                .fold(0.0, f64::max);
            Some((i, (footprint(shape, &tracks[i].position), radius)))
        })
        .collect();
    let mut kept: Vec<usize> = Vec::new();
    for &i in &order {
        let Some((polygon, radius)) = footprints.get(&i) else {
            continue;
        };
        let original = kept.iter().copied().find(|&k| {
            let (other, other_radius) = &footprints[&k];
            let (p, q) = (&tracks[i].position, &tracks[k].position);
            tracks[i].class_label != tracks[k].class_label
                && (p[0] - q[0]).hypot(p[1] - q[1]) < radius + other_radius
                && iou(polygon, other) > min_iou
        });
        match original {
            Some(k) => tracks[i].duplicate_of = Some(tracks[k].track_id),
            None => kept.push(i),
        }
    }
    *shown = tracks
        .iter()
        .filter(|t| t.duplicate_of.is_none())
        .map(|t| t.track_id)
        .collect();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::BoxDimensions;
    use nalgebra::Matrix3;

    fn shape(length: f64, width: f64, yaw: f64) -> Box3DShape {
        let (s, c) = yaw.sin_cos();
        Box3DShape::axis_aligned(BoxDimensions {
            height: 1.5,
            width,
            length,
        })
        .unwrap()
        .transformed(&Matrix3::new(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0))
    }

    fn overlap(a: (&Box3DShape, [f64; 3]), b: (&Box3DShape, [f64; 3])) -> f64 {
        iou(&footprint(a.0, &a.1), &footprint(b.0, &b.1))
    }

    #[test]
    fn overlap_of_boxes_seen_from_above() {
        let car = shape(4.0, 2.0, 0.0);
        let at = |x: f64, y: f64| [1.0e4 + x, -2.0e4 + y, 0.7];
        assert!((overlap((&car, at(0.0, 0.0)), (&car, at(0.0, 0.0))) - 1.0).abs() < 1e-9);
        // Half of the length in common: 4 of 12 m^2.
        assert!((overlap((&car, at(0.0, 0.0)), (&car, at(2.0, 0.0))) - 1.0 / 3.0).abs() < 1e-9);
        assert_eq!(overlap((&car, at(0.0, 0.0)), (&car, at(0.0, 2.5))), 0.0);
        // Crossing at a right angle: 2 x 2 of 8 + 8 - 4.
        let turned = shape(4.0, 2.0, std::f64::consts::FRAC_PI_2);
        assert!((overlap((&car, at(0.0, 0.0)), (&turned, at(0.0, 0.0))) - 1.0 / 3.0).abs() < 1e-9);
        // One inside the other, turned by 45 degrees: 1 of 8 m^2.
        let small = shape(1.0, 1.0, std::f64::consts::FRAC_PI_4);
        assert!((overlap((&car, at(0.0, 0.0)), (&small, at(0.5, 0.0))) - 0.125).abs() < 1e-9);
    }

    const BUS: u32 = 10;
    const TRUCK: u32 = 5;
    const PERSON: u32 = 2;

    /// `(class, x, y, length, width, score)`.
    type Detection = (u32, f64, f64, f64, f64, f64);
    /// `(class, track id, duplicate of)`.
    type Track = (u32, u64, Option<u64>);

    /// The engine's tracks after each scan.
    fn run(scans: &[Vec<Detection>]) -> Vec<Vec<Track>> {
        use crate::geometry::{Calibration, CameraIntrinsics};
        use crate::input::{EngineBatch, LidarBatch, LidarDetection};
        use robot_perception_core::{ClassLabel, RigidTransform3D, SensorId, Timestamp};
        let calibration = Calibration {
            tracking_frame: "world".into(),
            lidar_frame: "lidar".into(),
            camera_frame: "cam".into(),
            lidar_to_reference: RigidTransform3D::identity(),
            camera_to_reference: RigidTransform3D::identity(),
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
        };
        let config = crate::EngineConfig {
            mode: crate::TrackingMode::LidarOnly,
            ..crate::EngineConfig::default()
        };
        let mut engine = crate::CameraAssistedLidarEngine::new(config, calibration, None).unwrap();
        for (k, scan) in scans.iter().enumerate() {
            let time = Timestamp::from_nanos(k as i64 * 100_000_000);
            let detections = scan
                .iter()
                .map(|&(class, x, y, length, width, score)| LidarDetection {
                    position: Vector3::new(x, y, 0.0),
                    covariance: Matrix3::identity() * 0.01,
                    class_label: Some(ClassLabel::new(class)),
                    score,
                    shape: Some(shape(length, width, 0.0)),
                    appearance: None,
                    velocity: None,
                })
                .collect();
            let batch = LidarBatch {
                sensor_id: SensorId::new(1),
                sequence: k as u64,
                event_time: time,
                frame_id: "lidar".into(),
                detections,
                landmarks: Vec::new(),
                sensor_pose: None,
            };
            engine.ingest(EngineBatch::Lidar(batch), time);
        }
        engine.flush().unwrap();
        engine
            .lidar_frames()
            .iter()
            .map(|f| {
                let mut tracks: Vec<_> = f
                    .tracks
                    .iter()
                    .map(|t| (t.class_label.unwrap(), t.track_id, t.duplicate_of))
                    .collect();
                tracks.sort();
                tracks
            })
            .collect()
    }

    #[test]
    fn a_bus_also_seen_as_a_truck_is_one_object() {
        let scan = vec![
            (BUS, 10.0, 0.0, 11.0, 3.0, 0.6),
            (TRUCK, 10.6, 0.1, 9.0, 2.9, 0.4),
            // Someone right next to it, and another truck behind it.
            (PERSON, 10.0, 1.9, 0.6, 0.6, 0.3),
            (TRUCK, 20.5, 0.0, 9.0, 2.9, 0.4),
        ];
        let frames = run(&vec![scan; 6]);
        let last = frames.last().unwrap();
        let bus = last.iter().find(|t| t.0 == BUS).unwrap();
        assert_eq!(last.len(), 4);
        assert_eq!(bus.2, None);
        let marked: Vec<_> = last.iter().filter(|t| t.2.is_some()).collect();
        assert_eq!(marked.len(), 1, "{last:?}");
        assert_eq!((marked[0].0, marked[0].2), (TRUCK, Some(bus.1)));
    }

    #[test]
    fn a_wavering_detector_does_not_make_the_reported_track_alternate() {
        let scan = |bus: f64, truck: f64| {
            vec![
                (BUS, 10.0, 0.0, 11.0, 3.0, bus),
                (TRUCK, 10.0, 0.0, 10.0, 3.0, truck),
            ]
        };
        let shown = |frames: &[Vec<Track>]| -> Vec<u32> {
            frames[4..]
                .iter()
                .map(|f| {
                    let left: Vec<_> = f.iter().filter(|t| t.2.is_none()).collect();
                    assert_eq!(left.len(), 1, "{f:?}");
                    left[0].0
                })
                .collect()
        };
        // The scores change places at every scan: the first choice stays.
        let wavering: Vec<_> = (0..20)
            .map(|k| {
                if k % 2 == 0 {
                    scan(0.55, 0.45)
                } else {
                    scan(0.45, 0.55)
                }
            })
            .collect();
        assert!(shown(&run(&wavering)).windows(2).all(|w| w[0] == w[1]));
        // Clear evidence for the other class: it takes over once, and the
        // bus track keeps its id underneath.
        let turning: Vec<_> = (0..20)
            .map(|k| {
                if k < 8 {
                    scan(0.7, 0.3)
                } else {
                    scan(0.2, 0.8)
                }
            })
            .collect();
        let frames = run(&turning);
        let classes = shown(&frames);
        assert_eq!((classes[0], *classes.last().unwrap()), (BUS, TRUCK));
        assert_eq!(classes.windows(2).filter(|w| w[0] != w[1]).count(), 1);
        let bus_id = |f: &Vec<Track>| f.iter().find(|t| t.0 == BUS).unwrap().1;
        assert_eq!(bus_id(&frames[4]), bus_id(frames.last().unwrap()));
    }
}
