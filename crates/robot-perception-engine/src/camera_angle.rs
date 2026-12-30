//! Finds out that a camera does not look where the setup says
//! ([`crate::TrackingMode::CameraOnly`]), from the people it sees.
//!
//! **Pitch.** With the camera at height `c`, people of height `H` and
//! `q = 1 / distance`, the slopes of the rays through feet and head are
//! `s_feet = -c q + e` and `s_head = (H - c) q + e` (see [`crate::lift`]).
//! So `e = s_feet + c / H (s_head - s_feet)` is the error of the pitch, from
//! every person who is seen whole. A single one is off by the person's own
//! height and wrong by far with hidden feet; the median of many people is not.
//!
//! **Yaw.** Somebody whom two cameras see at once is in the same direction for
//! both. If one of the two is turned, that shows, but not which of them.

use std::collections::{BTreeMap, HashMap};

use nalgebra::{Vector2, Vector3};
use robot_perception_core::SensorId;
use serde::{Deserialize, Serialize};

use crate::camera_height::BoxSlopes;

/// An angle by which a camera seems to be turned against the setup.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CameraAngle {
    /// The camera.
    pub sensor_id: u32,
    /// Yaw only: the camera it was compared with.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub other_sensor_id: Option<u32>,
    /// Pitch: positive if the camera looks further down than the setup says.
    /// Yaw: positive if it looks further to the right, compared with the other
    /// one (rad).
    pub error_rad: f64,
    /// Standard deviation of `error_rad` (rad).
    pub std_rad: f64,
    /// Number of people it was found from.
    pub people: usize,
}

impl CameraAngle {
    /// Whether the error is surely larger than `limit` (rad); 0 disables.
    pub(crate) fn exceeds(&self, limit: f64) -> bool {
        limit > 0.0 && self.error_rad.abs() - 2.0 * self.std_rad > limit
    }
}

/// What a box says about the camera's angles.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BoxAngles {
    /// The pitch error if the person has the mean height, and its variance
    /// from the box alone; `None` for others, and people not seen whole.
    pub pitch: Option<(f64, f64)>,
    /// How much a difference in height, relative to the mean, changes it.
    pub height_share: f64,
    /// The same for the height of the camera, `None` as for `pitch`.
    pub slopes: Option<BoxSlopes>,
    /// Neither side of the box is at the border of the image.
    pub whole_width: bool,
}

/// One person's contribution.
#[derive(Debug, Clone, Copy, Default)]
struct Person {
    count: u32,
    sum: f64,
    variance_sum: f64,
    share_sum: f64,
    last_ns: i64,
}

/// Robust mean over people, who each count once however long they are seen.
#[derive(Debug, Clone, Default)]
struct People(BTreeMap<u64, Person>);

impl People {
    /// Somebody seen less often says too little.
    const MIN_COUNT: u32 = 3;
    const MIN_PEOPLE: usize = 8;
    /// The newest ones count, so that a camera that was bumped into is noticed.
    const MAX_PEOPLE: usize = 40;
    /// Errors of the boxes of one person stay similar: more images than this
    /// do not make them smaller.
    const INDEPENDENT: f64 = 4.0;

    fn add(&mut self, id: u64, now: i64, value: f64, variance: f64, share: f64) {
        let person = self.0.entry(id).or_default();
        person.count += 1;
        person.sum += value;
        person.variance_sum += variance;
        person.share_sum += share;
        person.last_ns = now;
        if self.0.len() > 2 * Self::MAX_PEOPLE {
            let oldest = self.0.iter().min_by_key(|(_, p)| p.last_ns);
            if let Some(id) = oldest.map(|(id, _)| *id) {
                self.0.remove(&id);
            }
        }
    }

    /// (median, its standard deviation, number of people). `height_std` is the
    /// relative deviation of people's heights, `mean_std` that of their mean.
    fn estimate(&self, height_std: f64, mean_std: f64) -> Option<(f64, f64, usize)> {
        let mut people: Vec<&Person> = self
            .0
            .values()
            .filter(|p| p.count >= Self::MIN_COUNT)
            .collect();
        if people.len() < Self::MIN_PEOPLE {
            return None;
        }
        people.sort_by_key(|p| std::cmp::Reverse(p.last_ns));
        people.truncate(Self::MAX_PEOPLE);
        // (value, weight)
        let mut values: Vec<(f64, f64)> = Vec::with_capacity(people.len());
        let (mut weights, mut squares, mut shares) = (0.0, 0.0, 0.0);
        for p in people {
            let n = f64::from(p.count);
            let share = p.share_sum / n;
            let variance =
                p.variance_sum / n / n.min(Self::INDEPENDENT) + (share * height_std).powi(2);
            let weight = 1.0 / variance.max(1e-8);
            values.push((p.sum / n, weight));
            weights += weight;
            squares += weight * weight;
            shares += weight * share;
        }
        let middle = weighted_median(&mut values);
        let mut off: Vec<(f64, f64)> = values
            .iter()
            .map(|(value, weight)| ((value - middle).abs(), *weight))
            .collect();
        let spread = 1.4826 * weighted_median(&mut off);
        let effective = weights * weights / squares;
        // 1.25: a median is that much less exact than a mean.
        let of_median = 1.25 * spread / effective.sqrt();
        let of_mean_height = shares / weights * mean_std;
        Some((middle, of_median.hypot(of_mean_height), values.len()))
    }
}

fn weighted_median(values: &mut [(f64, f64)]) -> f64 {
    values.sort_by(|a, b| a.0.total_cmp(&b.0));
    let half = 0.5 * values.iter().map(|(_, weight)| weight).sum::<f64>();
    let mut sum = 0.0;
    for (value, weight) in values.iter() {
        sum += weight;
        if sum >= half {
            return *value;
        }
    }
    0.0
}

/// Where a person was seen last, by which camera.
#[derive(Debug, Clone)]
struct Seen {
    sensor: SensorId,
    now: i64,
    position: Vector3<f64>,
}

/// A detection that belongs to a track, in the tracking frame.
#[derive(Debug, Clone)]
pub(crate) struct SeenPerson {
    pub track_id: u64,
    pub position: Vector3<f64>,
    pub velocity: Vector3<f64>,
    pub angles: BoxAngles,
}

/// The angles of all cameras.
#[derive(Debug, Clone, Default)]
pub(crate) struct CameraAngles {
    pitch: BTreeMap<SensorId, People>,
    /// By (camera, other camera), the smaller id first.
    yaw: BTreeMap<(SensorId, SensorId), People>,
    last: HashMap<u64, Vec<Seen>>,
}

impl CameraAngles {
    /// Two images this far apart (ns) show a person in about the same place.
    const SAME_TIME_NS: i64 = 100_000_000;
    /// Mean height of the people around, relative to the one configured.
    const MEAN_HEIGHT_STD: f64 = 0.03;

    /// `eye`: where the camera is in the tracking frame. `height_std`: relative
    /// deviation of people's heights.
    pub(crate) fn update(
        &mut self,
        sensor: SensorId,
        now: i64,
        eye: &Vector3<f64>,
        people: &[SeenPerson],
        height_std: f64,
    ) -> (Option<CameraAngle>, Vec<CameraAngle>) {
        self.last.retain(|_, seen| {
            seen.retain(|s| (now - s.now).abs() <= Self::SAME_TIME_NS);
            !seen.is_empty()
        });
        for person in people {
            if let Some((value, variance)) = person.angles.pitch {
                self.pitch.entry(sensor).or_default().add(
                    person.track_id,
                    now,
                    value,
                    variance,
                    person.angles.height_share,
                );
            }
            if !person.angles.whole_width {
                continue;
            }
            let seen = self.last.entry(person.track_id).or_default();
            for other in seen.iter().filter(|s| s.sensor != sensor) {
                let then = other.position + person.velocity * ((now - other.now) as f64 * 1e-9);
                let (here, there) = ((person.position - eye).xy(), (then - eye).xy());
                if here.norm() < 1.0 || there.norm() < 1.0 {
                    continue;
                }
                // Positive if this camera sees the person further left.
                let turn = angle(&there, &here);
                let (key, turn) = if sensor < other.sensor {
                    ((sensor, other.sensor), turn)
                } else {
                    ((other.sensor, sensor), -turn)
                };
                let variance = (0.1 / here.norm()).powi(2);
                let pair = self.yaw.entry(key).or_default();
                pair.add(person.track_id, now, turn, variance, 0.0);
            }
            seen.retain(|s| s.sensor != sensor);
            seen.push(Seen {
                sensor,
                now,
                position: person.position,
            });
        }
        let found = |(error_rad, std_rad, people)| CameraAngle {
            sensor_id: sensor.value(),
            other_sensor_id: None,
            error_rad,
            std_rad,
            people,
        };
        let pitch = self
            .pitch
            .get(&sensor)
            .and_then(|p| p.estimate(height_std, Self::MEAN_HEIGHT_STD))
            .map(found);
        let yaw = self
            .yaw
            .iter()
            .filter(|((a, b), _)| *a == sensor || *b == sensor)
            .filter_map(|((a, b), people)| {
                let estimate = found(people.estimate(0.0, 0.0)?);
                let (other, sign) = if *a == sensor { (b, 1.0) } else { (a, -1.0) };
                Some(CameraAngle {
                    other_sensor_id: Some(other.value()),
                    error_rad: sign * estimate.error_rad,
                    ..estimate
                })
            })
            .collect();
        (pitch, yaw)
    }
}

/// Angle from `a` to `b`, positive to the left.
fn angle(a: &Vector2<f64>, b: &Vector2<f64>) -> f64 {
    (a.x * b.y - a.y * b.x).atan2(a.dot(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_newest_people_count_and_a_few_odd_ones_do_not() {
        let mut people = People::default();
        for id in 0..120u64 {
            // Bumped into after the 60th person; every fifth has hidden feet.
            let error = if id < 60 { 0.0 } else { 0.05 };
            let odd = if id % 5 == 0 { 0.08 } else { 0.0 };
            let own = 0.004 * ((id * 7 % 11) as f64 / 5.0 - 1.0);
            for _ in 0..5 {
                people.add(id, id as i64, error + odd + own, 1e-6, 0.1);
            }
            let found = people.estimate(0.06, 0.03);
            assert_eq!(found.is_some(), id >= 7);
            let (value, std, _) = found.unwrap_or((0.0, 1.0, 0));
            if id == 59 || id == 119 {
                assert!((value - error).abs() < 0.003, "{id}: {value}");
                assert!(std < 0.005, "{std}");
            }
        }
        assert!(people.0.len() <= 2 * People::MAX_PEOPLE);
    }
}
