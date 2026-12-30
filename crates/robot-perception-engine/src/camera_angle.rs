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
//! both. If one of the two is turned, that shows, but not which of them. With
//! more than a few degrees the two are no longer taken for one person, so all
//! pairs of people at a similar distance are compared: those that are one
//! person agree on the angle, the others are spread. While the robot turns, a
//! time stamp that is off in one of the cameras looks just like an angle, but
//! to the other side when the robot turns the other way. So images taken
//! while it turns count only if both ways give the same angle.

use std::collections::{BTreeMap, BTreeSet};

use nalgebra::{Matrix3, Vector2, Vector3};
use robot_perception_core::{RigidTransform3D, SensorId};
use serde::{Deserialize, Serialize};

use crate::camera_height::BoxSlopes;
use crate::camera_time::{CameraTimeOffset, TimeOffset};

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
    /// Pitch only: the setup seems to be off, but not for long enough yet for
    /// the fault.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub suspected: bool,
}

impl CameraAngle {
    /// Whether the error is surely larger than `limit` (rad); 0 disables.
    pub(crate) fn exceeds(&self, limit: f64) -> bool {
        limit > 0.0 && self.error_rad.abs() - 2.0 * self.std_rad > limit
    }
}

/// Two cameras whose directions are being compared, without an answer yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CameraComparison {
    /// The camera.
    pub sensor_id: u32,
    /// The camera it is compared with.
    pub other_sensor_id: u32,
    /// So many people agree on one angle between the two.
    pub people: usize,
    /// So many have to: at least 8, and more the more agree on another angle
    /// by chance.
    pub needed: usize,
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

/// Two people, each seen by another camera at about the same time.
#[derive(Debug, Clone, Copy, Default)]
struct Pair {
    count: u32,
    sum: f64,
    squares: f64,
    last_ns: i64,
}

/// By how much one camera is turned against another, from pairs of tracks.
#[derive(Debug, Clone, Default)]
struct Turns(BTreeMap<(u64, u64), Pair>);

impl Turns {
    /// Larger angles are not reported (rad) ...
    const MAX_TURN: f64 = 0.35;
    /// ... but looked at up to this one. Cameras that see no one together have
    /// more and more pairs of different people towards large angles: then most
    /// agree at the end of the range, which is no angle found.
    const MAX_PAIR_TURN: f64 = 0.45;
    /// Pairs are followed up to this one: two people who pass each other would
    /// else seem to keep their angle at the end of the range.
    const MAX_SEEN_TURN: f64 = 0.6;
    /// Distances of one person from two boxes differ by less than this factor.
    const MAX_RATIO: f64 = 1.35;
    /// The angle between one person and itself stays the same (rad).
    const MAX_SPREAD: f64 = 0.02;
    /// Pairs agree if they are this close to each other (rad).
    const AGREE: f64 = 0.01;
    /// Pairs of two different people that walk stay alike for a moment only.
    const MIN_COUNT: u32 = 5;
    /// More must agree on the angle found than on any other, by so many times
    /// the square root of those: chance varies that much.
    const CLEARLY: f64 = 3.0;
    /// The newest ones count.
    const MAX_PAIRS: usize = 150;

    fn add(&mut self, tracks: (u64, u64), now: i64, turn: f64) {
        let pair = self.0.entry(tracks).or_default();
        pair.count += 1;
        pair.sum += turn;
        pair.squares += turn * turn;
        pair.last_ns = now;
        if self.0.len() > 4 * Self::MAX_PAIRS {
            let oldest = self.0.iter().min_by_key(|(_, p)| p.last_ns);
            if let Some(tracks) = oldest.map(|(tracks, _)| *tracks) {
                self.0.remove(&tracks);
            }
        }
    }

    /// (angle, its standard deviation, number of people who agree on it), or
    /// how many do and how many would have to.
    fn estimate(&self) -> Result<(f64, f64, usize), Lacking> {
        let mut pairs: Vec<(i64, f64, (u64, u64))> = self
            .0
            .iter()
            .filter(|(_, p)| p.count >= Self::MIN_COUNT)
            .filter_map(|(tracks, p)| {
                let n = f64::from(p.count);
                let mean = p.sum / n;
                let spread = (p.squares / n - mean * mean).max(0.0).sqrt();
                (spread < Self::MAX_SPREAD && mean.abs() < Self::MAX_PAIR_TURN)
                    .then_some((p.last_ns, mean, *tracks))
            })
            .collect();
        pairs.sort_by_key(|(last_ns, ..)| std::cmp::Reverse(*last_ns));
        pairs.truncate(Self::MAX_PAIRS);
        pairs.sort_by(|a, b| a.1.total_cmp(&b.1));
        // The pairs within `AGREE` of an angle.
        let around = |turn: f64| {
            let first = pairs.partition_point(|p| p.1 < turn - Self::AGREE);
            let end = pairs.partition_point(|p| p.1 <= turn + Self::AGREE);
            &pairs[first..end]
        };
        // How many different people they are: somebody next to a group that
        // walks along makes many pairs, but is only one.
        let people = |turn: f64| {
            let near = around(turn);
            let count = |id: fn(&(u64, u64)) -> u64| {
                let ids: BTreeSet<u64> = near.iter().map(|(.., tracks)| id(tracks)).collect();
                ids.len()
            };
            count(|t| t.0).min(count(|t| t.1))
        };
        let counted: Vec<(usize, f64)> = pairs.iter().map(|p| (people(p.1), p.1)).collect();
        let (agree, peak) = *counted
            .iter()
            .max_by_key(|(agree, _)| *agree)
            .ok_or(Lacking::NOBODY)?;
        let others = counted
            .iter()
            .filter(|(_, turn)| (*turn - peak).abs() > 2.0 * Self::AGREE)
            .map(|(agree, _)| *agree)
            .max()
            .unwrap_or(0) as f64;
        let clear = (others + Self::CLEARLY * others.sqrt()).ceil() as usize;
        let needed = clear.max(People::MIN_PEOPLE);
        if agree < needed || peak.abs() > Self::MAX_TURN {
            return Err(Lacking {
                people: agree,
                needed,
            });
        }
        let near: Vec<f64> = around(peak).iter().map(|(_, turn, _)| *turn).collect();
        let middle = near[near.len() / 2];
        let mut off: Vec<f64> = near.iter().map(|turn| (turn - middle).abs()).collect();
        off.sort_by(f64::total_cmp);
        let std = 1.25 * 1.4826 * off[off.len() / 2] / (agree as f64).sqrt();
        Ok((middle, std, agree))
    }
}

/// People who agree on an angle that is not sure yet, and how many it takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Lacking {
    people: usize,
    needed: usize,
}

impl Lacking {
    const NOBODY: Self = Self {
        people: 0,
        needed: People::MIN_PEOPLE,
    };

    fn share(&self) -> f64 {
        self.people as f64 / self.needed as f64
    }
}

/// How the robot moves while an image is taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Motion {
    Steady,
    Left,
    Right,
}

/// The turns between two cameras, by how the robot moved.
#[derive(Debug, Clone, Default)]
struct TurnsByMotion {
    steady: Turns,
    left: Turns,
    right: Turns,
}

impl TurnsByMotion {
    /// Angles that differ by less (rad) between turning left and right are the
    /// same one. More, and the time stamps of a camera are off.
    const SAME: f64 = 0.02;

    fn of(&mut self, motion: Motion) -> &mut Turns {
        match motion {
            Motion::Steady => &mut self.steady,
            Motion::Left => &mut self.left,
            Motion::Right => &mut self.right,
        }
    }

    fn estimate(&self) -> Result<(f64, f64, usize), Lacking> {
        self.steady.estimate().or_else(|steady| {
            let further = |a: Lacking, b: Lacking| if a.share() > b.share() { a } else { b };
            match (self.left.estimate(), self.right.estimate()) {
                (Ok(left), Ok(right)) => {
                    let apart = 0.5 * (left.0 - right.0).abs();
                    if 2.0 * apart >= Self::SAME {
                        return Err(steady);
                    }
                    let std = (0.5 * left.1.hypot(right.1)).hypot(apart);
                    Ok((0.5 * (left.0 + right.0), std, left.2.max(right.2)))
                }
                // Both ways are needed: the one that lacks more counts.
                (Err(left), Err(right)) => {
                    let less = if left.share() < right.share() {
                        left
                    } else {
                        right
                    };
                    Err(further(less, steady))
                }
                (Err(one), Ok(_)) | (Ok(_), Err(one)) => Err(further(one, steady)),
            }
        })
    }
}

/// Where a person was seen last, by which camera.
#[derive(Debug, Clone)]
struct Seen {
    track_id: u64,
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

/// What is known of the angles of a camera.
#[derive(Debug, Clone, Default)]
pub(crate) struct FoundAngles {
    pub pitch: Option<CameraAngle>,
    /// Against each camera that sees some of the same people ...
    pub yaw: Vec<CameraAngle>,
    /// ... and those for which that is not sure yet.
    pub pending: Vec<CameraComparison>,
}

/// The angles of all cameras.
#[derive(Debug, Clone, Default)]
pub(crate) struct CameraAngles {
    pitch: BTreeMap<SensorId, People>,
    /// By (camera, other camera), the smaller id first.
    yaw: BTreeMap<(SensorId, SensorId), TurnsByMotion>,
    /// The same for the time stamps.
    time: BTreeMap<(SensorId, SensorId), TimeOffset>,
    /// By camera: who was in its last image.
    last: BTreeMap<SensorId, Vec<Seen>>,
    /// By camera: when its last image was taken, and how it was turned.
    turned: BTreeMap<SensorId, (i64, Matrix3<f64>)>,
}

impl CameraAngles {
    /// Two images this far apart (ns) show a person in about the same place.
    const SAME_TIME_NS: i64 = 100_000_000;
    /// A robot that turns faster (rad/s) is not steady: a time stamp that is
    /// 0.1 s off is then an angle at the limit of the fault.
    const MAX_TURN_RATE: f64 = 0.2;
    /// Images further apart (ns) do not tell how fast the robot turns.
    const MAX_GAP_NS: i64 = 1_000_000_000;
    /// Mean height of the people around, relative to the one configured.
    const MEAN_HEIGHT_STD: f64 = 0.03;

    /// `pose`: where the camera is in the tracking frame. `height_std`: relative
    /// deviation of people's heights.
    pub(crate) fn update(
        &mut self,
        sensor: SensorId,
        now: i64,
        pose: &RigidTransform3D,
        people: &[SeenPerson],
        height_std: f64,
    ) -> FoundAngles {
        let eye = pose.translation();
        let motion = self.motion(sensor, now, pose);
        self.last.retain(|_, seen| {
            (seen.first()).is_some_and(|s| (now - s.now).abs() <= Self::SAME_TIME_NS)
        });
        self.last.remove(&sensor);
        let mut in_view = Vec::new();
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
            let (Some((motion, rate)), true) = (motion, person.angles.whole_width) else {
                continue;
            };
            for (other_sensor, seen) in &self.last {
                for other in seen {
                    let then = other.position + person.velocity * ((now - other.now) as f64 * 1e-9);
                    let (here, there) = ((person.position - eye).xy(), (then - eye).xy());
                    let (near, far) =
                        (here.norm().min(there.norm()), here.norm().max(there.norm()));
                    // Positive if this camera sees the person further left.
                    let turn = angle(&there, &here);
                    if near < 1.0
                        || far > near * Turns::MAX_RATIO
                        || turn.abs() > Turns::MAX_SEEN_TURN
                    {
                        continue;
                    }
                    let (key, tracks, turn) = if sensor < *other_sensor {
                        (
                            (sensor, *other_sensor),
                            (person.track_id, other.track_id),
                            turn,
                        )
                    } else {
                        (
                            (*other_sensor, sensor),
                            (other.track_id, person.track_id),
                            -turn,
                        )
                    };
                    let turns = self.yaw.entry(key).or_default().of(motion);
                    turns.add(tracks, now, turn);
                    self.time
                        .entry(key)
                        .or_default()
                        .add(tracks, now, turn, rate);
                }
            }
            in_view.push(Seen {
                track_id: person.track_id,
                now,
                position: person.position,
            });
        }
        self.last.insert(sensor, in_view);
        let found = |(error_rad, std_rad, people)| CameraAngle {
            sensor_id: sensor.value(),
            other_sensor_id: None,
            error_rad,
            std_rad,
            people,
            suspected: false,
        };
        let pitch = self
            .pitch
            .get(&sensor)
            .and_then(|p| p.estimate(height_std, Self::MEAN_HEIGHT_STD))
            .map(found);
        let (mut yaw, mut pending) = (Vec::new(), Vec::new());
        for ((a, b), turns) in &self.yaw {
            let (other, sign) = match sensor {
                _ if *a == sensor => (b.value(), 1.0),
                _ if *b == sensor => (a.value(), -1.0),
                _ => continue,
            };
            match turns.estimate() {
                Ok(estimate) => {
                    let estimate = found(estimate);
                    yaw.push(CameraAngle {
                        other_sensor_id: Some(other),
                        error_rad: sign * estimate.error_rad,
                        ..estimate
                    });
                }
                Err(lacking) if lacking.people > 0 => pending.push(CameraComparison {
                    sensor_id: sensor.value(),
                    other_sensor_id: other,
                    people: lacking.people,
                    needed: lacking.needed,
                }),
                Err(_) => {}
            }
        }
        FoundAngles {
            pitch,
            yaw,
            pending,
        }
    }

    /// By how much the time stamps of the camera are off from the others.
    pub(crate) fn time_offsets(&mut self, sensor: SensorId, now: i64) -> Vec<CameraTimeOffset> {
        self.time
            .iter_mut()
            .filter(|((a, b), _)| *a == sensor || *b == sensor)
            .filter_map(|((a, b), offset)| {
                let (offset_s, std_s, people) = offset.estimate(now)?;
                let (other, sign) = if *a == sensor { (b, 1.0) } else { (a, -1.0) };
                Some(CameraTimeOffset {
                    sensor_id: sensor.value(),
                    other_sensor_id: other.value(),
                    offset_s: sign * offset_s,
                    std_s,
                    people,
                })
            })
            .collect()
    }

    /// How the robot has moved since the last image of the camera, and how
    /// fast it turned (rad/s, positive to the left).
    fn motion(
        &mut self,
        sensor: SensorId,
        now: i64,
        pose: &RigidTransform3D,
    ) -> Option<(Motion, f64)> {
        let rotation = *pose.rotation();
        let (then, before) = self.turned.insert(sensor, (now, rotation))?;
        let passed = now - then;
        if !(1..=Self::MAX_GAP_NS).contains(&passed) {
            return None;
        }
        let turn = rotation * before.transpose();
        let turn = (turn[(1, 0)] - turn[(0, 1)]).atan2(turn[(0, 0)] + turn[(1, 1)]);
        let rate = turn / (passed as f64 * 1e-9);
        let motion = if rate.abs() < Self::MAX_TURN_RATE {
            Motion::Steady
        } else if rate > 0.0 {
            Motion::Left
        } else {
            Motion::Right
        };
        Some((motion, rate))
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

    #[test]
    fn people_agree_on_a_turn_and_different_ones_do_not() {
        let turns = |same: u64, turn: f64| {
            let mut turns = Turns::default();
            for a in 0..10u64 {
                for b in 0..10u64 {
                    // Different ones are more often far apart.
                    let other = (((a * 37 + b * 91) % 89) as f64 / 89.0).sqrt() * 0.44;
                    let value = if a == b && a < same { turn } else { other };
                    for n in 0..6 {
                        turns.add((a, 100 + b), n, value + 0.002 * (n % 2) as f64);
                    }
                }
            }
            turns.estimate()
        };
        let (turn, std, people) = turns(10, 0.12).unwrap();
        assert!((turn - 0.121).abs() < 0.01 && std < 0.01 && people >= 10);
        let lacking = turns(0, 0.0).unwrap_err();
        assert!(
            lacking.people > 0 && lacking.people < lacking.needed,
            "{lacking:?}"
        );
        let lacking = turns(5, 0.12).unwrap_err();
        assert!(lacking.people >= 5 && lacking.needed >= 8, "{lacking:?}");
        // One person next to a group that walks along.
        let mut one = Turns::default();
        for b in 0..12 {
            for n in 0..6 {
                one.add((1, b), n, 0.1);
            }
        }
        assert_eq!(one.estimate().unwrap_err().people, 1);
        assert_eq!(Turns::default().estimate(), Err(Lacking::NOBODY));
    }

    #[test]
    fn a_time_stamp_that_is_off_is_not_an_angle() {
        // 20 people whom both cameras see while the robot turns at 1 rad/s to
        // the left and then to the right, one image each 0.1 s.
        let found = |turned: f64, late_s: f64, ways: &[f64]| {
            let mut angles = CameraAngles::default();
            let (mut heading, mut now, mut last) = (0.0, 0, Vec::new());
            for (way, rate) in ways.iter().enumerate() {
                for k in 0..10 {
                    now += 100_000_000;
                    heading += rate * 0.1;
                    let rotation = nalgebra::Rotation3::from_euler_angles(0.0, 0.0, heading);
                    let rotation = rotation.into_inner();
                    let pose = RigidTransform3D::new(rotation, Vector3::zeros()).unwrap();
                    for camera in 0..2u32 {
                        let off = f64::from(camera) * (turned + rate * late_s);
                        let people: Vec<SeenPerson> = (0..20u32)
                            .map(|id| {
                                let speed = 0.05 * (f64::from(id * 7 % 20) - 9.5);
                                let place = 0.06 * f64::from(id * id * 7 % 101);
                                let at = place + 0.1 * speed * f64::from(k) + off;
                                SeenPerson {
                                    track_id: (way as u64 * 2 + u64::from(camera)) * 100
                                        + u64::from(id),
                                    position: 5.0 * Vector3::new(at.cos(), at.sin(), 0.0),
                                    velocity: 5.0 * speed * Vector3::new(-at.sin(), at.cos(), 0.0),
                                    angles: BoxAngles {
                                        pitch: None,
                                        height_share: 0.0,
                                        slopes: None,
                                        whole_width: true,
                                    },
                                }
                            })
                            .collect();
                        last = angles
                            .update(SensorId::new(camera), now, &pose, &people, 0.04)
                            .yaw;
                    }
                }
            }
            last.first().map(|a| a.error_rad)
        };
        for ways in [&[0.0][..], &[1.0, -1.0], &[1.0, -1.0, 0.1]] {
            let error = found(0.1, 0.0, ways).expect("a turned camera");
            assert!((error - 0.1).abs() < 0.01, "{ways:?}: {error}");
        }
        // It could be either.
        assert_eq!(found(0.1, 0.0, &[1.0]), None);
        assert_eq!(found(0.0, 0.1, &[1.0]), None);
        assert_eq!(found(0.0, 0.1, &[1.0, -1.0]), None);
        // The robot stands again.
        let error = found(0.0, 0.1, &[1.0, -1.0, 0.0]).unwrap();
        assert!(error.abs() < 0.01, "{error}");
    }
}
