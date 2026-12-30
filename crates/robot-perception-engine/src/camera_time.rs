//! Finds out that the time stamps of two cameras do not belong together
//! ([`crate::TrackingMode::CameraOnly`]), from people whom both see while the
//! robot turns.
//!
//! An image that is stamped `d` too late is put to where the robot looks `d`
//! later. At a turn rate `w` everybody in it is off by the angle `w d`, on top
//! of the angle `e` by which the camera may be turned against the setup. For
//! every pair of people, one of each camera, the angle between them is
//! followed; those that are one person agree on `e + w d`. That tells `d` once
//! the robot has turned at different rates, best to the left and to the right.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

/// By how much the time stamps of two cameras seem to be apart.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CameraTimeOffset {
    /// The camera.
    pub sensor_id: u32,
    /// The camera it was compared with.
    pub other_sensor_id: u32,
    /// Positive if the time stamps of this camera are later than those of the
    /// other one for the same moment (s).
    pub offset_s: f64,
    /// Standard deviation of `offset_s` (s).
    pub std_s: f64,
    /// Number of people it was found from.
    pub people: usize,
}

impl CameraTimeOffset {
    /// Whether the offset is surely larger than `limit` (s); 0 disables.
    pub(crate) fn exceeds(&self, limit: f64) -> bool {
        limit > 0.0 && self.offset_s.abs() - 2.0 * self.std_s > limit
    }
}

/// Two people, each seen by another camera: sums over the angle between them
/// and the turn rate of the robot.
#[derive(Debug, Clone, Copy, Default)]
struct Pair {
    count: f64,
    turn: f64,
    rate: f64,
    turn_turn: f64,
    rate_rate: f64,
    turn_rate: f64,
    last_ns: i64,
}

impl Pair {
    /// (mean, standard deviation) of the angle without `offset`.
    fn without(&self, offset: f64) -> (f64, f64) {
        let mean = (self.turn - offset * self.rate) / self.count;
        let squares =
            self.turn_turn - 2.0 * offset * self.turn_rate + offset * offset * self.rate_rate;
        (mean, (squares / self.count - mean * mean).max(0.0).sqrt())
    }
}

/// The pairs of two cameras.
#[derive(Debug, Clone, Default)]
pub(crate) struct TimeOffset {
    pairs: BTreeMap<(u64, u64), Pair>,
    /// When it was estimated last.
    estimated_ns: Option<i64>,
    /// (offset, its standard deviation, people)
    found: Option<(f64, f64, usize)>,
}

impl TimeOffset {
    /// Offsets are looked for up to `STEPS * STEP` (s).
    const STEPS: i32 = 20;
    const STEP: f64 = 0.01;
    /// Larger angles are not looked for (rad).
    const MAX_TURN: f64 = 0.45;
    /// The angle between one person and itself stays the same (rad).
    const MAX_SPREAD: f64 = 0.02;
    /// Pairs agree if they are this close to each other (rad). People walk on
    /// during the offset, so they agree less than without one.
    const AGREE: f64 = 0.015;
    /// ... and at least this close in the end (rad).
    const MIN_REACH: f64 = 0.006;
    const ROUNDS: usize = 5;
    /// Part of the offset that adds to its standard deviation.
    const PART: f64 = 0.1;
    const MIN_COUNT: f64 = 5.0;
    const MIN_PEOPLE: usize = 8;
    /// More must agree on an angle than on any other, by so many times the
    /// square root of those.
    const CLEARLY: f64 = 3.0;
    /// The turn rate has to vary by this standard deviation (rad/s).
    const MIN_RATE_STD: f64 = 0.15;
    /// The newest ones count.
    const MAX_PAIRS: usize = 200;
    const EVERY_NS: i64 = 1_000_000_000;

    /// `turn`: the angle between two people, `rate`: the robot's turn rate.
    pub(crate) fn add(&mut self, tracks: (u64, u64), now: i64, turn: f64, rate: f64) {
        let pair = self.pairs.entry(tracks).or_default();
        pair.count += 1.0;
        pair.turn += turn;
        pair.rate += rate;
        pair.turn_turn += turn * turn;
        pair.rate_rate += rate * rate;
        pair.turn_rate += turn * rate;
        pair.last_ns = now;
        if self.pairs.len() > 4 * Self::MAX_PAIRS {
            let oldest = self.pairs.iter().min_by_key(|(_, p)| p.last_ns);
            if let Some(tracks) = oldest.map(|(tracks, _)| *tracks) {
                self.pairs.remove(&tracks);
            }
        }
    }

    /// (offset, its standard deviation, people), found again once a second.
    pub(crate) fn estimate(&mut self, now: i64) -> Option<(f64, f64, usize)> {
        if self
            .estimated_ns
            .is_none_or(|t| now < t || now - t >= Self::EVERY_NS)
        {
            self.estimated_ns = Some(now);
            self.found = self.search();
        }
        self.found
    }

    fn search(&self) -> Option<(f64, f64, usize)> {
        let mut pairs: Vec<(&(u64, u64), &Pair)> = self
            .pairs
            .iter()
            .filter(|(_, p)| p.count >= Self::MIN_COUNT)
            .collect();
        pairs.sort_by_key(|(_, p)| std::cmp::Reverse(p.last_ns));
        pairs.truncate(Self::MAX_PAIRS);
        let mut best: Option<Agreement> = None;
        for steps in -Self::STEPS..=Self::STEPS {
            let found = Self::agreement(&pairs, f64::from(steps) * Self::STEP);
            if found.score > best.as_ref().map_or(0.0, |b| b.score) {
                best = Some(found);
            }
        }
        let best = best?;
        let others = best.others as f64;
        let clear = best.people as f64 >= others + Self::CLEARLY * others.sqrt();
        if best.people < Self::MIN_PEOPLE || !clear {
            return None;
        }
        let pairs: Vec<&Pair> = best.pairs.iter().map(|&i| pairs[i].1).collect();
        Self::fit(&pairs, best.offset, best.turn).map(|(offset, std)| (offset, std, best.people))
    }

    /// (offset, its standard deviation): the line through everything these
    /// pairs were seen at, angle over turn rate. Starts from about that line.
    fn fit(pairs: &[&Pair], mut offset: f64, mut turn: f64) -> Option<(f64, f64)> {
        let mut std = 0.0;
        for _ in 0..Self::ROUNDS {
            // Pairs far from the line are other people who only look like one.
            let off = |p: &Pair| p.without(offset).0 - turn;
            let mut away: Vec<f64> = pairs.iter().map(|p| off(p).abs()).collect();
            away.sort_by(f64::total_cmp);
            let reach = (6.0 * away[away.len() / 2]).clamp(Self::MIN_REACH, Self::AGREE);
            let weight = |p: &Pair| (1.0 - (off(p) / reach).powi(2)).max(0.0).powi(2);
            let sum = |of: fn(&Pair) -> f64| pairs.iter().map(|p| weight(p) * of(p)).sum::<f64>();
            let n = sum(|p| p.count);
            if n <= 0.0 {
                return None;
            }
            let (rate, mean) = (sum(|p| p.rate) / n, sum(|p| p.turn) / n);
            let squares = sum(|p| p.rate_rate) - n * rate * rate;
            if squares < n * Self::MIN_RATE_STD.powi(2) {
                return None;
            }
            let slope = (sum(|p| p.turn_rate) - n * rate * mean) / squares;
            // What the images of one pair have in common does not average
            // out: so the spread of what every pair says of the slope counts.
            let level = mean - slope * rate;
            let pull = |p: &Pair| {
                let with_rate = p.turn_rate - level * p.rate - slope * p.rate_rate;
                let alone = p.turn - level * p.count - slope * p.rate;
                weight(p) * (with_rate - rate * alone)
            };
            std = pairs.iter().map(|p| pull(p).powi(2)).sum::<f64>().sqrt() / squares;
            (offset, turn) = (slope, level);
        }
        // Measured on real images: twice that, and a part of the offset, as
        // people walk on during it and are put to a wrong place.
        Some((offset, (2.0 * std).hypot(Self::PART * offset)))
    }

    /// The angle on which most people agree with this offset.
    fn agreement(pairs: &[(&(u64, u64), &Pair)], offset: f64) -> Agreement {
        let mut turns: Vec<(f64, usize, f64)> = pairs
            .iter()
            .enumerate()
            .filter_map(|(i, (_, pair))| {
                let (mean, spread) = pair.without(offset);
                (spread < Self::MAX_SPREAD && mean.abs() < Self::MAX_TURN)
                    .then_some((mean, i, spread))
            })
            .collect();
        turns.sort_by(|a, b| a.0.total_cmp(&b.0));
        let around = |turn: f64| {
            let first = turns.partition_point(|t| t.0 < turn - Self::AGREE);
            let end = turns.partition_point(|t| t.0 <= turn + Self::AGREE);
            &turns[first..end]
        };
        // How many different people: see `Turns` in `camera_angle`.
        let counted: Vec<(usize, f64)> = turns
            .iter()
            .map(|&(turn, ..)| {
                let near = around(turn);
                let first: BTreeSet<u64> = near.iter().map(|&(_, i, _)| pairs[i].0 .0).collect();
                let second: BTreeSet<u64> = near.iter().map(|&(_, i, _)| pairs[i].0 .1).collect();
                (first.len().min(second.len()), turn)
            })
            .collect();
        let (people, peak) = counted
            .iter()
            .copied()
            .max_by_key(|(people, _)| *people)
            .unwrap_or((0, 0.0));
        // Many pairs that hardly change: both speak for an offset.
        let most = Self::AGREE.powi(2) + Self::MAX_SPREAD.powi(2);
        let score = around(peak)
            .iter()
            .map(|(turn, _, spread)| 1.0 - ((turn - peak).powi(2) + spread.powi(2)) / most)
            .sum();
        Agreement {
            score,
            offset,
            turn: peak,
            people,
            others: counted
                .iter()
                .filter(|(_, turn)| (*turn - peak).abs() > 2.0 * Self::AGREE)
                .map(|(people, _)| *people)
                .max()
                .unwrap_or(0),
            pairs: around(peak).iter().map(|&(_, i, _)| i).collect(),
        }
    }
}

struct Agreement {
    score: f64,
    offset: f64,
    turn: f64,
    people: usize,
    /// How many agree on the next best angle.
    others: usize,
    /// Which pairs agree.
    pairs: Vec<usize>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What is found from 20 people while the robot turns at `rates` (rad/s),
    /// 0.5 s each, with an image every 0.1 s.
    fn found(offset: f64, turned: f64, rates: &[f64]) -> Option<(f64, f64, usize)> {
        let mut pairs = TimeOffset::default();
        let place = |id: u64| 0.06 * (id * id * 7 % 101) as f64;
        let mut now = 0;
        for (part, rate) in (0u64..).zip(rates) {
            for k in 0..5 {
                now += 100_000_000;
                for a in 0..20 {
                    for b in 0..20 {
                        let walk = 0.01 * (a as f64 - b as f64) * f64::from(k);
                        let turn = place(a) - place(b) + walk + turned + offset * rate;
                        if turn.abs() < 0.6 {
                            pairs.add((part * 100 + a, part * 100 + b), now, turn, *rate);
                        }
                    }
                }
            }
        }
        pairs.estimate(now)
    }

    #[test]
    fn an_offset_is_told_apart_from_a_turned_camera() {
        for (offset, turned) in [
            (0.0, 0.0),
            (0.05, 0.0),
            (-0.1, 0.0),
            (0.05, 0.1),
            (0.0, -0.2),
        ] {
            for rates in [&[0.8, -0.8, 0.3][..], &[0.0, 0.6, 0.9]] {
                let (value, std, people) = found(offset, turned, rates).expect("many people");
                assert!((value - offset).abs() < 0.01, "{offset} {turned}: {value}");
                assert!(std < 0.01 && people >= 20);
            }
        }
    }

    #[test]
    fn a_robot_that_does_not_turn_or_always_at_one_rate_tells_nothing() {
        assert_eq!(found(0.05, 0.0, &[0.0, 0.0, 0.0]), None);
        assert_eq!(found(0.05, 0.0, &[0.8, 0.8, 0.8]), None);
    }
}
