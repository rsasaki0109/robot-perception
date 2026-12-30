//! Finds out how high a camera is ([`crate::TrackingMode::CameraOnly`]), from
//! the people it sees, whatever height the setup says.
//!
//! With the camera at height `c`, people of height `H`, `q = 1 / distance` and
//! the error `e` of the pitch, the slopes of the rays through feet and head are
//! `s_feet = -c q + e` and `s_head = (H - c) q + e` (see [`crate::lift`]). So
//! with `k = c / H`, `(1 - k) s_feet + k s_head = e` for everybody: people at
//! different distances agree on `e` only for the right `k`. That tells a wrong
//! height from a wrong pitch, which [`crate::camera_angle`] alone cannot.
//!
//! A robust fit takes the `k` that lets them agree best. Its uncertainty comes from
//! leaving out some of the people, each tenth in turn.

use std::collections::BTreeMap;

use robot_perception_core::SensorId;
use serde::{Deserialize, Serialize};

/// The height of a camera above the ground.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CameraHeight {
    /// The camera.
    pub sensor_id: u32,
    /// Its height as the people it sees tell it (m).
    pub height_m: f64,
    /// Standard deviation of `height_m` (m).
    pub std_m: f64,
    /// Its height in the setup (m).
    pub setup_m: f64,
    /// Number of people it was found from.
    pub people: usize,
}

impl CameraHeight {
    /// Whether the setup is surely off by more than `limit` (m); 0 disables.
    pub(crate) fn exceeds(&self, limit: f64) -> bool {
        limit > 0.0 && (self.height_m - self.setup_m).abs() - 2.0 * self.std_m > limit
    }
}

/// The slopes of the rays through somebody's feet and head, relative to how
/// much a turn of the camera changes them.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BoxSlopes {
    pub feet: f64,
    pub head: f64,
    /// Standard deviation of each from the edge of the box.
    pub std: f64,
}

/// Some boxes of one person, spread over the time the person was seen.
#[derive(Debug, Clone, Default)]
struct Person {
    count: usize,
    kept: Vec<BoxSlopes>,
    last_ns: i64,
}

impl Person {
    /// Every n-th box is kept, with n a power of 2 so that these are enough.
    const KEPT: usize = 16;

    fn add(&mut self, now: i64, slopes: BoxSlopes) {
        self.last_ns = now;
        let every = 1 + self.count / Self::KEPT;
        let every = every.next_power_of_two();
        if self.kept.len() == Self::KEPT {
            let mut k = 0;
            self.kept.retain(|_| {
                k += 1;
                k % 2 == 1
            });
        }
        if self.count.is_multiple_of(every) {
            self.kept.push(slopes);
        }
        self.count += 1;
    }
}

/// A box in the fit.
struct Sample {
    slopes: BoxSlopes,
    weight: f64,
    group: usize,
}

/// One camera.
#[derive(Debug, Clone, Default)]
struct Monitor {
    people: BTreeMap<u64, Person>,
    fitted_ns: Option<i64>,
    /// Height, standard deviation, people.
    found: Option<(f64, f64, usize)>,
}

impl Monitor {
    const MIN_COUNT: usize = 3;
    const MIN_PEOPLE: usize = 8;
    /// The newest ones count, as for the angles.
    const MAX_PEOPLE: usize = 40;
    /// Errors of the boxes of one person stay similar: more do not count more.
    const INDEPENDENT: f64 = 4.0;
    const EVERY_NS: i64 = 1_000_000_000;
    const GROUPS: usize = 10;

    fn add(&mut self, id: u64, now: i64, slopes: BoxSlopes) {
        self.people.entry(id).or_default().add(now, slopes);
        if self.people.len() > 2 * Self::MAX_PEOPLE {
            let oldest = self.people.iter().min_by_key(|(_, p)| p.last_ns);
            if let Some(id) = oldest.map(|(id, _)| *id) {
                self.people.remove(&id);
            }
        }
    }

    fn update(&mut self, now: i64, person_height: f64, height_std: f64) {
        if self.fitted_ns.is_some_and(|t| now - t < Self::EVERY_NS) {
            return;
        }
        self.fitted_ns = Some(now);
        self.found = self.fit(person_height, height_std);
    }

    fn fit(&self, person_height: f64, height_std: f64) -> Option<(f64, f64, usize)> {
        let mut people: Vec<&Person> = self
            .people
            .values()
            .filter(|p| p.count >= Self::MIN_COUNT)
            .collect();
        if people.len() < Self::MIN_PEOPLE {
            return None;
        }
        people.sort_by_key(|p| std::cmp::Reverse(p.last_ns));
        people.truncate(Self::MAX_PEOPLE);
        let groups = Self::GROUPS.min(people.len());
        let samples: Vec<Sample> = people
            .iter()
            .enumerate()
            .flat_map(|(i, p)| {
                let weight = (p.count as f64).min(Self::INDEPENDENT) / p.kept.len() as f64;
                p.kept.iter().map(move |slopes| Sample {
                    slopes: *slopes,
                    weight,
                    group: i % groups,
                })
            })
            .collect();
        // costs[g]: of all but group g; the last one of all.
        let mut best = vec![(f64::INFINITY, 0usize); groups + 1];
        let steps = (K_RANGE.1 - K_RANGE.0) / K_STEP;
        let steps = steps.round() as usize;
        for step in 0..=steps {
            let k = K_RANGE.0 + step as f64 * K_STEP;
            for (left_out, best) in best.iter_mut().enumerate() {
                let cost = cost(k, height_std, &samples, left_out);
                if cost < best.0 {
                    *best = (cost, step);
                }
            }
        }
        let k = |(_, step): (f64, usize)| K_RANGE.0 + step as f64 * K_STEP;
        let (_, step) = best[groups];
        if step == 0 || step == steps {
            return None; // outside of what can be found
        }
        let n = groups as f64;
        let mean = best[..groups].iter().map(|b| k(*b)).sum::<f64>() / n;
        let squares: f64 = best[..groups].iter().map(|b| (k(*b) - mean).powi(2)).sum();
        let spread = ((n - 1.0) / n * squares).sqrt().max(K_STEP);
        let found = k(best[groups]);
        let std = spread.hypot(found * MEAN_HEIGHT_STD);
        Some((found * person_height, std * person_height, people.len()))
    }
}

/// Range and step of the height of the camera, relative to people's.
const K_RANGE: (f64, f64) = (0.05, 1.55);
const K_STEP: f64 = 0.02;
/// Mean height of the people around, relative to the one configured.
const MEAN_HEIGHT_STD: f64 = 0.03;
/// Error of the ground and the camera's pitch between images (rad).
const PITCH_STD: f64 = 0.004;

/// How badly all but one group agree on the pitch if the camera is at `k`
/// times people's height.
fn cost(k: f64, height_std: f64, samples: &[Sample], left_out: usize) -> f64 {
    let terms = || {
        samples
            .iter()
            .filter(move |s| s.group != left_out)
            .map(move |s| {
                let BoxSlopes { feet, head, std } = s.slopes;
                let variance = (std * std) * ((1.0 - k).powi(2) + k * k)
                    + (k * (head - feet) * height_std).powi(2)
                    + PITCH_STD * PITCH_STD;
                (feet + k * (head - feet), variance, s.weight)
            })
    };
    let mut middle: Option<f64> = None;
    for _ in 0..6 {
        let (mut sum, mut weights) = (0.0, 0.0);
        for (value, variance, weight) in terms() {
            let off = middle.map_or(0.0, |m| (value - m).powi(2) / variance);
            let weight = weight / variance / (1.0 + off / 4.0);
            sum += weight * value;
            weights += weight;
        }
        middle = Some(sum / weights);
    }
    let middle = middle.unwrap_or(0.0);
    terms()
        .map(|(value, variance, weight)| {
            let off = (value - middle).powi(2) / variance;
            weight * (4.0 * (off / 4.0).ln_1p() + variance.ln())
        })
        .sum()
}

/// The heights of all cameras.
#[derive(Debug, Clone, Default)]
pub(crate) struct CameraHeights(BTreeMap<SensorId, Monitor>);

impl CameraHeights {
    /// `people`: track ids and boxes of an image. `person_height` (m) and its
    /// relative deviation between people.
    pub(crate) fn update(
        &mut self,
        sensor: SensorId,
        now: i64,
        setup_m: f64,
        people: impl Iterator<Item = (u64, BoxSlopes)>,
        (person_height, height_std): (f64, f64),
    ) -> Option<CameraHeight> {
        let monitor = self.0.entry(sensor).or_default();
        for (id, slopes) in people {
            monitor.add(id, now, slopes);
        }
        monitor.update(now, person_height, height_std);
        let (height_m, std_m, people) = monitor.found?;
        Some(CameraHeight {
            sensor_id: sensor.value(),
            height_m,
            std_m,
            setup_m,
            people,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 24 people, 4 to 16 m away, between 1.6 and 1.8 m tall, every sixth with
    /// hidden feet.
    fn fit(height: f64, pitch: f64, same_distance: bool) -> Option<(f64, f64, usize)> {
        let mut monitor = Monitor::default();
        for id in 0..24u64 {
            let away = if same_distance {
                8.0
            } else {
                4.0 + id as f64 / 2.0
            };
            let tall = 1.7 + 0.02 * (id as f64 * 7.0 % 11.0 - 5.0);
            let feet = if id % 6 == 0 { 0.5 } else { 0.0 };
            for n in 0..40 {
                let slopes = BoxSlopes {
                    feet: (feet - height) / away + pitch,
                    head: (tall - height) / away + pitch,
                    std: 0.003,
                };
                monitor.add(id, n, slopes);
            }
        }
        assert!(monitor
            .people
            .values()
            .all(|p| (8..=16).contains(&p.kept.len())));
        monitor.fit(1.7, 0.06)
    }

    #[test]
    fn finds_the_height_whatever_the_pitch() {
        for height in [0.4, 0.7, 1.2, 1.7, 2.2] {
            for pitch in [-0.05, 0.0, 0.05] {
                let (found, std, people) = fit(height, pitch, false).unwrap();
                assert!((found - height).abs() < 0.12, "{height} {pitch}: {found}");
                assert!(std < 0.15, "{height}: {std}");
                assert_eq!(people, 24);
            }
        }
    }

    #[test]
    fn people_at_one_distance_do_not_accuse_the_setup() {
        let found = fit(0.7, 0.03, true);
        let height = found.map(|(height_m, std_m, people)| CameraHeight {
            sensor_id: 0,
            height_m,
            std_m,
            setup_m: 0.7,
            people,
        });
        assert!(!height.is_some_and(|h| h.exceeds(0.2)), "{height:?}");
    }
}
