//! Finds classes whose detections scatter far less than their covariance says.
//!
//! The detections of one track within two seconds lie around a straight, even
//! motion, up to their errors and to what the object accelerates. Their spread
//! around it hardly depends on the covariance that the detector claims, so the
//! two can be compared. It does not show an error that stays the same all the
//! time, such as a box that is always too far to the front; [`UNSEEN_M`]
//! allows for that.

use std::collections::{BTreeMap, VecDeque};

use nalgebra::{Matrix3, Vector2, Vector3};
use serde::{Deserialize, Serialize};

/// A motion is taken as straight and even for this long.
const SEGMENT_NS: i64 = 2_000_000_000;
/// Without a detection for longer, a new segment starts.
const MAX_GAP_NS: i64 = 1_000_000_000;
/// A segment with fewer detections says nothing.
const MIN_DETECTIONS: usize = 5;
/// A class needs this many segments ...
const MIN_SEGMENTS: usize = 20;
/// ... within this time.
const WINDOW_NS: i64 = 300_000_000_000;
/// Error (m) that a detector can have without any spread.
const UNSEEN_M: f64 = 0.15;
/// The suggestion is this much more than the errors found, as a covariance
/// that is too small does more harm than one that is a little too large.
const MARGIN: f64 = 1.5;

/// A class whose detections scatter far less than their covariance says.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OverstatedPositionStd {
    /// Class label of the detections; `None` for those without one.
    pub class_label: Option<u32>,
    /// Horizontal position standard deviation per axis that they claim (m).
    pub claimed_std_m: f64,
    /// Their spread around an even motion, per axis (m).
    pub spread_m: f64,
    /// Position standard deviation per axis that is enough (m).
    pub suggested_std_m: f64,
}

/// A detection that a track took, in the tracking frame.
#[derive(Debug, Clone)]
pub(crate) struct TakenDetection {
    pub track_id: u64,
    pub class_label: Option<u32>,
    pub position: Vector3<f64>,
    pub covariance: Matrix3<f64>,
}

/// Sums for a least-squares line through the detections of one track, relative
/// to the first one.
#[derive(Debug, Clone)]
struct Segment {
    class_label: Option<u32>,
    start_ns: i64,
    last_ns: i64,
    origin: Vector2<f64>,
    n: usize,
    t: f64,
    tt: f64,
    p: Vector2<f64>,
    tp: Vector2<f64>,
    pp: f64,
    claimed_variance: f64,
}

impl Segment {
    fn new(now_ns: i64, first: &TakenDetection) -> Self {
        Segment {
            class_label: first.class_label,
            start_ns: now_ns,
            last_ns: now_ns,
            origin: first.position.xy(),
            n: 0,
            t: 0.0,
            tt: 0.0,
            p: Vector2::zeros(),
            tp: Vector2::zeros(),
            pp: 0.0,
            claimed_variance: 0.0,
        }
    }

    fn add(&mut self, now_ns: i64, detection: &TakenDetection) {
        let t = (now_ns - self.start_ns) as f64 / 1.0e9;
        let p = detection.position.xy() - self.origin;
        self.last_ns = now_ns;
        self.n += 1;
        self.t += t;
        self.tt += t * t;
        self.p += p;
        self.tp += p * t;
        self.pp += p.norm_squared();
        self.claimed_variance +=
            0.5 * (detection.covariance[(0, 0)] + detection.covariance[(1, 1)]);
    }

    fn finish(&self) -> Option<Spread> {
        if self.n < MIN_DETECTIONS {
            return None;
        }
        let n = self.n as f64;
        let across_t = self.tt - self.t * self.t / n;
        let slope = (self.tp - self.p * (self.t / n)) / across_t;
        let left = self.pp - self.p.norm_squared() / n - slope.norm_squared() * across_t;
        Some(Spread {
            squares: left.max(0.0),
            freedom: 2.0 * (n - 2.0),
            claimed: self.claimed_variance,
            detections: n,
        })
    }
}

/// What a finished segment says.
#[derive(Debug, Clone)]
struct Spread {
    squares: f64,
    freedom: f64,
    claimed: f64,
    detections: f64,
}

/// Compares the spread of the detections with their covariance, per class.
#[derive(Debug, Clone, Default)]
pub(crate) struct SpreadMonitor {
    open: BTreeMap<u64, Segment>,
    finished: BTreeMap<Option<u32>, VecDeque<(i64, Spread)>>,
}

impl SpreadMonitor {
    /// Drops the segments under way: something moved all detections.
    pub(crate) fn interrupt(&mut self) {
        self.open.clear();
    }

    /// Adds a scan; returns the classes that claim more than `max_ratio` times
    /// the errors found. 0 disables.
    pub(crate) fn update(
        &mut self,
        now_ns: i64,
        taken: &[TakenDetection],
        max_ratio: f64,
    ) -> Vec<OverstatedPositionStd> {
        if max_ratio == 0.0 {
            return Vec::new();
        }
        self.open.retain(|_, s| now_ns - s.last_ns <= MAX_GAP_NS);
        for detection in taken {
            let segment = self
                .open
                .entry(detection.track_id)
                .or_insert_with(|| Segment::new(now_ns, detection));
            if segment.class_label != detection.class_label {
                *segment = Segment::new(now_ns, detection);
            }
            segment.add(now_ns, detection);
            if now_ns - segment.start_ns >= SEGMENT_NS {
                if let Some(spread) = segment.finish() {
                    self.finished
                        .entry(segment.class_label)
                        .or_default()
                        .push_back((now_ns, spread));
                }
                self.open.remove(&detection.track_id);
            }
        }
        self.finished.retain(|_, spreads| {
            while spreads.front().is_some_and(|(t, _)| now_ns - t > WINDOW_NS) {
                spreads.pop_front();
            }
            !spreads.is_empty()
        });
        self.finished
            .iter()
            .filter(|(_, spreads)| spreads.len() >= MIN_SEGMENTS)
            .filter_map(|(&class_label, spreads)| {
                let sum = |of: fn(&Spread) -> f64| spreads.iter().map(|(_, s)| of(s)).sum::<f64>();
                let spread_m = (sum(|s| s.squares) / sum(|s| s.freedom)).sqrt();
                let claimed_std_m = (sum(|s| s.claimed) / sum(|s| s.detections)).sqrt();
                let error_m = spread_m.hypot(UNSEEN_M);
                (claimed_std_m > max_ratio * error_m).then_some(OverstatedPositionStd {
                    class_label,
                    claimed_std_m,
                    spread_m,
                    suggested_std_m: MARGIN * error_m,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ten walkers at 10 Hz whose detections are off by +-`off` m per axis.
    fn walkers(off: f64, claimed: f64, period_ns: i64) -> Vec<OverstatedPositionStd> {
        let mut monitor = SpreadMonitor::default();
        let mut found = Vec::new();
        for k in 0..20_000_000_000 / period_ns {
            let t = (k * period_ns) as f64 / 1.0e9;
            let taken: Vec<_> = (0..10_u64)
                .map(|id| {
                    let sign = |salt: i64| {
                        if (k * 7919 + id as i64 * 31 + salt) % 101 < 50 {
                            off
                        } else {
                            -off
                        }
                    };
                    TakenDetection {
                        track_id: id,
                        class_label: Some(2),
                        position: Vector3::new(1.4 * t + sign(3), 5.0 * id as f64 + sign(57), 0.0),
                        covariance: Matrix3::identity() * claimed * claimed,
                    }
                })
                .collect();
            found = monitor.update(k * period_ns, &taken, 4.0);
        }
        found
    }

    #[test]
    fn a_claim_far_above_the_spread_is_found_at_any_rate() {
        for period_ns in [50_000_000, 100_000_000, 500_000_000] {
            let found = walkers(0.1, 1.0, period_ns);
            let [class] = &found[..] else {
                panic!("{found:?}");
            };
            assert_eq!(class.class_label, Some(2));
            assert!((class.claimed_std_m - 1.0).abs() < 1e-9, "{class:?}");
            assert!((class.spread_m - 0.1).abs() < 0.02, "{class:?}");
            assert!((0.2..0.35).contains(&class.suggested_std_m), "{class:?}");
            // What it suggests is not too large.
            assert!(walkers(0.1, class.suggested_std_m, period_ns).is_empty());
        }
    }

    #[test]
    fn a_claim_that_is_only_cautious_is_not() {
        assert!(walkers(0.1, 0.5, 100_000_000).is_empty());
        assert!(walkers(0.3, 1.0, 100_000_000).is_empty());
        // No spread at all does not mean that there is no error.
        assert!(walkers(0.0, 0.5, 100_000_000).is_empty());
    }

    #[test]
    fn interrupted_segments_say_nothing() {
        let mut monitor = SpreadMonitor::default();
        let detection = |x: f64| TakenDetection {
            track_id: 1,
            class_label: None,
            position: Vector3::new(x, 0.0, 0.0),
            covariance: Matrix3::identity(),
        };
        for k in 0..100_i64 {
            if k % 15 == 0 {
                monitor.interrupt();
            }
            monitor.update(k * 100_000_000, &[detection(k as f64)], 4.0);
        }
        assert!(monitor.finished.is_empty());
    }
}
