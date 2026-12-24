//! Finds classes whose detections scatter more than their covariance says.
//!
//! A detection next to a track of its class that got nothing at this scan is
//! most likely that object. When the detection's covariance is too small, the
//! association gate refuses it all the same: the track is lost and the object
//! gets a new id. [`RefusalMonitor`] counts these refusals per class and works
//! out the standard deviation with which most of them would have been taken.

use std::collections::{BTreeMap, VecDeque};

use nalgebra::{Matrix3, Vector3};
use serde::{Deserialize, Serialize};

/// Refusals are counted over this time.
const WINDOW_NS: i64 = 300_000_000_000;
/// ... in steps of this.
const BUCKET_NS: i64 = 1_000_000_000;
/// Fewer refusals say nothing.
const MIN_REFUSALS: usize = 5;
/// Share of the refusals that the suggested standard deviation would admit.
const ADMITTED: f64 = 0.9;

/// A class whose detections scatter more than their covariance says.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnderstatedPositionStd {
    /// Class label of the tracks; `None` for tracks without one.
    pub class_label: Option<u32>,
    /// Share of the detections that the association gate refused although a
    /// track of the class right next to them got nothing.
    pub refused_share: f64,
    /// Position standard deviation per axis (m) with which 90 % of them would
    /// have been taken.
    pub suggested_std_m: f64,
}

/// What the association did with one class at one scan.
#[derive(Debug, Clone, Default)]
pub(crate) struct ClassAssociations {
    /// Detections that updated a track.
    pub taken: usize,
    /// For every refused detection next to a free track, the standard
    /// deviation (m) that it would have needed.
    pub refused: Vec<f64>,
}

/// The standard deviation per axis with which a detection `offset` away from
/// the prediction, whose covariance is `predicted`, just passes the squared
/// Mahalanobis `gate`.
pub(crate) fn needed_std_m(offset: &Vector3<f64>, predicted: &Matrix3<f64>, gate: f64) -> f64 {
    // With the detection's variance alone the distance is already within the
    // gate at the upper end; the prediction's only makes it smaller.
    let (mut low, mut high) = (0.0, offset.norm_squared() / gate);
    for _ in 0..30 {
        let variance = 0.5 * (low + high);
        let passes = (predicted + Matrix3::identity() * variance)
            .cholesky()
            .is_some_and(|c| offset.dot(&c.solve(offset)) <= gate);
        if passes {
            high = variance;
        } else {
            low = variance;
        }
    }
    high.sqrt()
}

/// Counts the refusals of the last minutes per class.
#[derive(Debug, Clone, Default)]
pub(crate) struct RefusalMonitor {
    classes: BTreeMap<Option<u32>, VecDeque<(i64, ClassAssociations)>>,
}

impl RefusalMonitor {
    /// Adds a scan; returns the classes with more than `max_share` refused.
    pub(crate) fn update(
        &mut self,
        now_ns: i64,
        scan: BTreeMap<Option<u32>, ClassAssociations>,
        max_share: f64,
    ) -> Vec<UnderstatedPositionStd> {
        for (class, seen) in scan {
            let buckets = self.classes.entry(class).or_default();
            match buckets.back_mut() {
                Some((start, bucket)) if now_ns - *start < BUCKET_NS => {
                    bucket.taken += seen.taken;
                    bucket.refused.extend(seen.refused);
                }
                _ => buckets.push_back((now_ns, seen)),
            }
        }
        self.classes.retain(|_, buckets| {
            while buckets.front().is_some_and(|(t, _)| now_ns - t > WINDOW_NS) {
                buckets.pop_front();
            }
            !buckets.is_empty()
        });
        self.classes
            .iter()
            .filter_map(|(&class_label, buckets)| {
                let refused: usize = buckets.iter().map(|(_, b)| b.refused.len()).sum();
                let taken: usize = buckets.iter().map(|(_, b)| b.taken).sum();
                let refused_share = refused as f64 / (refused + taken).max(1) as f64;
                if refused < MIN_REFUSALS || refused_share <= max_share {
                    return None;
                }
                let mut needed: Vec<f64> = buckets
                    .iter()
                    .flat_map(|(_, b)| b.refused.iter().copied())
                    .collect();
                needed.sort_by(f64::total_cmp);
                Some(UnderstatedPositionStd {
                    class_label,
                    refused_share,
                    suggested_std_m: needed[((refused - 1) as f64 * ADMITTED).round() as usize],
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scan(class: u32, taken: usize, refused: &[f64]) -> BTreeMap<Option<u32>, ClassAssociations> {
        let refused = refused.to_vec();
        BTreeMap::from([(Some(class), ClassAssociations { taken, refused })])
    }

    #[test]
    fn the_needed_std_puts_the_detection_on_the_gate() {
        let predicted = Matrix3::from_diagonal(&Vector3::new(0.04, 0.09, 0.01));
        let offset = Vector3::new(1.0, 0.8, 0.1);
        let std = needed_std_m(&offset, &predicted, 16.0);
        let total = predicted + Matrix3::identity() * std * std;
        let distance = offset.dot(&(total.try_inverse().unwrap() * offset));
        assert!((distance - 16.0).abs() < 1e-3, "{distance}");
        // Already within the gate: nothing needed.
        assert!(needed_std_m(&(offset * 0.1), &predicted, 16.0) < 1e-3);
    }

    #[test]
    fn a_class_with_many_refusals_is_named_with_the_std_it_needs() {
        let mut monitor = RefusalMonitor::default();
        let mut last = Vec::new();
        for k in 0..100 {
            let refused: &[f64] = if k % 10 == 9 { &[0.01 * k as f64] } else { &[] };
            let mut both = scan(1, 10, refused);
            both.extend(scan(2, 10, &[]));
            last = monitor.update(k * 100_000_000, both, 0.002);
            // Four refusals may be chance.
            assert_eq!(last.is_empty(), k < 49, "{k}");
        }
        assert_eq!(last.len(), 1);
        assert_eq!(last[0].class_label, Some(1));
        assert!((last[0].refused_share - 10.0 / 1010.0).abs() < 1e-12);
        assert!((last[0].suggested_std_m - 0.89).abs() < 1e-9);
        // Rare refusals are normal, and old ones are forgotten.
        assert!(monitor
            .update(10_000_000_000, scan(1, 0, &[]), 0.02)
            .is_empty());
        assert!(monitor
            .update(400_000_000_000, scan(1, 10, &[]), 0.002)
            .is_empty());
    }
}
