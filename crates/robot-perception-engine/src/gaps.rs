//! Counts how often the detections of tracked objects pause, by class and distance.
//!
//! Most ids that change do so after such a pause, so this tells whether the
//! detector or the tracker is the one to improve. It is measured on the
//! tracks themselves: a pause counts when the track got a detection again.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};

/// A pause is longer than this, with at least one scan in it.
const MIN_GAP_NS: i64 = 250_000_000;
/// After a longer one the object was away, not missed.
const MAX_GAP_NS: i64 = 5_000_000_000;
/// Lower ends of the distance ranges (m).
const FROM_M: [f64; 7] = [0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 50.0];
/// Time that the counts cover, forgotten in blocks.
const WINDOW_NS: i64 = 300_000_000_000;
const BLOCK_NS: i64 = 10_000_000_000;
/// A range of a class with less tracked time says nothing.
const MIN_TRACKED_MINUTES: f64 = 1.0;

/// How often the detections of tracked objects of a class pause at a distance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectionGaps {
    /// Class of the detections; `None` for those without one.
    #[serde(default)]
    pub class_label: Option<u32>,
    /// The range of distances from the LiDAR (m), horizontally.
    pub from_m: f64,
    /// Its end; `None` for the last range.
    pub to_m: Option<f64>,
    /// Pauses above 0.25 s per minute of one tracked object.
    pub gaps_per_minute: f64,
    /// Tracked time that this is based on, summed over the objects (minutes).
    pub tracked_minutes: f64,
}

#[derive(Debug, Clone, Copy)]
struct LastDetection {
    at_ns: i64,
    class_label: Option<u32>,
    range: usize,
    /// A scan since then had no detection of it.
    missed: bool,
}

#[derive(Debug, Clone, Copy, Default)]
struct Tally {
    gaps: u32,
    tracked_ns: i64,
}

/// By class, then by distance range.
type Tallies = BTreeMap<Option<u32>, [Tally; FROM_M.len()]>;

#[derive(Debug, Clone, Default)]
pub(crate) struct GapMonitor {
    last: BTreeMap<u64, LastDetection>,
    blocks: VecDeque<(i64, Tallies)>,
}

impl GapMonitor {
    /// Forgets the pauses under way: they are not the detector's usual ones.
    pub(crate) fn interrupt(&mut self) {
        self.last.clear();
    }

    /// Adds a scan: the established tracks that count, and the class and the
    /// distance of the detection of each track that got one.
    pub(crate) fn update(
        &mut self,
        now_ns: i64,
        established: &BTreeSet<u64>,
        detected: &BTreeMap<u64, (Option<u32>, f64)>,
    ) -> Vec<DetectionGaps> {
        while self
            .blocks
            .front()
            .is_some_and(|&(start, _)| now_ns - start > WINDOW_NS)
        {
            self.blocks.pop_front();
        }
        if self
            .blocks
            .back()
            .is_none_or(|&(start, _)| now_ns - start >= BLOCK_NS)
        {
            self.blocks.push_back((now_ns, Tallies::new()));
        }
        self.last.retain(|id, _| established.contains(id));
        let tallies = self.blocks.back_mut().map(|(_, tallies)| tallies);
        if let Some(tallies) = tallies {
            for (&id, &(class_label, distance_m)) in detected {
                if !established.contains(&id) || !distance_m.is_finite() {
                    continue;
                }
                let now = LastDetection {
                    at_ns: now_ns,
                    class_label,
                    range: FROM_M.partition_point(|&from| from <= distance_m).max(1) - 1,
                    missed: false,
                };
                let Some(before) = self.last.insert(id, now) else {
                    continue;
                };
                let pause_ns = now_ns - before.at_ns;
                if pause_ns <= MAX_GAP_NS {
                    let tally = &mut tallies.entry(before.class_label).or_default()[before.range];
                    tally.tracked_ns += pause_ns;
                    tally.gaps += u32::from(before.missed && pause_ns > MIN_GAP_NS);
                }
            }
        }
        for last in self.last.values_mut() {
            last.missed |= last.at_ns < now_ns;
        }
        self.summary()
    }

    fn summary(&self) -> Vec<DetectionGaps> {
        let mut total = Tallies::new();
        for (class_label, tallies) in self.blocks.iter().flat_map(|(_, block)| block) {
            let sums = total.entry(*class_label).or_default();
            for (sum, tally) in sums.iter_mut().zip(tallies) {
                sum.gaps += tally.gaps;
                sum.tracked_ns += tally.tracked_ns;
            }
        }
        let mut summary = Vec::new();
        for (class_label, tallies) in total {
            for (range, tally) in tallies.iter().enumerate() {
                let tracked_minutes = tally.tracked_ns as f64 / 60.0e9;
                if tracked_minutes >= MIN_TRACKED_MINUTES {
                    summary.push(DetectionGaps {
                        class_label,
                        from_m: FROM_M[range],
                        to_m: FROM_M.get(range + 1).copied(),
                        gaps_per_minute: f64::from(tally.gaps) / tracked_minutes,
                        tracked_minutes,
                    });
                }
            }
        }
        summary
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCAN_NS: i64 = 100_000_000;

    /// Two objects at 3 and 12 m; `seen(scan, id)` tells who is detected.
    fn run(
        scans: std::ops::Range<i64>,
        monitor: &mut GapMonitor,
        seen: impl Fn(i64, u64) -> bool,
    ) -> Vec<DetectionGaps> {
        let established = BTreeSet::from([1, 2]);
        let mut gaps = Vec::new();
        for scan in scans {
            let all = [(1, (Some(2), 3.0)), (2, (Some(2), 12.0))];
            let detected = all.into_iter().filter(|&(id, _)| seen(scan, id)).collect();
            gaps = monitor.update(scan * SCAN_NS, &established, &detected);
        }
        gaps
    }

    #[test]
    fn pauses_are_counted_at_their_distance() {
        // The far one is missed for 3 scans every 10 s, and both for single
        // scans, which is no pause yet.
        let gaps = run(0..1201, &mut GapMonitor::default(), |scan, id| {
            !(scan % 100 == 50 || id == 2 && (20..23).contains(&(scan % 100)))
        });
        let [near, far] = &gaps[..] else {
            panic!("{gaps:?}");
        };
        assert_eq!((near.from_m, near.to_m), (0.0, Some(5.0)));
        assert_eq!((far.from_m, far.to_m), (10.0, Some(15.0)));
        assert_eq!(near.gaps_per_minute, 0.0);
        assert!((far.gaps_per_minute - 6.0).abs() < 1e-9, "{far:?}");
        assert!((far.tracked_minutes - 2.0).abs() < 1e-9, "{far:?}");
    }

    #[test]
    fn classes_are_counted_separately() {
        let mut monitor = GapMonitor::default();
        let established = BTreeSet::from([1, 2, 3]);
        let mut gaps = Vec::new();
        // A car, a person who is missed for 3 scans every 10 s, and something
        // without a class, all at the same distance.
        for scan in 0..1201 {
            let mut detected =
                BTreeMap::from([(1, (Some(1), 7.0)), (2, (Some(2), 7.0)), (3, (None, 7.0))]);
            if (20..23).contains(&(scan % 100)) {
                detected.remove(&2);
            }
            gaps = monitor.update(scan * SCAN_NS, &established, &detected);
        }
        let found: Vec<_> = gaps
            .iter()
            .map(|g| (g.class_label, g.from_m, g.gaps_per_minute.round()))
            .collect();
        assert_eq!(
            found,
            [(None, 5.0, 0.0), (Some(1), 5.0, 0.0), (Some(2), 5.0, 6.0)]
        );
    }

    #[test]
    fn little_time_missing_scans_and_long_absence_do_not_count() {
        assert!(run(0..590, &mut GapMonitor::default(), |_, _| true).is_empty());
        // Somebody away for 6 s was not missed by the detector.
        let gaps = run(0..1500, &mut GapMonitor::default(), |scan, _| {
            !(700..760).contains(&scan)
        });
        assert!(gaps.iter().all(|g| g.gaps_per_minute == 0.0), "{gaps:?}");
        // No scan for 1 s: the detector had no chance.
        let mut monitor = GapMonitor::default();
        run(0..700, &mut monitor, |_, _| true);
        let gaps = run(710..1400, &mut monitor, |_, _| true);
        assert!(gaps.iter().all(|g| g.gaps_per_minute == 0.0), "{gaps:?}");
    }

    #[test]
    fn old_pauses_are_forgotten() {
        let mut monitor = GapMonitor::default();
        let gaps = run(0..1200, &mut monitor, |scan, _| scan % 20 < 15);
        assert!(gaps.iter().all(|g| g.gaps_per_minute > 25.0), "{gaps:?}");
        let gaps = run(1200..4400, &mut monitor, |_, _| true);
        assert!(gaps.iter().all(|g| g.gaps_per_minute == 0.0), "{gaps:?}");
        assert!(
            gaps.iter().all(|g| g.tracked_minutes < 5.2) && gaps.len() == 2,
            "{gaps:?}"
        );
    }

    #[test]
    fn a_track_that_is_gone_or_interrupted_does_not_count() {
        let mut monitor = GapMonitor::default();
        run(0..700, &mut monitor, |_, _| true);
        run(700..705, &mut monitor, |_, _| false);
        monitor.interrupt();
        let gaps = run(705..800, &mut monitor, |_, _| true);
        assert!(gaps.iter().all(|g| g.gaps_per_minute == 0.0), "{gaps:?}");
        monitor.update(800 * SCAN_NS, &BTreeSet::new(), &BTreeMap::new());
        assert!(monitor.last.is_empty());
    }
}
