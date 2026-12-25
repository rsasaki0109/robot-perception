//! How likely a track has moved from one person to another.
//!
//! In a crowd a track sometimes continues on a neighbour's detections. The
//! tracker cannot prevent every such swap, but the association that caused it
//! usually looks uncertain: the detection was far from the prediction, the
//! track had been without detections, or another assignment was nearly as
//! good. A logistic model turns these three into the probability that one
//! update changed the person, and [`IdentityRisk`] combines the updates of
//! the last second.
//!
//! The coefficients were fitted on five crowded CODa windows (10 Hz LiDAR,
//! pedestrians, association by distance within 1 m) and checked on three
//! others; see `docs/operations.md`. Classes with an association distance of
//! their own, such as vehicles, are larger and further apart than people:
//! their distances count relative to it. The coefficients are not calibrated for
//! other rates or settings.

use std::collections::VecDeque;

/// Updates older than this no longer count.
const WINDOW_NS: i64 = 1_000_000_000;
/// Scaled distance (m for people) at which an association stops being an
/// alternative.
const ALTERNATIVE_M: f64 = 1.0;
/// Of the re-acquisitions that could be judged, 37 of 57 were wrong.
const REACQUIRED_PROBABILITY: f64 = 0.65;

/// Probability that an update moved the track to another person.
///
/// `scale`: the association distance of the track's class relative to the
/// 1 m of people; `distance_m` and `margin_m` are divided by it;
/// `distance_m`: horizontal distance between prediction and detection;
/// `coast_s`: time since the track's previous detection;
/// `margin_m`: how much longer the total distance of the best alternative
/// assignment is ([`assignment_margin`]).
fn change_probability(scale: f64, distance_m: f64, coast_s: f64, margin_m: f64) -> f64 {
    // Objects that need more room are fewer on the same area.
    let logit = -5.55 - 2.0 * scale.ln()
        + 3.00 * distance_m
        + 0.66 * (coast_s.clamp(0.1, 3.0) / 0.1).ln()
        + 1.64 * (1.0 - margin_m.clamp(0.0, 1.0));
    1.0 / (1.0 + (-logit).exp())
}

/// Extra total distance (m) of the best alternative to giving detection `j`
/// to track `i`: another track takes it, swapping with `i` or leaving it
/// without a detection (which costs [`ALTERNATIVE_M`]), or `i` takes a
/// detection nobody got. `distances[track][detection]` is infinite for
/// impossible pairs; `detection_of[track]` and `taken[detection]` describe
/// the assignment.
fn assignment_margin(
    distances: &[Vec<f64>],
    detection_of: &[Option<usize>],
    taken: &[bool],
    i: usize,
    j: usize,
) -> f64 {
    let own = distances[i][j];
    let within = |d: f64| d <= ALTERNATIVE_M;
    let others = (0..distances.len())
        .filter(|&k| k != i && within(distances[k][j]))
        .map(|k| match detection_of[k] {
            None => distances[k][j] - own,
            Some(l) => distances[k][j] + distances[i][l].min(ALTERNATIVE_M) - own - distances[k][l],
        });
    let free = (0..taken.len())
        .filter(|&l| !taken[l] && within(distances[i][l]))
        .map(|l| distances[i][l] - own);
    others.chain(free).fold(f64::INFINITY, f64::min)
}

/// Per matched pair `(track, detection)`, the probability that the update
/// moved the track to another person. `coast_s[track]` is the time since the
/// track's previous detection, `scales[track]` as in [`change_probability`];
/// `distances` are in metres.
pub(super) fn pair_change_probabilities(
    distances: &[Vec<f64>],
    pairs: &[(usize, usize)],
    coast_s: &[f64],
    scales: &[f64],
) -> Vec<f64> {
    let distances: Vec<Vec<f64>> = distances
        .iter()
        .zip(scales)
        .map(|(row, scale)| row.iter().map(|d| d / scale).collect())
        .collect();
    let mut detection_of = vec![None; distances.len()];
    let mut taken = vec![false; distances.first().map_or(0, Vec::len)];
    for &(i, j) in pairs {
        detection_of[i] = Some(j);
        taken[j] = true;
    }
    pairs
        .iter()
        .map(|&(i, j)| {
            let margin = assignment_margin(&distances, &detection_of, &taken, i, j);
            change_probability(scales[i], distances[i][j], coast_s[i], margin)
        })
        .collect()
}

/// The recent updates of one track.
#[derive(Debug, Clone, Default)]
pub(super) struct IdentityRisk {
    /// `(time, ln(1 - probability))` of the updates within the window.
    updates: VecDeque<(i64, f64)>,
}

impl IdentityRisk {
    /// Records an update that changed the person with `probability`.
    pub(super) fn record(&mut self, now_ns: i64, probability: f64) {
        while self
            .updates
            .front()
            .is_some_and(|&(t, _)| now_ns - t >= WINDOW_NS)
        {
            self.updates.pop_front();
        }
        self.updates.push_back((now_ns, (-probability).ln_1p()));
    }

    /// Records a re-acquisition.
    pub(super) fn record_reacquired(&mut self, now_ns: i64) {
        self.record(now_ns, REACQUIRED_PROBABILITY);
    }

    /// Probability that the track changed the person within the last second.
    pub(super) fn probability(&self, now_ns: i64) -> f64 {
        let kept: f64 = self
            .updates
            .iter()
            .filter(|&&(t, _)| now_ns - t < WINDOW_NS)
            .map(|&(_, log)| log)
            .sum();
        -kept.exp_m1()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    const FAR: f64 = f64::INFINITY;

    #[test]
    fn margin_is_the_cost_of_the_best_alternative() {
        // Nobody else can take the detection.
        let alone = [vec![0.1]];
        assert_eq!(
            assignment_margin(&alone, &[Some(0)], &[true], 0, 0),
            f64::INFINITY
        );
        // Swapping two tracks: 0.5 + 0.6 instead of 0.1 + 0.2.
        let swap = [vec![0.1, 0.5], vec![0.6, 0.2]];
        let of = [Some(0), Some(1)];
        assert_relative_eq!(
            assignment_margin(&swap, &of, &[true, true], 0, 0),
            0.8,
            epsilon = 1e-12
        );
        // A coasting track could have had it.
        let coasting = [vec![0.1], vec![0.3]];
        assert_relative_eq!(
            assignment_margin(&coasting, &[Some(0), None], &[true], 0, 0),
            0.2,
            epsilon = 1e-12
        );
        // The track could have taken a free detection.
        let free = [vec![0.1, 0.4]];
        assert_relative_eq!(
            assignment_margin(&free, &[Some(0)], &[true, false], 0, 0),
            0.3,
            epsilon = 1e-12
        );
        // The other track takes it and this one goes without (1 m).
        let steal = [vec![0.1, FAR], vec![0.4, 0.2]];
        assert_relative_eq!(
            assignment_margin(&steal, &of, &[true, true], 0, 0),
            1.1,
            epsilon = 1e-12
        );
    }

    #[test]
    fn uncertain_updates_are_riskier() {
        let clear = change_probability(1.0, 0.05, 0.1, 1.0);
        assert!(clear < 0.01, "{clear}");
        assert!(change_probability(1.0, 0.6, 0.1, 1.0) > 3.0 * clear);
        assert!(change_probability(1.0, 0.05, 1.0, 1.0) > 3.0 * clear);
        assert!(change_probability(1.0, 0.05, 0.1, 0.0) > 3.0 * clear);
    }

    #[test]
    fn distances_count_relative_to_the_size_of_the_class() {
        // A car and a person, both 0.9 m from the prediction after 2 s.
        let distances = [vec![0.9, FAR], vec![FAR, 0.9]];
        let p = pair_change_probabilities(&distances, &[(0, 0), (1, 1)], &[2.0; 2], &[2.0, 1.0]);
        assert!(p[0] < 0.05, "{p:?}");
        assert!(p[1] > 0.2, "{p:?}");
        // Two cars 1.5 m apart are close to each other: the other one is an
        // alternative.
        let near = [vec![0.1, 1.6], vec![1.4, 0.1]];
        let of = |scale: f64| {
            pair_change_probabilities(&near, &[(0, 0), (1, 1)], &[0.1; 2], &[scale; 2])[0]
        };
        let apart = [vec![0.1, 8.0], vec![8.0, 0.1]];
        let alone = pair_change_probabilities(&apart, &[(0, 0), (1, 1)], &[0.1; 2], &[4.0; 2])[0];
        assert!(of(4.0) > 1.5 * alone);
    }

    #[test]
    fn risk_accumulates_and_expires_after_a_second() {
        let mut risk = IdentityRisk::default();
        assert_eq!(risk.probability(0), 0.0);
        risk.record(0, 0.2);
        risk.record(500_000_000, 0.5);
        assert_relative_eq!(risk.probability(500_000_000), 0.6, epsilon = 1e-12);
        assert_relative_eq!(risk.probability(1_000_000_000), 0.5, epsilon = 1e-12);
        assert_eq!(risk.probability(1_500_000_000), 0.0);
        risk.record(5_000_000_000, 0.1);
        assert_eq!(risk.updates.len(), 1);
    }
}
