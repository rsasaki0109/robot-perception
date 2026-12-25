//! How late the ego poses are, estimated from the tracked objects.
//!
//! Detections are placed in the map with the ego pose of their scan. If that
//! pose is really the one of `d` earlier, everything around the robot is
//! shifted by the way the robot moved and turned within `d`. While the robot
//! drives evenly this looks like any other steady motion, but when it turns or
//! changes its speed, all tracks swerve with it. So the detections are placed
//! with the poses of several assumed delays, and the delay that lets the tracks
//! move most evenly wins.
//!
//! Every window of a second gives one cost per assumed delay, summed over the
//! tracks. The newest windows that together are certain enough give the
//! estimate, so a delay that sets in later is found too.

use std::collections::{HashMap, VecDeque};

use nalgebra::{Vector2, Vector3};
use robot_perception_core::RigidTransform3D;

const MS: i64 = 1_000_000;
/// Assumed delays: from the first, in steps, this many.
const FIRST_NS: i64 = -300 * MS;
const STEP_NS: i64 = 50 * MS;
const DELAYS: usize = 15;
const LAST_NS: i64 = FIRST_NS + STEP_NS * (DELAYS as i64 - 1);
const WINDOW_NS: i64 = 1_000 * MS;
/// Poses are interpolated between scans at most this far apart.
const MAX_GAP_NS: i64 = 350 * MS;
/// A track counts within a window with this many detections over half of it.
const MIN_DETECTIONS: usize = 4;
/// A detection further from the even motion counts linearly (m): a wrong
/// association must not decide.
const HUBER_M: f64 = 0.1;
/// Windows kept, and needed for an estimate.
const MAX_WINDOWS: usize = 180;
const MIN_WINDOWS: usize = 20;
/// Largest standard deviation of a usable estimate (ms).
const MAX_STD_MS: f64 = 8.0;
/// Detections are at least this uncertain (m), however little the windows
/// disagree: without it, rounding errors would give an estimate for a robot
/// that only drives evenly.
const MIN_NOISE_M: f64 = 0.03;
/// The estimate must rest on at least this many windows, counted by weight.
const MIN_EFFECTIVE: f64 = 3.0;
/// A delay is refuted by at most this many of the newest windows, when it costs
/// this many times the usual cost of a detection more than none. While a delay
/// lasts, 99 % of the windows stay below 26.
const REFUTING_WINDOWS: usize = 10;
const REFUTING_COST: f64 = 120.0;

type Costs = [f64; DELAYS];

/// Estimated delay of the poses and its standard deviation (ms).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PoseDelay {
    pub delay_ms: f64,
    pub std_ms: f64,
}

#[derive(Debug, Clone)]
struct Scan {
    time_ns: i64,
    pose: RigidTransform3D,
    /// Track id and position in the sensor frame.
    seen: Vec<(u64, Vector3<f64>)>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct PoseDelayMonitor {
    scans: VecDeque<Scan>,
    /// Start of the next window.
    start_ns: i64,
    windows: VecDeque<Costs>,
    /// Lowest cost per detection of the last windows: how much detections
    /// scatter anyway.
    scatter: VecDeque<f64>,
    /// A window was added since the last [`Self::refute`].
    fresh: bool,
    estimate: Option<PoseDelay>,
}

impl PoseDelayMonitor {
    /// The poses before this scan do not continue in it (a jump): no window
    /// spans both.
    pub(crate) fn interrupt(&mut self) {
        self.scans.clear();
    }

    /// Adds a scan with its pose as received and its tracked detections in the
    /// sensor frame; returns the current estimate.
    pub(crate) fn update(
        &mut self,
        time_ns: i64,
        pose: &RigidTransform3D,
        seen: Vec<(u64, Vector3<f64>)>,
    ) -> Option<PoseDelay> {
        if let Some(last) = self.scans.back() {
            let gap = time_ns - last.time_ns;
            if gap <= 0 || gap > MAX_GAP_NS {
                self.interrupt();
            }
        }
        if self.scans.is_empty() {
            self.start_ns = time_ns - FIRST_NS + MAX_GAP_NS / 4;
        }
        self.scans.push_back(Scan {
            time_ns,
            pose: pose.clone(),
            seen,
        });
        while time_ns >= self.start_ns + WINDOW_NS + LAST_NS + MAX_GAP_NS / 4 {
            if let Some((costs, detections)) = self.window_costs() {
                let lowest = costs.iter().copied().fold(f64::INFINITY, f64::min);
                self.scatter.push_back(lowest / detections as f64);
                if self.scatter.len() > MAX_WINDOWS {
                    self.scatter.pop_front();
                }
                self.fresh = true;
                self.windows.push_back(costs);
                if self.windows.len() > MAX_WINDOWS {
                    self.windows.pop_front();
                }
                self.estimate = estimate(&self.windows);
            }
            self.start_ns += WINDOW_NS;
            // The next window looks up poses from before it.
            while self.scans.len() >= 2
                && self.scans[1].time_ns <= self.start_ns + FIRST_NS - MAX_GAP_NS / 4
            {
                self.scans.pop_front();
            }
        }
        self.estimate
    }

    /// Whether the newest windows speak against poses that are `delay_ms` late
    /// and for ones in time: the delay has ended. An estimate rests on many
    /// windows and would notice much later. If so, the windows before them are
    /// forgotten.
    pub(crate) fn refute(&mut self, delay_ms: f64) -> bool {
        let first = FIRST_NS as f64 / MS as f64;
        let step = STEP_NS as f64 / MS as f64;
        let cost = |costs: &Costs, delay: f64| {
            let k = ((delay - first) / step).clamp(0.0, DELAYS as f64 - 1.0);
            let i = (k as usize).min(DELAYS - 2);
            costs[i] + (costs[i + 1] - costs[i]) * (k - i as f64)
        };
        if !std::mem::take(&mut self.fresh) {
            return false;
        }
        let mut usual: Vec<f64> = self.scatter.iter().copied().collect();
        usual.sort_unstable_by(f64::total_cmp);
        let usual = usual[usual.len() / 2].max(0.5 * MIN_NOISE_M * MIN_NOISE_M);
        let mut sum = 0.0;
        let newest = self.windows.iter().rev().take(REFUTING_WINDOWS);
        let against = newest.enumerate().find_map(|(n, costs)| {
            sum += cost(costs, delay_ms) - cost(costs, 0.0);
            (sum > REFUTING_COST * usual).then_some(n + 1)
        });
        if let Some(n) = against {
            self.windows.drain(..self.windows.len() - n);
            self.estimate = None;
        }
        against.is_some()
    }

    /// `position` of the sensor frame in the map, with the pose at `time_ns`.
    /// Between two scans the points are blended: for the few degrees a robot
    /// turns in between, that is exact to millimetres.
    fn place(&self, time_ns: i64, position: &Vector3<f64>) -> Vector2<f64> {
        let next = self
            .scans
            .partition_point(|s| s.time_ns <= time_ns)
            .clamp(1, self.scans.len() - 1);
        let (a, b) = (&self.scans[next - 1], &self.scans[next]);
        let share = (time_ns - a.time_ns) as f64 / (b.time_ns - a.time_ns) as f64;
        let share = share.clamp(0.0, 1.0);
        let at = |s: &Scan| s.pose.transform_position(position).xy();
        at(a) * (1.0 - share) + at(b) * share
    }

    /// Cost of every assumed delay in the window from `start_ns` and the number
    /// of its detections; `None` without a usable track.
    fn window_costs(&self) -> Option<(Costs, usize)> {
        let mut tracks: HashMap<u64, Vec<(i64, &Vector3<f64>)>> = HashMap::new();
        for scan in &self.scans {
            if (self.start_ns..self.start_ns + WINDOW_NS).contains(&scan.time_ns) {
                for (id, position) in &scan.seen {
                    tracks
                        .entry(*id)
                        .or_default()
                        .push((scan.time_ns, position));
                }
            }
        }
        let detections = tracks.values().map(Vec::len).sum();
        tracks.retain(|_, seen| {
            seen.len() >= MIN_DETECTIONS && seen[seen.len() - 1].0 - seen[0].0 >= WINDOW_NS / 2
        });
        if tracks.is_empty() {
            return None;
        }
        // In a fixed order, so that the sums do not depend on the hashing.
        let mut tracks: Vec<_> = tracks.into_iter().collect();
        tracks.sort_unstable_by_key(|(id, _)| *id);
        // Half way between two scans the noise of their poses averages out,
        // which would favour the delays that fall there. The mean of two
        // places half a scan period apart evens that out.
        let last = self.scans.len() - 1;
        let period = (self.scans[last].time_ns - self.scans[0].time_ns) / last as i64;
        let mut costs = [0.0; DELAYS];
        for (_, seen) in &tracks {
            for (k, cost) in costs.iter_mut().enumerate() {
                let delay = FIRST_NS + STEP_NS * k as i64;
                let points: Vec<(f64, Vector2<f64>)> = seen
                    .iter()
                    .map(|(t, position)| {
                        let seconds = (t - self.start_ns) as f64 / 1.0e9;
                        let at = |offset: i64| self.place(t + delay + offset, position);
                        (seconds, (at(-period / 4) + at(period / 4)) * 0.5)
                    })
                    .collect();
                *cost += unevenness(&points);
            }
        }
        Some((costs, detections))
    }
}

/// Huber cost of the distances to the best motion with constant velocity.
fn unevenness(points: &[(f64, Vector2<f64>)]) -> f64 {
    let n = points.len() as f64;
    let time = points.iter().map(|(t, _)| t).sum::<f64>() / n;
    let center = points.iter().map(|(_, p)| p).sum::<Vector2<f64>>() / n;
    let spread: f64 = points.iter().map(|(t, _)| (t - time).powi(2)).sum();
    let velocity = points
        .iter()
        .map(|(t, p)| (p - center) * (t - time))
        .sum::<Vector2<f64>>()
        / spread;
    points
        .iter()
        .map(|(t, p)| {
            let d = (p - center - velocity * (t - time)).norm();
            if d < HUBER_M {
                0.5 * d * d
            } else {
                HUBER_M * (d - 0.5 * HUBER_M)
            }
        })
        .sum()
}

/// The estimate from the newest windows that are certain enough together.
fn estimate(windows: &VecDeque<Costs>) -> Option<PoseDelay> {
    let mut sum = [0.0; DELAYS];
    for (n, costs) in windows.iter().rev().enumerate() {
        for (s, c) in sum.iter_mut().zip(costs) {
            *s += c;
        }
        if n + 1 >= MIN_WINDOWS {
            let found = minimum(windows.iter().rev().take(n + 1), &sum);
            if found.is_some() {
                return found;
            }
        }
    }
    None
}

/// Minimum of the summed costs by a parabola through the best assumed delay and
/// its neighbours. Its standard deviation follows from how much the single
/// windows disagree with it.
fn minimum<'a>(windows: impl Iterator<Item = &'a Costs>, sum: &Costs) -> Option<PoseDelay> {
    let best = (0..DELAYS).min_by(|&a, &b| sum[a].total_cmp(&sum[b]))?;
    if best == 0 || best == DELAYS - 1 {
        // Beyond the assumed delays, or nothing but noise.
        return None;
    }
    let i = best;
    let step = STEP_NS as f64 / MS as f64;
    let slope = |c: &Costs| (c[i + 1] - c[i - 1]) / (2.0 * step);
    let bend = |c: &Costs| (c[i + 1] - 2.0 * c[i] + c[i - 1]) / (step * step);
    let total = bend(sum);
    if total <= 0.0 {
        return None;
    }
    let offset = -slope(sum) / total;
    let (mut disagreement, mut weight, mut weight_squared) = (0.0, 0.0, 0.0);
    for costs in windows {
        disagreement += (slope(costs) + bend(costs) * offset).powi(2);
        let w = bend(costs).max(0.0);
        weight += w;
        weight_squared += w * w;
    }
    let std_ms = (disagreement.sqrt() / total).max(MIN_NOISE_M / total.sqrt());
    let certain = std_ms < MAX_STD_MS && weight * weight >= MIN_EFFECTIVE * weight_squared;
    let first = FIRST_NS as f64 / MS as f64;
    certain.then_some(PoseDelay {
        delay_ms: first + step * i as f64 + offset,
        std_ms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Matrix3;

    const PEOPLE: [(f64, f64, f64, f64); 3] = [
        (6.0, 2.0, 0.0, 0.0),
        (-4.0, 5.0, 0.8, 0.3),
        (3.0, -7.0, -0.5, 1.0),
    ];

    /// The robot's pose: it drives at 1 m/s and, if `turning`, swings its
    /// heading by 0.6 rad every 5 s.
    fn pose(t: f64, turning: bool) -> RigidTransform3D {
        let yaw: f64 = if turning { 0.6 * (1.25 * t).sin() } else { 0.0 };
        let (s, c) = yaw.sin_cos();
        RigidTransform3D::new(
            Matrix3::new(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0),
            Vector3::new(t, 0.0, 0.0),
        )
        .unwrap()
    }

    /// Estimates over 60 s at 10 Hz with poses `delay(t)` seconds late.
    fn run(people: usize, turning: bool, delay: impl Fn(f64) -> f64) -> Vec<Option<PoseDelay>> {
        run_with(people, turning, delay, |_, _, estimate| estimate)
    }

    /// Calls `each` with the time and the estimate after every scan.
    fn run_with<T>(
        people: usize,
        turning: bool,
        delay: impl Fn(f64) -> f64,
        mut each: impl FnMut(&mut PoseDelayMonitor, f64, Option<PoseDelay>) -> T,
    ) -> Vec<T> {
        let mut monitor = PoseDelayMonitor::default();
        (0..600)
            .map(|k| {
                let t = 0.1 * k as f64;
                let truth = pose(t, turning);
                let seen = PEOPLE[..people]
                    .iter()
                    .enumerate()
                    .map(|(id, (x, y, vx, vy))| {
                        // A few centimetres of noise.
                        let noise = 0.03 * (17.0 * t + 5.0 * id as f64).sin();
                        let p = Vector3::new(x + vx * t + noise, y + vy * t - noise, 0.0);
                        let p = truth.rotation().transpose() * (p - truth.translation());
                        (id as u64, p)
                    })
                    .collect();
                let received = pose(t - delay(t), turning);
                let estimate = monitor.update(k * 100_000_000, &received, seen);
                each(&mut monitor, t, estimate)
            })
            .collect()
    }

    #[test]
    fn finds_the_delay_with_a_single_person() {
        for people in [1, 3] {
            for delay in [-0.08, 0.0, 0.03, 0.1, 0.25] {
                let last = run(people, true, |_| delay)[599].unwrap();
                assert!(
                    (last.delay_ms - 1000.0 * delay).abs() < 6.0,
                    "{delay} {last:?}"
                );
            }
        }
    }

    #[test]
    fn a_robot_that_drives_evenly_tells_nothing() {
        assert!(run(3, false, |_| 0.2).iter().all(Option::is_none));
        assert!(run(0, true, |_| 0.2).iter().all(Option::is_none));
    }

    #[test]
    fn follows_a_delay_that_sets_in_later() {
        let found = run(3, true, |t| if t < 30.0 { 0.0 } else { 0.15 });
        assert!(found[290].unwrap().delay_ms.abs() < 6.0);
        assert!((found[599].unwrap().delay_ms - 150.0).abs() < 6.0);
    }

    #[test]
    fn a_delay_is_refuted_soon_after_its_end_but_not_before() {
        for delay in [-0.1, 0.1, 0.2] {
            let refuted = |end: f64| {
                let late = move |t| if t < end { delay } else { 0.0 };
                let each = |monitor: &mut PoseDelayMonitor, t, _| {
                    (t > 25.0 && monitor.refute(1000.0 * delay)).then_some(t)
                };
                run_with(3, true, late, each).into_iter().flatten().next()
            };
            assert_eq!(refuted(100.0), None);
            let after = refuted(40.0).unwrap() - 40.0;
            assert!((0.0..5.0).contains(&after), "{delay} {after}");
        }
    }

    #[test]
    fn a_pose_jump_and_a_gap_are_not_mistaken_for_a_delay() {
        let mut monitor = PoseDelayMonitor::default();
        let mut last = None;
        for k in 0..600_i64 {
            if k % 100 == 50 {
                // Two seconds without scans; the map moves by 3 m meanwhile.
                continue;
            }
            let t = 0.1 * k as f64;
            let truth = pose(t, true);
            if k % 100 == 0 {
                monitor.interrupt();
            }
            let jump = Vector3::new(3.0 * (k / 100) as f64, 0.0, 0.0);
            let placed =
                RigidTransform3D::new(*truth.rotation(), truth.translation() + jump).unwrap();
            let p = truth.rotation().transpose()
                * (Vector3::new(5.0 + 0.02 * (9.0 * t).sin(), 4.0, 0.0) - truth.translation());
            let time = k + 20 * ((k + 50) / 100);
            last = monitor.update(time * 100_000_000, &placed, vec![(1, p)]);
        }
        assert!(last.unwrap().delay_ms.abs() < 6.0, "{last:?}");
    }
}
