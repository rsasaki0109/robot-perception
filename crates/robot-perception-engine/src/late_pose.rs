//! Correcting ego poses that are late or early.
//!
//! [`crate::pose_delay`] estimates how late the poses are. A pose that is `d`
//! late belongs to `d` before the scan, and the right one has not arrived yet:
//! it is predicted from how the robot moved and turned lately. A pose that is
//! early belongs to a later time, and the right one is among those received.
//! The estimate always rests on the poses as received, never on corrected ones,
//! so the correction cannot feed on itself.

use std::collections::VecDeque;

use nalgebra::Rotation3;
use robot_perception_core::RigidTransform3D;

use crate::geometry::{compose, inverse};
use crate::pose_delay::PoseDelay;
use crate::pose_jump::{turn_of, PoseLimits, PoseMonitor};

const MS: i64 = 1_000_000;
/// The motion is taken over this time.
const MOTION_NS: i64 = 200 * MS;
/// After a longer gap nothing is predicted.
const MAX_GAP_NS: i64 = 500 * MS;
/// Received poses are kept this long, for early ones.
const KEEP_NS: i64 = 600 * MS;
/// The applied delay changes at most this much per second (ms), so that the
/// tracks do not jump.
const CHANGE_MS_PER_S: f64 = 100.0;

/// Positions jitter when one is further from the motion before it than this
/// and what the robot can accelerate.
const JITTER_M: f64 = 0.05;
const MAX_ACCEL_MPS2: f64 = 3.0;
/// The way ahead is then averaged over about this time (s).
const JITTER_MEAN_S: f64 = 0.5;

/// A motion in the frame of its start, continued for `ratio` times its
/// duration with the same speed and turn rate.
fn continued(motion: &RigidTransform3D, ratio: f64) -> RigidTransform3D {
    let turn = turn_of(motion.rotation());
    // The way points along the mean heading, half the turn from the start.
    let bend = Rotation3::from_scaled_axis(turn * (0.5 * (ratio - 1.0)));
    RigidTransform3D::new(
        *Rotation3::from_scaled_axis(turn * ratio).matrix(),
        bend * motion.translation() * ratio,
    )
    .unwrap_or_else(|_| RigidTransform3D::identity())
}

#[derive(Debug, Clone, Default)]
pub(crate) struct LatePoseCorrector {
    poses: VecDeque<(i64, RigidTransform3D)>,
    jumps: PoseMonitor,
    /// From the received pose to the right one, in the sensor's frame.
    lead: Option<RigidTransform3D>,
    /// Delay to correct (ms); 0 while it is within the limit.
    target_ms: f64,
    applied_ms: f64,
}

impl LatePoseCorrector {
    /// Takes a new estimate. Correction starts beyond `limit_ms` (with twice
    /// the uncertainty) and ends below half of it. Without an estimate it
    /// stays as it is.
    pub(crate) fn learn(&mut self, estimate: Option<PoseDelay>, limit_ms: f64) {
        let Some(PoseDelay { delay_ms, std_ms }) = estimate else {
            return;
        };
        if delay_ms.abs() < 0.5 * limit_ms {
            self.target_ms = 0.0;
        } else if self.target_ms != 0.0 || delay_ms.abs() - 2.0 * std_ms > limit_ms {
            self.target_ms = delay_ms;
        }
    }

    /// The delay has ended: back to the poses as received.
    pub(crate) fn stop(&mut self) {
        self.target_ms = 0.0;
    }

    /// The delay corrected at the last scan (ms).
    pub(crate) fn applied_ms(&self) -> Option<f64> {
        (self.applied_ms != 0.0).then_some(self.applied_ms)
    }

    /// The transform of the tracking frame that takes the pose received for
    /// the scan at `now` to the right one; `None` if there is nothing to
    /// correct.
    pub(crate) fn update(
        &mut self,
        limits: PoseLimits,
        now: i64,
        pose: &RigidTransform3D,
    ) -> Option<RigidTransform3D> {
        let gap = self.poses.back().map(|(t, _)| now - t);
        if gap.is_some_and(|gap| gap <= 0 || gap > MAX_GAP_NS) {
            self.poses.clear();
            self.lead = None;
        }
        // A jump is no motion: the poses before it are moved along. Not for
        // positions that jump back and forth, as that would add up to a motion.
        let change = self.jumps.update(limits, now, pose);
        if let Some(jump) = change.jump.filter(|_| change.steady) {
            for (_, before) in &mut self.poses {
                *before = compose(&jump, before);
            }
        }
        self.poses.push_back((now, pose.clone()));
        while self.poses.len() > 2 && self.poses[1].0 <= now - KEEP_NS {
            self.poses.pop_front();
        }
        let most = CHANGE_MS_PER_S * gap.unwrap_or(0).clamp(0, MAX_GAP_NS) as f64 / 1.0e9;
        self.applied_ms += (self.target_ms - self.applied_ms).clamp(-most, most);
        if self.applied_ms == 0.0 {
            self.lead = None;
            return None;
        }
        let right = self.pose_at(now + (self.applied_ms * MS as f64) as i64)?;
        let lead = compose(&inverse(pose), &right);
        // Predicting from positions that jitter would magnify the jitter. The
        // turn is not averaged: it has to follow the robot at once.
        // Early poses are looked up, not predicted.
        let predicts = self.applied_ms > 0.0;
        let lead = match &self.lead {
            Some(before) if predicts && (!change.steady || self.jitters()) => {
                let seconds = gap.unwrap_or(0) as f64 / 1.0e9;
                let share = (seconds / JITTER_MEAN_S).min(1.0);
                let way = before.translation() * (1.0 - share) + lead.translation() * share;
                RigidTransform3D::new(*lead.rotation(), way).unwrap_or(lead)
            }
            _ => lead,
        };
        let right = compose(pose, &lead);
        self.lead = Some(lead);
        Some(compose(&right, &inverse(pose)))
    }

    /// Whether a received position is far from where the motion before it led.
    fn jitters(&self) -> bool {
        let scans = self.poses.iter().zip(self.poses.iter().skip(1));
        let motions = scans.map(|((ta, a), (tb, b))| {
            let motion = compose(&inverse(a), b);
            (motion, (tb - ta) as f64 / 1.0e9)
        });
        let motions: Vec<_> = motions.collect();
        motions.windows(2).any(|pair| {
            let ((before, dt_before), (after, dt)) = (&pair[0], &pair[1]);
            let expected = before.translation() * (dt / dt_before);
            (after.translation() - expected).norm() > JITTER_M + MAX_ACCEL_MPS2 * dt * dt
        })
    }

    /// The received poses, interpolated or continued to `time`.
    fn pose_at(&self, time: i64) -> Option<RigidTransform3D> {
        let last = self.poses.len().checked_sub(1).filter(|&n| n > 0)?;
        let newest = self.poses[last].0;
        let (a, b) = if time >= newest {
            let first = self
                .poses
                .partition_point(|(t, _)| *t < newest - MOTION_NS - MOTION_NS / 10);
            (first.min(last - 1), last)
        } else {
            let next = self.poses.partition_point(|(t, _)| *t <= time);
            (next.clamp(1, last) - 1, next.clamp(1, last))
        };
        let ((ta, from), (tb, to)) = (&self.poses[a], &self.poses[b]);
        let motion = compose(&inverse(from), to);
        let ratio = (time.max(*ta) - ta) as f64 / (tb - ta) as f64;
        Some(compose(from, &continued(&motion, ratio)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{Matrix3, Vector3};

    const LIMITS: PoseLimits = PoseLimits {
        jump_m: 0.5,
        jump_deg: 8.0,
    };

    /// Drives at 1 m/s on a circle, turning by 1 rad/s.
    fn pose(t: f64) -> RigidTransform3D {
        let (s, c) = t.sin_cos();
        RigidTransform3D::new(
            Matrix3::new(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0),
            Vector3::new(s, 1.0 - c, 0.0),
        )
        .unwrap()
    }

    fn off(a: &RigidTransform3D, b: &RigidTransform3D) -> (f64, f64) {
        let miss = compose(&inverse(a), b);
        (miss.translation().norm(), turn_of(miss.rotation()).norm())
    }

    fn known(delay_ms: f64) -> Option<PoseDelay> {
        Some(PoseDelay {
            delay_ms,
            std_ms: 4.0,
        })
    }

    #[test]
    fn late_and_early_poses_are_put_right_on_a_curve() {
        for delay in [-0.25, -0.08, 0.08, 0.25] {
            let mut corrector = LatePoseCorrector::default();
            corrector.learn(known(1000.0 * delay), 50.0);
            for k in 0..60 {
                let t = 0.1 * k as f64;
                let received = pose(t - delay);
                let change = corrector.update(LIMITS, k * 100 * MS, &received);
                if k > 30 {
                    let (way, angle) = off(&compose(&change.unwrap(), &received), &pose(t));
                    // The way is scaled as if straight: some mm on this curve.
                    assert!(way < 0.005 && angle < 1e-6, "{delay} {k} {way} {angle}");
                }
            }
            assert!((corrector.applied_ms().unwrap() - 1000.0 * delay).abs() < 1e-9);
        }
    }

    #[test]
    fn it_starts_and_ends_gently_and_only_when_certain() {
        let mut corrector = LatePoseCorrector::default();
        let step = |corrector: &mut LatePoseCorrector, k: i64| {
            corrector.update(LIMITS, k * 100 * MS, &pose(0.1 * k as f64));
            corrector.applied_ms().unwrap_or(0.0)
        };
        // 55 ms, but not beyond the limit by twice the uncertainty.
        corrector.learn(known(55.0), 50.0);
        assert_eq!(step(&mut corrector, 0), 0.0);
        assert_eq!(step(&mut corrector, 1), 0.0);
        corrector.learn(known(100.0), 50.0);
        assert!((step(&mut corrector, 2) - 10.0).abs() < 1e-9);
        assert!((step(&mut corrector, 3) - 20.0).abs() < 1e-9);
        for k in 4..20 {
            step(&mut corrector, k);
        }
        // Without an estimate, and with one a little below the limit, it stays.
        corrector.learn(None, 50.0);
        assert_eq!(step(&mut corrector, 20), 100.0);
        corrector.learn(known(40.0), 50.0);
        assert_eq!(step(&mut corrector, 21), 90.0);
        corrector.learn(known(5.0), 50.0);
        for k in 22..40 {
            step(&mut corrector, k);
        }
        assert_eq!(corrector.applied_ms(), None);
    }

    #[test]
    fn a_pose_jump_is_not_continued() {
        let mut corrector = LatePoseCorrector::default();
        corrector.learn(known(200.0), 50.0);
        let jump =
            RigidTransform3D::new(Matrix3::identity(), Vector3::new(3.0, -2.0, 0.0)).unwrap();
        for k in 0..60 {
            let t = 0.1 * k as f64;
            let world = |p: RigidTransform3D| if k >= 40 { compose(&jump, &p) } else { p };
            let received = world(pose(t - 0.2));
            let change = corrector.update(LIMITS, k * 100 * MS, &received);
            if k > 30 {
                let (way, _) = off(&compose(&change.unwrap(), &received), &world(pose(t)));
                assert!(way < 0.01, "{k} {way}");
            }
        }
    }

    #[test]
    fn jittering_positions_are_not_magnified() {
        let mut corrector = LatePoseCorrector::default();
        corrector.learn(known(100.0), 50.0);
        let (mut received_off, mut corrected_off) = (0.0, 0.0);
        for k in 0..200 {
            let t = 0.1 * k as f64;
            // Up to 0.2 m, unrelated from scan to scan.
            let noise = |salt: i64| 0.2 * (((k * 7919 + salt) % 101) as f64 / 50.0 - 1.0);
            let shift = Vector3::new(noise(17), noise(61), 0.0);
            let jitter = RigidTransform3D::new(Matrix3::identity(), shift).unwrap();
            let received = compose(&jitter, &pose(t - 0.1));
            let change = corrector.update(LIMITS, k * 100 * MS, &received);
            if k > 30 {
                let right = compose(&change.unwrap(), &received);
                received_off += off(&received, &pose(t)).0.powi(2);
                corrected_off += off(&right, &pose(t)).0.powi(2);
            }
        }
        assert!(
            corrected_off < received_off,
            "{corrected_off} {received_off}"
        );
    }

    #[test]
    fn nothing_is_predicted_after_a_gap() {
        let mut corrector = LatePoseCorrector::default();
        corrector.learn(known(100.0), 50.0);
        for k in 0..20 {
            corrector.update(LIMITS, k * 100 * MS, &pose(0.1 * k as f64));
        }
        assert!(corrector.update(LIMITS, 5_000 * MS, &pose(5.0)).is_none());
        assert!(corrector.update(LIMITS, 5_100 * MS, &pose(5.1)).is_some());
    }
}
