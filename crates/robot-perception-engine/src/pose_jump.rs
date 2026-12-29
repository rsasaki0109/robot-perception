//! Ego-pose jumps: finding them, and keeping tracks through them.
//!
//! A localization system sometimes corrects itself by moving the robot in the
//! map at once (loop closure, relocalization, a glitch). The people around the
//! robot did not move, but in the map all detections jump, and their tracks
//! are lost. The engine predicts each pose from the motion before it; when
//! the actual pose is far away, the difference is the jump. Moving every track
//! by it keeps the tracks where they were relative to the robot. That is right
//! whether the pose was wrong before the jump or is wrong after it: the tracks
//! were built from detections placed with the same poses.
//!
//! The stages that combine several scans ([`crate::FixedLagSmoother`],
//! [`crate::FixedLagRefiner`]) need one continuous map; [`ContinuousMap`] gives
//! them one.

use nalgebra::{Matrix3, Matrix6, Rotation3, UnitQuaternion, Vector3};
use robot_perception_core::RigidTransform3D;

use crate::engine::LidarFrameOutput;
use crate::geometry::{compose, inverse};
use crate::setup::transform_to_vec16;

/// Limits of a normal pose change.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PoseLimits {
    /// Largest distance from the extrapolated pose (m).
    pub jump_m: f64,
    /// Largest angle from it (degrees).
    pub jump_deg: f64,
}

/// What [`PoseMonitor`] found in one pose.
#[derive(Debug, Clone, Default)]
pub(crate) struct PoseChange {
    /// The jump, as a transform of the tracking frame: it maps a point placed
    /// with the extrapolated pose to where the actual pose places it.
    pub jump: Option<RigidTransform3D>,
    /// The pose followed its motion before the jump, so the jump is one and
    /// not the jitter of a bad pose.
    pub steady: bool,
    /// Scans in a row with exactly this pose.
    pub identical: u32,
    /// Speed before the poses became identical (m/s).
    pub speed_before: f64,
}

/// Follows the sensor pose from scan to scan.
#[derive(Debug, Clone, Default)]
pub(crate) struct PoseMonitor {
    last: Option<(i64, RigidTransform3D)>,
    /// Latest real motion in the sensor's frame, and its duration (s).
    motion: Option<(RigidTransform3D, f64)>,
    /// The motion of the last scan if it was taken for a jump. When the next
    /// one is the same, it is how the robot moves and `motion` was wrong.
    rejected: Option<(RigidTransform3D, f64)>,
    /// Scans that followed the motion, up to [`Self::FULL_CREDIT`]; a jump
    /// takes [`Self::JUMP_COST`].
    credit: u32,
    identical: u32,
    speed: f64,
}

/// Axis times angle of a rotation. By way of a quaternion: `Rotation3::angle`
/// takes the arc cosine of the trace, which rounding pushes beyond 1 (NaN) for
/// some rotations by almost nothing.
pub(crate) fn turn_of(rotation: &Matrix3<f64>) -> Vector3<f64> {
    UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(*rotation)).scaled_axis()
}

/// The motion continued for `ratio` times its duration.
fn scaled(motion: &RigidTransform3D, ratio: f64) -> RigidTransform3D {
    let turn = turn_of(motion.rotation()) * ratio;
    RigidTransform3D::new(
        *Rotation3::from_scaled_axis(turn).matrix(),
        motion.translation() * ratio,
    )
    .unwrap_or_else(|_| RigidTransform3D::identity())
}

fn angle_deg(rotation: &Matrix3<f64>) -> f64 {
    turn_of(rotation).norm().to_degrees()
}

impl PoseMonitor {
    /// After a longer gap the pose cannot be predicted.
    const MAX_GAP_NS: i64 = 500_000_000;
    /// Enough for a glitch: a jump there and one back right after it.
    const FULL_CREDIT: u32 = 5;
    const JUMP_COST: u32 = 2;
    const STEADY_CREDIT: u32 = 3;

    pub(crate) fn update(
        &mut self,
        limits: PoseLimits,
        now: i64,
        pose: &RigidTransform3D,
    ) -> PoseChange {
        // Two cameras that take their images at the same time.
        if self.last.as_ref().is_some_and(|(t, _)| now == *t) {
            return PoseChange {
                identical: self.identical,
                ..PoseChange::default()
            };
        }
        if self
            .last
            .as_ref()
            .is_some_and(|(t, _)| now < *t || now - t > Self::MAX_GAP_NS)
        {
            *self = PoseMonitor::default();
        }
        let Some((t, previous)) = self.last.replace((now, pose.clone())) else {
            self.identical = 1;
            return PoseChange {
                identical: 1,
                ..PoseChange::default()
            };
        };
        let steady = self.credit >= Self::STEADY_CREDIT;
        let mut jump = None;
        if previous == *pose {
            // Frozen or standing still: not a motion to extrapolate from.
            self.identical = self.identical.saturating_add(1);
        } else {
            self.identical = 1;
            let dt = (now - t) as f64 / 1.0e9;
            let motion = compose(&inverse(&previous), pose);
            let off = |(before, before_dt): &(RigidTransform3D, f64)| {
                let expected = compose(&previous, &scaled(before, dt / before_dt));
                let miss = compose(&inverse(&expected), pose);
                (miss.translation().norm() > limits.jump_m
                    || angle_deg(miss.rotation()) > limits.jump_deg)
                    .then(|| compose(pose, &inverse(&expected)))
            };
            if self.rejected.as_ref().is_none_or(|m| off(m).is_some()) {
                jump = self.motion.as_ref().and_then(off);
            }
            // The jump itself is no motion; the one before it goes on.
            if jump.is_some() {
                self.rejected = Some((motion, dt));
                self.credit = self.credit.saturating_sub(Self::JUMP_COST);
            } else {
                if self.motion.is_some() {
                    self.credit = (self.credit + 1).min(Self::FULL_CREDIT);
                }
                self.speed = motion.translation().norm() / dt;
                self.motion = Some((motion, dt));
                self.rejected = None;
            }
        }
        PoseChange {
            jump,
            steady,
            identical: self.identical,
            speed_before: self.speed,
        }
    }
}

/// Moves a frame's tracks and observations by `transform`.
fn move_frame(frame: &mut LidarFrameOutput, transform: &RigidTransform3D) {
    let r = transform.rotation();
    let point = |p: &mut Vec<f64>| {
        if let [x, y, z] = p[..] {
            let moved = transform.transform_position(&Vector3::new(x, y, z));
            *p = moved.iter().copied().collect();
        }
    };
    frame.observations.iter_mut().for_each(point);
    for track in &mut frame.tracks {
        point(&mut track.position);
        if let [x, y, z] = track.velocity[..] {
            track.velocity = (r * Vector3::new(x, y, z)).iter().copied().collect();
        }
        if track.covariance.len() == 36 {
            let mut d = Matrix6::zeros();
            d.fixed_view_mut::<3, 3>(0, 0).copy_from(r);
            d.fixed_view_mut::<3, 3>(3, 3).copy_from(r);
            let p = d * Matrix6::from_row_slice(&track.covariance) * d.transpose();
            track.covariance = p.transpose().iter().copied().collect();
            track.refresh_uncertainty();
        }
    }
}

/// Expresses frames in the map as it was before all pose jumps, and back.
///
/// Put every frame through [`ContinuousMap::enter`] before the first stage
/// that combines scans, and what comes out of the last stage through
/// [`ContinuousMap::leave`]. Frames are not changed as long as no jump
/// ([`LidarFrameOutput::pose_jump_shift`]) or heading error
/// ([`LidarFrameOutput::heading_shift`]) occurred. Start a new one after a
/// timeline reset.
#[derive(Debug, Clone, Default)]
pub struct ContinuousMap {
    /// Per jump: its time and the transform from the continuous map to the
    /// map after it.
    jumps: Vec<(i64, RigidTransform3D)>,
}

impl ContinuousMap {
    /// Jumps older than this (ns) before the newest frame are dropped, except
    /// the last of them: no stage holds frames for so long.
    const KEEP_NS: i64 = 600_000_000_000;

    fn at(&self, timestamp_ns: i64) -> Option<&RigidTransform3D> {
        self.jumps
            .iter()
            .rev()
            .find(|(t, _)| *t <= timestamp_ns)
            .map(|(_, transform)| transform)
    }

    /// Maps the engine's next frame into the continuous map.
    pub fn enter(&mut self, frame: &mut LidarFrameOutput) {
        let now = frame.timestamp_ns;
        if let Some(shift) = frame
            .pose_jump_shift
            .as_deref()
            .or(frame.heading_shift.as_deref())
            .and_then(crate::setup::vec16_to_transform)
        {
            let total = match self.jumps.last() {
                Some((_, before)) => compose(&shift, before),
                None => shift,
            };
            self.jumps.push((now, total));
            while self.jumps.len() > 1 && self.jumps[1].0 < now - Self::KEEP_NS {
                self.jumps.remove(0);
            }
        }
        if let Some(transform) = self.at(now) {
            move_frame(frame, &inverse(transform));
        }
    }

    /// Maps a frame back into the map of its own time.
    pub fn leave(&self, frame: &mut LidarFrameOutput) {
        if let Some(transform) = self.at(frame.timestamp_ns) {
            move_frame(frame, transform);
        }
    }
}

/// The jump as reported in [`LidarFrameOutput::pose_jump_shift`].
pub(crate) fn shift_output(jump: &RigidTransform3D) -> Vec<f64> {
    transform_to_vec16(jump)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: PoseLimits = PoseLimits {
        jump_m: 0.5,
        jump_deg: 8.0,
    };

    fn pose(x: f64, yaw_deg: f64) -> RigidTransform3D {
        let r = Rotation3::from_euler_angles(0.0, 0.0, yaw_deg.to_radians());
        RigidTransform3D::new(*r.matrix(), Vector3::new(x, 0.0, 0.0)).unwrap()
    }

    /// Drives at 1 m/s for ten scans up to x = 0.4 m, then feeds `poses`.
    fn after_driving(poses: &[RigidTransform3D]) -> Vec<PoseChange> {
        let mut monitor = PoseMonitor::default();
        for k in -5..5 {
            let change = monitor.update(LIMITS, k * 100_000_000, &pose(0.1 * k as f64, 0.0));
            assert!(change.jump.is_none());
        }
        poses
            .iter()
            .enumerate()
            .map(|(k, p)| monitor.update(LIMITS, (5 + k as i64) * 100_000_000, p))
            .collect()
    }

    #[test]
    fn a_fast_car_going_almost_straight_does_not_jump() {
        // Headings and slopes for which the rotation between two scans is
        // nothing but rounding; 30 m/s.
        for n in 0..500 {
            let heading = 0.0123 * f64::from(n);
            let turned = |k: i64| {
                let tiny = 1e-9 * ((k * 7919) % 13) as f64;
                Rotation3::from_euler_angles(0.01, 0.02, heading + tiny)
            };
            let mut monitor = PoseMonitor::default();
            for k in 0..20_i64 {
                let way = turned(0) * Vector3::new(3.0 * k as f64, 0.0, 0.0);
                let pose = RigidTransform3D::new(*turned(k).matrix(), way).unwrap();
                let change = monitor.update(LIMITS, k * 100_000_000, &pose);
                assert!(change.jump.is_none(), "{n} {k}");
            }
        }
    }

    #[test]
    fn the_jump_excludes_the_robots_own_motion() {
        // Expected at 0.5; found at 2.5, then driving on.
        let changes = after_driving(&[pose(2.5, 0.0), pose(2.6, 0.0)]);
        assert!(changes[0].steady);
        let jump = changes[0].jump.as_ref().unwrap();
        assert!((jump.translation() - Vector3::new(2.0, 0.0, 0.0)).norm() < 1e-9);
        assert!(changes[1].jump.is_none());
    }

    #[test]
    fn a_glitch_jumps_there_and_back() {
        let changes = after_driving(&[pose(3.5, 0.0), pose(0.6, 0.0), pose(0.7, 0.0)]);
        let there = changes[0].jump.as_ref().unwrap();
        let back = changes[1].jump.as_ref().unwrap();
        assert!(compose(back, there).translation().norm() < 1e-9);
        assert!(changes[0].steady && changes[1].steady);
        assert!(changes[2].jump.is_none());
    }

    #[test]
    fn a_turn_jump_turns_about_the_robot() {
        let changes = after_driving(&[pose(0.5, 20.0)]);
        let jump = changes[0].jump.as_ref().unwrap();
        // The robot stays where it is, a point ahead of it moves.
        let robot = Vector3::new(0.5, 0.0, 0.0);
        assert!((jump.transform_position(&robot) - robot).norm() < 1e-9);
        assert!((angle_deg(jump.rotation()) - 20.0).abs() < 1e-6);
    }

    #[test]
    fn a_new_motion_is_accepted_with_the_second_scan() {
        // From 1 m/s to 8 m/s at once (or 1 m/s was a wrong estimate).
        let changes = after_driving(&[pose(1.2, 0.0), pose(2.0, 0.0), pose(2.8, 0.0)]);
        let jumps: Vec<bool> = changes.iter().map(|c| c.jump.is_some()).collect();
        assert_eq!(jumps, [true, false, false]);
    }

    #[test]
    fn jitter_is_not_steady() {
        let poses: Vec<_> = (0..20)
            .map(|k| pose(0.5 + if k % 2 == 0 { 0.4 } else { -0.4 }, 0.0))
            .collect();
        let changes = after_driving(&poses);
        // The first of them still look like jumps of a good pose.
        assert!(changes[7..].iter().all(|c| c.jump.is_none() || !c.steady));
    }

    #[test]
    fn the_catch_up_after_a_freeze_is_a_jump() {
        let mut poses = vec![pose(0.4, 0.0); 20];
        poses.push(pose(2.5, 0.0));
        let changes = after_driving(&poses);
        assert_eq!(changes[19].identical, 21);
        assert!((changes[19].speed_before - 1.0).abs() < 1e-9);
        let jump = changes[20].jump.as_ref().unwrap();
        assert!((jump.translation().x - 2.0).abs() < 1e-9);
    }
}
