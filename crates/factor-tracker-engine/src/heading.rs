//! Small errors of the ego heading, found from the people around the robot.
//!
//! When the robot starts or stops turning, its heading in the map can lag a
//! few degrees behind for some scans (a slow localization, poses interpolated
//! between sparse ones). That is too little for a pose jump
//! ([`crate::pose_jump`]), but 5 degrees move a person at 15 m by 1.3 m, out
//! of reach of the association. All of them move around the robot by the same
//! angle, though, and that gives the error away.

use nalgebra::Vector2;

/// Below this many tracks or detections, turning fits by chance.
const MIN_PEOPLE: usize = 4;
/// Angles tried, in degrees; more is a pose jump.
const MAX_DEG: f64 = 8.0;
const STEP_DEG: f64 = 0.25;
/// Smaller errors are left to the filter.
const MIN_DEG: f64 = 1.5;
/// A track further than this from every detection counts as not detected (m).
const GATE_M: f64 = 0.6;
/// The fit must get better by this factor and by this many exact matches.
const MIN_RATIO: f64 = 1.3;
const MIN_GAIN: f64 = 1.0;
/// Share of the tracks (or detections, if fewer) that must then be matched.
const MIN_MATCHED: f64 = 0.6;

/// The angle (radians) by which the `tracks` have to turn around the sensor to
/// lie on the `detections`; `None` unless turning clearly helps. Both are
/// horizontal positions relative to the sensor, the tracks predicted to the
/// time of the scan.
pub(crate) fn heading_error(tracks: &[Vector2<f64>], detections: &[Vector2<f64>]) -> Option<f64> {
    let people = tracks.len().min(detections.len());
    if people < MIN_PEOPLE {
        return None;
    }
    // Turning keeps the distance to the sensor and moves by an angle of at most
    // MAX_DEG, so only these detections can come within the gate.
    let reach = 2.0 * (MAX_DEG.to_radians() / 2.0).sin();
    let candidates: Vec<(&Vector2<f64>, Vec<&Vector2<f64>>)> = tracks
        .iter()
        .map(|track| {
            let range = track.norm();
            let near = detections.iter().filter(|d| {
                (d.norm() - range).abs() < GATE_M && (*d - track).norm() < GATE_M + reach * range
            });
            (track, near.collect())
        })
        .collect();
    // Sum over the tracks of 1 (on a detection) to 0 (at the gate or beyond),
    // and the number of tracks within the gate.
    let fit = |angle: f64| {
        let turn = nalgebra::Rotation2::new(angle);
        let mut sum = 0.0;
        let mut matched = 0;
        for (track, near) in &candidates {
            let position = turn * *track;
            let distance = near
                .iter()
                .map(|d| (*d - position).norm())
                .fold(f64::INFINITY, f64::min);
            if distance < GATE_M {
                sum += 1.0 - distance / GATE_M;
                matched += 1;
            }
        }
        (sum, matched)
    };
    let (unturned, _) = fit(0.0);
    let (mut best, mut angle, mut matched) = (unturned, 0.0, 0);
    let steps = (MAX_DEG / STEP_DEG) as i32;
    for k in -steps..=steps {
        let candidate = (f64::from(k) * STEP_DEG).to_radians();
        let (sum, count) = fit(candidate);
        if sum > best {
            (best, angle, matched) = (sum, candidate, count);
        }
    }
    let clear = angle.abs() >= MIN_DEG.to_radians()
        && best >= unturned + MIN_GAIN
        && best >= unturned * MIN_RATIO
        && matched >= MIN_PEOPLE
        && matched as f64 >= MIN_MATCHED * people as f64;
    clear.then_some(angle)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn turned(people: &[Vector2<f64>], degrees: f64) -> Vec<Vector2<f64>> {
        let turn = nalgebra::Rotation2::new(degrees.to_radians());
        people.iter().map(|p| turn * p).collect()
    }

    fn people() -> Vec<Vector2<f64>> {
        [
            (12.0, 1.0),
            (15.0, -6.0),
            (-9.0, 10.0),
            (4.0, 17.0),
            (-14.0, -5.0),
        ]
        .map(|(x, y)| Vector2::new(x, y))
        .into()
    }

    #[test]
    fn a_common_turn_is_found() {
        for degrees in [-7.0, -2.0, 3.0, 6.0] {
            let mut detections = turned(&people(), degrees);
            // One person is not detected, one is new.
            detections[2] = Vector2::new(6.0, -3.0);
            let angle = heading_error(&people(), &detections).unwrap();
            assert!((angle.to_degrees() - degrees).abs() < 0.3, "{degrees}");
        }
    }

    #[test]
    fn people_who_walk_and_small_or_unclear_turns_change_nothing() {
        let steps = [
            (0.15, 0.0),
            (0.0, -0.15),
            (-0.1, 0.1),
            (0.1, 0.1),
            (0.0, 0.0),
        ];
        let walked: Vec<_> = people()
            .iter()
            .zip(steps)
            .map(|(p, (x, y))| p + Vector2::new(x, y))
            .collect();
        assert_eq!(heading_error(&people(), &walked), None);
        assert_eq!(heading_error(&people(), &turned(&people(), 1.0)), None);
        // Three people are not enough.
        let few = &people()[..3];
        assert_eq!(heading_error(few, &turned(few, 5.0)), None);
        assert_eq!(heading_error(&people(), &[]), None);
    }
}
