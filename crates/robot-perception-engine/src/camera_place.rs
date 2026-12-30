//! Finds out that boxes of people who are near get no position
//! ([`crate::TrackingMode::CameraOnly`]): then the setup has the camera at a
//! wrong height or not in its optical frame, or the ground is not where it says.
//!
//! The height of a box alone tells roughly how far away somebody is. Whoever
//! is well within the range by that should get a position, so people who are
//! only far away raise nothing.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

/// Boxes of people who are near, but get no position.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UnplacedPeople {
    /// The camera.
    pub sensor_id: u32,
    /// Its height above the ground according to the setup (m).
    pub camera_height_m: f64,
    /// Boxes of the last 3 s that are large enough for a person who is near.
    pub boxes: usize,
    /// How many of them got no position.
    pub without_position: usize,
}

/// The boxes of the last seconds of one camera.
#[derive(Debug, Clone, Default)]
pub(crate) struct UnplacedMonitor(VecDeque<(i64, usize, usize)>);

impl UnplacedMonitor {
    const WINDOW_NS: i64 = 3_000_000_000;
    /// The boxes are at least this far apart in time ...
    const MIN_NS: i64 = 2_000_000_000;
    /// ... and this many.
    const MIN_BOXES: usize = 10;

    /// `image`: what the image at `now` adds. The result is for the last seconds, if most got no position.
    pub(crate) fn update(
        &mut self,
        now: i64,
        image: Option<UnplacedPeople>,
    ) -> Option<UnplacedPeople> {
        let image = image?;
        if image.boxes > 0 {
            self.0.push_back((now, image.boxes, image.without_position));
        }
        while self
            .0
            .front()
            .is_some_and(|(t, ..)| now - t > Self::WINDOW_NS)
        {
            self.0.pop_front();
        }
        let (first, last) = (self.0.front()?.0, self.0.back()?.0);
        let boxes = self.0.iter().map(|(_, boxes, _)| boxes).sum();
        let without_position = self.0.iter().map(|(.., without)| without).sum();
        (last - first >= Self::MIN_NS && boxes >= Self::MIN_BOXES && 2 * without_position > boxes)
            .then_some(UnplacedPeople {
                boxes,
                without_position,
                ..image
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn needs_most_of_the_boxes_for_a_while() {
        let run = |without: fn(i64) -> usize, images: i64| {
            let mut monitor = UnplacedMonitor::default();
            (0..images)
                .map(|k| {
                    let image = UnplacedPeople {
                        sensor_id: 2,
                        camera_height_m: 0.0,
                        boxes: 2,
                        without_position: without(k),
                    };
                    monitor.update(k * 100_000_000, Some(image)).is_some()
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(run(|_| 2, 40).iter().position(|raised| *raised), Some(20));
        assert!(!run(|_| 1, 60).contains(&true));
        // Over once positions are found again.
        assert_eq!(run(|k| if k < 40 { 2 } else { 0 }, 80).last(), Some(&false));
    }
}
