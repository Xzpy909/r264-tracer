//! Motion search: finds where a block was in an earlier picture.

use super::cost::{Block, Lambda, sad, satd, vector_cost};
use super::interpolated::Interpolated;
use crate::inter::{Area, MotionVector, Weights, combine_luma, weight_luma};

/// How far a block may reach out of the reference picture, in samples. There it
/// only finds the samples at the edge repeated.
const OUTSIDE: i32 = 24;

/// How often the search can move on by two samples.
const MAX_STEPS: u32 = 32;

/// Any motion up to this is allowed at every level, in samples.
const HORIZONTAL_RANGE: i32 = 2048;

/// In the order in which they lie around the middle.
const HEXAGON: [(i32, i32); 6] = [(-2, 0), (-1, -2), (1, -2), (2, 0), (1, 2), (-1, 2)];

const SQUARE: [(i32, i32); 8] = [
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 0),
    (1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
];

pub(super) struct Search<'a> {
    pub source: Block<'a>,
    pub reference: &'a Interpolated,
    /// Of the block in the picture.
    pub area: Area,
    pub lambda: Lambda,
    /// The limit for the vertical part of vectors, in samples.
    pub vertical_range: i16,
    /// What the vector is coded relative to.
    pub predicted: MotionVector,
    /// The reference list, which matters for the weights.
    pub list: usize,
    /// Those for a prediction from both lists if there is one from the other list,
    /// or else those for a single prediction.
    pub weights: Option<Weights>,
    /// The prediction from the other list, if they are combined.
    pub other: Option<&'a [u8; 256]>,
}

impl Search<'_> {
    /// Returns the best motion vector and its cost. Besides the obvious places, the
    /// search starts at the best of `starts`. `distances` are for [`Self::refine`].
    pub fn run(
        &self,
        starts: impl Iterator<Item = MotionVector>,
        distances: &[i32],
    ) -> (MotionVector, u32) {
        // Whole samples first.
        let first = [self.predicted, MotionVector::default()];
        let mut best = ((0, 0), u32::MAX);
        let mut tried = [(i32::MAX, 0); 8];
        for (i, start) in first.into_iter().chain(starts).enumerate() {
            let position = self.limit(((start.x as i32 + 2) >> 2, (start.y as i32 + 2) >> 2));
            if !tried.contains(&position) {
                tried[i % 8] = position;
                self.try_whole(position, &mut best);
            }
        }
        let mut last = None;
        for _ in 0..MAX_STEPS {
            // The others were near the last place as well.
            let is_new =
                |i: usize| last.is_none_or(|last| [0, 1, 5].contains(&((i + 6 - last) % 6)));
            last = self.step(&HEXAGON, is_new, &mut best);
            if last.is_none() {
                break;
            }
        }
        self.step(&SQUARE, |_| true, &mut best);

        // Then halves and quarters, where the transform makes a difference.
        self.refine(vector((best.0.0 * 4, best.0.1 * 4)), distances)
    }

    /// Tries the places around a vector at some distances in quarters of a sample,
    /// each time from the best one on. Returns that and its cost.
    pub fn refine(&self, start: MotionVector, distances: &[i32]) -> (MotionVector, u32) {
        let start = (start.x.into(), start.y.into());
        let mut best = (start, self.exact_cost(start));
        for &distance in distances {
            let (x, y) = best.0;
            for (dx, dy) in SQUARE {
                let position = (x + dx * distance, y + dy * distance);
                if !self.is_allowed(position) {
                    continue;
                }
                let cost = self.exact_cost(position);
                if cost < best.1 {
                    best = (position, cost);
                }
            }
        }
        (vector(best.0), best.1)
    }

    /// Tries the places around the best one that are new. Returns which one is better, if
    /// any is.
    fn step(
        &self,
        pattern: &[(i32, i32)],
        is_new: impl Fn(usize) -> bool,
        best: &mut ((i32, i32), u32),
    ) -> Option<usize> {
        let (x, y) = best.0;
        let mut found = None;
        for (i, (dx, dy)) in pattern.iter().enumerate() {
            let position = (x + dx, y + dy);
            if is_new(i) && position == self.limit(position) && self.try_whole(position, best) {
                found = Some(i);
            }
        }
        found
    }

    /// Whether vectors may be that long, in quarters of a sample.
    fn is_allowed(&self, (x, y): (i32, i32)) -> bool {
        let fits = |value: i32, range: i32| (-range * 4..range * 4).contains(&value);
        fits(x, HORIZONTAL_RANGE) && fits(y, self.vertical_range.into())
    }

    /// Keeps a position in whole samples to where vectors may point, with room for
    /// fractions.
    fn limit(&self, (x, y): (i32, i32)) -> (i32, i32) {
        let area = self.area;
        let range = |at: usize, len: usize, size: usize, largest: i32| {
            let lowest = -(at as i32) - OUTSIDE;
            let highest = (size - at - len) as i32 + OUTSIDE;
            (lowest.max(1 - largest), highest.min(largest - 1))
        };
        let horizontal = range(area.x, area.width, self.reference.width, HORIZONTAL_RANGE);
        let vertical = range(
            area.y,
            area.height,
            self.reference.height,
            self.vertical_range.into(),
        );
        (
            x.clamp(horizontal.0, horizontal.1),
            y.clamp(vertical.0, vertical.1),
        )
    }

    /// The cost of coding a vector.
    fn vector_cost(&self, position: (i32, i32)) -> u32 {
        vector_cost(self.lambda, vector(position), self.predicted)
    }

    /// Returns whether a position is better than the best one so far.
    fn try_whole(&self, position: (i32, i32), best: &mut ((i32, i32), u32)) -> bool {
        let (x, y) = position;
        let size = (self.area.width, self.area.height);
        let quarters = (x * 4, y * 4);
        let cost = self.vector_cost(quarters);
        let cost = cost
            + if self.weights.is_none() && self.other.is_none() {
                let place = (self.area.x as i32 + x, self.area.y as i32 + y);
                sad(self.source, self.reference.whole(place), size)
            } else {
                sad(self.source, self.predict(quarters, &mut [0; 256]), size)
            };
        let is_better = cost < best.1;
        if is_better {
            *best = (position, cost);
        }
        is_better
    }

    /// The cost of a position in quarters of a sample.
    fn exact_cost(&self, position: (i32, i32)) -> u32 {
        let mut buffer = [0; 256];
        let prediction = self.predict(position, &mut buffer);
        satd(self.source, prediction, (self.area.width, self.area.height))
            + self.vector_cost(position)
    }

    fn predict<'b>(&'b self, position: (i32, i32), buffer: &'b mut [u8; 256]) -> Block<'b> {
        let (area, vector) = (self.area, vector(position));
        let size = (area.width, area.height);
        match (self.other, &self.weights) {
            (None, None) => return self.reference.block(area, vector, buffer),
            (None, Some(weights)) => {
                self.reference.copy(area, vector, buffer);
                weight_luma(buffer, size, weights, self.list);
            }
            (Some(other), weights) => {
                let mut own = [0; 256];
                let own = self.reference.block(area, vector, &mut own);
                let mut sources = [(own.samples, own.stride), (other, 16)];
                if self.list == 1 {
                    sources.swap(0, 1);
                }
                combine_luma(sources, size, weights.as_ref(), buffer);
            }
        }
        Block {
            samples: buffer,
            stride: 16,
        }
    }
}

/// Positions are limited to what fits.
fn vector((x, y): (i32, i32)) -> MotionVector {
    MotionVector {
        x: x as i16,
        y: y as i16,
    }
}
