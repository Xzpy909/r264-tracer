//! Motion search: finds where a block was in an earlier picture.

use super::cost::{Block, Lambda, sad, sad_of_average, satd, vector_cost};
use super::interpolated::Interpolated;
use crate::inter::{Area, MotionVector, Weights, combine_blocks, weight_block};

/// How far a block may reach out of the reference picture, in samples. There it
/// only finds the samples at the edge repeated.
const OUTSIDE: i32 = 24;

/// How often the search can move on by one or two samples.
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

/// The first and the last are opposite each other, and so are the other two.
const DIAMOND: [(i32, i32); 4] = [(-1, 0), (0, -1), (0, 1), (1, 0)];

/// How a motion search goes about it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Method {
    /// Tries the eight nearest places at the end, and compares them with a transform.
    Thorough,
    /// Only tries the four nearest places each time, and compares samples without a
    /// transform until the end.
    Quick,
    /// The same, but the transform is missing at the end as well. The cost is then only
    /// good for comparisons.
    Simple,
    /// Like the quick one for the small images of the lookahead, where motion is found first. It
    /// goes further, but not to quarters of a sample.
    Preview,
    /// The same if something is known about the motion. It does not go further then.
    PreviewNearby,
}

/// A position and its cost.
type Best = ((i32, i32), u32);

pub(super) struct Search<'a> {
    source: Block<'a>,
    reference: &'a Interpolated,
    /// Of the block in the picture.
    area: Area,
    lambda: Lambda,
    /// What the vector is coded relative to.
    predicted: MotionVector,
    /// The limit for the vertical part of vectors, in samples.
    vertical_range: i32,
    /// The lowest and the highest position in whole samples, which leave room for
    /// fractions.
    lowest: (i32, i32),
    highest: (i32, i32),
    /// The reference list, which matters for the weights.
    pub list: usize,
    /// Those for a prediction from both lists if there is one from the other list,
    /// or else those for a single prediction.
    pub weights: Option<&'a Weights>,
    /// The prediction from the other list, if they are combined.
    pub other: Option<&'a [u8; 256]>,
}

impl<'a> Search<'a> {
    /// Prepares to look for a block in another picture.
    pub fn new(
        source: Block<'a>,
        reference: &'a Interpolated,
        area: Area,
        lambda: Lambda,
        vertical_range: i16,
        predicted: MotionVector,
    ) -> Search<'a> {
        let vertical_range = i32::from(vertical_range);
        let (width, height) = reference.size();
        let range = |at: usize, len: usize, size: usize, largest: i32| {
            let lowest = -(at as i32) - OUTSIDE;
            let highest = (size - at - len) as i32 + OUTSIDE;
            (lowest.max(1 - largest), highest.min(largest - 1))
        };
        let horizontal = range(area.x, area.width, width, HORIZONTAL_RANGE);
        let vertical = range(area.y, area.height, height, vertical_range);
        Search {
            source,
            reference,
            area,
            lambda,
            predicted,
            vertical_range,
            lowest: (horizontal.0, vertical.0),
            highest: (horizontal.1, vertical.1),
            list: 0,
            weights: None,
            other: None,
        }
    }

    /// Returns the best motion vector and its cost. Besides the obvious places, the
    /// search starts at the best of `starts`.
    pub fn run(
        &self,
        starts: impl Iterator<Item = MotionVector>,
        method: Method,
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
        // The others were near the last place as well.
        let is_new = |i: usize, last: usize| [0, 1, 5].contains(&((i + 6 - last) % 6));
        if matches!(method, Method::Thorough | Method::Preview) {
            self.walk(&HEXAGON, is_new, &mut best);
        }
        if method == Method::Thorough {
            self.step(&SQUARE, |_| true, &mut best);
            // Then halves and quarters, where the transform makes a difference.
            return self.refine(vector((best.0.0 * 4, best.0.1 * 4)), &[2, 1]);
        }
        // Here the last place is next to the new one.
        self.walk(&DIAMOND, |i, last| i + last != 3, &mut best);
        let distances: &[i32] = match method {
            Method::Preview | Method::PreviewNearby => &[2],
            _ => &[2, 1],
        };
        let ((x, y), cost) = best;
        let best = self.refine_quickly(((x * 4, y * 4), cost), distances);
        match method {
            Method::Simple => (vector(best.0), best.1),
            _ => (vector(best.0), self.exact_cost(best.0)),
        }
    }

    /// Tries the places around a vector at some distances in quarters of a sample,
    /// each time from the best one on. Returns that and its cost.
    pub fn refine(&self, start: MotionVector, distances: &[i32]) -> (MotionVector, u32) {
        let start = (start.x.into(), start.y.into());
        let mut best = (start, self.exact_cost(start));
        for &distance in distances {
            self.try_around(&SQUARE, distance, |place| self.exact_cost(place), &mut best);
        }
        (vector(best.0), best.1)
    }

    /// The same in less time.
    fn refine_quickly(&self, mut best: Best, distances: &[i32]) -> Best {
        for &distance in distances {
            self.try_around(&DIAMOND, distance, |place| self.cost(place), &mut best);
        }
        best
    }

    fn try_around(
        &self,
        pattern: &[(i32, i32)],
        distance: i32,
        cost: impl Fn((i32, i32)) -> u32,
        best: &mut Best,
    ) {
        let (x, y) = best.0;
        for (dx, dy) in pattern {
            let position = (x + dx * distance, y + dy * distance);
            if self.is_allowed(position) {
                let cost = cost(position);
                if cost < best.1 {
                    *best = (position, cost);
                }
            }
        }
    }

    /// Goes on step by step until no place around the best one is better. `is_new` tells
    /// whether one of them was not there in the last step already, which went in the second
    /// direction.
    fn walk(&self, pattern: &[(i32, i32)], is_new: impl Fn(usize, usize) -> bool, best: &mut Best) {
        let mut last = None;
        for _ in 0..MAX_STEPS {
            last = self.step(pattern, |i| last.is_none_or(|last| is_new(i, last)), best);
            if last.is_none() {
                break;
            }
        }
    }

    /// Tries the places around the best one that are new. Returns which one is better, if
    /// any is.
    fn step(
        &self,
        pattern: &[(i32, i32)],
        is_new: impl Fn(usize) -> bool,
        best: &mut Best,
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
        fits(x, HORIZONTAL_RANGE) && fits(y, self.vertical_range)
    }

    /// Keeps a position in whole samples to where vectors may point.
    fn limit(&self, (x, y): (i32, i32)) -> (i32, i32) {
        (
            x.clamp(self.lowest.0, self.highest.0),
            y.clamp(self.lowest.1, self.highest.1),
        )
    }

    /// The cost of coding a vector.
    fn vector_cost(&self, position: (i32, i32)) -> u32 {
        vector_cost(self.lambda, vector(position), self.predicted)
    }

    /// Returns whether a position in whole samples is better than the best one so far.
    fn try_whole(&self, position: (i32, i32), best: &mut Best) -> bool {
        let cost = self.cost((position.0 * 4, position.1 * 4));
        let is_better = cost < best.1;
        if is_better {
            *best = (position, cost);
        }
        is_better
    }

    fn size(&self) -> (usize, usize) {
        (self.area.width, self.area.height)
    }

    /// The cost of a position in quarters of a sample, without a transform.
    fn cost(&self, position: (i32, i32)) -> u32 {
        let difference = if self.weights.is_none() && self.other.is_none() {
            match self.reference.nearest(self.area, vector(position)) {
                (block, None) => sad(self.source, block, self.size()),
                (a, Some(b)) => sad_of_average(self.source, [a, b], self.size()),
            }
        } else {
            let mut buffer = [0; 256];
            sad(
                self.source,
                self.predict(position, &mut buffer),
                self.size(),
            )
        };
        difference + self.vector_cost(position)
    }

    /// The same with one.
    fn exact_cost(&self, position: (i32, i32)) -> u32 {
        let mut buffer = [0; 256];
        let prediction = self.predict(position, &mut buffer);
        satd(self.source, prediction, self.size()) + self.vector_cost(position)
    }

    fn predict<'b>(&'b self, position: (i32, i32), buffer: &'b mut [u8; 256]) -> Block<'b> {
        let (area, vector) = (self.area, vector(position));
        match (self.other, self.weights) {
            (None, None) => return self.reference.block(area, vector, buffer),
            (None, Some(weights)) => {
                self.reference.copy(area, vector, buffer);
                weight_block(buffer, self.size(), weights, 0, self.list);
            }
            (Some(other), weights) => {
                let mut own = [0; 256];
                let own = self.reference.block(area, vector, &mut own);
                let mut sources = [(own.samples, own.stride), (other, 16)];
                if self.list == 1 {
                    sources.swap(0, 1);
                }
                combine_blocks(sources, self.size(), weights, 0, buffer);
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
