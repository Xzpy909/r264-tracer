//! Motion search: finds where a macroblock was in the last picture.

use super::cost::{Block, Lambda, sad, satd, signed_bits};
use crate::inter::{Area, MotionVector, predict_luma};
use crate::motion::WholeMotion;
use crate::shared::View;

/// How far a block may reach out of the reference picture, in samples. There it
/// only finds the samples at the edge repeated.
const OUTSIDE: i32 = 24;

/// How often the search can move on by two samples.
const MAX_STEPS: u32 = 32;

/// Any motion up to this is allowed at every level, in samples.
const HORIZONTAL_RANGE: i32 = 2048;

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
    pub reference: &'a View,
    /// Of the macroblock in the picture.
    pub x: usize,
    pub y: usize,
    pub lambda: Lambda,
    /// The limit for the vertical part of vectors, in samples.
    pub vertical_range: i16,
    pub motion: &'a WholeMotion,
}

impl Search<'_> {
    /// Returns the best motion vector and its cost.
    pub fn run(&self, other_start: Option<MotionVector>) -> (MotionVector, u32) {
        // Whole samples first.
        let starts = [Some(self.motion.predicted), Some(MotionVector::default())];
        let starts = starts.into_iter().chain(self.motion.nearby);
        let mut best = ((0, 0), u32::MAX);
        let mut tried = [(i32::MAX, 0); 6];
        for (i, start) in starts.chain([other_start]).flatten().enumerate() {
            let position = self.limit(((start.x as i32 + 2) >> 2, (start.y as i32 + 2) >> 2));
            if !tried.contains(&position) {
                tried[i] = position;
                self.try_whole(position, &mut best);
            }
        }
        for _ in 0..MAX_STEPS {
            if !self.step(&HEXAGON, &mut best) {
                break;
            }
        }
        self.step(&SQUARE, &mut best);

        // Then halves and quarters, where the transform makes a difference.
        let whole = (best.0.0 * 4, best.0.1 * 4);
        let mut best = (whole, self.exact_cost(whole));
        for distance in [2, 1] {
            let (x, y) = best.0;
            for (dx, dy) in SQUARE {
                let position = (x + dx * distance, y + dy * distance);
                let cost = self.exact_cost(position);
                if cost < best.1 {
                    best = (position, cost);
                }
            }
        }
        (vector(best.0), best.1)
    }

    /// Tries the places around the best one. Returns whether any is better.
    fn step(&self, pattern: &[(i32, i32)], best: &mut ((i32, i32), u32)) -> bool {
        let (x, y) = best.0;
        for (dx, dy) in pattern {
            let position = (x + dx, y + dy);
            if position == self.limit(position) {
                self.try_whole(position, best);
            }
        }
        best.0 != (x, y)
    }

    /// Keeps a position in whole samples to where vectors may point, with room for
    /// fractions.
    fn limit(&self, (x, y): (i32, i32)) -> (i32, i32) {
        let range = |at: usize, size: usize, largest: i32| {
            let lowest = -(at as i32) - OUTSIDE;
            let highest = (size - at) as i32 - 16 + OUTSIDE;
            (lowest.max(1 - largest), highest.min(largest - 1))
        };
        let horizontal = range(self.x, self.reference.width(0), HORIZONTAL_RANGE);
        let vertical = range(self.y, self.reference.lines(0), self.vertical_range.into());
        (
            x.clamp(horizontal.0, horizontal.1),
            y.clamp(vertical.0, vertical.1),
        )
    }

    /// The cost of coding a vector.
    fn vector_cost(&self, (x, y): (i32, i32)) -> u32 {
        let predicted = self.motion.predicted;
        let bits =
            signed_bits(x - i32::from(predicted.x)) + signed_bits(y - i32::from(predicted.y));
        self.lambda.cost(bits)
    }

    fn try_whole(&self, position: (i32, i32), best: &mut ((i32, i32), u32)) {
        let (x, y) = position;
        let place = (self.x as i32 + x, self.y as i32 + y);
        let quarters = (x * 4, y * 4);
        let inside = |at: i32, size: usize| at >= 0 && at as usize + 16 <= size;
        let difference = if inside(place.0, self.reference.width(0))
            && inside(place.1, self.reference.lines(0))
        {
            let samples = self.reference.samples::<u8>(0, place.1 as usize);
            let block = Block {
                samples: &samples[place.0 as usize..],
                stride: self.reference.stride(0),
            };
            sad(self.source, block)
        } else {
            sad(self.source, self.predict(quarters, &mut [0; 256]))
        };
        let cost = difference + self.vector_cost(quarters);
        if cost < best.1 {
            *best = (position, cost);
        }
    }

    /// The cost of a position in quarters of a sample.
    fn exact_cost(&self, position: (i32, i32)) -> u32 {
        let mut buffer = [0; 256];
        let prediction = self.predict(position, &mut buffer);
        satd(self.source, prediction, (16, 16)) + self.vector_cost(position)
    }

    fn predict<'b>(&self, position: (i32, i32), buffer: &'b mut [u8; 256]) -> Block<'b> {
        let area = Area {
            x: self.x,
            y: self.y,
            width: 16,
            height: 16,
        };
        predict_luma::<u8, 16>(self.reference, 8, area, vector(position), buffer, 16);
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
