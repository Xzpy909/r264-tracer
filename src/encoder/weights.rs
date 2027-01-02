//! Weights for the prediction of P-frames from darker or brighter pictures, as in
//! fades (clause 8.4.2.3).

use std::sync::Arc;

use super::cost::{Block, sad};
use super::interpolated::Interpolated;
use crate::inter::Weights;
use crate::slice::PredWeightTable;

/// The most that `luma_log2_weight_denom` and its counterpart for chroma get here.
/// Weights stay below 128 that way unless they more than double the contrast.
const LARGEST_DENOMINATOR: u8 = 6;

/// How bright the planes of a picture are on average, and how far their samples are
/// from that (the standard deviation).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Brightness([(f64, f64); 3]);

impl Brightness {
    pub fn of(planes: &[Vec<u8>; 3]) -> Brightness {
        Brightness([0, 1, 2].map(|plane| {
            let (mut sum, mut squares) = (0, 0);
            // Sums of a few thousand samples fit into 32 bits.
            for samples in planes[plane].chunks(4096) {
                let sums = samples.iter().fold((0, 0), |(sum, squares), &sample| {
                    let sample = u32::from(sample);
                    (sum + sample, squares + sample * sample)
                });
                sum += u64::from(sums.0);
                squares += u64::from(sums.1);
            }
            let count = planes[plane].len() as f64;
            let mean = sum as f64 / count;
            let variance = squares as f64 / count - mean * mean;
            (mean, variance.max(0.0).sqrt())
        }))
    }

    /// How much more contrast a plane has than in another picture.
    fn contrast(&self, other: &Brightness, plane: usize) -> f64 {
        match (self.0[plane].1, other.0[plane].1) {
            (ours, theirs) if theirs >= 0.5 => ours / theirs,
            _ => 1.0,
        }
    }

    /// The weight and offset that make a plane of another picture as bright as this
    /// one.
    fn weight(&self, other: &Brightness, plane: usize, denominator: u8) -> (i16, i8) {
        let one = f64::from(1 << denominator);
        let weight = (self.contrast(other, plane) * one).round().min(127.0);
        let offset = self.0[plane].0 - other.0[plane].0 * weight / one;
        (weight as i16, offset.round().clamp(-128.0, 127.0) as i8)
    }
}

/// An image in whole macroblocks.
pub(super) type Graded = (Arc<[Vec<u8>; 3]>, Brightness);

/// Finds the weights for predicting a picture from others. This compares the images that they
/// are made from, whose luma has rows of `width` samples. Most pictures get none.
pub(super) fn choose_weights(
    (source, brightness): &Graded,
    references: &[Graded],
    width: usize,
) -> PredWeightTable {
    let denominators = [0..1, 1..3].map(|planes| {
        let contrasts = planes.flat_map(|plane| {
            (references.iter()).map(move |(_, other)| brightness.contrast(other, plane))
        });
        let most = contrasts.fold(1.0, f64::max);
        let fits = |denominator: &u8| most * f64::from(1 << denominator) < 127.5;
        (0..=LARGEST_DENOMINATOR).rev().find(fits).unwrap_or(0)
    });
    let weights = references.iter().map(|(image, other)| {
        let mut weights = [0, 1, 2]
            .map(|plane| brightness.weight(other, plane, denominators[usize::from(plane > 0)]));
        let (luma, chroma) = weights.split_at_mut(1);
        for ((first, weights), denominator) in
            [(0, luma), (1, chroma)].into_iter().zip(denominators)
        {
            let none = (1 << denominator, 0);
            if weights.iter().all(|weight| *weight == none) {
                continue;
            }
            let (mut with, mut without) = (0, 0);
            for (i, &mut weight) in weights.iter_mut().enumerate() {
                let plane = first + i;
                let stride = if plane == 0 { width } else { width / 2 };
                let rows = || {
                    let source = source[plane].chunks_exact(stride);
                    source.zip(image[plane].chunks_exact(stride))
                };
                without += difference(rows(), none, denominator);
                with += difference(rows(), weight, denominator);
            }
            if !helps(with, without) {
                weights.fill(none);
            }
        }
        weights
    });
    PredWeightTable {
        weights: [weights.collect(), Vec::new()],
        luma_log2_weight_denom: denominators[0],
        chroma_log2_weight_denom: denominators[1],
    }
}

/// The same for luma alone, and for a single picture.
pub(super) fn fade(
    (luma, brightness): (&Interpolated, &Brightness),
    (other, other_brightness): (&Interpolated, &Brightness),
) -> Option<Weights> {
    let contrast = brightness.contrast(other_brightness, 0);
    let fits = |denominator: &u8| contrast * f64::from(1 << denominator) < 127.5;
    let denominator = (0..=LARGEST_DENOMINATOR).rev().find(fits).unwrap_or(0);
    let weight = brightness.weight(other_brightness, 0, denominator);
    let none = (1 << denominator, 0);
    let difference = |weight| difference(luma.rows().zip(other.rows()), weight, denominator);
    let is_better = weight != none && helps(difference(weight), difference(none));
    is_better.then(|| Weights {
        log2_denominators: [denominator, 0],
        factors: [[weight, (1, 0), (1, 0)], Default::default()],
    })
}

/// Whether weights help enough. A small gain can come from motion, which weights do not
/// help with.
fn helps(with: u64, without: u64) -> bool {
    with < without / 32 * 31
}

/// How far the first of two planes is from the other one with weights, in every fourth
/// row.
fn difference<'a>(
    rows: impl Iterator<Item = (&'a [u8], &'a [u8])>,
    (weight, offset): (i16, i8),
    denominator: u8,
) -> u64 {
    let rounding = (1 << denominator) >> 1;
    let table: [u8; 256] = std::array::from_fn(|sample| {
        let weighted = (sample as i32 * i32::from(weight) + rounding) >> denominator;
        (weighted + i32::from(offset)).clamp(0, 255) as u8
    });
    let mut sum = 0;
    for (row, other) in rows.step_by(4) {
        for (row, other) in row.chunks_exact(8).zip(other.chunks_exact(8)) {
            let other: [u8; 8] = std::array::from_fn(|x| table[usize::from(other[x])]);
            let [row, other] = [row, &other].map(|samples| Block { samples, stride: 8 });
            sum += u64::from(sad(row, other, (8, 1)));
        }
    }
    sum
}
