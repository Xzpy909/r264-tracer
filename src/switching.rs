//! SP slices and SI macroblocks, which make it possible to switch from one stream to
//! another of the same video (clause 8.6): the prediction goes through the transform
//! and a second quantizer, so that different predictions can lead to the same picture.

use crate::sample::Sample;
use crate::scaling::Scale4x4;
use crate::transform::{add_residual_4x4, limit, scale_level};

/// What SP and SI slices have besides the usual.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Switching {
    /// `QSY`
    pub qs: i8,
    /// Whether the levels are added after the quantizer: in SI macroblocks and where
    /// `sp_for_switch_flag` is set.
    pub is_switch: bool,
}

/// The quantizers of a plane and what goes with them.
pub(crate) struct Quantizers<'a> {
    /// `QPY` or `QPC`
    pub qp: u8,
    /// `QSY` or `QSC`
    pub qs: u8,
    pub is_switch: bool,
    pub scale: &'a Scale4x4,
}

/// `LevelScale2` (8-419) at places in even rows and columns, in odd ones, and others.
const LEVEL_SCALE_2: [[i32; 3]; 6] = [
    [13107, 5243, 8066],
    [11916, 4660, 7490],
    [10082, 4194, 6554],
    [9362, 3647, 5825],
    [8192, 3355, 5243],
    [7282, 2893, 4559],
];

/// Which of the three kinds of places one of a 4x4 block is, given its raster position.
fn place(at: usize) -> usize {
    match (at / 4 % 2, at % 2) {
        (0, 0) => 0,
        (1, 1) => 1,
        _ => 2,
    }
}

impl Quantizers<'_> {
    /// Adds a level to a coefficient of the prediction and returns the level that both
    /// make up. DC coefficients of chroma have an `extra` bit.
    fn combine(&self, predicted: i32, level: i32, at: usize, extra: u8) -> i32 {
        // A as in (8-417).
        const FACTORS: [i64; 3] = [16, 25, 20];
        let kind = place(at);
        let quantize = |value: i64| {
            let shift = 15 + self.qs / 6 + extra;
            let factor = i64::from(LEVEL_SCALE_2[usize::from(self.qs % 6)][kind]);
            let size = (value.abs() * factor + (1 << (shift - 1))) >> shift;
            size * value.signum()
        };
        let (predicted, level) = (i64::from(predicted), i64::from(level));
        limit(if self.is_switch {
            quantize(predicted) + level
        } else {
            let scale = i64::from(self.scale[usize::from(self.qp % 6)][at]);
            let added = (level * scale * FACTORS[kind]) << (self.qp / 6) >> (10 - extra);
            quantize(predicted + added)
        } as i32)
    }
}

/// The transform that belongs to the inverse one (8-415).
fn forward_transform(block: &mut [i32; 16]) {
    let mut lines = |step: usize, distance: usize| {
        for line in 0..4 {
            let at = |i: usize| line * distance + i * step;
            let [a, b, c, d] = [0, 1, 2, 3].map(|i| block[at(i)]);
            let (outer, inner) = (a + d, b + c);
            let (wide, narrow) = (a - d, b - c);
            block[at(0)] = outer + inner;
            block[at(1)] = 2 * wide + narrow;
            block[at(2)] = outer - inner;
            block[at(3)] = wide - 2 * narrow;
        }
    };
    lines(1, 4);
    lines(4, 1);
}

/// Takes the prediction out of the plane and returns its coefficients.
fn take_prediction<S: Sample>(plane: &mut [S], at: usize, stride: usize) -> [i32; 16] {
    let mut block = [0; 16];
    for (y, row) in block.chunks_exact_mut(4).enumerate() {
        let samples = &mut plane[at + y * stride..][..4];
        for (value, sample) in row.iter_mut().zip(samples) {
            *value = (*sample).into();
            *sample = S::default();
        }
    }
    forward_transform(&mut block);
    block
}

/// Completes a 4x4 luma block, whose prediction is in the plane (clause 8.6.1.1 and
/// 8.6.2.1). `levels` are in raster order.
pub(crate) fn add_luma<S: Sample>(
    plane: &mut [S],
    at: usize,
    stride: usize,
    levels: &[i32; 16],
    quantizers: &Quantizers,
) {
    let mut block = take_prediction(plane, at, stride);
    let scale = &quantizers.scale[usize::from(quantizers.qs % 6)];
    for (i, value) in block.iter_mut().enumerate() {
        let level = quantizers.combine(*value, levels[i], i, 0);
        *value = scale_level(level, scale[i], quantizers.qs / 6, 4);
    }
    add_residual_4x4(&mut block, plane, at, stride, 8);
}

/// Completes a chroma component of a macroblock in 4:2:0 (clause 8.6.1.2 and 8.6.2.2).
/// The levels of each block are in raster order, without those of the DC coefficients,
/// which are in `dc`.
pub(crate) fn add_chroma<S: Sample>(
    plane: &mut [S],
    at: usize,
    stride: usize,
    dc: &[i32; 4],
    levels: &[[i32; 16]; 4],
    quantizers: &Quantizers,
) {
    let places = [0, 4, 4 * stride, 4 * stride + 4].map(|offset| at + offset);
    let mut blocks = places.map(|at| take_prediction(plane, at, stride));
    let hadamard =
        |[a, b, c, d]: [i32; 4]| [a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d];
    let mut predicted = hadamard([0, 1, 2, 3].map(|i| blocks[i][0]));
    for (value, &level) in predicted.iter_mut().zip(dc) {
        *value = quantizers.combine(*value, level, 0, 1);
    }
    let scale = &quantizers.scale[usize::from(quantizers.qs % 6)];
    let dc = hadamard(predicted).map(|f| {
        let value = i64::from(f) * i64::from(scale[0]);
        limit((value << (quantizers.qs / 6) >> 5) as i32)
    });
    for (((block, levels), dc), at) in blocks.iter_mut().zip(levels).zip(dc).zip(places) {
        for (i, value) in block.iter_mut().enumerate().skip(1) {
            let level = quantizers.combine(*value, levels[i], i, 0);
            *value = scale_level(level, scale[i], quantizers.qs / 6, 4);
        }
        block[0] = dc;
        add_residual_4x4(block, plane, at, stride, 8);
    }
}
