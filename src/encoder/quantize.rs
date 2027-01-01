//! Forward transforms and quantization. The standard only defines the way back
//! (clause 8.5), and this is its reverse.

use crate::scaling::{LevelScale, Scale4x4, Scale8x8};
use crate::transform::{ZIGZAG_4X4, ZIGZAG_8X8, hadamard};

/// Turns transform coefficients into levels for one quantizer.
pub(super) struct Quantizer {
    /// What to multiply coefficients with, in raster order, in units of
    /// 2^-`shift`.
    factors: [i32; 16],
    /// The same for 8x8 blocks, in units of half that.
    factors_8x8: [i32; 64],
    shift: u32,
    /// What is added before rounding down. One half would give the nearest level,
    /// but lower ones are cheaper.
    rounding: i32,
}

/// Those for each `QP`, for inter and intra macroblocks.
pub(super) fn all_quantizers(scale: &LevelScale) -> Vec<[Quantizer; 2]> {
    (0..52)
        .map(|qp| [false, true].map(|is_intra| Quantizer::new(scale, qp, is_intra)))
        .collect()
}

impl Quantizer {
    /// `scale` has the factors of the decoder without scaling lists.
    fn new(scale: &LevelScale, qp: u8, is_intra: bool) -> Quantizer {
        let remainder = usize::from(qp % 6);
        let scale_4x4: &Scale4x4 = &scale.scale_4x4[0];
        let scale_8x8: &Scale8x8 = &scale.scale_8x8[0];
        // The two transforms together multiply each coefficient by 16, 20 or 25,
        // and the decoder divides by 64.
        let factors = std::array::from_fn(|at| {
            let gain = [4, 5][at / 4 % 2] * [4, 5][at % 2];
            let divisor = gain * scale_4x4[remainder][at] / 16;
            ((64 << 15) + divisor / 2) / divisor
        });
        // Here the gain is the product of two of these, in units of 1/32. Another
        // division by 4 is in the factors of the decoder.
        const GAINS: [i64; 8] = [256, 289, 160, 289, 256, 289, 160, 289];
        let factors_8x8 = std::array::from_fn(|at| {
            let gain = GAINS[at / 8] * GAINS[at % 8];
            let divisor = gain * i64::from(scale_8x8[remainder][at] / 16);
            (((256 << 16 << 10) + divisor / 2) / divisor) as i32
        });
        let shift = 15 + u32::from(qp / 6);
        Quantizer {
            factors,
            factors_8x8,
            shift,
            rounding: (1 << shift) / if is_intra { 3 } else { 6 },
        }
    }

    /// Quantizes a block of coefficients in raster order. The levels are in
    /// scanning order, without the first if there is only room for 15. Returns how
    /// many are not zero.
    pub fn block(&self, coefficients: &[i32; 16], levels: &mut [i32]) -> u8 {
        let mut count = 0;
        let first = 16 - levels.len();
        for (level, &at) in levels.iter_mut().zip(&ZIGZAG_4X4[first..]) {
            let size = coefficients[at].abs() * self.factors[at] + self.rounding;
            *level = (size >> self.shift) * coefficients[at].signum();
            count += u8::from(*level != 0);
        }
        count
    }

    /// The same for an 8x8 block.
    pub fn block_8x8(&self, coefficients: &[i32; 64], levels: &mut [i32]) -> u8 {
        let mut count = 0;
        for (level, &at) in levels.iter_mut().zip(&ZIGZAG_8X8) {
            let size = coefficients[at].abs() * self.factors_8x8[at] + 2 * self.rounding;
            *level = (size >> (self.shift + 1)) * coefficients[at].signum();
            count += u8::from(*level != 0);
        }
        count
    }

    /// The same for a DC coefficient after the second transform.
    fn dc(&self, coefficient: i32) -> i32 {
        let size = coefficient.abs() * self.factors[0] + 2 * self.rounding;
        (size >> (self.shift + 1)) * coefficient.signum()
    }

    /// Transforms and quantizes the DC coefficients of the luma blocks of an
    /// Intra_16x16 macroblock, which are in raster order.
    pub fn luma_dc(&self, mut dc: [i32; 16]) -> [i32; 16] {
        (0..4).for_each(|row| hadamard(&mut dc, row * 4, 1));
        (0..4).for_each(|column| hadamard(&mut dc, column, 4));
        ZIGZAG_4X4.map(|at| self.dc((dc[at] + 1) >> 1))
    }

    /// The same for the four blocks of a chroma component.
    pub fn chroma_dc(&self, [a, b, c, d]: [i32; 4]) -> [i32; 4] {
        [a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d].map(|value| self.dc(value))
    }
}

/// Puts the difference between two blocks of `width` by `width` samples into
/// `block`.
fn difference(
    source: &[u8],
    prediction: &[u8],
    at: usize,
    stride: usize,
    width: usize,
    block: &mut [i32],
) {
    for (y, row) in block.chunks_exact_mut(width).enumerate() {
        let start = at + y * stride;
        let samples = (source[start..start + width].iter()).zip(&prediction[start..]);
        for (difference, (&a, &b)) in row.iter_mut().zip(samples) {
            *difference = i32::from(a) - i32::from(b);
        }
    }
}

/// The forward 8x8 transform of the difference between two blocks.
pub(super) fn transform_8x8(
    source: &[u8],
    prediction: &[u8],
    at: usize,
    stride: usize,
) -> [i32; 64] {
    let mut block = [0; 64];
    difference(source, prediction, at, stride, 8, &mut block);
    let mut transform = |at: usize, step: usize| {
        let d: [i32; 8] = std::array::from_fn(|i| block[at + i * step]);
        let sums = [d[0] + d[7], d[1] + d[6], d[2] + d[5], d[3] + d[4]];
        let even = [
            sums[0] + sums[3],
            sums[1] + sums[2],
            sums[0] - sums[3],
            sums[1] - sums[2],
        ];
        let [p, q, r, s] = [d[0] - d[7], d[1] - d[6], d[2] - d[5], d[3] - d[4]];
        let odd = [
            q + r + p + (p >> 1),
            p - s - r - (r >> 1),
            p + s - q - (q >> 1),
            q - r + s + (s >> 1),
        ];
        let out = [
            even[0] + even[1],
            odd[0] + (odd[3] >> 2),
            even[2] + (even[3] >> 1),
            odd[1] + (odd[2] >> 2),
            even[0] - even[1],
            odd[2] - (odd[1] >> 2),
            (even[2] >> 1) - even[3],
            (odd[0] >> 2) - odd[3],
        ];
        for (i, value) in out.into_iter().enumerate() {
            block[at + i * step] = value;
        }
    };
    (0..8).for_each(|row| transform(row * 8, 1));
    (0..8).for_each(|column| transform(column, 8));
    block
}

/// The forward 4x4 transform of the difference between two blocks.
pub(super) fn transform_4x4(
    source: &[u8],
    prediction: &[u8],
    at: usize,
    stride: usize,
) -> [i32; 16] {
    let mut block = [0; 16];
    difference(source, prediction, at, stride, 4, &mut block);
    let mut transform = |at: usize, step: usize| {
        let [a, b, c, d] = [0, 1, 2, 3].map(|i| block[at + i * step]);
        let (sum, sum_inner) = (a + d, b + c);
        let (difference, difference_inner) = (a - d, b - c);
        block[at] = sum + sum_inner;
        block[at + step] = 2 * difference + difference_inner;
        block[at + 2 * step] = sum - sum_inner;
        block[at + 3 * step] = difference - 2 * difference_inner;
    };
    (0..4).for_each(|row| transform(row * 4, 1));
    (0..4).for_each(|column| transform(column, 4));
    block
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transform::{Scan, add_residual_4x4, add_residual_8x8, scale_4x4, scale_8x8};

    /// Blocks come back with an error that fits the quantizer.
    #[test]
    fn blocks_come_back() {
        let scale = &LevelScale::new(None, None, false);
        let scan = Scan::new(false);
        let source: [u8; 64] = std::array::from_fn(|i| match i % 7 {
            0 => 255,
            1 => 0,
            n => (i * 37 + n * 50) as u8,
        });
        for qp in 0..=51 {
            let quantizer = Quantizer::new(scale, qp, true);
            let step = 0.625 * 2f64.powf(f64::from(qp) / 6.0);
            let check = |plane: &[u8]| {
                for (a, b) in source.iter().zip(plane) {
                    assert!(f64::from(a.abs_diff(*b)) <= 1.0 + 2.0 * step, "QP {qp}");
                }
            };
            let mut plane = [100; 16];
            let mut levels = [0; 16];
            quantizer.block(&transform_4x4(&source, &plane, 0, 4), &mut levels);
            let mut block = [0; 16];
            scale_4x4(&levels, 0, scan, &scale.scale_4x4[0], qp, &mut block);
            add_residual_4x4(&mut block, &mut plane, 0, 4, 8);
            check(&plane);

            let mut plane = [100; 64];
            let mut levels = [0; 64];
            quantizer.block_8x8(&transform_8x8(&source, &plane, 0, 8), &mut levels);
            let mut block = [0; 64];
            scale_8x8(&levels, scan, &scale.scale_8x8[0], qp, &mut block);
            add_residual_8x8(&mut block, &mut plane, 0, 8, 8);
            check(&plane);
        }
    }
}
