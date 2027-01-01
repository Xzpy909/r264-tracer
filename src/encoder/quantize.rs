//! Forward transforms and quantization. The standard only defines the way back
//! (clause 8.5), and this is its reverse.

use crate::scaling::Scale4x4;
use crate::transform::{ZIGZAG_4X4, hadamard};

/// Turns transform coefficients into levels for one quantizer.
pub(super) struct Quantizer {
    /// What to multiply coefficients with, in raster order, in units of
    /// 2^-`shift`.
    factors: [i32; 16],
    shift: u32,
    /// What is added before rounding down. One half would give the nearest level,
    /// but lower ones are cheaper.
    rounding: i32,
}

impl Quantizer {
    /// `scale` are the factors of the decoder without scaling lists.
    pub fn new(scale: &Scale4x4, qp: u8, is_intra: bool) -> Quantizer {
        // The two transforms together multiply each coefficient by 16, 20 or 25,
        // and the decoder divides by 64.
        let factors = std::array::from_fn(|at| {
            let gain = [4, 5][at / 4 % 2] * [4, 5][at % 2];
            let scale = scale[usize::from(qp % 6)][at] / 16;
            let divisor = gain * scale;
            ((64 << 15) + divisor / 2) / divisor
        });
        let shift = 15 + u32::from(qp / 6);
        Quantizer {
            factors,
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

/// The forward 4x4 transform of the difference between two blocks.
pub(super) fn transform_4x4(
    source: &[u8],
    prediction: &[u8],
    at: usize,
    stride: usize,
) -> [i32; 16] {
    let mut block = [0; 16];
    for (y, row) in block.chunks_exact_mut(4).enumerate() {
        let start = at + y * stride;
        let samples = source[start..start + 4].iter().zip(&prediction[start..]);
        for (difference, (&a, &b)) in row.iter_mut().zip(samples) {
            *difference = i32::from(a) - i32::from(b);
        }
    }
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
    use crate::scaling::LevelScale;
    use crate::transform::{Scan, add_residual_4x4, scale_4x4};

    /// A block comes back with an error that fits the quantizer.
    #[test]
    fn blocks_come_back() {
        let scale = &LevelScale::new(None, None, false).scale_4x4[0];
        let source: [u8; 16] = [
            255, 0, 30, 90, 14, 200, 255, 255, 0, 0, 0, 77, 128, 3, 90, 254,
        ];
        for qp in 0..=51 {
            let mut plane = [100; 16];
            let coefficients = transform_4x4(&source, &plane, 0, 4);
            let mut levels = [0; 16];
            Quantizer::new(scale, qp, true).block(&coefficients, &mut levels);
            let mut block = [0; 16];
            scale_4x4(&levels, 0, Scan::new(false), scale, qp, &mut block);
            add_residual_4x4(&mut block, &mut plane, 0, 4, 8);
            let step = 0.625 * 2f64.powf(f64::from(qp) / 6.0);
            for (a, b) in source.iter().zip(plane) {
                assert!(f64::from(a.abs_diff(b)) <= 1.0 + 2.0 * step, "QP {qp}");
            }
        }
    }
}
