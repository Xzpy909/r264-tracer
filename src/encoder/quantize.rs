//! Quantization. The standard only defines the way back (clause 8.5), and this is its
//! reverse.

use super::transform::{Values, place_4x4, place_8x8};
use crate::scaling::{LevelScale, Scale4x4, Scale8x8};
use crate::transform::{ZIGZAG_4X4, ZIGZAG_8X8, hadamard};

/// Transform coefficient levels of a macroblock in scanning order.
pub(super) struct Levels {
    /// Luma DC of Intra_16x16 macroblocks.
    pub luma_dc: [i16; 16],
    /// For each 8x8 block either 64 levels, or 16 for each of its 4x4 blocks. Of these, the
    /// first is always zero in Intra_16x16 macroblocks.
    pub luma: [[i16; 64]; 4],
    pub chroma_dc: [[i16; 4]; 2],
    /// Cb and Cr. The first level of each block is always zero.
    pub chroma_ac: [[i16; 64]; 2],
}

impl Levels {
    pub fn new() -> Levels {
        Levels {
            luma_dc: [0; 16],
            luma: [[0; 64]; 4],
            chroma_dc: [[0; 4]; 2],
            chroma_ac: [[0; 64]; 2],
        }
    }
}

/// Turns transform coefficients into levels for one quantizer, and back.
pub(super) struct Quantizer {
    /// What to multiply coefficients with, in raster order, in units of
    /// 2^-`shift`.
    factors: [i32; 16],
    shift: u32,
    /// What is added before rounding down. One half would give the nearest level,
    /// but lower ones are cheaper.
    rounding: i32,
    /// What the decoder multiplies levels with.
    scale: [i32; 16],
    /// For four 4x4 blocks and for an 8x8 block.
    wide: [Wide; 2],
}

/// The same for 64 coefficients at once, in the order of [`place_4x4`] or [`place_8x8`].
struct Wide {
    factors: Values,
    shift: u32,
    rounding: i32,
    /// The largest coefficients that are left out.
    limits: Values,
    /// What to multiply levels with.
    scale: Values,
    /// How far to shift the result to the right.
    scale_shift: u32,
}

impl Wide {
    fn new(factors: Values, shift: u32, rounding: i32, scale: Values, scale_shift: u32) -> Wide {
        Wide {
            factors,
            shift,
            rounding,
            limits: factors.map(|factor| {
                let limit = ((1 << shift) - rounding - 1) / i32::from(factor);
                limit.min(i16::MAX.into()) as i16
            }),
            scale,
            scale_shift,
        }
    }

    /// Whether all levels are zero.
    #[inline(never)]
    fn is_nothing_left(&self, coefficients: &Values) -> bool {
        let mut is_above = false;
        for i in 0..64 {
            is_above |= coefficients[i].abs() > self.limits[i];
        }
        !is_above
    }

    #[inline(never)]
    fn quantize(&self, values: &mut Values) {
        let (shift, rounding) = (self.shift, self.rounding);
        for (value, factor) in values.iter_mut().zip(&self.factors) {
            let sign = *value >> 15;
            let size = i32::from((*value ^ sign) - sign) * i32::from(*factor) + rounding;
            let size = (size >> shift) as i16;
            *value = (size ^ sign) - sign;
        }
    }

    /// Turns levels into coefficients, as the decoder does it.
    #[inline(never)]
    fn scale(&self, values: &mut Values) {
        if self.scale_shift == 0 {
            for (value, scale) in values.iter_mut().zip(&self.scale) {
                *value = value.wrapping_mul(*scale);
            }
            return;
        }
        let shift = self.scale_shift;
        let rounding = (1 << shift) >> 1;
        for (value, scale) in values.iter_mut().zip(&self.scale) {
            *value = ((i32::from(*value) * i32::from(*scale) + rounding) >> shift) as i16;
        }
    }
}

/// Where the levels of four 4x4 blocks are, each time in scanning order.
const SCAN_4X4: [u8; 64] = {
    let mut places = [0; 64];
    let mut i = 0;
    while i < 64 {
        places[i] = place_4x4(i / 16, ZIGZAG_4X4[i % 16]) as u8;
        i += 1;
    }
    places
};

/// The same for an 8x8 block.
const SCAN_8X8: [u8; 64] = {
    let mut places = [0; 64];
    let mut i = 0;
    while i < 64 {
        places[i] = place_8x8(ZIGZAG_8X8[i]) as u8;
        i += 1;
    }
    places
};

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
        let (scale_4x4, scale_8x8) = (&scale_4x4[remainder], &scale_8x8[remainder]);
        // The two transforms together multiply each coefficient by 16, 20 or 25,
        // and the decoder divides by 64.
        let factors = std::array::from_fn(|at| {
            let gain = [4, 5][at / 4 % 2] * [4, 5][at % 2];
            let divisor = gain * scale_4x4[at] / 16;
            ((64 << 15) + divisor / 2) / divisor
        });
        // Here the gain is the product of two of these, in units of 1/32. Another
        // division by 4 is in the factors of the decoder.
        const GAINS: [i64; 8] = [256, 289, 160, 289, 256, 289, 160, 289];
        let factor_8x8 = |at: usize| {
            let gain = GAINS[at / 8] * GAINS[at % 8];
            let divisor = gain * i64::from(scale_8x8[at] / 16);
            (((256 << 16 << 10) + divisor / 2) / divisor) as i16
        };
        let octave = u32::from(qp / 6);
        let shift = 15 + octave;
        let rounding = (if is_intra { 12 } else { 9 } << shift) / 32;

        let (mut small, mut small_scale) = ([0; 64], [0; 64]);
        let (mut large, mut large_scale) = ([0; 64], [0; 64]);
        for i in 0..64 {
            let place = place_4x4(i / 16, i % 16);
            small[place] = factors[i % 16] as i16;
            // The factors of the decoder are in units of 1/16 here, and of 1/64 there.
            small_scale[place] = ((scale_4x4[i % 16] / 16) << octave) as i16;
            large[place_8x8(i)] = factor_8x8(i);
            large_scale[place_8x8(i)] = ((scale_8x8[i] / 16) << octave.saturating_sub(2)) as i16;
        }
        let large_shift = 2u32.saturating_sub(octave);
        Quantizer {
            factors,
            shift,
            rounding,
            scale: scale_4x4.map(|scale| (scale / 16) << octave),
            wide: [
                Wide::new(small, shift, rounding, small_scale, 0),
                Wide::new(large, shift + 1, 2 * rounding, large_scale, large_shift),
            ],
        }
    }

    /// Whether all levels of an 8x8 block or of four 4x4 blocks are zero.
    pub fn leaves_nothing(&self, coefficients: &Values, is_8x8: bool) -> bool {
        self.wide[usize::from(is_8x8)].is_nothing_left(coefficients)
    }

    /// Quantizes them. Turns the coefficients into those that the decoder gets, and returns
    /// how many levels are not zero in each 4x4 block. Each part of an 8x8 block has the
    /// number of the whole.
    pub fn quantize(
        &self,
        coefficients: &mut Values,
        is_8x8: bool,
        levels: &mut [i16; 64],
    ) -> [u8; 4] {
        let wide = &self.wide[usize::from(is_8x8)];
        wide.quantize(coefficients);
        let scan = if is_8x8 { &SCAN_8X8 } else { &SCAN_4X4 };
        for (level, &place) in levels.iter_mut().zip(scan) {
            *level = coefficients[usize::from(place)];
        }
        wide.scale(coefficients);
        let count = |levels: &[i16]| levels.iter().map(|&level| u8::from(level != 0)).sum();
        match is_8x8 {
            true => [count(levels); 4],
            false => [0, 16, 32, 48].map(|first| count(&levels[first..][..16])),
        }
    }

    /// The same for a single 4x4 block in raster order.
    pub fn quantize_4x4(&self, coefficients: &mut [i32; 16], levels: &mut [i16]) -> u8 {
        let mut count = 0;
        for (level, at) in levels.iter_mut().zip(ZIGZAG_4X4) {
            let value = &mut coefficients[at];
            let size = value.abs() * self.factors[at] + self.rounding;
            let found = (size >> self.shift) * value.signum();
            *level = found as i16;
            *value = found * self.scale[at];
            count += u8::from(found != 0);
        }
        count
    }

    /// The same for a DC coefficient after the second transform.
    fn dc(&self, coefficient: i32) -> i16 {
        let size = coefficient.abs() * self.factors[0] + 2 * self.rounding;
        ((size >> (self.shift + 1)) * coefficient.signum()) as i16
    }

    /// Transforms and quantizes the DC coefficients of the luma blocks of an
    /// Intra_16x16 macroblock, which are in raster order.
    pub fn luma_dc(&self, mut dc: [i32; 16]) -> [i16; 16] {
        (0..4).for_each(|row| hadamard(&mut dc, row * 4, 1));
        (0..4).for_each(|column| hadamard(&mut dc, column, 4));
        ZIGZAG_4X4.map(|at| self.dc((dc[at] + 1) >> 1))
    }

    /// The same for the four blocks of a chroma component.
    pub fn chroma_dc(&self, [a, b, c, d]: [i32; 4]) -> [i16; 4] {
        [a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d].map(|value| self.dc(value))
    }
}

#[cfg(test)]
mod tests {
    use super::super::cost::Block;
    use super::super::transform::{forward, restore};
    use super::*;
    use crate::transform::{Scan, add_residual_4x4, add_residual_8x8, scale_4x4, scale_8x8};

    /// Blocks come back with an error that fits the quantizer, and as decoders have them.
    #[test]
    fn blocks_come_back() {
        let scale = &LevelScale::new(None, None, false);
        let scan = Scan::new(false);
        let noise = |i: usize| match i % 7 {
            0 => 255,
            1 => 0,
            n => (i * 37 + n * 50) as u8,
        };
        // The second one needs more than 16 bits on the way back.
        let sources: [[u8; 64]; 3] = [
            std::array::from_fn(noise),
            std::array::from_fn(|i| if i * 5 % 11 < 5 { 255 } else { 0 }),
            std::array::from_fn(|i| 100 + (i % 8) as u8),
        ];
        fn block(samples: &[u8]) -> Block<'_> {
            Block { samples, stride: 8 }
        }
        for (source, qp) in sources.iter().flat_map(|s| (0..=51).map(move |qp| (s, qp))) {
            for (is_8x8, prediction) in [(false, 100), (true, 100), (false, 0), (true, 0)] {
                let quantizer = Quantizer::new(scale, qp, true);
                let mut plane = [prediction; 64];
                let mut coefficients = [0; 64];
                let mut levels = [0; 64];
                forward(block(source), block(&plane), is_8x8, &mut coefficients);
                let is_empty = quantizer.leaves_nothing(&coefficients, is_8x8);
                let counts = quantizer.quantize(&mut coefficients, is_8x8, &mut levels);
                assert_eq!(is_empty, counts == [0; 4]);
                assert_eq!(is_empty, levels == [0; 64]);
                restore(&coefficients, is_8x8, &mut plane, 8);

                let step = 0.625 * 2f64.powf(f64::from(qp) / 6.0);
                for (a, b) in source.iter().zip(plane) {
                    assert!(f64::from(a.abs_diff(b)) <= 1.0 + 2.0 * step, "QP {qp}");
                }
                let mut decoded = [prediction; 64];
                let levels = levels.map(i32::from);
                if is_8x8 {
                    let mut values = [0; 64];
                    scale_8x8(&levels, scan, &scale.scale_8x8[0], qp, &mut values);
                    add_residual_8x8(&mut values, &mut decoded, 0, 8, 8);
                } else {
                    for (i, levels) in levels.chunks_exact(16).enumerate() {
                        let mut values = [0; 16];
                        scale_4x4(levels, 0, scan, &scale.scale_4x4[0], qp, &mut values);
                        let at = i / 2 * 32 + i % 2 * 4;
                        add_residual_4x4(&mut values, &mut decoded, at, 8, 8);
                    }
                }
                assert_eq!(plane, decoded);
            }
        }
    }
}
