//! Quantization. The standard only defines the way back (clause 8.5), and this is its
//! reverse.

use super::detail::{weight_4x4, weight_8x8};
use super::transform::{Values, place_4x4, place_8x8};
use crate::scaling::{LevelScale, Scale4x4, Scale8x8};
use crate::transform::{ZIGZAG_4X4, ZIGZAG_8X8, hadamard};

/// Transform coefficient levels of a macroblock in scanning order.
#[derive(Clone)]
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
    qp: u8,
    /// What to multiply coefficients with, in raster order, in units of
    /// 2^-`shift`.
    factors: [i32; 16],
    shift: u32,
    /// What is added before rounding down. One half would give the nearest level,
    /// but lower ones are cheaper.
    rounding: i32,
    /// What the decoder multiplies levels with, in units of 2^-`scale_shift`.
    scale: [i32; 16],
    scale_shift: u32,
    /// For four 4x4 blocks and for an 8x8 block.
    wide: [Wide; 2],
    /// What the square of an error of one level at each place of these adds to the sum of the
    /// squares of all errors in samples, where those in fine detail can count less. They are
    /// in scanning order.
    energies: [[f32; 64]; 2],
}

/// The same for 64 coefficients at once, in the order of [`place_4x4`] or [`place_8x8`].
struct Wide {
    factors: Values,
    shift: u32,
    rounding: i32,
    /// The largest coefficients that are left out.
    limits: Values,
    /// The largest ones that are closer to 0 than to a level.
    halves: Values,
    /// What to multiply levels with.
    scale: Values,
    /// How far to shift the result to the right.
    scale_shift: u32,
}

impl Wide {
    fn new(factors: Values, shift: u32, rounding: i32, scale: Values, scale_shift: u32) -> Wide {
        let limits = |rounding: i32| {
            factors.map(|factor| {
                let limit = ((1 << shift) - rounding - 1) / i32::from(factor);
                limit.min(i16::MAX.into()) as i16
            })
        };
        Wide {
            factors,
            shift,
            rounding,
            limits: limits(rounding),
            halves: limits(1 << (shift - 1)),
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

    /// Has a 1 for each coefficient that is closer to a level than to 0.
    #[inline(never)]
    fn find(&self, coefficients: &Values) -> [u8; 64] {
        let mut flags = [0; 64];
        for i in 0..64 {
            flags[i] = u8::from(coefficients[i].abs() > self.halves[i]);
        }
        flags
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

/// The reverse of these two.
const PLACES_4X4: [u8; 64] = reverse(&SCAN_4X4);
const PLACES_8X8: [u8; 64] = reverse(&SCAN_8X8);

const fn reverse(scan: &[u8; 64]) -> [u8; 64] {
    let mut places = [0; 64];
    let mut i = 0;
    while i < 64 {
        places[scan[i] as usize] = i as u8;
        i += 1;
    }
    places
}

/// Those for each `QP`, for inter and intra macroblocks. `scale` has the factors of the decoder,
/// which are the same for all of these and for all planes. `weighs_detail` tells whether errors
/// in fine detail count less.
pub(super) fn all_quantizers(scale: &LevelScale, weighs_detail: bool) -> Vec<[Quantizer; 2]> {
    let of_qp =
        |qp| [false, true].map(|is_intra| Quantizer::new(scale, weighs_detail, qp, is_intra));
    (0..52).map(of_qp).collect()
}

impl Quantizer {
    /// See [`all_quantizers`].
    fn new(scale: &LevelScale, weighs_detail: bool, qp: u8, is_intra: bool) -> Quantizer {
        let remainder = usize::from(qp % 6);
        let scale_4x4: &Scale4x4 = &scale.scale_4x4[0];
        let scale_8x8: &Scale8x8 = &scale.scale_8x8[0];
        let (scale_4x4, scale_8x8) = (&scale_4x4[remainder], &scale_8x8[remainder]);
        // The two transforms together multiply each coefficient by 16, 20 or 25,
        // and the decoder divides by 64. Its factors are in units of 1/16.
        let factors = std::array::from_fn(|at| {
            let gain = [4, 5][at / 4 % 2] * [4, 5][at % 2];
            let divisor = gain * scale_4x4[at];
            ((64 << 4 << 15) + divisor / 2) / divisor
        });
        // Here the gain is the product of two of these, in units of 1/32. Another
        // division by 4 is in the factors of the decoder.
        const GAINS: [u16; 8] = [256, 289, 160, 289, 256, 289, 160, 289];
        let factor_8x8 = |at: usize| {
            let gain = i64::from(GAINS[at / 8]) * i64::from(GAINS[at % 8]);
            let divisor = gain * i64::from(scale_8x8[at]);
            (((256 << 16 << 4 << 10) + divisor / 2) / divisor) as i16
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
            small_scale[place] = (scale_4x4[i % 16] << octave.saturating_sub(4)) as i16;
            large[place_8x8(i)] = factor_8x8(i);
            large_scale[place_8x8(i)] = (scale_8x8[i] << octave.saturating_sub(6)) as i16;
        }
        let [small_shift, large_shift] = [4, 6].map(|shift: u32| shift.saturating_sub(octave));

        // The sums of the squares of what one coefficient turns into, in units of 1/64.
        let energy_4x4 = |at: usize| {
            let weight = if weighs_detail { weight_4x4(at) } else { 1.0 };
            [4.0, 2.5][at / 4 % 2] * [4.0, 2.5][at % 2] * weight
        };
        let energy_8x8 = |at: usize| {
            let weight = if weighs_detail { weight_8x8(at) } else { 1.0 };
            let [column, row] = [at % 8, at / 8].map(|i| f32::from(GAINS[i]) / 32.0);
            column * row * weight
        };
        let doublings = (1 << octave) as f32;
        let energies = [
            std::array::from_fn(|i| {
                let at = ZIGZAG_4X4[i % 16];
                let size = scale_4x4[at] as f32 / 16.0 * doublings / 64.0;
                size * size * energy_4x4(at)
            }),
            std::array::from_fn(|i| {
                let at = ZIGZAG_8X8[i];
                let size = scale_8x8[at] as f32 / 16.0 * doublings / 256.0;
                size * size * energy_8x8(at)
            }),
        ];
        Quantizer {
            qp,
            factors,
            shift,
            rounding,
            scale: scale_4x4.map(|scale| scale << octave.saturating_sub(4)),
            scale_shift: small_shift,
            wide: [
                Wide::new(small, shift, rounding, small_scale, small_shift),
                Wide::new(large, shift + 1, 2 * rounding, large_scale, large_shift),
            ],
            energies,
        }
    }

    pub fn qp(&self) -> u8 {
        self.qp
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

    /// Finds the coefficients of an 8x8 block or of four 4x4 blocks that are closer to a level
    /// than to 0. Puts them into `out` in scanning order, in units of the step between levels.
    /// Returns their places there as bits.
    pub fn find(&self, coefficients: &Values, is_8x8: bool, out: &mut [f32; 64]) -> u64 {
        let wide = &self.wide[usize::from(is_8x8)];
        let places = if is_8x8 { &PLACES_8X8 } else { &PLACES_4X4 };
        let unit = 1.0 / (1 << wide.shift) as f32;
        let mut found = 0;
        for (i, flags) in wide.find(coefficients).chunks_exact(8).enumerate() {
            let mut flags = u64::from_le_bytes(flags.try_into().expect("these are 8"));
            while flags != 0 {
                let at = i * 8 + flags.trailing_zeros() as usize / 8;
                flags &= flags - 1;
                let place = usize::from(places[at]) % 64;
                let value = i32::from(coefficients[at]) * i32::from(wide.factors[at]);
                out[place] = value as f32 * unit;
                found |= 1 << place;
            }
        }
        found
    }

    /// See [`Quantizer`]. Those of a single 4x4 block are at the start.
    pub fn energies(&self, is_8x8: bool) -> &[f32; 64] {
        &self.energies[usize::from(is_8x8)]
    }

    /// The coefficients that the decoder gets for the levels of these blocks.
    pub fn scale(&self, levels: &[i16; 64], is_8x8: bool) -> Values {
        let scan = if is_8x8 { &SCAN_8X8 } else { &SCAN_4X4 };
        let mut values = [0; 64];
        for (level, &place) in levels.iter().zip(scan) {
            values[usize::from(place) % 64] = *level;
        }
        self.wide[usize::from(is_8x8)].scale(&mut values);
        values
    }

    /// The same for a single 4x4 block in raster order.
    pub fn quantize_4x4(&self, coefficients: &mut [i32; 16], levels: &mut [i16]) -> u8 {
        let mut count = 0;
        for (level, at) in levels.iter_mut().zip(ZIGZAG_4X4) {
            let value = &mut coefficients[at];
            let size = value.abs() * self.factors[at] + self.rounding;
            let found = (size >> self.shift) * value.signum();
            *level = found as i16;
            *value = self.scale_one(found, at);
            count += u8::from(found != 0);
        }
        count
    }

    /// The coefficients of a single 4x4 block in raster order, turned into the order and the
    /// unit of [`Quantizer::find`].
    pub fn in_steps(&self, coefficients: &[i32; 16]) -> [f32; 16] {
        let unit = 1.0 / (1 << self.shift) as f32;
        ZIGZAG_4X4.map(|at| (coefficients[at] * self.factors[at]) as f32 * unit)
    }

    /// The coefficient that the decoder gets for a level at a place in raster order.
    fn scale_one(&self, level: i32, at: usize) -> i32 {
        let rounding = (1 << self.scale_shift) >> 1;
        (level * self.scale[at] + rounding) >> self.scale_shift
    }

    /// Like [`Quantizer::scale`] for such a block.
    pub fn scale_4x4(&self, levels: &[i16; 16]) -> [i32; 16] {
        let mut values = [0; 16];
        for (&level, at) in levels.iter().zip(ZIGZAG_4X4) {
            values[at] = self.scale_one(level.into(), at);
        }
        values
    }

    /// The same for a DC coefficient after the second transform.
    fn dc(&self, coefficient: i32) -> i16 {
        let size = coefficient.abs() * self.factors[0] + 2 * self.rounding;
        ((size >> (self.shift + 1)) * coefficient.signum()) as i16
    }

    fn dc_in_steps(&self, coefficient: i32) -> f32 {
        (coefficient * self.factors[0]) as f32 / (2 << self.shift) as f32
    }

    /// Transforms and quantizes the DC coefficients of the luma blocks of an
    /// Intra_16x16 macroblock, which are in raster order.
    pub fn luma_dc(&self, dc: [i32; 16]) -> [i16; 16] {
        transform_luma_dc(dc).map(|value| self.dc(value))
    }

    /// The same without rounding, in units of the step between levels.
    pub fn luma_dc_in_steps(&self, dc: [i32; 16]) -> [f32; 16] {
        transform_luma_dc(dc).map(|value| self.dc_in_steps(value))
    }

    /// The same for the four blocks of a chroma component.
    pub fn chroma_dc(&self, dc: [i32; 4]) -> [i16; 4] {
        transform_chroma_dc(dc).map(|value| self.dc(value))
    }

    /// The same without rounding, in units of the step between levels.
    pub fn chroma_dc_in_steps(&self, dc: [i32; 4]) -> [f32; 4] {
        transform_chroma_dc(dc).map(|value| self.dc_in_steps(value))
    }
}

/// The places of values that are closer to a level than to 0, as bits.
pub(super) fn places_of(values: &[f32]) -> u64 {
    let places = values.iter().enumerate();
    places.fold(0, |found, (i, value)| {
        found | u64::from(value.abs() >= 0.5) << i
    })
}

/// The second transform of the DC coefficients of luma. Returns them in scanning order.
fn transform_luma_dc(mut dc: [i32; 16]) -> [i32; 16] {
    (0..4).for_each(|row| hadamard(&mut dc, row * 4, 1));
    (0..4).for_each(|column| hadamard(&mut dc, column, 4));
    ZIGZAG_4X4.map(|at| (dc[at] + 1) >> 1)
}

/// The same for the four of a chroma component.
fn transform_chroma_dc([a, b, c, d]: [i32; 4]) -> [i32; 4] {
    [a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d]
}

#[cfg(test)]
mod tests {
    use super::super::cost::Block;
    use super::super::detail::scaling_matrix;
    use super::super::transform::{forward, restore};
    use super::*;
    use crate::transform::{Scan, add_residual_4x4, add_residual_8x8, scale_4x4, scale_8x8};

    /// The factors of the decoder without and with larger steps for fine detail.
    fn scales() -> [LevelScale; 2] {
        [None, Some(&scaling_matrix())].map(|matrix| LevelScale::new(None, matrix, false))
    }

    /// The energies tell how much a level changes the samples.
    #[test]
    fn energies_are_those_of_samples() {
        let cases = (30..36).flat_map(|qp| [(qp, false), (qp, true)]);
        for (scale, (qp, is_8x8)) in scales()
            .iter()
            .flat_map(|s| cases.clone().map(move |c| (s, c)))
        {
            let quantizer = Quantizer::new(scale, false, qp, false);
            let count = if is_8x8 { 64.0 } else { 16.0 };
            for (place, energy) in quantizer.energies(is_8x8).iter().enumerate() {
                // The changes should be large enough for rounding, and small enough for samples.
                let level = (40.0 * (count / energy).sqrt()) as i16;
                let mut levels = [0; 64];
                levels[place] = level;
                let mut samples = [128u8; 64];
                let coefficients = quantizer.scale(&levels, is_8x8);
                restore(&coefficients, is_8x8, &mut samples, 8);
                let squares = samples.map(|sample| f32::from(sample.abs_diff(128)).powi(2));
                let ratio = squares.iter().sum::<f32>() / (f32::from(level).powi(2) * energy);
                assert!(
                    (0.95..1.05).contains(&ratio),
                    "QP {qp}, place {place}: {ratio}"
                );
            }
        }
    }

    /// Errors count less where the steps are larger, each time by the same factor.
    #[test]
    fn fine_detail_counts_less() {
        let [even, scale] = scales();
        for is_8x8 in [false, true] {
            let energies = [(&even, false), (&scale, false), (&scale, true)]
                .map(|(scale, weighs)| *Quantizer::new(scale, weighs, 30, false).energies(is_8x8));
            let [even, larger, weighted] = energies;
            assert_eq!([larger[0], weighted[0]], [even[0]; 2]);
            for place in 0..64 {
                let step = (larger[place] / even[place]).sqrt();
                let weight = weighted[place] / larger[place];
                assert!((1.0..4.01).contains(&step) && (step * weight - 1.0).abs() < 0.001);
            }
            let last = if is_8x8 { 63 } else { 15 };
            assert!((larger[last] / even[last] - 16.0).abs() < 0.001);
        }
    }

    /// Blocks come back with an error that fits the quantizer, and as decoders have them.
    #[test]
    fn blocks_come_back() {
        let scales = &scales();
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
        let cases = sources.iter().flat_map(|source| {
            let qps = (0..=51).flat_map(|qp| [(qp, 0), (qp, 1)]);
            qps.map(move |(qp, i)| (source, qp, i))
        });
        for (source, qp, i) in cases {
            let scale = &scales[i];
            for (is_8x8, prediction) in [(false, 100), (true, 100), (false, 0), (true, 0)] {
                let quantizer = Quantizer::new(scale, true, qp, true);
                let mut plane = [prediction; 64];
                let mut coefficients = [0; 64];
                let mut levels = [0; 64];
                forward(block(source), block(&plane), is_8x8, &mut coefficients);
                let is_empty = quantizer.leaves_nothing(&coefficients, is_8x8);
                let mut values = [0.0; 64];
                let places = quantizer.find(&coefficients, is_8x8, &mut values);
                let counts = quantizer.quantize(&mut coefficients, is_8x8, &mut levels);
                assert_eq!(is_empty, counts == [0; 4]);
                assert_eq!(is_empty, levels == [0; 64]);
                restore(&coefficients, is_8x8, &mut plane, 8);

                // The same with the nearest levels.
                let nearest = values.map(|value| value.round() as i16);
                assert_eq!(places, places_of(&nearest.map(f32::from)));
                let mut closer = [prediction; 64];
                let coefficients = quantizer.scale(&nearest, is_8x8);
                restore(&coefficients, is_8x8, &mut closer, 8);

                let larger = [1.0, 2.5][i];
                let step = larger * 0.625 * 2f64.powf(f64::from(qp) / 6.0);
                for ((a, b), c) in source.iter().zip(plane).zip(closer) {
                    assert!(f64::from(a.abs_diff(b)) <= 1.0 + 2.0 * step, "QP {qp}");
                    assert!(f64::from(a.abs_diff(c)) <= 1.0 + 1.5 * step, "QP {qp}");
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
