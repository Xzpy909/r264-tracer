//! What is left after prediction.

use super::RowCoder;
use super::motion::is_uniform;
use crate::encoder::quantize::Quantizer;
use crate::encoder::syntax::{Coded, Shape};
use crate::encoder::transform::{Values, forward, forward_single, place_4x4, restore};
use crate::encoder::trellis::{Chooser, squares_per_bit};
use crate::macroblock::BLOCK_ORDER;
use crate::neighbours::Neighbours;
use crate::picture::Macroblock;
use crate::transform::{add_residual_4x4, chroma_dc};

/// The quantizers of a macroblock.
#[derive(Clone, Copy)]
pub(super) struct Quantizers<'a> {
    pub luma: &'a Quantizer,
    pub chroma: &'a Quantizer,
}

/// Takes the DC coefficients out of four 4x4 blocks.
pub(super) fn take_dc(coefficients: &mut Values) -> [i32; 4] {
    [0, 1, 2, 3].map(|block| std::mem::take(&mut coefficients[place_4x4(block, 0)]).into())
}

/// Puts others in their place. Those of the decoder have 16 bits as well.
pub(super) fn put_dc(coefficients: &mut Values, dc: [i32; 4]) {
    for (block, dc) in dc.into_iter().enumerate() {
        coefficients[place_4x4(block, 0)] = dc as i16;
    }
}

/// From about how many bits on a macroblock is better stored as I_PCM. That takes up to 3100
/// bits, without any loss, and the standard does not allow more than 3200.
const MANY_BITS: u32 = 2900;

/// About how many bits the levels of a macroblock have. The cost of each level was found by
/// comparing with real sizes, from which the estimate is about 75 bits off.
fn bits_of_levels(coded: &Coded, has_cabac: bool) -> u32 {
    let levels = &coded.levels;
    let levels = (levels.luma.as_flattened().iter())
        .chain(levels.chroma_ac.as_flattened())
        .chain(levels.chroma_dc.as_flattened())
        .chain(&levels.luma_dc);
    // How many levels there are, and how often they are twice as large as 1.
    let (mut count, mut doublings) = (0, 0);
    for level in levels.filter(|level| **level != 0) {
        count += 1;
        doublings += level.unsigned_abs().ilog2();
    }
    let eighths = match has_cabac {
        true => 26 * count + 12 * doublings,
        false => 24 * count + 15 * doublings,
    };
    eighths / 8
}

/// Whether a macroblock can have that many bits. Even the largest levels have less than 20,
/// and there are 24 more levels at most than the sum of these counts.
fn has_enough_levels(coded: &Coded, bits: u32) -> bool {
    let counts = coded.macroblock.total_coeff.iter();
    counts.map(|&count| u32::from(count)).sum::<u32>() >= bits / 20 - 24
}

/// Whether a macroblock is likely to be better stored as I_PCM.
pub(super) fn is_too_large(coded: &Coded, has_cabac: bool) -> bool {
    has_enough_levels(coded, MANY_BITS) && bits_of_levels(coded, has_cabac) > MANY_BITS
}

/// Whether a macroblock could have more bits than allowed with CABAC. The estimate is too low
/// while contexts are not used to so many levels yet, but each of them only takes about 20 bits
/// to adapt.
pub(in crate::encoder) fn can_be_too_large(coded: &Coded) -> bool {
    let bits = MANY_BITS / 4;
    has_enough_levels(coded, bits) && bits_of_levels(coded, true) > bits
}

impl RowCoder<'_> {
    /// What chooses the levels of a macroblock, unless they are only rounded.
    pub(super) fn chooser<'a>(
        &'a self,
        address: usize,
        quantizer: &'a Quantizer,
    ) -> Option<Chooser<'a>> {
        let qp = quantizer.qp();
        self.prices.as_ref().map(|prices| Chooser {
            prices,
            picture: &self.picture,
            neighbours: Neighbours::new(&self.picture, 0, address, false),
            quantizer,
            weight: 1.0 / squares_per_bit(qp),
        })
    }

    /// Whether the prediction with the motion in `mb` is so good that there is no residual
    /// left with 4x4 transforms. Leaves it in the picture.
    pub(super) fn is_enough(
        &mut self,
        address: usize,
        mb: &Macroblock,
        quantizers: Quantizers,
    ) -> bool {
        let mut coefficients = [0; 64];
        self.predict_inter(address, mb, Shape::Large(0), 0..1);
        for i in 0..4 {
            let at = self.block_at(address, 0, BLOCK_ORDER[i * 4]);
            self.transform(0, at, false, &mut coefficients);
            if !quantizers.luma.leaves_nothing(&coefficients, false) {
                return false;
            }
        }
        self.predict_inter(address, mb, Shape::Large(0), 1..3);
        (1..3).all(|plane| {
            let at = self.block_at(address, plane, 0);
            self.transform(plane, at, false, &mut coefficients);
            let dc = take_dc(&mut coefficients);
            quantizers.chroma.leaves_nothing(&coefficients, false)
                && quantizers.chroma.chroma_dc(dc) == [0; 4]
        })
    }

    /// Transforms the difference between 8x8 samples of a plane and their prediction.
    pub(super) fn transform(&self, plane: usize, at: usize, is_8x8: bool, out: &mut Values) {
        let prediction = self.prediction_at(plane, at);
        forward(self.source_at(plane, at), prediction, is_8x8, out);
    }

    /// Whether the 8x8 transform can be used with partitions like these.
    pub(super) fn has_8x8(&self, shape: Shape) -> bool {
        self.input.has_8x8() && shape.allows_8x8()
    }

    /// Whether the 8x8 transform looks better for the luma of a macroblock. The prediction is
    /// in `planes`.
    pub(super) fn prefers_8x8(&self, address: usize) -> bool {
        let at = self.block_at(address, 0, 0);
        let [large, small] = [true, false].map(|is_8x8| self.difference(0, at, 16, is_8x8));
        // One large block has less to tell than four small ones.
        20 * large < 21 * small
    }

    /// Codes a macroblock with the motion in `mb`.
    pub(super) fn inter(
        &mut self,
        address: usize,
        mut mb: Macroblock,
        shape: Shape,
        quantizers: Quantizers,
    ) -> Coded {
        // This is for the deblocking filter as well.
        mb.is_uniform = is_uniform(&mb);
        self.predict_inter(address, &mb, shape, 0..3);
        mb.transform_8x8 = self.has_8x8(shape) && self.prefers_8x8(address);
        let mut coded = Coded::new(mb, shape);
        for i in 0..4 {
            self.luma_8x8(address, i, &mut coded, quantizers.luma);
        }
        // The decoder does not hear of the transform without any levels.
        let mb = &mut coded.macroblock;
        mb.transform_8x8 &= mb.coded_block_pattern != 0;
        self.chroma_residual(address, &mut coded, quantizers.chroma);
        coded
    }

    /// Codes the residual of the 8x8 block number `i`, with either transform.
    pub(super) fn luma_8x8(
        &mut self,
        address: usize,
        i: usize,
        coded: &mut Coded,
        quantizer: &Quantizer,
    ) {
        let blocks = &BLOCK_ORDER[i * 4..][..4];
        let at = self.block_at(address, 0, blocks[0]);
        let mb = &mut coded.macroblock;
        let is_8x8 = mb.transform_8x8;
        let mut coefficients = [0; 64];
        self.transform(0, at, is_8x8, &mut coefficients);
        if quantizer.leaves_nothing(&coefficients, is_8x8) {
            return;
        }
        let counts = quantizer.quantize(&mut coefficients, is_8x8, &mut coded.levels.luma[i]);
        for (&block, count) in blocks.iter().zip(counts) {
            mb.total_coeff[block] = count;
        }
        mb.coded_block_pattern |= 1 << i;
        let stride = self.picture.stride(0);
        restore(&coefficients, is_8x8, &mut self.planes[0][at..], stride);
    }

    /// Index of a 4x4 block in a plane, given its raster position in the
    /// macroblock.
    pub(super) fn block_at(&self, address: usize, plane: usize, block: usize) -> usize {
        let (at, stride) = self.picture.origin(address, plane);
        let columns = if plane == 0 { 4 } else { 2 };
        at + block / columns * 4 * stride + block % columns * 4
    }

    /// Codes the residual of a single luma block and adds it to the prediction. Returns
    /// the number of levels.
    pub(super) fn luma_block(
        &mut self,
        address: usize,
        block: usize,
        levels: &mut [i16],
        quantizer: &Quantizer,
    ) -> u8 {
        let at = self.block_at(address, 0, block);
        let stride = self.picture.stride(0);
        let mut block = forward_single(self.source_at(0, at), self.prediction_at(0, at));
        let count = quantizer.quantize_4x4(&mut block, levels);
        if count > 0 {
            add_residual_4x4(&mut block, &mut self.planes[0], at, stride, 8);
        }
        count
    }

    /// Codes the residual of Cb and Cr and adds it to the prediction. Returns how many bits
    /// the levels have, unless they are only rounded.
    pub(super) fn chroma_residual(
        &mut self,
        address: usize,
        coded: &mut Coded,
        quantizer: &Quantizer,
    ) -> f32 {
        let Coded {
            macroblock: mb,
            levels,
            ..
        } = coded;
        let mut bits = 0.0;
        let mut has_ac = false;
        for component in 0..2 {
            let plane = 1 + component;
            let at = self.block_at(address, plane, 0);
            let mut coefficients = [0; 64];
            self.transform(plane, at, false, &mut coefficients);
            let dc = take_dc(&mut coefficients);
            let has_few = quantizer.leaves_nothing(&coefficients, false);
            let dc_levels = &mut levels.chroma_dc[component];
            let ac_levels = &mut levels.chroma_ac[component];
            if let Some(chooser) = self.chooser(address, quantizer) {
                bits += chooser.chroma_dc(mb, plane, dc, dc_levels);
                if !has_few {
                    bits += chooser.chroma_ac(mb, plane, &coefficients, ac_levels);
                    coefficients = quantizer.scale(ac_levels, false);
                }
            } else {
                *dc_levels = quantizer.chroma_dc(dc);
                if !has_few {
                    let counts = quantizer.quantize(&mut coefficients, false, ac_levels);
                    mb.total_coeff[16 * plane..][..4].copy_from_slice(&counts);
                }
            }
            let has_dc = *dc_levels != [0; 4];
            if mb.total_coeff[16 * plane..][..4] != [0; 4] {
                has_ac = true;
            } else if has_dc {
                coefficients = [0; 64];
            } else {
                continue;
            }
            mb.coded_dc |= u8::from(has_dc) << plane;
            let dc_levels = dc_levels.map(i32::from);
            let dc = chroma_dc(
                &dc_levels,
                &self.input.common.scale.scale_4x4[0],
                self.qp[1],
            );
            put_dc(&mut coefficients, dc);
            let stride = self.picture.stride(plane);
            restore(&coefficients, false, &mut self.planes[plane][at..], stride);
        }
        let pattern = match (has_ac, mb.coded_dc >> 1) {
            (true, _) => 2,
            (_, 0) => 0,
            _ => 1,
        };
        mb.coded_block_pattern |= pattern << 4;
        bits
    }
}
