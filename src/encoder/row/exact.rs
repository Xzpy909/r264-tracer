//! Chooses how to code a macroblock by what it really costs: how far its samples are off in
//! the end, and how many bits it has.
//!
//! The bits of the levels are known from choosing them. That also tells how far the samples
//! are off, but not exactly, as they are rounded and limited afterwards. With a fine
//! quantizer, that matters. So everything that is tried is decoded as well.

use std::ops::Range;

use super::RowCoder;
use super::motion::{Place, is_uniform};
use super::residual::Quantizers;
use crate::encoder::cost::{Block, squares, visible_squares};
use crate::encoder::count::BitCounter;
use crate::encoder::effort::{Exact, Transforms};
use crate::encoder::quantize::Quantizer;
use crate::encoder::syntax::{Coded, Entropy, MacroblockWriter, Shape, follow_qp, predicted_mode};
use crate::encoder::transform::{forward, forward_single, restore};
use crate::encoder::trellis::squares_per_bit;
use crate::inter::MotionVector;
use crate::macroblock::BLOCK_ORDER;
use crate::neighbours::{Neighbours, Usable};
use crate::picture::{Kind, Macroblock};
use crate::slice::SliceType;
use crate::transform::add_residual_4x4;

/// How many squares of errors a bit is worth here, compared with when levels are chosen. This
/// was found in the same way.
const WORTH_OF_A_BIT: f32 = 0.75;

/// The samples of a macroblock: Y, then Cb and Cr.
type Samples = [u8; 384];

/// The best way to code a macroblock so far.
struct Best {
    coded: Coded,
    /// As they are decoded, before deblocking.
    samples: Samples,
    /// In bits.
    cost: f32,
}

/// Compares ways to code a macroblock.
struct Comparison<'a> {
    address: usize,
    neighbours: &'a Neighbours,
    exact: Exact,
    /// How many bits it is worth if the errors are lower by 1. See [`RowCoder::errors`].
    weight: f32,
    best: Option<Best>,
}

impl Comparison<'_> {
    /// What errors and bits cost together, in bits.
    fn cost(&self, errors: f32, bits: f32) -> f32 {
        errors * self.weight + bits
    }

    fn lowest(&self) -> f32 {
        self.best.as_ref().map_or(f32::INFINITY, |best| best.cost)
    }
}

/// A macroblock that is predicted in the same way.
fn without_levels(mb: &Macroblock) -> Macroblock {
    Macroblock {
        total_coeff: [0; 48],
        coded_block_pattern: 0,
        coded_dc: 0,
        transform_8x8: false,
        ..mb.clone()
    }
}

impl RowCoder<'_> {
    /// Chooses among everything that is likely to be good.
    pub(super) fn choose_exactly(
        &mut self,
        address: usize,
        [for_inter, for_intra]: [Quantizers; 2],
        exact: Exact,
    ) -> Coded {
        let mut all = Comparison {
            address,
            neighbours: &Neighbours::new(&self.picture, 0, address, false),
            exact,
            weight: 1.0 / (squares_per_bit(self.qp[0]) * WORTH_OF_A_BIT),
            best: None,
        };
        let mut lowest = u32::MAX;
        if self.input.context.slice_type == SliceType::I {
            self.learn_prices();
        } else {
            let mut expected = self.expected_motion(address, all.neighbours);
            expected.is_uniform = is_uniform(&expected);
            let skipped = Macroblock {
                kind: Kind::Skipped,
                ..expected.clone()
            };
            let skipped = Coded::new(skipped, Shape::Large(0));
            // If nothing is left of the residual where the decoder expects the
            // macroblock anyway, hardly anything can be better.
            if self.is_enough(address, &expected, for_inter) {
                return skipped;
            }
            self.learn_prices();
            self.predict_inter(address, &expected, Shape::Large(0), 0..3);
            let cost = all.cost(self.errors_of(address, 0..3), 0.0);
            self.consider(&mut all, skipped, cost);
            lowest = self.try_motion(&mut all, &expected, for_inter);
        }
        self.try_intra(&mut all, for_intra, lowest);
        self.refine_motion(&mut all, for_inter);
        let best = all.best.expect("something is always tried");
        self.put_samples(address, 0..3, &best.samples);
        best.coded
    }

    /// Compares a way to code a macroblock with the best one so far. Its samples are in
    /// `planes`. `cost` is without the bits before the levels.
    fn consider(&self, all: &mut Comparison, coded: Coded, mut cost: f32) {
        if cost >= all.lowest() {
            return;
        }
        let mut mb = coded.macroblock.clone();
        follow_qp(&mut mb, &mut self.last_qp.clone());
        let counter = self.count(all.neighbours, |writer| {
            writer.skip_flag(mb.kind == Kind::Skipped);
            if mb.kind != Kind::Skipped {
                writer.before_levels(&mut mb, &coded);
            }
        });
        cost += counter.bits();
        if cost < all.lowest() {
            all.best = Some(Best {
                coded,
                samples: self.samples(all.address),
                cost,
            });
        }
    }

    /// Counts what is written in a macroblock.
    pub(super) fn count(
        &self,
        neighbours: &Neighbours,
        write: impl FnOnce(&mut MacroblockWriter<BitCounter>),
    ) -> BitCounter {
        let mut entropy = Entropy::Cabac(self.counter.restarted());
        write(&mut MacroblockWriter {
            entropy: &mut entropy,
            picture: &self.picture,
            neighbours,
            slice_type: self.input.context.slice_type,
            has_8x8: self.input.has_8x8(),
            references: [0, 1].map(|list| self.input.references[list].len()),
            last_qp: self.last_qp,
            last_qp_changed: false,
        });
        match entropy {
            Entropy::Cabac(counter) => counter,
            Entropy::Cavlc(_) => unreachable!("it starts with the other one"),
        }
    }

    /// How far some samples are off: the sum of the squares, where fine detail can count less.
    fn errors(&self, source: Block, decoded: Block, size: (usize, usize)) -> f32 {
        match self.input.common.settings.weighs_detail() {
            true => visible_squares(source, decoded, size),
            false => squares(source, decoded, size) as f32,
        }
    }

    /// The same for some planes of a macroblock.
    fn errors_of(&self, address: usize, planes: Range<usize>) -> f32 {
        let errors = planes.map(|plane| {
            let (at, _) = self.picture.origin(address, plane);
            let size = self.picture.format.macroblock_size(plane);
            self.errors(
                self.source_at(plane, at),
                self.prediction_at(plane, at),
                size,
            )
        });
        errors.sum()
    }

    fn samples(&self, address: usize) -> Samples {
        let mut samples = [0; 384];
        let mut out = &mut samples[..];
        for plane in 0..3 {
            let (at, stride) = self.picture.origin(address, plane);
            let (width, height) = self.picture.format.macroblock_size(plane);
            for row in self.planes[plane][at..].chunks(stride).take(height) {
                let (start, rest) = out.split_at_mut(width);
                start.copy_from_slice(&row[..width]);
                out = rest;
            }
        }
        samples
    }

    /// Puts samples into some planes of a macroblock, starting with the first plane.
    fn put_samples(&mut self, address: usize, planes: Range<usize>, mut samples: &[u8]) {
        for plane in planes {
            let (at, stride) = self.picture.origin(address, plane);
            let (width, height) = self.picture.format.macroblock_size(plane);
            for row in self.planes[plane][at..].chunks_mut(stride).take(height) {
                let (start, rest) = samples.split_at(width);
                row[..width].copy_from_slice(start);
                samples = rest;
            }
        }
    }

    /// Tries the ways to predict a macroblock from other pictures that look good. Returns the
    /// lowest estimate for the luma.
    fn try_motion(
        &mut self,
        all: &mut Comparison,
        expected: &Macroblock,
        quantizers: Quantizers,
    ) -> u32 {
        let place = Place {
            address: all.address,
            neighbours: all.neighbours,
        };
        let mut ways = self.choose_motion(&place, expected);
        ways.sort_by_key(|way| way.cost);
        let lowest = ways[0].cost;
        ways.retain(|way| way.cost <= self.input.effort().most(lowest));
        for way in ways {
            self.try_inter(all, way.macroblock, way.shape, None, quantizers);
        }
        if let (Transforms::OtherInTheEnd, Some(best)) = (all.exact.transforms, &all.best) {
            let (mb, shape) = (&best.coded.macroblock, best.coded.shape);
            if mb.coded_block_pattern & 15 != 0 && self.has_8x8(shape) {
                let other = Some(!mb.transform_8x8);
                self.try_inter(all, without_levels(mb), shape, other, quantizers);
            }
        }
        lowest
    }

    /// Tries a way to predict a macroblock from other pictures, with the given transform or
    /// with those that are to be tried.
    fn try_inter(
        &mut self,
        all: &mut Comparison,
        mut mb: Macroblock,
        shape: Shape,
        transform_8x8: Option<bool>,
        quantizers: Quantizers,
    ) {
        // This is for the deblocking filter as well.
        mb.is_uniform = is_uniform(&mb);
        let address = all.address;
        self.predict_inter(address, &mb, shape, 0..3);
        let transforms: &[bool] = match (transform_8x8, all.exact.transforms) {
            (Some(true), _) => &[true],
            (Some(false), _) => &[false],
            _ if !self.has_8x8(shape) => &[false],
            (None, Transforms::Both) => &[true, false],
            _ if self.prefers_8x8(address) => &[true],
            _ => &[false],
        };
        let prediction = self.samples(address);
        let mut coded = Coded::new(mb, shape);
        let chroma = self.chroma_residual(address, &mut coded, quantizers.chroma);
        let chroma = all.cost(self.errors_of(address, 1..3), chroma);
        for &is_8x8 in transforms {
            let mut coded = coded.clone();
            coded.macroblock.transform_8x8 = is_8x8;
            self.put_samples(address, 0..1, &prediction);
            let bits = self.luma_residual(address, &mut coded, quantizers.luma);
            let luma = all.cost(self.errors_of(address, 0..1), bits);
            self.consider(all, coded, luma + chroma);
        }
    }

    /// Codes the luma of a macroblock that is predicted from other pictures. Returns how many
    /// bits its levels have.
    fn luma_residual(&mut self, address: usize, coded: &mut Coded, quantizer: &Quantizer) -> f32 {
        let mb = &mut coded.macroblock;
        let is_8x8 = mb.transform_8x8;
        let stride = self.picture.stride(0);
        let mut bits = 0.0;
        for (i, levels) in coded.levels.luma.iter_mut().enumerate() {
            let at = self.block_at(address, 0, BLOCK_ORDER[i * 4]);
            let mut coefficients = [0; 64];
            self.transform(0, at, is_8x8, &mut coefficients);
            if quantizer.leaves_nothing(&coefficients, is_8x8) {
                continue;
            }
            let chooser = self.chooser(address, quantizer);
            let chooser = chooser.expect("the prices are known");
            bits += chooser.luma_8x8(mb, i, &coefficients, levels);
            if mb.coded_block_pattern >> i & 1 == 1 {
                let coefficients = quantizer.scale(levels, is_8x8);
                restore(&coefficients, is_8x8, &mut self.planes[0][at..], stride);
            }
        }
        // The decoder does not hear of the transform without any levels.
        mb.transform_8x8 &= mb.coded_block_pattern & 15 != 0;
        bits
    }

    /// Tries vectors that are close to those of the best way so far.
    fn refine_motion(&mut self, all: &mut Comparison, quantizers: Quantizers) {
        for _ in 0..all.exact.refinements {
            let before = all.lowest();
            let Some(Best { coded, .. }) = &all.best else {
                return;
            };
            if coded.macroblock.kind != Kind::Inter {
                return;
            }
            let shape = coded.shape;
            for (part, list) in shape.partitions().flat_map(|part| [(part, 0), (part, 1)]) {
                for (x, y) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                    let Some(Best { coded, .. }) = &all.best else {
                        return;
                    };
                    let mb = &coded.macroblock;
                    let block = part.block_8x8();
                    if mb.ref_idx[list][block] < 0 || mb.direct_blocks >> block & 1 == 1 {
                        continue;
                    }
                    let (_, vector) = mb.motion(list, part.block());
                    let vector = MotionVector {
                        x: vector.x + x,
                        y: vector.y + y,
                    };
                    let range = self.input.level().vertical_range * 4;
                    if !(-range..range).contains(&vector.y) || !(-8192..8192).contains(&vector.x) {
                        continue;
                    }
                    let mut moved = without_levels(mb);
                    part.fill(&mut moved.vectors[list], vector);
                    let transform_8x8 = Some(mb.transform_8x8);
                    self.try_inter(all, moved, shape, transform_8x8, quantizers);
                }
            }
            if all.lowest() == before {
                return;
            }
        }
    }

    /// Tries the ways to code a macroblock without other pictures, unless they look much worse
    /// than the lowest estimate for the others.
    fn try_intra(&mut self, all: &mut Comparison, quantizers: Quantizers, lowest: u32) {
        let address = all.address;
        let usable = Usable::new(all.neighbours, |_| true);
        let (mode, cost) = self.predict_16x16(address, &usable);
        if cost > self.input.effort().most_intra(lowest) {
            return;
        }
        // Chroma is the same for all of them.
        let mut chroma = Coded::new(self.new_macroblock(Kind::Intra16x16), Shape::Large(0));
        chroma.macroblock.intra_chroma_mode = self.predict_chroma(address, &usable);
        let bits = self.chroma_residual(address, &mut chroma, quantizers.chroma);
        let cost_of_chroma = all.cost(self.errors_of(address, 1..3), bits);

        let (mut coded, bits) = self.intra_16x16(address, &usable, mode, quantizers.luma);
        let cost = all.cost(self.errors_of(address, 0..1), bits);
        coded.take_chroma(&chroma);
        self.consider(all, coded, cost + cost_of_chroma);

        let is_i = self.input.context.slice_type == SliceType::I;
        for kind in [Kind::Intra8x8, Kind::Intra4x4] {
            let is_tried = match kind {
                Kind::Intra8x8 => self.input.has_8x8(),
                _ => is_i || self.input.effort().has_intra_4x4,
            };
            if !is_tried {
                continue;
            }
            let most = all.lowest() - cost_of_chroma;
            if let Some((mut coded, cost)) =
                self.small_intra_exactly(all, &usable, quantizers.luma, kind, most)
            {
                coded.take_chroma(&chroma);
                self.consider(all, coded, cost + cost_of_chroma);
            }
        }
    }

    /// Codes the luma of an Intra_4x4 or Intra_8x8 macroblock, and returns it with its cost.
    /// Gives up when that reaches `most`.
    fn small_intra_exactly(
        &mut self,
        all: &Comparison,
        usable: &Usable,
        quantizer: &Quantizer,
        kind: Kind,
        most: f32,
    ) -> Option<(Coded, f32)> {
        let is_8x8 = kind == Kind::Intra8x8;
        let mut coded = Coded::new(self.new_macroblock(kind), Shape::Large(0));
        coded.macroblock.transform_8x8 = is_8x8;
        let mut total = 0.0;
        for i in (0..16).step_by(if is_8x8 { 4 } else { 1 }) {
            total += match is_8x8 {
                true => self.intra_8x8_exactly(all, usable, quantizer, &mut coded, i / 4),
                false => self.intra_4x4_exactly(all, usable, quantizer, &mut coded, i),
            };
            if total >= most {
                return None;
            }
        }
        Some((coded, total))
    }

    /// How many bits it takes to tell each mode of a small intra block.
    fn mode_bits(&self, neighbours: &Neighbours, mb: &Macroblock, block: usize) -> [f32; 9] {
        let predicted = usize::from(predicted_mode(&self.picture, neighbours, mb, block));
        let [zero, one] = [false, true].map(|bin| self.counter.cost(69, bin));
        std::array::from_fn(|mode| {
            if mode == predicted {
                return self.counter.cost(68, true);
            }
            let rest = mode - usize::from(mode > predicted);
            let ones = rest.count_ones() as f32;
            self.counter.cost(68, false) + ones * one + (3.0 - ones) * zero
        })
    }

    /// Codes the 8x8 block number `i` of an Intra_8x8 macroblock in the best of some modes.
    /// Returns its cost.
    fn intra_8x8_exactly(
        &mut self,
        all: &Comparison,
        usable: &Usable,
        quantizer: &Quantizer,
        coded: &mut Coded,
        i: usize,
    ) -> f32 {
        let blocks = [0, 1, 2, 3].map(|part| BLOCK_ORDER[i * 4 + part]);
        let mb = &mut coded.macroblock;
        let mut modes = self.modes_8x8(all.address, all.neighbours, usable, mb, blocks[0]);
        let mode_bits = self.mode_bits(all.neighbours, mb, blocks[0]);
        let at = self.block_at(all.address, 0, blocks[0]);
        let source = self.source_at(0, at);
        let chooser = self.chooser(all.address, quantizer);
        let chooser = chooser.expect("the prices are known");
        let mut best = (f32::INFINITY, 0, [0; 64], 0);
        for _ in 0..all.exact.modes {
            let Some(mode) = modes.take_best() else { break };
            let mut coefficients = [0; 64];
            forward(source, modes.block(mode), true, &mut coefficients);
            let mut levels = [0; 64];
            let bits = chooser.luma_8x8(mb, i, &coefficients, &mut levels);
            let count = mb.total_coeff[blocks[0]];
            if count > 0 {
                let samples = modes.rows[mode].as_flattened_mut();
                restore(&quantizer.scale(&levels, true), true, samples, 8);
            }
            let errors = self.errors(source, modes.block(mode), (8, 8));
            let cost = all.cost(errors, mode_bits[mode] + bits);
            if cost < best.0 {
                best = (cost, mode, levels, count);
            }
        }
        let (cost, mode, levels, count) = best;
        for block in blocks {
            mb.intra_modes[block] = mode as u8;
            mb.total_coeff[block] = count;
        }
        mb.coded_block_pattern &= !(1 << i);
        mb.coded_block_pattern |= u8::from(count > 0) << i;
        coded.levels.luma[i] = levels;
        self.target(0, at).put(&modes.rows[mode]);
        cost
    }

    /// The same for the 4x4 block number `i` of an Intra_4x4 macroblock.
    fn intra_4x4_exactly(
        &mut self,
        all: &Comparison,
        usable: &Usable,
        quantizer: &Quantizer,
        coded: &mut Coded,
        i: usize,
    ) -> f32 {
        let block = BLOCK_ORDER[i];
        let mb = &mut coded.macroblock;
        let mut modes = self.modes_4x4(all.address, all.neighbours, usable, mb, block);
        let mode_bits = self.mode_bits(all.neighbours, mb, block);
        let at = self.block_at(all.address, 0, block);
        let source = self.source_at(0, at);
        let chooser = self.chooser(all.address, quantizer);
        let chooser = chooser.expect("the prices are known");
        let mut best = (f32::INFINITY, 0, [0; 16], 0);
        for _ in 0..all.exact.modes {
            let Some(mode) = modes.take_best() else { break };
            let coefficients = forward_single(source, modes.block(mode));
            let mut levels = [0; 16];
            let (bits, count) = chooser.luma_4x4(mb, block, &coefficients, &mut levels);
            if count > 0 {
                let samples = modes.rows[mode].as_flattened_mut();
                add_residual_4x4(&mut quantizer.scale_4x4(&levels), samples, 0, 4, 8);
            }
            let errors = self.errors(source, modes.block(mode), (4, 4));
            let cost = all.cost(errors, mode_bits[mode] + bits);
            if cost < best.0 {
                best = (cost, mode, levels, count);
            }
        }
        let (cost, mode, levels, count) = best;
        mb.intra_modes[block] = mode as u8;
        mb.total_coeff[block] = count;
        mb.coded_block_pattern |= u8::from(count > 0) << (i / 4);
        coded.levels.luma[i / 4][i % 4 * 16..][..16].copy_from_slice(&levels);
        self.target(0, at).put(&modes.rows[mode]);
        cost
    }
}
