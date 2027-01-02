//! Intra macroblocks.

use super::RowCoder;
use super::residual::{Quantizers, put_dc, take_dc};
use crate::encoder::cost::{Block, satd_8x8, satd_of_four};
use crate::encoder::quantize::Quantizer;
use crate::encoder::syntax::{Coded, Shape, predicted_mode};
use crate::encoder::transform::restore;
use crate::intra::{self, Target};
use crate::macroblock::BLOCK_ORDER;
use crate::neighbours::{Neighbours, Usable};
use crate::picture::{Kind, Macroblock};
use crate::slice::SliceType;
use crate::transform::{Scan, luma_dc};

/// Bits for choosing an Intra_16x16 or chroma prediction mode, roughly.
const MODE_BITS: u32 = 3;

/// Bits that an intra macroblock has more than others in P and B slices. This and the next
/// one were found by comparing sizes at the same SSIMULACRA2 and Butteraugli scores.
const INTRA_BITS: u32 = 8;

/// Bits for telling where the levels of sixteen blocks are, and not only of four.
const INTRA_4X4_BITS: u32 = 36;

/// The predictions of a square block in all nine modes, and what they cost. That is
/// `u32::MAX` if there is none.
pub(super) struct Modes<const N: usize> {
    pub rows: [[[u8; N]; N]; 9],
    pub costs: [u32; 9],
}

impl<const N: usize> Modes<N> {
    /// The mode with the lowest cost.
    pub fn best(&self) -> usize {
        let modes = self.costs.iter().enumerate();
        modes.min_by_key(|mode| mode.1).map_or(0, |mode| mode.0)
    }

    /// The mode with the lowest cost that was not taken before.
    pub fn take_best(&mut self) -> Option<usize> {
        let best = self.best();
        (std::mem::replace(&mut self.costs[best], u32::MAX) < u32::MAX).then_some(best)
    }

    /// One of the predictions.
    pub fn block(&self, mode: usize) -> Block<'_> {
        Block {
            samples: self.rows[mode].as_flattened(),
            stride: N,
        }
    }
}

impl RowCoder<'_> {
    /// Codes the luma of an intra macroblock in the best way. Returns `None` if that costs
    /// more than `limit`.
    pub(super) fn choose_intra(
        &mut self,
        address: usize,
        neighbours: &Neighbours,
        usable: &Usable,
        quantizers: Quantizers,
        limit: u32,
    ) -> Option<Coded> {
        let (at, stride) = self.picture.origin(address, 0);
        let mut best_mode = self.predict_16x16(address, usable);
        if best_mode.1 > self.input.effort().most_intra(limit) {
            return None;
        }
        let is_i = self.input.context.slice_type == SliceType::I;
        if !is_i {
            best_mode.1 += self.lambda().cost(INTRA_BITS);
        }
        let mut best = None;
        let mut best_cost = limit.min(best_mode.1);
        let kinds = [Kind::Intra8x8, Kind::Intra4x4];
        for &kind in &kinds[usize::from(!self.input.has_8x8())..] {
            if kind == Kind::Intra4x4 && !is_i && !self.input.effort().has_intra_4x4 {
                continue;
            }
            let blocks = self.small_intra(address, neighbours, usable, quantizers, kind, best_cost);
            if let Some((coded, cost)) = blocks {
                best_cost = cost;
                let rows = self.planes[0][at..].chunks(stride).take(16);
                let samples: Vec<u8> = rows.flat_map(|row| &row[..16]).copied().collect();
                best = Some((coded, samples));
            }
        }
        if let Some((coded, samples)) = best {
            // Another attempt may have come after it.
            let rows = self.planes[0][at..].chunks_mut(stride);
            for (row, samples) in rows.zip(samples.chunks_exact(16)) {
                row[..16].copy_from_slice(samples);
            }
            return Some(coded);
        }
        let quantizer = quantizers.luma;
        (best_mode.1 < limit).then(|| self.intra_16x16(address, usable, best_mode.0, quantizer).0)
    }

    /// Finds the best mode for the whole luma. Returns which that is, and its cost.
    pub(super) fn predict_16x16(&mut self, address: usize, usable: &Usable) -> (u8, u32) {
        let (at, _) = self.picture.origin(address, 0);
        let mut best = (0, u32::MAX);
        for mode in 0..4 {
            if intra::predict_16x16(&mut self.target(0, at), mode, usable.whole()).is_err() {
                continue;
            }
            let cost = self.difference(0, at, 16, false) + self.lambda().cost(MODE_BITS);
            if cost < best.1 {
                best = (mode, cost);
            }
        }
        best
    }

    /// Codes the luma of an Intra_4x4 or Intra_8x8 macroblock, and returns it with its
    /// cost. Gives up when that reaches `limit`.
    fn small_intra(
        &mut self,
        address: usize,
        neighbours: &Neighbours,
        usable: &Usable,
        quantizers: Quantizers,
        kind: Kind,
        limit: u32,
    ) -> Option<(Coded, u32)> {
        let lambda = self.lambda();
        let is_8x8 = kind == Kind::Intra8x8;
        // In units of 4x4 blocks.
        let size = if is_8x8 { 2 } else { 1 };
        let mut coded = Coded::new(self.new_macroblock(kind), Shape::Large(0));
        coded.macroblock.transform_8x8 = is_8x8;
        let mut bits = if is_8x8 { 0 } else { INTRA_4X4_BITS };
        if self.input.context.slice_type != SliceType::I {
            bits += INTRA_BITS;
        }
        let mut total = lambda.cost(bits);
        for i in (0..16).step_by(size * size) {
            let block = BLOCK_ORDER[i];
            let at = self.block_at(address, 0, block);
            let mb = &coded.macroblock;
            let (mode, cost) = if is_8x8 {
                let modes = self.modes_8x8(address, neighbours, usable, mb, block);
                let best = modes.best();
                self.target(0, at).put(&modes.rows[best]);
                (best as u8, modes.costs[best])
            } else {
                let modes = self.modes_4x4(address, neighbours, usable, mb, block);
                let best = modes.best();
                self.target(0, at).put(&modes.rows[best]);
                (best as u8, modes.costs[best])
            };
            total += cost;
            if total >= limit {
                return None;
            }
            let mb = &mut coded.macroblock;
            if is_8x8 {
                for &block in &BLOCK_ORDER[i..i + 4] {
                    mb.intra_modes[block] = mode;
                }
                self.luma_8x8(address, i / 4, &mut coded, quantizers.luma);
            } else {
                mb.intra_modes[block] = mode;
                let levels = &mut coded.levels.luma[i / 4][i % 4 * 16..][..16];
                let count = self.luma_block(address, block, levels, quantizers.luma);
                mb.total_coeff[block] = count;
                mb.coded_block_pattern |= u8::from(count > 0) << (i / 4);
            }
        }
        Some((coded, total))
    }

    /// What it costs to tell the mode of a small block.
    fn mode_cost(&self, neighbours: &Neighbours, mb: &Macroblock, block: usize) -> [u32; 9] {
        let predicted = predicted_mode(&self.picture, neighbours, mb, block);
        let mut costs = [self.lambda().cost(4); 9];
        costs[usize::from(predicted)] = self.lambda().cost(1);
        costs
    }

    /// Predicts the 8x8 luma block whose first 4x4 block is `block`.
    pub(super) fn modes_8x8(
        &mut self,
        address: usize,
        neighbours: &Neighbours,
        usable: &Usable,
        mb: &Macroblock,
        block: usize,
    ) -> Modes<8> {
        let at = self.block_at(address, 0, block);
        let (available, top_right) = usable.of_block(block % 4, block / 4, 2);
        let edge = intra::edge_8x8(&self.target(0, at), available, top_right);
        let mode_cost = self.mode_cost(neighbours, mb, block);
        let source = self.source_at(0, at);
        let mut modes = Modes {
            rows: [[[0; 8]; 8]; 9],
            costs: [u32::MAX; 9],
        };
        for mode in 0..9 {
            if let Ok(rows) = edge.predict(mode as u8) {
                modes.rows[mode] = rows;
                modes.costs[mode] = satd_8x8(source, modes.block(mode), (8, 8)) + mode_cost[mode];
            }
        }
        modes
    }

    /// The same for a 4x4 block.
    pub(super) fn modes_4x4(
        &mut self,
        address: usize,
        neighbours: &Neighbours,
        usable: &Usable,
        mb: &Macroblock,
        block: usize,
    ) -> Modes<4> {
        let at = self.block_at(address, 0, block);
        let (available, top_right) = usable.of_block(block % 4, block / 4, 1);
        let edge = intra::edge_4x4(&self.target(0, at), available, top_right);
        let mode_cost = self.mode_cost(neighbours, mb, block);
        let source = self.source_at(0, at);
        let mut modes = Modes {
            rows: [[[0; 4]; 4]; 9],
            costs: [u32::MAX; 9],
        };
        for some in [0..4, 4..8, 8..9] {
            // Side by side.
            let mut together = [[0; 16]; 4];
            let mut exist = [false; 4];
            for (i, mode) in some.clone().enumerate() {
                if let Ok(rows) = edge.predict(mode as u8) {
                    for (out, row) in together.iter_mut().zip(rows) {
                        out[4 * i..][..4].copy_from_slice(&row);
                    }
                    modes.rows[mode] = rows;
                    exist[i] = true;
                }
            }
            let costs = satd_of_four(source, &together);
            for (i, mode) in some.enumerate().filter(|(i, _)| exist[*i]) {
                modes.costs[mode] = costs[i] + mode_cost[mode];
            }
        }
        modes
    }

    /// A block in `planes`, for intra prediction.
    pub(super) fn target(&mut self, plane: usize, at: usize) -> Target<'_, u8> {
        Target {
            plane: &mut self.planes[plane],
            at,
            stride: self.picture.stride(plane),
            depth: 8,
        }
    }

    /// Codes the luma of an Intra_16x16 macroblock. Also returns how many bits the levels
    /// have, unless they are only rounded.
    pub(super) fn intra_16x16(
        &mut self,
        address: usize,
        usable: &Usable,
        mode: u8,
        quantizer: &Quantizer,
    ) -> (Coded, f32) {
        let (at, stride) = self.picture.origin(address, 0);
        let predicted = intra::predict_16x16(&mut self.target(0, at), mode, usable.whole());
        debug_assert!(predicted.is_ok(), "the mode was tried before");

        let mut coded = Coded::new(self.new_macroblock(Kind::Intra16x16), Shape::Large(0));
        coded.mode_16x16 = mode;
        let (mb, levels) = (&mut coded.macroblock, &mut coded.levels);
        let mut bits = 0.0;
        let chooser = self.chooser(address, quantizer);
        let mut coefficients = [[0; 64]; 4];
        let mut dc = [0; 16];
        for (i, coefficients) in coefficients.iter_mut().enumerate() {
            let blocks = &BLOCK_ORDER[i * 4..][..4];
            let at = self.block_at(address, 0, blocks[0]);
            self.transform(0, at, false, coefficients);
            for (&block, value) in blocks.iter().zip(take_dc(coefficients)) {
                dc[block] = value;
            }
            if quantizer.leaves_nothing(coefficients, false) {
                coefficients.fill(0);
                continue;
            }
            let levels = &mut levels.luma[i];
            if let Some(chooser) = &chooser {
                bits += chooser.luma_ac(mb, i, coefficients, levels);
                *coefficients = quantizer.scale(levels, false);
            } else {
                let counts = quantizer.quantize(coefficients, false, levels);
                for (&block, count) in blocks.iter().zip(counts) {
                    mb.total_coeff[block] = count;
                }
            }
        }
        if let Some(chooser) = chooser {
            bits += chooser.luma_dc(mb, dc, &mut levels.luma_dc);
        } else {
            levels.luma_dc = quantizer.luma_dc(dc);
        }
        // There is only one bit for all of them.
        let has_ac = mb.total_coeff[..16] != [0; 16];
        mb.coded_block_pattern = if has_ac { 15 } else { 0 };
        mb.coded_dc = u8::from(levels.luma_dc != [0; 16]);
        let dc = luma_dc(
            &levels.luma_dc.map(i32::from),
            Scan::new(false),
            &self.input.common.scale.scale_4x4[0],
            self.qp[0],
        );
        for (i, coefficients) in coefficients.iter_mut().enumerate() {
            let blocks = &BLOCK_ORDER[i * 4..][..4];
            let at = self.block_at(address, 0, blocks[0]);
            put_dc(coefficients, [0, 1, 2, 3].map(|block| dc[blocks[block]]));
            if *coefficients != [0; 64] {
                restore(coefficients, false, &mut self.planes[0][at..], stride);
            }
        }
        (coded, bits)
    }

    /// Predicts Cb and Cr of an intra macroblock in the best mode, and returns
    /// which that is.
    pub(super) fn predict_chroma(&mut self, address: usize, usable: &Usable) -> u8 {
        let mut predict = |mode: u8| {
            let mut cost = match mode {
                0 => 0,
                _ => self.lambda().cost(MODE_BITS),
            };
            for plane in 1..3 {
                let (at, _) = self.picture.origin(address, plane);
                let (whole, left) = (usable.whole(), usable.left);
                let target = &mut self.target(plane, at);
                if intra::predict_chroma(target, 8, mode, whole, left).is_err() {
                    return u32::MAX;
                }
                cost += self.difference(plane, at, 8, false);
            }
            cost
        };
        let best = (0..4).min_by_key(|&mode| predict(mode)).unwrap_or(0);
        predict(best);
        best
    }
}
