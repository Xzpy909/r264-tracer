//! Intra macroblocks.

use super::RowCoder;
use super::residual::{Quantizers, put_dc, take_dc};
use crate::encoder::cost::{Block, satd_8x8, satd_of_four};
use crate::encoder::syntax::{Coded, Shape, predicted_mode};
use crate::encoder::transform::restore;
use crate::intra::{self, Available, Target};
use crate::macroblock::BLOCK_ORDER;
use crate::neighbours::{Neighbours, Usable};
use crate::picture::Kind;
use crate::slice::SliceType;
use crate::transform::{Scan, luma_dc};

/// Bits for choosing an Intra_16x16 or chroma prediction mode, roughly.
const MODE_BITS: u32 = 3;

/// Bits that an intra macroblock has more than others in P and B slices. This and the next
/// one were found by comparing sizes at the same SSIMULACRA2 and Butteraugli scores.
const INTRA_BITS: u32 = 8;

/// Bits for telling where the levels of sixteen blocks are, and not only of four.
const INTRA_4X4_BITS: u32 = 36;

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
        let mut best_mode = (0, u32::MAX);
        for mode in 0..4 {
            if intra::predict_16x16(&mut self.target(0, at), mode, usable.whole()).is_err() {
                continue;
            }
            let cost = self.difference(0, at, 16, false) + self.lambda().cost(MODE_BITS);
            if cost < best_mode.1 {
                best_mode = (mode, cost);
            }
        }
        // Small blocks can only be so much better.
        if best_mode.1 / 2 > limit {
            return None;
        }
        let is_i = self.input.context.slice_type == SliceType::I;
        if !is_i {
            best_mode.1 += self.lambda().cost(INTRA_BITS);
        }
        let mut best = None;
        let mut best_cost = limit.min(best_mode.1);
        let kinds = [Kind::Intra8x8, Kind::Intra4x4];
        for &kind in &kinds[usize::from(!self.input.has_8x8)..] {
            if kind == Kind::Intra4x4 && !is_i && !self.input.effort.has_intra_4x4 {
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
        (best_mode.1 < limit).then(|| self.intra_16x16(address, usable, best_mode.0, quantizers))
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
            let (available, top_right) = usable.of_block(block % 4, block / 4, size);
            let mb = &coded.macroblock;
            let predicted = predicted_mode(&self.picture, neighbours, mb, block);
            let bits = |mode: u8| lambda.cost(if mode == predicted { 1 } else { 4 });
            let (mode, cost) = if is_8x8 {
                self.predict_8x8(at, available, top_right, bits)
            } else {
                self.predict_4x4(at, available, top_right, bits)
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

    /// Predicts an 8x8 luma block in the best mode. Returns which that is, and its cost.
    /// `bits` gives the cost of telling the mode.
    fn predict_8x8(
        &mut self,
        at: usize,
        available: Available,
        top_right: bool,
        bits: impl Fn(u8) -> u32,
    ) -> (u8, u32) {
        let edge = intra::edge_8x8(&self.target(0, at), available, top_right);
        let source = self.source_at(0, at);
        let mut best = (0, u32::MAX);
        let mut best_rows = [[0; 8]; 8];
        for mode in 0..9 {
            let Ok(rows) = edge.predict(mode) else {
                continue;
            };
            let prediction = Block {
                samples: rows.as_flattened(),
                stride: 8,
            };
            let cost = satd_8x8(source, prediction, (8, 8)) + bits(mode);
            if cost < best.1 {
                best = (mode, cost);
                best_rows = rows;
            }
        }
        self.target(0, at).put(&best_rows);
        best
    }

    /// The same for a 4x4 block.
    fn predict_4x4(
        &mut self,
        at: usize,
        available: Available,
        top_right: bool,
        bits: impl Fn(u8) -> u32,
    ) -> (u8, u32) {
        let edge = intra::edge_4x4(&self.target(0, at), available, top_right);
        let source = self.source_at(0, at);
        let mut best = (0, u32::MAX);
        let mut best_rows = [[0; 4]; 4];
        for modes in [0..4, 4..8, 8..9] {
            let mut predictions = [None; 4];
            let mut rows = [[0; 16]; 4];
            for (i, mode) in modes.clone().enumerate() {
                let Ok(prediction) = edge.predict(mode) else {
                    continue;
                };
                for (row, part) in rows.iter_mut().zip(prediction) {
                    row[4 * i..][..4].copy_from_slice(&part);
                }
                predictions[i] = Some(prediction);
            }
            let costs = satd_of_four(source, &rows);
            for (i, mode) in modes.enumerate() {
                let (Some(rows), cost) = (predictions[i], costs[i] + bits(mode)) else {
                    continue;
                };
                if cost < best.1 {
                    best = (mode, cost);
                    best_rows = rows;
                }
            }
        }
        self.target(0, at).put(&best_rows);
        best
    }

    /// A block in `planes`, for intra prediction.
    fn target(&mut self, plane: usize, at: usize) -> Target<'_, u8> {
        Target {
            plane: &mut self.planes[plane],
            at,
            stride: self.picture.stride(plane),
            depth: 8,
        }
    }

    /// Codes the luma of an Intra_16x16 macroblock.
    fn intra_16x16(
        &mut self,
        address: usize,
        usable: &Usable,
        mode: u8,
        quantizers: Quantizers,
    ) -> Coded {
        let (at, stride) = self.picture.origin(address, 0);
        let predicted = intra::predict_16x16(&mut self.target(0, at), mode, usable.whole());
        debug_assert!(predicted.is_ok(), "the mode was tried before");

        let mut coded = Coded::new(self.new_macroblock(Kind::Intra16x16), Shape::Large(0));
        coded.mode_16x16 = mode;
        let (mb, levels) = (&mut coded.macroblock, &mut coded.levels);
        let mut coefficients = [[0; 64]; 4];
        let mut dc = [0; 16];
        for (i, coefficients) in coefficients.iter_mut().enumerate() {
            let blocks = &BLOCK_ORDER[i * 4..][..4];
            let at = self.block_at(address, 0, blocks[0]);
            self.transform(0, at, false, coefficients);
            for (&block, value) in blocks.iter().zip(take_dc(coefficients)) {
                dc[block] = value;
            }
            if quantizers.luma.leaves_nothing(coefficients, false) {
                coefficients.fill(0);
                continue;
            }
            let levels = &mut levels.luma[i];
            let counts = quantizers.luma.quantize(coefficients, false, levels);
            for (&block, count) in blocks.iter().zip(counts) {
                mb.total_coeff[block] = count;
            }
            // There is only one bit for all of them.
            mb.coded_block_pattern = 15;
        }
        levels.luma_dc = quantizers.luma.luma_dc(dc);
        mb.coded_dc = u8::from(levels.luma_dc != [0; 16]);
        let dc = luma_dc(
            &levels.luma_dc.map(i32::from),
            Scan::new(false),
            &self.input.scale.scale_4x4[0],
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
        coded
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
