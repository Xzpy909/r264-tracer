//! Chooses how to code each macroblock, and does so.

use super::cabac::CabacEncoder;
use super::cost::{Block, Lambda, satd, satd_8x8};
use super::quantize::{Quantizer, transform_4x4, transform_8x8};
use super::search::Search;
use super::syntax::{Coded, MacroblockWriter, Shape, predicted_mode};
use crate::inter::{self, Area, Lines, MotionVector};
use crate::intra::{self, Available, Target};
use crate::macroblock::{BLOCK_ORDER, Levels};
use crate::motion::{
    LARGE_PARTITIONS, Partition, SMALL_PARTITIONS, Surroundings, WHOLE, mark_done,
};
use crate::neighbours::{Neighbours, Usable};
use crate::picture::{Kind, Macroblock, Picture};
use crate::scaling::LevelScale;
use crate::shared::View;
use crate::transform::{
    Scan, add_residual_4x4, add_residual_8x8, chroma_dc, luma_dc, scale_4x4, scale_8x8,
};

/// The most bits that a macroblock may have (clause A.3.1), with some room for the
/// end of the slice. An I_PCM macroblock has less.
const MAX_BITS: usize = 3200 - 16;

/// Bits for choosing an Intra_16x16 or chroma prediction mode, roughly.
const MODE_BITS: u32 = 3;

/// A picture to predict from.
#[derive(Clone)]
pub(super) struct Reference {
    pub view: View,
    /// Different for each picture.
    pub id: u32,
}

/// Bits for the type of a macroblock that is a single partition, is in two halves
/// or has 8x8 blocks, roughly.
const SHAPE_BITS: [u32; 4] = [1, 3, 3, 3];

/// The same for the ways to divide an 8x8 block.
const SMALL_SHAPE_BITS: [u32; 4] = [1, 2, 3, 3];

/// Codes the macroblocks of a picture that is a single slice.
pub(super) struct PictureCoder<'a> {
    /// Y, Cb and Cr in whole macroblocks.
    pub source: &'a [Vec<u8>; 3],
    /// The same as the decoder will have it, before deblocking.
    pub planes: [Vec<u8>; 3],
    /// Has the macroblocks that are done. Its planes are not used.
    pub picture: Picture,
    /// Reference list 0. Empty in I slices.
    pub references: &'a [Reference],
    pub cabac: CabacEncoder,
    pub slice: u32,
    /// For luma and chroma.
    pub qp: [u8; 2],
    /// Without scaling lists, these are the same for all planes.
    pub scale: &'a LevelScale,
    /// The limit for the vertical part of motion vectors.
    pub vertical_range: i16,
}

/// The quantizers of a macroblock.
struct Quantizers {
    luma: Quantizer,
    chroma: Quantizer,
}

impl PictureCoder<'_> {
    /// Codes all macroblocks.
    pub fn run(&mut self) {
        let quantizers = [false, true].map(|is_intra| Quantizers {
            luma: Quantizer::new(self.scale, self.qp[0], is_intra),
            chroma: Quantizer::new(self.scale, self.qp[1], is_intra),
        });
        let count = self.picture.macroblocks.len();
        for address in 0..count {
            self.macroblock(address, &quantizers);
            self.cabac.terminate(address + 1 == count);
        }
    }

    fn macroblock(&mut self, address: usize, [for_inter, for_intra]: &[Quantizers; 2]) {
        let neighbours = Neighbours::new(&self.picture, self.slice, address, false);
        let mut best = u32::MAX;
        let mut inter = None;
        let mut skip = None;
        if !self.references.is_empty() {
            let empty = self.new_macroblock(Kind::Inter);
            let around = Surroundings::new(&self.picture, &neighbours, &empty, 0, WHOLE);
            let mut mb = empty;
            self.set_motion(&mut mb, WHOLE, 0, around.skip_vector());
            skip = Some(mb.vectors[0][0]);
            // If nothing is left of the residual where the decoder expects the
            // macroblock anyway, hardly anything can be better.
            let mut coded = self.inter(address, mb, Shape::Large(0), false, for_inter);
            if coded.macroblock.coded_block_pattern == 0 {
                coded.macroblock.kind = Kind::Skipped;
                return self.write(address, &neighbours, coded);
            }
            let (mb, shape, cost) = self.choose_motion(address, &neighbours);
            best = cost;
            inter = Some((mb, shape));
        }

        let usable = Usable::new(&neighbours, |_| true);
        if let Some(mut coded) = self.choose_intra(address, &neighbours, &usable, for_intra, best) {
            coded.macroblock.intra_chroma_mode = self.predict_chroma(address, &usable);
            self.chroma_residual(address, &mut coded, &for_intra.chroma);
            return self.write(address, &neighbours, coded);
        }
        let Some((mb, shape)) = inter else {
            unreachable!("there is always an intra mode");
        };
        let mut coded = self.inter(address, mb, shape, true, for_inter);
        let mb = &mut coded.macroblock;
        if mb.coded_block_pattern == 0
            && shape == Shape::Large(0)
            && mb.ref_idx[0][0] == 0
            && Some(mb.vectors[0][0]) == skip
        {
            mb.kind = Kind::Skipped;
        }
        self.write(address, &neighbours, coded);
    }

    fn set_motion(&self, mb: &mut Macroblock, part: Partition, index: usize, vector: MotionVector) {
        part.fill_8x8(&mut mb.ref_idx[0], index as i8);
        part.fill_8x8(&mut mb.ref_ids[0], self.references[index].id);
        part.fill(&mut mb.vectors[0], vector);
    }

    /// Finds the best way to predict a macroblock from earlier pictures. Returns it
    /// with the cost of luma.
    fn choose_motion(&self, address: usize, neighbours: &Neighbours) -> (Macroblock, Shape, u32) {
        let empty = self.new_macroblock(Kind::Inter);
        let lambda = self.lambda();
        // Where the macroblock at the same place of the last picture came from.
        let last = &self.references[0].view.picture;
        let before = match last.macroblock(address).motion(0, 0) {
            (0.., vector) => Some(vector),
            _ => None,
        };
        let all: Vec<usize> = (0..self.references.len()).collect();
        let mut whole = empty.clone();
        let whole_cost = self.search(
            address, neighbours, &mut whole, WHOLE, 0, false, &all, before,
        ) + lambda.cost(SHAPE_BITS[0]);
        let (index, vector) = whole.motion(0, 0);
        let mut best = (whole, Shape::Large(0), whole_cost);

        // Parts mostly come from the same picture as the whole, or from the last.
        let mut indices = vec![index as usize];
        if index > 0 {
            indices.push(0);
        }
        for shape in [3, 1, 2] {
            let (parts, shape_of) = match shape {
                3 => (
                    [0, 1, 2, 3].map(Partition::of_8x8).to_vec(),
                    Shape::Small([0; 4]),
                ),
                _ => (LARGE_PARTITIONS[shape].to_vec(), Shape::Large(shape)),
            };
            let mut mb = empty.clone();
            let mut bits = SHAPE_BITS[shape];
            if shape == 3 {
                bits += 4 * SMALL_SHAPE_BITS[0];
            }
            let mut cost = lambda.cost(bits);
            let mut done = 0;
            for part in parts {
                let is_half = shape_of.is_half();
                cost += self.search(
                    address,
                    neighbours,
                    &mut mb,
                    part,
                    done,
                    is_half,
                    &indices,
                    Some(vector),
                );
                mark_done(&mut done, part);
                if cost >= best.2 {
                    break;
                }
            }
            if cost < best.2 {
                best = (mb, shape_of, cost);
            }
        }
        if matches!(best.1, Shape::Small(_)) {
            best = self.divide_further(address, neighbours, best.0);
        }
        best
    }

    /// Divides the 8x8 blocks of a macroblock where that helps.
    fn divide_further(
        &self,
        address: usize,
        neighbours: &Neighbours,
        mut mb: Macroblock,
    ) -> (Macroblock, Shape, u32) {
        let lambda = self.lambda();
        let mut total = lambda.cost(SHAPE_BITS[3]);
        let mut shapes = [0; 4];
        let mut done = 0;
        for (i, chosen) in shapes.iter_mut().enumerate() {
            let block = Partition::of_8x8(i);
            let (index, vector) = mb.motion(0, block.block());
            let indices = [index as usize];
            let mut best = None;
            let mut best_cost = u32::MAX;
            for (shape, parts) in SMALL_PARTITIONS.iter().enumerate() {
                let mut candidate = mb.clone();
                let mut done = done;
                let mut cost = lambda.cost(SMALL_SHAPE_BITS[shape]);
                for part in *parts {
                    let part = part.within(block);
                    cost += self.search(
                        address,
                        neighbours,
                        &mut candidate,
                        part,
                        done,
                        false,
                        &indices,
                        Some(vector),
                    );
                    mark_done(&mut done, part);
                }
                if cost < best_cost {
                    best_cost = cost;
                    *chosen = shape;
                    best = Some(candidate);
                }
            }
            if let Some(best) = best {
                mb = best;
            }
            total += best_cost;
            mark_done(&mut done, block);
        }
        (mb, Shape::Small(shapes), total)
    }

    /// Finds the motion of a partition in the pictures with these indices and adds
    /// it to the macroblock. Returns its cost.
    #[allow(clippy::too_many_arguments)]
    fn search(
        &self,
        address: usize,
        neighbours: &Neighbours,
        mb: &mut Macroblock,
        part: Partition,
        done: u16,
        is_half: bool,
        indices: &[usize],
        start: Option<MotionVector>,
    ) -> u32 {
        let around = Surroundings::new(&self.picture, neighbours, mb, done, part);
        let area = self.area(address, part);
        let at = area.y * self.picture.stride(0) + area.x;
        let mut best = (0, MotionVector::default());
        let mut best_cost = u32::MAX;
        for &index in indices {
            let search = Search {
                source: self.source_at(0, at),
                reference: &self.references[index].view,
                area,
                lambda: self.lambda(),
                vertical_range: self.vertical_range,
                predicted: around.prediction(part, index as i8, is_half),
            };
            let (vector, cost) = search.run(around.vectors().chain(start));
            let bits = match self.references.len() {
                1 => 0,
                _ => 2 * (index + 1).ilog2() + 1,
            };
            let cost = cost + self.lambda().cost(bits);
            if cost < best_cost {
                (best, best_cost) = ((index, vector), cost);
            }
        }
        self.set_motion(mb, part, best.0, best.1);
        best_cost
    }

    /// Where a partition is in the picture.
    fn area(&self, address: usize, part: Partition) -> Area {
        let width = self.picture.width_in_mbs;
        Area {
            x: address % width * 16 + part.x * 4,
            y: address / width * 16 + part.y * 4,
            width: part.width * 4,
            height: part.height * 4,
        }
    }

    fn lambda(&self) -> Lambda {
        Lambda::new(self.qp[0])
    }

    fn new_macroblock(&self, kind: Kind) -> Macroblock {
        Macroblock {
            kind,
            qp: self.qp[0] as i8,
            ..Macroblock::new(Some(self.slice))
        }
    }

    fn source_at(&self, plane: usize, at: usize) -> Block<'_> {
        Block {
            samples: &self.source[plane][at..],
            stride: self.picture.stride(plane),
        }
    }

    /// How far the prediction in `planes` is off in a square, with a transform of
    /// 4x4 or of 8x8 blocks.
    fn difference(&self, plane: usize, at: usize, size: usize, transform_8x8: bool) -> u32 {
        let prediction = Block {
            samples: &self.planes[plane][at..],
            stride: self.picture.stride(plane),
        };
        let compare = if transform_8x8 { satd_8x8 } else { satd };
        compare(self.source_at(plane, at), prediction, (size, size))
    }

    /// Writes a macroblock and adds it to the picture.
    fn write(&mut self, address: usize, neighbours: &Neighbours, mut coded: Coded) {
        let is_p = !self.references.is_empty();
        let before = self.cabac.checkpoint();
        let bits_before = self.cabac.bit_count();
        let mut writer = MacroblockWriter {
            cabac: &mut self.cabac,
            picture: &self.picture,
            neighbours,
            is_p,
            references: self.references.len(),
        };
        let is_skipped = coded.macroblock.kind == Kind::Skipped;
        if is_p {
            writer.skip_flag(is_skipped);
        }
        if !is_skipped {
            writer.macroblock(&mut coded);
            if writer.cabac.bit_count() - bits_before > MAX_BITS {
                writer.cabac.go_back(before);
                if is_p {
                    writer.skip_flag(false);
                }
                writer.pcm();
                coded.macroblock = self.pcm(address);
            }
        }
        self.picture.macroblocks[address] = coded.macroblock;
    }

    /// Writes the samples of an I_PCM macroblock.
    fn pcm(&mut self, address: usize) -> Macroblock {
        for plane in 0..3 {
            let (at, stride) = self.picture.origin(address, plane);
            let (width, height) = self.picture.format.macroblock_size(plane);
            let rows = (0..height).map(|y| at + y * stride..at + y * stride + width);
            for row in rows.clone() {
                self.planes[plane][row.clone()].copy_from_slice(&self.source[plane][row]);
            }
            // The encoder starts anew each time, but nothing comes in between.
            let rows = rows.map(|row| &self.source[plane][row]);
            self.cabac.pcm_samples(rows);
        }
        Macroblock {
            kind: Kind::Pcm,
            total_coeff: [16; 48],
            coded_block_pattern: 0x2f,
            coded_dc: 0b111,
            ..Macroblock::new(Some(self.slice))
        }
    }

    /// Codes a macroblock with the motion in `mb`, apart from writing it.
    fn inter(
        &mut self,
        address: usize,
        mut mb: Macroblock,
        shape: Shape,
        allows_8x8: bool,
        quantizers: &Quantizers,
    ) -> Coded {
        let lines = Lines {
            start: 0,
            stride: self.picture.stride(0),
        };
        for part in shape.partitions() {
            let (index, vector) = mb.motion(0, part.block());
            let sources = [
                Some((&self.references[index as usize].view, vector, 0)),
                None,
            ];
            let area = self.area(address, part);
            let format = self.picture.format;
            inter::predict_planes(&mut self.planes, format, lines, area, sources, None);
        }
        // This is for the deblocking filter.
        mb.is_uniform = shape == Shape::Large(0);

        let at = self.block_at(address, 0, 0);
        if allows_8x8 && shape.allows_8x8() {
            mb.transform_8x8 = self.difference(0, at, 16, true) < self.difference(0, at, 16, false);
        }
        let mut coded = Coded {
            macroblock: mb,
            levels: Levels::new(),
            mode_16x16: 0,
            shape,
        };
        for i in 0..4 {
            self.luma_8x8(address, i, &mut coded, &quantizers.luma);
        }
        // The decoder does not hear of the transform without any levels.
        let mb = &mut coded.macroblock;
        mb.transform_8x8 &= mb.coded_block_pattern != 0;
        self.chroma_residual(address, &mut coded, &quantizers.chroma);
        coded
    }

    /// Codes the residual of the 8x8 block number `i`, with either transform.
    fn luma_8x8(&mut self, address: usize, i: usize, coded: &mut Coded, quantizer: &Quantizer) {
        let Coded {
            macroblock: mb,
            levels,
            ..
        } = coded;
        let blocks = &BLOCK_ORDER[i * 4..][..4];
        if !mb.transform_8x8 {
            for (&block, levels) in blocks
                .iter()
                .zip(levels.luma[i * 64..].chunks_exact_mut(16))
            {
                let count = self.luma_block(address, block, levels, quantizer);
                mb.total_coeff[block] = count;
                mb.coded_block_pattern |= u8::from(count > 0) << i;
            }
            return;
        }
        let at = self.block_at(address, 0, blocks[0]);
        let stride = self.picture.stride(0);
        let levels = &mut levels.luma[i * 64..][..64];
        let coefficients = transform_8x8(&self.source[0], &self.planes[0], at, stride);
        let count = quantizer.block_8x8(&coefficients, levels);
        for &block in blocks {
            mb.total_coeff[block] = count;
        }
        if count > 0 {
            mb.coded_block_pattern |= 1 << i;
            let mut block = [0; 64];
            let scale = &self.scale.scale_8x8[0];
            scale_8x8(levels, Scan::new(false), scale, self.qp[0], &mut block);
            add_residual_8x8(&mut block, &mut self.planes[0], at, stride, 8);
        }
    }

    /// Index of a 4x4 block in a plane, given its raster position in the
    /// macroblock.
    fn block_at(&self, address: usize, plane: usize, block: usize) -> usize {
        let (at, stride) = self.picture.origin(address, plane);
        let columns = if plane == 0 { 4 } else { 2 };
        at + block / columns * 4 * stride + block % columns * 4
    }

    /// Codes the residual of a luma block and adds it to the prediction. Returns
    /// the number of levels.
    fn luma_block(
        &mut self,
        address: usize,
        block: usize,
        levels: &mut [i32],
        quantizer: &Quantizer,
    ) -> u8 {
        let at = self.block_at(address, 0, block);
        let stride = self.picture.stride(0);
        let coefficients = transform_4x4(&self.source[0], &self.planes[0], at, stride);
        let count = quantizer.block(&coefficients, levels);
        if count > 0 {
            self.add_block(0, at, levels, None);
        }
        count
    }

    /// Adds a residual to the prediction as the decoder does it. `levels` are
    /// without the DC level if there is a coefficient for it.
    fn add_block(&mut self, plane: usize, at: usize, levels: &[i32], dc: Option<i32>) {
        let qp = self.qp[usize::from(plane > 0)];
        let stride = self.picture.stride(plane);
        let mut block = [0; 16];
        let first = usize::from(dc.is_some());
        let scale = &self.scale.scale_4x4[0];
        scale_4x4(levels, first, Scan::new(false), scale, qp, &mut block);
        if let Some(dc) = dc {
            block[0] = dc;
        }
        add_residual_4x4(&mut block, &mut self.planes[plane], at, stride, 8);
    }

    /// Codes the residual of Cb and Cr and adds it to the prediction.
    fn chroma_residual(&mut self, address: usize, coded: &mut Coded, quantizer: &Quantizer) {
        let Coded {
            macroblock: mb,
            levels,
            ..
        } = coded;
        let stride = self.picture.stride(1);
        let mut has_ac = false;
        for component in 0..2 {
            let plane = 1 + component;
            let mut dc = [0; 4];
            for (block, dc) in dc.iter_mut().enumerate() {
                let at = self.block_at(address, plane, block);
                let coefficients =
                    transform_4x4(&self.source[plane], &self.planes[plane], at, stride);
                *dc = coefficients[0];
                let levels = &mut levels.chroma_ac[component][block][..15];
                let count = quantizer.block(&coefficients, levels);
                mb.total_coeff[16 * plane + block] = count;
                has_ac |= count > 0;
            }
            let dc_levels = quantizer.chroma_dc(dc);
            levels.chroma_dc[component][..4].copy_from_slice(&dc_levels);
            mb.coded_dc |= u8::from(dc_levels != [0; 4]) << plane;
            let dc = chroma_dc(&dc_levels, &self.scale.scale_4x4[0], self.qp[1]);
            for (block, dc) in dc.into_iter().enumerate() {
                if dc != 0 || mb.total_coeff[16 * plane + block] > 0 {
                    let at = self.block_at(address, plane, block);
                    let levels = &levels.chroma_ac[component][block][..15];
                    self.add_block(plane, at, levels, Some(dc));
                }
            }
        }
        let pattern = match (has_ac, mb.coded_dc >> 1) {
            (true, _) => 2,
            (_, 0) => 0,
            _ => 1,
        };
        mb.coded_block_pattern |= pattern << 4;
    }

    /// Codes the luma of an intra macroblock in the best way, apart from writing it.
    /// Returns `None` if that costs more than `limit`.
    fn choose_intra(
        &mut self,
        address: usize,
        neighbours: &Neighbours,
        usable: &Usable,
        quantizers: &Quantizers,
        limit: u32,
    ) -> Option<Coded> {
        let (at, stride) = self.picture.origin(address, 0);
        let mut best_mode = (0, u32::MAX);
        for mode in 0..4 {
            let mut target = Target {
                plane: &mut self.planes[0],
                at,
                stride,
                depth: 8,
            };
            if intra::predict_16x16(&mut target, mode, usable.whole()).is_err() {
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
        let mut best = None;
        let mut best_cost = limit.min(best_mode.1);
        for kind in [Kind::Intra8x8, Kind::Intra4x4] {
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

    /// Codes the luma of an Intra_4x4 or Intra_8x8 macroblock, apart from writing it,
    /// and returns it with its cost. Gives up when that reaches `limit`.
    fn small_intra(
        &mut self,
        address: usize,
        neighbours: &Neighbours,
        usable: &Usable,
        quantizers: &Quantizers,
        kind: Kind,
        limit: u32,
    ) -> Option<(Coded, u32)> {
        let lambda = self.lambda();
        let is_8x8 = kind == Kind::Intra8x8;
        // In units of 4x4 blocks.
        let size = if is_8x8 { 2 } else { 1 };
        let mut coded = Coded {
            macroblock: self.new_macroblock(kind),
            levels: Levels::new(),
            mode_16x16: 0,
            shape: Shape::Large(0),
        };
        coded.macroblock.transform_8x8 = is_8x8;
        let mut total = 0;
        for i in (0..16).step_by(size * size) {
            let block = BLOCK_ORDER[i];
            let at = self.block_at(address, 0, block);
            let (available, top_right) = usable.of_block(block % 4, block / 4, size);
            let mb = &coded.macroblock;
            let predicted = predicted_mode(&self.picture, neighbours, mb, block);
            let mut best = (2, u32::MAX);
            for mode in 0..9 {
                if !self.predict_small(at, is_8x8, mode, available, top_right) {
                    continue;
                }
                let bits = if mode == predicted { 1 } else { 4 };
                let cost = self.difference(0, at, 4 * size, is_8x8) + lambda.cost(bits);
                if cost < best.1 {
                    best = (mode, cost);
                }
            }
            total += best.1;
            if total >= limit {
                return None;
            }
            self.predict_small(at, is_8x8, best.0, available, top_right);
            let mb = &mut coded.macroblock;
            if is_8x8 {
                for &block in &BLOCK_ORDER[i..i + 4] {
                    mb.intra_modes[block] = best.0;
                }
                self.luma_8x8(address, i / 4, &mut coded, &quantizers.luma);
            } else {
                mb.intra_modes[block] = best.0;
                let levels = &mut coded.levels.luma[i * 16..][..16];
                let count = self.luma_block(address, block, levels, &quantizers.luma);
                mb.total_coeff[block] = count;
                mb.coded_block_pattern |= u8::from(count > 0) << (i / 4);
            }
        }
        Some((coded, total))
    }

    /// Predicts a 4x4 or 8x8 luma block. Returns whether the samples for the mode are
    /// there.
    fn predict_small(
        &mut self,
        at: usize,
        is_8x8: bool,
        mode: u8,
        available: Available,
        top_right: bool,
    ) -> bool {
        let mut target = Target {
            plane: &mut self.planes[0],
            at,
            stride: self.picture.stride(0),
            depth: 8,
        };
        let predict = if is_8x8 {
            intra::predict_8x8
        } else {
            intra::predict_4x4
        };
        predict(&mut target, mode, available, top_right).is_ok()
    }

    /// Codes the luma of an Intra_16x16 macroblock, apart from writing it.
    fn intra_16x16(
        &mut self,
        address: usize,
        usable: &Usable,
        mode: u8,
        quantizers: &Quantizers,
    ) -> Coded {
        let (at, stride) = self.picture.origin(address, 0);
        let mut target = Target {
            plane: &mut self.planes[0],
            at,
            stride,
            depth: 8,
        };
        let predicted = intra::predict_16x16(&mut target, mode, usable.whole());
        debug_assert!(predicted.is_ok(), "the mode was tried before");

        let mut mb = self.new_macroblock(Kind::Intra16x16);
        let mut levels = Levels::new();
        let mut dc = [0; 16];
        for (i, block) in BLOCK_ORDER.into_iter().enumerate() {
            let at = self.block_at(address, 0, block);
            let coefficients = transform_4x4(&self.source[0], &self.planes[0], at, stride);
            dc[block] = coefficients[0];
            let levels = &mut levels.luma[i * 16..][..15];
            mb.total_coeff[block] = quantizers.luma.block(&coefficients, levels);
        }
        // There is only one bit for all of them.
        if mb.total_coeff[..16] != [0; 16] {
            mb.coded_block_pattern = 15;
        }
        levels.luma_dc = quantizers.luma.luma_dc(dc);
        mb.coded_dc = u8::from(levels.luma_dc != [0; 16]);
        let dc = luma_dc(
            &levels.luma_dc,
            Scan::new(false),
            &self.scale.scale_4x4[0],
            self.qp[0],
        );
        for (i, block) in BLOCK_ORDER.into_iter().enumerate() {
            if dc[block] != 0 || mb.total_coeff[block] > 0 {
                let at = self.block_at(address, 0, block);
                self.add_block(0, at, &levels.luma[i * 16..][..15], Some(dc[block]));
            }
        }
        Coded {
            macroblock: mb,
            levels,
            mode_16x16: mode,
            shape: Shape::Large(0),
        }
    }

    /// Predicts Cb and Cr of an intra macroblock in the best mode, and returns
    /// which that is.
    fn predict_chroma(&mut self, address: usize, usable: &Usable) -> u8 {
        let mut predict = |mode: u8| {
            let mut cost = match mode {
                0 => 0,
                _ => self.lambda().cost(MODE_BITS),
            };
            for plane in 1..3 {
                let (at, stride) = self.picture.origin(address, plane);
                let mut target = Target {
                    plane: &mut self.planes[plane],
                    at,
                    stride,
                    depth: 8,
                };
                let (whole, left) = (usable.whole(), usable.left);
                if intra::predict_chroma(&mut target, 8, mode, whole, left).is_err() {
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
