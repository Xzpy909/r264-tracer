//! Chooses how to code each macroblock, and does so.

use super::cabac::CabacEncoder;
use super::cost::{Block, Lambda, satd};
use super::quantize::{Quantizer, transform_4x4};
use super::search::Search;
use super::syntax::{Coded, MacroblockWriter, predicted_mode};
use crate::inter::{self, Area, Lines, MotionVector};
use crate::intra::{self, Available, Target};
use crate::macroblock::{BLOCK_ORDER, Levels};
use crate::motion::WholeMotion;
use crate::neighbours::{Neighbours, Usable};
use crate::picture::{Kind, Macroblock, Picture};
use crate::scaling::Scale4x4;
use crate::shared::View;
use crate::transform::{Scan, add_residual_4x4, chroma_dc, luma_dc, scale_4x4};

/// The most bits that a macroblock may have (clause A.3.1), with some room for the
/// end of the slice. An I_PCM macroblock has less.
const MAX_BITS: usize = 3200 - 16;

/// Bits for choosing an Intra_16x16 or chroma prediction mode, roughly.
const MODE_BITS: u32 = 3;

/// Codes the macroblocks of a picture that is a single slice.
pub(super) struct PictureCoder<'a> {
    /// Y, Cb and Cr in whole macroblocks.
    pub source: &'a [Vec<u8>; 3],
    /// The same as the decoder will have it, before deblocking.
    pub planes: [Vec<u8>; 3],
    /// Has the macroblocks that are done. Its planes are not used.
    pub picture: Picture,
    /// `None` in I slices.
    pub reference: Option<&'a View>,
    pub cabac: CabacEncoder,
    pub slice: u32,
    /// For luma and chroma.
    pub qp: [u8; 2],
    /// Without scaling lists, this is the same for all planes.
    pub scale: &'a Scale4x4,
    /// The limit for the vertical part of motion vectors.
    pub vertical_range: i16,
}

/// The quantizers of a macroblock.
struct Quantizers {
    luma: Quantizer,
    chroma: Quantizer,
}

/// What an intra macroblock is going to be like.
enum Intra {
    Luma4x4(Box<(Macroblock, Levels)>),
    /// With the prediction mode.
    Luma16x16(u8),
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
        if let Some(reference) = self.reference {
            let motion = WholeMotion::new(&self.picture, &neighbours);
            // If nothing is left of the residual where the decoder expects the
            // macroblock anyway, hardly anything can be better.
            let (mut mb, levels) = self.inter(address, reference, motion.skip, for_inter);
            if mb.coded_block_pattern == 0 {
                mb.kind = Kind::Skipped;
                return self.write(address, &neighbours, mb, &levels, 0, motion.skip);
            }
            let (x, y) = self.place(address);
            let search = Search {
                source: self.source_at(0, self.picture.origin(address, 0).0),
                reference,
                x,
                y,
                lambda: self.lambda(),
                vertical_range: self.vertical_range,
                motion: &motion,
            };
            // Where the macroblock at the same place of the last picture came from.
            let before = match reference.picture.macroblock(address).motion(0, 0) {
                (0.., vector) => Some(vector),
                _ => None,
            };
            let (vector, cost) = search.run(before);
            best = cost;
            inter = Some((reference, motion, vector));
        }

        let usable = Usable::new(&neighbours, |_| true);
        if let Some(intra) = self.choose_intra(address, &neighbours, &usable, for_intra, best) {
            let mut mode_16x16 = 0;
            let (mut mb, mut levels) = match intra {
                Intra::Luma4x4(coded) => *coded,
                Intra::Luma16x16(mode) => {
                    mode_16x16 = mode;
                    self.intra_16x16(address, &usable, mode, for_intra)
                }
            };
            mb.intra_chroma_mode = self.predict_chroma(address, &usable);
            self.chroma_residual(address, &mut mb, &mut levels, &for_intra.chroma);
            let none = MotionVector::default();
            return self.write(address, &neighbours, mb, &levels, mode_16x16, none);
        }
        let Some((reference, motion, vector)) = inter else {
            unreachable!("there is always an intra mode");
        };
        let (mut mb, levels) = self.inter(address, reference, vector, for_inter);
        if mb.coded_block_pattern == 0 && vector == motion.skip {
            mb.kind = Kind::Skipped;
        }
        self.write(address, &neighbours, mb, &levels, 0, motion.predicted);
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

    /// The first luma sample of a macroblock.
    fn place(&self, address: usize) -> (usize, usize) {
        let width = self.picture.width_in_mbs;
        (address % width * 16, address / width * 16)
    }

    fn source_at(&self, plane: usize, at: usize) -> Block<'_> {
        Block {
            samples: &self.source[plane][at..],
            stride: self.picture.stride(plane),
        }
    }

    /// How far the prediction in `planes` is off.
    fn difference(&self, plane: usize, at: usize, size: usize) -> u32 {
        let prediction = Block {
            samples: &self.planes[plane][at..],
            stride: self.picture.stride(plane),
        };
        satd(self.source_at(plane, at), prediction, (size, size))
    }

    /// Writes a macroblock and adds it to the picture. `predicted` is what the
    /// vector of an inter macroblock is coded relative to.
    fn write(
        &mut self,
        address: usize,
        neighbours: &Neighbours,
        mut mb: Macroblock,
        levels: &Levels,
        mode_16x16: u8,
        predicted: MotionVector,
    ) {
        let is_p = self.reference.is_some();
        let before = self.cabac.checkpoint();
        let bits_before = self.cabac.bit_count();
        let mut writer = MacroblockWriter {
            cabac: &mut self.cabac,
            picture: &self.picture,
            neighbours,
            is_p,
        };
        if is_p {
            writer.skip_flag(mb.kind == Kind::Skipped);
        }
        if mb.kind != Kind::Skipped {
            let mut vector_difference = MotionVector::default();
            if mb.kind == Kind::Inter {
                let vector = mb.vectors[0][0];
                vector_difference = MotionVector {
                    x: vector.x - predicted.x,
                    y: vector.y - predicted.y,
                };
                let sizes = [vector_difference.x, vector_difference.y];
                mb.vector_differences[0] = [sizes.map(|d| d.unsigned_abs().min(255) as u8); 16];
            }
            writer.macroblock(&Coded {
                macroblock: &mb,
                levels,
                mode_16x16,
                vector_difference,
            });
            if writer.cabac.bit_count() - bits_before > MAX_BITS {
                writer.cabac.go_back(before);
                if is_p {
                    writer.skip_flag(false);
                }
                writer.pcm();
                mb = self.pcm(address);
            }
        }
        self.picture.macroblocks[address] = mb;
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

    /// Codes a macroblock that is predicted from `reference`, apart from writing
    /// it.
    fn inter(
        &mut self,
        address: usize,
        reference: &View,
        vector: MotionVector,
        quantizers: &Quantizers,
    ) -> (Macroblock, Levels) {
        let (x, y) = self.place(address);
        let lines = Lines {
            start: 0,
            stride: self.picture.stride(0),
        };
        let area = Area {
            x,
            y,
            width: 16,
            height: 16,
        };
        let sources = [Some((reference, vector, 0)), None];
        let format = self.picture.format;
        inter::predict_planes(&mut self.planes, format, lines, area, sources, None);

        let mut mb = self.new_macroblock(Kind::Inter);
        mb.ref_idx[0] = [0; 4];
        mb.vectors[0] = [vector; 16];
        mb.is_uniform = true;
        let mut levels = Levels::new();
        for (i, block) in BLOCK_ORDER.into_iter().enumerate() {
            let levels = &mut levels.luma[i * 16..][..16];
            let count = self.luma_block(address, block, levels, &quantizers.luma);
            mb.total_coeff[block] = count;
            mb.coded_block_pattern |= u8::from(count > 0) << (i / 4);
        }
        self.chroma_residual(address, &mut mb, &mut levels, &quantizers.chroma);
        (mb, levels)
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
        scale_4x4(levels, first, Scan::new(false), self.scale, qp, &mut block);
        if let Some(dc) = dc {
            block[0] = dc;
        }
        add_residual_4x4(&mut block, &mut self.planes[plane], at, stride, 8);
    }

    /// Codes the residual of Cb and Cr and adds it to the prediction.
    fn chroma_residual(
        &mut self,
        address: usize,
        mb: &mut Macroblock,
        levels: &mut Levels,
        quantizer: &Quantizer,
    ) {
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
            let dc = chroma_dc(&dc_levels, self.scale, self.qp[1]);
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

    /// Finds the best intra prediction of luma. Returns `None` if none costs less
    /// than `limit`.
    fn choose_intra(
        &mut self,
        address: usize,
        neighbours: &Neighbours,
        usable: &Usable,
        quantizers: &Quantizers,
        limit: u32,
    ) -> Option<Intra> {
        let (at, stride) = self.picture.origin(address, 0);
        let mut best = (0, u32::MAX);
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
            let cost = self.difference(0, at, 16) + self.lambda().cost(MODE_BITS);
            if cost < best.1 {
                best = (mode, cost);
            }
        }
        // Small blocks can only be so much better.
        if best.1 / 2 > limit {
            return None;
        }
        let limit_4x4 = limit.min(best.1);
        if let Some(coded) = self.intra_4x4(address, neighbours, usable, quantizers, limit_4x4) {
            return Some(Intra::Luma4x4(coded));
        }
        (best.1 < limit).then_some(Intra::Luma16x16(best.0))
    }

    /// Codes the luma of an Intra_4x4 macroblock, apart from writing it. Gives up
    /// when it costs more than `limit`.
    fn intra_4x4(
        &mut self,
        address: usize,
        neighbours: &Neighbours,
        usable: &Usable,
        quantizers: &Quantizers,
        limit: u32,
    ) -> Option<Box<(Macroblock, Levels)>> {
        let lambda = self.lambda();
        let mut coded = Box::new((self.new_macroblock(Kind::Intra4x4), Levels::new()));
        let (mb, levels) = &mut *coded;
        let mut total = 0;
        for (i, block) in BLOCK_ORDER.into_iter().enumerate() {
            let at = self.block_at(address, 0, block);
            let (available, top_right) = usable.of_block(block % 4, block / 4, 1);
            let predicted = predicted_mode(&self.picture, neighbours, mb, block);
            let mut best = (2, u32::MAX);
            for mode in 0..9 {
                if !self.predict_4x4(at, mode, available, top_right) {
                    continue;
                }
                let bits = if mode == predicted { 1 } else { 4 };
                let cost = self.difference(0, at, 4) + lambda.cost(bits);
                if cost < best.1 {
                    best = (mode, cost);
                }
            }
            total += best.1;
            if total >= limit {
                return None;
            }
            self.predict_4x4(at, best.0, available, top_right);
            mb.intra_modes[block] = best.0;
            let levels = &mut levels.luma[i * 16..][..16];
            let count = self.luma_block(address, block, levels, &quantizers.luma);
            mb.total_coeff[block] = count;
            mb.coded_block_pattern |= u8::from(count > 0) << (i / 4);
        }
        Some(coded)
    }

    /// Predicts a 4x4 luma block. Returns whether the samples for the mode are
    /// there.
    fn predict_4x4(&mut self, at: usize, mode: u8, available: Available, top_right: bool) -> bool {
        let mut target = Target {
            plane: &mut self.planes[0],
            at,
            stride: self.picture.stride(0),
            depth: 8,
        };
        intra::predict_4x4(&mut target, mode, available, top_right).is_ok()
    }

    /// Codes the luma of an Intra_16x16 macroblock, apart from writing it.
    fn intra_16x16(
        &mut self,
        address: usize,
        usable: &Usable,
        mode: u8,
        quantizers: &Quantizers,
    ) -> (Macroblock, Levels) {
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
        let dc = luma_dc(&levels.luma_dc, Scan::new(false), self.scale, self.qp[0]);
        for (i, block) in BLOCK_ORDER.into_iter().enumerate() {
            if dc[block] != 0 || mb.total_coeff[block] > 0 {
                let at = self.block_at(address, 0, block);
                self.add_block(0, at, &levels.luma[i * 16..][..15], Some(dc[block]));
            }
        }
        (mb, levels)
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
                cost += self.difference(plane, at, 8);
            }
            cost
        };
        let best = (0..4).min_by_key(|&mode| predict(mode)).unwrap_or(0);
        predict(best);
        best
    }
}
