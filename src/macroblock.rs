//! Slice data and macroblocks (clause 7.3.4 and 7.3.5).

use crate::bits::BitReader;
use crate::cabac::{self, Cabac, Contexts};
use crate::error::{Error, Result};
use crate::intra::{self, Available, Target};
use crate::picture::{Kind, Macroblock, Picture};
use crate::pps::Pps;
use crate::slice::{SliceHeader, SliceType};
use crate::slice_context::SliceContext;
use crate::syntax::{Entropy, ResidualBlock};
use crate::transform::{add_residual_4x4, chroma_dc, chroma_qp, luma_dc, scale_4x4};

/// Raster position of each luma 4x4 block in decoding order (Figure 6-10).
const BLOCK_ORDER: [usize; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];

/// Decodes the macroblocks of a slice into `picture`.
///
/// Macroblocks decoded before an error stay in the picture.
pub(crate) fn decode_slice(
    picture: &mut Picture,
    header: &SliceHeader,
    pps: &Pps,
    context: &SliceContext,
    reader: BitReader,
) -> Result<()> {
    let slice = picture.add_slice(header, pps);
    let qp = header.slice_qp as u8;
    let entropy = if pps.entropy_coding_mode_flag {
        Entropy::Cabac(Cabac::new(reader, slice_contexts(header))?)
    } else {
        Entropy::Cavlc(reader)
    };
    let mut decoder = SliceDecoder::new(picture, slice, context, entropy, qp);
    let mut address = header.first_mb_in_slice as usize;
    while decoder.next_macroblocks(&mut address)? {}
    Ok(())
}

/// The initial CABAC contexts of a slice.
pub(crate) fn slice_contexts(header: &SliceHeader) -> Contexts {
    let table = match header.slice_type {
        SliceType::I | SliceType::Si => 0,
        _ => 1 + usize::from(header.cabac_init_idc),
    };
    cabac::initial_contexts(table, header.slice_qp as u8)
}

pub(crate) struct SliceDecoder<'a> {
    pub picture: &'a mut Picture,
    slice: u32,
    pub context: &'a SliceContext,
    pub entropy: Entropy<'a>,
    /// `QPY` of the previous macroblock.
    pub qp: u8,
    /// Whether the previous macroblock had an `mb_qp_delta` other than 0.
    pub previous_qp_changed: bool,
}

/// Addresses of the neighbouring macroblocks that belong to the same slice
/// (clause 6.4.9): left, above, above right and above left.
#[derive(Clone, Copy)]
pub(crate) struct Neighbours {
    pub a: Option<usize>,
    pub b: Option<usize>,
    pub c: Option<usize>,
    pub d: Option<usize>,
}

/// Transform coefficient levels of a macroblock in scanning order.
struct Levels {
    /// Luma DC of Intra_16x16 macroblocks.
    luma_dc: [i32; 16],
    /// For each luma block in raster order. Intra_16x16 blocks have 15 levels.
    luma: [[i32; 16]; 16],
    chroma_dc: [[i32; 4]; 2],
    /// 15 levels for each block of Cb, then of Cr.
    chroma_ac: [[i32; 16]; 8],
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LumaMode {
    Intra4x4,
    Intra16x16(u8),
    Inter,
}

impl<'a> SliceDecoder<'a> {
    /// Starts at the first macroblock of slice number `slice`, with `entropy`
    /// at the slice data and `qp` from the slice header.
    pub fn new(
        picture: &'a mut Picture,
        slice: u32,
        context: &'a SliceContext,
        entropy: Entropy<'a>,
        qp: u8,
    ) -> Self {
        SliceDecoder {
            picture,
            slice,
            context,
            entropy,
            qp,
            previous_qp_changed: false,
        }
    }

    /// Decodes the next macroblock, after any skipped ones that share a
    /// `mb_skip_run` with it. Returns whether the slice goes on after it.
    fn next_macroblocks(&mut self, address: &mut usize) -> Result<bool> {
        let has_skipped = self.context.slice_type != SliceType::I;
        if let Entropy::Cavlc(reader) = &mut self.entropy {
            if has_skipped {
                let run = reader.ue()?;
                let is_end = run > 0 && !reader.more_rbsp_data();
                for _ in 0..run {
                    self.decode_at(*address, SliceDecoder::skipped_macroblock)?;
                    *address += 1;
                }
                if is_end {
                    return Ok(false);
                }
            }
            self.decode_at(*address, SliceDecoder::macroblock)?;
        } else {
            self.decode_at(*address, SliceDecoder::cabac_macroblock)?;
        }
        *address += 1;
        Ok(match &mut self.entropy {
            Entropy::Cavlc(reader) => reader.more_rbsp_data(),
            Entropy::Cabac(cabac) => !cabac.terminate(),
        })
    }

    fn neighbours(&self, address: usize) -> Neighbours {
        let width = self.picture.width_in_mbs;
        let x = address % width;
        let find = |inside: bool, distance: usize| {
            let other = address.checked_sub(distance).filter(|_| inside)?;
            (self.picture.macroblocks[other].slice == Some(self.slice)).then_some(other)
        };
        Neighbours {
            a: find(x > 0, 1),
            b: find(true, width),
            c: find(x + 1 < width, width - 1),
            d: find(x > 0, width + 1),
        }
    }

    /// Those of the neighbours that intra prediction may use samples of.
    fn intra_neighbours(&self, neighbours: &Neighbours) -> Neighbours {
        let usable = |neighbour: Option<usize>| {
            neighbour.filter(|&address| {
                !self.context.constrained_intra_pred || self.picture.macroblocks[address].is_intra()
            })
        };
        Neighbours {
            a: usable(neighbours.a),
            b: usable(neighbours.b),
            c: usable(neighbours.c),
            d: usable(neighbours.d),
        }
    }

    /// Decodes a macroblock with `decode` and stores it.
    pub fn decode_at(
        &mut self,
        address: usize,
        decode: impl FnOnce(&mut Self, usize) -> Result<Macroblock>,
    ) -> Result<()> {
        match self.picture.macroblocks.get(address) {
            None => return Err(Error::Invalid("macroblock address")),
            Some(mb) if mb.slice.is_some() => {
                return Err(Error::Invalid("macroblock coded twice"));
            }
            Some(_) => {}
        }
        let result = decode(self, address).and_then(|macroblock| match &self.entropy {
            Entropy::Cabac(cabac) if cabac.is_overrun() => Err(Error::UnexpectedEnd),
            _ => Ok(macroblock),
        });
        match result {
            Ok(macroblock) => {
                // Only a complete macroblock counts as decoded.
                self.picture.macroblocks[address] = macroblock;
                Ok(())
            }
            Err(error) => {
                // Part of it may have been drawn already.
                self.picture.blank(address);
                Err(error)
            }
        }
    }

    /// Reconstructs a P_Skip or B_Skip macroblock.
    pub fn skipped_macroblock(&mut self, address: usize) -> Result<Macroblock> {
        let neighbours = self.neighbours(address);
        let mut current = Macroblock::new(Some(self.slice));
        current.kind = Kind::Skipped;
        current.qp = self.qp;
        self.previous_qp_changed = false;
        self.skip_prediction(address, &neighbours, &mut current)?;
        Ok(current)
    }

    /// Any macroblock of a slice with CABAC, where each can have a skip flag.
    pub fn cabac_macroblock(&mut self, address: usize) -> Result<Macroblock> {
        let can_skip = self.context.slice_type != SliceType::I;
        if can_skip && self.skip_flag(&self.neighbours(address)) {
            self.skipped_macroblock(address)
        } else {
            self.macroblock(address)
        }
    }

    /// `macroblock_layer()`, followed by reconstruction.
    pub fn macroblock(&mut self, address: usize) -> Result<Macroblock> {
        let neighbours = self.neighbours(address);
        let mut current = Macroblock::new(Some(self.slice));
        let mb_type = self.mb_type(&neighbours)?;
        // In P and B slices the inter types come first.
        let inter_types = match self.context.slice_type {
            SliceType::I => 0,
            SliceType::B => 23,
            _ => 5,
        };
        let Some(mb_type) = mb_type.checked_sub(inter_types) else {
            self.inter_prediction(address, &neighbours, &mut current, mb_type)?;
            current.coded_block_pattern = self.coded_block_pattern(&neighbours, false)?;
            let levels = self.levels(&neighbours, &mut current, LumaMode::Inter)?;
            self.reconstruct_luma(address, &neighbours, &current, &levels, LumaMode::Inter)?;
            self.reconstruct_chroma(address, &current, &levels);
            return Ok(current);
        };
        if mb_type == 25 {
            current.kind = Kind::Pcm;
            self.pcm(address)?;
            self.previous_qp_changed = false;
            current.total_coeff = [16; 24];
            current.coded_block_pattern = 0x2f;
            current.coded_dc = 0b111;
            return Ok(current);
        }

        let usable = self.intra_neighbours(&neighbours);
        let mode = if mb_type == 0 {
            current.kind = Kind::Intra4x4;
            // Neighbours that cannot be used count as not available here too.
            self.intra_4x4_modes(&usable, &mut current)?;
            LumaMode::Intra4x4
        } else {
            current.kind = Kind::Intra16x16;
            LumaMode::Intra16x16((mb_type - 1) % 4)
        };
        current.intra_chroma_mode = self.intra_chroma_mode(&neighbours)?;
        current.coded_block_pattern = match mb_type {
            0 => self.coded_block_pattern(&neighbours, true)?,
            n => (n - 1) / 4 % 3 * 16 + if n >= 13 { 15 } else { 0 },
        };
        let levels = self.levels(&neighbours, &mut current, mode)?;
        self.reconstruct_luma(address, &usable, &current, &levels, mode)?;
        self.predict_chroma(address, &usable, current.intra_chroma_mode)?;
        self.reconstruct_chroma(address, &current, &levels);
        Ok(current)
    }

    /// Reads `mb_qp_delta` and the residual, if there are any.
    fn levels(
        &mut self,
        neighbours: &Neighbours,
        current: &mut Macroblock,
        mode: LumaMode,
    ) -> Result<Levels> {
        let mut levels = Levels {
            luma_dc: [0; 16],
            luma: [[0; 16]; 16],
            chroma_dc: [[0; 4]; 2],
            chroma_ac: [[0; 16]; 8],
        };
        let has_levels =
            current.coded_block_pattern != 0 || matches!(mode, LumaMode::Intra16x16(_));
        let delta = if has_levels { self.qp_delta()? } else { 0 };
        self.previous_qp_changed = delta != 0;
        if has_levels {
            self.qp = (i32::from(self.qp) + delta + 52).rem_euclid(52) as u8;
            self.residual(neighbours, current, &mut levels, mode)?;
        }
        current.qp = self.qp;
        Ok(levels)
    }

    /// Copies the samples of an I_PCM macroblock.
    fn pcm(&mut self, address: usize) -> Result<()> {
        let samples = self.pcm_samples()?;
        let (luma, chroma) = samples.split_at(256);
        let (cb, cr) = chroma.split_at(64);
        for (plane, samples) in [luma, cb, cr].into_iter().enumerate() {
            let size = if plane == 0 { 16 } else { 8 };
            let (at, stride) = self.picture.origin(address, plane);
            for (y, row) in samples.chunks_exact(size).enumerate() {
                let start = at + y * stride;
                self.picture.planes[plane][start..start + size].copy_from_slice(row);
            }
        }
        Ok(())
    }

    /// Reads and derives the prediction mode of each block (clause 8.3.1.1).
    fn intra_4x4_modes(&mut self, neighbours: &Neighbours, current: &mut Macroblock) -> Result<()> {
        for block in BLOCK_ORDER {
            let mode_of =
                |mb: usize, block: usize| self.picture.macroblocks[mb].intra_4x4_modes[block];
            let left = match block % 4 {
                0 => neighbours.a.map(|a| mode_of(a, block + 3)),
                _ => Some(current.intra_4x4_modes[block - 1]),
            };
            let above = match block / 4 {
                0 => neighbours.b.map(|b| mode_of(b, block + 12)),
                _ => Some(current.intra_4x4_modes[block - 4]),
            };
            let predicted = match (left, above) {
                (Some(left), Some(above)) => left.min(above),
                _ => 2,
            };
            current.intra_4x4_modes[block] = match self.remaining_intra_mode()? {
                None => predicted,
                Some(mode) => mode + u8::from(mode >= predicted),
            };
        }
        Ok(())
    }

    /// `residual()` for 4:2:0.
    fn residual(
        &mut self,
        neighbours: &Neighbours,
        current: &mut Macroblock,
        levels: &mut Levels,
        mode: LumaMode,
    ) -> Result<()> {
        let cbp = current.coded_block_pattern;
        let (cbp_luma, cbp_chroma) = (cbp & 15, cbp >> 4);
        let has_dc = matches!(mode, LumaMode::Intra16x16(_));
        if has_dc {
            let kind = ResidualBlock::LumaDc;
            self.residual_block(neighbours, current, kind, &mut levels.luma_dc)?;
        }
        for (i, block) in BLOCK_ORDER.into_iter().enumerate() {
            if cbp_luma >> (i / 4) & 1 == 0 {
                continue;
            }
            let (kind, len) = if has_dc {
                (ResidualBlock::LumaAc(block), 15)
            } else {
                (ResidualBlock::Luma(block), 16)
            };
            self.residual_block(neighbours, current, kind, &mut levels.luma[block][..len])?;
        }
        if cbp_chroma > 0 {
            for (component, dc) in levels.chroma_dc.iter_mut().enumerate() {
                let kind = ResidualBlock::ChromaDc(component);
                self.residual_block(neighbours, current, kind, dc)?;
            }
        }
        if cbp_chroma == 2 {
            for (block, ac) in levels.chroma_ac.iter_mut().enumerate() {
                let kind = ResidualBlock::ChromaAc(block / 4, block % 4);
                self.residual_block(neighbours, current, kind, &mut ac[..15])?;
            }
        }
        Ok(())
    }

    /// Predicts the luma samples of intra macroblocks, using `neighbours`, and
    /// adds the residual.
    fn reconstruct_luma(
        &mut self,
        address: usize,
        neighbours: &Neighbours,
        current: &Macroblock,
        levels: &Levels,
        mode: LumaMode,
    ) -> Result<()> {
        let (origin, stride) = self.picture.origin(address, 0);
        let plane = &mut self.picture.planes[0][..];
        let mut dc = None;
        if let LumaMode::Intra16x16(mode) = mode {
            let mut target = Target {
                plane,
                at: origin,
                stride,
            };
            intra::predict_16x16(&mut target, mode, neighbours.available())?;
            dc = Some(luma_dc(&levels.luma_dc, current.qp));
        }
        for block in BLOCK_ORDER {
            let (x, y) = (block % 4, block / 4);
            let at = origin + y * 4 * stride + x * 4;
            let mut coeffs = [0; 16];
            let has_residual = match dc {
                Some(dc) => {
                    scale_4x4(&levels.luma[block][..15], 1, current.qp, &mut coeffs);
                    coeffs[0] = dc[block];
                    dc[block] != 0 || current.total_coeff[block] > 0
                }
                None if mode == LumaMode::Inter => {
                    scale_4x4(&levels.luma[block], 0, current.qp, &mut coeffs);
                    current.total_coeff[block] > 0
                }
                None => {
                    let available = Available {
                        left: x > 0 || neighbours.a.is_some(),
                        top: y > 0 || neighbours.b.is_some(),
                        top_left: match (x, y) {
                            (0, 0) => neighbours.d.is_some(),
                            (0, _) => neighbours.a.is_some(),
                            (_, 0) => neighbours.b.is_some(),
                            _ => true,
                        },
                    };
                    let top_right = match (x, y) {
                        (3, 0) => neighbours.c.is_some(),
                        (_, 0) => neighbours.b.is_some(),
                        // Blocks that come later in decoding order.
                        _ => !matches!(block, 5 | 7 | 11 | 13 | 15),
                    };
                    let mut target = Target { plane, at, stride };
                    let mode = current.intra_4x4_modes[block];
                    intra::predict_4x4(&mut target, mode, available, top_right)?;
                    scale_4x4(&levels.luma[block], 0, current.qp, &mut coeffs);
                    current.total_coeff[block] > 0
                }
            };
            if has_residual {
                add_residual_4x4(&mut coeffs, plane, at, stride);
            }
        }
        Ok(())
    }

    fn predict_chroma(&mut self, address: usize, neighbours: &Neighbours, mode: u8) -> Result<()> {
        for plane in 1..3 {
            let (at, stride) = self.picture.origin(address, plane);
            let mut target = Target {
                plane: &mut self.picture.planes[plane],
                at,
                stride,
            };
            intra::predict_chroma(&mut target, mode, neighbours.available())?;
        }
        Ok(())
    }

    /// Adds the chroma residual to the prediction.
    fn reconstruct_chroma(&mut self, address: usize, current: &Macroblock, levels: &Levels) {
        for component in 0..2 {
            let (origin, stride) = self.picture.origin(address, 1 + component);
            let plane = &mut self.picture.planes[1 + component][..];
            let qp = chroma_qp(current.qp, self.context.chroma_qp_index_offset[component]);
            let dc = chroma_dc(&levels.chroma_dc[component], qp);
            for (block, dc) in dc.into_iter().enumerate() {
                let index = component * 4 + block;
                if dc == 0 && current.total_coeff[16 + index] == 0 {
                    continue;
                }
                let mut coeffs = [0; 16];
                scale_4x4(&levels.chroma_ac[index][..15], 1, qp, &mut coeffs);
                coeffs[0] = dc;
                let at = origin + block / 2 * 4 * stride + block % 2 * 4;
                add_residual_4x4(&mut coeffs, plane, at, stride);
            }
        }
    }
}

impl Neighbours {
    fn available(&self) -> Available {
        Available {
            left: self.a.is_some(),
            top: self.b.is_some(),
            top_left: self.d.is_some(),
        }
    }
}
