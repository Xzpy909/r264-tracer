//! Slice data and macroblocks of I and P slices (clause 7.3.4 and 7.3.5).

use crate::bits::BitReader;
use crate::cavlc::{Context, residual_block};
use crate::dpb::Reference;
use crate::error::{Error, Result};
use crate::intra::{self, Available, Target};
use crate::picture::{Macroblock, Picture};
use crate::pps::Pps;
use crate::slice::SliceHeader;
use crate::transform::{add_residual_4x4, chroma_dc, chroma_qp, luma_dc, scale_4x4};

/// `coded_block_pattern` of Intra_4x4 macroblocks for each `codeNum`
/// (Table 9-4 for ChromaArrayType 1 and 2).
const INTRA_CBP: [u8; 48] = [
    47, 31, 15, 0, 23, 27, 29, 30, 7, 11, 13, 14, 39, 43, 45, 46, 16, 3, 5, 10, 12, 19, 21, 26, 28,
    35, 37, 42, 44, 1, 2, 4, 8, 17, 18, 20, 24, 6, 9, 22, 25, 32, 33, 34, 36, 40, 38, 41,
];

/// The same for inter macroblocks.
const INTER_CBP: [u8; 48] = [
    0, 16, 1, 2, 4, 8, 32, 3, 5, 10, 12, 15, 47, 7, 11, 13, 14, 6, 9, 31, 35, 37, 42, 44, 33, 34,
    36, 40, 39, 43, 45, 46, 17, 18, 20, 24, 19, 21, 26, 28, 23, 27, 29, 30, 22, 25, 38, 41,
];

/// Raster position of each luma 4x4 block in decoding order (Figure 6-10).
const BLOCK_ORDER: [usize; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];

/// Decodes the macroblocks of an I or P slice into `picture`. `references` is
/// list 0, which is empty for I slices.
///
/// Macroblocks decoded before an error stay in the picture.
pub(crate) fn decode_slice(
    picture: &mut Picture,
    header: &SliceHeader,
    pps: &Pps,
    references: &[Option<Reference>],
    reader: BitReader,
) -> Result<()> {
    let slice = picture.add_slice(header, pps);
    let qp = header.slice_qp as u8;
    let mut decoder = SliceDecoder::new(picture, slice, pps, references, reader, qp);
    let mut address = header.first_mb_in_slice as usize;
    loop {
        if !references.is_empty() {
            let run = decoder.reader.ue()?;
            for _ in 0..run {
                decoder.decode_at(address, SliceDecoder::skipped_macroblock)?;
                address += 1;
            }
            if run > 0 && !decoder.reader.more_rbsp_data() {
                return Ok(());
            }
        }
        decoder.decode_at(address, SliceDecoder::macroblock)?;
        if !decoder.reader.more_rbsp_data() {
            return Ok(());
        }
        address += 1;
    }
}

pub(crate) struct SliceDecoder<'a> {
    pub picture: &'a mut Picture,
    slice: u32,
    chroma_offsets: [i8; 2],
    constrained_intra_pred: bool,
    /// Reference list 0, empty in I slices.
    pub references: &'a [Option<Reference>],
    pub reader: BitReader<'a>,
    /// `QPY` of the previous macroblock.
    pub qp: u8,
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
    /// Starts at the first macroblock of slice number `slice`, with `reader`
    /// at the slice data and `qp` from the slice header.
    pub fn new(
        picture: &'a mut Picture,
        slice: u32,
        pps: &Pps,
        references: &'a [Option<Reference>],
        reader: BitReader<'a>,
        qp: u8,
    ) -> Self {
        SliceDecoder {
            picture,
            slice,
            chroma_offsets: pps.chroma_qp_index_offset,
            constrained_intra_pred: pps.constrained_intra_pred_flag,
            references,
            reader,
            qp,
        }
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
                !self.constrained_intra_pred || self.picture.macroblocks[address].is_intra()
            })
        };
        Neighbours {
            a: usable(neighbours.a),
            b: usable(neighbours.b),
            c: usable(neighbours.c),
            d: usable(neighbours.d),
        }
    }

    /// Decodes a macroblock with `decode`, after checking its address.
    fn decode_at(
        &mut self,
        address: usize,
        decode: impl FnOnce(&mut Self, usize) -> Result<()>,
    ) -> Result<()> {
        match self.picture.macroblocks.get(address) {
            None => return Err(Error::Invalid("macroblock address")),
            Some(mb) if mb.slice.is_some() => {
                return Err(Error::Invalid("macroblock coded twice"));
            }
            Some(_) => {}
        }
        decode(self, address).inspect_err(|_| {
            // Part of it may have been drawn already.
            self.picture.blank(address);
        })
    }

    /// Reconstructs a P_Skip macroblock.
    pub fn skipped_macroblock(&mut self, address: usize) -> Result<()> {
        let neighbours = self.neighbours(address);
        let mut current = Macroblock::new(Some(self.slice));
        current.qp = self.qp;
        self.skip_prediction(address, &neighbours, &mut current)?;
        self.picture.macroblocks[address] = current;
        Ok(())
    }

    /// `macroblock_layer()`, followed by reconstruction.
    pub fn macroblock(&mut self, address: usize) -> Result<()> {
        let neighbours = self.neighbours(address);
        let mut current = Macroblock::new(Some(self.slice));
        // In P slices the inter types come first.
        let inter_types = if self.references.is_empty() { 0 } else { 5 };
        let mb_type = self.reader.ue_max(inter_types + 25, "mb_type")?;
        let Some(mb_type) = mb_type.checked_sub(inter_types) else {
            self.inter_prediction(address, &neighbours, &mut current, mb_type as u8)?;
            let cbp = INTER_CBP[self.reader.ue_max(47, "coded_block_pattern")? as usize];
            let levels = self.levels(&neighbours, &mut current, LumaMode::Inter, cbp)?;
            self.reconstruct_luma(address, &neighbours, &current, &levels, LumaMode::Inter)?;
            self.reconstruct_chroma(address, &current, &levels);
            self.picture.macroblocks[address] = current;
            return Ok(());
        };
        if mb_type == 25 {
            self.pcm(address)?;
            current.total_coeff = [16; 24];
            self.picture.macroblocks[address] = current;
            return Ok(());
        }

        let usable = self.intra_neighbours(&neighbours);
        let mode = match mb_type as u8 {
            0 => LumaMode::Intra4x4,
            n => LumaMode::Intra16x16((n - 1) % 4),
        };
        if mode == LumaMode::Intra4x4 {
            // Neighbours that cannot be used count as not available here too.
            self.intra_4x4_modes(&usable, &mut current)?;
        }
        let chroma_mode = self.reader.ue_max(3, "intra_chroma_pred_mode")? as u8;
        let cbp = match mb_type as u8 {
            0 => INTRA_CBP[self.reader.ue_max(47, "coded_block_pattern")? as usize],
            n => (n - 1) / 4 % 3 * 16 + if n >= 13 { 15 } else { 0 },
        };
        let levels = self.levels(&neighbours, &mut current, mode, cbp)?;
        self.reconstruct_luma(address, &usable, &current, &levels, mode)?;
        self.predict_chroma(address, &usable, chroma_mode)?;
        self.reconstruct_chroma(address, &current, &levels);
        // Only a complete macroblock counts as decoded.
        self.picture.macroblocks[address] = current;
        Ok(())
    }

    /// Reads `mb_qp_delta` and the residual, if there are any.
    fn levels(
        &mut self,
        neighbours: &Neighbours,
        current: &mut Macroblock,
        mode: LumaMode,
        cbp: u8,
    ) -> Result<Levels> {
        let mut levels = Levels {
            luma_dc: [0; 16],
            luma: [[0; 16]; 16],
            chroma_dc: [[0; 4]; 2],
            chroma_ac: [[0; 16]; 8],
        };
        if cbp != 0 || matches!(mode, LumaMode::Intra16x16(_)) {
            let delta = self.reader.se_range(-26, 25, "mb_qp_delta")?;
            self.qp = (i32::from(self.qp) + delta + 52).rem_euclid(52) as u8;
            self.residual(neighbours, current, &mut levels, mode, cbp)?;
        }
        current.qp = self.qp;
        Ok(levels)
    }

    /// Copies the samples of an I_PCM macroblock.
    fn pcm(&mut self, address: usize) -> Result<()> {
        self.reader.align_zero()?;
        let samples = self.reader.bytes(384)?;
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
            current.intra_4x4_modes[block] = if self.reader.flag()? {
                predicted
            } else {
                let mode = self.reader.bits(3)? as u8;
                mode + u8::from(mode >= predicted)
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
        cbp: u8,
    ) -> Result<()> {
        let (cbp_luma, cbp_chroma) = (cbp & 15, cbp >> 4);
        // The DC block uses the context of block 0, but its count is not kept.
        let mut ac_len = 16;
        if let LumaMode::Intra16x16(_) = mode {
            let context = self.context(neighbours, current, 0, 0, 4);
            residual_block(&mut self.reader, context, &mut levels.luma_dc)?;
            ac_len = 15;
        }
        for (i, block) in BLOCK_ORDER.into_iter().enumerate() {
            if cbp_luma >> (i / 4) & 1 == 0 {
                continue;
            }
            let context = self.context(neighbours, current, 0, block, 4);
            current.total_coeff[block] =
                residual_block(&mut self.reader, context, &mut levels.luma[block][..ac_len])?;
        }
        if cbp_chroma > 0 {
            for dc in &mut levels.chroma_dc {
                residual_block(&mut self.reader, Context::ChromaDc, dc)?;
            }
        }
        if cbp_chroma == 2 {
            for (block, ac) in levels.chroma_ac.iter_mut().enumerate() {
                let first = 16 + block / 4 * 4;
                let context = self.context(neighbours, current, first, block % 4, 2);
                current.total_coeff[16 + block] =
                    residual_block(&mut self.reader, context, &mut ac[..15])?;
            }
        }
        Ok(())
    }

    /// Derives nC from the blocks to the left and above (clause 9.2.1).
    /// `block` is the raster position in a component whose counts start at
    /// `first` and that is `width` blocks wide and high.
    fn context(
        &self,
        neighbours: &Neighbours,
        current: &Macroblock,
        first: usize,
        block: usize,
        width: usize,
    ) -> Context {
        let count_in =
            |mb: usize, block: usize| self.picture.macroblocks[mb].total_coeff[first + block];
        let left = if block % width > 0 {
            Some(current.total_coeff[first + block - 1])
        } else {
            neighbours.a.map(|a| count_in(a, block + width - 1))
        };
        let above = if block >= width {
            Some(current.total_coeff[first + block - width])
        } else {
            neighbours
                .b
                .map(|b| count_in(b, block + width * (width - 1)))
        };
        Context::Neighbours(match (left, above) {
            (Some(left), Some(above)) => (left + above + 1) >> 1,
            (Some(count), None) | (None, Some(count)) => count,
            (None, None) => 0,
        })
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
            let qp = chroma_qp(current.qp, self.chroma_offsets[component]);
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
