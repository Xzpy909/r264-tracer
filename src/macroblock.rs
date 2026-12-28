//! Slice data and macroblocks (clause 7.3.4 and 7.3.5).

use crate::bits::BitReader;
use crate::cabac::{self, Cabac, Contexts};
use crate::error::{Error, Result};
use crate::frame::ChromaFormat;
use crate::intra::{self, Available, Target};
use crate::job::Slice;
use crate::layers::LayerPart;
use crate::neighbours::{Neighbours, Usable};
use crate::partitions::LevelReaders;
use crate::picture::{Kind, Macroblock, Picture};
use crate::sample::{Sample, grey, qp_offset, with_planes};
use crate::slice::{SliceHeader, SliceType};
use crate::slice_context::SliceContext;
use crate::slice_groups::GroupMap;
use crate::switching::{self, Quantizers};
use crate::syntax::{Entropy, ResidualBlock};
use crate::transform::{
    CHROMA_DC_SCAN_422, Direction, add_lossless, add_residual_4x4, add_residual_8x8, chroma_dc,
    chroma_dc_422, chroma_qp, limit, luma_dc, place_levels, scale_4x4, scale_8x8,
};

/// Raster position of each luma 4x4 block in decoding order (Figure 6-10).
pub(crate) const BLOCK_ORDER: [usize; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];

/// Decodes the macroblocks of a slice into `picture`.
///
/// Macroblocks decoded before an error stay in the picture.
pub(crate) fn decode_slice(picture: &mut Picture, slice: &Slice, reader: BitReader) -> Result<()> {
    let start = picture.start_of(&slice.header);
    picture.make_room(start);
    let result = SliceDecoder::of_slice(picture, slice, reader)?.run(start);
    if slice.partitions.is_some() {
        picture.give_up_lost_levels();
    }
    result
}

/// The initial CABAC contexts of a slice.
pub(crate) fn slice_contexts(header: &SliceHeader) -> Contexts {
    let table = match header.slice_type {
        SliceType::I | SliceType::Si => 0,
        _ => 1 + usize::from(header.cabac_init_idc),
    };
    cabac::initial_contexts(table, header.slice_qp)
}

pub(crate) struct SliceDecoder<'a> {
    pub picture: &'a mut Picture,
    pub slice: u32,
    /// For the current macroblock.
    pub context: &'a SliceContext,
    frame_context: &'a SliceContext,
    /// For field macroblocks in a frame, the top field first.
    pub field_contexts: Option<&'a [SliceContext; 2]>,
    /// `None` when there is a single slice group.
    pub groups: Option<&'a GroupMap>,
    /// Whether the current macroblock is one of those.
    pub is_field: bool,
    pub entropy: Entropy<'a>,
    /// `QPY` of the previous macroblock.
    pub qp: i8,
    /// Whether the previous macroblock had an `mb_qp_delta` other than 0.
    pub previous_qp_changed: bool,
    /// What is left of `mb_skip_run`, which can end within a pair. `None`
    /// before the next one has been read.
    pub skip_run: Option<u32>,
    /// `scan_idx_start` and `scan_idx_end`, if the blocks do not have all their
    /// levels.
    pub level_range: Option<(usize, usize)>,
    /// What is needed in SVC streams. Samples are not predicted then, because
    /// other layers can come on top.
    pub layer: Option<LayerPart<'a>>,
    /// Where the levels are, if the slice is in data partitions.
    pub partitions: Option<LevelReaders<'a>>,
}

/// Where the samples of a macroblock are in a plane.
#[derive(Clone, Copy)]
struct Place {
    /// Index of the first one.
    at: usize,
    stride: usize,
    /// Bits per sample.
    depth: u8,
}

/// Transform coefficient levels of a macroblock in scanning order.
pub(crate) struct Levels {
    /// Luma DC of Intra_16x16 macroblocks.
    pub luma_dc: [i32; 16],
    /// Luma in decoding order: 16 levels for each 4x4 block, of which
    /// Intra_16x16 uses 15, or 64 for each 8x8 block.
    pub luma: [i32; 256],
    /// 4:2:0 has only four of each.
    pub chroma_dc: [[i32; 8]; 2],
    /// 15 levels for each block of Cb and of Cr. 4:2:0 has only four of each.
    pub chroma_ac: [[[i32; 16]; 8]; 2],
}

impl Levels {
    pub fn new() -> Levels {
        Levels {
            luma_dc: [0; 16],
            luma: [0; 256],
            chroma_dc: [[0; 8]; 2],
            chroma_ac: [[[0; 16]; 8]; 2],
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum LumaMode {
    Intra4x4,
    Intra8x8,
    Intra16x16(u8),
    Inter,
}

impl<'a> SliceDecoder<'a> {
    /// Adds a slice to a picture and starts with its data.
    pub fn of_slice(
        picture: &'a mut Picture,
        slice: &'a Slice,
        reader: BitReader<'a>,
    ) -> Result<Self> {
        let header = &slice.header;
        let number = picture.add_slice(header, &slice.pps);
        let entropy = if slice.pps.entropy_coding_mode_flag {
            Entropy::Cabac(Cabac::new(reader, slice_contexts(header))?)
        } else {
            Entropy::Cavlc(reader)
        };
        let mut decoder =
            SliceDecoder::new(picture, number, &slice.context, entropy, header.slice_qp);
        decoder.field_contexts = slice.field_contexts.as_deref();
        decoder.groups = slice.groups.as_ref();
        decoder.partitions = slice.partitions.as_ref().map(LevelReaders::new);
        Ok(decoder)
    }

    /// Decodes all macroblocks of the slice. `position` tells how many come
    /// before it in decoding order.
    pub fn run(&mut self, mut position: usize) -> Result<()> {
        loop {
            let goes_on = if self.picture.has_pairs {
                self.next_pair(position)?;
                position = self.after(position + 1);
                self.has_more_pairs()
            } else {
                self.next_macroblocks(&mut position)?
            };
            self.picture.advance(position);
            if !goes_on {
                return Ok(());
            }
        }
    }

    /// Starts at the first macroblock of slice number `slice`, with `entropy`
    /// at the slice data and `qp` from the slice header.
    pub fn new(
        picture: &'a mut Picture,
        slice: u32,
        context: &'a SliceContext,
        entropy: Entropy<'a>,
        qp: i8,
    ) -> Self {
        SliceDecoder {
            picture,
            slice,
            context,
            frame_context: context,
            field_contexts: None,
            groups: None,
            is_field: false,
            entropy,
            qp,
            previous_qp_changed: false,
            skip_run: None,
            level_range: None,
            layer: None,
            partitions: None,
        }
    }

    /// The number of the macroblock that follows another one in the slice.
    pub fn after(&self, position: usize) -> usize {
        self.groups
            .map_or(position + 1, |groups| groups.next(position))
    }

    /// Decodes the next macroblock, after any skipped ones that share a
    /// `mb_skip_run` with it. Returns whether the slice goes on after it.
    fn next_macroblocks(&mut self, position: &mut usize) -> Result<bool> {
        let has_skipped = self.context.slice_type != SliceType::I;
        if let Entropy::Cavlc(reader) = &mut self.entropy {
            if has_skipped {
                let run = reader.ue()?;
                let is_end = run > 0 && !reader.more_rbsp_data();
                for _ in 0..run {
                    self.decode_at(*position, SliceDecoder::skipped_macroblock)?;
                    *position = self.after(*position);
                }
                if is_end {
                    return Ok(false);
                }
            }
            self.decode_at(*position, SliceDecoder::macroblock)?;
        } else {
            self.decode_at(*position, SliceDecoder::cabac_macroblock)?;
        }
        *position = self.after(*position);
        Ok(match &mut self.entropy {
            Entropy::Cavlc(reader) => reader.more_rbsp_data(),
            Entropy::Cabac(cabac) => !cabac.terminate(),
        })
    }

    /// Decodes the next two macroblocks of a frame in which each pair can
    /// consist of field or of frame macroblocks.
    pub fn next_pair(&mut self, position: usize) -> Result<()> {
        if position >= self.picture.macroblocks.len() {
            return Err(Error::Invalid("macroblock address"));
        }
        let [top, bottom] = [0, 1].map(|i| self.picture.address(position + i));
        let is_there = |address: usize| self.is_decoded(address);
        if is_there(top) || is_there(bottom) {
            return Err(Error::Invalid("macroblock coded twice"));
        }
        // The kind of the pair may come late or not at all. Until then it
        // counts as the same as the one beside it.
        let (left, above) = self.pairs_beside(top);
        let inferred = left.or(above).unwrap_or(false);
        self.select(top, inferred);
        let is_top_skipped = self.is_skipped(top)?;
        let mut is_bottom_skipped = false;
        if is_top_skipped {
            self.select(bottom, inferred);
            is_bottom_skipped = self.is_skipped(bottom)?;
        }
        let is_field = if is_top_skipped && is_bottom_skipped {
            inferred
        } else {
            self.field_flag(left, above)?
        };
        for address in [top, bottom] {
            self.picture.macroblocks[address].is_field = is_field;
        }

        let decode = |is_skipped: bool| match is_skipped {
            true => SliceDecoder::skipped_macroblock,
            false => SliceDecoder::macroblock,
        };
        self.select(top, is_field);
        self.decode_at(top, decode(is_top_skipped))?;
        self.select(bottom, is_field);
        if !is_top_skipped {
            is_bottom_skipped = self.is_skipped(bottom)?;
        }
        self.decode_at(bottom, decode(is_bottom_skipped))
    }

    /// Whether the slice goes on after a pair.
    fn has_more_pairs(&mut self) -> bool {
        match &mut self.entropy {
            Entropy::Cavlc(reader) => {
                self.skip_run.is_some_and(|run| run > 0) || reader.more_rbsp_data()
            }
            Entropy::Cabac(cabac) => !cabac.terminate(),
        }
    }

    /// Whether the pairs on the left and above consist of field macroblocks, if
    /// they are in the same slice.
    pub fn pairs_beside(&self, top: usize) -> (Option<bool>, Option<bool>) {
        // For a frame macroblock at the top, these belong to the two pairs.
        let neighbours = Neighbours::new(self.picture, self.slice, top, false);
        let beside = neighbours.macroblocks_beside(self.picture);
        (
            beside.left.map(|mb| mb.is_field),
            beside.above.map(|mb| mb.is_field),
        )
    }

    /// Prepares for a macroblock in a frame with pairs.
    pub fn select(&mut self, address: usize, is_field: bool) {
        let parity = address / self.picture.width_in_mbs % 2;
        self.is_field = is_field;
        self.context = match self.field_contexts {
            Some(contexts) if is_field => &contexts[parity],
            _ => self.frame_context,
        };
    }

    /// Whether the next macroblock is skipped.
    fn is_skipped(&mut self, address: usize) -> Result<bool> {
        if self.context.slice_type == SliceType::I {
            return match &self.entropy {
                Entropy::Cavlc(reader) if !reader.more_rbsp_data() => Err(Error::UnexpectedEnd),
                _ => Ok(false),
            };
        }
        let Entropy::Cavlc(reader) = &mut self.entropy else {
            return Ok(self.skip_flag(&self.neighbours(address)));
        };
        let run = match self.skip_run {
            Some(run) => run,
            None => reader.ue()?,
        };
        self.skip_run = run.checked_sub(1);
        if run == 0 && !reader.more_rbsp_data() {
            return Err(Error::UnexpectedEnd);
        }
        Ok(run > 0)
    }

    pub(crate) fn neighbours(&self, address: usize) -> Neighbours {
        Neighbours::new(self.picture, self.slice, address, self.is_field)
    }

    /// A macroblock without anything in it yet.
    pub(crate) fn new_macroblock(&self) -> Macroblock {
        Macroblock {
            is_field: self.is_field,
            is_switching: self.context.switching.is_some(),
            ..Macroblock::new(Some(self.slice))
        }
    }

    /// Whether intra prediction of a macroblock may use samples of a neighbour.
    fn is_usable(&self, current: &Macroblock, address: usize) -> bool {
        let other = &self.picture.macroblocks[address];
        !self.context.constrained_intra_pred
            || (self.is_like_intra(other)
                && (other.kind != Kind::Switching || current.kind == Kind::Switching))
    }

    /// Whether a macroblock counts as intra for `constrained_intra_pred_flag`.
    fn is_like_intra(&self, mb: &Macroblock) -> bool {
        match (&self.layer, mb.kind) {
            (None, _) => mb.is_intra(),
            (_, Kind::Intra4x4 | Kind::Intra8x8 | Kind::Intra16x16) => true,
            // The samples may be from a lower layer.
            (Some(layer), Kind::Pcm) => !mb.base_mode || layer.slice.tcoeff_level_prediction_flag,
            _ => false,
        }
    }

    /// Whether a macroblock is there already.
    fn is_decoded(&self, address: usize) -> bool {
        let slice = self.picture.macroblocks[address].slice;
        // In SVC streams, it can be the one of a lower layer.
        slice.is_some_and(|slice| self.layer.is_none() || slice == self.slice)
    }

    /// Decodes a macroblock with `decode` and stores it.
    pub fn decode_at(
        &mut self,
        address: usize,
        decode: impl FnOnce(&mut Self, usize) -> Result<Macroblock>,
    ) -> Result<()> {
        if address >= self.picture.macroblocks.len() {
            return Err(Error::Invalid("macroblock address"));
        }
        if self.is_decoded(address) {
            return Err(Error::Invalid("macroblock coded twice"));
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
                if self.layer.is_none() {
                    self.picture.blank(address);
                }
                Err(error)
            }
        }
    }

    /// Reconstructs a P_Skip or B_Skip macroblock.
    pub fn skipped_macroblock(&mut self, address: usize) -> Result<Macroblock> {
        if self.layer.is_some() {
            return self.skipped_layer_macroblock(address);
        }
        let neighbours = self.neighbours(address);
        let mut current = self.new_macroblock();
        current.kind = Kind::Skipped;
        current.qp = self.qp;
        self.previous_qp_changed = false;
        self.skip_prediction(address, &neighbours, &mut current)?;
        if self.context.switching.is_some() {
            self.switch_inter(address, &current, &Levels::new());
        }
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
        if self.layer.is_some() {
            return self.layer_macroblock(address);
        }
        let neighbours = self.neighbours(address);
        let mut current = self.new_macroblock();
        let mut mb_type = self.mb_type(&neighbours)?;
        if self.context.has_switching_type() {
            match mb_type.checked_sub(1) {
                Some(other) => mb_type = other,
                None => current.kind = Kind::Switching,
            }
        }
        // In P and B slices the inter types come first.
        let inter_types = match self.context.slice_type {
            SliceType::I => 0,
            SliceType::B => 23,
            _ => 5,
        };
        let Some(mb_type) = mb_type.checked_sub(inter_types) else {
            let allows_8x8 = self.inter_prediction(address, &neighbours, &mut current, mb_type)?;
            current.coded_block_pattern = self.coded_block_pattern(&neighbours, false)?;
            if current.coded_block_pattern == 0 {
                current.qp = self.qp;
                self.previous_qp_changed = false;
                if self.context.switching.is_some() {
                    self.switch_inter(address, &current, &Levels::new());
                }
                return Ok(current);
            }
            let has_luma = current.coded_block_pattern & 15 != 0;
            if has_luma && allows_8x8 && self.context.transform_8x8_mode {
                current.transform_8x8 = self.transform_8x8_flag(&neighbours)?;
            }
            let levels = self.levels(&neighbours, &mut current, LumaMode::Inter)?;
            if self.context.switching.is_some() {
                self.switch_inter(address, &current, &levels);
                return Ok(current);
            }
            self.reconstruct_luma(address, 0, None, &current, &levels, LumaMode::Inter)?;
            if self.context.is_444 {
                self.chroma_like_luma(address, &neighbours, None, &mut current, LumaMode::Inter)?;
            } else {
                self.reconstruct_chroma(address, &current, &levels);
            }
            return Ok(current);
        };
        if mb_type == 25 {
            current.kind = Kind::Pcm;
            current.has_lost_levels = !self.read_levels(true, |this| this.pcm(address))?;
            self.previous_qp_changed = false;
            current.total_coeff = [16; 48];
            current.coded_block_pattern = 0x2f;
            current.coded_dc = 0b111;
            return Ok(current);
        }

        let mode = if mb_type == 0 {
            current.transform_8x8 =
                self.context.transform_8x8_mode && self.transform_8x8_flag(&neighbours)?;
            let (kind, mode) = if current.transform_8x8 {
                (Kind::Intra8x8, LumaMode::Intra8x8)
            } else {
                (Kind::Intra4x4, LumaMode::Intra4x4)
            };
            if current.kind != Kind::Switching {
                current.kind = kind;
            }
            self.intra_modes(&neighbours, &mut current)?;
            mode
        } else {
            current.kind = Kind::Intra16x16;
            LumaMode::Intra16x16((mb_type - 1) % 4)
        };
        let usable = Usable::new(&neighbours, |other| self.is_usable(&current, other));
        if self.context.has_chroma {
            current.intra_chroma_mode = self.intra_chroma_mode(&neighbours)?;
        }
        current.coded_block_pattern = match mb_type {
            0 => self.coded_block_pattern(&neighbours, true)?,
            n => (n - 1) / 4 % 3 * 16 + if n >= 13 { 15 } else { 0 },
        };
        if !self.context.has_chroma && current.coded_block_pattern >> 4 != 0 {
            return Err(Error::Invalid("chroma pattern"));
        }
        let levels = self.levels(&neighbours, &mut current, mode)?;
        if current.has_lost_levels {
            return Ok(current);
        }
        self.reconstruct_luma(address, 0, Some(&usable), &current, &levels, mode)?;
        if self.context.is_444 {
            self.chroma_like_luma(address, &neighbours, Some(&usable), &mut current, mode)?;
            return Ok(current);
        }
        if self.context.has_chroma {
            self.predict_chroma(address, &usable, current.intra_chroma_mode)?;
        }
        if current.kind == Kind::Switching {
            self.switch_chroma(address, &current, &levels);
            return Ok(current);
        }
        self.reconstruct_chroma(address, &current, &levels);
        Ok(current)
    }

    /// Reads `mb_qp_delta` and the residual, if there are any.
    pub(crate) fn levels(
        &mut self,
        neighbours: &Neighbours,
        current: &mut Macroblock,
        mode: LumaMode,
    ) -> Result<Levels> {
        let mut levels = Levels::new();
        let has_levels = has_levels(current, mode);
        let delta = if has_levels { self.qp_delta()? } else { 0 };
        self.previous_qp_changed = delta != 0;
        if has_levels {
            // From -QpBdOffset to 51, where it wraps around.
            let offset = i32::from(qp_offset(self.picture.format.luma_depth));
            let from_0 = i32::from(self.qp) + offset + delta;
            self.qp = (from_0.rem_euclid(52 + offset) - offset) as i8;
            let is_complete = self.read_levels(current.is_intra(), |this| {
                this.luma_residual(neighbours, current, 0, &mut levels, mode)?;
                this.chroma_residual(neighbours, current, &mut levels)
            })?;
            if !is_complete {
                levels = Levels::new();
                current.total_coeff = [0; 48];
                current.coded_dc = 0;
                current.has_lost_levels = true;
            }
        } else if let Some(partitions) = &self.partitions {
            // It would be predicted from others that are lost.
            current.has_lost_levels = current.is_intra() && partitions.are_lost[0];
        }
        current.qp = self.qp;
        Ok(levels)
    }

    /// Reads levels or samples of a macroblock with `read`, from the data partition that has
    /// them if there are any. Returns whether they are there.
    fn read_levels(
        &mut self,
        is_intra: bool,
        read: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<bool> {
        let Some(partitions) = &mut self.partitions else {
            return read(self).map(|()| true);
        };
        let Some(reader) = partitions.take(is_intra) else {
            return Ok(false);
        };
        let first = std::mem::replace(&mut self.entropy, Entropy::Cavlc(reader));
        let result = read(self);
        let entropy = std::mem::replace(&mut self.entropy, first);
        if let (Ok(()), Entropy::Cavlc(reader), Some(partitions)) =
            (result, entropy, &mut self.partitions)
        {
            partitions.put_back(is_intra, reader);
        }
        Ok(result.is_ok())
    }

    /// Reads the residual of Cb and Cr in 4:4:4 and reconstructs them, which
    /// works in the same way as for luma.
    fn chroma_like_luma(
        &mut self,
        address: usize,
        neighbours: &Neighbours,
        usable: Option<&Usable>,
        current: &mut Macroblock,
        mode: LumaMode,
    ) -> Result<()> {
        for plane in 1..3 {
            let mut levels = Levels::new();
            if has_levels(current, mode) {
                self.luma_residual(neighbours, current, plane, &mut levels, mode)?;
            }
            self.reconstruct_luma(address, plane, usable, current, &levels, mode)?;
        }
        Ok(())
    }

    /// Copies the samples of an I_PCM macroblock.
    fn pcm(&mut self, address: usize) -> Result<()> {
        // Without chroma it stays grey.
        let format = self.picture.format;
        let (width, height) = format.macroblock_size(1);
        let mut samples = [grey(format.chroma_depth); 768];
        let samples = &mut samples[..256 + 2 * width * height];
        self.pcm_samples(samples)?;
        let (luma, chroma) = samples.split_at(256);
        let (cb, cr) = chroma.split_at(width * height);
        for (plane, samples) in [luma, cb, cr].into_iter().enumerate() {
            let (width, _) = format.macroblock_size(plane);
            let Place { at, stride, .. } = self.place(address, plane);
            with_planes!(&mut self.picture.planes, planes => {
                for (y, row) in samples.chunks_exact(width).enumerate() {
                    let to = &mut planes[plane][at + y * stride..][..width];
                    for (to, &sample) in to.iter_mut().zip(row) {
                        *to = sample as _;
                    }
                }
            });
        }
        Ok(())
    }

    /// Reads and derives the prediction mode of each 4x4 or 8x8 block (clause
    /// 8.3.1.1 and 8.3.2.1). An 8x8 block passes for four 4x4 blocks.
    pub(crate) fn intra_modes(
        &mut self,
        neighbours: &Neighbours,
        current: &mut Macroblock,
    ) -> Result<()> {
        let step = if current.transform_8x8 { 4 } else { 1 };
        for blocks in BLOCK_ORDER.chunks_exact(step) {
            // Neighbours that cannot be used count as not available here too.
            let is_constrained = self.context.constrained_intra_pred;
            let beside =
                neighbours.beside(self.picture, current, blocks[0], (4, 4), |mb, block| {
                    (!is_constrained || self.is_like_intra(mb)).then_some(mb.intra_modes[block])
                });
            let predicted = match (beside.left.flatten(), beside.above.flatten()) {
                (Some(left), Some(above)) => left.min(above),
                _ => 2,
            };
            let mode = match self.remaining_intra_mode()? {
                None => predicted,
                Some(mode) => mode + u8::from(mode >= predicted),
            };
            for &block in blocks {
                current.intra_modes[block] = mode;
            }
        }
        Ok(())
    }

    /// `residual_luma()`, also for Cb and Cr in 4:4:4.
    fn luma_residual(
        &mut self,
        neighbours: &Neighbours,
        current: &mut Macroblock,
        plane: usize,
        levels: &mut Levels,
        mode: LumaMode,
    ) -> Result<()> {
        let cbp_luma = current.coded_block_pattern & 15;
        let has_dc = matches!(mode, LumaMode::Intra16x16(_));
        let starts_at_dc = self.level_range.is_none_or(|(start, _)| start == 0);
        if has_dc && starts_at_dc {
            let kind = ResidualBlock::LumaDc(plane);
            self.residual_block(neighbours, current, kind, &mut levels.luma_dc)?;
        }
        let is_cabac = matches!(self.entropy, Entropy::Cabac(_));
        for i in (0..16).filter(|i| cbp_luma >> (i / 4) & 1 == 1) {
            let block = BLOCK_ORDER[i];
            let start = i * 16;
            if has_dc {
                let kind = ResidualBlock::LumaAc(plane, block);
                let levels = &mut levels.luma[start..start + 15];
                self.residual_block(neighbours, current, kind, levels)?;
            } else if !current.transform_8x8 {
                let kind = ResidualBlock::Luma(plane, block);
                let levels = &mut levels.luma[start..start + 16];
                self.residual_block(neighbours, current, kind, levels)?;
            } else if !is_cabac {
                // Four blocks take turns with the levels of an 8x8 block.
                let mut part = [0; 16];
                let kind = ResidualBlock::Luma(plane, block);
                self.residual_block(neighbours, current, kind, &mut part)?;
                let levels = &mut levels.luma[i / 4 * 64..][..64];
                for (to, level) in levels[i % 4..].iter_mut().step_by(4).zip(part) {
                    *to = level;
                }
            } else if i % 4 == 0 {
                let kind = ResidualBlock::Luma8x8(plane, block);
                let levels = &mut levels.luma[start..start + 64];
                self.residual_block(neighbours, current, kind, levels)?;
            }
        }
        Ok(())
    }

    /// The rest of `residual()` in 4:2:0 and 4:2:2.
    fn chroma_residual(
        &mut self,
        neighbours: &Neighbours,
        current: &mut Macroblock,
        levels: &mut Levels,
    ) -> Result<()> {
        let cbp_chroma = current.coded_block_pattern >> 4;
        // 4 or 8 for each component.
        let (_, height) = self.picture.format.macroblock_size(1);
        let chroma_blocks = height / 2;
        if cbp_chroma > 0 && self.level_range.is_none_or(|(start, _)| start == 0) {
            for (component, dc) in levels.chroma_dc.iter_mut().enumerate() {
                let kind = ResidualBlock::ChromaDc(component);
                self.residual_block(neighbours, current, kind, &mut dc[..chroma_blocks])?;
            }
        }
        if cbp_chroma == 2 {
            for (component, blocks) in levels.chroma_ac.iter_mut().enumerate() {
                for (block, ac) in blocks[..chroma_blocks].iter_mut().enumerate() {
                    let kind = ResidualBlock::ChromaAc(component, block);
                    self.residual_block(neighbours, current, kind, &mut ac[..15])?;
                }
            }
        }
        Ok(())
    }

    /// Predicts intra macroblocks and adds the residual, in the luma plane or in
    /// one that is coded like it.
    fn reconstruct_luma(
        &mut self,
        address: usize,
        plane: usize,
        usable: Option<&Usable>,
        current: &Macroblock,
        levels: &Levels,
        mode: LumaMode,
    ) -> Result<()> {
        let place = self.place(address, plane);
        let context = self.context;
        let is_lossless = self.is_lossless(current);
        with_planes!(&mut self.picture.planes, planes => {
            let samples = &mut planes[plane];
            if is_lossless {
                lossless_luma(samples, place, usable, current, context, levels, mode)
            } else {
                reconstruct_luma(samples, plane, place, usable, current, context, levels, mode)
            }
        })
    }

    fn predict_chroma(&mut self, address: usize, usable: &Usable, mode: u8) -> Result<()> {
        let (_, height) = self.picture.format.macroblock_size(1);
        for plane in 1..3 {
            let Place { at, stride, depth } = self.place(address, plane);
            with_planes!(&mut self.picture.planes, planes => {
                let mut target = Target {
                    plane: &mut planes[plane],
                    at,
                    stride,
                    depth,
                };
                intra::predict_chroma(&mut target, height, mode, usable.whole(), usable.left)
            })?;
        }
        Ok(())
    }

    /// Adds the chroma residual to the prediction.
    fn reconstruct_chroma(&mut self, address: usize, current: &Macroblock, levels: &Levels) {
        for component in 0..2 {
            let place = self.place(address, 1 + component);
            let context = self.context;
            let format = self.picture.format.chroma;
            let is_lossless = self.is_lossless(current);
            with_planes!(&mut self.picture.planes, planes => {
                let plane = &mut planes[1 + component];
                if is_lossless {
                    add_lossless_chroma(plane, place, format, component, current, context, levels);
                } else {
                    add_chroma(plane, place, format, component, current, context, levels);
                }
            });
        }
    }

    /// Completes an inter macroblock of an SP slice. The prediction is in the picture.
    fn switch_inter(&mut self, address: usize, current: &Macroblock, levels: &Levels) {
        let place = self.place(address, 0);
        let context = self.context;
        with_planes!(&mut self.picture.planes, planes => {
            for (block, levels) in BLOCK_ORDER.into_iter().zip(levels.luma.chunks_exact(16)) {
                switch_block(&mut planes[0], place, block, levels, current, context);
            }
        });
        self.switch_chroma(address, current, levels);
    }

    /// The same for the chroma of any macroblock that goes through the second
    /// quantizer.
    fn switch_chroma(&mut self, address: usize, current: &Macroblock, levels: &Levels) {
        let context = self.context;
        for component in 0..2 {
            let Place { at, stride, .. } = self.place(address, 1 + component);
            let mut blocks = [[0; 16]; 4];
            for (block, levels) in blocks.iter_mut().zip(&levels.chroma_ac[component]) {
                for (&level, &at) in levels.iter().zip(&context.scan.blocks_4x4[1..]) {
                    block[at] = level;
                }
            }
            let [a, b, c, d, ..] = levels.chroma_dc[component];
            if let Some(quantizers) = quantizers(current, context, 1 + component) {
                with_planes!(&mut self.picture.planes, planes => {
                    let plane = &mut planes[1 + component];
                    switching::add_chroma(plane, at, stride, &[a, b, c, d], &blocks, &quantizers);
                });
            }
        }
    }

    /// Whether the levels of a macroblock are differences of samples, without
    /// a transform (`TransformBypassModeFlag`).
    fn is_lossless(&self, macroblock: &Macroblock) -> bool {
        let lowest = -qp_offset(self.picture.format.luma_depth);
        self.context.allows_lossless && macroblock.qp == lowest
    }

    fn place(&self, address: usize, plane: usize) -> Place {
        let (at, stride) = self.picture.lines_of(address, plane);
        Place {
            at,
            stride,
            depth: self.picture.format.depth(plane),
        }
    }
}

/// The quantizers of a plane for a macroblock that has two. They are only for 8-bit
/// video.
fn quantizers<'a>(
    current: &Macroblock,
    context: &'a SliceContext,
    plane: usize,
) -> Option<Quantizers<'a>> {
    let switching = context.switching?;
    let of_plane = |qp: i8| match plane {
        0 => qp,
        _ => chroma_qp(qp, context.chroma_qp_index_offset[plane - 1], 8),
    } as u8;
    let kind = if current.is_intra() { 0 } else { 3 };
    Some(Quantizers {
        qp: of_plane(current.qp),
        qs: of_plane(switching.qs),
        is_switch: switching.is_switch,
        scale: &context.level_scale.scale_4x4[kind + plane],
    })
}

/// Completes a 4x4 luma block, given its raster position and its levels in scanning
/// order. The prediction is in the picture.
fn switch_block<S: Sample>(
    plane: &mut [S],
    place: Place,
    block: usize,
    levels: &[i32],
    current: &Macroblock,
    context: &SliceContext,
) {
    let mut raster = [0; 16];
    for (&level, &at) in levels.iter().zip(&context.scan.blocks_4x4) {
        raster[at] = level;
    }
    let at = place.at + block / 4 * 4 * place.stride + block % 4 * 4;
    if let Some(quantizers) = quantizers(current, context, 0) {
        switching::add_luma(plane, at, place.stride, &raster, &quantizers);
    }
}

/// Whether the residual of a macroblock is in the stream.
fn has_levels(current: &Macroblock, mode: LumaMode) -> bool {
    current.coded_block_pattern != 0 || matches!(mode, LumaMode::Intra16x16(_))
}

/// Predicts the samples of intra macroblocks in plane number `component` and
/// adds the residual. Only inter macroblocks can do without `usable`.
#[allow(clippy::too_many_arguments)]
fn reconstruct_luma<S: Sample>(
    plane: &mut [S],
    component: usize,
    place: Place,
    usable: Option<&Usable>,
    current: &Macroblock,
    context: &SliceContext,
    levels: &Levels,
    mode: LumaMode,
) -> Result<()> {
    let Place {
        at: origin,
        stride,
        depth,
    } = place;
    let qp = match component {
        0 => current.qp,
        _ => {
            let offset = context.chroma_qp_index_offset[component - 1];
            chroma_qp(current.qp, offset, depth)
        }
    };
    let qp = (qp + qp_offset(depth)) as u8;
    let kind = usize::from(mode == LumaMode::Inter);
    let total_coeff = &current.total_coeff[16 * component..][..16];
    if current.transform_8x8 {
        let scale = &context.level_scale.scale_8x8[2 * component + kind];
        for (i, levels) in levels.luma.chunks_exact(64).enumerate() {
            let block = BLOCK_ORDER[i * 4];
            let at = origin + block / 4 * 4 * stride + block % 4 * 4;
            if let Some(usable) = usable {
                let (available, top_right) = usable.of_block(i % 2 * 2, i / 2 * 2, 2);
                let mut target = Target {
                    plane,
                    at,
                    stride,
                    depth,
                };
                let mode = current.intra_modes[block];
                intra::predict_8x8(&mut target, mode, available, top_right)?;
            }
            if current.coded_block_pattern >> i & 1 == 1 {
                let mut coeffs = [0; 64];
                scale_8x8(levels, context.scan, scale, qp, &mut coeffs);
                add_residual_8x8(&mut coeffs, plane, at, stride, depth);
            }
        }
        return Ok(());
    }
    let scale = &context.level_scale.scale_4x4[3 * kind + component];
    let mut dc = None;
    if let (LumaMode::Intra16x16(mode), Some(usable)) = (mode, usable) {
        let mut target = Target {
            plane,
            at: origin,
            stride,
            depth,
        };
        intra::predict_16x16(&mut target, mode, usable.whole())?;
        dc = Some(luma_dc(&levels.luma_dc, context.scan, scale, qp));
    }
    for (block, levels) in BLOCK_ORDER.into_iter().zip(levels.luma.chunks_exact(16)) {
        let (x, y) = (block % 4, block / 4);
        let at = origin + y * 4 * stride + x * 4;
        let mut coeffs = [0; 16];
        let has_residual = match (dc, usable) {
            (Some(dc), _) => {
                if total_coeff[block] > 0 {
                    scale_4x4(&levels[..15], 1, context.scan, scale, qp, &mut coeffs);
                }
                coeffs[0] = dc[block];
                dc[block] != 0 || total_coeff[block] > 0
            }
            (None, None) => {
                if total_coeff[block] > 0 {
                    scale_4x4(levels, 0, context.scan, scale, qp, &mut coeffs);
                }
                total_coeff[block] > 0
            }
            (None, Some(usable)) => {
                let (available, top_right) = usable.of_block(x, y, 1);
                let mut target = Target {
                    plane,
                    at,
                    stride,
                    depth,
                };
                let mode = current.intra_modes[block];
                intra::predict_4x4(&mut target, mode, available, top_right)?;
                if current.kind == Kind::Switching {
                    switch_block(plane, place, block, levels, current, context);
                    continue;
                }
                scale_4x4(levels, 0, context.scan, scale, qp, &mut coeffs);
                total_coeff[block] > 0
            }
        };
        if has_residual {
            add_residual_4x4(&mut coeffs, plane, at, stride, depth);
        }
    }
    Ok(())
}

/// The same as [`reconstruct_luma`] for a lossless macroblock.
fn lossless_luma<S: Sample>(
    plane: &mut [S],
    place: Place,
    usable: Option<&Usable>,
    current: &Macroblock,
    context: &SliceContext,
    levels: &Levels,
    mode: LumaMode,
) -> Result<()> {
    let Place { at, stride, depth } = place;
    let direction = |mode: u8| match mode {
        0 => Some(Direction::Vertical),
        1 => Some(Direction::Horizontal),
        _ => None,
    };
    let scan = &context.scan.blocks_4x4;
    if let (LumaMode::Intra16x16(mode), Some(usable)) = (mode, usable) {
        let mut target = Target {
            plane,
            at,
            stride,
            depth,
        };
        intra::predict_16x16(&mut target, mode, usable.whole())?;
        // The differences add up over the whole macroblock.
        let mut all = [0; 256];
        for (block, levels) in BLOCK_ORDER.into_iter().zip(levels.luma.chunks_exact(16)) {
            let first = block / 4 * 4 * 16 + block % 4 * 4;
            place_levels(&levels[..15], 1, scan, 4, &mut all[first..], 16);
        }
        for (&level, &block) in levels.luma_dc.iter().zip(scan) {
            all[block / 4 * 4 * 16 + block % 4 * 4] = limit(level);
        }
        add_lossless(&mut all, 16, direction(mode), plane, at, stride, depth);
        return Ok(());
    }

    // The width of a block in samples and in 4x4 blocks.
    let (width, size) = if current.transform_8x8 {
        (8, 2)
    } else {
        (4, 1)
    };
    let blocks = BLOCK_ORDER.into_iter().step_by(size * size);
    for (block, levels) in blocks.zip(levels.luma.chunks_exact(width * width)) {
        let (x, y) = (block % 4, block / 4);
        let at = at + y * 4 * stride + x * 4;
        let mode = current.intra_modes[block];
        if let Some(usable) = usable {
            let (available, top_right) = usable.of_block(x, y, size);
            let mut target = Target {
                plane,
                at,
                stride,
                depth,
            };
            if current.transform_8x8 {
                intra::predict_8x8(&mut target, mode, available, top_right)?;
            } else {
                intra::predict_4x4(&mut target, mode, available, top_right)?;
            }
        }
        let mut differences = [0; 64];
        let differences = &mut differences[..width * width];
        let scan = match current.transform_8x8 {
            true => &context.scan.blocks_8x8[..],
            false => scan,
        };
        place_levels(levels, 0, scan, width, differences, width);
        let direction = usable.and_then(|_| direction(mode));
        add_lossless(differences, width, direction, plane, at, stride, depth);
    }
    Ok(())
}

/// The same as [`add_chroma`] for a lossless macroblock.
fn add_lossless_chroma<S: Sample>(
    plane: &mut [S],
    place: Place,
    format: ChromaFormat,
    component: usize,
    current: &Macroblock,
    context: &SliceContext,
    levels: &Levels,
) {
    if current.coded_block_pattern >> 4 == 0 {
        return;
    }
    let Place { at, stride, depth } = place;
    // Where the DC level of each block is.
    let dc_scan = match format {
        ChromaFormat::Yuv420 => &[0, 1, 2, 3][..],
        ChromaFormat::Yuv422 => &CHROMA_DC_SCAN_422,
        ChromaFormat::Yuv444 => unreachable!("chroma is coded like luma"),
    };
    let mut all = [0; 128];
    let all = &mut all[..dc_scan.len() * 16];
    for (block, &dc) in dc_scan.iter().enumerate() {
        let first = block / 2 * 4 * 8 + block % 2 * 4;
        let ac = &levels.chroma_ac[component][block][..15];
        place_levels(ac, 1, &context.scan.blocks_4x4, 4, &mut all[first..], 8);
        all[first] = limit(levels.chroma_dc[component][dc]);
    }
    let direction = match current.intra_chroma_mode {
        1 if current.is_intra() => Some(Direction::Horizontal),
        2 if current.is_intra() => Some(Direction::Vertical),
        _ => None,
    };
    add_lossless(all, 8, direction, plane, at, stride, depth);
}

/// Adds the residual of a chroma component to the prediction.
fn add_chroma<S: Sample>(
    plane: &mut [S],
    place: Place,
    format: ChromaFormat,
    component: usize,
    current: &Macroblock,
    context: &SliceContext,
    levels: &Levels,
) {
    let Place {
        at: origin,
        stride,
        depth,
    } = place;
    let offset = context.chroma_qp_index_offset[component];
    let qp = (chroma_qp(current.qp, offset, depth) + qp_offset(depth)) as u8;
    let kind = if current.is_intra() { 0 } else { 3 };
    let scale = &context.level_scale.scale_4x4[kind + 1 + component];
    let levels_dc = &levels.chroma_dc[component];
    let (dc_420, dc_422);
    let dc: &[i32] = match format {
        ChromaFormat::Yuv420 => {
            let [a, b, c, d, ..] = *levels_dc;
            dc_420 = chroma_dc(&[a, b, c, d], scale, qp);
            &dc_420
        }
        ChromaFormat::Yuv422 => {
            dc_422 = chroma_dc_422(levels_dc, scale, qp);
            &dc_422
        }
        ChromaFormat::Yuv444 => unreachable!("chroma is coded like luma"),
    };
    for (block, &dc) in dc.iter().enumerate() {
        if dc == 0 && current.total_coeff[16 * (1 + component) + block] == 0 {
            continue;
        }
        let mut coeffs = [0; 16];
        scale_4x4(
            &levels.chroma_ac[component][block][..15],
            1,
            context.scan,
            scale,
            qp,
            &mut coeffs,
        );
        coeffs[0] = dc;
        let at = origin + block / 2 * 4 * stride + block % 2 * 4;
        add_residual_4x4(&mut coeffs, plane, at, stride, depth);
    }
}

impl Usable {
    /// For blocks of the size of the macroblock.
    pub(crate) fn whole(&self) -> Available {
        Available {
            left: self.left == [true; 2],
            top: self.above,
            top_left: self.above_left,
        }
    }

    /// Which samples there are around a luma block for intra prediction, and
    /// whether those above and to the right are among them. The position and
    /// size are in units of 4x4 blocks.
    pub(crate) fn of_block(&self, x: usize, y: usize, size: usize) -> (Available, bool) {
        let available = Available {
            left: x > 0 || self.left[y / 2],
            top: y > 0 || self.above,
            top_left: match (x, y) {
                (0, 0) => self.above_left,
                (0, 2) => self.left_middle,
                (0, _) => self.left[y / 2],
                (_, 0) => self.above,
                _ => true,
            },
        };
        let top_right = match (x + size, y) {
            (4, 0) => self.above_right,
            (_, 0) => self.above,
            (4, _) => false,
            // Within the macroblock, only the block that starts the next 8x8
            // block comes later.
            _ => (x, y % 2) != (1, 1),
        };
        (available, top_right)
    }
}
