//! Reading the syntax elements of macroblocks, with CAVLC or CABAC
//! (clause 7.3.5; binarization and contexts from clause 9.3.2 and 9.3.3.1).

use crate::bits::BitReader;
use crate::cabac::Cabac;
use crate::cavlc::{self, Context, Part};
use crate::error::{Error, Result};
use crate::frame::ChromaFormat;
use crate::macroblock::SliceDecoder;
use crate::neighbours::{Beside, Neighbours};
use crate::partitions;
use crate::picture::{Kind, Macroblock};
use crate::sample::qp_offset;
use crate::slice::SliceType;

/// `coded_block_pattern` of Intra_4x4 macroblocks for each `codeNum`
/// (Table 9-4 for ChromaArrayType 1 and 2).
pub(crate) const INTRA_CBP: [u8; 48] = [
    47, 31, 15, 0, 23, 27, 29, 30, 7, 11, 13, 14, 39, 43, 45, 46, 16, 3, 5, 10, 12, 19, 21, 26, 28,
    35, 37, 42, 44, 1, 2, 4, 8, 17, 18, 20, 24, 6, 9, 22, 25, 32, 33, 34, 36, 40, 38, 41,
];

/// The same for inter macroblocks.
pub(crate) const INTER_CBP: [u8; 48] = [
    0, 16, 1, 2, 4, 8, 32, 3, 5, 10, 12, 15, 47, 7, 11, 13, 14, 6, 9, 31, 35, 37, 42, 44, 33, 34,
    36, 40, 39, 43, 45, 46, 17, 18, 20, 24, 19, 21, 26, 28, 23, 27, 29, 30, 22, 25, 38, 41,
];

/// The same without chroma or with chroma that is coded like luma
/// (ChromaArrayType 0 and 3), first for intra macroblocks
/// and then for inter ones.
const LUMA_CBP: [[u8; 16]; 2] = [
    [15, 0, 7, 11, 13, 14, 3, 5, 10, 12, 1, 2, 4, 8, 6, 9],
    [0, 1, 2, 4, 8, 3, 5, 10, 12, 15, 7, 11, 13, 14, 6, 9],
];

/// The entropy decoder of a slice.
#[allow(clippy::large_enum_variant)] // There is only one at a time.
pub(crate) enum Entropy<'a> {
    Cavlc(BitReader<'a>),
    Cabac(Cabac<'a>),
}

/// A block of transform coefficient levels.
#[derive(Debug, Clone, Copy)]
pub(crate) enum ResidualBlock {
    // Luma blocks start with the plane, because those of Cb and Cr in 4:4:4
    // are coded in the same way.
    /// Luma DC of an Intra_16x16 macroblock.
    LumaDc(usize),
    /// Luma AC of an Intra_16x16 macroblock, with the raster position.
    LumaAc(usize, usize),
    /// All 16 luma levels, with the raster position.
    Luma(usize, usize),
    /// The 64 levels of an 8x8 block, with the raster position of its first
    /// 4x4 block. Only for CABAC.
    Luma8x8(usize, usize),
    /// Chroma DC of Cb (0) or Cr (1).
    ChromaDc(usize),
    /// Chroma AC: component and raster position.
    ChromaAc(usize, usize),
}

impl<T: Copy> Beside<T> {
    /// `condTermFlagA + weight * condTermFlagB`, where the flag is `missing`
    /// for a macroblock that is not available.
    pub(crate) fn increment(
        &self,
        missing: bool,
        weight: usize,
        test: impl Fn(T) -> bool,
    ) -> usize {
        let flag = |value: Option<T>| usize::from(value.map_or(missing, &test));
        flag(self.left) + weight * flag(self.above)
    }
}

impl<'a> SliceDecoder<'a> {
    /// `mb_skip_flag`, which only CABAC has.
    pub(crate) fn skip_flag(&mut self, neighbours: &Neighbours) -> bool {
        let increment = neighbours
            .macroblocks_beside(self.picture)
            .increment(false, 1, |mb| mb.kind != Kind::Skipped);
        let first = if self.context.is_b() { 24 } else { 11 };
        match &mut self.entropy {
            Entropy::Cavlc(_) => unreachable!("CAVLC has mb_skip_run"),
            Entropy::Cabac(cabac) => cabac.decision(first + increment),
        }
    }

    /// `base_mode_flag`.
    pub(crate) fn base_mode_flag(&mut self, neighbours: &Neighbours) -> Result<bool> {
        let increment = neighbours
            .macroblocks_beside(self.picture)
            .increment(true, 1, |mb| !mb.base_mode);
        self.layer_flag(1024 + increment)
    }

    /// `motion_prediction_flag_l0` or `motion_prediction_flag_l1`.
    pub(crate) fn motion_prediction_flag(&mut self, list: usize) -> Result<bool> {
        self.layer_flag(1027 + list)
    }

    /// `residual_prediction_flag`.
    pub(crate) fn residual_prediction_flag(&mut self, base_mode: bool) -> Result<bool> {
        self.layer_flag(1029 + usize::from(!base_mode))
    }

    fn layer_flag(&mut self, context: usize) -> Result<bool> {
        match &mut self.entropy {
            Entropy::Cavlc(reader) => reader.flag(),
            Entropy::Cabac(cabac) => Ok(cabac.decision(context)),
        }
    }

    /// `mb_field_decoding_flag`. The arguments tell whether there are field
    /// macroblocks in the pair on the left and in the one above.
    pub(crate) fn field_flag(&mut self, left: Option<bool>, above: Option<bool>) -> Result<bool> {
        match &mut self.entropy {
            Entropy::Cavlc(reader) => reader.flag(),
            Entropy::Cabac(cabac) => {
                let increment = Beside { left, above }.increment(false, 1, |is_field| is_field);
                Ok(cabac.decision(70 + increment))
            }
        }
    }

    /// `mb_type`.
    pub(crate) fn mb_type(&mut self, neighbours: &Neighbours) -> Result<u8> {
        let slice_type = self.context.slice_type;
        let beside = neighbours.macroblocks_beside(self.picture);
        let increment = match slice_type {
            SliceType::I => beside.increment(false, 1, |mb| {
                !matches!(mb.kind, Kind::Intra4x4 | Kind::Intra8x8) || mb.base_mode
            }),
            _ => beside.increment(false, 1, |mb| {
                !matches!(mb.kind, Kind::Skipped | Kind::Direct)
            }),
        };
        let cabac = match &mut self.entropy {
            Entropy::Cavlc(reader) => {
                let max = match slice_type {
                    SliceType::I => 25 + u32::from(self.context.has_switching_type()),
                    SliceType::B => 23 + 25,
                    _ => 5 + 25,
                };
                return Ok(reader.ue_max(max, "mb_type")? as u8);
            }
            Entropy::Cabac(cabac) => cabac,
        };
        Ok(match slice_type {
            SliceType::I => {
                if !cabac.decision(3 + increment) {
                    0
                } else {
                    intra_16x16_or_pcm(cabac, [6, 7, 8, 9, 10])
                }
            }
            SliceType::B => {
                if !cabac.decision(27 + increment) {
                    return Ok(0);
                }
                if !cabac.decision(27 + 3) {
                    return Ok(1 + u8::from(cabac.decision(27 + 5)));
                }
                let mut bits = u8::from(cabac.decision(27 + 4));
                for _ in 0..3 {
                    bits = bits << 1 | u8::from(cabac.decision(27 + 5));
                }
                match bits {
                    0..8 => 3 + bits,
                    13 => 23 + intra_mb_type(cabac, 32),
                    14 => 11,
                    15 => 22,
                    _ => (bits << 1 | u8::from(cabac.decision(27 + 5))) - 4,
                }
            }
            _ => {
                if cabac.decision(14) {
                    5 + intra_mb_type(cabac, 17)
                } else if cabac.decision(15) {
                    2 - u8::from(cabac.decision(17))
                } else {
                    3 * u8::from(cabac.decision(16))
                }
            }
        })
    }

    /// `sub_mb_type`.
    pub(crate) fn sub_mb_type(&mut self) -> Result<u8> {
        let is_b = self.context.is_b();
        let cabac = match &mut self.entropy {
            Entropy::Cavlc(reader) => {
                let max = if is_b { 12 } else { 3 };
                return Ok(reader.ue_max(max, "sub_mb_type")? as u8);
            }
            Entropy::Cabac(cabac) => cabac,
        };
        let mut bit = |context: usize| u8::from(cabac.decision(context));
        Ok(if !is_b {
            if bit(21) == 1 {
                0
            } else if bit(22) == 0 {
                1
            } else {
                3 - bit(23)
            }
        } else if bit(36) == 0 {
            0
        } else if bit(37) == 0 {
            1 + bit(39)
        } else if bit(38) == 0 {
            3 + (bit(39) << 1 | bit(39))
        } else if bit(39) == 1 {
            11 + bit(39)
        } else {
            7 + (bit(39) << 1 | bit(39))
        })
    }

    /// `ref_idx_l0` or `ref_idx_l1` for the 8x8 block `block`.
    pub(crate) fn ref_idx(
        &mut self,
        neighbours: &Neighbours,
        current: &Macroblock,
        list: usize,
        block: usize,
    ) -> Result<u8> {
        let max = self.context.references[list].len() as u32 - 1;
        if max == 0 {
            return Ok(0);
        }
        let increment = neighbours
            .beside(self.picture, current, block, (2, 2), |mb, block| {
                // Indices of fields are twice as high as those of frames.
                let zero = i8::from(mb.is_field && !current.is_field);
                let is_derived = mb.direct_blocks | mb.inherited_blocks[list];
                mb.ref_idx[list][block] > zero && !mb.base_mode && is_derived >> block & 1 == 0
            })
            .increment(false, 2, |above_zero| above_zero);
        match &mut self.entropy {
            Entropy::Cavlc(reader) if max == 1 => Ok(u8::from(!reader.flag()?)),
            Entropy::Cavlc(reader) => Ok(reader.ue_max(max, "ref_idx")? as u8),
            Entropy::Cabac(cabac) => {
                let mut index = 0;
                let mut context = 54 + increment;
                while cabac.decision(context) {
                    index += 1;
                    if index > max {
                        return Err(Error::Invalid("ref_idx"));
                    }
                    context = if index == 1 { 58 } else { 59 };
                }
                Ok(index as u8)
            }
        }
    }

    /// `mvd_l0` or `mvd_l1` for the partition whose first 4x4 block is `block`.
    pub(crate) fn motion_vector_difference(
        &mut self,
        neighbours: &Neighbours,
        current: &Macroblock,
        list: usize,
        block: usize,
    ) -> Result<[i32; 2]> {
        // The widest range any level allows is -2048 to 2047.75.
        const RANGE: std::ops::RangeInclusive<i32> = -16384..=16383;

        let beside = neighbours.beside(self.picture, current, block, (4, 4), |mb, block| {
            let [x, y] = mb.vector_differences[list][block].map(u32::from);
            // Lines of a field are twice as far apart as those of a frame.
            match (mb.is_field, current.is_field) {
                (true, false) => [x, 2 * y],
                (false, true) => [x, y / 2],
                _ => [x, y],
            }
        });
        let mut difference = [0; 2];
        for (component, value) in difference.iter_mut().enumerate() {
            *value = match &mut self.entropy {
                Entropy::Cavlc(reader) => reader.se()?,
                Entropy::Cabac(cabac) => {
                    let size = |d: Option<[u32; 2]>| d.map_or(0, |d| d[component]);
                    let increment = match size(beside.left) + size(beside.above) {
                        0..3 => 0,
                        3..33 => 1,
                        _ => 2,
                    };
                    cabac.motion_vector_difference(40 + 7 * component, increment)?
                }
            };
            if !RANGE.contains(value) {
                return Err(Error::Invalid("motion vector difference"));
            }
        }
        Ok(difference)
    }

    /// `prev_intra4x4_pred_mode_flag` and `rem_intra4x4_pred_mode`, which is
    /// `None` if the flag is set.
    pub(crate) fn remaining_intra_mode(&mut self) -> Result<Option<u8>> {
        match &mut self.entropy {
            Entropy::Cavlc(reader) => Ok(if reader.flag()? {
                None
            } else {
                Some(reader.bits(3)? as u8)
            }),
            Entropy::Cabac(cabac) => Ok(if cabac.decision(68) {
                None
            } else {
                Some((0..3).map(|i| u8::from(cabac.decision(69)) << i).sum())
            }),
        }
    }

    /// `intra_chroma_pred_mode`.
    pub(crate) fn intra_chroma_mode(&mut self, neighbours: &Neighbours) -> Result<u8> {
        let increment = neighbours
            .macroblocks_beside(self.picture)
            .increment(false, 1, |mb| mb.intra_chroma_mode != 0 && !mb.base_mode);
        match &mut self.entropy {
            Entropy::Cavlc(reader) => Ok(reader.ue_max(3, "intra_chroma_pred_mode")? as u8),
            Entropy::Cabac(cabac) => {
                if !cabac.decision(64 + increment) {
                    return Ok(0);
                }
                let mut mode = 1;
                while mode < 3 && cabac.decision(67) {
                    mode += 1;
                }
                Ok(mode)
            }
        }
    }

    /// `transform_size_8x8_flag`.
    pub(crate) fn transform_8x8_flag(&mut self, neighbours: &Neighbours) -> Result<bool> {
        let increment = neighbours
            .macroblocks_beside(self.picture)
            .increment(false, 1, |mb| mb.transform_8x8);
        match &mut self.entropy {
            Entropy::Cavlc(reader) => reader.flag(),
            Entropy::Cabac(cabac) => Ok(cabac.decision(399 + increment)),
        }
    }

    /// `coded_block_pattern`.
    pub(crate) fn coded_block_pattern(
        &mut self,
        neighbours: &Neighbours,
        is_intra: bool,
    ) -> Result<u8> {
        if let Entropy::Cavlc(reader) = &mut self.entropy {
            if !self.context.has_chroma {
                let code = reader.ue_max(15, "coded_block_pattern")? as usize;
                return Ok(LUMA_CBP[usize::from(!is_intra)][code]);
            }
            let mut code = reader.ue_max(48, "coded_block_pattern")? as usize;
            if self.level_range.is_some()
                && self.layer.as_ref().is_some_and(|l| l.can_copy_pattern())
            {
                // Clause G.9.1: the first code stands for the same as beside.
                let beside = neighbours.macroblocks_beside(self.picture);
                match code.checked_sub(1) {
                    Some(other) => code = other,
                    None => {
                        let pattern = |mb: &Macroblock| match mb.kind {
                            Kind::Pcm if !mb.base_mode => 0,
                            _ => mb.coded_block_pattern,
                        };
                        return Ok(beside.left.or(beside.above).map_or(0, pattern));
                    }
                }
            }
            if code > 47 {
                return Err(Error::Invalid("coded_block_pattern"));
            }
            return Ok(if is_intra { INTRA_CBP } else { INTER_CBP }[code]);
        }
        let mut partial = Macroblock::new(None);
        for block in 0..4 {
            let increment = neighbours
                .beside(self.picture, &partial, block, (2, 2), |mb, block| {
                    mb.coded_block_pattern >> block & 1 == 0
                })
                .increment(false, 2, |is_zero| is_zero);
            let bit = self.cabac().decision(73 + increment);
            partial.coded_block_pattern |= u8::from(bit) << block;
        }
        if !self.context.has_chroma {
            return Ok(partial.coded_block_pattern);
        }
        let chroma = |mb: &Macroblock| mb.coded_block_pattern >> 4;
        let beside = neighbours.macroblocks_beside(self.picture);
        let first = 77 + beside.increment(false, 2, |mb| chroma(mb) != 0);
        let second = 81 + beside.increment(false, 2, |mb| chroma(mb) == 2);
        let cabac = self.cabac();
        let chroma = if !cabac.decision(first) {
            0
        } else {
            1 + u8::from(cabac.decision(second))
        };
        Ok(partial.coded_block_pattern | chroma << 4)
    }

    fn cabac(&mut self) -> &mut Cabac<'a> {
        match &mut self.entropy {
            Entropy::Cabac(cabac) => cabac,
            Entropy::Cavlc(_) => unreachable!("only called for CABAC"),
        }
    }

    /// `mb_qp_delta`.
    pub(crate) fn qp_delta(&mut self) -> Result<i32> {
        let increment = usize::from(self.previous_qp_changed);
        let half_offset = i32::from(qp_offset(self.picture.format.luma_depth)) / 2;
        let delta = match &mut self.entropy {
            Entropy::Cavlc(reader) => reader.se()?,
            Entropy::Cabac(cabac) => {
                let mut code = 0;
                let mut context = 60 + increment;
                while cabac.decision(context) {
                    code += 1;
                    if code > 52 + 2 * half_offset {
                        return Err(Error::Invalid("mb_qp_delta"));
                    }
                    context = if code == 1 { 62 } else { 63 };
                }
                if code % 2 == 1 {
                    (code + 1) / 2
                } else {
                    -(code / 2)
                }
            }
        };
        if !(-26 - half_offset..=25 + half_offset).contains(&delta) {
            return Err(Error::Invalid("mb_qp_delta"));
        }
        Ok(delta)
    }

    /// The samples of an I_PCM macroblock. Without chroma, only those of luma
    /// are read. `out` has room for those of all planes.
    pub(crate) fn pcm_samples(&mut self, out: &mut [u16]) -> Result<()> {
        let format = self.picture.format;
        let (luma, chroma) = out.split_at_mut(256);
        let has_chroma = self.context.has_chroma || self.context.is_444;
        let parts = [
            (luma, format.luma_depth),
            (
                if has_chroma { chroma } else { &mut [] },
                format.chroma_depth,
            ),
        ];
        #[cfg(test)]
        if let Entropy::Cabac(Cabac {
            script: Some(script),
            ..
        }) = &mut self.entropy
        {
            for (samples, depth) in parts {
                script.pcm_samples(samples, depth);
            }
            return Ok(());
        }
        let read = |reader: &mut BitReader| {
            for (samples, depth) in parts {
                for sample in samples {
                    *sample = reader.bits(depth.into())? as u16;
                }
            }
            Ok(())
        };
        match &mut self.entropy {
            Entropy::Cavlc(reader) => {
                reader.align_zero()?;
                read(reader)
            }
            Entropy::Cabac(cabac) => cabac.pcm_samples(read),
        }
    }

    /// Reads a block of levels into `coeffs`, which holds zeros, and notes in
    /// `current` how many there are.
    pub(crate) fn residual_block(
        &mut self,
        neighbours: &Neighbours,
        current: &mut Macroblock,
        block: ResidualBlock,
        coeffs: &mut [i32],
    ) -> Result<()> {
        let is_422 = self.picture.format.chroma == ChromaFormat::Yuv422;
        // The plane, the position in it and the size of a macroblock in blocks. DC blocks use the CAVLC context of block 0.
        let chroma_size = (2, if is_422 { 4 } else { 2 });
        let (plane, position, size) = match block {
            ResidualBlock::LumaDc(plane) => (plane, 0, (4, 4)),
            ResidualBlock::LumaAc(plane, position)
            | ResidualBlock::Luma(plane, position)
            | ResidualBlock::Luma8x8(plane, position) => (plane, position, (4, 4)),
            ResidualBlock::ChromaDc(component) => (1 + component, 0, chroma_size),
            ResidualBlock::ChromaAc(component, position) => (1 + component, position, chroma_size),
        };
        let first = 16 * plane;
        let is_8x8 = matches!(block, ResidualBlock::Luma8x8(..));
        let mut counts =
            neighbours.beside(self.picture, current, position, size, |mb, position| {
                // The flag of an 8x8 block only depends on others of that size.
                match is_8x8 && !mb.transform_8x8 && mb.kind != Kind::Pcm {
                    true => 0,
                    false => mb.total_coeff[first + position],
                }
            });
        if self.partitions.is_some() && !matches!(block, ResidualBlock::ChromaDc(_)) {
            // Partition B must not depend on partition C with constrained intra prediction.
            // From 2010 on, the specification counts these blocks as not available. This
            // follows the editions before and the reference software, because any stream
            // with data partitioning is likely to do so.
            let hides_inter = self.context.constrained_intra_pred && current.is_intra();
            let states = neighbours.beside(self.picture, current, position, size, |mb, _| {
                let is_hidden = hides_inter && !mb.is_intra();
                (is_hidden, mb.has_lost_levels && mb.kind != Kind::Pcm)
            });
            for (count, state) in [
                (&mut counts.left, states.left),
                (&mut counts.above, states.above),
            ] {
                match state {
                    Some((true, _)) => *count = Some(0),
                    Some((_, true)) => return Err(partitions::LOST),
                    _ => {}
                }
            }
        }
        // Bit of a DC block in `coded_dc`.
        let dc_bit = match block {
            ResidualBlock::LumaDc(plane) => Some(plane),
            ResidualBlock::ChromaDc(component) => Some(1 + component),
            _ => None,
        };

        // In SVC streams, a slice can have a part of the levels only.
        let mut range = (0, coeffs.len() - 1);
        let mut part = Part::Whole;
        if let (Some((start, end)), None) = (self.level_range, dc_bit) {
            let is_ac = matches!(
                block,
                ResidualBlock::LumaAc(..) | ResidualBlock::ChromaAc(..)
            );
            range = match (is_8x8, is_ac) {
                (true, _) => (4 * start, 4 * end + 3),
                (_, true) if end == 0 => return Err(Error::Invalid("coded_block_pattern")),
                (_, true) => (start.max(1) - 1, end - 1),
                _ => (start, end),
            };
            part = Part::Range {
                range,
                size: end - start + 1,
            };
        }

        let total = match &mut self.entropy {
            Entropy::Cavlc(reader) => {
                let context = match block {
                    ResidualBlock::ChromaDc(_) if is_422 => Context::ChromaDc422,
                    ResidualBlock::ChromaDc(_) => Context::ChromaDc,
                    _ => Context::Neighbours(match (counts.left, counts.above) {
                        (Some(left), Some(above)) => (left + above + 1) >> 1,
                        (Some(count), None) | (None, Some(count)) => count,
                        (None, None) => 0,
                    }),
                };
                cavlc::residual_block(reader, context, part, coeffs)?
            }
            Entropy::Cabac(_) => {
                // Clause 9.3.3.1.1.9: blocks that were not coded count as 0,
                // and those outside the slice as 1 for intra macroblocks.
                let missing = current.is_intra() && !current.base_mode;
                let increment = match dc_bit {
                    Some(bit) => {
                        neighbours
                            .macroblocks_beside(self.picture)
                            .increment(missing, 2, |mb| mb.coded_dc >> bit & 1 == 1)
                    }
                    None => counts.increment(missing, 2, |count| count > 0),
                };
                let (plane, category) = match block {
                    ResidualBlock::LumaDc(plane) => (plane, 0),
                    ResidualBlock::LumaAc(plane, _) => (plane, 1),
                    ResidualBlock::Luma(plane, _) => (plane, 2),
                    ResidualBlock::ChromaDc(_) => (0, 3),
                    ResidualBlock::ChromaAc(..) => (0, 4),
                    ResidualBlock::Luma8x8(plane, _) => (plane, 5),
                };
                // Except in 4:4:4, 8x8 blocks have no flag, because
                // `coded_block_pattern` says it all.
                let increment = (!is_8x8 || self.context.is_444).then_some(increment);
                let is_field = self.context.parity.is_some();
                self.cabac()
                    .residual_block(plane, category, increment, is_field, range, coeffs)?
            }
        };
        match (dc_bit, block) {
            (Some(bit), _) => current.coded_dc |= u8::from(total > 0) << bit,
            (None, ResidualBlock::Luma8x8(..)) => {
                for i in [0, 1, 4, 5] {
                    current.total_coeff[first + position + i] = total;
                }
            }
            (None, _) => current.total_coeff[first + position] = total,
        }
        Ok(())
    }
}

/// `mb_type` of an intra macroblock in a P or B slice, from 0 for I_NxN.
/// `first` is the first context of the suffix.
fn intra_mb_type(cabac: &mut Cabac, first: usize) -> u8 {
    if !cabac.decision(first) {
        return 0;
    }
    intra_16x16_or_pcm(
        cabac,
        [first + 1, first + 2, first + 2, first + 3, first + 3],
    )
}

/// The part of `mb_type` after the bin that excludes I_NxN. The contexts are
/// for the luma pattern, the two bins of the chroma pattern and those of the
/// prediction mode.
fn intra_16x16_or_pcm(cabac: &mut Cabac, contexts: [usize; 5]) -> u8 {
    if cabac.terminate() {
        return 25;
    }
    let mut bit = |i: usize| u8::from(cabac.decision(contexts[i]));
    let luma = bit(0);
    let mut chroma = bit(1);
    if chroma == 1 {
        chroma += bit(2);
    }
    let mode = bit(3) << 1 | bit(4);
    1 + 12 * luma + 4 * chroma + mode
}
