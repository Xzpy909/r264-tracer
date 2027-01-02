//! Writing the syntax elements of macroblocks (clause 7.3.5; binarization and
//! contexts from clause 9.3.2 and 9.3.3.1). This is the reverse of
//! [`crate::syntax`].

use super::cabac::{self, CabacEncoder, Symbols};
use super::cavlc::{self, CavlcEncoder};
use super::quantize::Levels;
use crate::cavlc::Context;
use crate::macroblock::BLOCK_ORDER;
use crate::motion::{
    B_LISTS, B_SUB_TYPES, LARGE_PARTITIONS, Lists, Partition, SMALL_PARTITIONS, Surroundings,
    mark_done,
};
use crate::neighbours::Neighbours;
use crate::picture::{Kind, Macroblock, Picture};
use crate::slice::SliceType;
use crate::syntax::{INTER_CBP, INTRA_CBP};

/// How an inter macroblock is divided.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Shape {
    /// Index into [`LARGE_PARTITIONS`].
    Large(usize),
    /// 8x8 blocks, with an index into [`SMALL_PARTITIONS`] for each.
    Small([usize; 4]),
}

impl Shape {
    /// The partitions in the order in which they are coded.
    pub fn partitions(self) -> impl Iterator<Item = Partition> {
        let (large, small) = match self {
            Shape::Large(shape) => (LARGE_PARTITIONS[shape], None),
            Shape::Small(shapes) => (&[][..], Some(shapes)),
        };
        let small = small.into_iter().flat_map(|shapes| {
            (0..4).flat_map(move |i| {
                let parts = SMALL_PARTITIONS[shapes[i]].iter();
                parts.map(move |part| part.within(Partition::of_8x8(i)))
            })
        });
        large.iter().copied().chain(small)
    }

    /// Whether the partitions have a preferred neighbour.
    pub fn is_half(self) -> bool {
        matches!(self, Shape::Large(1 | 2))
    }

    /// Whether the macroblock can have the 8x8 transform.
    pub fn allows_8x8(self) -> bool {
        matches!(self, Shape::Large(_) | Shape::Small([0, 0, 0, 0]))
    }
}

/// What a macroblock is, besides what [`Macroblock`] tells.
#[derive(Clone)]
pub(super) struct Coded {
    /// With the number of levels in each block, which have to fit to its
    /// `coded_block_pattern`.
    pub macroblock: Macroblock,
    pub levels: Levels,
    /// `Intra16x16PredMode`, for macroblocks of that kind.
    pub mode_16x16: u8,
    /// Of inter macroblocks.
    pub shape: Shape,
}

impl Coded {
    /// One without levels so far.
    pub fn new(macroblock: Macroblock, shape: Shape) -> Coded {
        Coded {
            macroblock,
            levels: Levels::new(),
            mode_16x16: 0,
            shape,
        }
    }

    /// Takes over the chroma of another intra macroblock.
    pub fn take_chroma(&mut self, other: &Coded) {
        let (mb, from) = (&mut self.macroblock, &other.macroblock);
        mb.intra_chroma_mode = from.intra_chroma_mode;
        mb.total_coeff[16..].copy_from_slice(&from.total_coeff[16..]);
        mb.coded_dc |= from.coded_dc & !1;
        mb.coded_block_pattern |= from.coded_block_pattern & !15;
        self.levels.chroma_dc = other.levels.chroma_dc;
        self.levels.chroma_ac = other.levels.chroma_ac;
    }
}

/// Whether the stream has a quantizer and levels for a macroblock.
fn has_levels(mb: &Macroblock) -> bool {
    mb.kind == Kind::Intra16x16 || mb.coded_block_pattern != 0
}

/// Gives a macroblock the quantizer that decoders take for it. Without levels, that is the
/// one of the `last` macroblock, because the stream does not tell another one. To the
/// deblocking filter, I_PCM has a quantizer of 0, and the next macroblock does not notice.
pub(super) fn follow_qp(mb: &mut Macroblock, last: &mut i8) {
    if mb.kind == Kind::Pcm {
        return;
    }
    if !has_levels(mb) {
        mb.qp = *last;
    }
    *last = mb.qp;
}

/// The entropy encoder of a slice, or something in its place for CABAC.
#[allow(clippy::large_enum_variant)] // There are only few at a time.
pub(super) enum Entropy<C = CabacEncoder> {
    Cavlc(CavlcEncoder),
    Cabac(C),
}

/// A place in a slice to go back to.
#[allow(clippy::large_enum_variant)] // There is only one at a time.
pub(super) enum Mark {
    Cavlc(cavlc::Mark),
    Cabac(cabac::Mark),
}

impl Entropy {
    /// Takes note of the current place.
    pub fn mark(&self) -> Mark {
        match self {
            Entropy::Cavlc(cavlc) => Mark::Cavlc(cavlc.mark()),
            Entropy::Cabac(cabac) => Mark::Cabac(cabac.mark()),
        }
    }

    /// Drops everything after a place.
    pub fn go_back(&mut self, mark: Mark) {
        match (self, mark) {
            (Entropy::Cavlc(cavlc), Mark::Cavlc(mark)) => cavlc.go_back(mark),
            (Entropy::Cabac(cabac), Mark::Cabac(mark)) => cabac.go_back(mark),
            _ => unreachable!("the mark comes from the same slice"),
        }
    }

    /// How many bits there are so far, give or take a few.
    pub fn bit_count(&self) -> usize {
        match self {
            Entropy::Cavlc(cavlc) => cavlc.writer.bit_count(),
            Entropy::Cabac(cabac) => cabac.bit_count(),
        }
    }

    /// Whether there was something that the profile does not allow.
    pub fn is_impossible(&self) -> bool {
        match self {
            Entropy::Cavlc(cavlc) => cavlc.is_impossible,
            Entropy::Cabac(_) => false,
        }
    }

    /// The samples of an I_PCM macroblock, after its type.
    pub fn pcm_samples<'a>(&mut self, rows: impl Iterator<Item = &'a [u8]>) {
        match self {
            Entropy::Cavlc(cavlc) => {
                cavlc.writer.align_with_zeros();
                rows.for_each(|row| cavlc.writer.bytes(row));
            }
            Entropy::Cabac(cabac) => cabac.pcm_samples(rows),
        }
    }

    /// `end_of_slice_flag` after each macroblock, or what CAVLC has in its place.
    pub fn end_of_macroblock(&mut self, is_last: bool) {
        match self {
            Entropy::Cavlc(cavlc) => {
                if is_last && cavlc.skip_run > 0 {
                    cavlc.end_of_run();
                }
            }
            Entropy::Cabac(cabac) => cabac.terminate(is_last),
        }
    }

    /// The bytes of the slice after its end.
    pub fn finish(self) -> Vec<u8> {
        match self {
            Entropy::Cavlc(cavlc) => cavlc.writer.finish(),
            Entropy::Cabac(cabac) => cabac.finish(),
        }
    }
}

/// `codeNum` for each `coded_block_pattern`.
const fn codes_of(patterns: &[u8; 48]) -> [u8; 48] {
    let mut codes = [0; 48];
    let mut i = 0;
    while i < 48 {
        codes[patterns[i] as usize] = i as u8;
        i += 1;
    }
    codes
}

static INTRA_CBP_CODES: [u8; 48] = codes_of(&INTRA_CBP);
static INTER_CBP_CODES: [u8; 48] = codes_of(&INTER_CBP);

/// Writes the macroblocks of a slice.
pub(super) struct MacroblockWriter<'a, C = CabacEncoder> {
    pub entropy: &'a mut Entropy<C>,
    pub picture: &'a Picture,
    pub neighbours: &'a Neighbours,
    pub slice_type: SliceType,
    /// Whether the profile has the 8x8 transform.
    pub has_8x8: bool,
    /// How many pictures there are in each reference list.
    pub references: [usize; 2],
    /// `QP` of the last macroblock, and whether it was different from the one before
    /// that.
    pub last_qp: i8,
    pub last_qp_changed: bool,
}

impl<C: Symbols> MacroblockWriter<'_, C> {
    fn is_b(&self) -> bool {
        self.slice_type == SliceType::B
    }

    /// `mb_skip_flag`, or what CAVLC has in its place.
    pub fn skip_flag(&mut self, is_skipped: bool) {
        if self.slice_type == SliceType::I {
            return;
        }
        let increment =
            self.neighbours
                .macroblocks_beside(self.picture)
                .increment(false, 1, |mb| mb.kind != Kind::Skipped);
        let first = if self.is_b() { 24 } else { 11 };
        match &mut *self.entropy {
            Entropy::Cavlc(cavlc) if is_skipped => cavlc.skip_run += 1,
            Entropy::Cavlc(cavlc) => cavlc.end_of_run(),
            Entropy::Cabac(cabac) => cabac.decision(first + increment, is_skipped),
        }
    }

    /// The start of `macroblock_layer()` for an I_PCM macroblock. Its samples have
    /// to follow.
    pub fn pcm(&mut self) {
        self.intra_type(None);
    }

    /// `macroblock_layer()` for the other kinds. `mb` is the macroblock in `coded` after
    /// [`follow_qp`], and gets what those after it need to know: the differences of motion
    /// vectors and the number of levels in each block.
    pub fn macroblock(&mut self, mb: &mut Macroblock, coded: &Coded) {
        self.before_levels(mb, coded);
        if has_levels(mb) {
            self.residual(mb, &coded.levels);
        }
    }

    /// The first part of it, up to the levels.
    pub fn before_levels(&mut self, mb: &mut Macroblock, coded: &Coded) {
        match mb.kind {
            Kind::Intra4x4 | Kind::Intra8x8 => {
                self.intra_type(Some((0, mb)));
                self.transform_8x8_flag(mb);
                let step = if mb.transform_8x8 { 4 } else { 1 };
                for block in BLOCK_ORDER.into_iter().step_by(step) {
                    self.intra_mode(mb, block);
                }
                self.intra_chroma_mode(mb);
            }
            Kind::Intra16x16 => {
                self.intra_type(Some((coded.mode_16x16, mb)));
                self.intra_chroma_mode(mb);
            }
            Kind::Direct => self.b_type(0),
            Kind::Inter => self.motion(mb, coded.shape),
            _ => unreachable!("the encoder does not choose these"),
        }
        if mb.kind != Kind::Intra16x16 {
            self.coded_block_pattern(mb);
        }
        let has_luma = mb.coded_block_pattern & 15 != 0;
        if matches!(mb.kind, Kind::Inter | Kind::Direct) && has_luma && coded.shape.allows_8x8() {
            self.transform_8x8_flag(mb);
        }
        if has_levels(mb) {
            self.qp_delta(mb.qp - self.last_qp);
        }
    }

    /// `mb_qp_delta`.
    fn qp_delta(&mut self, delta: i8) {
        // It wraps around, and there is one more on the negative side.
        let delta = (i32::from(delta) + 26).rem_euclid(52) - 26;
        let cabac = match &mut *self.entropy {
            Entropy::Cavlc(cavlc) => {
                cavlc.writer.se(delta);
                return;
            }
            Entropy::Cabac(cabac) => cabac,
        };
        let code = match delta {
            1.. => 2 * delta - 1,
            _ => -2 * delta,
        };
        let mut context = 60 + usize::from(self.last_qp_changed);
        for i in 0..code {
            cabac.decision(context, true);
            context = if i == 0 { 62 } else { 63 };
        }
        cabac.decision(context, false);
    }

    /// `transform_size_8x8_flag`, if there is one.
    fn transform_8x8_flag(&mut self, mb: &Macroblock) {
        if !self.has_8x8 {
            return;
        }
        let increment =
            self.neighbours
                .macroblocks_beside(self.picture)
                .increment(false, 1, |mb| mb.transform_8x8);
        match &mut *self.entropy {
            Entropy::Cavlc(cavlc) => _ = cavlc.writer.flag(mb.transform_8x8),
            Entropy::Cabac(cabac) => cabac.decision(399 + increment, mb.transform_8x8),
        }
    }

    /// `mb_type` of an inter macroblock, and `mb_pred()` or `sub_mb_pred()`.
    fn motion(&mut self, mb: &mut Macroblock, shape: Shape) {
        // CAVLC has a type that says that the index is 0 for all 8x8 blocks.
        let all_from_first = !self.is_b()
            && matches!(shape, Shape::Small(_))
            && mb.ref_idx[0] == [0; 4]
            && matches!(self.entropy, Entropy::Cavlc(_));
        if self.is_b() {
            self.b_types(mb, shape);
        } else {
            self.p_types(shape, all_from_first);
        }
        let uses = |mb: &Macroblock, list: usize, part: Partition| {
            let block = part.block_8x8();
            mb.ref_idx[list][block] >= 0 && mb.direct_blocks >> block & 1 == 0
        };
        // There is one reference index for each 8x8 block or larger partition.
        for list in 0..2 {
            let mut latest = None;
            for part in shape.partitions().filter(|&part| uses(mb, list, part)) {
                let is_new = latest.replace(part.block_8x8()) != Some(part.block_8x8());
                if is_new && !all_from_first {
                    self.reference_index(mb, list, part.block_8x8());
                }
            }
        }
        mb.vector_differences = [[[0; 2]; 16]; 2];
        for list in 0..2 {
            let mut done = 0;
            for part in shape.partitions() {
                if uses(mb, list, part) {
                    let around =
                        Surroundings::new(self.picture, self.neighbours, mb, list, done, part);
                    let (index, vector) = mb.motion(list, part.block());
                    let predicted = around.prediction(part, index, shape.is_half());
                    let difference = [vector.x - predicted.x, vector.y - predicted.y];
                    self.vector_difference(mb, list, part, difference);
                    let sizes = difference.map(|d| d.unsigned_abs().min(255) as u8);
                    part.fill(&mut mb.vector_differences[list], sizes);
                }
                mark_done(&mut done, part);
            }
        }
    }

    /// `mb_type` and `sub_mb_type` in P slices.
    fn p_types(&mut self, shape: Shape, all_from_first: bool) {
        let cabac = match &mut *self.entropy {
            Entropy::Cavlc(cavlc) => {
                match shape {
                    Shape::Large(shape) => _ = cavlc.writer.ue(shape as u32),
                    Shape::Small(shapes) => {
                        cavlc.writer.ue(3 + u32::from(all_from_first));
                        for shape in shapes {
                            cavlc.writer.ue(shape as u32);
                        }
                    }
                }
                return;
            }
            Entropy::Cabac(cabac) => cabac,
        };
        let bins: [(usize, bool); 3] = match shape {
            Shape::Large(0) => [(14, false), (15, false), (16, false)],
            Shape::Large(shape) => [(14, false), (15, true), (17, shape == 1)],
            Shape::Small(_) => [(14, false), (15, false), (16, true)],
        };
        for (context, bin) in bins {
            cabac.decision(context, bin);
        }
        if let Shape::Small(shapes) = shape {
            for shape in shapes {
                cabac.decision(21, shape == 0);
                if shape > 0 {
                    cabac.decision(22, shape > 1);
                }
                if shape > 1 {
                    cabac.decision(23, shape == 2);
                }
            }
        }
    }

    /// The same in B slices, for a macroblock that is not direct as a whole.
    fn b_types(&mut self, mb: &Macroblock, shape: Shape) {
        let lists = |block: usize| -> Lists {
            let uses = |list: usize| u8::from(mb.ref_idx[list][block] >= 0);
            uses(0) | uses(1) << 1
        };
        match shape {
            Shape::Large(0) => self.b_type(lists(0).into()),
            Shape::Large(shape) => {
                let both = [lists(0), lists(if shape == 1 { 2 } else { 1 })];
                let place = B_LISTS.iter().position(|lists| *lists == both);
                let place = place.expect("all pairs are there");
                self.b_type(4 + 2 * place + shape - 1);
            }
            Shape::Small(shapes) => {
                self.b_type(22);
                for (block, shape) in shapes.into_iter().enumerate() {
                    if mb.direct_blocks >> block & 1 == 1 {
                        self.b_sub_type(0);
                        continue;
                    }
                    let wanted = (shape, lists(block));
                    let place = B_SUB_TYPES.iter().position(|entry| *entry == wanted);
                    self.b_sub_type(1 + place.expect("all kinds are there"));
                }
            }
        }
    }

    /// `mb_type` of a B slice. 23 is only the start of that of intra macroblocks.
    fn b_type(&mut self, mb_type: usize) {
        let beside = self.neighbours.macroblocks_beside(self.picture);
        let is_direct = |mb: &Macroblock| matches!(mb.kind, Kind::Skipped | Kind::Direct);
        let increment = beside.increment(false, 1, |mb| !is_direct(mb));
        let cabac = match &mut *self.entropy {
            Entropy::Cavlc(cavlc) => {
                cavlc.writer.ue(mb_type as u32);
                return;
            }
            Entropy::Cabac(cabac) => cabac,
        };
        cabac.decision(27 + increment, mb_type > 0);
        if mb_type == 0 {
            return;
        }
        cabac.decision(30, mb_type > 2);
        let (bins, count) = match mb_type {
            1 | 2 => return cabac.decision(32, mb_type == 2),
            3..11 => (mb_type - 3, 4),
            11 => (14, 4),
            22 => (15, 4),
            23 => (13, 4),
            _ => (mb_type + 4, 5),
        };
        for i in (0..count).rev() {
            let context = if i == count - 1 { 31 } else { 32 };
            cabac.decision(context, bins >> i & 1 == 1);
        }
    }

    /// `sub_mb_type` of a B slice.
    fn b_sub_type(&mut self, sub_type: usize) {
        let cabac = match &mut *self.entropy {
            Entropy::Cavlc(cavlc) => {
                cavlc.writer.ue(sub_type as u32);
                return;
            }
            Entropy::Cabac(cabac) => cabac,
        };
        cabac.decision(36, sub_type > 0);
        if sub_type == 0 {
            return;
        }
        cabac.decision(37, sub_type > 2);
        let (rest, count) = match sub_type {
            1 | 2 => (sub_type - 1, 1),
            _ => {
                cabac.decision(38, sub_type > 6);
                match sub_type {
                    3..7 => (sub_type - 3, 2),
                    7..11 => (sub_type - 7, 3),
                    _ => (sub_type - 11 + 2, 2),
                }
            }
        };
        for i in (0..count).rev() {
            cabac.decision(39, rest >> i & 1 == 1);
        }
    }

    /// `ref_idx_l0` or `ref_idx_l1` for an 8x8 block.
    fn reference_index(&mut self, mb: &Macroblock, list: usize, block: usize) {
        if self.references[list] == 1 {
            return;
        }
        let increment = self
            .neighbours
            .beside(self.picture, mb, block, (2, 2), |mb, block| {
                mb.ref_idx[list][block] > 0 && mb.direct_blocks >> block & 1 == 0
            })
            .increment(false, 2, |above_zero| above_zero);
        let cabac = match &mut *self.entropy {
            Entropy::Cavlc(cavlc) => {
                let index = mb.ref_idx[list][block];
                match self.references[list] {
                    2 => cavlc.writer.flag(index == 0),
                    _ => cavlc.writer.ue(index as u32),
                };
                return;
            }
            Entropy::Cabac(cabac) => cabac,
        };
        let mut context = 54 + increment;
        for i in 1..=mb.ref_idx[list][block] {
            cabac.decision(context, true);
            context = if i == 1 { 58 } else { 59 };
        }
        cabac.decision(context, false);
    }

    /// `mb_type` of an intra macroblock, which includes the prediction mode and the
    /// pattern of Intra_16x16 macroblocks. `None` stands for I_PCM.
    fn intra_type(&mut self, mb: Option<(u8, &Macroblock)>) {
        let is_small = |mb: &Macroblock| matches!(mb.kind, Kind::Intra4x4 | Kind::Intra8x8);
        let is_nxn = mb.is_some_and(|(_, mb)| is_small(mb));
        if let Entropy::Cavlc(cavlc) = &mut *self.entropy {
            let inter_types = match self.slice_type {
                SliceType::I => 0,
                SliceType::B => 23,
                _ => 5,
            };
            let pattern = mb.map_or(0, |(_, mb)| mb.coded_block_pattern);
            let mb_type = match mb {
                None => 25,
                Some(_) if is_nxn => 0,
                Some((mode, _)) => {
                    let has_luma = pattern & 15 != 0;
                    1 + mode + 4 * (pattern >> 4) + 12 * u8::from(has_luma)
                }
            };
            cavlc.writer.ue(inter_types + u32::from(mb_type));
            return;
        }
        // For the first bin, the luma pattern, the two bins of the chroma pattern
        // and those of the prediction mode.
        let contexts = match self.slice_type {
            SliceType::I => {
                let beside = self.neighbours.macroblocks_beside(self.picture);
                let increment = beside.increment(false, 1, |mb| !is_small(mb));
                [3 + increment, 6, 7, 8, 9, 10]
            }
            SliceType::B => {
                self.b_type(23);
                [32, 33, 34, 34, 35, 35]
            }
            _ => {
                if let Entropy::Cabac(cabac) = &mut *self.entropy {
                    cabac.decision(14, true);
                }
                [17, 18, 19, 19, 20, 20]
            }
        };
        let Entropy::Cabac(cabac) = &mut *self.entropy else {
            return;
        };
        cabac.decision(contexts[0], !is_nxn);
        let Some((mode, mb)) = mb else {
            cabac.terminate(true);
            return;
        };
        if is_nxn {
            return;
        }
        cabac.terminate(false);
        let chroma = mb.coded_block_pattern >> 4;
        cabac.decision(contexts[1], mb.coded_block_pattern & 15 != 0);
        cabac.decision(contexts[2], chroma > 0);
        if chroma > 0 {
            cabac.decision(contexts[3], chroma == 2);
        }
        cabac.decision(contexts[4], mode >> 1 == 1);
        cabac.decision(contexts[5], mode & 1 == 1);
    }

    /// `prev_intra4x4_pred_mode_flag` and `rem_intra4x4_pred_mode`, or the same for
    /// an 8x8 block, given its first 4x4 block.
    fn intra_mode(&mut self, mb: &Macroblock, block: usize) {
        let predicted = predicted_mode(self.picture, self.neighbours, mb, block);
        let mode = mb.intra_modes[block];
        let rest = (mode != predicted).then(|| mode - u8::from(mode > predicted));
        match &mut *self.entropy {
            Entropy::Cavlc(cavlc) => {
                cavlc.writer.flag(rest.is_none());
                if let Some(rest) = rest {
                    cavlc.writer.bits(3, rest.into());
                }
            }
            Entropy::Cabac(cabac) => {
                cabac.decision(68, rest.is_none());
                if let Some(rest) = rest {
                    (0..3).for_each(|i| cabac.decision(69, rest >> i & 1 == 1));
                }
            }
        }
    }

    /// `intra_chroma_pred_mode`.
    fn intra_chroma_mode(&mut self, mb: &Macroblock) {
        let increment =
            self.neighbours
                .macroblocks_beside(self.picture)
                .increment(false, 1, |mb| mb.intra_chroma_mode != 0);
        let mode = mb.intra_chroma_mode;
        let cabac = match &mut *self.entropy {
            Entropy::Cavlc(cavlc) => {
                cavlc.writer.ue(mode.into());
                return;
            }
            Entropy::Cabac(cabac) => cabac,
        };
        cabac.decision(64 + increment, mode > 0);
        for i in 1..=mode.min(2) {
            cabac.decision(67, mode > i);
        }
    }

    /// `mvd_l0` or `mvd_l1` for a partition.
    fn vector_difference(
        &mut self,
        mb: &Macroblock,
        list: usize,
        part: Partition,
        difference: [i16; 2],
    ) {
        let cabac = match &mut *self.entropy {
            Entropy::Cavlc(cavlc) => {
                cavlc
                    .writer
                    .se(difference[0].into())
                    .se(difference[1].into());
                return;
            }
            Entropy::Cabac(cabac) => cabac,
        };
        let beside = self
            .neighbours
            .beside(self.picture, mb, part.block(), (4, 4), |mb, block| {
                mb.vector_differences[list][block]
            });
        for (component, value) in difference.into_iter().enumerate() {
            let left = beside.left.map_or(0, |sizes| sizes[component]);
            let above = beside.above.map_or(0, |sizes| sizes[component]);
            let increment = match u32::from(left) + u32::from(above) {
                0..3 => 0,
                3..33 => 1,
                _ => 2,
            };
            cabac.motion_vector_difference(40 + 7 * component, increment, value.into());
        }
    }

    /// `coded_block_pattern`.
    fn coded_block_pattern(&mut self, mb: &Macroblock) {
        let cabac = match &mut *self.entropy {
            Entropy::Cavlc(cavlc) => {
                let codes = match mb.is_intra() {
                    true => &INTRA_CBP_CODES,
                    false => &INTER_CBP_CODES,
                };
                let code = codes[usize::from(mb.coded_block_pattern)];
                cavlc.writer.ue(code.into());
                return;
            }
            Entropy::Cabac(cabac) => cabac,
        };
        for block in 0..4 {
            let increment = self
                .neighbours
                .beside(self.picture, mb, block, (2, 2), |mb, block| {
                    mb.coded_block_pattern >> block & 1 == 0
                })
                .increment(false, 2, |is_zero| is_zero);
            let bit = mb.coded_block_pattern >> block & 1 == 1;
            cabac.decision(73 + increment, bit);
        }
        let chroma = |mb: &Macroblock| mb.coded_block_pattern >> 4;
        let beside = self.neighbours.macroblocks_beside(self.picture);
        let first = 77 + beside.increment(false, 2, |mb| chroma(mb) != 0);
        let second = 81 + beside.increment(false, 2, |mb| chroma(mb) == 2);
        cabac.decision(first, chroma(mb) > 0);
        if chroma(mb) > 0 {
            cabac.decision(second, chroma(mb) == 2);
        }
    }

    /// `residual()`.
    fn residual(&mut self, mb: &mut Macroblock, levels: &Levels) {
        let has_dc = mb.kind == Kind::Intra16x16;
        if has_dc {
            self.dc_block(mb, 0, 0, &levels.luma_dc);
        }
        for (i, levels) in levels.luma.iter().enumerate() {
            if mb.coded_block_pattern >> i & 1 == 0 {
                continue;
            }
            if mb.transform_8x8 {
                self.luma_8x8(mb, i, levels);
                continue;
            }
            let (category, first) = if has_dc { (1, 1) } else { (2, 0) };
            for (block, levels) in BLOCK_ORDER[i * 4..].iter().zip(levels.chunks_exact(16)) {
                self.block(mb, category, 0, *block, &levels[first..]);
            }
        }
        if mb.coded_block_pattern >> 4 > 0 {
            for (component, levels) in levels.chroma_dc.iter().enumerate() {
                self.dc_block(mb, 3, 1 + component, levels);
            }
        }
        if mb.coded_block_pattern >> 4 == 2 {
            for (component, levels) in levels.chroma_ac.iter().enumerate() {
                for (block, levels) in levels.chunks_exact(16).enumerate() {
                    self.block(mb, 4, 1 + component, block, &levels[1..]);
                }
            }
        }
    }

    /// The 8x8 luma block number `i`. With CAVLC, this also notes how many levels its parts
    /// have.
    fn luma_8x8(&mut self, mb: &mut Macroblock, i: usize, levels: &[i16; 64]) {
        if let Entropy::Cabac(cabac) = &mut *self.entropy {
            return cabac.residual_block(5, None, levels);
        }
        // Four blocks take turns with the levels.
        let mut in_turns = [[0; 16]; 4];
        for (i, &level) in levels.iter().enumerate() {
            in_turns[i % 4][i / 4] = level;
        }
        for (block, levels) in BLOCK_ORDER[i * 4..].iter().zip(&in_turns) {
            let count = levels.iter().filter(|&&level| level != 0).count();
            mb.total_coeff[*block] = count as u8;
            self.block(mb, 2, 0, *block, levels);
        }
    }

    /// A DC block of a plane, for which there is a bit in `coded_dc`.
    fn dc_block(&mut self, mb: &Macroblock, category: usize, plane: usize, levels: &[i16]) {
        let context = match plane {
            0 => self.levels_nearby(mb, 0, 0),
            _ => Context::ChromaDc,
        };
        let cabac = match &mut *self.entropy {
            Entropy::Cavlc(cavlc) => {
                cavlc.residual_block(context, levels);
                return;
            }
            Entropy::Cabac(cabac) => cabac,
        };
        let increment =
            self.neighbours
                .macroblocks_beside(self.picture)
                .increment(mb.is_intra(), 2, |mb| mb.coded_dc >> plane & 1 == 1);
        cabac.residual_block(category, Some(increment), levels);
    }

    /// Another block of a plane, given its raster position.
    fn block(
        &mut self,
        mb: &Macroblock,
        category: usize,
        plane: usize,
        block: usize,
        levels: &[i16],
    ) {
        if let Entropy::Cavlc(_) = self.entropy {
            let context = self.levels_nearby(mb, plane, block);
            if let Entropy::Cavlc(cavlc) = &mut *self.entropy {
                cavlc.residual_block(context, levels);
            }
            return;
        }
        let size = if plane == 0 { (4, 4) } else { (2, 2) };
        let increment = self
            .neighbours
            .beside(self.picture, mb, block, size, |mb, block| {
                mb.total_coeff[16 * plane + block] > 0
            })
            .increment(mb.is_intra(), 2, |has_levels| has_levels);
        if let Entropy::Cabac(cabac) = &mut *self.entropy {
            cabac.residual_block(category, Some(increment), levels);
        }
    }

    /// How many levels the blocks around one have on average, which CAVLC needs.
    fn levels_nearby(&self, mb: &Macroblock, plane: usize, block: usize) -> Context {
        let size = if plane == 0 { (4, 4) } else { (2, 2) };
        let beside = self
            .neighbours
            .beside(self.picture, mb, block, size, |mb, block| {
                mb.total_coeff[16 * plane + block]
            });
        Context::Neighbours(match (beside.left, beside.above) {
            (Some(left), Some(above)) => (left + above + 1) >> 1,
            (left, above) => left.or(above).unwrap_or(0),
        })
    }
}

/// The Intra_4x4 or Intra_8x8 mode that is the cheapest to code for a block (clause
/// 8.3.1.1 and 8.3.2.1), given its first 4x4 block.
pub(super) fn predicted_mode(
    picture: &Picture,
    neighbours: &Neighbours,
    mb: &Macroblock,
    block: usize,
) -> u8 {
    let beside = neighbours.beside(picture, mb, block, (4, 4), |mb, block| {
        mb.intra_modes[block]
    });
    match (beside.left, beside.above) {
        (Some(left), Some(above)) => left.min(above),
        _ => 2,
    }
}
