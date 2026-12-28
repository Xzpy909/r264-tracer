//! Macroblocks of SVC streams (clause G.7.3.6 and G.8.1.5).
//!
//! A layer of the same size as the one below it adds to the levels or to the
//! scaled coefficients that are there already. Because of that, the residual
//! is only transformed when it is known that no further layer will add to it.

use super::geometry::Relation;
use super::header::{Choice, LayerSlice};
use super::motion::{Motion, MotionRules};
use super::picture::Layer;
use crate::error::{Error, Result};
use crate::macroblock::{BLOCK_ORDER, Levels, LumaMode, SliceDecoder};
use crate::picture::{Kind, Macroblock};
use crate::slice::SliceType;
use crate::slice_context::SliceContext;
use crate::transform::{chroma_qp, limit, raster_luma_dc, scale_level};

/// Luma coefficients of a macroblock, and with those of Cb and Cr in 4:2:0.
pub(crate) const LUMA: usize = 256;
pub(crate) const ALL: usize = LUMA + 2 * 64;

/// What a slice of a layer is decoded with.
pub(crate) struct LayerPart<'a> {
    pub slice: &'a LayerSlice,
    /// For each macroblock of the picture. If there is a layer of the same size
    /// below, they start as those of that layer, like the macroblocks of the
    /// picture.
    pub states: &'a mut [State],
    /// `None` without prediction from a lower layer.
    pub relation: Option<&'a Relation>,
    /// The layer below, if it does not have the same size.
    pub below: Option<&'a Layer>,
    /// The number of the slice within the job.
    pub number: usize,
    /// See [`Layer::is_first`].
    pub is_first: bool,
    /// The motion that the current macroblock can take from the layer below.
    pub inherited: Motion,
}

impl LayerPart<'_> {
    /// Whether the slice can be predicted from a lower layer.
    pub fn can_copy_pattern(&self) -> bool {
        self.slice.inter_layer.is_some()
    }

    /// Whether the layer below has the same size and place.
    fn is_same_size(&self) -> bool {
        self.relation.is_some() && self.below.is_none()
    }
}

/// The transform of a macroblock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Transform {
    /// There are samples instead of coefficients.
    Pcm,
    /// 4x4 with a second transform for the DC coefficients.
    Sixteen,
    Eight,
    Four,
}

/// What the next layers have to know about a macroblock, beside what is in
/// [`Macroblock`].
#[derive(Clone)]
pub(crate) struct State {
    pub transform: Transform,
    /// Quantizers of Y, Cb and Cr.
    pub qp: [i8; 3],
    pub intra_16x16_mode: u8,
    /// Levels and scaled coefficients: 16 for each 4x4 block of luma or 64 for
    /// each 8x8 block, in decoding order of the blocks and in raster order within
    /// them. Those of chroma start at [`LUMA`]. DC coefficients of chroma are
    /// not transformed yet.
    pub levels: [i32; ALL],
    pub coefficients: [i32; ALL],
    /// Whether there are samples of an intra macroblock already.
    pub is_constructed: bool,
    /// Whether the residual of a smaller layer is added.
    pub takes_residual: bool,
    /// The slices within the job that it was in: in the lowest layer of the
    /// current size and in the current layer.
    pub first_slice: usize,
    pub slice: usize,
}

impl State {
    pub fn new() -> State {
        State {
            transform: Transform::Four,
            qp: [0; 3],
            intra_16x16_mode: 0,
            levels: [0; ALL],
            coefficients: [0; ALL],
            is_constructed: false,
            takes_residual: false,
            first_slice: 0,
            slice: 0,
        }
    }
}

/// How the levels of a macroblock are combined with those of the layer below.
struct Refinement {
    /// Whether something is kept of that layer.
    refines: bool,
    /// Whether levels add up, and not scaled coefficients.
    adds_levels: bool,
    is_base_mode: bool,
    is_intra: bool,
}

impl SliceDecoder<'_> {
    fn part(&self) -> &LayerPart<'_> {
        self.layer.as_ref().expect("only called for layers")
    }

    /// Whether the slice is of another layer than the lowest one.
    pub(crate) fn is_higher_layer(&self) -> bool {
        let layer = self.layer.as_ref();
        layer.is_some_and(|layer| layer.slice.header.number() > 0)
    }

    /// Whether a macroblock lies where the lower layer is.
    fn is_covered(&self, address: usize) -> bool {
        let width = self.picture.width_in_mbs;
        let relation = self.part().relation;
        relation.is_some_and(|r| r.covers(address % width, address / width))
    }

    /// Reads a flag that a slice can have a common value for.
    fn choice(
        &mut self,
        choice: Choice,
        read: impl FnOnce(&mut Self) -> Result<bool>,
    ) -> Result<bool> {
        match choice {
            Choice::Default(value) => Ok(value),
            Choice::Adaptive => read(self),
        }
    }

    pub(crate) fn skipped_layer_macroblock(&mut self, address: usize) -> Result<Macroblock> {
        let neighbours = self.neighbours(address);
        let mut current = self.new_macroblock();
        current.kind = Kind::Skipped;
        current.qp = self.qp;
        self.previous_qp_changed = false;
        self.skip_prediction(address, &neighbours, &mut current)?;
        let is_predicted = self.is_covered(address)
            && self.part().slice.residual_prediction == Choice::Default(true);
        self.update_state(address, &current, &Levels::new(), is_predicted, None)?;
        Ok(current)
    }

    /// A macroblock without data, in a slice where all are predicted from the
    /// lower layer only.
    pub(crate) fn inferred_macroblock(&mut self, address: usize) -> Result<Macroblock> {
        if !self.is_covered(address) {
            return Err(Error::Invalid("prediction from the lower layer"));
        }
        let mut current = self.new_macroblock();
        current.base_mode = true;
        current.qp = self.qp;
        self.inherit(address, &mut current)?;
        self.keep_pcm(address, &mut current);
        self.update_state(address, &current, &Levels::new(), true, None)?;
        Ok(current)
    }

    /// `macroblock_layer_in_scalable_extension()`.
    pub(crate) fn layer_macroblock(&mut self, address: usize) -> Result<Macroblock> {
        let neighbours = self.neighbours(address);
        let mut current = self.new_macroblock();
        let is_covered = self.is_covered(address);
        let choices = self.part().slice;
        let (base_mode, residual) = (choices.base_mode, choices.residual_prediction);
        current.base_mode =
            is_covered && self.choice(base_mode, |s| s.base_mode_flag(&neighbours))?;

        // The remaining types are those of intra macroblocks.
        let mut mode = LumaMode::Inter;
        let mut allows_8x8 = true;
        let mut pattern = None;
        if current.base_mode {
            self.inherit(address, &mut current)?;
        } else {
            let mb_type = self.mb_type(&neighbours)?;
            let inter_types = match self.context.slice_type {
                SliceType::I => 0,
                SliceType::B => 23,
                _ => 5,
            };
            match mb_type.checked_sub(inter_types) {
                None => {
                    allows_8x8 =
                        self.inter_prediction(address, &neighbours, &mut current, mb_type)?;
                }
                Some(25) => return self.layer_pcm(address, current),
                Some(0) => {
                    current.transform_8x8 =
                        self.context.transform_8x8_mode && self.transform_8x8_flag(&neighbours)?;
                    (current.kind, mode) = match current.transform_8x8 {
                        true => (Kind::Intra8x8, LumaMode::Intra8x8),
                        false => (Kind::Intra4x4, LumaMode::Intra4x4),
                    };
                    self.intra_modes(&neighbours, &mut current)?;
                    allows_8x8 = false;
                }
                Some(n) => {
                    current.kind = Kind::Intra16x16;
                    mode = LumaMode::Intra16x16((n - 1) % 4);
                    pattern = Some((n - 1) / 4 % 3 * 16 + if n >= 13 { 15 } else { 0 });
                }
            }
            if current.is_intra() {
                current.intra_chroma_mode = self.intra_chroma_mode(&neighbours)?;
            }
        }
        let can_predict = is_covered
            && self.context.slice_type != SliceType::I
            && (current.base_mode || !current.is_intra());
        let is_predicted = can_predict
            && self.choice(residual, |s| s.residual_prediction_flag(current.base_mode))?;

        let mut levels = Levels::new();
        current.qp = self.qp;
        if self.level_range.is_none_or(|(start, end)| start <= end) {
            current.coded_block_pattern = match pattern {
                Some(pattern) => pattern,
                None => self.coded_block_pattern(
                    &neighbours,
                    matches!(mode, LumaMode::Intra4x4 | LumaMode::Intra8x8),
                )?,
            };
            let has_luma = current.coded_block_pattern & 15 != 0;
            if pattern.is_none() && has_luma && allows_8x8 && self.context.transform_8x8_mode {
                current.transform_8x8 = self.transform_8x8_flag(&neighbours)?;
            }
            levels = self.levels(&neighbours, &mut current, mode)?;
        } else {
            self.previous_qp_changed = false;
        }
        self.keep_pcm(address, &mut current);
        let intra_16x16_mode = match mode {
            LumaMode::Intra16x16(mode) => Some(mode),
            _ => None,
        };
        self.update_state(address, &current, &levels, is_predicted, intra_16x16_mode)?;
        Ok(current)
    }

    fn layer_pcm(&mut self, address: usize, mut current: Macroblock) -> Result<Macroblock> {
        current.kind = Kind::Pcm;
        let mut samples = [0; ALL];
        self.pcm_samples(&mut samples)?;
        self.previous_qp_changed = false;
        // The deblocking filter takes it for 0, but higher layers do not.
        current.qp = self.qp;
        current.total_coeff = [16; 48];
        current.coded_block_pattern = 0x2f;
        current.coded_dc = 0b111;
        self.update_state(address, &current, &Levels::new(), false, None)?;
        let layer = self.layer.as_mut().expect("only called for layers");
        layer.states[address].coefficients = samples.map(i32::from);
        Ok(current)
    }

    /// Takes the type and the motion of a macroblock from the lower layer.
    fn inherit(&mut self, address: usize, current: &mut Macroblock) -> Result<()> {
        self.load_motion(address, current.is_field)?;
        let layer = self.part();
        if layer.inherited.is_intra {
            current.kind = Kind::IntraBase;
            let lower = &self.picture.macroblocks[address];
            if layer.is_same_size() && layer.slice.tcoeff_level_prediction_flag {
                current.kind = lower.kind;
                current.intra_modes = lower.intra_modes;
                current.intra_chroma_mode = lower.intra_chroma_mode;
            }
        } else {
            current.ref_idx = layer.inherited.ref_idx;
            current.vectors = layer.inherited.vectors;
        }
        Ok(())
    }

    /// If nothing is added to an I_PCM macroblock, it stays one.
    fn keep_pcm(&self, address: usize, current: &mut Macroblock) {
        if current.kind == Kind::IntraBase
            && current.coded_block_pattern == 0
            && self.part().is_same_size()
            && self.picture.macroblocks[address].kind == Kind::Pcm
        {
            current.kind = Kind::Pcm;
        }
    }

    /// Finds the motion that a macroblock can take from the lower layer.
    pub(crate) fn load_motion(&mut self, address: usize, is_field: bool) -> Result<()> {
        let is_b = self.context.is_b();
        let layer = self.part();
        let relation = layer
            .relation
            .ok_or(Error::Invalid("inter-layer prediction"))?;
        let mut motion = match layer.below {
            None => Motion::of(&self.picture.macroblocks[address]),
            Some(below) => {
                let area_of = |list: usize, index: i8| {
                    let mut references = self.context.references[list].iter();
                    references.nth(index as usize)?.as_ref()?.area()
                };
                let rules = MotionRules {
                    is_b,
                    direct_8x8_inference: self.context.direct_8x8_inference,
                    area_of: layer.slice.has_own_offsets().then_some(&area_of),
                };
                relation.motion(below, address, is_field, &rules)
            }
        };
        if !is_b {
            motion.drop_list_1();
        }
        for list in 0..2 {
            let count = self.context.references[list].len() as i8;
            if motion.ref_idx[list].iter().any(|&index| index >= count) {
                return Err(Error::Invalid("reference index of the lower layer"));
            }
        }
        if let Some(layer) = &mut self.layer {
            layer.inherited = motion;
        }
        Ok(())
    }

    /// Combines what was read for a macroblock with the state it has in the lower
    /// layer (clause G.8.1.5.1.2 and following).
    fn update_state(
        &mut self,
        address: usize,
        current: &Macroblock,
        levels: &Levels,
        predicts_residual: bool,
        intra_16x16_mode: Option<u8>,
    ) -> Result<()> {
        let context = self.context;
        let layer = self.layer.as_mut().expect("only called for layers");
        let is_same_size = layer.is_same_size();
        let state = &mut layer.states[address];
        let old_kind = self.picture.macroblocks[address].kind;
        let was_intra = self.picture.macroblocks[address].is_intra();
        let adds_levels = layer.slice.tcoeff_level_prediction_flag;
        let (kind, is_intra) = (current.kind, current.is_intra());
        let is_base_mode = current.base_mode;
        let has_no_luma = current.coded_block_pattern & 15 == 0;
        let is_empty = current.coded_block_pattern == 0;
        // Whether both layers have a residual on top of inter prediction.
        let is_inter = predicts_residual && !is_intra;
        let adds_to_inter = is_same_size && is_inter && !was_intra;

        let old_qp = state.qp;
        let keeps_qp = is_same_size && is_empty && ((is_intra && is_base_mode) || is_inter);
        let qp = if keeps_qp { old_qp[0] } else { current.qp };
        state.qp = quantizers(qp, context);

        let keeps_transform = is_same_size
            && if is_intra {
                is_base_mode
                    && match (adds_levels, old_kind) {
                        (true, _) => kind != Kind::IntraBase,
                        (false, Kind::Pcm) => is_empty,
                        (false, Kind::Intra4x4 | Kind::Intra8x8 | Kind::IntraBase) => has_no_luma,
                        _ => false,
                    }
            } else {
                adds_to_inter && has_no_luma
            };
        state.transform = match kind {
            Kind::Pcm => Transform::Pcm,
            Kind::Intra16x16 => Transform::Sixteen,
            Kind::Intra8x8 => Transform::Eight,
            _ if current.transform_8x8 => Transform::Eight,
            _ if keeps_transform => state.transform,
            _ => Transform::Four,
        };
        if let Some(mode) = intra_16x16_mode {
            state.intra_16x16_mode = mode;
        }
        state.takes_residual = is_inter && (!is_same_size || (!was_intra && state.takes_residual));
        state.slice = layer.number;
        if !is_same_size || layer.is_first {
            state.first_slice = layer.number;
        }

        let refinement = Refinement {
            refines: is_same_size
                && match kind {
                    Kind::IntraBase => old_kind == Kind::IntraBase,
                    _ if is_intra => is_base_mode,
                    _ => adds_to_inter,
                },
            adds_levels,
            is_base_mode,
            is_intra,
        };
        if kind != Kind::IntraBase {
            state.is_constructed = false;
        }
        if refinement.refines && adds_levels {
            state.rescale_levels(old_qp);
        }
        state.refine(levels, &refinement, context);
        Ok(())
    }
}

/// The quantizers of Y, Cb and Cr.
pub(crate) fn quantizers(qp: i8, context: &SliceContext) -> [i8; 3] {
    let [cb, cr] = context.chroma_qp_index_offset;
    [qp, chroma_qp(qp, cb, 8), chroma_qp(qp, cr, 8)]
}

impl State {
    /// Scales the levels from another quantizer to the current one (clause
    /// G.8.5.2).
    pub fn rescale_levels(&mut self, from: [i8; 3]) {
        const FACTORS: [i64; 6] = [8, 9, 10, 11, 13, 14];

        let parts = [0..LUMA, LUMA..LUMA + 64, LUMA + 64..ALL];
        for (part, (from, to)) in parts.into_iter().zip(from.into_iter().zip(self.qp)) {
            if from == to {
                continue;
            }
            let difference = (i32::from(from) - i32::from(to) + 54) as usize;
            let factor = FACTORS[difference % 6];
            for level in &mut self.levels[part] {
                let scaled = ((factor * i64::from(*level)) << (difference / 6)) >> 12;
                *level = scaled.clamp(-1 << 21, 1 << 21) as i32;
            }
        }
    }

    /// Adds the levels of a layer (clause G.8.5.1).
    fn refine(&mut self, new: &Levels, refinement: &Refinement, context: &SliceContext) {
        let Refinement {
            refines,
            adds_levels,
            is_base_mode,
            ..
        } = *refinement;
        if self.transform == Transform::Pcm {
            // The samples are those of the lower layer.
            return;
        }
        if !refines || !adds_levels {
            self.levels.fill(0);
        }
        if !refines || adds_levels {
            self.coefficients.fill(0);
        }

        // Puts the levels in raster order.
        let scan = context.scan;
        let levels = &mut self.levels;
        let mut add = |at: usize, level: i32| levels[at] = limit(levels[at].saturating_add(level));
        let is_plain_16x16 = self.transform == Transform::Sixteen && !is_base_mode;
        if self.transform == Transform::Eight {
            for (i, &level) in new
                .luma
                .iter()
                .enumerate()
                .filter(|(_, level)| **level != 0)
            {
                add(i / 64 * 64 + scan.blocks_8x8[i % 64], level);
            }
        } else {
            let first = usize::from(is_plain_16x16);
            for (i, &level) in new
                .luma
                .iter()
                .enumerate()
                .filter(|(_, level)| **level != 0)
            {
                add(i / 16 * 16 + scan.blocks_4x4[(i % 16 + first) % 16], level);
            }
        }
        if is_plain_16x16 {
            for (&level, &at) in new.luma_dc.iter().zip(&scan.blocks_4x4) {
                // The order of blocks is its own inverse.
                add(16 * BLOCK_ORDER[at], level);
            }
        }
        for component in 0..2 {
            let start = LUMA + 64 * component;
            for block in 0..4 {
                let start = start + 16 * block;
                add(start, new.chroma_dc[component][block]);
                for (&level, &at) in new.chroma_ac[component][block][..15]
                    .iter()
                    .zip(&scan.blocks_4x4[1..])
                {
                    add(start + at, level);
                }
            }
        }
        self.scale(refinement.is_intra, context);
    }

    /// Adds the scaled levels to the coefficients.
    pub fn scale(&mut self, is_intra: bool, context: &SliceContext) {
        let levels = &self.levels;
        let coefficients = &mut self.coefficients;
        let kind = usize::from(!is_intra);
        let qp = self.qp.map(|qp| qp as u8);
        let mut add = |at: usize, scaled: i32| {
            coefficients[at] = coefficients[at]
                .saturating_add(scaled)
                .clamp(-1 << 26, 1 << 26);
        };
        let (remainder, shift) = (usize::from(qp[0] % 6), qp[0] / 6);
        if self.transform == Transform::Eight {
            let scale = &context.level_scale.scale_8x8[kind][remainder];
            for (i, &level) in levels[..LUMA].iter().enumerate().filter(|(_, l)| **l != 0) {
                add(i, scale_level(level, scale[i % 64], shift, 6));
            }
        } else {
            let scale = &context.level_scale.scale_4x4[3 * kind];
            let is_16x16 = self.transform == Transform::Sixteen;
            for (i, &level) in levels[..LUMA].iter().enumerate().filter(|(_, l)| **l != 0) {
                if !is_16x16 || i % 16 != 0 {
                    add(i, scale_level(level, scale[remainder][i % 16], shift, 4));
                }
            }
            if is_16x16 {
                let dc = std::array::from_fn(|block| levels[16 * BLOCK_ORDER[block]]);
                let dc = raster_luma_dc(dc, scale, qp[0]);
                for (block, dc) in dc.into_iter().enumerate() {
                    add(16 * BLOCK_ORDER[block], dc);
                }
            }
        }
        for component in 0..2 {
            let start = LUMA + 64 * component;
            let qp = qp[1 + component];
            let scale = &context.level_scale.scale_4x4[3 * kind + 1 + component];
            let scale = &scale[usize::from(qp % 6)];
            let levels = levels[start..start + 64].iter().enumerate();
            for (i, &level) in levels.filter(|(_, level)| **level != 0) {
                // Those of DC are shifted back after their transform.
                let scaled = match i % 16 {
                    0 => {
                        let scaled = (i64::from(level) * i64::from(scale[0])) << (qp / 6);
                        scaled.clamp(-1 << 26, 1 << 26) as i32
                    }
                    at => scale_level(level, scale[at], qp / 6, 4),
                };
                add(start + i, scaled);
            }
        }
    }
}

impl SliceDecoder<'_> {
    /// Reads `motion_prediction_flag_l0` and `motion_prediction_flag_l1` for
    /// each partition, given which lists they use. Returns masks of the
    /// partitions where it is set.
    pub(crate) fn motion_flags(
        &mut self,
        address: usize,
        is_field: bool,
        partitions: &[u8],
    ) -> Result<[u8; 2]> {
        let mut flags = [0; 2];
        let Some(layer) = &self.layer else {
            return Ok(flags);
        };
        let choice = layer.slice.motion_prediction;
        if choice == Choice::Default(false) || !self.is_covered(address) {
            return Ok(flags);
        }
        for (list, flags) in flags.iter_mut().enumerate() {
            for (i, lists) in partitions.iter().enumerate() {
                if lists >> list & 1 == 1 {
                    let is_set = self.choice(choice, |s| s.motion_prediction_flag(list))?;
                    *flags |= u8::from(is_set) << i;
                }
            }
        }
        if flags != [0; 2] {
            self.load_motion(address, is_field)?;
        }
        Ok(flags)
    }
}
