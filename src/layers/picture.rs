//! Pictures of SVC streams, layer by layer (clause G.8.1).

use std::sync::Arc;

use super::geometry::{Relation, Shape};
use super::header::LayerSlice;
use super::macroblock::{ALL, LUMA, LayerPart, State, Transform, quantizers};
use super::motion::Motion;
use crate::bits::BitReader;
use crate::deblock::{self, Rules};
use crate::error::{Error, Result};
use crate::intra::{self, Target};
use crate::job::Slice;
use crate::macroblock::{BLOCK_ORDER, SliceDecoder};
use crate::neighbours::{Neighbours, Usable};
use crate::picture::{Kind, Macroblock, Picture};
use crate::sample::Planes;
use crate::slice::SliceType;
use crate::sps::Sps;
use crate::syntax::Entropy;
use crate::transform::{transform_4x4, transform_8x8};

/// A slice of any layer.
pub(crate) struct AnySlice {
    pub sps: Arc<Sps>,
    pub slice: Slice,
    pub layer: LayerSlice,
}

/// The picture of a layer while others can still add to it.
pub(crate) struct Layer {
    /// Its planes have the samples of intra macroblocks that are complete, and
    /// those that others of kind [`Kind::IntraBase`] are predicted from.
    pub picture: Picture,
    /// For each macroblock.
    pub states: Vec<State>,
    /// The residual that comes from smaller layers, with one value for each
    /// sample.
    pub residual: [Vec<i16>; 3],
    /// Inter macroblocks that lie over intra ones of a smaller layer, in the order
    /// of their addresses.
    mixed: Vec<Mixed>,
    /// What is lost of each macroblock.
    losses: Vec<Loss>,
    /// Whether the slices that are decoded now are the first ones with their
    /// `dependency_id`. They refer to other pictures than those before them.
    pub is_first: bool,
}

/// How much is lost of a macroblock, in a layer or in those below it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Loss {
    None,
    /// Some of its data. The rest comes close to it.
    Some,
    /// So much that it is best taken from other pictures.
    All,
}

/// The samples of a macroblock that are not predicted from other pictures although
/// the rest of it is (clause G.8.4.2.2).
#[derive(Clone)]
struct Mixed {
    address: usize,
    /// Those of all planes, like [`Residual`].
    samples: Box<[Option<u8>; ALL]>,
}

/// Residual samples of a macroblock in raster order: 16 by 16 of luma and from
/// [`LUMA`] on 8 by 8 for each of Cb and Cr. For I_PCM, these are the samples
/// themselves.
type Residual = [i32; ALL];

/// Where a part of [`Residual`] starts, and its width.
fn part_of(plane: usize) -> (usize, usize) {
    match plane {
        0 => (0, 16),
        _ => (LUMA + 64 * (plane - 1), 8),
    }
}

impl State {
    /// Transforms the coefficients (clause G.8.5.3.1 and G.8.5.3.2).
    fn residual(&self) -> Residual {
        if self.transform == Transform::Pcm {
            return self.coefficients;
        }
        let mut out = [0; ALL];
        let round = |value: i32| (value + 32) >> 6;
        if self.transform == Transform::Eight {
            for (i, coefficients) in self.coefficients[..LUMA].chunks_exact(64).enumerate() {
                if coefficients.iter().all(|c| *c == 0) {
                    continue;
                }
                let mut block: [i32; 64] = coefficients.try_into().expect("64 values");
                transform_8x8(&mut block);
                let first = i / 2 * 8 * 16 + i % 2 * 8;
                for (y, row) in block.chunks_exact(8).enumerate() {
                    for (out, &value) in out[first + y * 16..].iter_mut().zip(row) {
                        *out = round(value);
                    }
                }
            }
        }
        let mut small = |first: usize, width: usize, coefficients: &[i32], dc: i32| {
            let mut block: [i32; 16] = coefficients.try_into().expect("16 values");
            block[0] = dc;
            if block == [0; 16] {
                return;
            }
            transform_4x4(&mut block);
            for (y, row) in block.chunks_exact(4).enumerate() {
                for (out, &value) in out[first + y * width..].iter_mut().zip(row) {
                    *out = round(value);
                }
            }
        };
        if self.transform != Transform::Eight {
            let blocks = self.coefficients[..LUMA].chunks_exact(16);
            for (block, coefficients) in BLOCK_ORDER.into_iter().zip(blocks) {
                let first = block / 4 * 4 * 16 + block % 4 * 4;
                small(first, 16, coefficients, coefficients[0]);
            }
        }
        for plane in 1..3 {
            let (start, width) = part_of(plane);
            let coefficients = &self.coefficients[start..start + 64];
            let [a, b, c, d] = [0, 1, 2, 3].map(|block| i64::from(coefficients[16 * block]));
            let dc = [a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d];
            for (block, coefficients) in coefficients.chunks_exact(16).enumerate() {
                let first = start + block / 2 * 4 * 8 + block % 2 * 4;
                let dc = (dc[block] >> 5).clamp(-1 << 21, 1 << 21) as i32;
                small(first, width, coefficients, dc);
            }
        }
        out
    }
}

/// Layers have 8 bits per sample.
pub(crate) fn samples(picture: &Picture) -> &[Vec<u8>; 3] {
    match &picture.planes {
        Planes::Eight(planes) => planes,
        Planes::Sixteen(_) => unreachable!("layers have 8 bits"),
    }
}

pub(crate) fn samples_mut(picture: &mut Picture) -> &mut [Vec<u8>; 3] {
    match &mut picture.planes {
        Planes::Eight(planes) => planes,
        Planes::Sixteen(_) => unreachable!("layers have 8 bits"),
    }
}

/// Adds residual samples to a block, given their distance between rows.
fn add(
    target: &mut Target<u8>,
    residual: &[i32],
    residual_stride: usize,
    (width, height): (usize, usize),
) {
    for y in 0..height {
        let row = &mut target.plane[target.at + y * target.stride..][..width];
        for (sample, r) in row.iter_mut().zip(&residual[y * residual_stride..]) {
            *sample = (i32::from(*sample) + r).clamp(0, 255) as u8;
        }
    }
}

impl Layer {
    /// One without any macroblocks.
    pub fn new(picture: Picture) -> Layer {
        let count = picture.macroblocks.len();
        Layer {
            states: vec![State::new(); count],
            residual: [256, 64, 64].map(|size| vec![0; count * size]),
            mixed: Vec::new(),
            losses: vec![Loss::None; count],
            is_first: true,
            picture,
        }
    }

    /// Lays the layer into a picture of another size, which has no macroblocks yet,
    /// without a change in its scale (clause G.8.1.2.2).
    pub fn into_larger(self, picture: Picture, relation: &Relation) -> Layer {
        let mut larger = Layer::new(picture);
        larger.picture.inherit_damage(&self.picture);
        larger.picture.slices.clone_from(&self.picture.slices);
        let width = larger.picture.width_in_mbs;
        for address in 0..larger.states.len() {
            let from = relation.shifted_address(address % width, address / width);
            let Some(from) = from else { continue };
            larger.states[address].clone_from(&self.states[from]);
            larger.losses[address] = self.losses[from];
            larger.picture.macroblocks[address].clone_from(&self.picture.macroblocks[from]);
            for plane in 0..3 {
                let (_, width) = part_of(plane);
                let (to, stride) = larger.picture.origin(address, plane);
                let (from, lower_stride) = self.picture.origin(from, plane);
                let samples = &mut samples_mut(&mut larger.picture)[plane];
                for y in 0..width {
                    let (to, from) = (to + y * stride, from + y * lower_stride);
                    samples[to..to + width]
                        .copy_from_slice(&self::samples(&self.picture)[plane][from..from + width]);
                    larger.residual[plane][to..to + width]
                        .copy_from_slice(&self.residual[plane][from..from + width]);
                }
            }
        }
        larger
    }

    /// The same layer once more, for what is only seen by some pictures.
    pub fn copy(&self) -> Layer {
        let picture = &self.picture;
        let started = (picture.order_count, picture.trust);
        let header = picture.first_header.clone();
        let mut copy = Picture::new(picture.sps.clone(), header, started, false);
        copy.planes.clone_from(&picture.planes);
        copy.macroblocks.clone_from(&picture.macroblocks);
        copy.slices.clone_from(&picture.slices);
        copy.inherit_damage(picture);
        Layer {
            picture: copy,
            states: self.states.clone(),
            residual: self.residual.clone(),
            mixed: self.mixed.clone(),
            losses: self.losses.clone(),
            is_first: self.is_first,
        }
    }

    /// Takes the place of macroblocks that were not in any slice of `group`, which
    /// are those of the layer. Its slices in the picture have the numbers from
    /// `first` on. `relation` and `below` are like those for the slices, and `is_last`
    /// tells that no other layer is predicted from this one.
    pub fn fill_in(
        &mut self,
        slices: &[AnySlice],
        group: &[usize],
        first: u32,
        relation: Option<&Relation>,
        below: Option<&Layer>,
        is_last: bool,
    ) {
        let mut lost = Vec::new();
        for (address, macroblock) in self.picture.macroblocks.iter().enumerate() {
            let is_lost = macroblock.slice.is_none_or(|slice| slice < first);
            if is_lost {
                lost.push(address);
            } else if macroblock.is_intra() && !macroblock.base_mode {
                // What was lost before does not matter for it.
                self.losses[address] = Loss::None;
            }
        }
        if lost.is_empty() {
            return;
        }
        self.picture.mark_damaged();
        // The slices are not all predicted from the lower layer.
        let mut inter_layer = group
            .iter()
            .filter(|&&i| slices[i].layer.inter_layer.is_some());
        let number = *inter_layer.next().unwrap_or(&group[0]);
        let AnySlice { slice, layer, .. } = &slices[number];
        let filler = self.picture.add_slice(&slice.header, &slice.pps);
        for address in lost {
            let loss = &mut self.losses[address];
            *loss = Loss::Some.max(*loss);
            // The rows of a pair have to be of the same kind.
            let is_field = self.picture.has_pairs && {
                let width = self.picture.width_in_mbs;
                let other = match address / width % 2 {
                    0 => address + width,
                    _ => address - width,
                };
                let other = &self.picture.macroblocks[other];
                other.slice.is_some() && other.is_field
            };
            let macroblock = &mut self.picture.macroblocks[address];
            if macroblock.slice.is_some() && macroblock.is_field == is_field {
                // There is what the lower layer has, in the same size. If that one
                // refers to pictures of its own, those here take their places.
                if self.is_first {
                    self.states[address].first_slice = number;
                    for (list, indices) in macroblock.ref_idx.iter_mut().enumerate() {
                        let count = slice.context.references[list].len() as i8;
                        for index in indices.iter_mut().filter(|index| **index >= count) {
                            *index = count.min(1) - 1;
                            *loss = Loss::All;
                        }
                    }
                }
                continue;
            }
            if below.is_some() && relation.is_some() && layer.inter_layer.is_some() {
                let empty = Entropy::Cavlc(BitReader::new(&[]));
                let qp = slice.header.slice_qp;
                let mut decoder =
                    SliceDecoder::new(&mut self.picture, filler, &slice.context, empty, qp);
                decoder.field_contexts = slice.field_contexts.as_deref();
                decoder.layer = Some(LayerPart {
                    slice: layer,
                    states: &mut self.states,
                    relation,
                    below,
                    number,
                    is_first: self.is_first,
                    inherited: Motion::default(),
                });
                decoder.select(address, is_field);
                let result = decoder.decode_at(address, SliceDecoder::inferred_macroblock);
                if result.is_ok() {
                    continue;
                }
            }
            self.losses[address] = Loss::All;
            self.picture.macroblocks[address].is_field = is_field;
            if is_last {
                continue;
            }
            // Something for the next layer to be predicted from.
            let mut macroblock = Macroblock::new(Some(filler));
            macroblock.is_field = is_field;
            if slice.header.slice_type == SliceType::I {
                macroblock.kind = Kind::IntraBase;
            } else {
                macroblock.ref_idx[0] = [0; 4];
            }
            self.picture.macroblocks[address] = macroblock;
            self.states[address] = State {
                qp: quantizers(slice.header.slice_qp, &slice.context),
                first_slice: number,
                slice: number,
                ..State::new()
            };
        }
    }

    /// Leaves out macroblocks that are better taken from other pictures. Returns how
    /// many of the others have losses.
    pub fn drop_lost(&mut self) -> usize {
        let mut count = 0;
        for (macroblock, loss) in self.picture.macroblocks.iter_mut().zip(&self.losses) {
            match loss {
                Loss::None => {}
                Loss::Some => count += 1,
                Loss::All => macroblock.slice = None,
            }
        }
        count
    }

    /// Decodes the data of a slice, which is number `number` of `slices`.
    /// `below` is the layer that has another size, if it is predicted from one.
    pub fn decode_slice(
        &mut self,
        slices: &[AnySlice],
        number: usize,
        relation: Option<&Relation>,
        below: Option<&Layer>,
    ) -> Result<()> {
        let AnySlice { slice, layer, .. } = &slices[number];
        let position = self.picture.start_of(&slice.header);
        if let Some(count) = layer.skipped_macroblocks {
            // There is no data, so no reader is needed either.
            let empty = Entropy::Cavlc(BitReader::new(&[]));
            let picture_slice = self.picture.add_slice(&slice.header, &slice.pps);
            let qp = slice.header.slice_qp;
            let picture = &mut self.picture;
            let mut decoder = SliceDecoder::new(picture, picture_slice, &slice.context, empty, qp);
            decoder.field_contexts = slice.field_contexts.as_deref();
            decoder.groups = slice.groups.as_ref();
            decoder.layer = Some(LayerPart {
                slice: layer,
                states: &mut self.states,
                relation: relation.filter(|_| layer.inter_layer.is_some()),
                below,
                number,
                is_first: self.is_first,
                inherited: Motion::default(),
            });
            return decoder.infer(position, count as usize);
        }
        let mut reader = BitReader::new(&slice.rbsp);
        reader.skip(slice.start as u32)?;
        let mut decoder = SliceDecoder::of_slice(&mut self.picture, slice, reader)?;
        let range = (
            usize::from(layer.scan_idx_start),
            usize::from(layer.scan_idx_end),
        );
        decoder.level_range = (range != (0, 15)).then_some(range);
        decoder.layer = Some(LayerPart {
            slice: layer,
            states: &mut self.states,
            relation: relation.filter(|_| layer.inter_layer.is_some()),
            below,
            number,
            is_first: self.is_first,
            inherited: Motion::default(),
        });
        decoder.run(position)
    }

    /// Predicts intra macroblocks and adds their residual, if that is still to
    /// be done (clause G.8.3.2).
    pub fn construct_intra(&mut self, slices: &[AnySlice]) {
        for number in 0..self.states.len() {
            let address = self.picture.address(number);
            self.construct_intra_macroblock(slices, address);
        }
    }

    fn construct_intra_macroblock(&mut self, slices: &[AnySlice], address: usize) {
        let macroblock = &self.picture.macroblocks[address];
        let is_own_kind = macroblock.is_intra() && macroblock.kind != Kind::IntraBase;
        let state = &self.states[address];
        if macroblock.slice.is_none() || !is_own_kind || state.is_constructed {
            return;
        }
        let residual = state.residual();
        let slice = &slices[state.slice].slice;
        // Neighbours can be of a lower layer, if they are not in this one.
        let number = self.picture.number(address);
        let first = self.picture.start_of(&slice.header);
        let belongs = |other: usize| {
            let other_number = self.picture.number(other);
            let groups = slice.groups.as_ref();
            self.picture.macroblocks[other].slice.is_some()
                && other_number >= first
                && groups.is_none_or(|groups| groups.is_same_group(number, other_number))
        };
        let neighbours = Neighbours::with(&self.picture, address, macroblock.is_field, belongs);
        let is_constrained = slice.context.constrained_intra_pred;
        let usable = Usable::new(&neighbours, |other| {
            let other_state = &self.states[other];
            let other = &self.picture.macroblocks[other];
            !is_constrained
                || other_state.slice != state.slice
                || match other.kind {
                    Kind::Intra4x4 | Kind::Intra8x8 | Kind::Intra16x16 => true,
                    Kind::Pcm => {
                        let layer = &slices[other_state.slice].layer;
                        !other.base_mode || layer.tcoeff_level_prediction_flag
                    }
                    _ => false,
                }
        });
        let intra_16x16_mode = state.intra_16x16_mode;
        let macroblock = macroblock.clone();
        let result = self.predict_intra(address, &macroblock, intra_16x16_mode, &usable, &residual);
        if result.is_err() {
            // It is predicted from samples that are not there.
            self.picture.mark_damaged();
            self.losses[address] = Loss::All;
        }
        self.states[address].is_constructed = true;
    }

    fn predict_intra(
        &mut self,
        address: usize,
        macroblock: &Macroblock,
        intra_16x16_mode: u8,
        usable: &Usable,
        residual: &Residual,
    ) -> Result<()> {
        let places = [0, 1, 2].map(|plane| self.picture.lines_of(address, plane));
        let planes = samples_mut(&mut self.picture);
        if macroblock.kind == Kind::Pcm {
            for (plane, samples) in planes.iter_mut().enumerate() {
                let (at, stride) = places[plane];
                let (start, width) = part_of(plane);
                for y in 0..width {
                    let row = &residual[start + y * width..][..width];
                    for (to, &sample) in samples[at + y * stride..].iter_mut().zip(row) {
                        *to = sample as u8;
                    }
                }
            }
            return Ok(());
        }
        let (origin, stride) = places[0];
        let mut target = Target {
            plane: &mut planes[0][..],
            at: origin,
            stride,
            depth: 8,
        };
        match macroblock.kind {
            Kind::Intra16x16 => {
                intra::predict_16x16(&mut target, intra_16x16_mode, usable.whole())?;
                add(&mut target, residual, 16, (16, 16));
            }
            kind => {
                let size = if kind == Kind::Intra8x8 { 2 } else { 1 };
                for &block in BLOCK_ORDER.iter().step_by(size * size) {
                    let (x, y) = (block % 4, block / 4);
                    let (available, top_right) = usable.of_block(x, y, size);
                    target.at = origin + 4 * (y * stride + x);
                    let mode = macroblock.intra_modes[block];
                    match kind {
                        Kind::Intra8x8 => {
                            intra::predict_8x8(&mut target, mode, available, top_right)?;
                        }
                        _ => intra::predict_4x4(&mut target, mode, available, top_right)?,
                    }
                    let residual = &residual[4 * (y * 16 + x)..];
                    add(&mut target, residual, 16, (4 * size, 4 * size));
                }
            }
        }
        for plane in 1..3 {
            let (at, stride) = places[plane];
            let mut target = Target {
                plane: &mut planes[plane][..],
                at,
                stride,
                depth: 8,
            };
            let mode = macroblock.intra_chroma_mode;
            intra::predict_chroma(&mut target, 8, mode, usable.whole(), usable.left)?;
            add(&mut target, &residual[part_of(plane).0..], 8, (8, 8));
        }
        Ok(())
    }

    /// Adds the residual of a macroblock to its samples.
    fn add_to_samples(&mut self, address: usize, residual: &Residual) {
        for plane in 0..3 {
            let (at, stride) = self.picture.lines_of(address, plane);
            let (start, width) = part_of(plane);
            let mut target = Target {
                plane: &mut samples_mut(&mut self.picture)[plane][..],
                at,
                stride,
                depth: 8,
            };
            add(&mut target, &residual[start..], width, (width, width));
        }
    }

    /// The residual of an inter macroblock together with that of the smaller
    /// layers (clause G.8.5.3).
    fn whole_residual(&self, address: usize) -> Residual {
        let state = &self.states[address];
        let mut residual = state.residual();
        if state.takes_residual {
            for plane in 0..3 {
                let (at, stride) = self.picture.lines_of(address, plane);
                let (start, width) = part_of(plane);
                for y in 0..width {
                    let row = &mut residual[start + y * width..][..width];
                    for (value, below) in
                        row.iter_mut().zip(&self.residual[plane][at + y * stride..])
                    {
                        *value = (*value + i32::from(*below)).clamp(-255, 255);
                    }
                }
            }
        }
        residual
    }

    /// Completes the samples of all macroblocks (clause G.8.1.5.6). `latest` is
    /// a slice of the last layer.
    pub fn construct(&mut self, slices: &[AnySlice], latest: usize, adds_levels: bool) {
        // Only without refinements some samples come from the smaller layer.
        let is_mixed = slices[latest].layer.header.quality_id == 0;
        self.complete(slices, latest, adds_levels, |layer, slices, address| {
            layer.construct_inter(slices, address, is_mixed);
        });
    }

    /// Completes what a larger layer is predicted from: the samples of intra
    /// macroblocks and the residual of others (clause G.8.1.3.2).
    pub fn construct_for_larger(
        &mut self,
        slices: &[AnySlice],
        latest: usize,
        adds_levels: bool,
        mut rules: Rules,
        relation: &Relation,
    ) {
        self.complete(slices, latest, adds_levels, |layer, _, address| {
            let residual = layer.whole_residual(address);
            layer.set_residual(address, &residual);
        });
        for address in 0..self.states.len() {
            if self.picture.macroblocks[address].is_intra() {
                self.set_residual(address, &[0; ALL]);
            }
        }
        for slice in &mut self.picture.slices {
            slice.disable_deblocking_filter_idc =
                relation.inter_layer.disable_deblocking_filter_idc;
            slice.filter_offsets = relation.inter_layer.filter_offsets;
        }
        rules.is_for_prediction = true;
        self.deblock(slices, latest, adds_levels, rules);
    }

    fn set_residual(&mut self, address: usize, residual: &Residual) {
        for plane in 0..3 {
            let (at, stride) = self.picture.lines_of(address, plane);
            let (start, width) = part_of(plane);
            for (y, row) in residual[start..][..width * width]
                .chunks_exact(width)
                .enumerate()
            {
                for (to, &value) in self.residual[plane][at + y * stride..].iter_mut().zip(row) {
                    *to = value as i16;
                }
            }
        }
    }

    /// Takes the samples and the residual of a smaller layer for the macroblocks
    /// that are predicted from it.
    pub fn take_from(&mut self, below: &Layer, relation: &Relation) {
        self.picture.inherit_damage(&below.picture);
        let is_mixing =
            !relation.is_simple && !relation.current.has_pairs && !relation.below.has_pairs;
        for address in 0..self.states.len() {
            let macroblock = &self.picture.macroblocks[address];
            if macroblock.slice.is_none() {
                continue;
            }
            let is_field = macroblock.is_field;
            let is_intra = macroblock.kind == Kind::IntraBase;
            let can_mix = is_mixing && macroblock.base_mode && !macroblock.is_intra();
            if self.states[address].takes_residual {
                let mut residual = [0; ALL];
                for plane in 0..3 {
                    let block = relation.residual(below, plane, address, is_field);
                    let (start, width) = part_of(plane);
                    let rows = residual[start..].chunks_exact_mut(width).take(width);
                    for (to, from) in rows.zip(block.chunks_exact(16)) {
                        to.copy_from_slice(&from[..width]);
                    }
                }
                self.set_residual(address, &residual);
            }
            if is_intra {
                let place = relation.place(&below.picture, address, is_field, (8, 8));
                if below.losses[place.address] == Loss::All {
                    self.losses[address] = Loss::All;
                }
                for plane in 0..3 {
                    let block = relation.intra(below, plane, address, is_field);
                    let (at, stride) = self.picture.lines_of(address, plane);
                    let (_, width) = part_of(plane);
                    let samples = &mut samples_mut(&mut self.picture)[plane];
                    for (y, row) in block.chunks_exact(16).take(width).enumerate() {
                        for (to, &from) in samples[at + y * stride..].iter_mut().zip(&row[..width])
                        {
                            *to = from as u8;
                        }
                    }
                }
            } else if can_mix {
                self.mix(below, relation, address);
            }
        }
    }

    /// Finds the samples of an inter macroblock that lie over intra macroblocks.
    fn mix(&mut self, below: &Layer, relation: &Relation, address: usize) {
        let is_field = relation.current.is_field;
        let is_over_intra = |x: usize, y: usize| {
            let sample = (x as i32, y as i32);
            let place = relation.place(&below.picture, address, is_field, sample);
            below.picture.macroblocks[place.address].is_intra()
        };
        // Macroblocks are never smaller here than below.
        if ![(0, 0), (15, 0), (0, 15), (15, 15)]
            .into_iter()
            .any(|(x, y)| is_over_intra(x, y))
        {
            return;
        }
        let mut samples = Box::new([None; ALL]);
        for plane in 0..3 {
            let block = relation.intra(below, plane, address, is_field);
            let (start, width) = part_of(plane);
            let step = 16 / width;
            for y in 0..width {
                for x in 0..width {
                    if is_over_intra(x * step, y * step) {
                        samples[start + y * width + x] = Some(block[16 * y + x] as u8);
                    }
                }
            }
        }
        self.mixed.push(Mixed { address, samples });
    }

    /// Puts the samples from a smaller layer over those that were predicted from
    /// other pictures. They do not take its residual, which is left out of
    /// `residual`.
    fn restore_mixed(&mut self, address: usize, residual: &mut Residual) {
        let place = self
            .mixed
            .binary_search_by_key(&address, |mixed| mixed.address);
        let Ok(place) = place else { return };
        let samples = &self.mixed[place].samples;
        let own_residual = self.states[address].residual();
        for plane in 0..3 {
            let (at, stride) = self.picture.lines_of(address, plane);
            let (start, width) = part_of(plane);
            let to = &mut samples_mut(&mut self.picture)[plane];
            for i in 0..width * width {
                if let Some(sample) = samples[start + i] {
                    to[at + i / width * stride + i % width] = sample;
                    residual[start + i] = own_residual[start + i];
                }
            }
        }
    }

    fn complete(
        &mut self,
        slices: &[AnySlice],
        latest: usize,
        adds_levels: bool,
        complete_inter: impl Fn(&mut Layer, &[AnySlice], usize),
    ) {
        let latest_context = &slices[latest].slice.context;
        let latest_layer = slices[latest].layer.header.number();
        for number in 0..self.states.len() {
            let address = self.picture.address(number);
            let macroblock = &self.picture.macroblocks[address];
            if macroblock.slice.is_none() {
                continue;
            }
            let is_intra = macroblock.is_intra();
            let kind = macroblock.kind;
            let state = &mut self.states[address];
            if adds_levels && slices[state.slice].layer.header.number() != latest_layer {
                // The chroma quantizers can be others than there.
                let qp = quantizers(state.qp[0], latest_context);
                if qp != state.qp && state.transform != Transform::Pcm {
                    let old = std::mem::replace(&mut state.qp, qp);
                    state.rescale_levels(old);
                    state.coefficients.fill(0);
                    state.scale(is_intra, latest_context);
                }
            }
            if kind == Kind::IntraBase {
                let residual = state.residual();
                self.add_to_samples(address, &residual);
            } else if is_intra {
                self.construct_intra_macroblock(slices, address);
            } else {
                complete_inter(self, slices, address);
            }
        }
    }

    fn construct_inter(&mut self, slices: &[AnySlice], address: usize, is_mixed: bool) {
        let first = &slices[self.states[address].first_slice].slice;
        let mut macroblock = self.picture.macroblocks[address].clone();
        let entropy = Entropy::Cavlc(BitReader::new(&[]));
        let mut decoder = SliceDecoder::new(&mut self.picture, 0, &first.context, entropy, 0);
        decoder.field_contexts = first.field_contexts.as_deref();
        decoder.select(address, macroblock.is_field);
        if decoder
            .predict_from_motion(address, &mut macroblock)
            .is_err()
        {
            // It refers to pictures that are not there.
            self.picture.mark_damaged();
            self.losses[address] = Loss::All;
        }

        let mut residual = self.whole_residual(address);
        if is_mixed {
            self.restore_mixed(address, &mut residual);
        }
        self.add_to_samples(address, &residual);
        // For the deblocking filter.
        let is_lowest = slices[self.states[address].slice].layer.header.number() == 0;
        for (block, count) in macroblock.total_coeff[..16].iter_mut().enumerate() {
            let first = block / 4 * 4 * 16 + block % 4 * 4;
            let rows = residual[first..].chunks(16).take(4);
            let is_zero = rows.flat_map(|row| &row[..4]).all(|r| *r == 0);
            let is_coded = is_lowest && *count > 0;
            *count = u8::from(!is_zero || is_coded);
        }
        self.picture.macroblocks[address] = macroblock;
    }

    /// Applies the deblocking filter (clause G.8.7), with the quantizer offsets of
    /// the last layer.
    pub fn deblock(&mut self, slices: &[AnySlice], latest: usize, adds_levels: bool, rules: Rules) {
        for (macroblock, state) in self.picture.macroblocks.iter_mut().zip(&self.states) {
            macroblock.qp = state.qp[0];
            macroblock.transform_8x8 = state.transform == Transform::Eight;
            // Whether there is anything for the filter to look at.
            let is_coded = macroblock.total_coeff[..16].iter().any(|count| *count > 0);
            macroblock.coded_block_pattern = u8::from(is_coded);
        }
        let latest = &slices[latest].slice;
        if adds_levels {
            // Without any levels, a quantizer counts for nothing.
            let mut last = [None; 8];
            for number in 0..self.states.len() {
                let address = self.picture.address(number);
                let group = latest
                    .groups
                    .as_ref()
                    .map_or(0, |groups| groups.group(number));
                let macroblock = &mut self.picture.macroblocks[address];
                let state = &self.states[address];
                let is_empty = macroblock.kind != Kind::Intra16x16
                    && state.levels.iter().all(|level| *level == 0);
                let last = &mut last[group];
                if let (true, Some(qp)) = (is_empty, *last) {
                    macroblock.qp = qp;
                }
                *last = Some(macroblock.qp);
            }
        }
        for macroblock in &mut self.picture.macroblocks {
            if macroblock.kind == Kind::Pcm {
                macroblock.qp = 0;
            }
        }
        for slice in &mut self.picture.slices {
            slice.chroma_qp_index_offset = latest.context.chroma_qp_index_offset;
        }
        deblock::deblock_layer(&mut self.picture, rules);
    }
}

impl SliceDecoder<'_> {
    /// Decodes a slice without data, in which everything comes from the layer
    /// below.
    fn infer(&mut self, mut position: usize, count: usize) -> Result<()> {
        for _ in 0..count {
            if position >= self.picture.macroblocks.len() {
                return Err(Error::Invalid("num_mbs_in_slice"));
            }
            let address = self.picture.address(position);
            if self.picture.has_pairs && position % 2 == 0 {
                let relation = self.layer.as_ref().and_then(|layer| layer.relation);
                let is_field = if relation.is_some_and(|r| !r.is_resampled) {
                    self.picture.macroblocks[address].is_field
                } else {
                    let (left, above) = self.pairs_beside(address);
                    left.or(above).unwrap_or(false)
                };
                self.select(address, is_field);
            } else {
                let is_field = self.is_field;
                self.select(address, is_field);
            }
            self.decode_at(address, SliceDecoder::inferred_macroblock)?;
            position = self.after(position);
        }
        Ok(())
    }
}

/// The shape of the picture that a slice belongs to.
pub(crate) fn shape_of(slice: &AnySlice) -> Shape {
    Shape::new(&slice.sps, &slice.slice.header)
}
