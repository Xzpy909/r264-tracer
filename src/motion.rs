//! Motion data of P and B macroblocks: reading it (clause 7.3.5.1 and
//! 7.3.5.2) and deriving motion vectors (clause 8.4.1).

use crate::dpb::{Reference, distance_scale, frame_of, reference_id};
use crate::error::{Error, Result};
use crate::inter::{self, Area, Lines, MotionVector};
use crate::macroblock::SliceDecoder;
use crate::neighbours::Neighbours;
use crate::picture::{Kind, Macroblock, Picture};
use crate::recovery::Damage;
use crate::slice_context::SliceContext;

/// A partition of a macroblock, in units of 4x4 blocks.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Partition {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

const fn partition(x: usize, y: usize, width: usize, height: usize) -> Partition {
    Partition {
        x,
        y,
        width,
        height,
    }
}

impl Partition {
    /// An 8x8 block, given its number.
    pub fn of_8x8(i: usize) -> Partition {
        partition(i % 2 * 2, i / 2 * 2, 2, 2)
    }

    /// The same partition with its place relative to an 8x8 block.
    pub fn within(self, block: Partition) -> Partition {
        Partition {
            x: self.x + block.x,
            y: self.y + block.y,
            ..self
        }
    }

    /// Raster position of the first 4x4 block.
    pub fn block(self) -> usize {
        self.y * 4 + self.x
    }

    /// The 8x8 block that contains it.
    pub fn block_8x8(self) -> usize {
        self.y / 2 * 2 + self.x / 2
    }

    /// Fills the partition in an array with one entry for each 4x4 block.
    pub fn fill<T: Copy>(self, blocks: &mut [T; 16], value: T) {
        for y in self.y..self.y + self.height {
            blocks[y * 4 + self.x..][..self.width].fill(value);
        }
    }

    /// The same with one entry for each 8x8 block.
    pub fn fill_8x8<T: Copy>(self, blocks: &mut [T; 4], value: T) {
        for y in self.y / 2..(self.y + self.height).div_ceil(2) {
            for x in self.x / 2..(self.x + self.width).div_ceil(2) {
                blocks[y * 2 + x] = value;
            }
        }
    }
}

pub(crate) const WHOLE: Partition = partition(0, 0, 4, 4);

/// 16x16, 16x8 and 8x16.
pub(crate) const LARGE_PARTITIONS: [&[Partition]; 3] = [
    &[WHOLE],
    &[partition(0, 0, 4, 2), partition(0, 2, 4, 2)],
    &[partition(0, 0, 2, 4), partition(2, 0, 2, 4)],
];

/// 8x8, 8x4, 4x8 and 4x4, relative to the 8x8 block.
pub(crate) const SMALL_PARTITIONS: [&[Partition]; 4] = [
    &[partition(0, 0, 2, 2)],
    &[partition(0, 0, 2, 1), partition(0, 1, 2, 1)],
    &[partition(0, 0, 1, 2), partition(1, 0, 1, 2)],
    &[
        partition(0, 0, 1, 1),
        partition(1, 0, 1, 1),
        partition(0, 1, 1, 1),
        partition(1, 1, 1, 1),
    ],
];

/// Which reference lists a partition uses: bit 0 for list 0, bit 1 for 1.
pub(crate) type Lists = u8;
const L0: Lists = 1;
const L1: Lists = 2;
const BI: Lists = 3;

/// `mb_type` 4 to 21 of B slices, in pairs of 16x8 and 8x16 (Table 7-14).
pub(crate) const B_LISTS: [[Lists; 2]; 9] = [
    [L0, L0],
    [L1, L1],
    [L0, L1],
    [L1, L0],
    [L0, BI],
    [L1, BI],
    [BI, L0],
    [BI, L1],
    [BI, BI],
];

/// `sub_mb_type` 1 to 12 of B slices: index of the shape in
/// [`SMALL_PARTITIONS`] and the lists (Table 7-18).
pub(crate) const B_SUB_TYPES: [(usize, Lists); 12] = [
    (0, L0),
    (0, L1),
    (0, BI),
    (1, L0),
    (2, L0),
    (1, L1),
    (2, L1),
    (1, BI),
    (2, BI),
    (3, L0),
    (3, L1),
    (3, BI),
];

/// What a neighbouring block predicts from in one list: reference index, or
/// -1 if it does not use the list, and motion vector.
type NeighbourMotion = (i8, MotionVector);

/// Left, above, and above right or else above left.
type NeighbourMotions = [Option<NeighbourMotion>; 3];

impl SliceDecoder<'_> {
    /// Reads and derives the motion data of an inter macroblock and predicts
    /// its samples. Returns whether the macroblock can have the 8x8 transform,
    /// which needs partitions that are not smaller.
    pub(crate) fn inter_prediction(
        &mut self,
        address: usize,
        neighbours: &Neighbours,
        current: &mut Macroblock,
        mb_type: u8,
    ) -> Result<bool> {
        // Shape and lists of the partitions, unless there are four of 8x8.
        let large = match (self.context.is_b(), mb_type) {
            (false, 0..3) => Some((usize::from(mb_type), [L0; 2])),
            (true, 0) if self.is_higher_layer() => {
                current.kind = Kind::Direct;
                current.direct_blocks = 0b1111;
                self.layer_direct_motion(neighbours, current)?;
                return Ok(self.context.direct_8x8_inference);
            }
            (true, 0) => {
                current.kind = Kind::Direct;
                self.direct_motion(address, neighbours, current, 0b1111)?;
                self.predict_samples(address, current)?;
                return Ok(self.context.direct_8x8_inference);
            }
            (true, 1..4) => Some((0, [mb_type; 2])),
            (true, 4..22) => Some((
                1 + usize::from(mb_type % 2),
                B_LISTS[usize::from(mb_type) / 2 - 2],
            )),
            _ => None,
        };
        let mut allows_8x8 = true;
        if let Some((shape, lists)) = large {
            let partitions = LARGE_PARTITIONS[shape];
            let inherited =
                self.motion_flags(address, current.is_field, &lists[..partitions.len()])?;
            for (list, inherited) in inherited.into_iter().enumerate() {
                for (i, (part, lists)) in partitions.iter().zip(lists).enumerate() {
                    if lists >> list & 1 == 0 {
                        continue;
                    }
                    if inherited >> i & 1 == 1 {
                        self.inherit_reference(current, list, *part)?;
                    } else {
                        let index = self.ref_idx(neighbours, current, list, part.block_8x8())?;
                        self.set_reference(current, list, *part, index)?;
                    }
                }
            }
            for list in 0..2 {
                let mut done = 0;
                for (part, lists) in partitions.iter().zip(lists) {
                    if lists >> list & 1 == 1 {
                        self.vector(neighbours, current, list, &mut done, *part, shape != 0)?;
                    } else {
                        mark_done(&mut done, *part);
                    }
                }
            }
        } else {
            let p_8x8ref0 = !self.context.is_b() && mb_type == 4;
            allows_8x8 = self.sub_macroblocks(address, neighbours, current, p_8x8ref0)?;
        }
        self.predict_samples(address, current)?;
        Ok(allows_8x8)
    }

    /// `sub_mb_pred()`. In P_8x8ref0 macroblocks the reference indices are
    /// left out because all are 0. Returns whether no partition is smaller
    /// than 8x8.
    fn sub_macroblocks(
        &mut self,
        address: usize,
        neighbours: &Neighbours,
        current: &mut Macroblock,
        only_ref_0: bool,
    ) -> Result<bool> {
        // Shape and lists of each 8x8 block; no lists for direct prediction.
        let mut types = [(0, 0); 4];
        for (i, entry) in types.iter_mut().enumerate() {
            let sub_type = usize::from(self.sub_mb_type()?);
            *entry = if !self.context.is_b() {
                (sub_type, L0)
            } else if sub_type > 0 {
                B_SUB_TYPES[sub_type - 1]
            } else {
                current.direct_blocks |= 1 << i;
                (0, 0)
            };
        }
        let lists = types.map(|(_, lists)| lists);
        let inherited = self.motion_flags(address, current.is_field, &lists)?;
        let is_layer_direct = self.is_higher_layer() && current.direct_blocks != 0;
        if current.direct_blocks != 0 && !is_layer_direct {
            // This only depends on other macroblocks, so it can come first.
            self.direct_motion(address, neighbours, current, current.direct_blocks)?;
        }
        let block = Partition::of_8x8;
        for (list, inherited) in inherited.into_iter().enumerate() {
            for (i, (_, lists)) in types.into_iter().enumerate() {
                if inherited >> i & 1 == 1 {
                    self.inherit_reference(current, list, block(i))?;
                } else if lists >> list & 1 == 1 {
                    let index = if only_ref_0 {
                        0
                    } else {
                        self.ref_idx(neighbours, current, list, i)?
                    };
                    self.set_reference(current, list, block(i), index)?;
                }
            }
        }
        if is_layer_direct {
            // These depend on the blocks before them.
            let direct = current.direct_blocks;
            for i in (0..4).filter(|i| direct >> i & 1 == 1) {
                self.layer_direct_references(neighbours, current, block(i));
            }
        }
        for list in 0..2 {
            let mut done = 0;
            for (i, (shape, lists)) in types.into_iter().enumerate() {
                if is_layer_direct && current.direct_blocks >> i & 1 == 1 {
                    self.layer_direct_vector(neighbours, current, list, done, block(i));
                }
                if lists >> list & 1 == 0 {
                    mark_done(&mut done, block(i));
                    continue;
                }
                for part in SMALL_PARTITIONS[shape] {
                    let part = part.within(block(i));
                    self.vector(neighbours, current, list, &mut done, part, false)?;
                }
            }
        }
        let direct_allows = current.direct_blocks == 0 || self.context.direct_8x8_inference;
        Ok(direct_allows && types.iter().all(|(shape, _)| *shape == 0))
    }

    /// Predicts a P_Skip (clause 8.4.1.1) or B_Skip macroblock.
    pub(crate) fn skip_prediction(
        &mut self,
        address: usize,
        neighbours: &Neighbours,
        current: &mut Macroblock,
    ) -> Result<()> {
        if self.context.is_b() && self.is_higher_layer() {
            current.direct_blocks = 0b1111;
            return self.layer_direct_motion(neighbours, current);
        }
        if self.context.is_b() {
            self.direct_motion(address, neighbours, current, 0b1111)?;
            return self.predict_samples(address, current);
        }
        self.set_reference(current, 0, WHOLE, 0)?;
        let motions = self.neighbour_motions(neighbours, current, 0, 0, WHOLE);
        current.vectors[0] = [skip_vector(motions); 16];
        self.predict_samples(address, current)
    }

    fn set_reference(
        &self,
        current: &mut Macroblock,
        list: usize,
        part: Partition,
        index: u8,
    ) -> Result<()> {
        // In SVC streams, only the last layer needs the picture itself.
        let id = match self.context.reference(list, usize::from(index)) {
            Ok(reference) => reference.id,
            Err(_) if self.layer.is_some() => 0,
            Err(error) => return Err(error),
        };
        part.fill_8x8(&mut current.ref_idx[list], index as i8);
        part.fill_8x8(&mut current.ref_ids[list], id);
        Ok(())
    }

    /// Takes the reference index of a partition from the lower layer.
    fn inherit_reference(
        &self,
        current: &mut Macroblock,
        list: usize,
        part: Partition,
    ) -> Result<()> {
        let layer = self.layer.as_ref();
        let index = layer.map_or(-1, |layer| layer.inherited.ref_idx[list][part.block_8x8()]);
        let index = u8::try_from(index).map_err(|_| Error::Invalid("motion of the lower layer"))?;
        self.set_reference(current, list, part, index)?;
        let mut blocks = [0, 1, 2, 3].map(|i| current.inherited_blocks[list] >> i & 1);
        part.fill_8x8(&mut blocks, 1);
        current.inherited_blocks[list] = (0..4).map(|i| blocks[i] << i).sum();
        Ok(())
    }

    /// Direct prediction in the higher layers of SVC streams, which only depends
    /// on the neighbours (clause G.8.4.1.2).
    fn layer_direct_motion(
        &mut self,
        neighbours: &Neighbours,
        current: &mut Macroblock,
    ) -> Result<()> {
        self.layer_direct_references(neighbours, current, WHOLE);
        for list in 0..2 {
            self.layer_direct_vector(neighbours, current, list, 0, WHOLE);
        }
        Ok(())
    }

    fn layer_direct_references(
        &self,
        neighbours: &Neighbours,
        current: &mut Macroblock,
        part: Partition,
    ) {
        let mut done = 0;
        for block in 0..part.block_8x8() {
            mark_done(&mut done, partition(block % 2 * 2, block / 2 * 2, 2, 2));
        }
        let indices = [0, 1].map(|list| {
            let motions = self.neighbour_motions(neighbours, current, list, done, part);
            let indices = motions.iter().flatten().map(|(index, _)| *index);
            indices.filter(|&index| index >= 0).min().unwrap_or(-1)
        });
        for list in 0..2 {
            let index = if indices == [-1; 2] { 0 } else { indices[list] };
            part.fill_8x8(&mut current.ref_idx[list], index);
        }
    }

    fn layer_direct_vector(
        &self,
        neighbours: &Neighbours,
        current: &mut Macroblock,
        list: usize,
        done: u16,
        part: Partition,
    ) {
        let index = current.ref_idx[list][part.block_8x8()];
        if index >= 0 {
            let motions = self.neighbour_motions(neighbours, current, list, done, part);
            part.fill(
                &mut current.vectors[list],
                median_prediction(motions, index),
            );
        }
    }

    /// Reads the motion vector of a partition. `is_half` is set for 16x8 and
    /// 8x16 partitions, which have a preferred neighbour (clause 8.4.1.3).
    fn vector(
        &mut self,
        neighbours: &Neighbours,
        current: &mut Macroblock,
        list: usize,
        done: &mut u16,
        part: Partition,
        is_half: bool,
    ) -> Result<()> {
        let wanted = current.ref_idx[list][part.block_8x8()];
        let is_inherited = current.inherited_blocks[list] >> part.block_8x8() & 1 == 1;
        let motions = self.neighbour_motions(neighbours, current, list, *done, part);
        let predicted = match &self.layer {
            Some(layer) if is_inherited => layer.inherited.vectors[list][part.block()],
            _ => vector_prediction(motions, part, wanted, is_half),
        };
        let [x, y] = self.motion_vector_difference(neighbours, current, list, part.block())?;
        let vector = MotionVector {
            x: predicted.x.wrapping_add(x as i16),
            y: predicted.y.wrapping_add(y as i16),
        };
        part.fill(&mut current.vectors[list], vector);
        // Larger values make no difference for the choice of contexts.
        let sizes = [x, y].map(|d| d.unsigned_abs().min(255) as u8);
        part.fill(&mut current.vector_differences[list], sizes);
        mark_done(done, part);
        Ok(())
    }

    fn neighbour_motions(
        &self,
        neighbours: &Neighbours,
        current: &Macroblock,
        list: usize,
        done: u16,
        part: Partition,
    ) -> NeighbourMotions {
        neighbour_motions(self.picture, neighbours, current, list, done, part)
    }

    /// Derives the motion data of the 8x8 blocks in `blocks`, a bit mask, with
    /// direct prediction (clause 8.4.1.2).
    fn direct_motion(
        &mut self,
        address: usize,
        neighbours: &Neighbours,
        current: &mut Macroblock,
        blocks: u8,
    ) -> Result<()> {
        current.direct_blocks = blocks;
        let context = self.context;
        let width_in_mbs = self.picture.width_in_mbs;
        // The place in the picture, or in the field of a field macroblock.
        let place = (
            address % width_in_mbs,
            (address / width_in_mbs) >> u32::from(current.is_field),
        );
        let second = context.reference(1, 0)?;
        self.picture.use_reference(second);

        // Spatial prediction uses the same references and vectors for the
        // whole macroblock, apart from vectors that are set to zero.
        let spatial = if self.context.direct_spatial {
            spatial_motions(self.picture, neighbours, current)
        } else {
            [(-1, MotionVector::default()); 2]
        };

        for block in (0..16).filter(|b| blocks >> (b / 8 * 2 + b % 4 / 2) & 1 == 1) {
            let block_8x8 = block / 8 * 2 + block % 4 / 2;
            let inferred = if self.context.direct_8x8_inference {
                // The corner of the macroblock that is in the same 8x8 block.
                [0, 3, 12, 15][block_8x8]
            } else {
                block
            };
            let (colocated, colocated_block, change) =
                context.colocated(second, place, width_in_mbs, inferred);
            let (col_list, (col_index, col_vector)) = motion_there(colocated, colocated_block);

            let motion: [NeighbourMotion; 2] = if self.context.direct_spatial {
                let can_be_still = !second.is_long_term && !second.is_other_view;
                let is_still = can_be_still && is_still((col_index, col_vector));
                spatial.map(|motion| stop_if(is_still, motion))
            } else {
                let col_vector = MotionVector {
                    y: change.vertical(col_vector.y),
                    ..col_vector
                };
                let index = if col_index < 0 {
                    0
                } else {
                    let id = colocated.ref_ids[col_list][block_8x8_of(colocated_block)];
                    let id = change.reference(id, self.context.parity);
                    let found = self.context.references[0]
                        .iter()
                        .position(|r| r.as_ref().is_some_and(|r| r.id == id));
                    // Only after damage it is not there.
                    if found.is_none() {
                        self.picture.damage.add(Damage::BEFORE_START);
                    }
                    found.unwrap_or(0)
                };
                let first = self.context.reference(0, index)?;
                let vectors = match distance_scale(self.context.poc, first, second) {
                    None => [col_vector, MotionVector::default()],
                    Some(scale) => {
                        let scaled = |v: i16| ((scale * i32::from(v) + 128) >> 8) as i16;
                        let (x, y) = (scaled(col_vector.x), scaled(col_vector.y));
                        let rest = MotionVector {
                            x: x.wrapping_sub(col_vector.x),
                            y: y.wrapping_sub(col_vector.y),
                        };
                        [MotionVector { x, y }, rest]
                    }
                };
                [(index as i8, vectors[0]), (0, vectors[1])]
            };
            for (list, (index, vector)) in motion.into_iter().enumerate() {
                current.ref_idx[list][block_8x8] = index;
                current.vectors[list][block] = vector;
                if index >= 0 {
                    current.ref_ids[list][block_8x8] =
                        self.context.reference(list, index as usize)?.id;
                }
            }
        }
        Ok(())
    }

    /// Finds the pictures that the reference indices of a macroblock stand for,
    /// and predicts its samples from them.
    pub(crate) fn predict_from_motion(
        &mut self,
        address: usize,
        current: &mut Macroblock,
    ) -> Result<()> {
        for list in 0..2 {
            for block in 0..4 {
                if let Ok(index) = usize::try_from(current.ref_idx[list][block]) {
                    current.ref_ids[list][block] = self.context.reference(list, index)?.id;
                }
            }
        }
        self.predict_samples(address, current)
    }

    /// Predicts the samples of the macroblock from its motion data.
    pub(crate) fn predict_samples(
        &mut self,
        address: usize,
        current: &mut Macroblock,
    ) -> Result<()> {
        if self.layer.is_some() {
            return Ok(());
        }
        // Blocks with the same motion are predicted together.
        const BLOCKS_8X8: [[usize; 4]; 4] =
            [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]];
        if (0..2).all(|list| {
            current.ref_idx[list] == [current.ref_idx[list][0]; 4]
                && current.vectors[list] == [current.vectors[list][0]; 16]
        }) {
            current.is_uniform = true;
            return self.predict_partition(address, current, WHOLE);
        }
        for blocks in BLOCKS_8X8 {
            if current
                .vectors
                .iter()
                .all(|v| blocks.iter().all(|&block| v[block] == v[blocks[0]]))
            {
                let part = partition(blocks[0] % 4, blocks[0] / 4, 2, 2);
                self.predict_partition(address, current, part)?;
            } else {
                for block in blocks {
                    let part = partition(block % 4, block / 4, 1, 1);
                    self.predict_partition(address, current, part)?;
                }
            }
        }
        Ok(())
    }

    fn predict_partition(
        &mut self,
        address: usize,
        current: &Macroblock,
        part: Partition,
    ) -> Result<()> {
        let width_in_mbs = self.picture.width_in_mbs;
        let (x, y) = (address % width_in_mbs, address / width_in_mbs);
        let stride = self.picture.stride(0);
        // A field macroblock lies in the lines of its field.
        let (y, lines) = match current.is_field {
            false => (y, Lines { start: 0, stride }),
            true => {
                let start = y % 2 * stride;
                let stride = 2 * stride;
                (y / 2, Lines { start, stride })
            }
        };
        let area = Area {
            x: x * 16 + part.x * 4,
            y: y * 16 + part.y * 4,
            width: part.width * 4,
            height: part.height * 4,
        };
        let context = self.context;
        let mut sources = [None; 2];
        for (list, source) in sources.iter_mut().enumerate() {
            let (index, vector) = current.motion(list, part.block());
            if index >= 0 {
                let reference = context.reference(list, index as usize)?;
                self.picture.use_reference(reference);
                let offset = match (context.parity, reference.parity) {
                    (Some(1), Some(0)) => 2,
                    (Some(0), Some(1)) => -2,
                    _ => 0,
                };
                *source = Some((&reference.view, vector, offset));
            }
        }
        let indices = [0, 1].map(|list| current.ref_idx[list][part.block_8x8()]);
        let weights = context.weights(indices);
        inter::predict(
            &mut self.picture.planes,
            self.picture.format,
            lines,
            area,
            sources,
            weights.as_ref(),
        );
        Ok(())
    }
}

/// The 8x8 block that a 4x4 block belongs to.
fn block_8x8_of(block: usize) -> usize {
    block / 8 * 2 + block % 4 / 2
}

/// How direct prediction has to change motion data that comes from a field when
/// the current picture is a frame, or the other way round (`vertMvScale`).
#[derive(Clone, Copy)]
enum Change {
    None,
    FrameToField,
    FieldToFrame,
}

impl Change {
    fn vertical(self, y: i16) -> i16 {
        match self {
            Change::None => y,
            Change::FrameToField => y / 2,
            Change::FieldToFrame => y.wrapping_mul(2),
        }
    }

    /// The picture to look for in list 0 instead of the one with this id.
    fn reference(self, id: u32, parity: Option<usize>) -> u32 {
        match self {
            Change::None => id,
            Change::FrameToField => reference_id(frame_of(id), parity),
            Change::FieldToFrame => reference_id(frame_of(id), None),
        }
    }
}

impl SliceContext {
    /// The macroblock in the first picture of list 1 whose motion data direct
    /// prediction starts from, and the 4x4 block in it (clause 8.4.1.2.1).
    fn colocated<'a>(
        &self,
        second: &'a Reference,
        (x, y): (usize, usize),
        width_in_mbs: usize,
        block: usize,
    ) -> (&'a Macroblock, usize, Change) {
        let picture = &second.view.picture;
        let at = |y: usize| y * width_in_mbs + x;
        // Only the outer rows of blocks matter, because streams with fields
        // always have `direct_8x8_inference_flag`.
        let half = block / 8;
        // The block in a field macroblock that has the lines of a block in one
        // half of a frame macroblock.
        let in_field = (y % 2 * 2 + half) * 4 + block % 4;
        let [top, bottom] = second.field_pocs.map(|poc| poc.abs_diff(self.poc));
        let nearer = usize::from(top >= bottom);
        if second.view.is_field_of_frame() {
            let first = picture.macroblock(at(2 * y));
            if first.is_field {
                let macroblock = picture.macroblock(at(2 * y + self.parity.unwrap_or(0)));
                return (macroblock, block, Change::None);
            }
            let macroblock = picture.macroblock(at(2 * y + half));
            (macroblock, half * 8 + block % 4, Change::FrameToField)
        } else if let Some(fields) = &second.fields {
            let macroblock = fields[nearer].macroblock(at(y / 2));
            (macroblock, in_field, Change::FieldToFrame)
        } else {
            let macroblock = picture.macroblock(at(y));
            if macroblock.is_field {
                let macroblock = picture.macroblock(at(y / 2 * 2 + nearer));
                return (macroblock, in_field, Change::FieldToFrame);
            }
            (macroblock, block, Change::None)
        }
    }
}

pub(crate) fn mark_done(done: &mut u16, part: Partition) {
    for y in part.y..part.y + part.height {
        *done |= ((1 << part.width) - 1) << (y * 4 + part.x);
    }
}

/// Clause 8.4.1.3.2. Bit n of `done` is set if block n of the current
/// macroblock comes earlier in decoding order.
fn neighbour_motions(
    picture: &Picture,
    neighbours: &Neighbours,
    current: &Macroblock,
    list: usize,
    done: u16,
    part: Partition,
) -> NeighbourMotions {
    // The motion at a column of blocks and a line of samples.
    let at = |x: isize, line: isize| -> Option<NeighbourMotion> {
        let column = (x & 3) as usize;
        let (address, line) = match (x, usize::try_from(line)) {
            (..0, Err(_)) => neighbours.above_left?,
            (0..4, Err(_)) => (neighbours.above?, 15),
            (_, Err(_)) => (neighbours.above_right?, 15),
            (..0, Ok(line)) => neighbours.left?.at(line),
            (_, Ok(line)) => {
                let block = line / 4 * 4 + column;
                let available = x < 4 && done >> block & 1 == 1;
                return available.then(|| current.motion(list, block));
            }
        };
        let other = &picture.macroblocks[address];
        let (index, mut vector) = other.motion(list, line / 4 * 4 + column);
        // Fields have half as many lines as frames and two indices for
        // each of those of a frame. Unused lists keep their index of -1.
        let index = match (other.is_field, current.is_field) {
            (true, false) => {
                vector.y = vector.y.wrapping_mul(2);
                index >> 1
            }
            (false, true) => {
                vector.y /= 2;
                if index < 0 { index } else { index * 2 }
            }
            _ => index,
        };
        Some((index, vector))
    };
    let (x, line) = (part.x as isize, part.y as isize * 4);
    let right = x + part.width as isize;
    [
        at(x - 1, line),
        at(x, line - 1),
        at(right, line - 1).or_else(|| at(x - 1, line - 1)),
    ]
}

/// What spatial direct prediction uses for the whole macroblock, apart from vectors
/// that are set to zero (clause 8.4.1.2.2).
fn spatial_motions(
    picture: &Picture,
    neighbours: &Neighbours,
    current: &Macroblock,
) -> [NeighbourMotion; 2] {
    let still = MotionVector::default();
    let motions = [0, 1].map(|list| {
        let motions = neighbour_motions(picture, neighbours, current, list, 0, WHOLE);
        let indices = motions.iter().flatten().map(|(index, _)| *index);
        match indices.filter(|&index| index >= 0).min() {
            Some(index) => (index, median_prediction(motions, index)),
            None => (-1, still),
        }
    });
    match motions {
        [(..0, _), (..0, _)] => [(0, still); 2],
        motions => motions,
    }
}

/// The motion that direct prediction takes from another picture: from list 0 if
/// used, or else from list 1. Returns the list as well.
fn motion_there(colocated: &Macroblock, block: usize) -> (usize, NeighbourMotion) {
    match colocated.motion(0, block) {
        (..0, _) => (1, colocated.motion(1, block)),
        motion => (0, motion),
    }
}

/// `colZeroFlag` for a short-term reference picture.
fn is_still((index, vector): NeighbourMotion) -> bool {
    index == 0 && vector.x.abs() <= 1 && vector.y.abs() <= 1
}

/// Spatial direct prediction where the other picture is still or not.
fn stop_if(is_still: bool, (index, vector): NeighbourMotion) -> NeighbourMotion {
    match index {
        0 if is_still => (0, MotionVector::default()),
        _ => (index, vector),
    }
}

/// Spatial direct prediction of a macroblock in a stream without fields and with
/// `direct_8x8_inference_flag`. `colocated` is the macroblock at the same place of
/// the first picture in list 1. The ids of the pictures are left out.
#[cfg(feature = "unstable-encoder")]
pub(crate) fn predict_direct(
    picture: &Picture,
    neighbours: &Neighbours,
    current: &mut Macroblock,
    colocated: &Macroblock,
) {
    let motions = spatial_motions(picture, neighbours, current);
    for (i, corner) in [0, 3, 12, 15].into_iter().enumerate() {
        let is_still = is_still(motion_there(colocated, corner).1);
        for (list, motion) in motions.into_iter().enumerate() {
            let (index, vector) = stop_if(is_still, motion);
            let part = Partition::of_8x8(i);
            part.fill_8x8(&mut current.ref_idx[list], index);
            part.fill(&mut current.vectors[list], vector);
        }
    }
}

/// The motion vector of a P_Skip macroblock (clause 8.4.1.1).
fn skip_vector(motions: NeighbourMotions) -> MotionVector {
    let is_still = |motion: Option<NeighbourMotion>| match motion {
        Some(motion) => motion == (0, MotionVector::default()),
        None => true,
    };
    if is_still(motions[0]) || is_still(motions[1]) {
        MotionVector::default()
    } else {
        median_prediction(motions, 0)
    }
}

/// What the vector of a partition is coded relative to. `is_half` is set for 16x8
/// and 8x16 partitions, which have a preferred neighbour (clause 8.4.1.3).
fn vector_prediction(
    motions: NeighbourMotions,
    part: Partition,
    wanted: i8,
    is_half: bool,
) -> MotionVector {
    let preferred = match (part.width, part.x, part.y) {
        _ if !is_half => None,
        (4, _, 0) => motions[1],
        (4, _, _) | (_, 0, _) => motions[0],
        _ => motions[2],
    };
    match preferred {
        Some((index, vector)) if index == wanted => vector,
        _ => median_prediction(motions, wanted),
    }
}

/// What the encoder needs to know about the blocks around a partition, for one of
/// the reference lists.
#[cfg(feature = "unstable-encoder")]
pub(crate) struct Surroundings(NeighbourMotions);

#[cfg(feature = "unstable-encoder")]
impl Surroundings {
    /// `done` tells which blocks of the macroblock are there already, see
    /// [`mark_done`].
    pub fn new(
        picture: &Picture,
        neighbours: &Neighbours,
        current: &Macroblock,
        list: usize,
        done: u16,
        part: Partition,
    ) -> Surroundings {
        Surroundings(neighbour_motions(
            picture, neighbours, current, list, done, part,
        ))
    }

    /// The vector of the macroblock if it is skipped.
    pub fn skip_vector(&self) -> MotionVector {
        skip_vector(self.0)
    }

    /// What the vector of the partition is coded relative to.
    pub fn prediction(&self, part: Partition, index: i8, is_half: bool) -> MotionVector {
        vector_prediction(self.0, part, index, is_half)
    }

    /// The vectors that are there, whatever picture they are for.
    pub fn vectors(&self) -> impl Iterator<Item = MotionVector> {
        let used = self
            .0
            .into_iter()
            .flatten()
            .filter(|(index, _)| *index >= 0);
        used.map(|(_, vector)| vector)
    }
}

/// Median prediction (clause 8.4.1.3.1) for the reference index `wanted`.
fn median_prediction(motions: NeighbourMotions, wanted: i8) -> MotionVector {
    if let [Some((_, vector)), None, None] = motions {
        return vector;
    }
    let motions = motions.map(|m| m.unwrap_or((-1, MotionVector::default())));
    let mut matching = motions.iter().filter(|(index, _)| *index == wanted);
    if let (Some((_, vector)), None) = (matching.next(), matching.next()) {
        return *vector;
    }
    let median = |[a, b, c]: [i16; 3]| a.min(b).max(a.max(b).min(c));
    MotionVector {
        x: median(motions.map(|(_, v)| v.x)),
        y: median(motions.map(|(_, v)| v.y)),
    }
}

impl Macroblock {
    pub fn motion(&self, list: usize, block: usize) -> NeighbourMotion {
        (
            self.ref_idx[list][block / 8 * 2 + block % 4 / 2],
            self.vectors[list][block],
        )
    }
}
