//! Chooses how to code each macroblock, and does so.

use std::sync::Arc;

use super::cost::{Block, Lambda, satd, satd_8x8, vector_cost};
use super::headers::Level;
use super::interpolated::Interpolated;
use super::quantize::{Quantizer, transform_4x4, transform_8x8};
use super::search::Search;
use super::syntax::{Coded, Entropy, MacroblockWriter, Shape, has_levels, predicted_mode};
use crate::dpb::Reference;
use crate::inter::{self, Area, Lines, MotionVector, Weights};
use crate::intra::{self, Available, Target};
use crate::macroblock::{BLOCK_ORDER, Levels};
use crate::motion::{
    LARGE_PARTITIONS, Partition, SMALL_PARTITIONS, Surroundings, WHOLE, mark_done, predict_direct,
};
use crate::neighbours::{Neighbours, Usable};
use crate::picture::{Kind, Macroblock, Picture};
use crate::scaling::LevelScale;
use crate::slice::SliceType;
use crate::slice_context::SliceContext;
use crate::transform::{
    Scan, add_residual_4x4, add_residual_8x8, chroma_dc, chroma_qp, luma_dc, scale_4x4, scale_8x8,
};

/// The most bits that a macroblock may have (clause A.3.1), with some room for the
/// end of the slice. An I_PCM macroblock has less.
const MAX_BITS: usize = 3200 - 16;

/// Bits for choosing an Intra_16x16 or chroma prediction mode, roughly.
const MODE_BITS: u32 = 3;

/// Bits for the type of a macroblock that is a single partition, is in two halves
/// or has 8x8 blocks, roughly. For P and B slices.
const SHAPE_BITS: [[u32; 4]; 2] = [[1, 3, 3, 3], [1, 6, 6, 5]];

/// The same for the ways to divide an 8x8 block in P slices.
const SMALL_SHAPE_BITS: [u32; 4] = [1, 2, 3, 3];

/// Bits that tell that a whole macroblock or an 8x8 block in a B slice is predicted
/// from a single list, or from both. For halves they are part of the shape.
const LIST_BITS: [u32; 2] = [2, 4];

/// The same for direct prediction.
const DIRECT_BITS: u32 = 1;

/// A picture that others can be predicted from.
#[derive(Clone)]
pub(super) struct Origin {
    /// As the decoder will have it.
    pub reference: Reference,
    /// Its luma once more.
    pub luma: Arc<Interpolated>,
}

/// Codes the macroblocks of a picture that is a single slice.
pub(super) struct PictureCoder<'a> {
    /// Y, Cb and Cr in whole macroblocks.
    pub source: &'a [Vec<u8>; 3],
    /// The same as the decoder will have it, before deblocking.
    pub planes: [Vec<u8>; 3],
    /// Has the macroblocks that are done. Its planes are not used.
    pub picture: Picture,
    /// What the decoder makes of the slice header.
    pub context: SliceContext,
    /// The reference lists. Slices that do not use them have empty ones.
    pub references: &'a [Vec<Origin>; 2],
    pub entropy: Entropy,
    pub slice: u32,
    /// The quantizer of each macroblock.
    pub qps: &'a [u8],
    /// Those of the current macroblock for luma and chroma.
    pub qp: [u8; 2],
    /// See [`MacroblockWriter::last_qp`].
    pub last_qp: i8,
    pub last_qp_changed: bool,
    /// See [`all_quantizers`](super::quantize::all_quantizers).
    pub quantizers: &'a [[Quantizer; 2]],
    /// Without scaling lists, these are the same for all planes.
    pub scale: &'a LevelScale,
    pub level: Level,
    /// Whether the profile has the 8x8 transform.
    pub has_8x8: bool,
    /// Whether only the size matters, and that only roughly.
    pub is_fast: bool,
    pub effort: super::effort::Effort,
    /// How many motion vectors the last macroblock of a P slice has.
    pub vectors_before: usize,
}

/// What is on hand for choosing the motion of a macroblock.
struct Place<'a> {
    address: usize,
    neighbours: &'a Neighbours,
}

/// Where to look for a partition.
struct Candidates {
    /// The pictures to try in each list.
    indices: [Vec<usize>; 2],
    /// Vectors to start from.
    starts: [Option<MotionVector>; 2],
    is_half: bool,
    /// Whether the cost includes that of telling which lists it uses.
    counts_lists: bool,
}

/// How many vectors a macroblock may have. Then there are always enough left for four
/// blocks in the next one.
const MOST_VECTORS: usize = 12;

/// Takes the motion of an 8x8 block from another macroblock.
fn copy_motion(from: &Macroblock, to: &mut Macroblock, part: Partition) {
    for list in 0..2 {
        let block = part.block_8x8();
        to.ref_idx[list][block] = from.ref_idx[list][block];
        to.ref_ids[list][block] = from.ref_ids[list][block];
        part.fill(&mut to.vectors[list], from.vectors[list][part.block()]);
    }
}

/// The quantizers of a macroblock.
#[derive(Clone, Copy)]
struct Quantizers<'a> {
    luma: &'a Quantizer,
    chroma: &'a Quantizer,
}

impl PictureCoder<'_> {
    /// Codes all macroblocks.
    pub fn run(&mut self) {
        let count = self.picture.macroblocks.len();
        for address in 0..count {
            let qp = self.qps[address];
            self.qp = [qp, chroma_qp(qp as i8, 0, 8) as u8];
            let quantizers = self.quantizers;
            let [luma, chroma] = self.qp.map(|qp| &quantizers[usize::from(qp)]);
            self.macroblock(
                address,
                [0, 1].map(|i| Quantizers {
                    luma: &luma[i],
                    chroma: &chroma[i],
                }),
            );
            self.entropy.end_of_macroblock(address + 1 == count);
        }
    }

    fn macroblock(&mut self, address: usize, [for_inter, for_intra]: [Quantizers; 2]) {
        let neighbours = Neighbours::new(&self.picture, self.slice, address, false);
        let mut best = u32::MAX;
        let mut inter = None;
        let mut skip = None;
        if self.context.slice_type != SliceType::I {
            let expected = self.expected_motion(address, &neighbours);
            // If nothing is left of the residual where the decoder expects the
            // macroblock anyway, hardly anything can be better.
            let mut coded = self.inter(address, expected, Shape::Large(0), false, for_inter);
            if coded.macroblock.coded_block_pattern == 0 {
                coded.macroblock.kind = Kind::Skipped;
                return self.write(address, &neighbours, coded);
            }
            let (ref_idx, vectors) = (coded.macroblock.ref_idx, coded.macroblock.vectors);
            skip = Some((ref_idx, vectors));
            let place = Place {
                address,
                neighbours: &neighbours,
            };
            let (mb, shape, cost) = self.choose_motion(&place);
            best = cost;
            inter = Some((mb, shape));
        }

        let usable = Usable::new(&neighbours, |_| true);
        if let Some(mut coded) = self.choose_intra(address, &neighbours, &usable, for_intra, best) {
            coded.macroblock.intra_chroma_mode = self.predict_chroma(address, &usable);
            self.chroma_residual(address, &mut coded, for_intra.chroma);
            return self.write(address, &neighbours, coded);
        }
        let Some((mb, shape)) = inter else {
            unreachable!("there is always an intra mode");
        };
        let mut coded = self.inter(address, mb, shape, true, for_inter);
        let mb = &mut coded.macroblock;
        if mb.coded_block_pattern == 0
            && (shape == Shape::Large(0) || self.context.is_b())
            && Some((mb.ref_idx, mb.vectors)) == skip
        {
            mb.kind = Kind::Skipped;
        }
        if self.context.is_b() && matches!(mb.kind, Kind::Skipped | Kind::Direct) {
            mb.direct_blocks = 0b1111;
        }
        self.write(address, &neighbours, coded);
    }

    fn is_b(&self) -> bool {
        self.context.is_b()
    }

    /// Sets what a partition is predicted from in one list.
    fn set_motion(
        &self,
        mb: &mut Macroblock,
        list: usize,
        part: Partition,
        motion: Option<(usize, MotionVector)>,
    ) {
        let (index, id, vector) = match motion {
            Some((index, vector)) => {
                let id = self.references[list][index].reference.id;
                (index as i8, id, vector)
            }
            None => (-1, 0, MotionVector::default()),
        };
        part.fill_8x8(&mut mb.ref_idx[list], index);
        part.fill_8x8(&mut mb.ref_ids[list], id);
        part.fill(&mut mb.vectors[list], vector);
    }

    /// A macroblock with the motion that it has if it is skipped.
    fn expected_motion(&self, address: usize, neighbours: &Neighbours) -> Macroblock {
        let mut mb = self.new_macroblock(Kind::Inter);
        if !self.is_b() {
            let around = Surroundings::new(&self.picture, neighbours, &mb, 0, 0, WHOLE);
            self.set_motion(&mut mb, 0, WHOLE, Some((0, around.skip_vector())));
            return mb;
        }
        let picture = &self.references[1][0].reference.view.picture;
        let colocated = picture.macroblock(address);
        predict_direct(&self.picture, neighbours, &mut mb, colocated);
        for list in 0..2 {
            for block in 0..4 {
                if let Ok(index) = usize::try_from(mb.ref_idx[list][block]) {
                    mb.ref_ids[list][block] = self.references[list][index].reference.id;
                }
            }
        }
        mb.kind = Kind::Direct;
        mb.direct_blocks = 0b1111;
        mb
    }

    /// Finds the best way to predict a macroblock from other pictures. Returns it
    /// with the cost of luma.
    fn choose_motion(&self, place: &Place) -> (Macroblock, Shape, u32) {
        let Place {
            address,
            neighbours,
        } = *place;
        let empty = self.new_macroblock(Kind::Inter);
        let lambda = self.lambda();
        let shape_bits = SHAPE_BITS[usize::from(self.is_b())];
        // Where the macroblock at the same place of the nearest picture came from.
        let nearest = &self.references[0][0].reference.view.picture;
        let before = match nearest.macroblock(address).motion(0, 0) {
            (0.., vector) => Some(vector),
            _ => None,
        };
        let whole = Candidates {
            indices: [0, 1]
                .map(|list| (0..self.references[list].len().min(self.effort.references)).collect()),
            starts: [before, None],
            is_half: false,
            counts_lists: true,
        };
        let mut mb = empty.clone();
        let (cost, found) = self.search(place, &mut mb, WHOLE, 0, &whole);
        let mut best = (mb, Shape::Large(0), cost + lambda.cost(shape_bits[0]));

        // Parts mostly come from the same picture as the whole, or from the nearest.
        let indices = found.map(|found| match found {
            Some((0, _)) => vec![0],
            Some((index, _)) => vec![index, 0],
            None => Vec::new(),
        });
        let starts = found.map(|found| found.map(|(_, vector)| vector));

        let direct = self
            .is_b()
            .then(|| self.expected_motion(address, neighbours));
        let direct_costs = direct.as_ref().map(|direct| {
            let costs = [0, 1, 2, 3].map(|i| {
                let part = Partition::of_8x8(i);
                self.motion_cost(address, direct, part)
            });
            let bits = lambda.cost(DIRECT_BITS);
            let whole = costs.iter().sum::<u32>() + bits;
            (costs.map(|cost| cost + bits), whole)
        });

        let shapes: &[usize] = if self.is_fast {
            &[]
        } else {
            self.effort.shapes
        };
        for &shape in shapes {
            let (parts, shape_of) = match shape {
                3 => (
                    [0, 1, 2, 3].map(Partition::of_8x8).to_vec(),
                    Shape::Small([0; 4]),
                ),
                _ => (LARGE_PARTITIONS[shape].to_vec(), Shape::Large(shape)),
            };
            let candidates = Candidates {
                indices: indices.clone(),
                starts,
                is_half: shape_of.is_half(),
                counts_lists: shape == 3,
            };
            let mut mb = empty.clone();
            let mut bits = shape_bits[shape];
            if shape == 3 && !self.is_b() {
                bits += 4 * SMALL_SHAPE_BITS[0];
            }
            let mut cost = lambda.cost(bits);
            let mut done = 0;
            for (i, part) in parts.into_iter().enumerate() {
                let (mut part_cost, _) = self.search(place, &mut mb, part, done, &candidates);
                if let (3, Some(direct), Some((costs, _))) = (shape, &direct, direct_costs) {
                    if costs[i] <= part_cost {
                        part_cost = costs[i];
                        mb.direct_blocks |= 1 << i;
                        copy_motion(direct, &mut mb, part);
                    }
                }
                cost += part_cost;
                mark_done(&mut done, part);
                if cost >= best.2 {
                    break;
                }
            }
            if cost < best.2 {
                best = (mb, shape_of, cost);
            }
        }
        if let (Some(direct), Some((_, cost))) = (direct, direct_costs) {
            if cost <= best.2 {
                best = (direct, Shape::Large(0), cost);
            }
        }
        if matches!(best.1, Shape::Small(_)) && !self.is_b() && self.effort.divides {
            best = self.divide_further(place, best.0);
        }
        best
    }

    /// Divides the 8x8 blocks of a macroblock in a P slice where that helps.
    fn divide_further(&self, place: &Place, mut mb: Macroblock) -> (Macroblock, Shape, u32) {
        let lambda = self.lambda();
        let mut total = lambda.cost(SHAPE_BITS[0][3]);
        let mut shapes = [0; 4];
        let mut done = 0;
        // One has to be left for each block after this one.
        let allowed = self.level.vectors_in_two() - self.vectors_before;
        let mut allowed = allowed.min(MOST_VECTORS) - 3;
        for (i, chosen) in shapes.iter_mut().enumerate() {
            let block = Partition::of_8x8(i);
            let (index, vector) = mb.motion(0, block.block());
            let candidates = Candidates {
                indices: [vec![index as usize], Vec::new()],
                starts: [Some(vector), None],
                is_half: false,
                counts_lists: false,
            };
            let mut best = None;
            let mut best_cost = u32::MAX;
            for (shape, parts) in SMALL_PARTITIONS.iter().enumerate() {
                if parts.len() > allowed {
                    continue;
                }
                let mut candidate = mb.clone();
                let mut done = done;
                let mut cost = lambda.cost(SMALL_SHAPE_BITS[shape]);
                for part in *parts {
                    let part = part.within(block);
                    cost += self
                        .search(place, &mut candidate, part, done, &candidates)
                        .0;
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
            allowed = allowed + 1 - SMALL_PARTITIONS[*chosen].len();
            total += best_cost;
            mark_done(&mut done, block);
        }
        (mb, Shape::Small(shapes), total)
    }

    /// Finds the motion of a partition and adds it to the macroblock. Returns its
    /// cost, and the best that there is in each list.
    fn search(
        &self,
        place: &Place,
        mb: &mut Macroblock,
        part: Partition,
        done: u16,
        candidates: &Candidates,
    ) -> (u32, [Option<(usize, MotionVector)>; 2]) {
        let area = self.area(place.address, part);
        let at = area.y * self.picture.stride(0) + area.x;
        let lambda = self.lambda();
        let index_bits = |list: usize, index: usize| match self.references[list].len() {
            1 => 0,
            _ => 2 * (index + 1).ilog2() + 1,
        };
        let around = [0, 1]
            .map(|list| Surroundings::new(&self.picture, place.neighbours, mb, list, done, part));
        let search = |list: usize, index: usize| Search {
            source: self.source_at(0, at),
            reference: &self.references[list][index].luma,
            area,
            lambda,
            vertical_range: self.level.vertical_range,
            predicted: around[list].prediction(part, index as i8, candidates.is_half),
            list,
            weights: None,
            other: None,
        };
        let mut found = [None; 2];
        let mut costs = [u32::MAX; 2];
        for list in 0..2 {
            for &index in &candidates.indices[list] {
                let mut search = search(list, index);
                if !self.is_b() {
                    search.weights = self.luma_weights([index as i8, -1]);
                }
                let starts = around[list].vectors().chain(candidates.starts[list]);
                let (vector, cost) = search.run(starts, self.effort.distances);
                let cost = cost + lambda.cost(index_bits(list, index));
                if cost < costs[list] {
                    (found[list], costs[list]) = (Some((index, vector)), cost);
                }
            }
        }
        let mut best = found;
        let mut best_cost = costs[0].min(costs[1]);
        best[usize::from(costs[0] <= costs[1])] = None;
        if !self.is_b() {
            self.set_motion(mb, 0, part, best[0]);
            return (best_cost, found);
        }

        let [single_bits, both_bits] = match candidates.counts_lists {
            true => LIST_BITS,
            false => [0; 2],
        };
        best_cost += lambda.cost(single_bits);
        if let [Some(first), Some(second)] = found {
            let mut both = [first, second];
            let weights = self.luma_weights([first.0 as i8, second.0 as i8]);
            let mut cost = u32::MAX;
            // One list after the other gets better while the other one stays.
            for round in 0..self.effort.both_rounds {
                let list = (round + 1) % 2;
                let mut other = [0; 256];
                let (index, vector) = both[1 - list];
                let luma = &self.references[1 - list][index].luma;
                luma.copy(area, vector, &mut other);
                let (index, vector) = both[list];
                let mut search = search(list, index);
                search.weights = weights.clone();
                search.other = Some(&other);
                let (vector, new) = search.refine(vector, &[1]);
                // The other vector has to be paid for as well.
                let predicted =
                    around[1 - list].prediction(part, both[1 - list].0 as i8, candidates.is_half);
                let new = new + vector_cost(lambda, both[1 - list].1, predicted);
                if new >= cost {
                    break;
                }
                both[list].1 = vector;
                cost = new;
            }
            let bits = index_bits(0, first.0) + index_bits(1, second.0) + both_bits;
            let cost = cost + lambda.cost(bits);
            if cost < best_cost {
                (best, best_cost) = (both.map(Some), cost);
            }
        }
        for (list, motion) in best.into_iter().enumerate() {
            self.set_motion(mb, list, part, motion);
        }
        (best_cost, found)
    }

    /// The weights for a prediction, unless they make no difference to luma.
    fn luma_weights(&self, indices: [i8; 2]) -> Option<Weights> {
        self.context.weights(indices).filter(|weights| {
            let none = (1 << weights.log2_denominators[0], 0);
            let is_single = indices[1] < 0;
            !(is_single && weights.factors[0][0] == none)
        })
    }

    /// How far the prediction of an 8x8 block is off with the motion in `mb`.
    fn motion_cost(&self, address: usize, mb: &Macroblock, part: Partition) -> u32 {
        let area = self.area(address, part);
        let size = (area.width, area.height);
        let motions = [0, 1].map(|list| mb.motion(list, part.block()));
        let weights = self.luma_weights(motions.map(|(index, _)| index));
        let mut buffer = [0; 256];
        let prediction = self.predict_luma(area, motions, weights.as_ref(), &mut buffer);
        let at = area.y * self.picture.stride(0) + area.x;
        satd(self.source_at(0, at), prediction, size)
    }

    /// Predicts luma of a partition.
    fn predict_luma<'a>(
        &'a self,
        area: Area,
        motions: [(i8, MotionVector); 2],
        weights: Option<&Weights>,
        buffer: &'a mut [u8; 256],
    ) -> Block<'a> {
        let size = (area.width, area.height);
        let luma_of = |list: usize| {
            let index = usize::try_from(motions[list].0).ok()?;
            Some(&*self.references[list][index].luma)
        };
        match [luma_of(0), luma_of(1)] {
            [Some(first), Some(second)] => {
                let mut buffers = [[0; 256]; 2];
                let [a, b] = &mut buffers;
                let blocks = [
                    first.block(area, motions[0].1, a),
                    second.block(area, motions[1].1, b),
                ];
                let sources = blocks.map(|block| (block.samples, block.stride));
                inter::combine_luma(sources, size, weights, buffer);
            }
            [first, second] => {
                let list = usize::from(first.is_none());
                let Some(luma) = first.or(second) else {
                    unreachable!("each partition is predicted from a picture");
                };
                let vector = motions[list].1;
                let Some(weights) = weights else {
                    return luma.block(area, vector, buffer);
                };
                luma.copy(area, vector, buffer);
                inter::weight_luma(buffer, size, weights, list);
            }
        }
        Block {
            samples: buffer,
            stride: 16,
        }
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
        let has_skip = self.context.slice_type != SliceType::I;
        let is_skipped = coded.macroblock.kind == Kind::Skipped;
        let vectors = match coded.macroblock.kind {
            Kind::Inter if !self.is_b() => coded.shape.partitions().count(),
            _ => usize::from(is_skipped),
        };
        debug_assert!(self.vectors_before + vectors <= self.level.vectors_in_two());
        self.vectors_before = vectors;
        let before = self.entropy.checkpoint();
        let bits_before = self.entropy.bit_count();
        let mut writer = MacroblockWriter {
            entropy: &mut self.entropy,
            picture: &self.picture,
            neighbours,
            slice_type: self.context.slice_type,
            has_8x8: self.has_8x8,
            references: [0, 1].map(|list| self.references[list].len()),
            last_qp: self.last_qp,
            last_qp_changed: self.last_qp_changed,
        };
        let (mb, last_qp) = (&mut coded.macroblock, self.last_qp);
        if !has_levels(mb) {
            mb.qp = last_qp;
        }
        if has_skip {
            writer.skip_flag(is_skipped);
        }
        if !is_skipped {
            writer.macroblock(&mut coded);
            let bits = writer.entropy.bit_count() - bits_before;
            if bits > MAX_BITS || writer.entropy.is_impossible() {
                writer.entropy.go_back(before);
                if has_skip {
                    writer.skip_flag(false);
                }
                writer.pcm();
                coded.macroblock = self.pcm(address);
            }
        }
        let mb = coded.macroblock;
        // To the deblocking filter, I_PCM has a quantizer of 0.
        if mb.kind != Kind::Pcm {
            self.last_qp = mb.qp;
        }
        self.last_qp_changed = self.last_qp != last_qp;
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
            self.entropy.pcm_samples(rows);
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
        quantizers: Quantizers,
    ) -> Coded {
        let stride = self.picture.stride(0);
        let lines = Lines { start: 0, stride };
        // This is for the deblocking filter as well.
        mb.is_uniform = (0..2).all(|list| {
            mb.ref_idx[list] == [mb.ref_idx[list][0]; 4]
                && mb.vectors[list] == [mb.vectors[list][0]; 16]
        });
        let parts = match shape {
            _ if mb.is_uniform => Shape::Large(0),
            // Direct prediction is not the same everywhere.
            Shape::Large(0) => Shape::Small([0; 4]),
            _ => shape,
        };
        for part in parts.partitions() {
            let motions = [0, 1].map(|list| mb.motion(list, part.block()));
            let weights = self.context.weights(motions.map(|(index, _)| index));
            let weights = weights.as_ref();
            let area = self.area(address, part);
            let mut buffer = [0; 256];
            let mut luma = std::mem::take(&mut self.planes[0]);
            let block = self.predict_luma(area, motions, weights, &mut buffer);
            let rows = luma[area.y * stride + area.x..].chunks_mut(stride);
            for (row, samples) in rows
                .zip(block.samples.chunks(block.stride))
                .take(area.height)
            {
                row[..area.width].copy_from_slice(&samples[..area.width]);
            }
            self.planes[0] = luma;
            let sources = [0, 1].map(|list| {
                let (index, vector) = motions[list];
                let index = usize::try_from(index).ok()?;
                let reference = &self.references[list][index].reference;
                Some((&reference.view, vector, 0))
            });
            let format = self.picture.format;
            for (plane, samples) in self.planes.iter_mut().enumerate().skip(1) {
                inter::predict_samples(samples, plane, format, lines, area, sources, weights);
            }
        }

        let at = self.block_at(address, 0, 0);
        if allows_8x8 && self.has_8x8 && shape.allows_8x8() {
            mb.transform_8x8 = self.difference(0, at, 16, true) < self.difference(0, at, 16, false);
        }
        let mut coded = Coded {
            macroblock: mb,
            levels: Levels::new(),
            mode_16x16: 0,
            shape,
        };
        for i in 0..4 {
            self.luma_8x8(address, i, &mut coded, quantizers.luma);
        }
        // The decoder does not hear of the transform without any levels.
        let mb = &mut coded.macroblock;
        mb.transform_8x8 &= mb.coded_block_pattern != 0;
        self.chroma_residual(address, &mut coded, quantizers.chroma);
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
        quantizers: Quantizers,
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
        let kinds = [Kind::Intra8x8, Kind::Intra4x4];
        for &kind in &kinds[usize::from(!self.has_8x8)..] {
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
        quantizers: Quantizers,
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
                self.luma_8x8(address, i / 4, &mut coded, quantizers.luma);
            } else {
                mb.intra_modes[block] = best.0;
                let levels = &mut coded.levels.luma[i * 16..][..16];
                let count = self.luma_block(address, block, levels, quantizers.luma);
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
        quantizers: Quantizers,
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
