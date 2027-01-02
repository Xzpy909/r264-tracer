//! Motion of macroblocks in P and B slices.

use super::{Input, MOST_VECTORS, RowCoder, copy};
use crate::encoder::cost::{Block, satd, vector_cost};
use crate::encoder::search::{Method, Search};
use crate::encoder::syntax::Shape;
use crate::inter::{self, Area, MotionVector, Weights};
use crate::motion::{
    LARGE_PARTITIONS, Partition, SMALL_PARTITIONS, Surroundings, WHOLE, mark_done, predict_direct,
};
use crate::neighbours::Neighbours;
use crate::picture::{Kind, Macroblock};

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

/// What is on hand for choosing the motion of a macroblock.
pub(super) struct Place<'a> {
    pub address: usize,
    pub neighbours: &'a Neighbours,
}

/// A way to predict a macroblock from other pictures.
pub(super) struct Way {
    pub macroblock: Macroblock,
    pub shape: Shape,
    /// An estimate for luma, in the unit of [`satd`].
    pub cost: u32,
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

/// Takes the motion of an 8x8 block from another macroblock.
fn copy_motion(from: &Macroblock, to: &mut Macroblock, part: Partition) {
    for list in 0..2 {
        let block = part.block_8x8();
        to.ref_idx[list][block] = from.ref_idx[list][block];
        to.ref_ids[list][block] = from.ref_ids[list][block];
        part.fill(&mut to.vectors[list], from.vectors[list][part.block()]);
    }
}

/// Whether all of a macroblock has the same motion.
pub(super) fn is_uniform(mb: &Macroblock) -> bool {
    (0..2).all(|list| {
        mb.ref_idx[list] == [mb.ref_idx[list][0]; 4]
            && mb.vectors[list] == [mb.vectors[list][0]; 16]
    })
}

impl RowCoder<'_> {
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
                let id = self.input.references[list][index].reference.id;
                (index as i8, id, vector)
            }
            None => (-1, 0, MotionVector::default()),
        };
        part.fill_8x8(&mut mb.ref_idx[list], index);
        part.fill_8x8(&mut mb.ref_ids[list], id);
        part.fill(&mut mb.vectors[list], vector);
    }

    /// A macroblock with the motion that it has if it is skipped.
    pub(super) fn expected_motion(&self, address: usize, neighbours: &Neighbours) -> Macroblock {
        let mut mb = self.new_macroblock(Kind::Inter);
        if !self.is_b() {
            let around = Surroundings::new(&self.picture, neighbours, &mb, 0, 0, WHOLE);
            self.set_motion(&mut mb, 0, WHOLE, Some((0, around.skip_vector())));
            return mb;
        }
        let picture = &self.input.references[1][0].reference.view.picture;
        let colocated = picture.macroblock(self.whole_address(address));
        predict_direct(&self.picture, neighbours, &mut mb, colocated);
        for list in 0..2 {
            for block in 0..4 {
                if let Ok(index) = usize::try_from(mb.ref_idx[list][block]) {
                    mb.ref_ids[list][block] = self.input.references[list][index].reference.id;
                }
            }
        }
        mb.kind = Kind::Direct;
        mb.direct_blocks = 0b1111;
        mb
    }

    /// Finds good ways to predict a macroblock from other pictures. `expected` has the motion
    /// that it has if it is skipped.
    pub(super) fn choose_motion(&self, place: &Place, expected: &Macroblock) -> Vec<Way> {
        let whole_address = self.whole_address(place.address);
        let empty = self.new_macroblock(Kind::Inter);
        let lambda = self.lambda();
        let shape_bits = SHAPE_BITS[usize::from(self.is_b())];
        // Where the macroblock at the same place of the nearest picture came from.
        let nearest = &self.input.references[0][0].reference.view.picture;
        let before = match nearest.macroblock(whole_address).motion(0, 0) {
            (0.., vector) => Some(vector),
            _ => None,
        };
        let hint = |list: usize| {
            // It looked at images of half the size.
            let (vector, _) = self.input.hints[list].as_ref()?[whole_address];
            Some(MotionVector {
                x: vector.x.saturating_mul(2),
                y: vector.y.saturating_mul(2),
            })
        };
        let most = self.input.effort().references[usize::from(self.is_b())];
        let whole = Candidates {
            indices: [0, 1].map(|list| (0..self.input.references[list].len().min(most)).collect()),
            starts: [hint(0).or(before), hint(1)],
            is_half: false,
            counts_lists: true,
        };
        let mut mb = empty.clone();
        let (cost, found) = self.search(place, &mut mb, WHOLE, 0, &whole);
        let whole = Way {
            macroblock: mb,
            shape: Shape::Large(0),
            cost: cost + lambda.cost(shape_bits[0]),
        };
        let mut lowest = whole.cost;

        // Parts mostly come from the same picture as the whole, or from the nearest.
        let indices = found.map(|found| match found {
            Some((0, _)) => vec![0],
            Some((index, _)) => vec![index, 0],
            None => Vec::new(),
        });
        let starts = found.map(|found| found.map(|(_, vector)| vector));

        let direct = self.is_b().then_some(expected);
        let direct_costs = direct.map(|direct| {
            let costs = [0, 1, 2, 3].map(|i| {
                let part = Partition::of_8x8(i);
                self.motion_cost(place.address, direct, part)
            });
            let bits = lambda.cost(DIRECT_BITS);
            let whole = costs.iter().sum::<u32>() + bits;
            (costs.map(|cost| cost + bits), whole)
        });
        let mut ways = Vec::with_capacity(6);
        if let (Some(direct), Some((_, cost))) = (direct, direct_costs) {
            ways.push(Way {
                macroblock: direct.clone(),
                shape: Shape::Large(0),
                cost,
            });
        }
        ways.push(whole);

        for &shape in self.input.effort().shapes {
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
                if let (3, Some(direct), Some((costs, _))) = (shape, direct, direct_costs) {
                    if costs[i] <= part_cost {
                        part_cost = costs[i];
                        mb.direct_blocks |= 1 << i;
                        copy_motion(direct, &mut mb, part);
                    }
                }
                cost += part_cost;
                mark_done(&mut done, part);
                if cost >= self.input.effort().most(lowest) {
                    break;
                }
            }
            if cost < self.input.effort().most(lowest) {
                lowest = lowest.min(cost);
                ways.push(Way {
                    macroblock: mb,
                    shape: shape_of,
                    cost,
                });
            }
        }
        if !self.is_b() && self.input.effort().divides {
            let most = self.input.effort().most(lowest);
            let mut all = ways.iter();
            let small = all.find(|way| matches!(way.shape, Shape::Small(_)) && way.cost <= most);
            let small = small.map(|way| way.macroblock.clone());
            ways.extend(small.map(|mb| self.divide_further(place, mb)));
        }
        ways
    }

    /// Divides the 8x8 blocks of a macroblock in a P slice where that helps.
    fn divide_further(&self, place: &Place, mut mb: Macroblock) -> Way {
        let lambda = self.lambda();
        let mut total = lambda.cost(SHAPE_BITS[0][3]);
        let mut shapes = [0; 4];
        let mut done = 0;
        // One has to be left for each block after this one.
        let allowed = self.input.level().vectors_in_two() - self.vectors_before;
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
        Way {
            macroblock: mb,
            shape: Shape::Small(shapes),
            cost: total,
        }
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
        let source = self.source_at(0, self.start(place.address, 0, part));
        let lambda = self.lambda();
        let index_bits = |list: usize, index: usize| match self.input.references[list].len() {
            1 => 0,
            _ => 2 * (index + 1).ilog2() + 1,
        };
        let around = [0, 1]
            .map(|list| Surroundings::new(&self.picture, place.neighbours, mb, list, done, part));
        let search = |list: usize, index: usize| {
            let predicted = around[list].prediction(part, index as i8, candidates.is_half);
            let mut search = Search::new(
                source,
                &self.input.references[list][index].margins.luma,
                area,
                lambda,
                self.input.level().vertical_range,
                predicted,
            );
            search.list = list;
            search
        };
        let method = match self.input.effort().searches_thoroughly {
            true => Method::Thorough,
            false => Method::Quick,
        };
        let mut found = [None; 2];
        let mut costs = [u32::MAX; 2];
        for list in 0..2 {
            for &index in &candidates.indices[list] {
                let weights = match self.is_b() {
                    true => None,
                    false => self.input.weights([index as i8, -1], 0),
                };
                let mut search = search(list, index);
                search.weights = weights.as_ref();
                let starts = around[list].vectors().chain(candidates.starts[list]);
                let (vector, cost) = search.run(starts, method);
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
            let weights = self.input.weights([first.0 as i8, second.0 as i8], 0);
            let mut cost = u32::MAX;
            // One list after the other gets better while the other one stays.
            for round in 0..self.input.effort().both_rounds {
                let list = (round + 1) % 2;
                let mut other = [0; 256];
                let (index, vector) = both[1 - list];
                let origin = &self.input.references[1 - list][index];
                origin.margins.luma.copy(area, vector, &mut other);
                let (index, vector) = both[list];
                let mut search = search(list, index);
                search.weights = weights.as_ref();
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

    /// How far the prediction of an 8x8 block is off with the motion in `mb`.
    fn motion_cost(&self, address: usize, mb: &Macroblock, part: Partition) -> u32 {
        let area = self.area(address, part);
        let size = (area.width, area.height);
        let motions = [0, 1].map(|list| mb.motion(list, part.block()));
        let mut buffer = [0; 256];
        let prediction = self.input.predict(0, area, motions, &mut buffer);
        let source = self.source_at(0, self.start(address, 0, part));
        satd(source, prediction, size)
    }

    /// Predicts some planes of a macroblock with the motion in `mb`.
    pub(super) fn predict_inter(
        &mut self,
        address: usize,
        mb: &Macroblock,
        shape: Shape,
        planes: std::ops::Range<usize>,
    ) {
        let parts = match shape {
            _ if mb.is_uniform => Shape::Large(0),
            // Direct prediction is not the same everywhere.
            Shape::Large(0) => Shape::Small([0; 4]),
            _ => shape,
        };
        for part in parts.partitions() {
            let motions = [0, 1].map(|list| mb.motion(list, part.block()));
            let area = self.area(address, part);
            for plane in planes.clone() {
                let shift = usize::from(plane > 0);
                let size = (area.width >> shift, area.height >> shift);
                let mut buffer = [0; 256];
                let block = self.input.predict(plane, area, motions, &mut buffer);
                let at = self.start(address, plane, part);
                let stride = self.picture.stride(plane);
                copy(block, size, &mut self.planes[plane][at..], stride);
            }
        }
    }
}

impl Input {
    /// The weights for a prediction, unless they make no difference to a plane.
    fn weights(&self, indices: [i8; 2], plane: usize) -> Option<Weights> {
        self.context.weights(indices).filter(|weights| {
            let none = (1 << weights.log2_denominators[usize::from(plane > 0)], 0);
            let mut lists = weights.factors.iter().zip(indices);
            lists.any(|(factors, index)| index >= 0 && factors[plane] != none)
        })
    }

    /// Predicts a partition in one plane. `area` is that of luma.
    fn predict<'a>(
        &'a self,
        plane: usize,
        area: Area,
        motions: [(i8, MotionVector); 2],
        buffer: &'a mut [u8; 256],
    ) -> Block<'a> {
        let weights = self.weights(motions.map(|(index, _)| index), plane);
        let size = match plane {
            0 => (area.width, area.height),
            _ => (area.width / 2, area.height / 2),
        };
        let origin = |list: usize| {
            let index = usize::try_from(motions[list].0).ok()?;
            Some(&self.references[list][index])
        };
        match ([origin(0), origin(1)], &weights) {
            ([Some(first), Some(second)], _) => {
                let mut buffers = [[0; 256]; 2];
                let [a, b] = &mut buffers;
                let blocks = [
                    first.block(plane, area, motions[0].1, a),
                    second.block(plane, area, motions[1].1, b),
                ];
                let sources = blocks.map(|block| (block.samples, block.stride));
                inter::combine_blocks(sources, size, weights.as_ref(), plane, buffer);
            }
            ([first, second], weights) => {
                let list = usize::from(first.is_none());
                let Some(origin) = first.or(second) else {
                    unreachable!("each partition is predicted from a picture");
                };
                let vector = motions[list].1;
                let Some(weights) = weights else {
                    return origin.block(plane, area, vector, buffer);
                };
                let mut own = [0; 256];
                let block = origin.block(plane, area, vector, &mut own);
                copy(block, size, buffer, 16);
                inter::weight_block(buffer, size, weights, plane, list);
            }
        }
        Block {
            samples: buffer,
            stride: 16,
        }
    }
}
