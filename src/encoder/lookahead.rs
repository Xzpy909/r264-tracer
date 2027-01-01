//! Looks at images before they are encoded, in half their size: where a new scene
//! starts, where B-frames help, and which parts later frames are predicted from.
//!
//! The last part follows the published idea of a "macroblock tree": what a block costs
//! too much or too little in quality passes on to all blocks that are predicted from
//! it, so it is worth more bits the more there are.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use super::cost::{Block, Lambda, satd};
use super::search::Search;
use super::weights::{Brightness, fade};
use crate::inter::{self, Area, MotionVector};
use crate::intra::{self, Available, Target};
use crate::recovery::Damage;
use crate::sample::{Format, Planes};
use crate::shared::{Outcome, Publisher, SharedPicture, View};

/// The quantizer that costs are for. Only the relations between them matter.
const QUANTIZER: u8 = 12;

/// Bits that tell how a block is predicted: intra, from one picture, or from two.
const MODE_BITS: [u32; 3] = [4, 0, 3];

/// The limit for the vertical part of vectors, in samples.
const VERTICAL_RANGE: i16 = 128;

/// How much finer the quantizer gets each time a block matters twice as much.
const REUSE_STRENGTH: f32 = 0.7;

/// How much coarser it gets each time a block has twice the variance, because noise
/// and texture hide errors. This and the strength above were found by comparing sizes at
/// the same SSIMULACRA2 and Butteraugli scores.
const MASKING_STRENGTH: f32 = 0.8;

/// The variance with which it stays the same (base 2 logarithm).
const MEDIUM_VARIANCE: f32 = 6.0;

/// The part of a picture in the structure of the stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Role {
    Key,
    P,
    /// A B-frame that others are predicted from.
    BReference,
    B,
}

/// A picture in decoding order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Step {
    /// The place of the image among those that are there.
    pub index: usize,
    pub role: Role,
    /// Those of the nearest pictures it can be predicted from, before and after it.
    /// Both are the same for P-frames, and its own for key frames.
    sides: [usize; 2],
}

/// What the cost of a picture counts for choosing the places of P-frames. B-frames get a
/// coarser quantizer, and with fewer P-frames more bits are left for each. Without this
/// there are too few of them.
fn favour(role: Role) -> f64 {
    match role {
        Role::Key | Role::P => 1.0,
        Role::BReference => 0.3,
        Role::B => 0.2,
    }
}

/// The pictures after the one at `before`, up to a P-frame at `end`.
pub(super) fn steps(before: usize, end: usize, levels: u32) -> Vec<Step> {
    let mut steps = vec![Step {
        index: end,
        role: Role::P,
        sides: [before; 2],
    }];
    add_b_frames(&mut steps, [before, end], levels);
    steps
}

/// Adds the B-frames between two reference pictures. The one in the middle can be a
/// reference for the others, and so on for each half while there are `levels` left.
fn add_b_frames(steps: &mut Vec<Step>, sides: [usize; 2], levels: u32) {
    let [before, after] = sides;
    if levels == 0 || after - before < 4 {
        let others = (before + 1..after).map(|index| Step {
            index,
            role: Role::B,
            sides,
        });
        return steps.extend(others);
    }
    let middle = before + (after - before).div_ceil(2);
    steps.push(Step {
        index: middle,
        role: Role::BReference,
        sides,
    });
    add_b_frames(steps, [before, middle], levels - 1);
    add_b_frames(steps, [middle, after], levels - 1);
}

/// How a block is best predicted.
#[derive(Debug, Clone, Copy)]
struct Choice {
    cost: u32,
    /// Bit 0 for the picture before, bit 1 for the one after. None for intra.
    sides: u8,
}

/// The cost of each block, and the sum.
struct Costs {
    blocks: Vec<Choice>,
    sum: u64,
}

/// A vector for each block, in quarters of a sample of the small image, and its cost.
type Motions = Vec<(MotionVector, u32)>;

/// What is known about an image.
struct Preview {
    small: View,
    brightness: Brightness,
    /// The cost of each block with intra prediction.
    intra: Vec<u32>,
    intra_sum: u64,
    /// How much coarser the quantizer should be because of what hides errors.
    masking: Vec<f32>,
    /// By how far away the other image is.
    motions: HashMap<isize, Arc<Motions>>,
    costs: HashMap<[isize; 2], Arc<Costs>>,
}

/// What to do with the images that are there.
pub(super) struct Plan {
    /// All of them in decoding order, without the first unless it is a key frame.
    pub steps: Vec<Step>,
    /// For each image how much coarser the quantizer of each macroblock should be.
    pub offsets: Vec<Vec<f32>>,
    /// For each step how much its prediction is off. See [`super::rate::Expected`].
    pub differences: Vec<f64>,
}

/// The images that wait to be encoded, after the last one that is not a B-frame.
pub(super) struct Lookahead {
    previews: VecDeque<Preview>,
    /// In macroblocks. Each is a block of 8x8 samples in the small image.
    width: usize,
    height: usize,
    format: Format,
    b_frames: usize,
    levels: u32,
    /// Whether to look further ahead than for the next picture.
    is_far: bool,
}

impl Lookahead {
    pub fn new(
        (width, height): (usize, usize),
        format: Format,
        b_frames: usize,
        levels: u32,
        is_far: bool,
    ) -> Lookahead {
        Lookahead {
            previews: VecDeque::new(),
            width,
            height,
            format,
            b_frames,
            levels,
            is_far,
        }
    }

    /// Adds the next image, which is given in whole macroblocks.
    pub fn push(&mut self, planes: &[Vec<u8>; 3], brightness: Brightness, masks: bool) {
        let small = self.shrink(&planes[0]);
        let intra = self.intra_costs(&small);
        self.previews.push_back(Preview {
            small,
            brightness,
            intra_sum: intra.iter().map(|&cost| u64::from(cost)).sum(),
            intra,
            masking: match masks {
                true => self.masking(planes),
                false => vec![0.0; self.width * self.height],
            },
            motions: HashMap::new(),
            costs: HashMap::new(),
        });
    }

    /// Forgets the first images.
    pub fn drop_first(&mut self, count: usize) {
        self.previews.drain(..count);
    }

    /// Averages each four samples of an image.
    fn shrink(&self, luma: &[u8]) -> View {
        let stride = self.width * 16;
        let mut small = Vec::with_capacity(luma.len() / 4);
        for rows in luma.chunks_exact(2 * stride) {
            let (above, below) = rows.split_at(stride);
            let pairs = above.chunks_exact(2).zip(below.chunks_exact(2));
            small.extend(pairs.map(|(above, below)| {
                let sum = [above[0], above[1], below[0], below[1]].map(u16::from);
                ((sum.iter().sum::<u16>() + 2) >> 2) as u8
            }));
        }
        let size = (self.width * 8, self.height * 8);
        let picture = Arc::new(SharedPicture::new(size, self.format, false, false));
        let mut publisher = Publisher::new(picture.clone(), Damage::NONE);
        let planes = Planes::Eight([small, Vec::new(), Vec::new()]);
        publisher.publish_rest(planes, Vec::new());
        publisher.finish(Outcome {
            missing_macroblocks: 0,
            damage: Damage::NONE,
        });
        View::whole(picture)
    }

    fn blocks(&self) -> impl Iterator<Item = (usize, usize)> + use<> {
        let (width, height) = (self.width, self.height);
        (0..height).flat_map(move |y| (0..width).map(move |x| (x, y)))
    }

    fn block_of<'a>(&self, small: &'a View, (x, y): (usize, usize)) -> Block<'a> {
        Block {
            samples: &small.samples(0, y * 8)[x * 8..],
            stride: self.width * 8,
        }
    }

    /// Tries a few modes with the samples of the image itself around each block.
    fn intra_costs(&self, small: &View) -> Vec<u32> {
        let stride = self.width * 8;
        let samples: &[u8] = small.samples(0, 0);
        let bits = Lambda::new(QUANTIZER).cost(MODE_BITS[0]);
        let costs = self.blocks().map(|(x, y)| {
            let available = Available {
                left: x > 0,
                top: y > 0,
                top_left: x > 0 && y > 0,
            };
            // The block with a row above it and a column on its left.
            let mut buffer = [0; 9 * 16];
            let (first_row, first_column) = (usize::from(y == 0), usize::from(x == 0));
            for (row, out) in buffer.chunks_exact_mut(16).enumerate().skip(first_row) {
                let at = (y * 8 + row - 1) * stride + x * 8 + first_column;
                out[first_column..9].copy_from_slice(&samples[at - 1..][..9 - first_column]);
            }
            let source = self.block_of(small, (x, y));
            let best = (0..4).filter_map(|mode| {
                let mut target = Target {
                    plane: &mut buffer,
                    at: 17,
                    stride: 16,
                    depth: 8,
                };
                intra::predict_chroma(&mut target, 8, mode, available, [x > 0; 2]).ok()?;
                let prediction = Block {
                    samples: &buffer[17..],
                    stride: 16,
                };
                Some(satd(source, prediction, (8, 8)))
            });
            best.min().unwrap_or(0) + bits
        });
        costs.collect()
    }

    /// Errors are harder to see where there is much variance, and easier where
    /// everything is smooth.
    fn masking(&self, planes: &[Vec<u8>; 3]) -> Vec<f32> {
        let offsets = self.blocks().map(|(x, y)| {
            let variance: f32 = (planes.iter().enumerate())
                .map(|(plane, samples)| {
                    let size = if plane == 0 { 16 } else { 8 };
                    let stride = self.width * size;
                    let rows = samples[(y * stride + x) * size..].chunks(stride);
                    let (mut sum, mut squares) = (0, 0);
                    for &sample in rows.take(size).flat_map(|row| &row[..size]) {
                        sum += u32::from(sample);
                        squares += u32::from(sample).pow(2);
                    }
                    let count = (size * size) as u32;
                    (squares - (u64::from(sum).pow(2) / u64::from(count)) as u32) as f32 / 256.0
                })
                .sum();
            MASKING_STRENGTH * ((variance + 1.0).log2() - MEDIUM_VARIANCE)
        });
        offsets.collect()
    }

    /// How each block of an image moved from another one.
    fn motions(&mut self, index: usize, other: usize) -> Arc<Motions> {
        let distance = other as isize - index as isize;
        if let Some(motions) = self.previews[index].motions.get(&distance) {
            return motions.clone();
        }
        let (preview, from) = (&self.previews[index], &self.previews[other]);
        let weights = fade(
            (&preview.small, &preview.brightness),
            (&from.small, &from.brightness),
        );
        // Most things go on in the same direction.
        let nearer = preview.motions.get(&(distance - distance.signum()));
        let steps = distance.abs() as i32;
        let longer = |value: i16| (i32::from(value) * steps / (steps - 1).max(1)) as i16;
        let mut motions: Motions = Vec::with_capacity(self.width * self.height);
        for (x, y) in self.blocks() {
            let at = |x: usize, y: usize| motions[y * self.width + x].0;
            let left = (x > 0).then(|| at(x - 1, y));
            let above = (y > 0).then(|| at(x, y - 1));
            let right = (y > 0 && x + 1 < self.width).then(|| at(x + 1, y - 1));
            let around = [left, above, right].map(Option::unwrap_or_default);
            let median = |[a, b, c]: [i16; 3]| a.min(b).max(a.max(b).min(c));
            let search = Search {
                source: self.block_of(&preview.small, (x, y)),
                reference: &from.small,
                area: self.area((x, y)),
                lambda: Lambda::new(QUANTIZER),
                vertical_range: VERTICAL_RANGE,
                predicted: MotionVector {
                    x: median(around.map(|vector| vector.x)),
                    y: median(around.map(|vector| vector.y)),
                },
                list: 0,
                weights: weights.clone(),
                other: None,
            };
            let nearer = nearer.map(|motions| {
                let (vector, _) = motions[y * self.width + x];
                MotionVector {
                    x: longer(vector.x),
                    y: longer(vector.y),
                }
            });
            motions.push(search.run(around.into_iter().chain(nearer), &[2]));
        }
        let motions = Arc::new(motions);
        let cache = &mut self.previews[index].motions;
        cache.insert(distance, motions.clone());
        motions
    }

    fn area(&self, (x, y): (usize, usize)) -> Area {
        Area {
            x: x * 8,
            y: y * 8,
            width: 8,
            height: 8,
        }
    }

    /// The costs of a picture. See [`Step::sides`].
    fn costs(&mut self, index: usize, sides: [usize; 2]) -> Arc<Costs> {
        let distances = sides.map(|side| side as isize - index as isize);
        if let Some(costs) = self.previews[index].costs.get(&distances) {
            return costs.clone();
        }
        let is_key = sides == [index; 2];
        let is_single = sides[0] == sides[1];
        let first = (!is_key).then(|| self.motions(index, sides[0]));
        let second = (!is_single).then(|| self.motions(index, sides[1]));
        let preview = &self.previews[index];
        let bits = MODE_BITS.map(|bits| Lambda::new(QUANTIZER).cost(bits));
        let blocks = self.blocks().enumerate().map(|(i, place)| {
            let mut best = Choice {
                cost: preview.intra[i],
                sides: 0,
            };
            let mut consider = |cost: u32, sides: u8| {
                if cost < best.cost {
                    best = Choice { cost, sides };
                }
            };
            let motions = [&first, &second].map(|motions| motions.as_ref().map(|m| m[i]));
            for (list, motion) in motions.into_iter().enumerate() {
                if let Some((_, cost)) = motion {
                    consider(cost + bits[1], 1 << list);
                }
            }
            if let [Some((a, _)), Some((b, _))] = motions {
                let area = self.area(place);
                let mut predictions = [[0; 256]; 2];
                for ((prediction, vector), side) in predictions.iter_mut().zip([a, b]).zip(sides) {
                    let small = &self.previews[side].small;
                    inter::predict_luma(small, area, vector, None, 0, prediction);
                }
                let [mut first, second] = predictions;
                inter::combine_luma(&mut first, &second, (8, 8), None);
                let prediction = Block {
                    samples: &first,
                    stride: 16,
                };
                let source = self.block_of(&preview.small, place);
                consider(satd(source, prediction, (8, 8)) + bits[2], 3);
            }
            best
        });
        let blocks: Vec<Choice> = blocks.collect();
        let sum = blocks.iter().map(|choice| u64::from(choice.cost)).sum();
        let costs = Arc::new(Costs { blocks, sum });
        let cache = &mut self.previews[index].costs;
        cache.insert(distances, costs.clone());
        costs
    }

    /// How much of the cost of intra prediction is left with prediction from the
    /// image before.
    fn novelty(&mut self, index: usize) -> f64 {
        let cost = self.costs(index, [index - 1; 2]).sum;
        cost as f64 / self.previews[index].intra_sum.max(1) as f64
    }

    /// Whether an image other than the first starts a new scene. `age` is how long
    /// ago the last key frame was, from 0 to 1 for the longest time there can be.
    pub fn is_new_scene(&mut self, index: usize, age: f64) -> bool {
        // Whether there is more of it only shows with the next image.
        if !self.is_far || index + 1 == self.previews.len() {
            return false;
        }
        // With usual motion it is below 0.4, and with a new scene close to 1.
        let novelty = self.novelty(index);
        if novelty < 0.8 - 0.25 * age {
            return false;
        }
        // If the next one does not belong to it, this may be only a flash or very fast
        // motion.
        self.novelty(index + 1) < 0.8 * novelty
    }

    /// Plans the images up to `end`, where the next key frame is or where there are no
    /// more. The first one is a key frame that is next or the last one that was
    /// encoded.
    pub fn plan(&mut self, end: usize, starts_with_key: bool) -> Plan {
        let mut steps_of_all = Vec::new();
        if starts_with_key {
            steps_of_all.push(Step {
                index: 0,
                role: Role::Key,
                sides: [0; 2],
            });
        }
        let ends = self.ends(end);
        let mut before = 0;
        for end in ends {
            steps_of_all.extend(steps(before, end, self.levels));
            before = end;
        }
        if !self.is_far {
            // The rest has to wait until it can be seen.
            let is_next = |step: &Step| starts_with_key || step.role == Role::P;
            let more = steps_of_all.iter().skip(1).position(is_next);
            steps_of_all.truncate(more.map_or(usize::MAX, |more| more + 1));
        }

        let offsets = self.offsets(&steps_of_all);
        let differences = steps_of_all.iter().map(|step| {
            let costs = self.costs(step.index, step.sides);
            let blocks = costs.blocks.iter().zip(&offsets[step.index]);
            let parts = blocks.map(|(choice, offset)| choice.cost as f32 * (-offset / 6.0).exp2());
            parts.map(f64::from).sum()
        });
        Plan {
            differences: differences.collect(),
            steps: steps_of_all,
            offsets,
        }
    }

    /// Finds the best places for P-frames after the first image.
    fn ends(&mut self, end: usize) -> Vec<usize> {
        let longest = self.b_frames + 1;
        if !self.is_far || longest == 1 {
            let mut ends: Vec<usize> = (0..end).step_by(longest).skip(1).collect();
            if end > 1 && ends.last() != Some(&(end - 1)) {
                ends.push(end - 1);
            }
            return ends;
        }
        // For each image the lowest cost of all up to there if it is a P-frame, and
        // the P-frame before it.
        let mut best = vec![(0.0, 0)];
        for last in 1..end {
            let mut lowest = (f64::MAX, 0);
            let first = last.saturating_sub(longest);
            for (before, &(cost_before, _)) in best.iter().enumerate().skip(first) {
                let mut cost = cost_before;
                for step in steps(before, last, self.levels) {
                    let sum = self.costs(step.index, step.sides).sum as f64;
                    cost += sum * favour(step.role);
                }
                if cost <= lowest.0 {
                    lowest = (cost, before);
                }
            }
            best.push(lowest);
        }
        let mut ends = Vec::new();
        let mut last = end - 1;
        while last > 0 {
            ends.push(last);
            last = best[last].1;
        }
        ends.reverse();
        ends
    }

    /// How much coarser the quantizer should be for each macroblock of each image.
    fn offsets(&mut self, steps: &[Step]) -> Vec<Vec<f32>> {
        let mut offsets: Vec<Vec<f32>> = (self.previews.iter())
            .map(|preview| preview.masking.clone())
            .collect();
        if !self.is_far {
            return offsets;
        }
        let count = self.width * self.height;
        // What later pictures take from each block, in the unit of costs.
        let mut reused = vec![vec![0.0f32; count]; self.previews.len()];
        for step in steps.iter().rev() {
            let costs = self.costs(step.index, step.sides);
            let uses = [0, 1].map(|side| {
                let is_used = step.sides[side] != step.index && (side == 0 || step.role != Role::P);
                is_used.then(|| self.motions(step.index, step.sides[side]))
            });
            let preview = &self.previews[step.index];
            let own = std::mem::take(&mut reused[step.index]);
            for (i, (x, y)) in self.blocks().enumerate() {
                let choice = costs.blocks[i];
                // With a finer quantizer, a block has more to pass on.
                let intra = preview.intra[i].max(1) as f32;
                let worth = intra * (-preview.masking[i] / 6.0).exp2();
                offsets[step.index][i] -= REUSE_STRENGTH * (1.0 + own[i] / worth).log2();
                let share = 1.0 - choice.cost as f32 / intra;
                if choice.sides == 0 || share <= 0.0 {
                    continue;
                }
                let amount = (own[i] + worth) * share / choice.sides.count_ones() as f32;
                for (side, motions) in uses.iter().enumerate() {
                    if let (Some(motions), 1) = (motions, choice.sides >> side & 1) {
                        let target = &mut reused[step.sides[side]];
                        self.pass_on(target, (x, y), motions[i].0, amount);
                    }
                }
            }
        }
        offsets
    }

    /// Divides an amount among the up to four blocks that a block comes from.
    fn pass_on(
        &self,
        target: &mut [f32],
        (x, y): (usize, usize),
        vector: MotionVector,
        amount: f32,
    ) {
        // In quarters of a sample, of which a block has 32.
        let place = |at: usize, vector: i16| {
            let at = at as isize * 32 + isize::from(vector);
            (at.div_euclid(32), at.rem_euclid(32) as f32 / 32.0)
        };
        let ((x, right), (y, below)) = (place(x, vector.x), place(y, vector.y));
        for (x, y, part) in [
            (x, y, (1.0 - right) * (1.0 - below)),
            (x + 1, y, right * (1.0 - below)),
            (x, y + 1, (1.0 - right) * below),
            (x + 1, y + 1, right * below),
        ] {
            let is_inside = |at: isize, size: usize| (0..size as isize).contains(&at);
            if is_inside(x, self.width) && is_inside(y, self.height) {
                target[y as usize * self.width + x as usize] += amount * part;
            }
        }
    }
}
