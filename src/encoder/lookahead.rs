//! Looks at images before they are encoded, in half their size: where a new scene
//! starts, where B-frames help, and which parts later frames are predicted from.
//!
//! The last part follows the published idea of a "macroblock tree": what a block costs
//! too much or too little in quality passes on to all blocks that are predicted from
//! it, so it is worth more bits the more there are.

use std::collections::HashMap;
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use super::approximate::{exp2, log2};
use super::cost::{Block, Lambda, satd};
use super::interpolated::Interpolated;
use super::job::{Task, for_each};
use super::search::{Method, Search};
use super::weights::{Brightness, fade};
use crate::inter::{self, Area, MotionVector};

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
const MASKING_STRENGTH: f32 = 1.0;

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

impl Step {
    /// How far away those are at most.
    pub fn reach(&self) -> usize {
        let [before, after] = self.sides.map(|side| side.abs_diff(self.index));
        before.max(after)
    }
}

/// What the cost of a picture counts for choosing the places of P-frames, in a group between
/// two of them. B-frames get a coarser quantizer, and with fewer P-frames more bits are left for
/// each. Without this there are too few of them.
fn favour(step: &Step, group: [usize; 2]) -> f64 {
    match step.role {
        Role::Key | Role::P => 1.0,
        // Far from both of them, it has nearly as many bits as a P-frame.
        Role::BReference if step.sides == group && group[1] - group[0] > 4 => 0.8,
        Role::BReference => 0.5,
        Role::B => 0.2,
    }
}

/// Whether all B-frames in a group of this length are close to what they are predicted from.
/// Others are only good for what is left at the end.
fn is_regular(length: usize) -> bool {
    length.is_power_of_two() || length == 3
}

/// If a P-frame has this much left of the cost of intra prediction, the picture before may
/// be too far away.
const MUCH: f64 = 0.5;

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
pub(super) struct Choice {
    pub cost: u32,
    /// Bit 0 for the picture before, bit 1 for the one after. None for intra.
    pub sides: u8,
}

/// The cost of each block, and the sum.
pub(super) struct Costs {
    pub blocks: Vec<Choice>,
    sum: u64,
}

/// A vector for each block, in quarters of a sample of the small image, and its cost.
pub(super) type Motions = Vec<(MotionVector, u32)>;

/// How the blocks of a picture moved from the one before and from the one after it.
pub(super) type Hints = [Option<Arc<Motions>>; 2];

/// How far away an image can be that another one is predicted from.
const FARTHEST: usize = 17;

/// An image, and what is known about it. Whichever thread needs to know something first finds it
/// out.
pub(super) struct Preview {
    /// In whole macroblocks.
    planes: Arc<[Vec<u8>; 3]>,
    /// In macroblocks.
    size: (usize, usize),
    /// Whether the variance matters.
    masks: bool,
    /// What it is going to be, if a first pass has decided about that.
    role: Option<Role>,
    content: OnceLock<Content>,
    /// See [`Lookahead::novelty_without_motion`].
    novelty_without_motion: OnceLock<f64>,
    /// How it moved since those before it, and since those after it, by how far away they are.
    motions: [[OnceLock<Arc<Motions>>; FARTHEST]; 2],
    /// By the distances.
    costs: Mutex<HashMap<[isize; 2], Arc<Costs>>>,
}

impl Preview {
    /// The image is given in whole macroblocks, and `size` as well. `role` is known in the
    /// second of two passes. `masks` tells whether the variance matters.
    pub fn new(
        planes: Arc<[Vec<u8>; 3]>,
        size: (usize, usize),
        masks: bool,
        role: Option<Role>,
    ) -> Preview {
        Preview {
            planes,
            size,
            masks,
            role,
            content: OnceLock::new(),
            novelty_without_motion: OnceLock::new(),
            motions: Default::default(),
            costs: Mutex::default(),
        }
    }

    fn content(&self) -> &Content {
        let content = || Content::new(&self.planes, self.size, self.masks);
        self.content.get_or_init(content)
    }

    pub fn brightness(&self) -> Brightness {
        self.content().brightness
    }

    /// Where the motion from an image belongs that is this far away.
    fn motions(&self, distance: isize) -> &OnceLock<Arc<Motions>> {
        &self.motions[usize::from(distance > 0)][distance.unsigned_abs() - 1]
    }
}

/// What an image shows without a look at others.
struct Content {
    small: Interpolated,
    /// The average of each column and of each row, in units of 1/32.
    profiles: [Vec<i16>; 2],
    brightness: Brightness,
    /// The cost of each block with intra prediction.
    intra: Vec<u32>,
    intra_sum: u64,
    /// How much coarser the quantizer should be because of what hides errors.
    masking: Vec<f32>,
    /// What each block has to pass on to others: the cost of intra prediction, or more
    /// where the quantizer is finer.
    worth: Vec<f32>,
}

impl Content {
    fn new(planes: &[Vec<u8>; 3], size: (usize, usize), masks: bool) -> Content {
        let (width, height) = size;
        let samples = shrink(&planes[0], width * 16);
        let profiles = profiles(&samples, width * 8);
        let small = Interpolated::new(&samples, width * 8, height * 8);
        let intra = intra_costs(&small, size);
        let masking = match masks {
            true => masking(&planes[0], size),
            false => vec![0.0; width * height],
        };
        let worth = intra.iter().zip(&masking);
        Content {
            small,
            profiles,
            brightness: Brightness::of(planes),
            intra_sum: intra.iter().map(|&cost| u64::from(cost)).sum(),
            worth: worth
                .map(|(&intra, masking)| intra.max(1) as i32 as f32 * exp2(-masking / 6.0))
                .collect(),
            intra,
            masking,
        }
    }
}

/// The places of all macroblocks.
fn blocks((width, height): (usize, usize)) -> impl Iterator<Item = (usize, usize)> {
    (0..height).flat_map(move |y| (0..width).map(move |x| (x, y)))
}

/// Averages each four samples of an image.
fn shrink(luma: &[u8], stride: usize) -> Vec<u8> {
    let mut small = vec![0; luma.len() / 4];
    let rows = small.chunks_exact_mut(stride / 2);
    for (out, rows) in rows.zip(luma.chunks_exact(2 * stride)) {
        let (above, below) = rows.split_at(stride);
        average_pairs(above, below, out);
    }
    small
}

/// Tries a few modes with the samples of the image itself around each block.
fn intra_costs(small: &Interpolated, size: (usize, usize)) -> Vec<u32> {
    let bits = Lambda::new(QUANTIZER).cost(MODE_BITS[0]);
    let costs = blocks(size).map(|(x, y)| {
        let place = (x as i32 * 8, y as i32 * 8);
        best_intra(small, place) + bits
    });
    costs.collect()
}

/// Errors are harder to see where there is much variance, and easier where everything is
/// smooth. Returns how much coarser the quantizer of each macroblock gets for that.
fn masking(luma: &[u8], size: (usize, usize)) -> Vec<f32> {
    let stride = size.0 * 16;
    let offsets = blocks(size).map(|(x, y)| {
        let samples = &luma[(y * stride + x) * 16..];
        // Next to an edge there can be something smooth, so each quarter counts on its own.
        let quarters = [0, 8, 8 * stride, 8 * stride + 8].map(|at| {
            let samples = &samples[at..];
            let variance = deviations(Block { samples, stride }) as f32 / 64.0;
            log2(variance + 1.0)
        });
        MASKING_STRENGTH * (quarters.iter().sum::<f32>() / 4.0 - MEDIUM_VARIANCE)
    });
    offsets.collect()
}

/// What to do with the images that are there.
pub(super) struct Plan {
    /// All of them in decoding order, without the first unless it is a key frame.
    pub steps: Vec<Step>,
    /// For each image how much coarser the quantizer of each macroblock should be.
    pub offsets: Vec<Vec<f32>>,
    /// For each step how much its prediction is off. See [`super::rate::Expected`].
    pub differences: Vec<f64>,
    /// For each step.
    pub hints: Vec<Hints>,
}

/// The images that wait to be encoded, after the last one that is not a B-frame.
#[derive(Clone)]
pub(super) struct Lookahead {
    previews: Vec<Arc<Preview>>,
    /// In macroblocks. Each is a block of 8x8 samples in the small image.
    width: usize,
    height: usize,
    b_frames: usize,
    levels: u32,
    /// Whether to look further ahead than for the next picture.
    is_far: bool,
    /// Whether the places of P-frames come from a comparison of all possible ones.
    compares_groups: bool,
    /// Leads to other threads that can help.
    others: Option<Sender<Task>>,
}

impl Lookahead {
    pub fn new(
        (width, height): (usize, usize),
        b_frames: usize,
        levels: u32,
        is_far: bool,
        compares_groups: bool,
        others: Option<Sender<Task>>,
    ) -> Lookahead {
        Lookahead {
            previews: Vec::new(),
            width,
            height,
            b_frames,
            levels,
            is_far,
            compares_groups,
            others,
        }
    }

    /// Adds the next image.
    pub fn push(&mut self, preview: Arc<Preview>) {
        self.previews.push(preview);
    }

    /// Forgets the first images.
    pub fn drop_first(&mut self, count: usize) {
        self.previews.drain(..count);
    }

    pub fn clear(&mut self) {
        self.previews.clear();
    }

    /// Forgets all but the last ones that [`Self::prepare`] needs.
    pub fn keep_last(&mut self) {
        let needed = self.b_frames + 2;
        self.drop_first(self.previews.len().saturating_sub(needed));
    }

    /// Finds out in advance what is going to be needed about the last image, and how those
    /// before it moved. Any number of threads can do this at the same time, each for
    /// another image.
    pub fn prepare(&self) {
        let last = self.previews.len() - 1;
        self.previews[last].content();
        if self.is_far && last > 0 && self.previews[last].role.is_none() {
            self.novelty_without_motion(last);
        }
        let steps =
            || (1..=last.min(self.b_frames + 1)).map(|steps| (last - steps, steps as isize));
        for (before, _) in steps().filter(|&(_, steps)| self.is_certain(-steps)) {
            self.motions(last, before);
        }
        for (before, _) in steps().filter(|&(_, steps)| self.is_certain(steps)) {
            self.motions(before, last);
        }
    }

    /// Whether the places of P-frames come from a comparison of all possible ones.
    fn compares_groups(&self) -> bool {
        self.is_far && self.compares_groups && self.previews[0].role.is_none()
    }

    /// Whether the motion since another image is needed for each one, if it is this far away. The
    /// threads find that out in any order, so only these decide where a search starts.
    fn is_certain(&self, distance: isize) -> bool {
        let (steps, longest) = (distance.unsigned_abs(), self.b_frames + 1);
        let is_needed = match distance > 0 {
            true => steps.is_power_of_two() && 2 * steps <= longest,
            false => is_regular(steps) && steps <= longest,
        };
        is_needed && self.compares_groups()
    }

    fn blocks(&self) -> impl Iterator<Item = (usize, usize)> + use<> {
        blocks((self.width, self.height))
    }

    /// How each block of an image moved from another one.
    pub fn motions(&self, index: usize, other: usize) -> Arc<Motions> {
        let cell = self.previews[index].motions(other as isize - index as isize);
        cell.get_or_init(|| Arc::new(self.search(index, other)))
            .clone()
    }

    /// The same if it is known already, or needed anyway.
    fn known_motions(&self, index: usize, distance: isize) -> Option<Arc<Motions>> {
        let other = index.checked_add_signed(distance);
        match (self.compares_groups(), other) {
            (true, _) if !self.is_certain(distance) => None,
            (true, Some(other)) => Some(self.motions(index, other)),
            // The other image can be gone by now.
            _ => self.previews[index].motions(distance).get().cloned(),
        }
    }

    fn search(&self, index: usize, other: usize) -> Motions {
        let (preview, from) = (self.content(index), self.content(other));
        let weights = fade(
            (&preview.small, &preview.brightness),
            (&from.small, &from.brightness),
        );
        // Everything can move at once, and further than the search would find.
        let [x, y] = [0, 1].map(|i| shift(&preview.profiles[i], &from.profiles[i]));
        let whole = MotionVector { x: 4 * x, y: 4 * y };
        // The motion to the last image on the way for which it is known.
        let distance = other as isize - index as isize;
        let steps = distance.abs() as i32;
        let nearer = (1..steps).rev().find_map(|nearer| {
            let motions = self.known_motions(index, nearer as isize * distance.signum());
            Some((motions?, nearer))
        });
        let opposite = (distance > 0).then(|| self.known_motions(index, -distance));
        let opposite = opposite.flatten();
        let method = match nearer.is_some() || opposite.is_some() {
            true => Method::PreviewNearby,
            false => Method::Preview,
        };
        let mut motions: Motions = Vec::with_capacity(self.width * self.height);
        for (i, (x, y)) in self.blocks().enumerate() {
            let left = (x > 0).then(|| motions[i - 1].0);
            let above = (y > 0).then(|| motions[i - self.width].0);
            let right = (y > 0 && x + 1 < self.width).then(|| motions[i + 1 - self.width].0);
            let around = [left, above, right].map(Option::unwrap_or_default);
            let median = |[a, b, c]: [i16; 3]| a.min(b).max(a.max(b).min(c));
            let area = self.area((x, y));
            let mut search = Search::new(
                preview.small.whole((area.x as i32, area.y as i32)),
                &from.small,
                area,
                Lambda::new(QUANTIZER),
                VERTICAL_RANGE,
                MotionVector {
                    x: median(around.map(|vector| vector.x)),
                    y: median(around.map(|vector| vector.y)),
                },
            );
            search.weights = weights.as_ref();
            // Most things go on in the same direction.
            let nearer = nearer.as_ref().map(|(motions, nearer)| {
                let longer = |value: i16| (i32::from(value) * steps / nearer) as i16;
                let MotionVector { x, y } = motions[i].0;
                MotionVector {
                    x: longer(x),
                    y: longer(y),
                }
            });
            let opposite = opposite.as_ref().map(|motions| MotionVector {
                x: -motions[i].0.x,
                y: -motions[i].0.y,
            });
            let starts = [Some(whole), nearer, opposite].into_iter().flatten();
            motions.push(search.run(around.into_iter().chain(starts), method));
        }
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
    fn costs(&self, index: usize, sides: [usize; 2]) -> Arc<Costs> {
        let distances = sides.map(|side| side as isize - index as isize);
        let costs = &self.previews[index].costs;
        let lock = || costs.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(costs) = lock().get(&distances) {
            return costs.clone();
        }
        let is_key = sides == [index; 2];
        let is_single = sides[0] == sides[1];
        let first = (!is_key).then(|| self.motions(index, sides[0]));
        let second = (!is_single).then(|| self.motions(index, sides[1]));
        let preview = self.content(index);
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
                let mut buffers = [[0; 256]; 2];
                let [first, second] = &mut buffers;
                let sources = [(a, first, sides[0]), (b, second, sides[1])];
                let sources = sources.map(|(vector, buffer, side)| {
                    let block = self.content(side).small.block(area, vector, buffer);
                    (block.samples, block.stride)
                });
                let mut both = [0; 256];
                inter::combine_blocks(sources, (8, 8), None, 0, &mut both);
                let prediction = Block {
                    samples: &both,
                    stride: 16,
                };
                let source = preview.small.whole((area.x as i32, area.y as i32));
                consider(satd(source, prediction, (8, 8)) + bits[2], 3);
            }
            best
        });
        let blocks: Vec<Choice> = blocks.collect();
        let sum = blocks.iter().map(|choice| u64::from(choice.cost)).sum();
        let costs = Arc::new(Costs { blocks, sum });
        lock().insert(distances, costs.clone());
        costs
    }

    fn content(&self, index: usize) -> &Content {
        self.previews[index].content()
    }

    /// What is left at most of [`Self::novelty`], which takes a motion search.
    fn novelty_without_motion(&self, index: usize) -> f64 {
        let find_out = || {
            let (preview, before) = (self.content(index), self.content(index - 1));
            let costs = self.blocks().zip(&preview.intra).map(|((x, y), &intra)| {
                let place = (x as i32 * 8, y as i32 * 8);
                let [a, b] = [preview, before].map(|preview| preview.small.whole(place));
                u64::from(satd(a, b, (8, 8)).min(intra))
            });
            costs.sum::<u64>() as f64 / preview.intra_sum.max(1) as f64
        };
        let novelty = &self.previews[index].novelty_without_motion;
        *novelty.get_or_init(find_out)
    }

    /// How much of the cost of intra prediction is left with prediction from the
    /// image before.
    fn novelty(&self, index: usize) -> f64 {
        let cost = self.costs(index, [index - 1; 2]).sum;
        cost as f64 / self.content(index).intra_sum.max(1) as f64
    }

    /// Whether an image other than the first starts a new scene. `age` is how long
    /// ago the last key frame was, from 0 to 1 for the longest time there can be.
    pub fn is_new_scene(&self, index: usize, age: f64) -> bool {
        if let Some(role) = self.previews[index].role {
            return role == Role::Key;
        }
        // Whether there is more of it only shows with the next image.
        if !self.is_far || index + 1 == self.previews.len() {
            return false;
        }
        // With usual motion it is below 0.4, and with a new scene close to 1.
        let limit = 0.8 - 0.25 * age;
        if self.novelty_without_motion(index) < limit {
            return false;
        }
        let novelty = self.novelty(index);
        if novelty < limit {
            return false;
        }
        // If the next one does not belong to it, this may be only a flash or very fast
        // motion.
        self.novelty(index + 1) < 0.8 * novelty
    }

    /// Plans the images up to `end`, where the next key frame is or where there are no
    /// more. The first one is a key frame that is next or the last one that was
    /// encoded.
    pub fn plan(&self, end: usize, starts_with_key: bool) -> Plan {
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
        let mut differences = Vec::with_capacity(steps_of_all.len());
        let mut hints = Vec::with_capacity(steps_of_all.len());
        for step in &steps_of_all {
            let costs = self.costs(step.index, step.sides);
            let blocks = costs.blocks.iter().zip(&offsets[step.index]);
            let parts = blocks.map(|(choice, offset)| choice.cost as f32 * exp2(-offset / 6.0));
            differences.push(parts.map(f64::from).sum());
            hints.push(self.sides(step));
        }
        Plan {
            steps: steps_of_all,
            offsets,
            differences,
            hints,
        }
    }

    /// The motion from the pictures that one can be predicted from.
    fn sides(&self, step: &Step) -> Hints {
        [0, 1].map(|side| {
            let other = step.sides[side];
            let is_used = other != step.index && (side == 0 || step.role != Role::P);
            is_used.then(|| self.motions(step.index, other))
        })
    }

    /// Finds good places for P-frames after the first image. The last one is one of them.
    fn ends(&self, end: usize) -> Vec<usize> {
        if self.compares_groups() {
            return self.best_ends(end);
        }
        let longest = self.b_frames + 1;
        let is_known = self.previews[0].role.is_some();
        // Before a key frame, all groups but the first one are complete. That is better than a
        // short one at the end.
        let first = match end < self.previews.len() {
            true => (end - 1) % longest,
            false => 0,
        };
        let mut ends = Vec::new();
        let mut before = 0;
        for place in 1..end {
            let is_end = match self.previews[place].role {
                Some(role) => role == Role::P || place - before == longest,
                None => place % longest == first,
            };
            if is_end || place == end - 1 {
                match self.is_far && !is_known {
                    true => ends.extend(self.divide(before, place).1),
                    false => ends.push(place),
                }
                before = place;
            }
        }
        ends
    }

    /// The costs of the pictures in a group with one P-frame.
    fn group_cost(&self, before: usize, after: usize) -> f64 {
        let steps = steps(before, after, self.levels);
        // Most of them are known if all groups are compared.
        let others = self.others.as_ref().filter(|_| !self.compares_groups());
        let this = self.clone();
        let costs = for_each(steps.len(), others, move |i| {
            let step = &steps[i];
            let sum = this.costs(step.index, step.sides).sum;
            sum as f64 * favour(step, [before, after])
        });
        costs.iter().sum()
    }

    /// Divides a group into smaller ones where it is hard to predict and that helps. Returns
    /// the cost and the places of the P-frames.
    fn divide(&self, before: usize, after: usize) -> (f64, Vec<usize>) {
        let cost = self.group_cost(before, after);
        let of_last = self.costs(after, [before; 2]).sum as f64;
        if after - before == 1 || of_last < MUCH * self.content(after).intra_sum as f64 {
            return (cost, vec![after]);
        }
        let middle = before + (after - before).div_ceil(2);
        let (first_cost, mut ends) = self.divide(before, middle);
        let (second_cost, second) = self.divide(middle, after);
        if cost <= first_cost + second_cost {
            return (cost, vec![after]);
        }
        ends.extend(second);
        (first_cost + second_cost, ends)
    }

    /// Finds the best places for P-frames among all that are possible.
    fn best_ends(&self, end: usize) -> Vec<usize> {
        // For each image the lowest cost of all up to there if it is a P-frame, and
        // the P-frame before it.
        let mut best = vec![(0.0, 0)];
        for last in 1..end {
            let mut lowest = (f64::MAX, 0);
            // The motion since images further away is easier to find after that since the others.
            for length in 1..=last.min(self.b_frames + 1) {
                if is_regular(length) || last + 1 == end {
                    let before = last - length;
                    let cost = best[before].0 + self.group_cost(before, last);
                    if cost < lowest.0 {
                        lowest = (cost, before);
                    }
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
    fn offsets(&self, steps: &[Step]) -> Vec<Vec<f32>> {
        let mut offsets: Vec<Vec<f32>> = (self.previews.iter())
            .map(|preview| preview.content().masking.clone())
            .collect();
        if !self.is_far {
            return offsets;
        }
        let count = self.width * self.height;
        // What later pictures take from each block, in the unit of costs.
        let mut reused = vec![vec![0.0f32; count]; self.previews.len()];
        for step in steps.iter().rev() {
            let costs = self.costs(step.index, step.sides);
            let uses = self.sides(step);
            let preview = self.content(step.index);
            let own = std::mem::take(&mut reused[step.index]);
            // With a finer quantizer, a block has more to pass on.
            let values = own.iter().zip(&preview.worth);
            for (offset, (own, worth)) in offsets[step.index].iter_mut().zip(values) {
                *offset -= REUSE_STRENGTH * log2(1.0 + own / worth);
            }
            for (i, (x, y)) in self.blocks().enumerate() {
                let choice = costs.blocks[i];
                let share = 1.0 - choice.cost as f32 / preview.intra[i].max(1) as f32;
                if choice.sides == 0 || share <= 0.0 {
                    continue;
                }
                let parts = choice.sides.count_ones() as f32;
                let amount = (own[i] + preview.worth[i]) * share / parts;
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

/// The averages of each column and of each row of an image, in units of 1/32.
fn profiles(samples: &[u8], width: usize) -> [Vec<i16>; 2] {
    let height = samples.len() / width;
    let mut columns = vec![0u32; width];
    let mut rows = Vec::with_capacity(height);
    // As many rows as the sums of 16 bits have room for.
    for samples in samples.chunks(256 * width) {
        let mut sums = vec![0u16; width];
        for row in samples.chunks_exact(width) {
            for (sum, &sample) in sums.iter_mut().zip(row) {
                *sum += u16::from(sample);
            }
            let sum: u32 = row.iter().map(|&sample| u32::from(sample)).sum();
            rows.push((32 * sum / width as u32) as i16);
        }
        for (column, sum) in columns.iter_mut().zip(sums) {
            *column += u32::from(sum);
        }
    }
    let columns = columns.iter().map(|sum| (32 * sum / height as u32) as i16);
    [columns.collect(), rows]
}

/// How far something has moved along a profile since another image.
fn shift(profile: &[i16], other: &[i16]) -> i16 {
    let len = profile.len();
    let cost = |by: i16| {
        let (skipped, skipped_of_other) = ((-by).max(0) as usize, by.max(0) as usize);
        let count = len - skipped.max(skipped_of_other);
        let (a, b) = (&profile[skipped..], &other[skipped_of_other..]);
        difference(&a[..count], &b[..count]) as f32 / count as f32
    };
    let farthest = (len / 3).min(200) as i16;
    // It has to be clearly better than none.
    let mut best = (0, 0.8 * cost(0));
    for by in -farthest..=farthest {
        let cost = cost(by);
        if cost < best.1 {
            best = (by, cost);
        }
    }
    best.0
}

#[inline(never)]
fn difference(a: &[i16], b: &[i16]) -> u32 {
    a.iter()
        .zip(b)
        .map(|(a, b)| u32::from(a.abs_diff(*b)))
        .sum()
}

/// The average of each two samples in a row and the two below them.
#[inline(never)]
fn average_pairs(above: &[u8], below: &[u8], out: &mut [u8]) {
    let rows = above.chunks_exact(2).zip(below.chunks_exact(2));
    for (out, (above, below)) in out.iter_mut().zip(rows) {
        // The compiler knows how to do this with many samples at once.
        let [a, b] = [above, below].map(|pair| u16::from_le_bytes([pair[0], pair[1]]));
        let sum = (a & 0xff) + (a >> 8) + (b & 0xff) + (b >> 8);
        *out = ((sum + 2) >> 2) as u8;
    }
}

/// The sum of the squares of how far the samples of an 8x8 block are from their average.
#[inline(never)]
fn deviations(block: Block) -> u32 {
    let mut sum = 0;
    // The lower and the upper bytes of the squares are added up on their own, because then
    // 16 bits are enough for a row, which is faster.
    let (mut low, mut high) = (0, 0);
    for y in 0..8 {
        let (mut row_sum, mut row_low, mut row_high) = (0, 0, 0);
        for &sample in block.row::<8>(y) {
            let sample = u16::from(sample);
            row_sum += sample;
            row_low += (sample * sample) & 0xff;
            row_high += (sample * sample) >> 8;
        }
        sum += u32::from(row_sum);
        low += u32::from(row_low);
        high += u32::from(row_high);
    }
    low + (high << 8) - sum.pow(2) / 64
}

/// The lowest cost of an 8x8 block with intra prediction. At the edges of the image, it is
/// predicted from its own samples.
fn best_intra(image: &Interpolated, (x, y): (i32, i32)) -> u32 {
    let source = image.whole((x, y));
    let corner = image.whole((x - 1, y - 1));
    let above: &[u8; 9] = corner.row(0);
    let left: [u8; 8] = std::array::from_fn(|y| corner.row::<1>(y + 1)[0]);
    let cost = |samples: &[u8], stride: usize| satd(source, Block { samples, stride }, (8, 8));

    // With a stride of 0, all rows are the same.
    let vertical = cost(&above[1..], 0);
    let sum: u32 = (left.iter().chain(&above[1..]))
        .map(|&sample| u32::from(sample))
        .sum();
    let even = cost(&[((sum + 8) >> 4) as u8; 8], 0);
    let mut rows = [[0; 8]; 8];
    for (row, left) in rows.iter_mut().zip(left) {
        row.fill(left);
    }
    let horizontal = cost(rows.as_flattened(), 8);
    plane(above, &left, &mut rows);
    let plane = cost(rows.as_flattened(), 8);
    vertical.min(horizontal).min(even).min(plane)
}

/// Plane prediction as for chroma (clause 8.3.4.4).
fn plane(above: &[u8; 9], left: &[u8; 8], rows: &mut [[u8; 8]; 8]) {
    let above = above.map(i16::from);
    let left = left.map(i16::from);
    let [mut b, mut c] = [0; 2];
    for i in 1..=4 {
        b += i as i16 * (above[4 + i] - above[4 - i]);
        let before = if i == 4 { above[0] } else { left[3 - i] };
        c += i as i16 * (left[3 + i] - before);
    }
    let [b, c] = [b, c].map(|slope| ((34 * i32::from(slope) + 32) >> 6) as i16);
    let a = 16 * (left[7] + above[8]);
    for (y, row) in rows.iter_mut().enumerate() {
        let start = a + c * (y as i16 - 3) - 3 * b + 16;
        for (x, sample) in row.iter_mut().enumerate() {
            *sample = ((start + b * x as i16) >> 5).clamp(0, 255) as u8;
        }
    }
}
