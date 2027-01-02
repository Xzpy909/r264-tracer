//! Finds the levels of a block that have the best balance between errors and bits.
//!
//! What a level costs depends on the others: on how many there are after it in scanning
//! order, and on how large they are. So this goes through the block from the end, and keeps
//! the best way to each of the eight states that CABAC tells apart (clause 9.3.3.1.3).

use std::ops::AddAssign;

use super::approximate::exp2;
use super::cabac::{CHROMA_DC, LUMA_8X8};
use super::count::BitCounter;
use super::quantize::{Quantizer, places_of};
use super::transform::Values;
use crate::cabac::{CODED, LAST, LEVEL, SIGNIFICANCE_8X8, SIGNIFICANT};
use crate::macroblock::BLOCK_ORDER;
use crate::neighbours::Neighbours;
use crate::picture::{Macroblock, Picture};

/// How many squares of errors in samples a bit is worth when levels are chosen. It doubles every
/// 3 steps of the quantizer. This was found by comparing sizes at the same SSIMULACRA2 and
/// Butteraugli scores.
pub(super) fn squares_per_bit(qp: u8) -> f32 {
    0.68 * exp2((f32::from(qp) - 12.0) / 3.0)
}

/// What rounding a sample adds to these squares, on average. Without levels nothing has to be
/// rounded.
const ROUNDING: f32 = 1.0 / 12.0;

/// How many states there are. The first one is for no levels so far, the next three are for
/// one, two and more levels of 1, and the others for one to four and more that are larger.
const STATES: usize = 8;

/// The state after a level of 1, for each one before it.
const AFTER_ONE: [usize; STATES] = [1, 2, 3, 3, 4, 5, 6, 7];

/// The same for a larger level.
const AFTER_LARGER: [usize; STATES] = [4, 4, 4, 4, 5, 6, 7, 7];

/// What the levels of some blocks change, compared with none.
#[derive(Debug, Clone, Copy, Default)]
struct Change {
    /// The sum of the squares of all errors in samples, before these are rounded.
    squares: f32,
    /// How many bits they have.
    bits: f32,
}

impl AddAssign for Change {
    fn add_assign(&mut self, other: Change) {
        self.squares += other.squares;
        self.bits += other.bits;
    }
}

/// How many bits the levels of a kind of block have with the contexts of a [`BitCounter`].
struct Prices {
    /// For each place, that the last level is there, and that there are no others.
    last: [f32; 64],
    /// How many more a level has than none at each place, if there are others after it.
    more: [f32; 64],
    /// Those for the size of a level in each state, and for its sign: if it is 1, if it is 2,
    /// and for each step above that.
    one: [f32; STATES],
    two: [f32; STATES],
    step: [f32; STATES],
    /// The part of these that tells that the size does not go on.
    end: [f32; STATES],
}

impl Prices {
    /// `category` is `ctxBlockCat`, and `len` the number of places.
    fn new(counter: &BitCounter, category: usize, len: usize) -> Prices {
        let costs = |context: usize| [false, true].map(|bin| counter.cost(context, bin));
        let (mut last, mut more) = ([0.0; 64], [0.0; 64]);
        // That there are no levels at all places before.
        let mut nothing = 0.0;
        for i in 0..len - 1 {
            let (significant, is_last) = match category {
                CHROMA_DC => (i.min(2), i.min(2)),
                LUMA_8X8 => SIGNIFICANCE_8X8[i],
                _ => (i, i),
            };
            let [none, level] = costs(SIGNIFICANT[0][0][category] + significant);
            let [others, end] = costs(LAST[0][0][category] + is_last);
            last[i] = nothing + level + end;
            more[i] = level + others - none;
            nothing += none;
        }
        // If the other places have no levels, there is one at the end.
        last[len - 1] = nothing;

        let first = LEVEL[0][category];
        let max_above_one = if category == CHROMA_DC { 3 } else { 4 };
        let sizes: [[f32; 4]; STATES] = std::array::from_fn(|state| {
            let (increment, above_one) = match state {
                0..4 => (1 + state, 0),
                _ => (0, state - 3),
            };
            let [one, larger] = costs(first + increment);
            let [end, step] = costs(first + 5 + above_one.min(max_above_one));
            [1.0 + one, 1.0 + larger + end, step, end]
        });
        let [one, two, step, end] = [0, 1, 2, 3].map(|i| sizes.map(|size| size[i]));
        Prices {
            last,
            more,
            one,
            two,
            step,
            end,
        }
    }

    /// The bits for the size of a level above 1 in each state.
    #[inline]
    fn larger(&self, level: i32) -> [f32; STATES] {
        let mut bits = self.two;
        // Above this there is an Exp-Golomb code.
        let steps = (level - 2).min(13) as f32;
        for (bits, step) in bits.iter_mut().zip(&self.step) {
            *bits += steps * step;
        }
        if level >= 15 {
            let rest = 2 * (level - 14).ilog2() + 1;
            for (bits, end) in bits.iter_mut().zip(&self.end) {
                *bits += rest as f32 - end;
            }
        }
        bits
    }

    /// Chooses the levels of a block, which all have to be 0 before. Returns what they change,
    /// and how many there are.
    fn choose(&self, block: Input, levels: &mut [i16]) -> (Change, u8) {
        let Input {
            places,
            values,
            energies,
            weight,
            coded,
            rounding,
        } = block;
        // For each state the lowest cost to get there.
        let mut costs = [f32::INFINITY; STATES];
        // For each place, how to get to each state: from which one, and whether with the
        // nearest level or with the one below that.
        let mut steps = [[0u8; STATES]; 64];
        const NEAREST: u8 = 8;
        const BELOW: u8 = 16;
        let mut left = places;
        while left != 0 {
            let place = 63 - left.leading_zeros() as usize;
            left ^= 1 << place;
            let size = values[place].abs();
            let nearest = (size + 0.5) as i32;
            let weight = weight * energies[place];
            let more = self.more[place];
            costs[0] = self.last[place] - more;
            let mut next = costs;
            let mut step = [0, 1, 2, 3, 4, 5, 6, 7];
            for (level, kind) in [(nearest, NEAREST), (nearest - 1, BELOW)] {
                if level == 0 {
                    break;
                }
                let error = level as f32 * (level as f32 - 2.0 * size);
                let (bits, after) = match level {
                    1 => (self.one, &AFTER_ONE),
                    _ => (self.larger(level), &AFTER_LARGER),
                };
                let mut found = costs;
                for (cost, bits) in found.iter_mut().zip(bits) {
                    *cost += weight * error + more + bits;
                }
                for from in 0..STATES {
                    let to = after[from];
                    let is_better = found[from] < next[to];
                    next[to] = if is_better { found[from] } else { next[to] };
                    step[to] = if is_better {
                        kind | from as u8
                    } else {
                        step[to]
                    };
                }
            }
            costs = next;
            steps[place] = step;
        }

        let mut best = (0, coded[0] - coded[1] - weight * rounding);
        for (state, &cost) in costs.iter().enumerate().skip(1) {
            if cost < best.1 {
                best = (state, cost);
            }
        }
        let (mut state, cost) = best;
        if state == 0 {
            let bits = coded[0];
            return (Change { squares: 0.0, bits }, 0);
        }
        let (mut squares, mut count) = (0.0, 0);
        let mut left = places;
        while state > 0 {
            let place = left.trailing_zeros() as usize;
            left &= left - 1;
            let step = steps[place][state];
            state = usize::from(step & 7);
            if step & (NEAREST | BELOW) == 0 {
                continue;
            }
            let size = values[place].abs();
            let level = (size + 0.5) as i16 - i16::from(step & BELOW != 0);
            squares += energies[place] * f32::from(level) * (f32::from(level) - 2.0 * size);
            count += 1;
            levels[place] = if values[place] < 0.0 { -level } else { level };
        }
        let bits = cost - weight * squares + coded[1];
        squares += rounding;
        (Change { squares, bits }, count)
    }
}

/// A block to choose the levels of.
struct Input<'a> {
    /// The coefficients in scanning order, in units of the step between levels.
    values: &'a [f32],
    /// Has a bit for each of them that is closer to a level than to 0. Only these count.
    places: u64,
    /// See [`Quantizer::energies`].
    energies: &'a [f32],
    /// How many bits it is worth if the sum of the squares of all errors is lower by 1.
    weight: f32,
    /// The bits that tell that there are no levels, and that there are some.
    coded: [f32; 2],
    /// What rounding the samples adds to the sum of the squares of all errors.
    rounding: f32,
}

/// How many bits levels have in a macroblock.
pub(super) struct AllPrices {
    /// For each category.
    levels: [Prices; 6],
    /// For each category and context of `coded_block_flag`: for none and for some levels.
    coded: [[[f32; 2]; 4]; 6],
    /// For each context of `coded_block_pattern`.
    pattern: [[f32; 2]; 12],
}

impl AllPrices {
    pub fn new(counter: &BitCounter) -> AllPrices {
        const LENGTHS: [usize; 6] = [16, 15, 16, 4, 15, 64];
        let costs = |context: usize| [false, true].map(|bin| counter.cost(context, bin));
        AllPrices {
            levels: std::array::from_fn(|i| Prices::new(counter, i, LENGTHS[i])),
            coded: std::array::from_fn(|i| match i {
                // They have no such flag.
                LUMA_8X8 => [[0.0; 2]; 4],
                _ => std::array::from_fn(|increment| costs(CODED[0][i] + increment)),
            }),
            pattern: std::array::from_fn(|i| costs(73 + i)),
        }
    }
}

/// Chooses the levels of a macroblock.
pub(super) struct Chooser<'a> {
    pub prices: &'a AllPrices,
    pub picture: &'a Picture,
    pub neighbours: Neighbours,
    pub quantizer: &'a Quantizer,
    /// How many bits it is worth if the sum of the squares of all errors is lower by 1.
    pub weight: f32,
}

impl Chooser<'_> {
    fn cost(&self, change: Change) -> f32 {
        self.weight * change.squares + change.bits
    }

    /// The bits for the flag of a 4x4 block that tells whether it has levels.
    fn coded(&self, mb: &Macroblock, category: usize, plane: usize, block: usize) -> [f32; 2] {
        let size = if plane == 0 { (4, 4) } else { (2, 2) };
        let has_levels = |mb: &Macroblock, block: usize| mb.total_coeff[16 * plane + block] > 0;
        let beside = self
            .neighbours
            .beside(self.picture, mb, block, size, has_levels);
        let increment = beside.increment(mb.is_intra(), 2, |has_levels| has_levels);
        self.prices.coded[category][increment]
    }

    /// The same for the DC levels of a plane.
    fn coded_dc(&self, mb: &Macroblock, plane: usize) -> [f32; 2] {
        let beside = self.neighbours.macroblocks_beside(self.picture);
        let increment = beside.increment(mb.is_intra(), 2, |mb| mb.coded_dc >> plane & 1 == 1);
        self.prices.coded[if plane == 0 { 0 } else { CHROMA_DC }][increment]
    }

    /// Chooses the levels of the 8x8 block number `i`, or of its four 4x4 blocks. Notes how
    /// many there are in the macroblock. Returns their bits, without `coded_block_pattern`.
    pub fn luma_8x8(
        &self,
        mb: &mut Macroblock,
        i: usize,
        coefficients: &Values,
        levels: &mut [i16; 64],
    ) -> f32 {
        levels.fill(0);
        mb.coded_block_pattern &= !(1 << i);
        let blocks = [0, 1, 2, 3].map(|part| BLOCK_ORDER[i * 4 + part]);
        let mut change = Change::default();
        let mut has_levels = false;
        if mb.transform_8x8 {
            let mut values = [0.0; 64];
            let places = self.quantizer.find(coefficients, true, &mut values);
            let prices = &self.prices.levels[LUMA_8X8];
            let block = Input {
                values: &values,
                places,
                energies: self.quantizer.energies(true),
                weight: self.weight,
                coded: [0.0; 2],
                rounding: 64.0 * ROUNDING,
            };
            let (found, count) = prices.choose(block, levels);
            change += found;
            has_levels = count > 0;
            blocks
                .iter()
                .for_each(|&block| mb.total_coeff[block] = count);
        } else {
            change += self.four_blocks(mb, 0, blocks, 2, coefficients, levels);
            has_levels |= blocks.iter().any(|&block| mb.total_coeff[block] > 0);
        }
        let beside = self
            .neighbours
            .beside(self.picture, mb, i, (2, 2), |mb, block| {
                mb.coded_block_pattern >> block & 1 == 0
            });
        let [without, with] = self.prices.pattern[beside.increment(false, 2, |is_zero| is_zero)];
        if !has_levels || self.cost(change) + with - without >= 0.0 {
            levels.fill(0);
            blocks.iter().for_each(|&block| mb.total_coeff[block] = 0);
            return 0.0;
        }
        mb.coded_block_pattern |= 1 << i;
        change.bits
    }

    /// The same for four 4x4 blocks of any category. The DC coefficients have to be 0 if it
    /// has none.
    fn four_blocks(
        &self,
        mb: &mut Macroblock,
        plane: usize,
        blocks: [usize; 4],
        category: usize,
        coefficients: &Values,
        levels: &mut [i16; 64],
    ) -> Change {
        let prices = &self.prices.levels[category];
        let first = usize::from(category != 2);
        let mut values = [0.0; 64];
        let places = self.quantizer.find(coefficients, false, &mut values);
        let mut change = Change::default();
        for (part, block) in blocks.into_iter().enumerate() {
            let range = 16 * part + first..16 * part + 16;
            let input = Input {
                values: &values[range.clone()],
                places: (places >> (16 * part) & 0xffff) >> first,
                energies: &self.quantizer.energies(false)[range.clone()],
                weight: self.weight,
                coded: self.coded(mb, category, plane, block),
                // With DC levels, they are rounded already.
                rounding: if first == 0 { 16.0 * ROUNDING } else { 0.0 },
            };
            let (found, count) = prices.choose(input, &mut levels[range]);
            change += found;
            mb.total_coeff[16 * plane + block] = count;
        }
        change
    }

    /// The same for a single block of an Intra 4x4 macroblock. Also returns how many levels
    /// it has.
    pub fn luma_4x4(
        &self,
        mb: &Macroblock,
        block: usize,
        coefficients: &[i32; 16],
        levels: &mut [i16; 16],
    ) -> (f32, u8) {
        levels.fill(0);
        let values = self.quantizer.in_steps(coefficients);
        let input = Input {
            values: &values,
            places: places_of(&values),
            energies: self.quantizer.energies(false),
            weight: self.weight,
            coded: self.coded(mb, 2, 0, block),
            rounding: 16.0 * ROUNDING,
        };
        let (change, count) = self.prices.levels[2].choose(input, levels);
        (change.bits, count)
    }

    /// Chooses the DC levels of the luma of an Intra 16x16 macroblock.
    pub fn luma_dc(&self, mb: &Macroblock, dc: [i32; 16], levels: &mut [i16; 16]) -> f32 {
        self.choose_dc(mb, 0, &self.quantizer.luma_dc_in_steps(dc), levels)
    }

    /// Chooses its other levels for the 8x8 block number `i`.
    pub fn luma_ac(
        &self,
        mb: &mut Macroblock,
        i: usize,
        coefficients: &Values,
        levels: &mut [i16; 64],
    ) -> f32 {
        let blocks = [0, 1, 2, 3].map(|part| BLOCK_ORDER[i * 4 + part]);
        self.four_blocks(mb, 0, blocks, 1, coefficients, levels)
            .bits
    }

    /// Chooses the DC levels of a chroma plane.
    pub fn chroma_dc(
        &self,
        mb: &Macroblock,
        plane: usize,
        dc: [i32; 4],
        levels: &mut [i16; 4],
    ) -> f32 {
        self.choose_dc(mb, plane, &self.quantizer.chroma_dc_in_steps(dc), levels)
    }

    fn choose_dc(&self, mb: &Macroblock, plane: usize, values: &[f32], levels: &mut [i16]) -> f32 {
        levels.fill(0);
        // After their own transform, all are like the first of the others.
        let energy = self.quantizer.energies(false)[0];
        let input = Input {
            values,
            places: places_of(values),
            energies: &[energy; 16],
            weight: self.weight,
            coded: self.coded_dc(mb, plane),
            rounding: if plane == 0 { 256.0 } else { 64.0 } * ROUNDING,
        };
        let category = if plane == 0 { 0 } else { CHROMA_DC };
        self.prices.levels[category].choose(input, levels).0.bits
    }

    /// Chooses its other levels.
    pub fn chroma_ac(
        &self,
        mb: &mut Macroblock,
        plane: usize,
        coefficients: &Values,
        levels: &mut [i16; 64],
    ) -> f32 {
        self.four_blocks(mb, plane, [0, 1, 2, 3], 4, coefficients, levels)
            .bits
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cabac::initial_contexts;
    use crate::encoder::cabac::Symbols;

    /// Counts bits with contexts that always stay the same.
    struct Count<'a> {
        counter: &'a BitCounter,
        bits: f32,
    }

    impl Symbols for Count<'_> {
        fn decision(&mut self, context: usize, bin: bool) {
            self.bits += self.counter.cost(context, bin);
        }

        fn bypass(&mut self, _: bool) {
            self.bits += 1.0;
        }

        fn terminate(&mut self, _: bool) {}
    }

    /// Nothing is better among all combinations of levels, and the cost is that of writing
    /// them.
    #[test]
    fn the_best_levels_are_found() {
        let mut seed = 1u32;
        let mut random = move |below: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) % below
        };
        for round in 0..40 {
            let counter = BitCounter::new(&initial_contexts(round % 4, 20 + round as i8 / 2));
            let prices = AllPrices::new(&counter);
            for (category, prices) in prices.levels.iter().enumerate() {
                let len = [16, 15, 16, 4, 15, 64][category];
                let mut values = [0.0; 64];
                let largest = if round % 3 == 0 { 5000 } else { 400 };
                for _ in 0..6 {
                    values[random(len) as usize] = random(largest) as f32 / 100.0 - 2.0;
                }
                let values = &values[..len as usize];
                let energies: [f32; 64] = std::array::from_fn(|i| 1.0 + (i % 3) as f32 / 10.0);
                let (weight, rounding) = (0.5 + random(50) as f32 / 10.0, 0.25);
                let has_flag = category != LUMA_8X8;
                let count = |levels: &[i16]| {
                    let (counter, bits) = (&counter, 0.0);
                    let mut count = Count { counter, bits };
                    if has_flag || levels.iter().any(|&level| level != 0) {
                        count.residual_block(category, has_flag.then_some(1), levels);
                    }
                    count.bits
                };
                let costs = |bin| counter.cost(CODED[0][category] + 1, bin);
                let cost_of = |levels: &[i16]| {
                    let places = levels.iter().zip(values).zip(&energies);
                    let changes = places.map(|((&level, value), energy)| {
                        energy * ((f32::from(level) - value).powi(2) - value.powi(2))
                    });
                    let has_levels = levels.iter().any(|&level| level != 0);
                    let squares = changes.sum::<f32>() + if has_levels { rounding } else { 0.0 };
                    (squares, count(levels))
                };

                let places = places_of(values);
                let input = Input {
                    values,
                    places,
                    energies: &energies,
                    weight,
                    coded: if has_flag {
                        [costs(false), costs(true)]
                    } else {
                        [0.0; 2]
                    },
                    rounding,
                };
                let mut levels = vec![0; len as usize];
                let (change, found) = prices.choose(input, &mut levels);
                assert_eq!(
                    levels.iter().filter(|&&level| level != 0).count(),
                    found.into()
                );
                let (squares, bits) = cost_of(&levels);
                let tolerance = 0.01 + squares.abs() / 1e4;
                assert!(
                    (change.squares - squares).abs() < tolerance,
                    "{change:?} {squares}"
                );
                assert!(
                    (change.bits - bits).abs() < 0.01 + weight * tolerance,
                    "{change:?} {bits}"
                );

                let places: Vec<usize> = (0..64).filter(|i| places >> i & 1 == 1).collect();
                let lowest = weight * squares + bits;
                for mut choice in 0..3usize.pow(places.len() as u32) {
                    let mut levels = vec![0; len as usize];
                    for &place in &places {
                        let nearest = (values[place].abs() + 0.5) as i16;
                        let level = [0, nearest, nearest - 1][choice % 3];
                        levels[place] = if values[place] < 0.0 { -level } else { level };
                        choice /= 3;
                    }
                    let (squares, bits) = cost_of(&levels);
                    assert!(weight * squares + bits > lowest - 0.01 - weight * tolerance);
                }
            }
        }
    }
}
